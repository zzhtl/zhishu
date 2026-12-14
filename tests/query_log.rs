#![cfg(feature = "server")]
use std::{path::Path, process::{Command, Stdio}, time::{Duration, Instant}};
use serde_json::Value;
use zhishu::{embedding, engine::Engine, knowledge::types::*, model::*, paths::Paths, protocol::*};

fn directory() -> tempfile::TempDir {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

fn open(directory: &Path) -> Engine { Engine::open(Paths::new(Some(directory.to_owned())).unwrap()).unwrap() }

fn call(engine: &mut Engine, operation: Operation) -> Value {
    match engine.handle(Request::new(operation)).result {
        Outcome::Ok { data } => data,
        Outcome::Error { error } => panic!("unexpected error: {error:?}"),
    }
}

fn error_code(engine: &mut Engine, operation: Operation) -> String {
    match engine.handle(Request::new(operation)).result {
        Outcome::Error { error } => error.code,
        Outcome::Ok { data } => panic!("expected an error, got {data}"),
    }
}

/// Experiences with synthetic vectors: keyword routes never load the model.
fn add(engine: &mut Engine, body: &str) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let input = ExperienceInput { title: "查询日志测试".into(), body: body.into(), ..Default::default() };
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = 1.0;
    engine.store.put(&id, &input, None, &[EmbeddedChunk { start: 0, end: body.len(), vector }], "fixture").unwrap();
    id
}

fn search(query: &str) -> Operation {
    Operation::Search { request: SearchRequest { query: query.into(), mode: SearchMode::Keyword, limit: 5, filter: Filter::default() } }
}

fn retrieve(query: &str) -> Operation {
    Operation::Retrieve { request: RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.into(), filter: Filter { project: Some(String::new()), tags: Vec::new() },
        kind: Some("experience".into()), limit: 3, keyword: true, exact: false, context: 0, rerank: None } }
}

fn log(engine: &mut Engine, request: QueryLogRequest) -> QueryLogPage {
    serde_json::from_value(call(engine, Operation::QueryLog { request })).unwrap()
}

fn settings(engine: &mut Engine, update: QueryLogSettingsUpdate) -> QueryLogStatus {
    serde_json::from_value(call(engine, Operation::QueryLogSettings { update })).unwrap()
}

fn queries(page: &QueryLogPage) -> Vec<&str> { page.entries.iter().map(|entry| entry.query.as_str()).collect() }

/// Runs the worker's background loop until experience changes are in the unified index.
fn synchronize(engine: &mut Engine) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while engine.has_pending_work() {
        assert!(Instant::now() < deadline, "background indexing did not finish");
        engine.background();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn insert_expired(directory: &Path, query: &str) {
    let connection = rusqlite::Connection::open(directory.join("query-log.sqlite3")).unwrap();
    connection.execute("INSERT INTO kb_query_log(created_at_ms,command,mode,query,filter,kind,request_limit,hit_count,hits,elapsed_ms,policy,degraded)
        VALUES(?1,'search','keyword',?2,'{\"project\":null,\"tags\":[]}',NULL,5,0,'[]',1,'test',0)", rusqlite::params![now_ms() - 91 * 86_400_000, query]).unwrap();
}

#[test]
fn search_and_retrieve_are_logged_with_hits_index_staleness_and_zero_hit_filter() {
    let directory = directory();
    let mut engine = open(directory.path());
    let id = add(&mut engine, "连接池耗尽时检查 err_query_log_51 和长事务");
    let found = call(&mut engine, search("err_query_log_51"));
    assert_eq!(found["hits"].as_array().unwrap().len(), 1);
    assert!(call(&mut engine, search("absent_marker_77"))["hits"].as_array().unwrap().is_empty());
    // The experience is committed but not yet in the unified index: no hit, index stale.
    // Keyword retrieval needs no model, so the response itself is not degraded.
    assert!(call(&mut engine, retrieve("err_query_log_51"))["hits"].as_array().unwrap().is_empty());
    synchronize(&mut engine);
    let retrieved = call(&mut engine, retrieve("err_query_log_51"));
    assert_eq!(retrieved["hits"].as_array().unwrap().len(), 1);

    let page = log(&mut engine, QueryLogRequest::default());
    assert!(page.settings.enabled);
    assert_eq!((page.total, page.next_before), (4, None));
    assert_eq!(queries(&page), ["err_query_log_51", "err_query_log_51", "absent_marker_77", "err_query_log_51"]);
    let [indexed, pending, missing, legacy] = &page.entries[..] else { panic!("expected four entries") };
    assert!(indexed.id > pending.id && pending.id > missing.id && missing.id > legacy.id);

    assert_eq!((indexed.command.as_str(), indexed.mode.as_str(), indexed.kind.as_deref(), indexed.limit), ("retrieve", "keyword", Some("experience"), 3));
    assert_eq!((indexed.hit_count, indexed.degraded, indexed.index_stale, indexed.policy.as_str()), (1, false, false, "chunk-keyword-v3"));
    assert_eq!(indexed.degraded_reason, None);
    assert_eq!(indexed.filter.project.as_deref(), Some(""));
    let hit = &indexed.hits[0];
    assert_eq!((hit.source_id.as_str(), hit.kind.as_str(), hit.revision), (id.as_str(), "experience", 1));
    assert_eq!(hit.chunk_id, retrieved["hits"][0]["chunk_id"].as_i64());
    assert_eq!((hit.start, hit.end), (0, "连接池耗尽时检查 err_query_log_51 和长事务".len()));
    assert_eq!(indexed.elapsed_ms, retrieved["elapsed_ms"].as_u64().unwrap());
    assert_eq!((pending.hit_count, pending.degraded, pending.index_stale), (0, false, true));

    assert_eq!((legacy.command.as_str(), legacy.mode.as_str(), legacy.kind.as_deref(), legacy.limit, legacy.hit_count), ("search", "keyword", None, 5, 1));
    assert_eq!((legacy.hits[0].source_id.as_str(), legacy.hits[0].chunk_id, legacy.degraded, legacy.index_stale), (id.as_str(), None, false, false));
    assert_eq!((legacy.policy.as_str(), legacy.elapsed_ms), (embedding::RETRIEVAL_POLICY, found["elapsed_ms"].as_u64().unwrap()));
    assert_eq!((missing.hit_count, missing.hits.len()), (0, 0));

    let zero = log(&mut engine, QueryLogRequest { zero_hits: true, ..Default::default() });
    assert_eq!((zero.total, queries(&zero)), (2, vec!["err_query_log_51", "absent_marker_77"]));
    let legacy_only = log(&mut engine, QueryLogRequest { command: Some("search".into()), ..Default::default() });
    assert_eq!(legacy_only.total, 2);
    assert!(legacy_only.entries.iter().all(|entry| entry.command == "search"));
    let zero_retrievals = log(&mut engine, QueryLogRequest { command: Some("retrieve".into()), zero_hits: true, ..Default::default() });
    assert_eq!(zero_retrievals.entries.iter().map(|entry| entry.id).collect::<Vec<_>>(), [pending.id]);

    // Cursor pages return every entry once, newest first; reading is never logged.
    let mut before = None;
    let mut paged = Vec::new();
    loop {
        let page = log(&mut engine, QueryLogRequest { before, limit: 3, ..Default::default() });
        assert_eq!(page.total, 4);
        paged.extend(page.entries.iter().map(|entry| entry.id));
        match page.next_before { Some(next) => before = Some(next), None => break }
    }
    assert_eq!(paged, page.entries.iter().map(|entry| entry.id).collect::<Vec<_>>());
    assert_eq!(log(&mut engine, QueryLogRequest::default()).total, 4);
}

#[test]
fn degraded_retrievals_are_logged_with_the_reason_from_the_response() {
    let directory = directory();
    let mut engine = open(directory.path());
    let id = add(&mut engine, "缓存击穿 err_degraded_log_63 时使用互斥锁");
    synchronize(&mut engine);
    // No embedding model in the data directory: retrieve falls back to full-text search.
    let mut request = RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: "err_degraded_log_63".into(), filter: Filter::default(), kind: None, limit: 5, keyword: false, exact: false, context: 0, rerank: None };
    let response = call(&mut engine, Operation::Retrieve { request: request.clone() });
    assert_eq!(response["hits"][0]["source_id"].as_str(), Some(id.as_str()));
    assert_eq!(response["degraded"], true);
    let reason = response["degraded_reason"].as_str().unwrap();
    assert!(reason.starts_with("model_unavailable"), "{reason}");
    request.keyword = true;
    let keyword = call(&mut engine, Operation::Retrieve { request });
    assert_eq!(keyword["degraded"], false);

    let page = log(&mut engine, QueryLogRequest::default());
    let [keyword_entry, degraded] = &page.entries[..] else { panic!("expected two entries") };
    assert_eq!((degraded.mode.as_str(), degraded.policy.as_str(), degraded.hit_count), ("default", "chunk-rrf-v3", 1));
    assert_eq!((degraded.degraded, degraded.degraded_reason.as_deref(), degraded.index_stale), (true, Some(reason), false));
    assert_eq!((keyword_entry.mode.as_str(), keyword_entry.degraded, keyword_entry.degraded_reason.as_deref()), ("keyword", false, None));
}

#[test]
fn query_log_files_from_the_first_schema_gain_the_new_columns() {
    let directory = directory();
    // The first query log schema, before degraded_reason and index_stale were recorded.
    let old = rusqlite::Connection::open(directory.path().join("query-log.sqlite3")).unwrap();
    old.execute_batch("CREATE TABLE kb_query_log(
 id INTEGER PRIMARY KEY AUTOINCREMENT,created_at_ms INTEGER NOT NULL,command TEXT NOT NULL,mode TEXT NOT NULL,
 query TEXT NOT NULL,filter TEXT NOT NULL,kind TEXT,request_limit INTEGER NOT NULL,hit_count INTEGER NOT NULL,
 hits TEXT NOT NULL,elapsed_ms INTEGER NOT NULL,policy TEXT NOT NULL,degraded INTEGER NOT NULL DEFAULT 0);").unwrap();
    old.execute("INSERT INTO kb_query_log(created_at_ms,command,mode,query,filter,kind,request_limit,hit_count,hits,elapsed_ms,policy,degraded)
        VALUES(?1,'retrieve','keyword','before migration','{\"project\":null,\"tags\":[]}',NULL,5,0,'[]',1,'chunk-keyword-v1',1)", [now_ms()]).unwrap();
    drop(old);
    let mut engine = open(directory.path());
    add(&mut engine, "after_migration_marker 迁移后写入");
    call(&mut engine, search("after_migration_marker"));
    let page = log(&mut engine, QueryLogRequest::default());
    assert_eq!(queries(&page), ["after_migration_marker", "before migration"]);
    let previous = &page.entries[1];
    assert_eq!((previous.degraded, previous.degraded_reason.as_deref(), previous.index_stale), (true, None, false));
    // Reopening does not try to add the columns again.
    drop(engine);
    let mut engine = open(directory.path());
    assert_eq!(log(&mut engine, QueryLogRequest::default()).total, 2);
}

#[test]
fn query_log_can_be_bounded_disabled_cleared_and_survives_restart() {
    let directory = directory();
    let mut engine = open(directory.path());
    add(&mut engine, "marker_bound 用于上限测试");
    let status = settings(&mut engine, QueryLogSettingsUpdate { max_entries: Some(3), ..Default::default() });
    assert_eq!(status.settings, QueryLogSettings { enabled: true, retention_days: 90, max_entries: 3 });
    for index in 0..5 { call(&mut engine, search(&format!("marker_bound {index}"))); }
    assert_eq!(queries(&log(&mut engine, QueryLogRequest::default())), ["marker_bound 4", "marker_bound 3", "marker_bound 2"]);

    // Entries beyond the retention period are removed by the next write.
    insert_expired(directory.path(), "expired before write");
    call(&mut engine, search("after retention"));
    assert_eq!(queries(&log(&mut engine, QueryLogRequest::default())), ["after retention", "marker_bound 4", "marker_bound 3"]);

    // Disabled: existing entries stay readable, new queries are not recorded.
    let status = settings(&mut engine, QueryLogSettingsUpdate { enabled: Some(false), ..Default::default() });
    assert_eq!((status.settings.enabled, status.stored_entries, status.removed_entries), (false, 3, 0));
    call(&mut engine, search("while disabled"));
    let page = log(&mut engine, QueryLogRequest::default());
    assert!(!page.settings.enabled);
    assert_eq!(queries(&page), ["after retention", "marker_bound 4", "marker_bound 3"]);

    // Settings persist; opening the database also applies retention.
    insert_expired(directory.path(), "expired before restart");
    drop(engine);
    let mut engine = open(directory.path());
    let page = log(&mut engine, QueryLogRequest::default());
    assert_eq!(page.settings, QueryLogSettings { enabled: false, retention_days: 90, max_entries: 3 });
    assert_eq!(queries(&page), ["after retention", "marker_bound 4", "marker_bound 3"]);

    let status = settings(&mut engine, QueryLogSettingsUpdate { clear: true, ..Default::default() });
    assert_eq!((status.settings.enabled, status.stored_entries, status.removed_entries), (false, 0, 3));
    settings(&mut engine, QueryLogSettingsUpdate { enabled: Some(true), retention_days: Some(30), ..Default::default() });
    call(&mut engine, search("resumed"));
    let page = log(&mut engine, QueryLogRequest::default());
    assert_eq!((page.settings.retention_days, queries(&page)), (30, vec!["resumed"]));

    for request in [QueryLogRequest { limit: 0, ..Default::default() }, QueryLogRequest { limit: 201, ..Default::default() },
        QueryLogRequest { before: Some(0), ..Default::default() }, QueryLogRequest { command: Some("ask".into()), ..Default::default() }] {
        assert_eq!(error_code(&mut engine, Operation::QueryLog { request }), "invalid_input");
    }
    for update in [QueryLogSettingsUpdate { retention_days: Some(0), ..Default::default() }, QueryLogSettingsUpdate { max_entries: Some(0), ..Default::default() }] {
        assert_eq!(error_code(&mut engine, Operation::QueryLogSettings { update }), "invalid_input");
    }
    assert_eq!(log(&mut engine, QueryLogRequest::default()).settings.retention_days, 30);
}

#[test]
fn log_is_added_to_existing_data_without_touching_the_main_database() {
    let directory = directory();
    drop(open(directory.path()));
    // A data directory from before the query log: only the main database exists.
    for name in ["query-log.sqlite3", "query-log.sqlite3-wal", "query-log.sqlite3-shm"] {
        let _ = std::fs::remove_file(directory.path().join(name));
    }
    let mut engine = open(directory.path());
    add(&mut engine, "data_version_marker 用于主库变更检测");
    let main = rusqlite::Connection::open(directory.path().join("knowledge.sqlite3")).unwrap();
    let version = || main.pragma_query_value(None, "data_version", |row| row.get::<_, i64>(0)).unwrap();
    let before = version();
    // The legacy search cache reloads whenever another connection commits to the main
    // database; recording a query must not cause that.
    call(&mut engine, search("data_version_marker"));
    call(&mut engine, search("missing_after_migration"));
    assert_eq!(version(), before);
    assert_eq!(queries(&log(&mut engine, QueryLogRequest::default())), ["missing_after_migration", "data_version_marker"]);
    // Control: a settings change is a main-database commit and is observed.
    settings(&mut engine, QueryLogSettingsUpdate { retention_days: Some(60), ..Default::default() });
    assert_ne!(version(), before);
    // Older binaries reject newer schema versions; the additive log must not bump it.
    assert_eq!(main.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0)).unwrap(), 3);
    let tables: i64 = main.query_row("SELECT count(*) FROM sqlite_master WHERE name='kb_query_log'", [], |row| row.get(0)).unwrap();
    assert_eq!(tables, 0);
}

struct Server(std::process::Child);
impl Drop for Server { fn drop(&mut self) { let _ = self.0.kill(); let _ = self.0.wait(); } }

#[test]
fn remote_rpc_exposes_only_the_read_only_query_log() {
    let directory = directory();
    let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let _server = Server(Command::new(env!("CARGO_BIN_EXE_zhishu")).arg("--data-dir").arg(directory.path())
        .args(["serve", "--bind", &format!("127.0.0.1:{port}")]).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap());
    let client = reqwest::blocking::Client::builder().timeout(Duration::from_secs(30)).build().unwrap();
    let base = format!("http://127.0.0.1:{port}");
    let deadline = Instant::now() + Duration::from_secs(60);
    while client.get(format!("{base}/health")).send().is_err() {
        assert!(Instant::now() < deadline, "server did not start");
        std::thread::sleep(Duration::from_millis(50));
    }
    let token = std::fs::read_to_string(directory.path().join("access-token")).unwrap();
    let rpc = |operation: Operation| -> Value {
        client.post(format!("{base}/api/v1/rpc")).bearer_auth(token.trim()).json(&Request::new(operation)).send().unwrap().json().unwrap()
    };
    let page = rpc(Operation::QueryLog { request: QueryLogRequest { zero_hits: true, ..Default::default() } });
    assert_eq!((page["status"].as_str(), page["data"]["settings"]["enabled"].as_bool()), (Some("ok"), Some(true)));
    let denied = rpc(Operation::QueryLogSettings { update: QueryLogSettingsUpdate { enabled: Some(false), clear: true, ..Default::default() } });
    assert_eq!((denied["status"].as_str(), denied["error"]["code"].as_str()), (Some("error"), Some("invalid_input")));
    let page = rpc(Operation::QueryLog { request: QueryLogRequest::default() });
    assert_eq!(page["data"]["settings"]["enabled"].as_bool(), Some(true));
}
