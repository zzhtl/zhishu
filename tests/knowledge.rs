//! Regression tests for the unified retrieval and its background index maintenance.
#![cfg(feature = "server")]
use std::time::{Duration, Instant};
use serde_json::Value;
use zhishu::{embedding, engine::Engine, knowledge::{Knowledge, types::RetrieveRequest}, model::*, paths::Paths, protocol::*, store::Store};

fn directory() -> tempfile::TempDir {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

thread_local! { static AXIS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }

/// A unit vector with the given cosine similarity to the query vector `vector(1.0)`. The rest of
/// its length points along an axis of its own (per test thread), so two passages are only as
/// alike as their similarities imply and are not mistaken for near duplicates of each other.
fn vector(similarity: f32) -> Vec<f32> {
    let axis = AXIS.with(|axis| { axis.set(axis.get() % (DIMENSIONS - 1) + 1); axis.get() });
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = similarity;
    vector[axis] = (1.0 - similarity * similarity).sqrt();
    vector
}

fn request(query: &str, limit: usize) -> RetrieveRequest {
    RetrieveRequest { query: query.into(), filter: Filter::default(), kind: None, limit, keyword: false, exact: false, context: 0 }
}

/// Puts an experience whose body is the given passages, one chunk (with its similarity to
/// the query vector `vector(1.0)`) per passage. Returns the experience ID.
fn put(store: &mut Store, title: &str, passages: &[(&str, f32)]) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let mut body = String::new();
    let mut chunks = Vec::new();
    for (text, similarity) in passages {
        if !body.is_empty() { body.push('\n'); }
        chunks.push(EmbeddedChunk { start: body.len(), end: body.len() + text.len(), vector: vector(*similarity) });
        body.push_str(text);
    }
    let input = ExperienceInput { title: title.into(), body, ..Default::default() };
    store.put(&id, &input, None, &chunks, embedding::FINGERPRINT).unwrap();
    id
}

struct Fixture { _dir: tempfile::TempDir, paths: Paths, store: Store, knowledge: Knowledge }

impl Fixture {
    fn new() -> Self {
        let dir = directory();
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        let store = Store::open(&paths.database()).unwrap();
        let knowledge = Knowledge::open(&paths).unwrap();
        Self { _dir: dir, paths, store, knowledge }
    }

    fn experience(&mut self, title: &str, passages: &[(&str, f32)]) -> String {
        let id = put(&mut self.store, title, passages);
        self.knowledge.refresh_experience(&id, &self.store).unwrap();
        id
    }

    fn retrieve(&mut self, query: &str, limit: usize) -> Value {
        serde_json::to_value(self.knowledge.retrieve(&request(query, limit), Some(&vector(1.0))).unwrap()).unwrap()
    }

    /// Runs background ticks until `done` holds; panics after 60 seconds.
    fn tick_until(&mut self, mut done: impl FnMut(&mut Self) -> bool) {
        let start = Instant::now();
        while !done(self) {
            assert!(start.elapsed() < Duration::from_secs(60), "background work did not reach the expected state");
            self.knowledge.tick(&self.store, None);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn sql<T: rusqlite::types::FromSql>(&self, sql: &str) -> T {
        self.knowledge.db.connection.query_row(sql, [], |row| row.get(0)).unwrap()
    }
}

fn sources(retrieval: &Value) -> Vec<String> {
    retrieval["hits"].as_array().unwrap().iter().map(|hit| hit["source_id"].as_str().unwrap().to_owned()).collect()
}

#[test]
fn retrieve_keeps_semantic_hits_for_english_queries_with_curly_quotes() {
    let mut fixture = Fixture::new();
    let id = fixture.experience("资源耗尽", &[("数据库资源耗尽时的处理办法", 0.8)]);
    for query in ["Why doesn’t the pool recover?", "Why doesn't the pool recover？", "pool — why no recovery"] {
        assert_eq!(sources(&fixture.retrieve(query, 5)), vec![id.clone()], "{query}");
    }
}

#[test]
fn vector_window_stops_at_the_threshold_and_keeps_the_same_results() {
    let mut fixture = Fixture::new();
    let relevant: Vec<String> = (0..20).map(|i| {
        let text = format!("relevant passage r{i}");
        fixture.experience(&format!("relevant {i}"), &[(text.as_str(), 0.95 - 0.001 * i as f32)])
    }).collect();
    let mut lexical = String::new();
    for i in 0..24 {
        let texts: Vec<String> = (0..10).map(|j| format!("background passage n{i}x{j}")).collect();
        let mut passages: Vec<(&str, f32)> = texts.iter().enumerate().map(|(j, text)| (text.as_str(), 0.3 + 0.001 * (i * 10 + j) as f32)).collect();
        // The only full-text match sits far below the threshold, behind 240 other passages.
        if i == 0 { passages[0] = ("zebrafish background passage", 0.2); }
        let id = fixture.experience(&format!("background {i}"), &passages);
        if i == 0 { lexical = id; }
    }
    let retrieval = fixture.retrieve("zebrafish", 10);
    // The full-text match keeps the vector rank a 400-wide window gave it (position 21).
    let mut expected = vec![lexical];
    expected.extend(relevant.into_iter().take(9));
    assert_eq!(sources(&retrieval), expected);
    let first = &retrieval["hits"][0];
    assert!((first["relevance"].as_f64().unwrap() - (1.0 / 61.0 + 1.0 / 81.0)).abs() < 1e-12);
    assert!((first["semantic_similarity"].as_f64().unwrap() - 0.2).abs() < 1e-3);
    let stats = fixture.knowledge.last_retrieve_stats();
    assert_eq!(stats.vector_rounds, 1, "{stats:?}");
    assert_eq!(stats.chunk_queries, 2, "{stats:?}");
}

#[test]
fn vector_window_still_widens_past_filtered_passages() {
    let mut fixture = Fixture::new();
    let mut stale = Vec::new();
    for i in 0..10 {
        let texts: Vec<String> = (0..10).map(|j| format!("outdated passage s{i}x{j}")).collect();
        let passages: Vec<(&str, f32)> = texts.iter().map(|text| (text.as_str(), 0.99)).collect();
        stale.push(fixture.experience(&format!("stale {i}"), &passages));
    }
    // A newer revision that is not yet indexed makes the 100 most similar passages stale.
    for id in &stale {
        let input = ExperienceInput { title: "corrected".into(), body: "corrected text".into(), ..Default::default() };
        let chunks = vec![EmbeddedChunk { start: 0, end: input.body.len(), vector: vector(0.1) }];
        fixture.store.put(id, &input, Some(1), &chunks, embedding::FINGERPRINT).unwrap();
    }
    // Distinct texts: identical passages of different sources would be listed as duplicates.
    let current: Vec<String> = (0..5).map(|i| fixture.experience(&format!("current {i}"), &[(format!("current passage {i}").as_str(), 0.9 - 0.01 * i as f32)])).collect();
    assert_eq!(sources(&fixture.retrieve("anything relevant", 10)), current);
    assert_eq!(fixture.knowledge.last_retrieve_stats().vector_rounds, 2);
}

#[test]
fn retrieve_identifier_anchors_ignore_sentence_punctuation() {
    let mut fixture = Fixture::new();
    let tuning = fixture.experience("连接上限", &[("调整 max_connections = 200 后重启", 0.95)]);
    let missing = fixture.experience("配置缺失", &[("ERR_X 表示配置缺失", 0.95)]);
    assert_eq!(sources(&fixture.retrieve("怎么调整 max_connections.", 5)), vec![tuning]);
    assert_eq!(sources(&fixture.retrieve("ERR_X: 是什么意思", 5)), vec![missing]);
}

#[test]
fn retrieve_identifier_anchor_may_occur_elsewhere_in_the_source() {
    let mut fixture = Fixture::new();
    let id = fixture.experience("连接池", &[("参数 pool_size_limit 的背景介绍", 0.3), ("连接耗尽时应提高上限并重启服务", 0.95)]);
    let retrieval = fixture.retrieve("pool_size_limit 应该调多大", 5);
    assert_eq!(sources(&retrieval), vec![id.clone(), id]);
    let starts: Vec<u64> = retrieval["hits"].as_array().unwrap().iter().map(|hit| hit["location"]["start"].as_u64().unwrap()).collect();
    assert!(starts.iter().any(|start| *start > 0), "the answering passage without the identifier is missing: {retrieval}");
    // An identifier that occurs nowhere in the source still excludes it.
    assert!(sources(&fixture.retrieve("pool_size_unknown 应该调多大", 5)).is_empty());
}

#[test]
fn unusable_vector_index_degrades_to_full_text_search() {
    let mut fixture = Fixture::new();
    let id = fixture.experience("缓存", &[("cache stampede 时使用互斥锁", 0.9)]);
    let normal = fixture.retrieve("stampede", 5);
    assert_eq!(normal["degraded"], false);
    assert!(normal["degraded_reason"].is_null());
    let Fixture { _dir, paths, store, knowledge } = fixture;
    drop(knowledge);
    std::fs::remove_dir_all(paths.root.join("vectors")).unwrap();
    std::fs::write(paths.root.join("vectors"), b"not a vector index").unwrap();
    let mut fixture = Fixture { _dir, knowledge: Knowledge::open(&paths).unwrap(), paths, store };
    let degraded = fixture.retrieve("stampede", 5);
    assert_eq!(sources(&degraded), vec![id]);
    assert_eq!(degraded["degraded"], true);
    assert!(degraded["degraded_reason"].as_str().unwrap().starts_with("vector_index_unavailable"), "{degraded}");
}

#[test]
fn missing_model_degrades_retrieve_to_full_text_search() {
    let dir = directory();
    let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
    let id = put(&mut Store::open(&paths.database()).unwrap(), "缓存", &[("cache stampede 时使用互斥锁", 0.9)]);
    let mut engine = Engine::open(paths).unwrap();
    let start = Instant::now();
    while engine.has_pending_work() {
        assert!(start.elapsed() < Duration::from_secs(60), "indexing did not finish");
        engine.background();
        std::thread::sleep(Duration::from_millis(5));
    }
    let retrieve = |engine: &mut Engine, keyword: bool| {
        let mut request = request("stampede", 5);
        request.keyword = keyword;
        match engine.handle(Request::new(Operation::Retrieve { request })).result {
            Outcome::Ok { data } => data,
            Outcome::Error { error } => panic!("retrieve failed: {error}"),
        }
    };
    let keyword = retrieve(&mut engine, true);
    assert_eq!(sources(&keyword), vec![id.clone()]);
    assert_eq!(keyword["degraded"], false);
    let degraded = retrieve(&mut engine, false);
    assert_eq!(sources(&degraded), vec![id]);
    assert_eq!(degraded["degraded"], true);
    assert!(degraded["degraded_reason"].as_str().unwrap().starts_with("model_unavailable"), "{degraded}");
    // The legacy search keeps its contract: semantic modes report the missing model.
    let search = Request::new(Operation::Search { request: SearchRequest { query: "stampede".into(), mode: SearchMode::Hybrid, limit: 5, filter: Filter::default() } });
    assert!(matches!(engine.handle(search).result, Outcome::Error { ref error } if error.code == "model_unavailable"));
}

fn lance_rows(paths: &Paths, ids: &[i64]) -> usize {
    let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    runtime.block_on(async {
        let db = lancedb::connect(paths.root.join("vectors").to_str().unwrap()).execute().await.unwrap();
        let table = db.open_table("chunks").execute().await.unwrap();
        let ids = ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        table.count_rows(Some(format!("id IN ({ids})"))).await.unwrap()
    })
}

#[test]
fn failed_import_chunks_leave_the_indexes_and_return_on_retry() {
    let mut fixture = Fixture::new();
    // Something must exist in the vector index before the job runs.
    fixture.experience("其他", &[("unrelated passage", 0.1)]);
    let (job, version, source) = (uuid::Uuid::now_v7().to_string(), uuid::Uuid::now_v7().to_string(), uuid::Uuid::now_v7().to_string());
    let passages: Vec<String> = (0..8).map(|i| format!("quokka handbook section {i}\n")).collect();
    let body = passages.concat();
    let connection = &fixture.knowledge.db.connection;
    connection.execute("INSERT INTO kb_versions(id,source_id,kind,revision,title,project,tags,body,filename,media_type,original_path,created_at_ms,chunk_count,text_bytes)
        VALUES(?1,?2,'document',1,'handbook','','[]',?3,'handbook.md','text/markdown',?4,0,8,?5)",
        rusqlite::params![version, source, body, format!("sources/{job}.md"), body.len() as i64]).unwrap();
    let mut start = 0;
    let mut chunk_ids = Vec::new();
    for (index, passage) in passages.iter().enumerate() {
        let location = serde_json::json!({"page":null,"section":null,"start":start,"end":start + passage.len()}).to_string();
        // The model is unavailable: the second batch of four passages cannot be embedded.
        let embedding = (index < 4).then(|| zhishu::store::vector_bytes(&vector(0.9)));
        connection.execute("INSERT INTO kb_chunks(version_id,text,location,vector) VALUES(?1,?2,?3,?4)", rusqlite::params![version, passage, location, embedding]).unwrap();
        chunk_ids.push(connection.last_insert_rowid());
        start += passage.len();
    }
    connection.execute("INSERT INTO kb_jobs(id,source_id,filename,path,options,state,total,version_id,created_at_ms,updated_at_ms) VALUES(?1,?2,'handbook.md',?3,'{}','embedding',8,?4,0,0)",
        rusqlite::params![job, source, format!("sources/{job}.md"), version]).unwrap();
    let list = chunk_ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
    let fts = format!("SELECT count(*) FROM kb_fts WHERE rowid IN ({list})");
    fixture.tick_until(|f| f.knowledge.db.jobs(Some(&job)).unwrap()[0].state == "failed");
    let job_state = fixture.knowledge.db.jobs(Some(&job)).unwrap().remove(0);
    assert!(job_state.error.unwrap().contains("model"), "unexpected failure");
    fixture.tick_until(|f| !f.knowledge.has_background_work().unwrap());
    assert_eq!(lance_rows(&fixture.paths, &chunk_ids), 0, "failed import chunks remain in the vector index");
    assert_eq!(fixture.sql::<i64>(&fts), 0, "failed import chunks remain in the full-text index");
    assert!(sources(&fixture.retrieve("quokka", 5)).is_empty());
    // A retry, once the embeddings are available, publishes every chunk again.
    for id in &chunk_ids[4..] {
        fixture.knowledge.db.connection.execute("UPDATE kb_chunks SET vector=?2 WHERE id=?1", rusqlite::params![id, zhishu::store::vector_bytes(&vector(0.9))]).unwrap();
    }
    fixture.knowledge.db.retry(&job).unwrap();
    fixture.tick_until(|f| f.knowledge.db.jobs(Some(&job)).unwrap()[0].state == "ready");
    assert_eq!(lance_rows(&fixture.paths, &chunk_ids), 8);
    assert_eq!(fixture.sql::<i64>(&fts), 8);
    assert_eq!(sources(&fixture.retrieve("quokka", 5)), vec![source.clone(), source.clone(), source]);
}

#[cfg(unix)]
fn set_writable(path: &std::path::Path, writable: bool) {
    use std::os::unix::fs::PermissionsExt;
    for entry in std::fs::read_dir(path).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_dir() { set_writable(&entry.path(), writable); }
    }
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(if writable { 0o755 } else { 0o555 })).unwrap();
}

#[cfg(unix)]
#[test]
fn failed_index_maintenance_backs_off_and_recovers() {
    let mut fixture = Fixture::new();
    // Separate writes create several fragments, so compaction has to write new files.
    for i in 0..3 { fixture.experience(&format!("条目 {i}"), &[("maintenance passage", 0.5)]); }
    let vectors = fixture.paths.root.join("vectors");
    set_writable(&vectors, false);
    let status = |fixture: &Fixture| fixture.knowledge.statistics().unwrap();
    let wait_for_failure = |fixture: &mut Fixture, failures: i64| {
        fixture.tick_until(|f| f.knowledge.statistics().unwrap()["index_maintenance_failures"] == failures);
        let now = zhishu::model::now_ms();
        let value = status(fixture);
        assert_eq!(value["index_maintenance"], "failed");
        assert!(value["index_maintenance_error"].as_str().is_some_and(|error| !error.is_empty()), "{value}");
        // Waiting for a retry is not background work: an idle daemon may exit.
        assert!(!fixture.knowledge.background_active(), "{value}");
        assert!(!fixture.knowledge.has_background_work().unwrap());
        value["index_maintenance_retry_at_ms"].as_i64().unwrap() - now
    };
    let delay = wait_for_failure(&mut fixture, 1);
    assert!((55_000..=60_000).contains(&delay), "first retry in {delay} ms");
    // No retry happens before the retry time.
    for _ in 0..5 { std::thread::sleep(Duration::from_millis(25)); fixture.knowledge.tick(&fixture.store, None); }
    assert_eq!(status(&fixture)["index_maintenance"], "failed");
    let due = "UPDATE metadata SET value='0' WHERE key='knowledge_index_retry_at'";
    fixture.knowledge.db.connection.execute(due, []).unwrap();
    let delay = wait_for_failure(&mut fixture, 2);
    assert!((115_000..=120_000).contains(&delay), "second retry in {delay} ms");
    set_writable(&vectors, true);
    fixture.knowledge.db.connection.execute(due, []).unwrap();
    fixture.tick_until(|f| f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    let value = status(&fixture);
    assert_eq!(value["index_maintenance_failures"], 0);
    assert!(value["index_maintenance_error"].is_null() && value["index_maintenance_retry_at_ms"].is_null(), "{value}");
    assert_eq!(value["index_dirty_chunks"], 0);
    fixture.tick_until(|f| !f.knowledge.background_active());
}

#[test]
fn index_status_reports_the_vector_index_and_old_indexes_are_recorded_once() {
    let mut fixture = Fixture::new();
    let id = fixture.experience("索引状态", &[("vector index status passage", 0.9), ("second passage", 0.2)]);
    let status = fixture.knowledge.statistics().unwrap();
    let index = &status["vector_index"];
    assert_eq!(index["rows_now"], 2, "{status}");
    // Below 1024 rows the table is scanned: no build, no recall check, nothing due.
    for field in ["rows_at_build", "partitions", "nprobes", "last_build_ms", "last_build_reason", "sampled_recall_at_20", "rebuild_pending"] {
        assert!(index[field].is_null(), "{field}: {status}");
    }
    fixture.tick_until(|f| !f.knowledge.background_active());

    // A vector table written before the index state was recorded is maintained once on
    // start, and the queued maintenance counts as background work until it has run.
    fixture.knowledge.db.connection.execute("DELETE FROM metadata WHERE key='knowledge_vector_index'", []).unwrap();
    fixture.knowledge = Knowledge::open(&fixture.paths).unwrap();
    assert_eq!(fixture.knowledge.statistics().unwrap()["index_maintenance"], "queued");
    assert!(fixture.knowledge.has_background_work().unwrap());
    fixture.tick_until(|f| f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    assert_eq!(fixture.sql::<i64>("SELECT count(*) FROM metadata WHERE key='knowledge_vector_index'"), 1);
    fixture.tick_until(|f| !f.knowledge.background_active());
    assert!(!fixture.knowledge.has_background_work().unwrap());
    assert_eq!(sources(&fixture.retrieve("vector index status", 5))[0], id);
}

fn model_directory() -> std::path::PathBuf {
    std::env::var_os("ZHISHU_MODEL_DIR").map_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model"), Into::into)
}

#[cfg(unix)]
#[test]
#[ignore = "requires the pinned model in ZHISHU_MODEL_DIR or .local/validation/model"]
fn long_queries_search_vectors_with_the_model_window_and_full_text_with_everything() {
    let dir = directory();
    let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
    std::os::unix::fs::symlink(model_directory().canonicalize().unwrap(), paths.model()).unwrap();
    let mut engine = Engine::open(paths).unwrap();
    let call = |engine: &mut Engine, operation: Operation| engine.handle(Request::new(operation)).result;
    let id = uuid::Uuid::now_v7().to_string();
    let input = ExperienceInput { title: "上游连接被重置".into(), body: "upstream 返回 connection reset by peer 时，检查连接池上限和空闲超时，并为重试设置退避。".into(), ..Default::default() };
    assert!(matches!(call(&mut engine, Operation::Add { id: id.clone(), input }), Outcome::Ok { .. }));
    let start = Instant::now();
    while engine.has_pending_work() {
        assert!(start.elapsed() < Duration::from_secs(60), "indexing did not finish");
        engine.background();
        std::thread::sleep(Duration::from_millis(5));
    }
    // A pasted log far beyond the 512-token window; the decisive words are at its end.
    let query = format!("{}最后一行：upstream connection reset by peer", "WARN worker heartbeat delayed while waiting for scheduler slot\n".repeat(120));
    let Outcome::Ok { data } = call(&mut engine, Operation::Retrieve { request: request(&query, 5) }) else { panic!("long query failed") };
    assert_eq!(sources(&data), vec![id]);
    assert_eq!(data["degraded"], true);
    assert!(data["degraded_reason"].as_str().unwrap().starts_with("query_truncated"), "{data}");
    let Outcome::Ok { data } = call(&mut engine, Operation::Retrieve { request: request("upstream connection reset", 5) }) else { panic!("short query failed") };
    assert_eq!(data["degraded"], false);
    // The legacy search keeps rejecting queries beyond the model window.
    let search = Operation::Search { request: SearchRequest { query, mode: SearchMode::Hybrid, limit: 5, filter: Filter::default() } };
    assert!(matches!(call(&mut engine, search), Outcome::Error { ref error } if error.code == "invalid_input"));
}
