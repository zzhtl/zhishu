//! Regression tests for the unified retrieval and its background index maintenance.
#![cfg(feature = "server")]
use std::time::{Duration, Instant};
use serde_json::Value;
use zhishu::{embedding, engine::Engine, knowledge::{GATE, Knowledge, PHRASE_MIN, QUALITY, types::{MatchQuality, RetrieveRequest}}, model::*, paths::Paths, protocol::*, store::Store};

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
    RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.into(), filter: Filter::default(), kind: None, limit, keyword: false, exact: false, context: 0, rerank: None }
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
        let mut knowledge = Knowledge::open(&paths).unwrap();
        // Maintenance runs at the first idle tick; the tests of its delays set their own.
        knowledge.set_maintenance_delays(0, 600_000);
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

    /// Runs background ticks for `duration`.
    fn tick_for(&mut self, duration: Duration) {
        let start = Instant::now();
        while start.elapsed() < duration {
            self.knowledge.tick(&self.store, None);
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn sql<T: rusqlite::types::FromSql>(&self, sql: &str) -> T {
        self.knowledge.db.connection.query_row(sql, [], |row| row.get(0)).unwrap()
    }

    /// Whether index maintenance has completed a run.
    fn maintained(&self) -> bool { self.sql::<i64>("SELECT count(*) FROM metadata WHERE key='knowledge_index_maintained_at'") == 1 }

    fn dirty(&self) -> u64 { self.knowledge.statistics().unwrap()["index_dirty_chunks"].as_u64().unwrap() }

    /// Asserts that maintenance has not started and that waiting for it is not background work.
    fn assert_waiting(&self, step: &str) {
        let status = self.knowledge.statistics().unwrap();
        assert!(!self.maintained() && status["index_maintenance"] == "idle" && status["index_dirty_chunks"].as_u64() > Some(0), "{step}: {status}");
        assert!(!self.knowledge.background_active() && !self.knowledge.has_background_work().unwrap(), "{step}: {status}");
    }

    /// Runs background ticks until maintenance has taken in every dirty chunk.
    fn tick_until_maintained(&mut self) {
        self.tick_until(|f| f.maintained() && f.dirty() == 0 && f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    }

    /// A retrieval without its timing.
    fn answer(&mut self, query: &str) -> Value {
        let mut value = self.retrieve(query, 10);
        value["elapsed_ms"] = Value::Null;
        value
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
    // One query loads the vector window and the full-text candidates; fusion needs no other.
    assert_eq!(stats.chunk_queries, 1, "{stats:?}");
}

#[test]
fn truncated_queries_admit_full_text_candidates_without_the_coverage_requirement() {
    let mut fixture = Fixture::new();
    let id = fixture.experience("pasted log", &[("upstream connection reset by peer", 0.2)]);
    // Most words of the query occur in no passage, so the only match covers little of it.
    let request = request("worker heartbeat delayed scheduler slot upstream connection reset", 5);
    let complete = fixture.knowledge.retrieve(&request, Some(&vector(1.0))).unwrap();
    assert!(complete.hits.is_empty());
    let truncated = fixture.knowledge.retrieve_with(&request, Some(&vector(1.0)), true).unwrap();
    assert_eq!(sources(&serde_json::to_value(truncated).unwrap()), vec![id]);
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
    // Above every semantic threshold of the gate, below the stale passages. Distinct texts:
    // identical passages of different sources would be listed as duplicates.
    let current: Vec<String> = (0..5).map(|i| fixture.experience(&format!("current {i}"), &[(format!("current passage {i}").as_str(), 0.95 - 0.01 * i as f32)])).collect();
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
fn passages_containing_every_identifier_rank_first() {
    // c19 of assets/retrieve-fixtures.json: the passage that names only one of the two
    // identifiers is more similar, the answering passage names both.
    let mut fixture = Fixture::new();
    let id = fixture.experience("运行时", &[("current_thread 运行时只有一个工作线程，适合测试", 0.95), ("current_thread 运行时里调用 block_in_place 会 panic，改用 spawn_blocking", 0.9)]);
    let retrieval = fixture.retrieve("block_in_place 能在 current_thread 运行时里用吗", 5);
    assert_eq!(sources(&retrieval), vec![id.clone(), id]);
    assert!(retrieval["hits"][0]["excerpt"].as_str().unwrap().contains("block_in_place"), "{retrieval}");
    // Versions and error codes are hard identifiers: one the source lacks excludes it.
    let gateway = fixture.experience("网关", &[("GW-1002 表示上游连接被重置，3.10.2 起会自动重试", 0.95)]);
    assert_eq!(sources(&fixture.retrieve("GW-1002 是什么原因", 5)), vec![gateway.clone()]);
    assert_eq!(sources(&fixture.retrieve("3.10.2 修复了什么", 5)), vec![gateway]);
    assert!(sources(&fixture.retrieve("GW-9999 是什么原因", 5)).is_empty());
    assert!(sources(&fixture.retrieve("3.11.0 修复了什么", 5)).is_empty());
}

/// Puts and indexes an experience with applicability, tags and a score. Its passage is
/// semantically unrelated to the test query vector, so only full-text matches find it.
fn rated_experience(fixture: &mut Fixture) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let body = "重启前先排空连接".to_owned();
    let chunks = vec![EmbeddedChunk { start: 0, end: body.len(), vector: vector(0.1) }];
    let input = ExperienceInput { title: "滚动发布".into(), body, applicability: "仅适用于 wombat 集群".into(), tags: vec!["GW-1002".into(), "kangaroo".into()],
        score: Some(80), score_reason: "线上验证".into(), ..Default::default() };
    fixture.store.put(&id, &input, None, &chunks, embedding::FINGERPRINT).unwrap();
    fixture.knowledge.refresh_experience(&id, &fixture.store).unwrap();
    id
}

/// Publishes a Markdown document through an import job whose passages already have their
/// embeddings (as a retried job does): a top section and its subsection. Returns the source ID.
fn markdown_document(fixture: &mut Fixture) -> String {
    let (job, version, source) = (uuid::Uuid::now_v7().to_string(), uuid::Uuid::now_v7().to_string(), uuid::Uuid::now_v7().to_string());
    let parts = ["# Wombat 手册\n概述\n", "## 安装\n执行 setup 脚本\n"];
    let body = parts.concat();
    let sections = [("Wombat 手册", 0, parts[0].len()), ("安装", parts[0].len(), body.len())];
    let locations: Vec<Value> = sections.iter().map(|(section, start, end)| serde_json::json!({"page":null,"section":section,"start":start,"end":end})).collect();
    let connection = &fixture.knowledge.db.connection;
    connection.execute("INSERT INTO kb_versions(id,source_id,kind,revision,title,project,tags,body,filename,media_type,original_path,locations,created_at_ms,chunk_count,text_bytes)
        VALUES(?1,?2,'document',1,'handbook','','[]',?3,'handbook.md','text/markdown',?4,?5,0,2,?6)",
        rusqlite::params![version, source, body, format!("sources/{job}.md"), Value::from(locations.clone()).to_string(), body.len() as i64]).unwrap();
    for (location, path) in locations.iter().zip([vec!["Wombat 手册"], vec!["Wombat 手册", "安装"]]) {
        let (start, end) = (location["start"].as_u64().unwrap() as usize, location["end"].as_u64().unwrap() as usize);
        connection.execute("INSERT INTO kb_chunks(version_id,text,location,vector,section_path) VALUES(?1,?2,?3,?4,?5)",
            rusqlite::params![version, &body[start..end], location.to_string(), zhishu::store::vector_bytes(&vector(0.1)), serde_json::to_string(&path).unwrap()]).unwrap();
    }
    connection.execute("INSERT INTO kb_jobs(id,source_id,filename,path,options,state,total,version_id,created_at_ms,updated_at_ms) VALUES(?1,?2,'handbook.md',?3,'{}','embedding',2,?4,0,0)",
        rusqlite::params![job, source, format!("sources/{job}.md"), version]).unwrap();
    fixture.tick_until(|f| f.knowledge.db.jobs(Some(&job)).unwrap()[0].state == "ready");
    source
}

#[test]
fn applicability_tags_and_heading_paths_are_indexed_and_cited() {
    let mut fixture = Fixture::new();
    let id = rated_experience(&mut fixture);
    // Words only in the applicability or the tags find the passage; a hard identifier may
    // occur only in the tags.
    for query in ["wombat 集群", "kangaroo", "GW-1002 怎么办"] { assert_eq!(sources(&fixture.retrieve(query, 5)), vec![id.clone()], "{query}"); }
    let retrieval = fixture.retrieve("kangaroo", 5);
    let hit = &retrieval["hits"][0];
    assert_eq!(hit["applicability"], "仅适用于 wombat 集群");
    assert_eq!(hit["score_reason"], "线上验证");
    assert_eq!(hit["updated_at_ms"], fixture.store.get(&id).unwrap().updated_at_ms);
    assert!(hit["section_path"].is_null(), "{hit}");
    // The subsection is found through the heading of its parent section.
    let document = markdown_document(&mut fixture);
    let retrieval = fixture.retrieve("wombat setup", 5);
    assert_eq!(sources(&retrieval), vec![document], "{retrieval}");
    let hit = &retrieval["hits"][0];
    assert_eq!(hit["section_path"], serde_json::json!(["Wombat 手册", "安装"]));
    assert!(hit["applicability"].is_null() && hit["score_reason"].is_null() && hit["updated_at_ms"].is_i64(), "{hit}");
}

#[test]
fn upgrade_fills_index_fields_and_rebuilds_in_the_background() {
    let mut fixture = Fixture::new();
    let id = rated_experience(&mut fixture);
    markdown_document(&mut fixture);
    // The database as the previous release left it: no index field columns, full-text rows
    // of the previous tokenizer policy.
    fixture.knowledge.db.connection.execute_batch("DROP INDEX kb_chunks_vector_policy; ALTER TABLE kb_chunks DROP COLUMN vector_policy;
        ALTER TABLE kb_chunks DROP COLUMN section_path; ALTER TABLE kb_versions DROP COLUMN applicability;
        UPDATE kb_chunks SET fts_policy=2; UPDATE metadata SET value='2' WHERE key='experience_fts_policy';").unwrap();
    let Fixture { _dir, paths, store, knowledge } = fixture;
    drop((store, knowledge));
    let store = Store::open(&paths.database()).unwrap();
    let mut fixture = Fixture { _dir, knowledge: Knowledge::open(&paths).unwrap(), paths, store };
    let backups: Vec<String> = std::fs::read_dir(fixture.paths.root.join("backups")).unwrap().map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned()).collect();
    assert!(backups.iter().any(|name| name.starts_with("before-index-v3-")), "{backups:?}");
    assert_eq!(fixture.sql::<String>("SELECT applicability FROM kb_versions WHERE kind='experience'"), "仅适用于 wombat 集群");
    assert_eq!(fixture.sql::<String>("SELECT group_concat(section_path,'|') FROM (SELECT section_path FROM kb_chunks WHERE section_path IS NOT NULL ORDER BY id)"),
        r#"["Wombat 手册"]|["Wombat 手册","安装"]"#);
    // Every passage waits for its full-text row and embedding; both count as pending.
    let pending = fixture.knowledge.retrieve(&request("kangaroo", 5), Some(&vector(1.0))).unwrap().indexing_pending;
    assert!(pending >= 6, "{pending}");
    assert_eq!(fixture.knowledge.statistics().unwrap()["vector_rebuild_pending"], 3);
    fixture.tick_until(|f| !f.knowledge.has_background_work().unwrap());
    assert_eq!(fixture.knowledge.db.rebuild_pending().unwrap(), 0);
    assert_eq!(sources(&fixture.retrieve("kangaroo", 5)), vec![id]);
    // Without the model the embeddings wait instead of keeping the daemon busy.
    let statistics = fixture.knowledge.statistics().unwrap();
    assert_eq!(statistics["vector_rebuild_pending"], 3, "{statistics}");
    assert_eq!(statistics["vector_rebuild_waiting_for_model"], true, "{statistics}");
    assert!(!fixture.knowledge.needs_model().unwrap());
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
    // Below 50 000 rows the table is scanned: no build, no recall check, nothing due.
    assert_eq!((index["mode"].as_str(), index["index_min_rows"].as_u64()), (Some("exact"), Some(50_000)), "{status}");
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

#[test]
fn queries_scan_exactly_until_the_table_reaches_the_index_threshold() {
    let mut fixture = Fixture::new();
    fixture.knowledge.set_min_index_rows(256);
    let target = fixture.experience("阈值", &[("threshold target passage", 0.9)]);
    for i in 0..26 {
        let texts: Vec<String> = (0..10).map(|j| format!("filler passage f{i}x{j}")).collect();
        let passages: Vec<(&str, f32)> = texts.iter().map(|text| (text.as_str(), 0.3)).collect();
        fixture.experience(&format!("filler {i}"), &passages);
    }
    let mode = |fixture: &Fixture| fixture.knowledge.statistics().unwrap()["vector_index"]["mode"].as_str().unwrap().to_owned();
    assert_eq!(mode(&fixture), "exact");
    assert_eq!(sources(&fixture.retrieve("threshold target", 5))[0], target);
    // Maintenance builds the index once the table has 256 rows. Without the embedding model
    // there are no question-like vectors, so the build has no recall check yet.
    fixture.tick_until(|f| mode(f) == "ivf" && f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    let status = fixture.knowledge.statistics().unwrap();
    let index = &status["vector_index"];
    assert_eq!((index["rows_at_build"].as_u64(), index["last_build_reason"].as_str()), (Some(261), Some("missing")), "{status}");
    assert!(index["sampled_recall_at_20"].is_null() && index["rebuild_pending"].is_null(), "{status}");
    assert_eq!(sources(&fixture.retrieve("threshold target", 5))[0], target);
}

#[test]
fn vector_versions_left_by_maintenance_are_deleted_once_they_have_aged() {
    let mut fixture = Fixture::new();
    fixture.knowledge.set_version_retention_ms(2_000);
    let target = fixture.experience("版本", &[("retention target passage", 0.9)]);
    for i in 0..5 { fixture.experience(&format!("versions {i}"), &[(&format!("filler passage v{i}"), 0.3)]); }
    let manifests = |fixture: &Fixture| std::fs::read_dir(fixture.paths.root.join("vectors/chunks.lance/_versions")).unwrap()
        .filter(|entry| entry.as_ref().unwrap().path().extension().is_some_and(|extension| extension == "manifest")).count();
    // Maintenance compacts the writes. The versions it replaced are younger than the retention,
    // so they stay until a later pruning.
    fixture.tick_until(|f| f.sql::<i64>("SELECT count(*) FROM metadata WHERE key='knowledge_index_maintained_at'") == 1
        && f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    assert!(manifests(&fixture) > 1);
    fixture.tick_until(|f| manifests(f) == 1);
    fixture.tick_until(|f| !f.knowledge.background_active());
    assert_eq!(manifests(&fixture), 1);
    assert_eq!(sources(&fixture.retrieve("retention target", 5))[0], target);
}

/// Dirty chunks wait until the vector table has had no writes for the quiet period: each
/// write restarts the wait, and waiting is not background work. Maintenance leaves the results
/// unchanged.
#[test]
fn index_maintenance_waits_until_the_vector_table_is_quiet() {
    let mut fixture = Fixture::new();
    fixture.knowledge.set_maintenance_delays(1_000, 600_000);
    fixture.experience("安静", &[("quiet target passage", 0.9)]);
    for i in 0..3 {
        fixture.tick_for(Duration::from_millis(400));
        fixture.assert_waiting(&format!("write {i}"));
        fixture.experience(&format!("quiet {i}"), &[(&format!("filler passage q{i}"), 0.3)]);
    }
    // 1.2 seconds after the first write, but the last one is new.
    let last_write = Instant::now();
    let before = fixture.answer("quiet target");
    fixture.tick_for(Duration::from_millis(400));
    fixture.assert_waiting("after the writes");
    fixture.tick_until_maintained();
    assert!(last_write.elapsed() >= Duration::from_millis(1_000), "maintained {:?} after the last write", last_write.elapsed());
    assert!(fixture.dirty() == 0 && fixture.answer("quiet target") == before);
}

/// 1024 dirty chunks start maintenance without waiting for a quiet vector table.
#[test]
fn index_maintenance_starts_at_once_with_1024_dirty_chunks() {
    let mut fixture = Fixture::new();
    fixture.knowledge.set_maintenance_delays(600_000, 600_000);
    let texts: Vec<String> = (0..1023).map(|i| format!("bulk passage b{i}")).collect();
    let passages: Vec<(&str, f32)> = texts.iter().map(|text| (text.as_str(), 0.3)).collect();
    fixture.experience("批量", &passages);
    fixture.tick_for(Duration::from_millis(1_200));
    fixture.assert_waiting("1023 dirty chunks");
    fixture.experience("批量目标", &[("bulk target passage", 0.9)]);
    assert_eq!(fixture.dirty(), 1024);
    assert!(fixture.knowledge.has_background_work().unwrap());
    let before = fixture.answer("bulk target");
    let start = Instant::now();
    fixture.tick_until_maintained();
    assert!(start.elapsed() < Duration::from_secs(30), "maintained after {:?}", start.elapsed());
    assert_eq!(fixture.answer("bulk target"), before);
}

/// A steady trickle of writes never leaves the vector table quiet; maintenance still starts
/// once the first dirty chunk has waited the longest delay, and again for the chunks written
/// while it ran.
#[test]
fn index_maintenance_starts_after_the_longest_delay_despite_a_trickle_of_writes() {
    let mut fixture = Fixture::new();
    fixture.knowledge.set_maintenance_delays(600_000, 1_500);
    fixture.experience("涓流", &[("trickle target passage", 0.9)]);
    let first_write = Instant::now();
    let mut writes = 0;
    while !fixture.maintained() {
        assert!(first_write.elapsed() < Duration::from_secs(30), "no maintenance after {writes} writes");
        if writes > 0 && first_write.elapsed() < Duration::from_millis(1_400) { fixture.assert_waiting(&format!("write {writes}")); }
        fixture.experience(&format!("trickle {writes}"), &[(&format!("filler passage t{writes}"), 0.3)]);
        writes += 1;
        fixture.tick_for(Duration::from_millis(100));
    }
    assert!(first_write.elapsed() >= Duration::from_millis(1_500), "maintained {:?} after the first write", first_write.elapsed());
    fixture.tick_until(|f| f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    // The writes made during the run wait the longest delay again; the quiet period is far off.
    if fixture.dirty() == 0 { fixture.experience("涓流结束", &[("filler passage end", 0.3)]); }
    let before = fixture.answer("trickle target");
    let dirty_at = Instant::now();
    fixture.tick_until_maintained();
    assert!(dirty_at.elapsed() < Duration::from_secs(30));
    assert_eq!(fixture.answer("trickle target"), before);
}

/// Retrieves on the read side of a daemon and on the writer; both answers, without timing.
fn read_and_write(fixture: &mut Fixture, reader: &mut Knowledge, query: &str) -> (Value, Value) {
    reader.begin_read().unwrap();
    let read = reader.retrieve(&request(query, 10), Some(&vector(1.0)));
    reader.end_read();
    let mut read = serde_json::to_value(read.unwrap()).unwrap();
    let mut written = fixture.retrieve(query, 10);
    read["elapsed_ms"] = Value::Null;
    written["elapsed_ms"] = Value::Null;
    (read, written)
}

/// The read side (`Knowledge::open_reader`) answers from its own SQLite connection and
/// vector-table handle. Each request sees every write committed before it began, vectors
/// included, and returns exactly what the writer returns.
#[test]
fn a_reader_returns_what_the_writer_returns_after_every_kind_of_write() {
    let mut fixture = Fixture::new();
    fixture.knowledge.set_version_retention_ms(1_000);
    let mut reader = Knowledge::open_reader(&fixture.paths, fixture.knowledge.visibility()).unwrap();
    let check = |fixture: &mut Fixture, reader: &mut Knowledge, step: &str| -> Vec<Vec<String>> {
        ["wombat burrows", "anything relevant"].into_iter().map(|query| {
            let (read, written) = read_and_write(fixture, reader, query);
            assert_eq!(read, written, "{step}: {query}");
            assert_eq!(read["degraded"], false, "{step}: {query}");
            sources(&read)
        }).collect()
    };
    // No vector table yet: the reader finds nothing, as the writer, which creates it empty.
    assert_eq!(check(&mut fixture, &mut reader, "empty"), vec![Vec::<String>::new(), Vec::new()]);
    let first = fixture.experience("wombat burrows", &[("wombat burrows are deep", 0.9), ("their tunnels connect chambers", 0.7)]);
    assert!(check(&mut fixture, &mut reader, "added")[0].contains(&first));
    let second = fixture.experience("unrelated title", &[("completely different words", 0.95)]);
    assert!(check(&mut fixture, &mut reader, "semantic")[1].contains(&second));
    let input = ExperienceInput { title: "wombat burrows".into(), body: "wombat burrows have one entrance".into(), ..Default::default() };
    let chunks = vec![EmbeddedChunk { start: 0, end: input.body.len(), vector: vector(0.88) }];
    fixture.store.put(&first, &input, Some(1), &chunks, embedding::FINGERPRINT).unwrap();
    fixture.knowledge.refresh_experience(&first, &fixture.store).unwrap();
    check(&mut fixture, &mut reader, "updated");
    fixture.store.delete(&second, 1).unwrap();
    fixture.knowledge.refresh_experience(&second, &fixture.store).unwrap();
    assert!(!check(&mut fixture, &mut reader, "deleted")[1].contains(&second));
    // Cleanup deletes the vectors of the removed versions, maintenance compacts the table, and
    // pruning deletes the versions the reader read before.
    fixture.tick_until(|f| f.sql::<i64>("SELECT count(*) FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE v.state='obsolete'") == 0
        && f.sql::<i64>("SELECT count(*) FROM metadata WHERE key='knowledge_index_maintained_at'") == 1
        && f.knowledge.statistics().unwrap()["index_maintenance"] == "idle");
    check(&mut fixture, &mut reader, "maintained");
    let manifests = |fixture: &Fixture| std::fs::read_dir(fixture.paths.root.join("vectors/chunks.lance/_versions")).unwrap()
        .filter(|entry| entry.as_ref().unwrap().path().extension().is_some_and(|extension| extension == "manifest")).count();
    fixture.tick_until(|f| manifests(f) == 1);
    assert!(check(&mut fixture, &mut reader, "pruned")[0].contains(&first));
    assert_eq!(reader.statistics().unwrap(), fixture.knowledge.statistics().unwrap());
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

/// `excerpt_chars` and `fields` only shrink the response: the same hits in the same order,
/// excerpts cut at character boundaries, and nothing else changed.
#[test]
fn retrieve_cuts_excerpts_and_selects_hit_fields_on_request() {
    let dir = directory();
    let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
    let long = "缓存击穿 cache stampede 时使用互斥锁。".repeat(20);
    put(&mut Store::open(&paths.database()).unwrap(), "缓存", &[(long.as_str(), 0.9), ("stampede", 0.5)]);
    let mut engine = Engine::open(paths).unwrap();
    let start = Instant::now();
    while engine.has_pending_work() {
        assert!(start.elapsed() < Duration::from_secs(60), "indexing did not finish");
        engine.background();
        std::thread::sleep(Duration::from_millis(5));
    }
    let base = RetrieveRequest { keyword: true, ..request("stampede", 5) };
    let call = |engine: &mut Engine, request: RetrieveRequest| match engine.handle(Request::new(Operation::Retrieve { request })).result {
        Outcome::Ok { mut data } => { data["elapsed_ms"] = Value::Null; data }
        Outcome::Error { error } => panic!("{}: {}", error.code, error.message),
    };
    let full = call(&mut engine, base.clone());
    let hits = full["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 2, "{full}");
    assert!(hits.iter().all(|hit| hit.get("excerpt_truncated").is_none()));

    let cut = call(&mut engine, RetrieveRequest { excerpt_chars: Some(12), ..base.clone() });
    for (whole, cut) in hits.iter().zip(cut["hits"].as_array().unwrap()) {
        let excerpt = whole["excerpt"].as_str().unwrap();
        let expected: String = excerpt.chars().take(12).collect();
        assert_eq!(cut["excerpt"], expected.as_str());
        assert_eq!(cut.get("excerpt_truncated").is_some(), excerpt.chars().count() > 12, "{cut}");
        let mut rest = cut.clone();
        rest["excerpt"] = whole["excerpt"].clone();
        rest.as_object_mut().unwrap().remove("excerpt_truncated");
        assert_eq!(&rest, whole);
    }
    assert_eq!(cut["hits"][0]["excerpt_truncated"], true);

    let fields = vec!["source_id".to_owned(), "excerpt".to_owned()];
    let selected = call(&mut engine, RetrieveRequest { fields: Some(fields), ..base.clone() });
    let mut expected = full.clone();
    for hit in expected["hits"].as_array_mut().unwrap() { hit.as_object_mut().unwrap().retain(|key, _| key == "source_id" || key == "excerpt"); }
    assert_eq!(selected, expected);

    for invalid in [RetrieveRequest { excerpt_chars: Some(0), ..base.clone() }, RetrieveRequest { fields: Some(Vec::new()), ..base.clone() },
        RetrieveRequest { fields: Some(vec!["body".into()]), ..base.clone() }] {
        assert!(matches!(engine.handle(Request::new(Operation::Retrieve { request: invalid })).result, Outcome::Error { ref error } if error.code == "invalid_input"));
    }
}

fn quality(retrieval: &Value) -> &str { retrieval["match_quality"].as_str().unwrap() }

/// English compounds match whether the question or the passage writes them as one word or as
/// two, in the default and the keyword retrieval; far in meaning, only the full text finds them.
#[test]
fn compounds_match_the_one_word_and_the_two_word_spelling() {
    let mut fixture = Fixture::new();
    let joined = fixture.experience("Runbook", &[("Rollback drills: restore the previous release", 0.3)]);
    let split = fixture.experience("Accounts", &[("Set up the user name before the first login", 0.3)]);
    assert_eq!(sources(&fixture.retrieve("how do I roll back a release", 10)), vec![joined.clone()]);
    assert_eq!(sources(&fixture.retrieve("username setup", 10)), vec![split.clone()]);
    let keyword = fixture.knowledge.retrieve(&RetrieveRequest { keyword: true, ..request("roll back the release", 10) }, None).unwrap();
    assert_eq!(keyword.hits.iter().map(|hit| hit.source_id.clone()).collect::<Vec<_>>(), vec![joined]);
}

/// A passage that contains a long stretch of the question word for word joins a third fusion
/// list, so it outranks a passage that is close in meaning but shares only a word; without
/// the list the passage close in meaning wins. Keyword retrieval has no phrase list.
#[test]
fn exact_phrases_outrank_passages_that_only_share_their_meaning() {
    let query = "客户端上传日志时提示非法的会话请求";
    assert_eq!(zhishu::lexical::Phrase::new(query).len(), 17);
    const { assert!(PHRASE_MIN <= 17) };
    let mut fixture = Fixture::new();
    // Far in meaning: a full-text candidate only, admitted because it holds every word.
    let phrase = fixture.experience("会话失效", &[("网关日志：客户端上传日志时提示非法的会话请求，重新登录后恢复", 0.3)]);
    // Close in meaning and sharing one word: first on the vector list, second on the full-text one.
    let close = fixture.experience("日志轮转", &[("日志轮转配置", 0.95)]);
    // Close in meaning only, so that the phrase passage is third on the vector list.
    let other = fixture.experience("磁盘清理", &[("磁盘空间清理", 0.94)]);
    assert_eq!(sources(&fixture.retrieve(query, 10)), vec![phrase.clone(), close.clone(), other.clone()]);
    let keyword = |fixture: &mut Fixture| {
        let retrieval = fixture.knowledge.retrieve(&RetrieveRequest { keyword: true, ..request(query, 10) }, None).unwrap();
        retrieval.hits.iter().map(|hit| (hit.source_id.clone(), hit.relevance)).collect::<Vec<_>>()
    };
    let with_phrases = keyword(&mut fixture);
    assert_eq!(with_phrases.iter().map(|(id, _)| id.clone()).collect::<Vec<_>>(), vec![phrase.clone()]);
    // The phrase passage holds all 17 symbols of the question: a minimum of 17 still counts,
    // 18 does not; 0 turns the list off. Keyword retrieval is the same either way.
    fixture.knowledge.set_phrase_min(17);
    assert_eq!(sources(&fixture.retrieve(query, 10)), vec![phrase.clone(), close.clone(), other.clone()]);
    fixture.knowledge.set_phrase_min(18);
    assert_eq!(sources(&fixture.retrieve(query, 10)), vec![close.clone(), phrase.clone(), other.clone()]);
    fixture.knowledge.set_phrase_min(0);
    assert_eq!(sources(&fixture.retrieve(query, 10)), vec![close, phrase, other]);
    assert_eq!(keyword(&mut fixture), with_phrases);
}

/// `match_quality` judges the best passage `retrieve` assembled: close enough in meaning
/// (`QUALITY.similarity`) or containing enough of the query's words (`QUALITY.coverage`) is a
/// strong match, anything else that passed the admission gates a weak one. `drop_weak`
/// withholds weak hits only and still says why the result is empty.
#[test]
fn match_quality_flags_weak_matches_and_drop_weak_withholds_only_them() {
    // Passes the experience gate for Chinese text but not the quality bar.
    let below = ((GATE.similarity("experience", false, false) + QUALITY.similarity) / 2.0) as f32;
    let mut fixture = Fixture::new();
    // No word in common with the query, so only the meaning counts.
    let related = fixture.experience("磁盘告警", &[("磁盘空间不足时清理日志", below)]);
    let query = "证书过期以后怎么续期";
    let dropping = RetrieveRequest { drop_weak: true, ..request(query, 10) };
    let weak = fixture.retrieve(query, 10);
    assert_eq!((quality(&weak), sources(&weak)), ("weak", vec![related.clone()]), "{weak}");
    assert_eq!(weak["hits"][0]["relative_score"], 1.0);
    let dropped = serde_json::to_value(fixture.knowledge.retrieve(&dropping, Some(&vector(1.0))).unwrap()).unwrap();
    assert_eq!((quality(&dropped), sources(&dropped)), ("weak", Vec::new()), "{dropped}");

    // One passage at the similarity bar makes the retrieval strong; drop_weak then keeps every hit.
    let close = fixture.experience("证书续期", &[("证书到期前在控制台续签", QUALITY.similarity as f32 + 0.002)]);
    let strong = fixture.retrieve(query, 10);
    assert_eq!((quality(&strong), sources(&strong)), ("strong", vec![close.clone(), related.clone()]), "{strong}");
    let kept = serde_json::to_value(fixture.knowledge.retrieve(&dropping, Some(&vector(1.0))).unwrap()).unwrap();
    assert_eq!(kept["hits"], strong["hits"]);
    // Relevance relative to the best hit, the same for every limit.
    let hits = strong["hits"].as_array().unwrap();
    let top = hits[0]["relevance"].as_f64().unwrap();
    for hit in hits { assert_eq!(hit["relative_score"].as_f64().unwrap(), hit["relevance"].as_f64().unwrap() / top); }
    assert!(hits[1]["relative_score"].as_f64().unwrap() < 1.0);
    let first = fixture.retrieve(query, 1);
    assert_eq!((quality(&first), &first["hits"][0]), ("strong", &hits[0]));

    // Nothing passes the gates: no hits.
    let mut fixture = Fixture::new();
    fixture.experience("无关", &[("内存泄漏排查", 0.5)]);
    let empty = fixture.retrieve(query, 10);
    assert_eq!((quality(&empty), sources(&empty)), ("none", Vec::new()), "{empty}");

    // A passage containing every word of the query is strong however far its meaning seems,
    // in the default and the keyword retrieval.
    let literal = fixture.experience("续期步骤", &[("证书过期以后怎么续期：在控制台续签", 0.2)]);
    let covered = fixture.retrieve(query, 10);
    assert_eq!((quality(&covered), sources(&covered)), ("strong", vec![literal.clone()]), "{covered}");
    let keyword = fixture.knowledge.retrieve(&RetrieveRequest { keyword: true, drop_weak: true, ..request(query, 10) }, None).unwrap();
    assert_eq!((keyword.match_quality, keyword.policy.as_str(), keyword.hits.len()), (MatchQuality::Strong, "chunk-keyword-v3", 1));
}
