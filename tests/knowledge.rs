//! Regression tests for the unified retrieval and its background index maintenance.
#![cfg(feature = "server")]
use serde_json::Value;
use zhishu::{embedding, knowledge::{Knowledge, types::RetrieveRequest}, model::*, paths::Paths, store::Store};

fn directory() -> tempfile::TempDir {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

fn vector(similarity: f32) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = similarity;
    vector[1] = (1.0 - similarity * similarity).sqrt();
    vector
}

fn request(query: &str, limit: usize) -> RetrieveRequest {
    RetrieveRequest { query: query.into(), filter: Filter::default(), kind: None, limit, keyword: false, exact: false }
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
    let current: Vec<String> = (0..5).map(|i| fixture.experience(&format!("current {i}"), &[("current passage", 0.9 - 0.01 * i as f32)])).collect();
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
