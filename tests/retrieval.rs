//! Regression tests for retrieval correctness in the legacy experience search.
use zhishu::{embedding, model::*, store::Store};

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

fn add(store: &mut Store, title: &str, body: &str, score: Option<u8>, similarity: f32) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let input = ExperienceInput { title: title.into(), body: body.into(), score, ..Default::default() };
    let chunks = vec![EmbeddedChunk { start: 0, end: body.len(), vector: vector(similarity) }];
    store.put(&id, &input, None, &chunks, embedding::FINGERPRINT).unwrap();
    id
}

fn request(query: &str, mode: SearchMode) -> SearchRequest {
    SearchRequest { query: query.into(), mode, limit: 5, filter: Filter::default() }
}

fn ids(hits: &[SearchHit]) -> Vec<&str> { hits.iter().map(|hit| hit.experience.id.as_str()).collect() }

#[test]
fn typographic_punctuation_does_not_raise_the_threshold_of_latin_queries() {
    for query in ["What’s the server’s retry policy?", "How do I fix this？", "retry policy — exponential backoff",
        "“connection refused” after deploy", "ＥＲＲＯＲ code ４２", "Pourquoi le café échoue-t-il?"] {
        assert_eq!(embedding::threshold(query), embedding::ASCII_THRESHOLD, "{query}");
    }
    for query in ["连接池耗尽怎么办", "SQLite 提示 database is locked 怎么解决", "TLS 证书", "不存在的函数 foobar_unknown_923",
        "收到 Too Many Requests 和 Retry-After 后怎样安排下一次请求", "データベースの接続", "Почему не работает сервер"] {
        assert_eq!(embedding::threshold(query), embedding::THRESHOLD, "{query}");
    }
}

#[test]
fn fixture_queries_keep_their_calibrated_thresholds() {
    // Thresholds were calibrated with an ASCII/non-ASCII split; every labelled query must
    // stay on the gate it was calibrated with.
    let fixture: serde_json::Value = serde_json::from_str(include_str!("../assets/retrieval-fixtures.json")).unwrap();
    let mut checked = 0;
    for section in ["calibration", "evaluation", "regression"] {
        for query in fixture[section].as_array().unwrap() {
            let query = query["query"].as_str().unwrap();
            let calibrated = if query.is_ascii() { embedding::ASCII_THRESHOLD } else { embedding::THRESHOLD };
            assert_eq!(embedding::threshold(query), calibrated, "{query}");
            checked += 1;
        }
    }
    assert!(checked > 60);
}

#[test]
fn legacy_search_keeps_semantic_hits_for_english_queries_with_curly_quotes() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let id = add(&mut store, "资源耗尽", "数据库资源耗尽时的处理办法", None, 0.8);
    for query in ["Why doesn’t the pool recover?", "Why doesn't the pool recover？"] {
        let request = request(query, SearchMode::Hybrid);
        let hits = store.ranked_search(&request, &vector(1.0), embedding::threshold(query)).unwrap();
        assert_eq!(ids(&hits), vec![id.as_str()], "{query}");
    }
}
