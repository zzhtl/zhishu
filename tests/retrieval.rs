//! Regression tests for retrieval correctness in the legacy experience search.
use zhishu::{embedding, model::*, store::{self, Store}};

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

#[test]
fn identifier_anchors_ignore_sentence_punctuation() {
    assert_eq!(store::identifier_anchors("How do I tune max_connections."), vec!["max_connections"]);
    assert_eq!(store::identifier_anchors("ERR_X: what does it mean?"), vec!["err_x"]);
    assert_eq!(store::identifier_anchors("call std::io::Read-, then foo_bar..."), vec!["foo_bar", "std::io::read"]);
    assert_eq!(store::identifier_anchors("::leading and trailing_:"), vec!["trailing_"]);
    assert!(store::identifier_anchors("plain words only.").is_empty());
}

#[test]
fn legacy_identifier_search_matches_identifiers_followed_by_punctuation() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let id = add(&mut store, "连接上限", "调整 max_connections = 200 后重启", None, 0.1);
    add(&mut store, "无关", "connections max 无关内容", None, 0.1);
    for query in ["怎么调整 max_connections.", "max_connections:"] {
        let hits = store.ranked_search(&request(query, SearchMode::Hybrid), &vector(1.0), embedding::threshold(query)).unwrap();
        assert_eq!(ids(&hits), vec![id.as_str()], "{query}");
    }
}

#[test]
fn hybrid_ranks_relevance_before_rating() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    // Both contain the exact query word, so both pass the gate independently.
    let relevant = add(&mut store, "队列", "kafkaconsumer 消费延迟：增加分区并调整拉取批量", None, 0.97);
    let rated = add(&mut store, "其他", "kafkaconsumer 日志格式说明", Some(100), 0.70);
    let hits = store.ranked_search(&request("kafkaconsumer", SearchMode::Hybrid), &vector(1.0), 0.88).unwrap();
    assert_eq!(ids(&hits), vec![relevant.as_str(), rated.as_str()]);
}

#[test]
fn low_ratings_rank_after_unrated_entries_of_equal_relevance() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let wrong = add(&mut store, "缓存", "缓存击穿时加互斥锁", Some(0), 0.95);
    let doubtful = add(&mut store, "缓存", "缓存击穿时加互斥锁", Some(29), 0.95);
    let unrated = add(&mut store, "缓存", "缓存击穿时加互斥锁", None, 0.95);
    let verified = add(&mut store, "缓存", "缓存击穿时加互斥锁", Some(30), 0.95);
    let expected = vec![verified.as_str(), unrated.as_str(), doubtful.as_str(), wrong.as_str()];
    for mode in [SearchMode::Hybrid, SearchMode::Semantic] {
        let hits = store.ranked_search(&request("缓存击穿", mode), &vector(1.0), 0.88).unwrap();
        assert_eq!(ids(&hits), expected, "{mode:?}");
    }
    assert_eq!(ids(&store.semantic_search(&request("缓存击穿", SearchMode::Semantic), &vector(1.0), 0.88).unwrap()), expected);
    assert_eq!(ids(&store.keyword_search(&request("缓存击穿", SearchMode::Keyword)).unwrap()), expected);
}

#[test]
fn keyword_mode_ranks_relevance_before_rating() {
    let dir = directory();
    let mut store = Store::open(&dir.path().join("db")).unwrap();
    let relevant = add(&mut store, "zookeeper 会话超时", "zookeeper 会话超时：检查 tickTime 与 zookeeper 心跳", None, 0.1);
    let padding = "无关背景说明。".repeat(80);
    let rated = add(&mut store, "运维记录", &format!("{padding} 顺带提到 zookeeper"), Some(100), 0.1);
    let hits = store.keyword_search(&request("zookeeper", SearchMode::Keyword)).unwrap();
    assert_eq!(ids(&hits), vec![relevant.as_str(), rated.as_str()]);
}
