//! Reranking of `retrieve`: degradation without a model, reordering and the relevance gate
//! with a test scorer, query logging, and the limit-prefix property the reranker relies on.
//! Tests that need the real model are ignored; run them with
//! `ZHISHU_RERANK_MODEL_DIR=<dir> cargo test --test rerank -- --ignored`.
#![cfg(feature = "server")]
use std::{path::{Path, PathBuf}, time::{Duration, Instant}};
use serde_json::Value;
use zhishu::{embedding, engine::Engine, knowledge::{Knowledge, types::*}, model::*, paths::Paths, protocol::*,
    rerank::{self, Reranker, Scorer}, store::Store};

fn directory() -> tempfile::TempDir {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

fn vector(similarity: f32) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = similarity;
    vector[1] = (1.0 - similarity * similarity).sqrt();
    vector
}

thread_local! { static AXIS: std::cell::Cell<usize> = const { std::cell::Cell::new(1) }; }

/// Like `vector`, but every call puts the remainder on another axis. Passages built this way
/// are not near duplicates of each other (cosine > 0.97), which `vector` passages of
/// different sources are, so retrieve would list them under the best hit's `duplicates`.
fn distinct_vector(similarity: f32) -> Vec<f32> {
    let axis = AXIS.with(|axis| { axis.set(axis.get() % (DIMENSIONS - 1) + 1); axis.get() });
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = similarity;
    vector[axis] = (1.0 - similarity * similarity).sqrt();
    vector
}

fn request(query: &str, limit: usize, rerank: Option<bool>) -> RetrieveRequest {
    RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.into(), filter: Filter::default(), kind: None, limit, keyword: false, exact: false, context: 0, rerank }
}

/// Puts an experience with explicit chunk ranges (which may overlap) and similarities;
/// `distinct` embeds the chunks with `distinct_vector` instead of `vector`.
fn put(store: &mut Store, title: &str, body: &str, chunks: &[(usize, usize, f32)], distinct: bool) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let input = ExperienceInput { title: title.into(), body: body.into(), ..Default::default() };
    let embed = if distinct { distinct_vector } else { vector };
    let chunks: Vec<_> = chunks.iter().map(|(start, end, similarity)| EmbeddedChunk { start: *start, end: *end, vector: embed(*similarity) }).collect();
    store.put(&id, &input, None, &chunks, embedding::FINGERPRINT).unwrap();
    id
}

struct Fixture { _dir: tempfile::TempDir, store: Store, knowledge: Knowledge, distinct: bool }

impl Fixture {
    fn new() -> Self {
        let dir = directory();
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        let store = Store::open(&paths.database()).unwrap();
        let knowledge = Knowledge::open(&paths).unwrap();
        Self { _dir: dir, store, knowledge, distinct: false }
    }

    /// A fixture whose passages are embedded with `distinct_vector`.
    fn distinct() -> Self { Self { distinct: true, ..Self::new() } }

    fn experience(&mut self, title: &str, body: &str, chunks: &[(usize, usize, f32)]) -> String {
        let id = put(&mut self.store, title, body, chunks, self.distinct);
        self.knowledge.refresh_experience(&id, &self.store).unwrap();
        id
    }

    /// Experiences whose passages are separated by newlines, one chunk each.
    fn passages(&mut self, title: &str, passages: &[(&str, f32)]) -> String {
        let mut body = String::new();
        let mut chunks = Vec::new();
        for (text, similarity) in passages {
            if !body.is_empty() { body.push('\n'); }
            chunks.push((body.len(), body.len() + text.len(), *similarity));
            body.push_str(text);
        }
        self.experience(title, &body, &chunks)
    }
}

/// Scores passages containing "关键" or "decisive" high and everything else low.
struct MarkerScorer;

impl Scorer for MarkerScorer {
    fn score(&mut self, _query: &str, passages: &[String]) -> zhishu::error::Result<Vec<f32>> {
        Ok(passages.iter().map(|text| if text.contains("关键") || text.contains("decisive") { 4.0 } else { -4.0 }).collect())
    }
}

struct FailingScorer;

impl Scorer for FailingScorer {
    fn score(&mut self, _query: &str, _passages: &[String]) -> zhishu::error::Result<Vec<f32>> {
        Err(zhishu::error::Error::Internal("inference failed".into()))
    }
}

fn hit_values(retrieval: &Retrieval) -> Vec<Value> { retrieval.hits.iter().map(|hit| serde_json::to_value(hit).unwrap()).collect() }

fn sources(retrieval: &Retrieval) -> Vec<String> { retrieval.hits.iter().map(|hit| hit.source_id.clone()).collect() }

/// The reranker widens the limit to its candidate window and cuts back afterwards, which is
/// only equivalent if the results for a smaller limit are a prefix of those for a larger
/// one. This must keep holding when fusion, gating or deduplication change.
#[test]
fn retrieve_results_for_a_smaller_limit_are_a_prefix_of_a_larger_limit() {
    let mut fixture = Fixture::new();
    // Twelve sources with five passages each: the per-source cap applies within 50 hits.
    for i in 0..12 {
        let texts: Vec<String> = (0..5).map(|j| format!("cache eviction policy {i} passage {j} with ttl and lru")).collect();
        let passages: Vec<(&str, f32)> = texts.iter().enumerate().map(|(j, text)| (text.as_str(), 0.95 - 0.013 * (i * 5 + j) as f32)).collect();
        fixture.passages(&format!("缓存淘汰 {i}"), &passages);
    }
    // Overlapping chunks: the contained one is deduplicated when the larger one ranks first.
    let body = "cache eviction with ttl: the outer passage contains the inner lru passage completely.";
    fixture.experience("overlap", body, &[(0, body.len(), 0.97), (10, 40, 0.96)]);
    // An identifier anchor that only some sources contain.
    for i in 0..6 {
        let text = format!("cache_eviction_ttl tuning note {i} with lru");
        fixture.passages(&format!("anchor {i}"), &[(text.as_str(), 0.5 + 0.01 * i as f32)]);
    }
    let mut checked = 0;
    for (query, keyword, kind) in [("cache eviction ttl lru", false, None), ("cache eviction ttl lru", true, None),
        ("how does cache_eviction_ttl work", false, None), ("缓存淘汰 passage", false, Some("experience")), ("lru", false, None)] {
        let mut full = request(query, 50, None);
        full.keyword = keyword;
        full.kind = kind.map(str::to_owned);
        let vector = (!keyword).then(|| vector(1.0));
        let all = fixture.knowledge.retrieve(&full, vector.as_deref()).unwrap();
        let all = hit_values(&all);
        assert!(!all.is_empty(), "{query}");
        for limit in (1..=12).chain([15, 20, 25, 30, 40, 49, 50]) {
            let partial = fixture.knowledge.retrieve(&RetrieveRequest { limit, ..full.clone() }, vector.as_deref()).unwrap();
            assert_eq!(hit_values(&partial), all[..limit.min(all.len())], "query {query:?} keyword={keyword} limit={limit}");
            checked += 1;
        }
    }
    assert_eq!(checked, 5 * 19);
}

#[test]
fn missing_model_keeps_the_fused_results_and_says_why() {
    let mut fixture = Fixture::new();
    for i in 0..4 { fixture.passages(&format!("pool {i}"), &[(&format!("connection pool exhausted case {i}"), 0.9 - 0.01 * i as f32)]); }
    let absent = fixture._dir.path().join("no-rerank-model");
    let mut reranker = Reranker::new(absent);
    let plain = fixture.knowledge.retrieve(&request("connection pool", 3, None), Some(&vector(1.0))).unwrap();
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &request("connection pool", 3, Some(true)), Some(&vector(1.0))).unwrap();
    assert_eq!(hit_values(&retrieval), hit_values(&plain));
    assert!(!retrieval.rerank_applied);
    assert!(retrieval.rerank_reason.as_deref().unwrap().starts_with("model_missing:"), "{:?}", retrieval.rerank_reason);
    assert!(retrieval.degraded && retrieval.degraded_reason.as_deref().unwrap().starts_with("rerank_unavailable: model_missing"));
    assert!(retrieval.hits.iter().all(|hit| hit.rerank_score.is_none()));
    assert_eq!(retrieval.policy, plain.policy);
    assert!(!reranker.loaded());

    // Not requested: no reranking, no degradation, and the reason says so.
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &request("connection pool", 3, None), Some(&vector(1.0))).unwrap();
    assert_eq!(hit_values(&retrieval), hit_values(&plain));
    assert!(!retrieval.rerank_applied && !retrieval.degraded);
    assert!(retrieval.rerank_reason.as_deref().unwrap().starts_with("disabled:"));
}

#[test]
fn reranking_reorders_widened_candidates_and_the_gate_drops_the_rest() {
    let mut fixture = Fixture::distinct();
    // The decisive passage ranks last by fusion, outside the requested limit of 3.
    let ordinary: Vec<String> = (0..8).map(|i| {
        fixture.passages(&format!("retry {i}"), &[(&format!("retry backoff note {i}"), 0.95 - 0.01 * i as f32)])
    }).collect();
    let decisive = fixture.passages("retry decisive", &[("retry backoff decisive answer", 0.86)]);
    let plain = fixture.knowledge.retrieve(&request("retry backoff", 3, None), Some(&vector(1.0))).unwrap();
    assert_eq!(sources(&plain), ordinary[..3]);

    let mut reranker = Reranker::with_scorer(Box::new(MarkerScorer), None);
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &request("retry backoff", 3, Some(true)), Some(&vector(1.0))).unwrap();
    assert!(retrieval.rerank_applied && retrieval.rerank_reason.is_none() && !retrieval.degraded);
    assert_eq!(retrieval.hits.len(), 3);
    assert_eq!(retrieval.hits[0].source_id, decisive);
    // Ties keep the fused order.
    assert_eq!(sources(&retrieval)[1..], ordinary[..2]);
    assert_eq!(retrieval.hits.iter().map(|hit| hit.citation).collect::<Vec<_>>(), [1, 2, 3]);
    assert!((retrieval.hits[0].rerank_score.unwrap() - rerank::probability(4.0)).abs() < 1e-12);
    assert!(retrieval.policy.starts_with("chunk-rrf-v3+rerank:"), "{}", retrieval.policy);
    assert_eq!(retrieval.match_quality, MatchQuality::Strong);
    assert_eq!(reranker.last_stats().candidates, 9);

    // With the gate, everything scored below it is dropped.
    reranker.set_threshold(Some(0.0));
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &request("retry backoff", 3, Some(true)), Some(&vector(1.0))).unwrap();
    assert_eq!(sources(&retrieval), std::slice::from_ref(&decisive));
    assert_eq!(reranker.last_stats().dropped, 8);

    // The candidate window follows the global setting.
    rerank::update_settings(&fixture.knowledge.db.connection, &rerank::RerankSettingsUpdate { enabled: Some(true), candidates: Some(5) }).unwrap();
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &request("retry backoff", 3, None), Some(&vector(1.0))).unwrap();
    assert!(retrieval.rerank_applied && retrieval.hits.is_empty(), "the decisive passage is outside a window of 5");
    // Nothing is left to judge once the gate has dropped every hit.
    assert_eq!(retrieval.match_quality, MatchQuality::Empty);
    assert_eq!(reranker.last_stats().candidates, 5);

    // Keyword retrieval never reranks.
    let mut keyword = request("retry backoff", 3, Some(true));
    keyword.keyword = true;
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &keyword, None).unwrap();
    assert!(!retrieval.rerank_applied && retrieval.rerank_reason.as_deref().unwrap().starts_with("keyword:"));
}

/// Engine::retrieve passes `truncated` for a query cut to the model window: whether or not the
/// candidates are reranked, full-text candidates are then admitted without the coverage
/// requirement, as `Knowledge::retrieve_with` does.
#[test]
fn truncated_queries_keep_full_text_admission_with_and_without_reranking() {
    let mut fixture = Fixture::distinct();
    let id = fixture.passages("pasted log", &[("upstream connection reset by peer, the decisive line", 0.2)]);
    // Most words of the query occur in no passage, so the only match covers little of it.
    let query = "worker heartbeat delayed scheduler slot upstream connection reset";
    let mut reranker = Reranker::with_scorer(Box::new(MarkerScorer), Some(0.0));
    for rerank in [Some(true), Some(false)] {
        let complete = rerank::retrieve_with(&mut fixture.knowledge, &mut reranker, &request(query, 5, rerank), Some(&vector(1.0)), false).unwrap();
        assert!(complete.hits.is_empty(), "rerank={rerank:?}");
        let truncated = rerank::retrieve_with(&mut fixture.knowledge, &mut reranker, &request(query, 5, rerank), Some(&vector(1.0)), true).unwrap();
        assert_eq!(sources(&truncated), std::slice::from_ref(&id), "rerank={rerank:?}");
        assert_eq!(truncated.rerank_applied, rerank == Some(true));
    }
}

#[test]
fn a_failing_scorer_degrades_to_the_unreranked_results() {
    let mut fixture = Fixture::new();
    for i in 0..6 { fixture.passages(&format!("tls {i}"), &[(&format!("certificate expired note {i}"), 0.9 - 0.01 * i as f32)]); }
    let plain = fixture.knowledge.retrieve(&request("certificate expired", 4, None), Some(&vector(1.0))).unwrap();
    let mut reranker = Reranker::with_scorer(Box::new(FailingScorer), Some(0.0));
    let retrieval = rerank::retrieve(&mut fixture.knowledge, &mut reranker, &request("certificate expired", 4, Some(true)), Some(&vector(1.0))).unwrap();
    assert_eq!(hit_values(&retrieval), hit_values(&plain));
    assert!(!retrieval.rerank_applied && retrieval.degraded);
    assert!(retrieval.rerank_reason.as_deref().unwrap().starts_with("rerank_failed:"));
}

fn call(engine: &mut Engine, operation: Operation) -> Value {
    match engine.handle(Request::new(operation)).result {
        Outcome::Ok { data } => data,
        Outcome::Error { error } => panic!("unexpected error: {error:?}"),
    }
}

fn synchronize(engine: &mut Engine) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while engine.has_pending_work() {
        assert!(Instant::now() < deadline, "background indexing did not finish");
        engine.background();
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn add(engine: &mut Engine, title: &str, body: &str) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let input = ExperienceInput { title: title.into(), body: body.into(), ..Default::default() };
    // Distinct embeddings: identical ones would make every experience a duplicate of the first.
    engine.store.put(&id, &input, None, &[EmbeddedChunk { start: 0, end: body.len(), vector: distinct_vector(0.9) }], "fixture").unwrap();
    id
}

#[test]
fn engine_logs_the_final_reranked_hits_and_reports_rerank_status() {
    let directory = directory();
    let mut engine = Engine::open(Paths::new(Some(directory.path().to_owned())).unwrap()).unwrap();
    for i in 0..5 { add(&mut engine, &format!("缓存 {i}"), &format!("缓存击穿 rerank_probe_17 普通处理 {i}")); }
    let decisive = add(&mut engine, "缓存 关键", "缓存击穿 rerank_probe_17 关键做法：互斥重建");
    synchronize(&mut engine);
    let retrieve = |rerank| Operation::Retrieve { request: request("rerank_probe_17", 3, rerank) };

    // No reranking model in the data directory: explicit requests degrade, never fail.
    let status = call(&mut engine, Operation::Status);
    assert_eq!(status["rerank"]["files_present"], false);
    assert_eq!(status["rerank"]["settings"]["enabled"], rerank::DEFAULT_ENABLED);
    let missing = call(&mut engine, retrieve(Some(true)));
    let plain = call(&mut engine, retrieve(Some(false)));
    assert_eq!(missing["hits"], plain["hits"]);
    assert_eq!((missing["rerank_applied"].clone(), plain["rerank_applied"].clone()), (Value::Bool(false), Value::Bool(false)));
    assert!(missing["rerank_reason"].as_str().unwrap().starts_with("model_missing:"));
    assert!(missing["degraded_reason"].as_str().unwrap().contains("rerank_unavailable: model_missing"));
    assert!(plain["hits"].as_array().unwrap().iter().all(|hit| hit["rerank_score"].is_null()));

    engine.set_reranker(Reranker::with_scorer(Box::new(MarkerScorer), Some(0.0)));
    let reranked = call(&mut engine, retrieve(Some(true)));
    assert_eq!(reranked["rerank_applied"], true);
    assert!(reranked["rerank_reason"].is_null());
    let hits = reranked["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1, "the gate drops the ordinary passages");
    assert_eq!(hits[0]["source_id"].as_str(), Some(decisive.as_str()));
    assert!(hits[0]["rerank_score"].as_f64().unwrap() > 0.9);

    // The global setting turns reranking on for requests that do not choose.
    let settings = call(&mut engine, Operation::RerankSettings { update: rerank::RerankSettingsUpdate { enabled: Some(true), candidates: Some(20) } });
    assert_eq!(settings["settings"]["enabled"], true);
    assert_eq!(call(&mut engine, retrieve(None))["rerank_applied"], true);
    assert_eq!(call(&mut engine, retrieve(Some(false)))["rerank_applied"], false);

    // The log holds exactly the returned hits and records reranking in the policy.
    let page: QueryLogPage = serde_json::from_value(call(&mut engine, Operation::QueryLog { request: QueryLogRequest { command: Some("retrieve".into()), ..Default::default() } })).unwrap();
    let entry = page.entries.iter().find(|entry| entry.policy.contains("+rerank:")).expect("a reranked entry");
    assert_eq!(entry.hit_count, 1);
    assert_eq!((entry.hits[0].source_id.as_str(), entry.hits[0].chunk_id), (decisive.as_str(), hits[0]["chunk_id"].as_i64()));
    let unreranked = page.entries.iter().filter(|entry| !entry.policy.contains("+rerank")).count();
    assert_eq!(unreranked, 3);
    assert!(page.entries.iter().any(|entry| entry.degraded_reason.as_deref().is_some_and(|reason| reason.contains("rerank_unavailable"))));
}

fn model_dir() -> PathBuf {
    PathBuf::from(std::env::var("ZHISHU_RERANK_MODEL_DIR").expect("set ZHISHU_RERANK_MODEL_DIR to the verified bge-reranker-base directory"))
}

#[test]
#[ignore = "needs the pinned reranking model in ZHISHU_RERANK_MODEL_DIR"]
fn real_model_scores_relevant_passages_above_unrelated_ones() {
    let directory = model_dir();
    rerank::verify(&directory, rerank::MODEL).expect("the model in ZHISHU_RERANK_MODEL_DIR must match the manifest");
    let mut model = rerank::CrossEncoder::load(&directory, rerank::MODEL).unwrap();
    for (query, relevant, unrelated) in [
        ("SQLite 提示 database is locked 怎么办", "SQLite 写入锁冲突\n同一时间只有一个写事务，设置 busy_timeout 并缩短写事务。", "煮米饭\n水和米的比例大约是一比一点二。"),
        ("How long should a client wait after HTTP 429?", "HTTP 429 AND RETRY-AFTER\nWait at least the Retry-After delay before the next attempt.", "Cactus care\nRepot a cactus every two to three years."),
        ("我的服务在容器里能访问，外面访问不了", "容器中的服务只能在容器内部访问\n仅监听 127.0.0.1 时发布端口后外部仍无法访问。", "Rust 错误处理\n库代码更适合用 thiserror 定义错误类型。"),
    ] {
        let scores = model.score(query, &[relevant.to_owned(), unrelated.to_owned()]).unwrap();
        assert!(scores[0] > scores[1] + 2.0, "{query}: {scores:?}");
    }
}

#[test]
#[ignore = "needs the pinned reranking model in ZHISHU_RERANK_MODEL_DIR"]
fn real_model_offline_import_verifies_and_rejects_a_modified_file() {
    let source = model_dir();
    let target = directory();
    rerank::install(&target.path().join("rerank-model"), rerank::MODEL, Some(&source)).unwrap();
    rerank::verify(&target.path().join("rerank-model"), rerank::MODEL).unwrap();
    // A source with one modified file is rejected and leaves the installed file intact.
    let tampered = directory();
    for file in rerank::MODEL.files {
        let path = tampered.path().join(file.path);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::copy(source.join(file.path), &path).unwrap();
    }
    std::fs::write(tampered.path().join("config.json"), b"{}").unwrap();
    let fresh = directory();
    let error = rerank::install(fresh.path(), rerank::MODEL, Some(tampered.path())).unwrap_err().to_string();
    assert!(error.contains("incorrect checksum"), "{error}");
    assert!(!rerank::present(fresh.path(), rerank::MODEL));
    // The engine loads it lazily and releases it when idle.
    let mut reranker = Reranker::new(target.path().join("rerank-model"));
    assert!(!reranker.loaded());
    reranker.prepare().unwrap();
    assert!(reranker.loaded());
    assert!(reranker.release_if_idle(Duration::ZERO));
    assert!(!reranker.loaded());
}
