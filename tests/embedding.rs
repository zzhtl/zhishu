use zhishu::{embedding::{Embedder, LoadOptions, SharedTokenizer},model::*};

/// The real-model tests run one at a time: some measure this process's memory, which models
/// that a test running in parallel loads would distort.
fn serial() -> std::sync::MutexGuard<'static, ()> {
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());
    SERIAL.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_preserves_long_utf8_body_and_rejects_oversized_queries() {
    let _serial = serial();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut embedder = Embedder::load(&root.join(".local/validation/model")).unwrap();
    let body = format!("{}\n最终结论：缓存键必须包含租户标识。", "中文字符串与 Rust 🦀 UTF-8 边界。\n".repeat(200));
    let input = ExperienceInput { title:"长正文回归".into(),body:body.clone(),..Default::default() };
    let chunks = embedder.document(&input).unwrap();
    assert!(chunks.len()>1);
    assert_eq!(chunks[0].start,0);
    assert_eq!(chunks.last().unwrap().end,body.len());
    let mut covered = 0;
    for chunk in &chunks {
        assert!(chunk.start<=covered);
        assert!(body.get(chunk.start..chunk.end).is_some());
        assert_eq!(chunk.vector.len(),DIMENSIONS);
        let norm:f32 = chunk.vector.iter().map(|x| x*x).sum();
        assert!((norm-1.0).abs()<0.001);
        covered = covered.max(chunk.end);
    }
    assert_eq!(covered,body.len());
    let long = "数据库连接池耗尽 ".repeat(1000);
    assert!(embedder.query(&long).is_err());
    let (vector, covered) = embedder.query_prefix(&long).unwrap();
    assert_eq!(vector.len(), DIMENSIONS);
    assert!(covered > 0 && covered < long.len() && long.is_char_boundary(covered));
    assert_eq!(embedder.query_prefix("短查询").unwrap().1, "短查询".len());
    let vector = embedder.query("缓存键为什么要包含租户标识").unwrap();
    assert_eq!(vector.len(),DIMENSIONS);
}

/// The embedding pipeline must compute bit for bit what fastembed's `TextEmbedding` computed
/// for the pinned model: stored vectors stay valid and retrieval does not move. Compares
/// queries (batch 1), unified-index passages (batch 4) and experience chunks (batch 8), with
/// the word-embedding table mapped from model.onnx, with it copied into memory, and with
/// ONNX Runtime's arena shrunk after every inference as on the writer.
/// `ZHISHU_PARITY_TEXTS` may name a JSON file `{"queries": [...], "passages": [...]}` with
/// more texts; the SHA-256 of all vectors is printed for comparison across builds.
#[cfg(feature = "server")]
#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_matches_fastembed_bit_for_bit() {
    let _serial = serial();
    use fastembed::{InitOptionsUserDefined, Pooling, TextEmbedding, TokenizerFiles, UserDefinedEmbeddingModel};
    use sha2::{Digest, Sha256};
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model");
    let read = |name: &str| std::fs::read(directory.join(name)).unwrap();
    let files = TokenizerFiles { tokenizer_file: read("tokenizer.json"), config_file: read("config.json"),
        special_tokens_map_file: read("special_tokens_map.json"), tokenizer_config_file: read("tokenizer_config.json") };
    let mut reference = TextEmbedding::try_new_from_user_defined(
        UserDefinedEmbeddingModel::new(read("onnx/model.onnx"), files).with_pooling(Pooling::Mean),
        InitOptionsUserDefined::new().with_max_length(512).with_intra_threads(2)
            .with_session_config("session.intra_op.allow_spinning", "0").with_session_config("session.inter_op.allow_spinning", "0")).unwrap();
    reference.tokenizer.with_truncation(None).unwrap();

    let (mut queries, mut passages) = (vec!["缓存键为什么要包含租户标识".to_owned(), "How do I rotate the access token?".to_owned(), "数据库 connection pool 耗尽 🦀".to_owned()],
        vec!["passage: 缓存\n缓存键必须包含租户标识，否则不同租户会读到彼此的数据。".to_owned(), "passage: Tokens\nRotate the token, then restart the service.".to_owned(),
            format!("passage: 长文\n{}", "中文字符串与 Rust 🦀 UTF-8 边界。".repeat(12)), "passage: x\ny".to_owned(), "passage: 空行\n\n\n".to_owned()]);
    if let Ok(path) = std::env::var("ZHISHU_PARITY_TEXTS") {
        let extra: serde_json::Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let strings = |key: &str| extra[key].as_array().unwrap().iter().map(|text| text.as_str().unwrap().to_owned()).collect::<Vec<_>>();
        queries.extend(strings("queries"));
        passages.extend(strings("passages"));
    }
    let bits = |vectors: &[Vec<f32>]| vectors.iter().map(|vector| vector.iter().map(|value| value.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>();
    let digest = |vectors: &[Vec<f32>]| {
        let mut hash = Sha256::new();
        for vector in vectors { for value in vector { hash.update(value.to_le_bytes()); } }
        format!("{:x}", hash.finalize())
    };
    let query_reference: Vec<Vec<f32>> = queries.iter().map(|query| reference.embed(vec![format!("query: {query}")], Some(1)).unwrap().remove(0)).collect();
    let passage_reference = reference.embed(passages.clone(), Some(4)).unwrap();
    let input = ExperienceInput { title: "长正文".into(), applicability: "所有租户".into(), body: "缓存键必须包含租户标识。".repeat(300), ..Default::default() };

    // The word-embedding table mapped from model.onnx, copied as fastembed did, and mapped
    // with the arena shrunk.
    let tokenizer = SharedTokenizer::default();
    for options in [LoadOptions::default(), LoadOptions { mapped_table: None, ..Default::default() }, LoadOptions { shrink_arena: true, ..Default::default() }] {
        let mut embedder = Embedder::load_with(&directory, &tokenizer, options).unwrap();
        assert_eq!(embedder.word_table_mapped(), options.mapped_table.is_some());
        let label = match (embedder.word_table_mapped(), options.shrink_arena) { (true, false) => "mapped", (false, _) => "copied", (true, true) => "mapped, shrunk" };
        let ours: Vec<Vec<f32>> = queries.iter().map(|query| embedder.query(query).unwrap()).collect();
        assert_eq!(bits(&ours), bits(&query_reference), "{label}: query vectors differ");
        println!("{label}: queries {} sha256 {}", ours.len(), digest(&ours));
        let ours = embedder.passages(passages.clone()).unwrap();
        assert_eq!(bits(&ours), bits(&passage_reference), "{label}: passage vectors differ");
        println!("{label}: passages {} sha256 {}", ours.len(), digest(&ours));
        let chunks = embedder.document(&input).unwrap();
        let texts = chunks.iter().map(|chunk| format!("passage: {}\n{}\n{}", input.title, input.applicability, &input.body[chunk.start..chunk.end])).collect::<Vec<_>>();
        assert!(chunks.len() > 1);
        assert_eq!(bits(&chunks.into_iter().map(|chunk| chunk.vector).collect::<Vec<_>>()), bits(&reference.embed(texts, Some(8)).unwrap()),
            "{label}: experience chunk vectors differ");
    }
}

/// ONNX Runtime maps the word-embedding table of the pinned model from model.onnx: loading
/// a model grows anonymous memory by much less than the 366 MB table. A model file that is
/// not laid out as expected is copied into memory instead, and computes the same vectors.
#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_maps_the_word_table_and_falls_back_to_a_copy() {
    let _serial = serial();
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model");
    static ELSEWHERE: zhishu::onnx::Table = zhishu::onnx::Table { name: "no.such.initializer", dims: &[250_037, 384] };
    let tokenizer = SharedTokenizer::default();
    let mut copied = Embedder::load_with(&directory, &tokenizer, LoadOptions { mapped_table: Some(&ELSEWHERE), ..Default::default() }).unwrap();
    assert!(!copied.word_table_mapped(), "a missing initializer falls back to copying the model");
    let before = anonymous_memory();
    let mut mapped = Embedder::load_with(&directory, &tokenizer, LoadOptions::default()).unwrap();
    let growth = anonymous_memory().saturating_sub(before);
    assert!(mapped.word_table_mapped());
    // Linux only: a copied table alone would add 366 MB.
    if cfg!(target_os = "linux") { assert!(growth < 250 << 20, "loading the mapped model added {} MB of anonymous memory", growth >> 20); }
    for query in ["缓存键为什么要包含租户标识", "rotate the access token"] {
        assert_eq!(copied.query(query).unwrap(), mapped.query(query).unwrap());
    }
}

/// Resident anonymous memory of this process in bytes (0 where /proc is unavailable).
fn anonymous_memory() -> u64 {
    std::fs::read_to_string("/proc/self/status").ok().and_then(|status| status.lines().find_map(|line| line.strip_prefix("RssAnon:")
        .and_then(|value| value.trim().trim_end_matches("kB").trim().parse::<u64>().ok()))).map_or(0, |kilobytes| kilobytes << 10)
}

/// The writer shrinks ONNX Runtime's arena after every inference (`LoadOptions::shrink_arena`):
/// otherwise the working memory of a batch of long passages stays allocated for the next one.
#[cfg(all(feature = "server", target_os = "linux"))]
#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_shrinking_the_arena_hands_back_inference_memory() {
    let _serial = serial();
    let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model");
    let tokenizer = SharedTokenizer::default();
    // About 490 tokens each, near the model window, in two batches of four.
    let passages: Vec<String> = (0..8).map(|number| format!("passage: Notes {number}\n{}", "the ".repeat(480))).collect();
    let mut retained = Vec::new();
    for shrink_arena in [true, false] {
        let mut embedder = Embedder::load_with(&directory, &tokenizer, LoadOptions { shrink_arena, ..Default::default() }).unwrap();
        embedder.query("warm up").unwrap();
        let before = anonymous_memory();
        embedder.passages(passages.clone()).unwrap();
        retained.push(anonymous_memory().saturating_sub(before) >> 20);
    }
    println!("anonymous memory left after the passages: {} MB shrunk, {} MB kept", retained[0], retained[1]);
    assert!(retained[1] >= 100, "the passages must fill the arena: only {} MB kept without shrinking", retained[1]);
    assert!(retained[0] < 50, "{} MB stayed allocated after shrinking the arena", retained[0]);
}

/// ONNX Runtime maps model.onnx while a model is loaded, so installing the model must never
/// rewrite a file in place: a mapped file changed or truncated under a running process makes
/// its reads fault. `install_model` writes each file beside the target and renames it over.
#[cfg(unix)]
#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_install_replaces_files_by_rename() {
    let _serial = serial();
    use std::os::unix::fs::MetadataExt;
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model");
    let target = tempfile::tempdir_in(env!("CARGO_TARGET_TMPDIR")).unwrap();
    let model = target.path().join("onnx/model.onnx");
    std::fs::create_dir_all(model.parent().unwrap()).unwrap();
    std::fs::write(&model, b"an outdated model that a running process still maps").unwrap();
    let held = std::fs::File::open(&model).unwrap();
    let before = held.metadata().unwrap().ino();
    zhishu::embedding::install_model(target.path(), Some(&source)).unwrap();
    assert_ne!(std::fs::metadata(&model).unwrap().ino(), before, "model.onnx must be replaced by a new file, not rewritten");
    let mut old = String::new();
    std::io::Read::read_to_string(&mut &held, &mut old).unwrap();
    assert_eq!(old, "an outdated model that a running process still maps");
    zhishu::embedding::verify_model(target.path()).unwrap();
}
