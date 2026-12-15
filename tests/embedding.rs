use zhishu::{embedding::Embedder,model::*};

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_preserves_long_utf8_body_and_rejects_oversized_queries() {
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
/// queries (batch 1), unified-index passages (batch 4) and experience chunks (batch 8).
/// `ZHISHU_PARITY_TEXTS` may name a JSON file `{"queries": [...], "passages": [...]}` with
/// more texts; the SHA-256 of all vectors is printed for comparison across builds.
#[cfg(feature = "server")]
#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_matches_fastembed_bit_for_bit() {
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
    let mut embedder = Embedder::load(&directory).unwrap();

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
    let mut hash = Sha256::new();

    let ours: Vec<Vec<f32>> = queries.iter().map(|query| embedder.query(query).unwrap()).collect();
    let theirs: Vec<Vec<f32>> = queries.iter().map(|query| reference.embed(vec![format!("query: {query}")], Some(1)).unwrap().remove(0)).collect();
    assert_eq!(bits(&ours), bits(&theirs), "query vectors differ");
    for vector in &ours { for value in vector { hash.update(value.to_le_bytes()); } }
    println!("queries {} sha256 {:x}", ours.len(), hash.clone().finalize());

    let ours = embedder.passages(passages.clone()).unwrap();
    let theirs = reference.embed(passages.clone(), Some(4)).unwrap();
    assert_eq!(bits(&ours), bits(&theirs), "passage vectors differ");
    let mut passage_hash = Sha256::new();
    for vector in &ours { for value in vector { passage_hash.update(value.to_le_bytes()); } }
    println!("passages {} sha256 {:x}", ours.len(), passage_hash.finalize());

    let input = ExperienceInput { title: "长正文".into(), applicability: "所有租户".into(), body: "缓存键必须包含租户标识。".repeat(300), ..Default::default() };
    let chunks = embedder.document(&input).unwrap();
    let texts = chunks.iter().map(|chunk| format!("passage: {}\n{}\n{}", input.title, input.applicability, &input.body[chunk.start..chunk.end])).collect::<Vec<_>>();
    let theirs = reference.embed(texts, Some(8)).unwrap();
    assert!(chunks.len() > 1);
    assert_eq!(bits(&chunks.into_iter().map(|chunk| chunk.vector).collect::<Vec<_>>()), bits(&theirs), "experience chunk vectors differ");
}
