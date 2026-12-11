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
