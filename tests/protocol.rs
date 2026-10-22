use zhishu::{engine::Engine, model::*, paths::Paths, protocol::*};

#[test]
fn protocol_errors_are_distinct_from_empty_search_and_missing_model() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    let directory = tempfile::tempdir_in(root).unwrap();
    let mut engine = Engine::open(Paths::new(Some(directory.path().to_owned())).unwrap()).unwrap();
    let search = |mode| Request::new(Operation::Search { request:SearchRequest { query:"anything".into(),mode,limit:5,filter:Filter::default() } });
    let response = engine.handle(search(SearchMode::Keyword));
    assert!(matches!(response.result,Outcome::Ok { ref data } if data["hits"].as_array().unwrap().is_empty()));
    let response = engine.handle(search(SearchMode::Semantic));
    assert!(matches!(response.result,Outcome::Error { ref error } if error.code=="model_unavailable"));
    let response = engine.handle(search(SearchMode::Hybrid));
    assert!(matches!(response.result,Outcome::Error { ref error } if error.code=="model_unavailable"));
    let mut request = Request::new(Operation::Status);
    request.protocol_version = 999;
    assert!(matches!(engine.handle(request).result,Outcome::Error { ref error } if error.code=="invalid_input"));
}

#[test]
fn omitted_search_mode_defaults_to_hybrid_and_legacy_modes_remain_valid() {
    let request:SearchRequest = serde_json::from_str(r#"{"query":"连接池耗尽"}"#).unwrap();
    assert!(matches!(request.mode,SearchMode::Hybrid));
    for mode in ["hybrid","semantic","keyword"] {
        let request:SearchRequest = serde_json::from_value(serde_json::json!({"query":"连接池耗尽","mode":mode})).unwrap();
        assert_eq!(serde_json::to_value(request).unwrap()["mode"],mode);
    }
}

#[test]
fn wire_messages_are_bounded_and_must_be_complete() {
    let mut incomplete = std::io::Cursor::new(br#"{"protocol_version":1}"#);
    assert!(read_message::<Request>(&mut incomplete).is_err());
    let request = Request::new(Operation::Status);
    let mut bytes = Vec::new();
    write_message(&request,&mut bytes).unwrap();
    let decoded: Request = read_message(&mut std::io::Cursor::new(bytes)).unwrap();
    assert_eq!(decoded.request_id,request.request_id);
    let mut oversized = std::io::Cursor::new(vec![b' ';MAX_MESSAGE_BYTES as usize + 1]);
    assert!(read_message::<Request>(&mut oversized).is_err());
}
