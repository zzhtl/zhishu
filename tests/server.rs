#![cfg(feature = "server")]
//! In-process web service tests: loopback HTTP, a temporary data directory,
//! and a local mock of the Chat Completions streaming API.

use std::{io::{BufRead, BufReader, Read, Write}, net::{TcpListener, TcpStream}, path::{Path, PathBuf}, process::Command,
    sync::{Arc, Mutex}, time::{Duration, Instant}};
use reqwest::{StatusCode, blocking::{Client, RequestBuilder}, header};
use serde_json::{Value, json};
use zhishu::{embedding, error::ApiError, knowledge::types::AskRequest, model::*, paths::Paths, protocol::{Operation, Outcome},
    remote::Remote, server::{self, RunningServer, ServeArgs}, store::Store};

const TOKEN: &str = "server-test-token-0123456789abcdef0123456789";

fn directory() -> tempfile::TempDir {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

struct Service {
    server: Option<RunningServer>,
    paths: Paths,
    base: String,
    origin: String,
    http: Client,
    _dir: tempfile::TempDir,
}

impl Drop for Service {
    fn drop(&mut self) { if let Some(server) = self.server.take() { server.stop().unwrap(); } }
}

impl Service {
    fn start(dir: tempfile::TempDir, trusted_proxy: bool) -> Self {
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        let token = paths.root.join("test-access-token");
        if !token.exists() { std::fs::write(&token, TOKEN).unwrap(); }
        let server = server::start(paths.clone(), ServeArgs { bind: "127.0.0.1:0".parse().unwrap(), tls_cert: None, tls_key: None,
            access_token_file: Some(token), trusted_proxy }).unwrap();
        let base = format!("http://{}", server.address);
        let http = Client::builder().redirect(reqwest::redirect::Policy::none()).timeout(Duration::from_secs(120)).build().unwrap();
        Self { server: Some(server), paths, origin: base.clone(), base, http, _dir: dir }
    }

    fn new() -> Self { Self::start(directory(), false) }

    fn post(&self, path: &str) -> RequestBuilder { self.http.post(format!("{}{path}", self.base)) }

    fn rpc_with(&self, request: RequestBuilder, operation: Value) -> (StatusCode, Value) {
        let response = request.json(&json!({"protocol_version":1,"request_id":"test-request","operation":operation})).send().unwrap();
        let status = response.status();
        (status, response.json().unwrap())
    }

    fn rpc(&self, operation: Value) -> (StatusCode, Value) { self.rpc_with(self.post("/api/v1/rpc").bearer_auth(TOKEN), operation) }

    fn data(&self, operation: Value) -> Value {
        let (status, body) = self.rpc(operation.clone());
        assert_eq!(status, StatusCode::OK, "{operation} -> {body}");
        assert_eq!(body["status"], "ok", "{body}");
        body["data"].clone()
    }

    fn login(&self, extra: &[(&str, &str)]) -> reqwest::blocking::Response {
        let mut request = self.post("/api/v1/session").json(&json!({"token":TOKEN}));
        for (name, value) in extra { request = request.header(*name, *value); }
        request.send().unwrap()
    }

    fn wait_until<T>(&self, what: &str, timeout: Duration, mut check: impl FnMut(&Self) -> Option<T>) -> T {
        let start = Instant::now();
        loop {
            if let Some(value) = check(self) { return value; }
            assert!(start.elapsed() < timeout, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

fn cookie(response: &reqwest::blocking::Response) -> String {
    response.headers().get(header::SET_COOKIE).expect("Set-Cookie").to_str().unwrap().to_owned()
}

fn session_pair(set_cookie: &str) -> String { set_cookie.split(';').next().unwrap().to_owned() }

fn assert_envelope(body: &Value, code: &str) {
    assert_eq!(body["protocol_version"], 1, "{body}");
    assert!(body["request_id"].is_string(), "{body}");
    assert_eq!(body["status"], "error", "{body}");
    assert_eq!(body["error"]["code"], code, "{body}");
    assert!(body["error"]["message"].as_str().is_some_and(|message| !message.is_empty()), "{body}");
}

fn remote_error(result: zhishu::error::Result<zhishu::protocol::Response>) -> ApiError {
    match result {
        Ok(response) => match response.result { Outcome::Error { error } => error, Outcome::Ok { data } => panic!("unexpected success: {data}") },
        Err(error) => error.into(),
    }
}

fn experience(title: &str, body: &str) -> ExperienceInput {
    ExperienceInput { title: title.into(), body: body.into(), project: "server-test".into(), tags: vec!["regression".into()], ..Default::default() }
}

fn fixture_chunks(input: &ExperienceInput) -> Vec<EmbeddedChunk> {
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = 1.0;
    vec![EmbeddedChunk { start: 0, end: input.body.len(), vector }]
}

#[test]
fn bearer_tokens_sessions_and_cross_origin_writes_are_enforced() {
    let service = Service::new();
    let status = json!({"command":"status"});
    assert_eq!(service.rpc_with(service.post("/api/v1/rpc"), status.clone()).0, StatusCode::UNAUTHORIZED);
    assert_eq!(service.rpc_with(service.post("/api/v1/rpc").bearer_auth("wrong-token-0123456789abcdef0123456789"), status.clone()).0, StatusCode::UNAUTHORIZED);
    let (code, body) = service.rpc(status.clone());
    assert_eq!(code, StatusCode::OK);
    assert_eq!(body["data"]["entries"], 0);
    // Bearer clients are still subject to the browser origin check on writes.
    assert_eq!(service.rpc_with(service.post("/api/v1/rpc").bearer_auth(TOKEN).header(header::ORIGIN, "http://evil.example"), status.clone()).0, StatusCode::FORBIDDEN);

    assert_eq!(service.http.get(format!("{}/api/v1/session", service.base)).send().unwrap().status(), StatusCode::UNAUTHORIZED);
    let wrong = service.post("/api/v1/session").json(&json!({"token":"wrong-token-0123456789abcdef0123456789"})).send().unwrap();
    assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
    assert_eq!(service.login(&[("origin", "http://evil.example")]).status(), StatusCode::FORBIDDEN);
    let login = service.login(&[("origin", &service.origin)]);
    assert_eq!(login.status(), StatusCode::OK);
    let set_cookie = cookie(&login);
    assert!(set_cookie.contains("HttpOnly") && set_cookie.contains("SameSite=Strict"), "{set_cookie}");
    assert!(!set_cookie.contains("Secure"), "plain loopback HTTP must not mark the cookie Secure: {set_cookie}");
    let session = session_pair(&set_cookie);
    let authenticated = service.http.get(format!("{}/api/v1/session", service.base)).header(header::COOKIE, &session).send().unwrap();
    assert_eq!(authenticated.status(), StatusCode::OK);
    let (code, _) = service.rpc_with(service.post("/api/v1/rpc").header(header::COOKIE, &session).header(header::ORIGIN, &service.origin), status.clone());
    assert_eq!(code, StatusCode::OK);
    let (code, _) = service.rpc_with(service.post("/api/v1/rpc").header(header::COOKIE, &session).header(header::ORIGIN, "http://evil.example"), status.clone());
    assert_eq!(code, StatusCode::FORBIDDEN);

    assert_eq!(service.http.delete(format!("{}/api/v1/session", service.base)).header(header::COOKIE, &session).header(header::ORIGIN, "http://evil.example").send().unwrap().status(), StatusCode::FORBIDDEN);
    let logout = service.http.delete(format!("{}/api/v1/session", service.base)).header(header::COOKIE, &session).header(header::ORIGIN, &service.origin).send().unwrap();
    assert_eq!(logout.status(), StatusCode::OK);
    assert!(cookie(&logout).contains("Max-Age=0"));
    assert_eq!(service.http.get(format!("{}/api/v1/session", service.base)).header(header::COOKIE, &session).send().unwrap().status(), StatusCode::UNAUTHORIZED);
    assert_eq!(service.rpc_with(service.post("/api/v1/rpc").header(header::COOKIE, &session), status).0, StatusCode::UNAUTHORIZED);
}

#[test]
fn trusted_proxy_accepts_forwarded_https_origin_only_when_enabled() {
    let forwarded = [("origin", "https://kb.example"), ("x-forwarded-proto", "https"), ("x-forwarded-host", "kb.example")];
    let direct = Service::new();
    // Default behaviour is unchanged: forwarded headers are not trusted.
    assert_eq!(direct.login(&forwarded).status(), StatusCode::FORBIDDEN);

    let proxied = Service::start(directory(), true);
    let login = proxied.login(&forwarded);
    assert_eq!(login.status(), StatusCode::OK);
    let set_cookie = cookie(&login);
    assert!(set_cookie.contains("; Secure"), "{set_cookie}");
    let session = session_pair(&set_cookie);
    let mut write = proxied.post("/api/v1/rpc").header(header::COOKIE, &session);
    for (name, value) in forwarded { write = write.header(name, value); }
    assert_eq!(proxied.rpc_with(write, json!({"command":"status"})).0, StatusCode::OK);
    let foreign = proxied.post("/api/v1/rpc").header(header::COOKIE, &session).header("origin", "https://evil.example")
        .header("x-forwarded-proto", "https").header("x-forwarded-host", "kb.example");
    assert_eq!(proxied.rpc_with(foreign, json!({"command":"status"})).0, StatusCode::FORBIDDEN);
    let downgraded = proxied.post("/api/v1/rpc").header(header::COOKIE, &session).header("origin", "http://kb.example")
        .header("x-forwarded-proto", "https").header("x-forwarded-host", "kb.example");
    assert_eq!(proxied.rpc_with(downgraded, json!({"command":"status"})).0, StatusCode::FORBIDDEN);
    let logout = proxied.http.delete(format!("{}/api/v1/session", proxied.base)).header(header::COOKIE, &session)
        .header("origin", "https://kb.example").header("x-forwarded-proto", "https").header("x-forwarded-host", "kb.example").send().unwrap();
    assert_eq!(logout.status(), StatusCode::OK);
    assert!(cookie(&logout).contains("; Secure"));

    // Login throttling follows the client address appended by the proxy.
    let attempt = |client: &str, token: &str| proxied.post("/api/v1/session").json(&json!({"token":token}))
        .header("x-forwarded-for", format!("198.51.100.250, {client}")).send().unwrap().status();
    for _ in 0..10 { assert_eq!(attempt("203.0.113.7", "wrong-token-0123456789abcdef0123456789"), StatusCode::UNAUTHORIZED); }
    assert_eq!(attempt("203.0.113.7", TOKEN), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(attempt("203.0.113.8", TOKEN), StatusCode::OK);
}

#[test]
fn rpc_allows_only_remote_commands() {
    let service = Service::new();
    for operation in [json!({"command":"stop"}), json!({"command":"init","offline_model":null}),
        json!({"command":"original","id":"00000000-0000-7000-8000-000000000000"}),
        json!({"command":"import","path":"/etc/passwd","options":{}}),
        json!({"command":"finish_ask","id":"00000000-0000-7000-8000-000000000000","body":"","citations":[],"state":"complete","error":null})] {
        let (code, body) = service.rpc(operation.clone());
        assert_eq!(code, StatusCode::BAD_REQUEST, "{operation}");
        assert_envelope(&body, "invalid_input");
        assert_eq!(body["request_id"], "test-request");
        assert!(body["error"]["message"].as_str().unwrap().contains("not available through the remote API"), "{body}");
    }
    let (code, body) = service.rpc(json!({"command":"drop_everything"}));
    assert!(code.is_client_error(), "{code}");
    assert_envelope(&body, "invalid_input");
    let response = service.post("/api/v1/rpc").bearer_auth(TOKEN)
        .json(&json!({"protocol_version":999,"request_id":"old-client","operation":{"command":"status"}})).send().unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body: Value = response.json().unwrap();
    assert_envelope(&body, "invalid_input");
    assert_eq!(body["request_id"], "old-client");
    // The service is still healthy after the rejected stop request.
    assert_eq!(service.data(json!({"command":"status"}))["entries"], 0);
}

#[test]
fn every_error_response_uses_the_protocol_envelope() {
    let service = Service::new();
    let response = service.post("/api/v1/rpc").json(&json!({"protocol_version":1,"request_id":"x","operation":{"command":"status"}})).send().unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_envelope(&response.json().unwrap(), "unauthorized");
    let response = service.http.get(format!("{}/api/v1/session", service.base)).send().unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    assert_envelope(&response.json().unwrap(), "unauthorized");
    let response = service.post("/api/v1/rpc").bearer_auth(TOKEN).header(header::ORIGIN, "http://evil.example")
        .json(&json!({"protocol_version":1,"request_id":"x","operation":{"command":"status"}})).send().unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert_envelope(&response.json().unwrap(), "forbidden");
    let response = service.login(&[("origin", "http://evil.example")]);
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert_envelope(&response.json().unwrap(), "forbidden");
    let response = service.post("/api/v1/session").json(&json!({"token":"x".repeat(16 * 1024)})).send().unwrap();
    assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
    assert_envelope(&response.json().unwrap(), "too_large");
    let response = service.post("/api/v1/nothing-here").bearer_auth(TOKEN).send().unwrap();
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_envelope(&response.json().unwrap(), "not_found");
    let response = service.http.get(format!("{}/api/v1/rpc", service.base)).bearer_auth(TOKEN).send().unwrap();
    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert_envelope(&response.json().unwrap(), "method_not_allowed");
}

#[test]
fn remote_cli_reports_http_auth_and_size_errors_by_status() {
    let service = Service::new();
    let wrong = service.paths.root.join("wrong-token");
    std::fs::write(&wrong, "wrong-token-0123456789abcdef0123456789").unwrap();
    let remote = Remote::from_options(Some(&service.base), Some(&wrong)).unwrap().unwrap();
    assert_eq!(remote_error(remote.call(Operation::Status)).code, "unauthorized");
    let good = service.paths.root.join("test-access-token");
    let remote = Remote::from_options(Some(&service.base), Some(&good)).unwrap().unwrap();
    let question = AskRequest { question: "大".repeat(30 * 1024), conversation_id: None, filter: Filter::default(), kind: None };
    assert_eq!(remote_error(remote.ask(&question)).code, "too_large");

    let output = Command::new(env!("CARGO_BIN_EXE_zhishu")).env_remove("ZHISHU_SERVER").env_remove("ZHISHU_TOKEN")
        .args(["--server", &service.base, "--token-file"]).arg(&wrong).arg("status").output().unwrap();
    assert_eq!(output.status.code(), Some(1));
    let body: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_envelope(&body, "unauthorized");
}

#[test]
fn v2_library_migrates_on_start_and_keyword_retrieve_needs_no_model() {
    let dir = directory();
    let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
    let rated = uuid::Uuid::now_v7().to_string();
    let plain = uuid::Uuid::now_v7().to_string();
    {
        let mut store = Store::open(&paths.database()).unwrap();
        let first = experience("租户缓存键", "缓存键必须包含租户标识 zhishuprobe42，否则会串数据。");
        store.put(&rated, &first, None, &fixture_chunks(&first), embedding::FINGERPRINT).unwrap();
        store.rate(&rated, 1, Some(87), "线上复现后确认").unwrap();
        let second = experience("连接池", "连接池耗尽时先检查慢查询。");
        store.put(&plain, &second, None, &fixture_chunks(&second), embedding::FINGERPRINT).unwrap();
        let connection = rusqlite::Connection::open(paths.database()).unwrap();
        assert_eq!(connection.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0)).unwrap(), 2);
    }
    let service = Service::start(dir, false);

    let entry = service.data(json!({"command":"get","id":rated}));
    assert_eq!((entry["id"].as_str(), entry["revision"].as_u64(), entry["score"].as_u64()), (Some(rated.as_str()), Some(2), Some(87)));
    assert_eq!(entry["score_reason"], "线上复现后确认");
    let entry = service.data(json!({"command":"get","id":plain}));
    assert_eq!((entry["revision"].as_u64(), entry["score"].is_null()), (Some(1), true));

    let connection = rusqlite::Connection::open_with_flags(service.paths.database(), rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    assert_eq!(connection.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0)).unwrap(), 3);
    let backups: Vec<PathBuf> = std::fs::read_dir(service.paths.root.join("backups")).unwrap().map(|entry| entry.unwrap().path()).collect();
    assert_eq!(backups.len(), 1, "{backups:?}");
    let name = backups[0].file_name().unwrap().to_string_lossy().into_owned();
    assert!(name.starts_with("before-knowledge-") && name.ends_with(".sqlite3"), "{name}");
    let snapshot = rusqlite::Connection::open_with_flags(&backups[0], rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).unwrap();
    assert_eq!(snapshot.pragma_query_value(None, "user_version", |row| row.get::<_, i64>(0)).unwrap(), 2);
    let saved: (i64, Option<i64>) = snapshot.query_row("SELECT revision,score FROM experiences WHERE id=?1", [&rated], |row| Ok((row.get(0)?, row.get(1)?))).unwrap();
    assert_eq!(saved, (2, Some(87)));

    // Keyword retrieval works without any embedding model once background indexing has run.
    let hits = service.wait_until("migrated experience to be indexed", Duration::from_secs(60), |service| {
        let hits = service.data(json!({"command":"retrieve","request":{"query":"zhishuprobe42","keyword":true}}))["hits"].clone();
        hits.as_array().is_some_and(|hits| !hits.is_empty()).then_some(hits)
    });
    assert_eq!(hits.as_array().unwrap().len(), 1);
    assert_eq!((hits[0]["source_id"].as_str(), hits[0]["kind"].as_str(), hits[0]["revision"].as_u64(), hits[0]["score"].as_u64()),
        (Some(rated.as_str()), Some("experience"), Some(2), Some(87)));
    let empty = service.data(json!({"command":"retrieve","request":{"query":"zzqx-no-such-term","keyword":true}}));
    assert_eq!(empty["hits"], json!([]));
    assert_eq!(empty["policy"], "chunk-keyword-v3");
    assert_eq!(empty["degraded"], false);
    // Semantic retrieval without a model degrades to full-text search and says so, instead of
    // failing or passing off a partial result as complete.
    let degraded = service.data(json!({"command":"retrieve","request":{"query":"zhishuprobe42"}}));
    assert_eq!(degraded["hits"].as_array().unwrap().len(), 1, "{degraded}");
    assert_eq!(degraded["hits"][0]["source_id"].as_str(), Some(rated.as_str()));
    assert_eq!(degraded["policy"], "chunk-rrf-v3");
    assert_eq!(degraded["degraded"], true, "{degraded}");
    assert!(degraded["degraded_reason"].as_str().is_some_and(|reason| reason.starts_with("model_unavailable")), "{degraded}");
    // The legacy search keeps its contract: semantic modes report the missing model.
    let (code, body) = service.rpc(json!({"command":"search","request":{"query":"租户标识","mode":"hybrid","limit":5,"filter":{}}}));
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_envelope(&body, "model_unavailable");
}

#[test]
fn markdown_upload_without_model_fails_its_job_instead_of_hanging() {
    let service = Service::new();
    let job = upload(&service, "notes.md", "# 笔记\n\n没有模型时导入应明确失败。\n", json!({"title":"笔记"}));
    let job = service.wait_until("import job to settle", Duration::from_secs(30), |service| {
        let jobs = service.data(json!({"command":"jobs","id":job["id"]}));
        (jobs[0]["state"] != "queued" && jobs[0]["state"] != "parsing").then(|| jobs[0].clone())
    });
    assert_eq!(job["state"], "failed", "{job}");
    assert!(job["error"].as_str().unwrap().contains("embedding model"), "{job}");
}

fn upload(service: &Service, filename: &str, body: &str, options: Value) -> Value {
    let form = reqwest::blocking::multipart::Form::new().text("options", options.to_string())
        .part("file", reqwest::blocking::multipart::Part::bytes(body.as_bytes().to_vec()).file_name(filename.to_owned()));
    let response = service.post("/api/v1/imports").bearer_auth(TOKEN).multipart(form).send().unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = response.json().unwrap();
    assert_eq!(body["status"], "ok", "{body}");
    body["data"].clone()
}

// ---------------------------------------------------------------------------
// Tests below need the pinned embedding model (import and question answering
// both embed text). They are ignored by default and run in CI after `zhishu init`.

fn model_directory() -> PathBuf {
    let path = std::env::var_os("ZHISHU_TEST_MODEL_DIR").map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model"));
    assert!(embedding::model_present(&path), "real-model test requires the pinned model at {}; run `zhishu --data-dir .local/validation init` first", path.display());
    path
}

fn model_service() -> Service {
    let source = model_directory();
    let dir = directory();
    #[cfg(unix)]
    std::os::unix::fs::symlink(&source, dir.path().join("model")).unwrap();
    #[cfg(not(unix))]
    embedding::install_model(&dir.path().join("model"), Some(&source)).unwrap();
    Service::start(dir, false)
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_markdown_import_reaches_ready_and_serves_windows_retrieval_and_conflicts() {
    let service = model_service();
    let paragraph = "Rollback drills keep the zhishuimportprobe runbook honest. Restore the previous release, verify health checks, then reopen traffic.\n\n";
    let body = format!("# Deployment runbook\n\n{}", paragraph.repeat(600));
    assert!(body.len() > 65536);
    let job = upload(&service, "runbook.md", &body, json!({"title":"发布回滚手册","project":"ops","tags":["deploy"]}));
    let document_id = job["document_id"].as_str().unwrap().to_owned();
    let job = service.wait_until("import to finish", Duration::from_secs(600), |service| {
        let jobs = service.data(json!({"command":"jobs","id":job["id"]}));
        matches!(jobs[0]["state"].as_str(), Some("ready" | "failed")).then(|| jobs[0].clone())
    });
    assert_eq!(job["state"], "ready", "{job}");
    assert!(job["completed_chunks"].as_u64().unwrap() > 1);

    let first = service.data(json!({"command":"document","id":document_id,"offset":0}));
    assert_eq!(first["document"]["revision"], 1);
    assert_eq!(first["document"]["title"], "发布回滚手册");
    assert!(first["body"].as_str().unwrap().starts_with("# Deployment runbook"));
    let next = first["next_offset"].as_u64().expect("long document has another window");
    let second = service.data(json!({"command":"document","id":document_id,"offset":next}));
    assert_eq!(second["offset"].as_u64(), Some(next));
    assert!(second["body"].as_str().unwrap().contains("zhishuimportprobe"));

    let hits = service.data(json!({"command":"retrieve","request":{"query":"zhishuimportprobe","keyword":true,"kind":"document"}}))["hits"].clone();
    assert!(!hits.as_array().unwrap().is_empty());
    assert!(hits.as_array().unwrap().iter().all(|hit| hit["source_id"] == document_id.as_str() && hit["kind"] == "document"));
    // The similarity of "how do I roll back a release" (0.835) stays below the calibrated 0.863
    // for English queries on English documents; the full text finds "Rollback" for "roll back".
    let hits = service.data(json!({"command":"retrieve","request":{"query":"how do I roll back a release"}}))["hits"].clone();
    assert_eq!(hits[0]["source_id"], document_id.as_str());

    let (code, body) = service.rpc(json!({"command":"delete_document","id":document_id,"if_revision":2}));
    assert_eq!(code, StatusCode::CONFLICT);
    assert_envelope(&body, "revision_conflict");
    service.data(json!({"command":"delete_document","id":document_id,"if_revision":1}));
    let hits = service.data(json!({"command":"retrieve","request":{"query":"zhishuimportprobe","keyword":true}}))["hits"].clone();
    assert_eq!(hits, json!([]));
}

#[derive(Clone)]
enum Reply { Stream(Vec<String>), Stall(Vec<String>), Status(u16, String) }

struct MockModel { base_url: String, requests: Arc<Mutex<Vec<Value>>> }

fn delta(text: &str) -> String { json!({"choices":[{"index":0,"delta":{"content":text},"finish_reason":null}]}).to_string() }

fn completed(parts: &[&str]) -> Reply {
    let mut events: Vec<String> = parts.iter().map(|part| delta(part)).collect();
    events.push(json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}).to_string());
    events.push("[DONE]".into());
    Reply::Stream(events)
}

/// A loopback Chat Completions endpoint answering every request with `reply`.
fn mock_model(reply: Reply) -> MockModel {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let base_url = format!("http://{}/v1", listener.local_addr().unwrap());
    let requests = Arc::new(Mutex::new(Vec::new()));
    let recorded = requests.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(stream) = stream else { continue; };
            let (reply, recorded) = (reply.clone(), recorded.clone());
            std::thread::spawn(move || {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" { break; }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") { length = value.trim().parse().unwrap(); }
                }
                let mut body = vec![0; length];
                reader.read_exact(&mut body).unwrap();
                recorded.lock().unwrap().push(serde_json::from_slice(&body).unwrap());
                let mut stream = stream;
                match reply {
                    Reply::Status(code, body) => {
                        let _ = write!(stream, "HTTP/1.1 {code} Error\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}", body.len());
                    }
                    Reply::Stream(ref events) | Reply::Stall(ref events) => {
                        let stall = matches!(reply, Reply::Stall(_));
                        let _ = write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n");
                        for event in events {
                            if write!(stream, "data: {event}\n\n").and_then(|_| stream.flush()).is_err() { return; }
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        let start = Instant::now();
                        while stall && start.elapsed() < Duration::from_secs(60) {
                            std::thread::sleep(Duration::from_millis(50));
                            if write!(stream, ": waiting\n\n").and_then(|_| stream.flush()).is_err() { return; }
                        }
                    }
                }
            });
        }
    });
    MockModel { base_url, requests }
}

fn configure(service: &Service, model: &MockModel) {
    service.data(json!({"command":"save_settings","settings":{"base_url":model.base_url,"model":"mock-model","api_key":"",
        "context_budget_bytes":24000,"max_output_tokens":512,"timeout_seconds":30},"clear_api_key":false}));
}

fn seed_answerable(service: &Service) -> String {
    let id = uuid::Uuid::now_v7().to_string();
    let input = experience("多租户缓存键", "多租户服务的缓存键必须包含租户标识，否则不同租户会读到彼此的数据。");
    service.data(json!({"command":"add","id":id,"input":input}));
    id
}

/// Streams one question and calls `on_event` for each server-sent event until the terminal event.
fn ask(service: &Service, question: &str, mut on_event: impl FnMut(&str, &Value)) -> (String, Value) {
    let response = service.post("/api/v1/ask").bearer_auth(TOKEN).json(&json!({"question":question,"conversation_id":null})).send().unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut reader = BufReader::new(response);
    let (mut name, mut data) = (String::new(), String::new());
    loop {
        let mut line = String::new();
        assert!(reader.read_line(&mut line).unwrap() > 0, "answer stream ended without a terminal event");
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            if !data.is_empty() {
                let value: Value = serde_json::from_str(&data).unwrap();
                on_event(&name, &value);
                if name == "done" || name == "error" { return (name, value); }
            }
            name.clear(); data.clear();
        } else if let Some(value) = line.strip_prefix("event:") { name = value.trim().into(); }
        else if let Some(value) = line.strip_prefix("data:") { data.push_str(value.trim_start()); }
    }
}

fn messages(service: &Service, conversation: &str) -> Vec<Value> {
    service.data(json!({"command":"conversation","id":conversation})).as_array().unwrap().clone()
}

fn assistant_state(service: &Service, conversation: &str) -> String {
    let messages = messages(service, conversation);
    assert!(messages.iter().all(|message| message["state"] != "generating"), "{messages:?}");
    messages.last().unwrap()["state"].as_str().unwrap().to_owned()
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_answer_completes_with_valid_citations() {
    let service = model_service();
    let source = seed_answerable(&service);
    let model = mock_model(completed(&["多租户缓存键必须包含", "租户标识 [1]。"]));
    configure(&service, &model);
    let mut started = Value::Null;
    let (event, result) = ask(&service, "缓存键为什么要包含租户标识？", |name, value| if name == "started" { started = value.clone(); });
    assert_eq!(event, "done", "{result}");
    assert_eq!(result["state"], "complete");
    assert_eq!(result["answer"], "多租户缓存键必须包含租户标识 [1]。");
    assert_eq!(result["citations"][0]["source_id"], source.as_str());
    assert_eq!(result["message_id"], started["message_id"]);
    let conversation = result["conversation_id"].as_str().unwrap();
    assert_eq!(assistant_state(&service, conversation), "complete");
    let request = model.requests.lock().unwrap()[0].clone();
    assert_eq!(request["stream"], true);
    assert!(request["messages"].as_array().unwrap().last().unwrap()["content"].as_str().unwrap().contains("[1] 多租户缓存键"), "{request}");
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_answer_with_code_brackets_is_not_a_citation_error() {
    let service = model_service();
    seed_answerable(&service);
    let model = mock_model(completed(&["缓存键需要包含租户标识 [1]。读取首个元素用 `arr[0]`：\n\n```rust\nlet years = [2024];\nlet first = arr[0];\n```\n"]));
    configure(&service, &model);
    let (event, result) = ask(&service, "缓存键为什么要包含租户标识？", |_, _| {});
    assert_eq!(event, "done", "{result}");
    assert_eq!(result["state"], "complete", "{result}");
    assert_eq!(assistant_state(&service, result["conversation_id"].as_str().unwrap()), "complete");
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_answer_can_be_cancelled() {
    let service = model_service();
    seed_answerable(&service);
    let model = mock_model(Reply::Stall(vec![delta("正在分析")]));
    configure(&service, &model);
    let mut message = String::new();
    let (event, result) = ask(&service, "缓存键为什么要包含租户标识？", |name, value| {
        if name == "started" { message = value["message_id"].as_str().unwrap().to_owned(); }
        if name == "delta" {
            let response = service.post(&format!("/api/v1/messages/{message}/cancel")).bearer_auth(TOKEN).send().unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
    });
    assert_eq!(event, "error", "{result}");
    assert_eq!(result["state"], "cancelled", "{result}");
    let conversation = result["conversation_id"].as_str().unwrap();
    assert_eq!(assistant_state(&service, conversation), "cancelled");
    service.data(json!({"command":"delete_conversation","id":conversation}));
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_api_error_marks_answer_failed() {
    let service = model_service();
    seed_answerable(&service);
    let model = mock_model(Reply::Status(500, json!({"error":{"message":"mock upstream exploded"}}).to_string()));
    configure(&service, &model);
    let (event, result) = ask(&service, "缓存键为什么要包含租户标识？", |_, _| {});
    assert_eq!(event, "error", "{result}");
    assert_eq!(result["state"], "failed");
    assert!(result["error"].as_str().unwrap().contains("mock upstream exploded"), "{result}");
    let conversation = result["conversation_id"].as_str().unwrap();
    assert_eq!(assistant_state(&service, conversation), "failed");
    service.data(json!({"command":"delete_conversation","id":conversation}));
}

#[test]
#[ignore = "requires the pinned model at .local/validation/model; run after zhishu init"]
fn real_model_dropped_ask_request_does_not_leave_generating_message() {
    let service = model_service();
    seed_answerable(&service);
    let model = mock_model(completed(&["缓存键包含租户标识 [1]。"]));
    configure(&service, &model);
    // Queue queries with long questions on the read side, which answers PrepareAsk, so the
    // handler is parked waiting for it; then hang up: the handler future is dropped before
    // the answer task starts.
    let query = "缓存键必须包含租户标识，否则不同租户会读到彼此的数据。".repeat(190);
    let busy: Vec<_> = (0..24).map(|i| {
        // Distinct questions, so that each one is embedded rather than taken from the cache.
        let (http, base, query) = (service.http.clone(), service.base.clone(), format!("{i} {query}"));
        std::thread::spawn(move || http.post(format!("{base}/api/v1/rpc")).bearer_auth(TOKEN)
            .json(&json!({"protocol_version":1,"request_id":format!("busy-{i}"),"operation":{"command":"retrieve","request":{"query":query}}}))
            .send().unwrap().status())
    }).collect();
    std::thread::sleep(Duration::from_millis(300));
    let address = service.server.as_ref().unwrap().address;
    let body = json!({"question":"缓存键为什么要包含租户标识？","conversation_id":null}).to_string();
    let mut stream = TcpStream::connect(address).unwrap();
    write!(stream, "POST /api/v1/ask HTTP/1.1\r\nhost: {address}\r\nauthorization: Bearer {TOKEN}\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}", body.len()).unwrap();
    std::thread::sleep(Duration::from_millis(500));
    assert!(busy.iter().any(|query| !query.is_finished()), "the read side finished too early; the dropped-handler scenario was not exercised");
    drop(stream);
    for query in busy { assert_eq!(query.join().unwrap(), StatusCode::OK); }
    let conversation = service.wait_until("the question to be recorded", Duration::from_secs(30), |service| {
        service.data(json!({"command":"conversations"}))[0]["id"].as_str().map(str::to_owned)
    });
    let state = service.wait_until("the abandoned answer to settle", Duration::from_secs(15), |service| {
        let messages = messages(service, &conversation);
        let state = messages.last().unwrap()["state"].as_str().unwrap().to_owned();
        (state != "generating").then_some(state)
    });
    assert_eq!(state, "failed");
    service.data(json!({"command":"delete_conversation","id":conversation}));
}
