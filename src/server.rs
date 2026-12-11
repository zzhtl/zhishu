use std::{collections::HashMap, net::{IpAddr, SocketAddr}, path::PathBuf, sync::{Arc, Mutex}, time::{Duration, Instant}};
use axum::{Router, body::Body, extract::{ConnectInfo, DefaultBodyLimit, Multipart, Path, State, rejection::JsonRejection}, http::{HeaderMap, HeaderValue, Request as HttpRequest, StatusCode, header}, middleware::{self, Next}, response::{IntoResponse, Response as HttpResponse}, routing::{get, post}, Json};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;
use crate::{client, error::{ApiError, Error, Result}, knowledge::{db::KnowledgeDb, types::*}, paths::Paths, protocol::{Operation, Outcome, PROTOCOL_VERSION, Request, Response}};

include!(concat!(env!("OUT_DIR"), "/web_assets.rs"));

#[derive(clap::Args)]
pub struct ServeArgs {
    #[arg(long, default_value="127.0.0.1:7331")] pub bind: SocketAddr,
    #[arg(long)] pub tls_cert: Option<PathBuf>,
    #[arg(long)] pub tls_key: Option<PathBuf>,
    #[arg(long)] pub access_token_file: Option<PathBuf>,
    /// Trust X-Forwarded-Proto, X-Forwarded-Host and X-Forwarded-For from a reverse proxy.
    /// Enable only when every request reaches this service through that proxy.
    #[arg(long)] pub trusted_proxy: bool,
}

#[derive(Clone)]
pub struct AppState {
    pub paths: Paths,
    token_hash: [u8; 32],
    sessions: Arc<Mutex<HashMap<[u8; 32], Instant>>>,
    login_attempts: Arc<Mutex<HashMap<IpAddr, (Instant, usize)>>>,
    pub cancellations: Arc<Mutex<HashMap<String, CancellationToken>>>,
    pub generation_slots: Arc<tokio::sync::Semaphore>,
    secure: bool,
    trusted_proxy: bool,
}

pub struct ApiFailure(pub Error);
impl From<Error> for ApiFailure { fn from(error: Error) -> Self { Self(error) } }
impl From<std::io::Error> for ApiFailure { fn from(error: std::io::Error) -> Self { Self(error.into()) } }
impl From<serde_json::Error> for ApiFailure { fn from(error: serde_json::Error) -> Self { Self(error.into()) } }
impl IntoResponse for ApiFailure {
    fn into_response(self) -> HttpResponse { envelope(Response::from_result(String::new(), Err(self.0))) }
}

/// A web service started by [`start`]. Dropping it shuts down HTTP and its worker.
pub struct RunningServer {
    pub address: SocketAddr,
    pub token_path: PathBuf,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    thread: Option<std::thread::JoinHandle<Result<()>>>,
}

impl RunningServer {
    /// Requests shutdown and waits for the HTTP server and worker to stop.
    pub fn stop(mut self) -> Result<()> {
        if let Some(shutdown) = self.shutdown.take() { let _ = shutdown.send(()); }
        self.join()
    }

    fn join(&mut self) -> Result<()> {
        match self.thread.take() { Some(thread) => thread.join().map_err(|_| Error::Internal("Web service thread panicked".into()))?, None => Ok(()) }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() { let _ = shutdown.send(()); }
        let _ = self.join();
    }
}

pub fn run(paths: Paths, args: ServeArgs) -> Result<()> {
    let mut server = launch(paths, args, true)?;
    server.join()
}

/// Starts the web service and its worker without handling process signals.
/// Bind to port 0 to let the system choose a free port; read it from `address`.
pub fn start(paths: Paths, args: ServeArgs) -> Result<RunningServer> { launch(paths, args, false) }

fn launch(paths: Paths, args: ServeArgs, signals: bool) -> Result<RunningServer> {
    if args.tls_cert.is_some() != args.tls_key.is_some() { return Err(Error::Invalid("Supply both --tls-cert and --tls-key".into())); }
    if !args.bind.ip().is_loopback() && args.tls_cert.is_none() { return Err(Error::Invalid("Remote access requires --tls-cert and --tls-key; HTTP is restricted to loopback".into())); }
    let token_path = args.access_token_file.clone().unwrap_or_else(|| paths.root.join("access-token"));
    if !token_path.exists() {
        let mut bytes = [0u8; 32];
        getrandom::fill(&mut bytes).map_err(|error| Error::Internal(error.to_string()))?;
        let token: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
        KnowledgeDb::save_token(&token_path, &token)?;
    }
    let token = std::fs::read_to_string(&token_path)?;
    if token.trim().len() < 32 { return Err(Error::Invalid("Access token must contain at least 32 characters".into())); }
    let state = AppState { paths: paths.clone(), token_hash: digest(token.trim()), sessions: Default::default(), login_attempts: Default::default(), cancellations: Default::default(), generation_slots: Arc::new(tokio::sync::Semaphore::new(2)), secure: args.tls_cert.is_some(), trusted_proxy: args.trusted_proxy };
    let listener = std::net::TcpListener::bind(args.bind)?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    let (finished_tx, finished_rx) = tokio::sync::oneshot::channel();
    let worker_paths = paths.clone();
    let worker = std::thread::spawn(move || { let result = crate::daemon::run_service(worker_paths, ready_tx); let _ = finished_tx.send(result); });
    ready_rx.recv_timeout(Duration::from_secs(60)).map_err(|error| Error::Unavailable(format!("Worker startup failed: {error}")))?
        .map_err(Error::Unavailable)?;
    eprintln!("知书服务：http{}://{}{}；登录令牌文件：{}", if state.secure { "s" } else { "" }, address,
        if state.trusted_proxy { "（信任反向代理的 X-Forwarded-* 头）" } else { "" }, token_path.display());
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    let (shutdown_tx, shutdown_rx) = tokio::sync::oneshot::channel();
    let thread = std::thread::spawn(move || {
        let result = runtime.block_on(serve(state, listener, args, finished_rx, shutdown_rx, signals));
        runtime.shutdown_timeout(Duration::from_secs(5));
        let _ = client::call(&paths, Operation::Stop);
        // Release the data directory before returning, but never hang shutdown on a stuck worker.
        let until = Instant::now() + Duration::from_secs(10);
        while !worker.is_finished() && Instant::now() < until { std::thread::sleep(Duration::from_millis(10)); }
        if worker.is_finished() { let _ = worker.join(); }
        result
    });
    Ok(RunningServer { address, token_path, shutdown: Some(shutdown_tx), thread: Some(thread) })
}

async fn serve(state: AppState, listener: std::net::TcpListener, args: ServeArgs, mut worker: tokio::sync::oneshot::Receiver<Result<()>>, shutdown: tokio::sync::oneshot::Receiver<()>, signals: bool) -> Result<()> {
    let protected = Router::new()
        .route("/rpc", post(rpc).layer(DefaultBodyLimit::max(crate::protocol::MAX_MESSAGE_BYTES as usize)))
        .route("/imports", post(upload))
        .route("/ask", post(crate::chat::ask).layer(DefaultBodyLimit::max(64 * 1024)))
        .route("/messages/{id}/cancel", post(cancel))
        .route("/documents/{id}/original", get(original))
        .route_layer(middleware::from_fn_with_state(state.clone(), authenticate));
    let router = Router::new().nest("/api/v1", protected)
        .route("/api/v1/session", get(session).post(login).delete(logout).layer(DefaultBodyLimit::max(8192)))
        .route("/health", get(|| async { Json(json!({"status":"ok","app_version":env!("CARGO_PKG_VERSION")})) }))
        .fallback(static_asset)
        .layer(DefaultBodyLimit::max(MAX_UPLOAD_BYTES as usize + 1024 * 1024))
        .layer(middleware::from_fn(api_errors))
        .layer(middleware::from_fn(headers))
        .with_state(state.clone());
    let handle = axum_server::Handle::new();
    let service = router.into_make_service_with_connect_info::<SocketAddr>();
    let future: std::pin::Pin<Box<dyn std::future::Future<Output=std::io::Result<()>> + Send>> = if let (Some(cert), Some(key)) = (args.tls_cert, args.tls_key) {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let config = axum_server::tls_rustls::RustlsConfig::from_pem_file(cert, key).await?;
        Box::pin(axum_server::tls_rustls::from_tcp_rustls(listener, config)?.handle(handle.clone()).serve(service))
    } else { Box::pin(axum_server::from_tcp(listener)?.handle(handle.clone()).serve(service)) };
    tokio::pin!(future);
    let (result, http_finished) = tokio::select! {
        result = &mut future => (result.map_err(Error::from), true),
        result = &mut worker => (result.map_err(|error| Error::Unavailable(error.to_string())).and_then(|result| result), false),
        signal = async { if signals { tokio::signal::ctrl_c().await } else { std::future::pending().await } } => (signal.map_err(Error::from), false),
        _ = shutdown => (Ok(()), false),
    };
    if let Ok(cancellations) = state.cancellations.lock() { for token in cancellations.values() { token.cancel(); } }
    handle.graceful_shutdown(Some(Duration::from_secs(5)));
    if !http_finished { let _ = tokio::time::timeout(Duration::from_secs(6), &mut future).await; }
    result
}

pub async fn call(paths: &Paths, operation: Operation) -> Result<Value> {
    let paths = paths.clone();
    tokio::task::spawn_blocking(move || client::call(&paths, operation)?.into_data()).await
        .map_err(|error| Error::Internal(error.to_string()))?
}

async fn rpc(State(state): State<AppState>, payload: std::result::Result<Json<Request>, JsonRejection>) -> HttpResponse {
    let request = match payload { Ok(Json(request)) => request, Err(error) => return json_rejection(error) };
    let allowed = matches!(&request.operation,
        Operation::Add { .. } | Operation::Get { .. } | Operation::Update { .. } | Operation::Rate { .. } | Operation::Delete { .. }
        | Operation::Search { .. } | Operation::List { .. } | Operation::Status | Operation::Retrieve { .. } | Operation::Jobs { .. }
        | Operation::Documents { .. } | Operation::Document { .. } | Operation::DeleteDocument { .. } | Operation::Conversations
        | Operation::Conversation { .. } | Operation::DeleteConversation { .. } | Operation::Settings | Operation::SaveSettings { .. }
        | Operation::QueryLog { .. }
        | Operation::Context { .. }
        | Operation::IndexStatus | Operation::OptimizeIndex | Operation::ExperienceSummaries { .. });
    if !allowed || request.protocol_version != crate::protocol::PROTOCOL_VERSION {
        return envelope(Response::from_result(request.request_id, Err(Error::Invalid("Operation is not available through the remote API".into()))));
    }
    let id = request.request_id;
    let paths = state.paths;
    let response = tokio::task::spawn_blocking(move || client::call(&paths, request.operation)).await;
    match response {
        Ok(Ok(mut response)) => { response.request_id = id; envelope(response) }
        Ok(Err(error)) => envelope(Response::from_result(id, Err(error))),
        Err(error) => envelope(Response::from_result(id, Err(Error::Internal(error.to_string())))),
    }
}

async fn upload(State(state): State<AppState>, mut multipart: Multipart) -> std::result::Result<HttpResponse, ApiFailure> {
    let directory = state.paths.root.join("uploads");
    tokio::fs::create_dir_all(&directory).await?;
    let temporary = tempfile::tempdir_in(directory)?;
    let mut options = ImportOptions::default();
    let mut file_path = None;
    while let Some(mut field) = multipart.next_field().await.map_err(multipart_error)? {
        match field.name() {
            Some("options") => {
                let mut bytes = Vec::new();
                while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
                    if bytes.len() + chunk.len() > 32768 { return Err(Error::Invalid("Import metadata is too large".into()).into()); }
                    bytes.extend_from_slice(&chunk);
                }
                options = serde_json::from_slice(&bytes)?;
            }
            Some("file") => {
                if file_path.is_some() { return Err(Error::Invalid("Upload one file per request".into()).into()); }
                let filename = field.file_name().ok_or_else(|| Error::Invalid("Missing filename".into()))?.to_owned();
                if filename.contains(['/', '\\', '\0']) || filename.len() > 255 || filename.starts_with('.') {
                    return Err(Error::Invalid("Invalid upload filename".into()).into());
                }
                let path = temporary.path().join(filename);
                let mut file = tokio::fs::File::create(&path).await?;
                let mut length = 0u64;
                while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
                    length += chunk.len() as u64;
                    if length > MAX_UPLOAD_BYTES { return Err(too_large("Upload exceeds 50 MiB").into()); }
                    file.write_all(&chunk).await?;
                }
                file.sync_all().await?;
                file_path = Some(path);
            }
            _ => return Err(Error::Invalid("Unknown upload field".into()).into()),
        }
    }
    let path = file_path.ok_or_else(|| Error::Invalid("Missing uploaded file".into()))?;
    let result = call(&state.paths, Operation::Import { path, options }).await?;
    Ok(envelope(Response::from_result(String::new(), Ok(result))))
}

fn too_large(message: &str) -> Error { Error::Remote(ApiError { code: "too_large".into(), message: message.into() }) }

fn multipart_error(error: axum::extract::multipart::MultipartError) -> Error {
    if error.status() == StatusCode::PAYLOAD_TOO_LARGE { too_large(&error.body_text()) } else { Error::Invalid(error.body_text()) }
}

async fn original(State(state): State<AppState>, Path(id): Path<String>) -> std::result::Result<HttpResponse, ApiFailure> {
    let value = call(&state.paths, Operation::Original { id: id.clone() }).await?;
    let path = value["path"].as_str().ok_or_else(|| Error::Internal("Missing source path".into()))?;
    let file = tokio::fs::File::open(path).await?;
    let stream = tokio_util::io::ReaderStream::new(file);
    let media = value["media_type"].as_str().unwrap_or("application/octet-stream");
    Ok(([(header::CONTENT_TYPE, media.to_owned()), (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{id}.{}\"", if media == "application/pdf" { "pdf" } else if media == "text/markdown" { "md" } else { "txt" }))], Body::from_stream(stream)).into_response())
}

async fn cancel(State(state): State<AppState>, Path(id): Path<String>) -> std::result::Result<Json<Value>, ApiFailure> {
    let cancellations = state.cancellations.lock().map_err(|_| Error::Internal("Cancellation state unavailable".into()))?;
    if let Some(token) = cancellations.get(&id) { token.cancel(); }
    Ok(Json(json!({"cancelled":true})))
}

#[derive(Deserialize)]
struct Login { token: String }

async fn login(State(state): State<AppState>, ConnectInfo(address): ConnectInfo<SocketAddr>, headers: HeaderMap, payload: std::result::Result<Json<Login>, JsonRejection>) -> HttpResponse {
    let input = match payload { Ok(Json(input)) => input, Err(error) => return json_rejection(error) };
    if !same_origin(&headers, &state) { return denied(StatusCode::FORBIDDEN); }
    if input.token.len() > 4096 { return denied(StatusCode::UNAUTHORIZED); }
    {
        let Ok(mut attempts) = state.login_attempts.lock() else { return denied(StatusCode::SERVICE_UNAVAILABLE); };
        attempts.retain(|_, (time, _)| time.elapsed() < Duration::from_secs(60));
        if attempts.len() >= 2048 { return denied(StatusCode::TOO_MANY_REQUESTS); }
        let entry = attempts.entry(client_ip(&state, &headers, address)).or_insert((Instant::now(), 0));
        entry.1 += 1;
        if entry.1 > 10 { return denied(StatusCode::TOO_MANY_REQUESTS); }
    }
    if !bool::from(state.token_hash.ct_eq(&digest(input.token.trim()))) { return denied(StatusCode::UNAUTHORIZED); }
    let mut bytes = [0u8; 32];
    if getrandom::fill(&mut bytes).is_err() { return denied(StatusCode::SERVICE_UNAVAILABLE); }
    let token: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
    let Ok(mut sessions) = state.sessions.lock() else { return denied(StatusCode::SERVICE_UNAVAILABLE); };
    sessions.retain(|_, expires| *expires > Instant::now());
    if sessions.len() >= 64 { return denied(StatusCode::TOO_MANY_REQUESTS); }
    sessions.insert(digest(&token), Instant::now() + Duration::from_secs(12 * 3600));
    let cookie = format!("zhishu_session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=43200{}", if scheme(&state, &headers) == "https" { "; Secure" } else { "" });
    ([(header::SET_COOKIE, cookie)], Json(json!({"authenticated":true}))).into_response()
}

async fn session(State(state): State<AppState>, headers: HeaderMap) -> HttpResponse {
    if authorized(&state, &headers) { Json(json!({"authenticated":true})).into_response() }
    else { denied(StatusCode::UNAUTHORIZED) }
}

async fn logout(State(state): State<AppState>, headers: HeaderMap) -> HttpResponse {
    if !same_origin(&headers, &state) { return denied(StatusCode::FORBIDDEN); }
    if let Some(token) = session_token(&headers) && let Ok(mut sessions) = state.sessions.lock() { sessions.remove(&digest(token)); }
    let cookie = format!("zhishu_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0{}", if scheme(&state, &headers) == "https" { "; Secure" } else { "" });
    ([(header::SET_COOKIE, cookie)], Json(json!({"authenticated":false}))).into_response()
}

async fn authenticate(State(state): State<AppState>, request: HttpRequest<Body>, next: Next) -> HttpResponse {
    if !authorized(&state, request.headers()) { return denied(StatusCode::UNAUTHORIZED); }
    if !matches!(*request.method(), axum::http::Method::GET | axum::http::Method::HEAD)
        && !same_origin(request.headers(), &state) { return denied(StatusCode::FORBIDDEN); }
    next.run(request).await
}

fn digest(value: &str) -> [u8; 32] { Sha256::digest(value.as_bytes()).into() }

fn authorized(state: &AppState, headers: &HeaderMap) -> bool {
    if let Some(token) = headers.get(header::AUTHORIZATION).and_then(|value| value.to_str().ok()).and_then(|value| value.strip_prefix("Bearer ")) {
        return token.len() <= 4096 && bool::from(state.token_hash.ct_eq(&digest(token)));
    }
    session_token(headers).is_some_and(|token| state.sessions.lock().is_ok_and(|sessions| sessions.get(&digest(token)).is_some_and(|expires| *expires > Instant::now())))
}

fn session_token(headers: &HeaderMap) -> Option<&str> {
    headers.get(header::COOKIE)?.to_str().ok()?.split(';').find_map(|cookie| cookie.trim().strip_prefix("zhishu_session="))
}

/// First value of a proxy header, only when the proxy is trusted.
fn forwarded<'a>(state: &AppState, headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    if !state.trusted_proxy { return None; }
    headers.get(name)?.to_str().ok()?.split(',').next().map(str::trim).filter(|value| !value.is_empty())
}

/// The scheme the browser used: the TLS listener, or a trusted proxy's X-Forwarded-Proto.
fn scheme(state: &AppState, headers: &HeaderMap) -> &'static str {
    match forwarded(state, headers, "x-forwarded-proto") {
        Some(proto) if proto.eq_ignore_ascii_case("https") => "https",
        Some(proto) if proto.eq_ignore_ascii_case("http") => "http",
        _ => if state.secure { "https" } else { "http" },
    }
}

fn same_origin(headers: &HeaderMap, state: &AppState) -> bool {
    let Some(origin) = headers.get(header::ORIGIN) else { return true; };
    let host = forwarded(state, headers, "x-forwarded-host").or_else(|| headers.get(header::HOST).and_then(|value| value.to_str().ok()));
    let Some(host) = host else { return false; };
    origin.to_str().ok() == Some(format!("{}://{host}", scheme(state, headers)).as_str())
}

/// Client address for login throttling. Behind a trusted proxy this is the rightmost
/// X-Forwarded-For entry, the one the proxy itself appended; earlier entries are client-supplied.
fn client_ip(state: &AppState, headers: &HeaderMap, peer: SocketAddr) -> IpAddr {
    if !state.trusted_proxy { return peer.ip(); }
    let Some(entry) = headers.get_all("x-forwarded-for").iter().filter_map(|value| value.to_str().ok()).flat_map(|value| value.split(',')).last() else { return peer.ip(); };
    let entry = entry.trim();
    entry.parse::<IpAddr>().ok().or_else(|| entry.parse::<SocketAddr>().ok().map(|address| address.ip())).unwrap_or(peer.ip())
}

/// Error code carried in the protocol envelope for an HTTP status without a richer cause.
fn status_code(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY | StatusCode::UNSUPPORTED_MEDIA_TYPE => "invalid_input",
        StatusCode::UNAUTHORIZED => "unauthorized",
        StatusCode::FORBIDDEN => "forbidden",
        StatusCode::NOT_FOUND => "not_found",
        StatusCode::METHOD_NOT_ALLOWED => "method_not_allowed",
        StatusCode::CONFLICT => "revision_conflict",
        StatusCode::PAYLOAD_TOO_LARGE => "too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limited",
        StatusCode::SERVICE_UNAVAILABLE => "unavailable",
        _ => "internal_error",
    }
}

/// Every API error, including authentication and transport limits, uses the protocol envelope.
fn error_response(status: StatusCode, code: &str, message: &str) -> HttpResponse {
    let response = Response { protocol_version: PROTOCOL_VERSION, request_id: String::new(), result: Outcome::Error { error: ApiError { code: code.into(), message: message.into() } } };
    (status, Json(response)).into_response()
}

fn denied(status: StatusCode) -> HttpResponse {
    let message = match status {
        StatusCode::UNAUTHORIZED => "Missing or invalid access token or session",
        StatusCode::FORBIDDEN => "Request origin does not match this service; behind a TLS reverse proxy, start serve with --trusted-proxy",
        StatusCode::TOO_MANY_REQUESTS => "Too many login attempts or sessions; try again later",
        _ => status.canonical_reason().unwrap_or("Request failed"),
    };
    error_response(status, status_code(status), message)
}

pub fn json_rejection(error: JsonRejection) -> HttpResponse {
    let status = error.status();
    error_response(status, if status == StatusCode::PAYLOAD_TOO_LARGE { "too_large" } else { "invalid_input" }, &error.body_text())
}

fn envelope(response: Response) -> HttpResponse {
    let code = match &response.result {
        Outcome::Ok { .. } => StatusCode::OK,
        Outcome::Error { error } => match error.code.as_str() {
            "invalid_input" => StatusCode::BAD_REQUEST, "not_found" => StatusCode::NOT_FOUND, "revision_conflict" => StatusCode::CONFLICT,
            "unavailable" | "model_unavailable" => StatusCode::SERVICE_UNAVAILABLE, "unauthorized" => StatusCode::UNAUTHORIZED,
            "forbidden" => StatusCode::FORBIDDEN, "too_large" => StatusCode::PAYLOAD_TOO_LARGE, "rate_limited" => StatusCode::TOO_MANY_REQUESTS,
            _ => StatusCode::INTERNAL_SERVER_ERROR,
        }
    };
    (code, Json(response)).into_response()
}

/// Wraps errors produced outside the handlers (unknown API paths, wrong methods,
/// body limits) in the protocol envelope so API clients can always parse them.
async fn api_errors(request: HttpRequest<Body>, next: Next) -> HttpResponse {
    let api = request.uri().path().starts_with("/api/");
    let response = next.run(request).await;
    let status = response.status();
    let json = response.headers().get(header::CONTENT_TYPE).and_then(|value| value.to_str().ok()).is_some_and(|value| value.starts_with("application/json"));
    if !api || json || !(status.is_client_error() || status.is_server_error()) { return response; }
    let mut wrapped = error_response(status, status_code(status), status.canonical_reason().unwrap_or("Request failed"));
    if let Some(allow) = response.headers().get(header::ALLOW) { wrapped.headers_mut().insert(header::ALLOW, allow.clone()); }
    wrapped
}

async fn headers(request: HttpRequest<Body>, next: Next) -> HttpResponse {
    let mut response = next.run(request).await;
    let headers = response.headers_mut();
    headers.insert(header::X_CONTENT_TYPE_OPTIONS, HeaderValue::from_static("nosniff"));
    headers.insert(header::X_FRAME_OPTIONS, HeaderValue::from_static("DENY"));
    headers.insert(header::REFERRER_POLICY, HeaderValue::from_static("no-referrer"));
    headers.insert(header::CONTENT_SECURITY_POLICY, HeaderValue::from_static("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self'"));
    headers.entry(header::CACHE_CONTROL).or_insert(HeaderValue::from_static("no-store"));
    response
}

async fn static_asset(uri: axum::http::Uri) -> HttpResponse {
    let path = uri.path().trim_start_matches('/');
    if path.starts_with("api/") { return StatusCode::NOT_FOUND.into_response(); }
    let name = if path.is_empty() { "index.html" } else { path };
    let asset = WEB_ASSETS.iter().find(|(key, _)| *key == name);
    let Some((name, bytes)) = asset else { return StatusCode::NOT_FOUND.into_response(); };
    let media = if name.ends_with(".html") { "text/html; charset=utf-8" } else if name.ends_with(".js") { "text/javascript; charset=utf-8" }
        else if name.ends_with(".css") { "text/css; charset=utf-8" } else if name.ends_with(".svg") { "image/svg+xml" } else { "application/octet-stream" };
    ([(header::CONTENT_TYPE, media), (header::CACHE_CONTROL, if name.starts_with("assets/") { "public, max-age=31536000, immutable" } else { "no-store" })], *bytes).into_response()
}
