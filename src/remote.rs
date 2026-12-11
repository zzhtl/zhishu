use std::{io::{BufRead, Read}, path::Path, time::Duration};
use serde_json::Value;
use crate::{error::{ApiError, Error, Result}, knowledge::types::{AskRequest, MAX_UPLOAD_BYTES}, protocol::{MAX_MESSAGE_BYTES, Operation, Outcome, Request, Response}};

pub struct Remote { base: String, token: String, client: reqwest::blocking::Client }

impl Remote {
    pub fn from_options(server: Option<&str>, token_file: Option<&Path>) -> Result<Option<Self>> {
        let server = server.map(str::to_owned).or_else(|| std::env::var("ZHISHU_SERVER").ok());
        let Some(server) = server else { return Ok(None); };
        let url = reqwest::Url::parse(&server).map_err(|_| Error::Invalid("Invalid remote server URL".into()))?;
        let loopback = url.host_str().is_some_and(|host| matches!(host, "localhost" | "127.0.0.1" | "[::1]"));
        if (url.scheme() != "https" && !(loopback && url.scheme() == "http")) || !url.username().is_empty()
            || url.password().is_some() || url.query().is_some() || url.fragment().is_some() {
            return Err(Error::Invalid("Remote server requires HTTPS (HTTP only on loopback), without URL credentials, query or fragment".into()));
        }
        let token = match token_file { Some(path) => std::fs::read_to_string(path)?, None => std::env::var("ZHISHU_TOKEN").map_err(|_| Error::Invalid("Supply --token-file or ZHISHU_TOKEN for remote access".into()))? };
        let token = token.trim().to_owned();
        if token.len() < 32 || token.len() > 4096 { return Err(Error::Invalid("Invalid remote access token length".into())); }
        let client = reqwest::blocking::Client::builder().connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(1200)).redirect(reqwest::redirect::Policy::none()).build()
            .map_err(|error| Error::Unavailable(error.to_string()))?;
        Ok(Some(Self { base: server.trim_end_matches('/').into(), token, client }))
    }

    pub fn call(&self, operation: Operation) -> Result<Response> {
        let response = match operation {
            Operation::Import { path, options } => {
                options.validate()?;
                let size = std::fs::metadata(&path)?.len();
                if size == 0 || size > MAX_UPLOAD_BYTES { return Err(Error::Invalid("Import file must be nonempty and <=50 MiB".into())); }
                let form = reqwest::blocking::multipart::Form::new().text("options", serde_json::to_string(&options)?).file("file", path)?;
                self.client.post(format!("{}/api/v1/imports", self.base)).bearer_auth(&self.token).multipart(form).send()
            }
            operation => self.client.post(format!("{}/api/v1/rpc", self.base)).bearer_auth(&self.token).json(&Request::new(operation)).send(),
        }.map_err(|error| Error::Unavailable(format!("Remote request failed; no local fallback was attempted: {error}. For writes, inspect the item before retrying.")))?;
        read_response(response)
    }

    pub fn ask(&self, request: &AskRequest) -> Result<Response> {
        let response = self.client.post(format!("{}/api/v1/ask", self.base)).bearer_auth(&self.token).json(request).send()
            .map_err(|error| Error::Unavailable(format!("Question request failed: {error}")))?;
        if !response.status().is_success() { return read_response(response); }
        let mut reader = std::io::BufReader::new(response);
        let mut line = Vec::new();
        let mut name = String::new();
        let mut data = String::new();
        loop {
            line.clear();
            let count = reader.by_ref().take(MAX_MESSAGE_BYTES + 1).read_until(b'\n', &mut line)?;
            if count == 0 { break; }
            if line.len() as u64 > MAX_MESSAGE_BYTES { return Err(Error::Unavailable("Server event is too large".into())); }
            let value = std::str::from_utf8(&line).map_err(|_| Error::Unavailable("Server returned invalid UTF-8".into()))?.trim_end_matches(['\r', '\n']);
            if value.is_empty() {
                if matches!(name.as_str(), "done" | "error") {
                    let result: Value = serde_json::from_str(&data)?;
                    let id = result["message_id"].as_str().unwrap_or_default().to_owned();
                    if name == "error" { return Ok(Response::from_result(id, Err(Error::Unavailable(result["error"].as_str().unwrap_or("Generation failed").into())))); }
                    return Ok(Response::from_result(id, Ok(result)));
                }
                data.clear(); name.clear();
            } else if let Some(event) = value.strip_prefix("event:") { name = event.trim().into(); }
            else if let Some(value) = value.strip_prefix("data:") {
                if !data.is_empty() { data.push('\n'); }
                data.push_str(value.trim_start());
            }
        }
        Err(Error::Unavailable("Answer stream ended without a confirmed completion; inspect the conversation before retrying".into()))
    }
}

fn read_response(response: reqwest::blocking::Response) -> Result<Response> {
    let status = response.status();
    let mut bytes = Vec::new();
    response.take(MAX_MESSAGE_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MESSAGE_BYTES { return Err(Error::Unavailable("Server response exceeds 8 MiB".into())); }
    let parsed = serde_json::from_slice::<Response>(&bytes).ok();
    let message = match parsed.as_ref().map(|response| &response.result) {
        Some(Outcome::Error { error }) => Some(error.message.clone()),
        _ => serde_json::from_slice::<Value>(&bytes).ok().and_then(|value| value["error"]["message"].as_str().map(str::to_owned)),
    };
    // Authentication and transport limits are reported by status, even from an older
    // server or a reverse proxy whose error body is not a protocol envelope.
    let code = match status.as_u16() { 401 => Some("unauthorized"), 403 => Some("forbidden"), 413 => Some("too_large"), 429 => Some("rate_limited"), _ => None };
    if let Some(code) = code {
        let message = message.unwrap_or_else(|| format!("Remote server returned HTTP {}", status.as_u16()));
        let request_id = parsed.map(|response| response.request_id).unwrap_or_default();
        return Ok(Response::from_result(request_id, Err(Error::Remote(ApiError { code: code.into(), message }))));
    }
    if let Some(response) = parsed { return Ok(response); }
    Err(Error::Unavailable(format!("Remote server returned HTTP {}: {}", status.as_u16(), message.as_deref().unwrap_or("Invalid protocol response"))))
}
