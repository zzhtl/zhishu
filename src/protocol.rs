use serde::{Deserialize, Serialize};
use crate::{error::{ApiError, Error, Result}, model::*};

pub const PROTOCOL_VERSION: u32 = 1;
pub const MAX_MESSAGE_BYTES: u64 = 8 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub protocol_version: u32,
    pub request_id: String,
    pub operation: Operation,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "command", rename_all = "snake_case", deny_unknown_fields)]
pub enum Operation {
    /// `rerank_model` also downloads the pinned reranking model; `offline_rerank_model`
    /// imports it from a directory instead. Both are optional and default to no change.
    Init { offline_model: Option<std::path::PathBuf>, #[serde(default)] rerank_model: bool,
        #[serde(default)] offline_rerank_model: Option<std::path::PathBuf> },
    Add { id: String, input: ExperienceInput },
    Get { id: String },
    Update { id: String, if_revision: u64, input: ExperienceInput },
    Rate { id: String, if_revision: u64, score: Option<u8>, reason: String },
    Delete { id: String, if_revision: u64 },
    Search { request: SearchRequest },
    List { filter: Filter, offset: usize, limit: usize },
    Status,
    Stop,
    #[cfg(feature = "server")]
    Retrieve { request: crate::knowledge::types::RetrieveRequest },
    #[cfg(feature = "server")]
    Import { path: std::path::PathBuf, options: crate::knowledge::types::ImportOptions },
    #[cfg(feature = "server")]
    Jobs { id: Option<String>, #[serde(default)] retry: bool },
    #[cfg(feature = "server")]
    Documents { filter: Filter, offset: usize, limit: usize },
    #[cfg(feature = "server")]
    ExperienceSummaries { filter: Filter, offset: usize, limit: usize },
    #[cfg(feature = "server")]
    Document { id: String, #[serde(default)] offset: usize },
    /// Read-only: a chunk of the current version of its source and its neighbouring chunks.
    #[cfg(feature = "server")]
    Context { chunk_id: i64, #[serde(default = "one")] before: usize, #[serde(default = "one")] after: usize },
    #[cfg(feature = "server")]
    Original { id: String },
    #[cfg(feature = "server")]
    DeleteDocument { id: String, if_revision: u64 },
    #[cfg(feature = "server")]
    Conversations,
    #[cfg(feature = "server")]
    Conversation { id: String, #[serde(default)] before: Option<String> },
    #[cfg(feature = "server")]
    DeleteConversation { id: String },
    #[cfg(feature = "server")]
    PrepareAsk { request: crate::knowledge::types::AskRequest, retrieval_query: Option<String> },
    #[cfg(feature = "server")]
    FinishAsk { id: String, body: String, citations: Vec<crate::knowledge::types::Evidence>, state: String, error: Option<String> },
    #[cfg(feature = "server")]
    Settings,
    #[cfg(feature = "server")]
    SaveSettings { settings: crate::knowledge::types::ModelSettings, #[serde(default)] clear_api_key: bool },
    #[cfg(feature = "server")]
    IndexStatus,
    #[cfg(feature = "server")]
    OptimizeIndex,
    /// Read-only page of the local query log.
    #[cfg(feature = "server")]
    QueryLog { #[serde(default)] request: crate::knowledge::types::QueryLogRequest },
    /// Local-only: not accepted by the remote RPC endpoint.
    #[cfg(feature = "server")]
    QueryLogSettings { #[serde(default)] update: crate::knowledge::types::QueryLogSettingsUpdate },
    /// Local-only global reranking defaults; not accepted by the remote RPC endpoint.
    #[cfg(feature = "server")]
    RerankSettings { #[serde(default)] update: crate::rerank::RerankSettingsUpdate },
}

#[cfg(feature = "server")]
fn one() -> usize { 1 }

impl Request {
    pub fn new(operation: Operation) -> Self {
        Self { protocol_version: PROTOCOL_VERSION, request_id: uuid::Uuid::now_v7().to_string(), operation }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub protocol_version: u32,
    pub request_id: String,
    #[serde(flatten)]
    pub result: Outcome,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Outcome {
    Ok { data: serde_json::Value },
    Error { error: ApiError },
}

impl Response {
    pub fn from_result(request_id: String, result: Result<serde_json::Value>) -> Self {
        let result = match result {
            Ok(data) => Outcome::Ok { data },
            Err(error) => Outcome::Error { error: error.into() },
        };
        Self { protocol_version: PROTOCOL_VERSION, request_id, result }
    }

    pub fn into_data(self) -> Result<serde_json::Value> {
        match self.result {
            Outcome::Ok { data } => Ok(data),
            Outcome::Error { error } => Err(Error::Remote(error)),
        }
    }
}

pub fn read_message<T: serde::de::DeserializeOwned>(reader: &mut impl std::io::BufRead) -> Result<T> {
    use std::io::{BufRead, Read};
    let mut data = Vec::new();
    reader.take(MAX_MESSAGE_BYTES + 1).read_until(b'\n', &mut data)?;
    if data.len() as u64 > MAX_MESSAGE_BYTES || data.last() != Some(&b'\n') {
        return Err(Error::Invalid("IPC message is too large, incomplete, or missing newline".into()));
    }
    Ok(serde_json::from_slice(&data)?)
}

pub fn write_message(value: &impl Serialize, writer: &mut impl std::io::Write) -> Result<()> {
    let bytes = serde_json::to_vec(value)?;
    if bytes.len() as u64 >= MAX_MESSAGE_BYTES {
        return Err(Error::Invalid("Response exceeds 8 MiB; reduce result limit".into()));
    }
    writer.write_all(&bytes)?;
    writer.write_all(b"\n")?;
    writer.flush()?;
    Ok(())
}
