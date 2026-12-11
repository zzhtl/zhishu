use serde::{Deserialize, Serialize};
use crate::{error::{Error, Result}, model::Filter};

pub const MAX_UPLOAD_BYTES: u64 = 50 * 1024 * 1024;
pub const MAX_TEXT_BYTES: usize = 20 * 1024 * 1024;
pub const TEXT_PAGE_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImportOptions {
    #[serde(default)] pub title: String,
    #[serde(default)] pub project: String,
    #[serde(default)] pub tags: Vec<String>,
    pub document_id: Option<String>,
    pub if_revision: Option<u64>,
}

impl ImportOptions {
    pub fn validate(&self) -> Result<()> {
        if self.title.len() > 2048 || self.project.len() > 512 || self.tags.len() > 64
            || self.tags.iter().any(|tag| tag.trim().is_empty() || tag.len() > 256) {
            return Err(Error::Invalid("Import metadata exceeds field limits".into()));
        }
        if self.document_id.is_some() != self.if_revision.is_some() {
            return Err(Error::Invalid("Replacing a document requires both document_id and if_revision".into()));
        }
        if self.if_revision.is_some_and(|revision| revision >= i64::MAX as u64) { return Err(Error::Invalid("Document revision exceeds the database range".into())); }
        if let Some(id) = &self.document_id { validate_id(id)?; }
        Ok(())
    }
}

pub fn validate_id(id: &str) -> Result<()> {
    uuid::Uuid::parse_str(id).map_err(|_| Error::Invalid("id must be a UUID".into()))?;
    Ok(())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ImportJob {
    pub id: String,
    pub document_id: String,
    pub filename: String,
    pub state: String,
    pub completed_chunks: usize,
    pub total_chunks: usize,
    pub error: Option<String>,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Location {
    pub page: Option<u32>,
    pub section: Option<String>,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub title: String,
    pub project: String,
    pub tags: Vec<String>,
    pub revision: u64,
    pub filename: String,
    pub media_type: String,
    pub sha256: String,
    pub text_bytes: usize,
    pub chunks: usize,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DocumentPage {
    pub document: Document,
    pub body: String,
    pub offset: usize,
    pub next_offset: Option<usize>,
    pub locations: Vec<Location>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RetrieveRequest {
    pub query: String,
    #[serde(default)] pub filter: Filter,
    #[serde(default)] pub kind: Option<String>,
    #[serde(default = "default_limit")] pub limit: usize,
    #[serde(default)] pub keyword: bool,
    #[serde(default)] pub exact: bool,
}

fn default_limit() -> usize { 10 }

impl RetrieveRequest {
    pub fn validate(&self) -> Result<()> {
        if self.query.trim().is_empty() || self.query.len() > 16384 || !(1..=50).contains(&self.limit) {
            return Err(Error::Invalid("query must be nonempty and <=16384 bytes; limit must be 1..50".into()));
        }
        if self.kind.as_ref().is_some_and(|kind| !matches!(kind.as_str(), "document" | "experience")) {
            return Err(Error::Invalid("kind must be document or experience".into()));
        }
        if self.filter.tags.len() > 64 || self.filter.tags.iter().any(|tag| tag.len() > 256)
            || self.filter.project.as_ref().is_some_and(|p| p.len() > 512) {
            return Err(Error::Invalid("Filter exceeds field limits".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Evidence {
    pub citation: usize,
    pub chunk_id: i64,
    pub source_id: String,
    pub kind: String,
    pub revision: u64,
    pub title: String,
    pub project: String,
    pub tags: Vec<String>,
    pub excerpt: String,
    pub location: Location,
    pub relevance: f64,
    pub semantic_similarity: Option<f64>,
    pub score: Option<u8>,
    pub sources: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Retrieval {
    pub hits: Vec<Evidence>,
    pub elapsed_ms: u64,
    pub indexing_pending: usize,
    pub policy: String,
    /// True when part of the requested retrieval could not run and the hits come from what
    /// remained (for example full-text search only). Absent in older responses.
    #[serde(default)] pub degraded: bool,
    #[serde(default)] pub degraded_reason: Option<String>,
}

impl Retrieval {
    pub fn degrade(&mut self, reason: String) {
        self.degraded = true;
        self.degraded_reason = Some(match self.degraded_reason.take() { Some(previous) => format!("{previous}; {reason}"), None => reason });
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Conversation {
    pub id: String,
    pub title: String,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Message {
    pub id: String,
    pub conversation_id: String,
    pub role: String,
    pub body: String,
    pub state: String,
    pub citations: Vec<Evidence>,
    pub error: Option<String>,
    pub created_at_ms: i64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AskRequest {
    pub question: String,
    pub conversation_id: Option<String>,
    #[serde(default)] pub filter: Filter,
    pub kind: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AskContext {
    pub conversation_id: String,
    pub message_id: String,
    pub history: Vec<Message>,
    pub retrieval_query: String,
    pub retrieval: Retrieval,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelSettings {
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    pub context_budget_bytes: usize,
    pub max_output_tokens: u32,
    pub timeout_seconds: u64,
}

impl Default for ModelSettings {
    fn default() -> Self {
        Self { base_url: String::new(), model: String::new(), api_key: String::new(), context_budget_bytes: 24000, max_output_tokens: 2048, timeout_seconds: 120 }
    }
}

impl ModelSettings {
    pub fn validate(&self) -> Result<()> {
        if !self.api_key.is_empty() && self.base_url.is_empty() {
            return Err(Error::Invalid("Provide the model API address before saving its key".into()));
        }
        if !self.base_url.is_empty() {
            let url = reqwest::Url::parse(&self.base_url).map_err(|_| Error::Invalid("Invalid model API URL".into()))?;
            let local = url.host_str().is_some_and(|host| matches!(host, "localhost" | "127.0.0.1" | "[::1]"));
            if (url.scheme() != "https" && !(url.scheme() == "http" && local))
                || !url.username().is_empty() || url.password().is_some() || url.query().is_some() || url.fragment().is_some() {
                return Err(Error::Invalid("Model API requires HTTPS (HTTP is allowed only on loopback), without URL credentials, query or fragment".into()));
            }
        }
        if self.model.len() > 256 || self.api_key.len() > 8192 || !(2048..=128000).contains(&self.context_budget_bytes)
            || !(128..=16384).contains(&self.max_output_tokens) || !(10..=600).contains(&self.timeout_seconds) {
            return Err(Error::Invalid("Model settings exceed supported limits".into()));
        }
        Ok(())
    }

    pub fn public(&self) -> serde_json::Value {
        serde_json::json!({"base_url":self.base_url,"model":self.model,"has_api_key":!self.api_key.is_empty(),
            "context_budget_bytes":self.context_budget_bytes,"max_output_tokens":self.max_output_tokens,"timeout_seconds":self.timeout_seconds})
    }
}
