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
    /// Neighbouring chunks of the same source version to return before and after each hit
    /// (0..=MAX_RETRIEVE_CONTEXT). 0 returns only the hit's own passage.
    #[serde(default)] pub context: usize,
    /// Rerank the fused candidates with the local cross-encoder; omitted follows the global
    /// rerank setting. Ignored for keyword retrieval.
    #[serde(default)] pub rerank: Option<bool>,
    /// Longest excerpt to return, in characters (1..=MAX_EXCERPT_CHARS). A longer excerpt is
    /// cut at a character boundary and its hit marked `excerpt_truncated`; `location` still
    /// spans the whole passage. Omitted returns whole passages.
    #[serde(default, skip_serializing_if = "Option::is_none")] pub excerpt_chars: Option<usize>,
    /// Hit fields to return, from EVIDENCE_FIELDS; omitted returns every field. Only the
    /// hits are reduced, not the rest of the response.
    #[serde(default, skip_serializing_if = "Option::is_none")] pub fields: Option<Vec<String>>,
    /// Return no hits when the best evidence is only a weak match (`MatchQuality::Weak`); the
    /// response still says `match_quality: "weak"`. Off by default.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub drop_weak: bool,
}

fn default_limit() -> usize { 10 }

pub const MAX_RETRIEVE_CONTEXT: usize = 2;
/// Upper bound of `retrieve.excerpt_chars`.
pub const MAX_EXCERPT_CHARS: usize = 65_536;
/// Names of the hit (`Evidence`) fields that `retrieve.fields` can select.
pub const EVIDENCE_FIELDS: &[&str] = &["citation", "chunk_id", "source_id", "kind", "revision", "title", "project", "tags", "excerpt", "excerpt_truncated",
    "location", "relevance", "relative_score", "semantic_similarity", "score", "sources", "applicability", "score_reason", "updated_at_ms", "section_path",
    "context", "duplicates", "rerank_score"];
/// Largest `retrieve.limit`. Hits are always assembled for this many and then cut to the
/// requested limit, so the results for a smaller limit are a prefix of those for a larger one.
pub const MAX_RETRIEVE_LIMIT: usize = 50;
/// Upper bound of `before` and `after` in the `context` operation.
pub const MAX_CONTEXT_CHUNKS: usize = 10;

impl RetrieveRequest {
    pub fn validate(&self) -> Result<()> {
        if self.query.trim().is_empty() || self.query.len() > 16384 || !(1..=MAX_RETRIEVE_LIMIT).contains(&self.limit) {
            return Err(Error::Invalid("query must be nonempty and <=16384 bytes; limit must be 1..50".into()));
        }
        if self.kind.as_ref().is_some_and(|kind| !matches!(kind.as_str(), "document" | "experience")) {
            return Err(Error::Invalid("kind must be document or experience".into()));
        }
        if self.context > MAX_RETRIEVE_CONTEXT { return Err(Error::Invalid(format!("context must be 0..={MAX_RETRIEVE_CONTEXT}"))); }
        if self.excerpt_chars.is_some_and(|chars| !(1..=MAX_EXCERPT_CHARS).contains(&chars)) {
            return Err(Error::Invalid(format!("excerpt_chars must be 1..={MAX_EXCERPT_CHARS}")));
        }
        if let Some(fields) = &self.fields {
            if fields.is_empty() || fields.len() > EVIDENCE_FIELDS.len() { return Err(Error::Invalid(format!("fields must name 1..={} hit fields", EVIDENCE_FIELDS.len()))); }
            if let Some(field) = fields.iter().find(|field| !EVIDENCE_FIELDS.contains(&field.as_str())) {
                return Err(Error::Invalid(format!("Unknown hit field {field:?}; fields are {}", EVIDENCE_FIELDS.join(", "))));
            }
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
    /// The excerpt was cut to the requested `excerpt_chars`; absent when it is whole.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")] pub excerpt_truncated: bool,
    pub location: Location,
    pub relevance: f64,
    /// `relevance` divided by the highest relevance among the hits `retrieve` assembled (before
    /// the limit cut it), so in 0..=1 and the same for every limit. Null outside `retrieve` and
    /// in older responses.
    #[serde(default)] pub relative_score: Option<f64>,
    pub semantic_similarity: Option<f64>,
    pub score: Option<u8>,
    pub sources: Vec<String>,
    /// Experience applicability; null for documents and empty applicability. Absent in older responses.
    #[serde(default)] pub applicability: Option<String>,
    /// Reason given with the experience score; null for documents and empty reasons.
    #[serde(default)] pub score_reason: Option<String>,
    /// When the cited source last changed: the experience revision or the document's
    /// current version, in UTC Unix milliseconds.
    #[serde(default)] pub updated_at_ms: Option<i64>,
    /// Markdown headings from the outermost to the passage's own section; null when the
    /// source has no headings (text, PDF, experiences).
    #[serde(default)] pub section_path: Option<Vec<String>>,
    /// Text of the neighbouring chunks, present when the request asked for context. Passages
    /// never repeat text of the hit itself or of each other.
    #[serde(default, skip_serializing_if = "Option::is_none")] pub context: Option<EvidenceContext>,
    /// Passages of other sources with the same content that were left out of the results in
    /// favour of this higher-ranked hit.
    #[serde(default, skip_serializing_if = "Vec::is_empty")] pub duplicates: Vec<DuplicateRef>,
    /// Cross-encoder relevance in 0..1 when the retrieval was reranked; null otherwise.
    #[serde(default)] pub rerank_score: Option<f64>,
}

/// Part of a chunk: `text` is the source body over `location`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Passage {
    pub chunk_id: i64,
    pub text: String,
    pub location: Location,
}

/// Neighbouring passages in document order: `before` ends where the hit starts.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EvidenceContext {
    pub before: Vec<Passage>,
    pub after: Vec<Passage>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateRef {
    pub source_id: String,
    pub chunk_id: i64,
}

/// A chunk of the current version of a source with its neighbours (the `context` operation).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ContextPage {
    pub source_id: String,
    pub kind: String,
    pub revision: u64,
    pub title: String,
    pub project: String,
    pub tags: Vec<String>,
    pub chunk: Passage,
    pub before: Vec<Passage>,
    pub after: Vec<Passage>,
    /// Further chunks exist before the first or after the last returned passage.
    pub more_before: bool,
    pub more_after: bool,
}

/// `vector_index` in `index_status`. Build parameters are null until the IVF index exists.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VectorIndexStatus {
    /// How queries search the vectors: `exact` (a scan of every row, below `index_min_rows`
    /// and until the index is built) or `ivf` (the index with `nprobes` probes).
    pub mode: String,
    /// Rows from which the IVF index is built.
    pub index_min_rows: usize,
    pub rows_at_build: Option<usize>,
    pub partitions: Option<u32>,
    pub nprobes: Option<usize>,
    pub rows_now: usize,
    /// UTC Unix milliseconds when the index was last built.
    pub last_build_ms: Option<i64>,
    /// Why it was last built: missing, unrecorded, growth, shrink or recall.
    pub last_build_reason: Option<String>,
    /// Share of the exact 20 nearest neighbours that the index returned for query-like
    /// vectors (sampled heading paths and titles embedded as queries).
    pub sampled_recall_at_20: Option<f64>,
    pub build_duration_ms: Option<u64>,
    pub recall_checked_at_ms: Option<i64>,
    /// Why the next maintenance rebuilds the index; null when no rebuild is due.
    pub rebuild_pending: Option<String>,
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
    /// True only when the cross-encoder scored the candidates and the hits are in its order.
    #[serde(default)] pub rerank_applied: bool,
    /// Why reranking did not apply (disabled, keyword, model_missing, ...); null when it did.
    #[serde(default)] pub rerank_reason: Option<String>,
    /// How well the best evidence matches the query, judged before the limit and reranking
    /// cut the hits. Absent in older responses.
    #[serde(default)] pub match_quality: MatchQuality,
}

/// `Retrieval::match_quality`. The serialized names are part of the API and do not change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MatchQuality {
    /// Some passage is close in meaning to the query or contains enough of its words.
    #[default]
    Strong,
    /// There are hits, but none is close in meaning and none contains enough of the query's
    /// words: the knowledge base probably has no answer and the hits are only related.
    Weak,
    /// No hits.
    #[serde(rename = "none")]
    Empty,
}

impl Retrieval {
    /// Cuts every excerpt longer than `chars` characters (see `RetrieveRequest::excerpt_chars`).
    pub fn shorten_excerpts(&mut self, chars: usize) {
        for hit in &mut self.hits {
            if let Some((end, _)) = hit.excerpt.char_indices().nth(chars) {
                hit.excerpt.truncate(end);
                hit.excerpt_truncated = true;
            }
        }
    }

    /// This retrieval as JSON with only the selected hit fields (`RetrieveRequest::fields`).
    pub fn to_value(&self, fields: Option<&[String]>) -> Result<serde_json::Value> {
        let mut value = serde_json::to_value(self)?;
        if let (Some(fields), Some(hits)) = (fields, value.get_mut("hits").and_then(serde_json::Value::as_array_mut)) {
            for hit in hits.iter_mut().filter_map(serde_json::Value::as_object_mut) { hit.retain(|key, _| fields.iter().any(|field| field == key)); }
        }
        Ok(value)
    }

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

pub const QUERY_LOG_RETENTION_DAYS: u32 = 90;
pub const QUERY_LOG_MAX_ENTRIES: u32 = 20_000;

/// Local query-log policy. Stored in the SQLite metadata table and changed only
/// through the local `query_log_settings` operation, never through the remote API.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueryLogSettings {
    pub enabled: bool,
    pub retention_days: u32,
    pub max_entries: u32,
}

impl Default for QueryLogSettings {
    fn default() -> Self { Self { enabled: true, retention_days: QUERY_LOG_RETENTION_DAYS, max_entries: QUERY_LOG_MAX_ENTRIES } }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryLogSettingsUpdate {
    #[serde(default)] pub enabled: Option<bool>,
    #[serde(default)] pub retention_days: Option<u32>,
    #[serde(default)] pub max_entries: Option<u32>,
    /// Delete every stored entry; independent of enabling or disabling the log.
    #[serde(default)] pub clear: bool,
}

impl QueryLogSettingsUpdate {
    pub fn validate(&self) -> Result<()> {
        if self.retention_days.is_some_and(|days| !(1..=3650).contains(&days)) || self.max_entries.is_some_and(|count| !(1..=1_000_000).contains(&count)) {
            return Err(Error::Invalid("retention_days must be 1..3650 and max_entries 1..1000000".into()));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QueryLogRequest {
    /// Return entries with an id lower than this cursor (the previous page's next_before).
    #[serde(default)] pub before: Option<i64>,
    #[serde(default = "default_log_limit")] pub limit: usize,
    /// Only queries that returned no hits.
    #[serde(default)] pub zero_hits: bool,
    /// search or retrieve; omitted returns both.
    #[serde(default)] pub command: Option<String>,
}

fn default_log_limit() -> usize { 50 }

impl Default for QueryLogRequest {
    fn default() -> Self { Self { before: None, limit: default_log_limit(), zero_hits: false, command: None } }
}

impl QueryLogRequest {
    pub fn validate(&self) -> Result<()> {
        if !(1..=200).contains(&self.limit) || self.before.is_some_and(|id| id <= 0) {
            return Err(Error::Invalid("limit must be 1..200 and before must be a positive entry id".into()));
        }
        if self.command.as_ref().is_some_and(|command| !matches!(command.as_str(), "search" | "retrieve")) {
            return Err(Error::Invalid("command must be search or retrieve".into()));
        }
        Ok(())
    }
}

/// One returned result. Search hits are whole experiences, so chunk_id is null and
/// start/end are the excerpt range; retrieve hits name the cited passage.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QueryLogHit {
    pub source_id: String,
    pub kind: String,
    pub revision: u64,
    pub chunk_id: Option<i64>,
    pub start: usize,
    pub end: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryLogEntry {
    pub id: i64,
    pub created_at_ms: i64,
    pub command: String,
    pub mode: String,
    pub query: String,
    pub filter: Filter,
    pub kind: Option<String>,
    pub limit: usize,
    pub hit_count: usize,
    pub hits: Vec<QueryLogHit>,
    pub elapsed_ms: u64,
    pub policy: String,
    /// The retrieve response's `degraded` flag: part of the retrieval could not run. Always
    /// false for the legacy search, which fails instead of degrading.
    pub degraded: bool,
    /// The retrieve response's `degraded_reason`; null when not degraded.
    pub degraded_reason: Option<String>,
    /// Retrieve only: published content was still waiting for the unified index, so the
    /// result may lack current content. Pending imports and index maintenance do not count.
    pub index_stale: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryLogPage {
    pub settings: QueryLogSettings,
    /// Stored entries matching zero_hits/command, ignoring the page cursor.
    pub total: usize,
    pub entries: Vec<QueryLogEntry>,
    pub next_before: Option<i64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueryLogStatus {
    pub settings: QueryLogSettings,
    pub stored_entries: usize,
    pub removed_entries: usize,
}
