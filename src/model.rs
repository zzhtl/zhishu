use serde::{Deserialize, Serialize};
use crate::error::{Error, Result};

pub const DIMENSIONS: usize = 384;
pub const MAX_BODY_BYTES: usize = 1024 * 1024;
pub const RELEVANCE_BAND: f64 = 0.02;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperienceInput {
    pub title: String,
    pub body: String,
    #[serde(default)]
    pub project: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub applicability: String,
    #[serde(default)]
    pub sources: Vec<String>,
    #[serde(default)]
    pub score: Option<u8>,
    #[serde(default)]
    pub score_reason: String,
}

impl ExperienceInput {
    pub fn validate(&self) -> Result<()> {
        if self.title.trim().is_empty() || self.body.trim().is_empty() {
            return Err(Error::Invalid("title and body must not be empty".into()));
        }
        if self.title.len() > 2048 || self.body.len() > MAX_BODY_BYTES
            || self.project.len() > 512 || self.applicability.len() > 8192
            || self.score_reason.len() > 8192 || self.tags.len() > 64
            || self.sources.len() > 64 || self.tags.iter().any(|x| x.trim().is_empty() || x.len() > 256)
            || self.sources.iter().any(|x| x.trim().is_empty() || x.len() > 4096)
        {
            return Err(Error::Invalid("Experience exceeds field size limits; see `zhishu schema`".into()));
        }
        validate_score(self.score)
    }
}

pub fn validate_score(score: Option<u8>) -> Result<()> {
    if score.is_some_and(|s| s > 100) {
        return Err(Error::Invalid("score must be an integer from 0 to 100, or null".into()));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Experience {
    pub id: String,
    #[serde(flatten)]
    pub content: ExperienceInput,
    pub revision: u64,
    pub created_at_ms: i64,
    pub updated_at_ms: i64,
}

#[derive(Debug, Clone)]
pub struct EmbeddedChunk {
    pub start: usize,
    pub end: usize,
    pub vector: Vec<f32>,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum SearchMode {
    #[default]
    Hybrid,
    Semantic,
    Keyword,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Filter {
    pub project: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchRequest {
    pub query: String,
    #[serde(default)]
    pub mode: SearchMode,
    #[serde(default = "default_limit")]
    pub limit: usize,
    #[serde(default)]
    pub filter: Filter,
}

fn default_limit() -> usize { 5 }

impl SearchRequest {
    pub fn validate(&self) -> Result<()> {
        if self.query.trim().is_empty() || self.query.len() > 16384 {
            return Err(Error::Invalid("query must be nonempty and at most 16384 UTF-8 bytes".into()));
        }
        if !(1..=100).contains(&self.limit) {
            return Err(Error::Invalid("limit must be between 1 and 100".into()));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchHit {
    pub experience: Experience,
    pub mode: SearchMode,
    pub relevance: f64,
    pub semantic_similarity: Option<f64>,
    pub excerpt: String,
    pub excerpt_start: usize,
    pub excerpt_end: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchResult {
    pub hits: Vec<SearchHit>,
    pub threshold: Option<f64>,
    pub elapsed_ms: u64,
}

pub fn now_ms() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis().min(i64::MAX as u128) as i64).unwrap_or(0)
}
