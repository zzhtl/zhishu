//! Optional local cross-encoder reranking of `retrieve` results.
//!
//! `retrieve` fuses full-text and vector candidates by RRF. When reranking applies, the
//! fused list is widened to the configured candidate count, every candidate is scored as a
//! (query, title + excerpt) pair by a pinned cross-encoder, candidates below the calibrated
//! relevance gate are dropped, and the rest are reordered by that score and cut to the
//! requested limit.
//!
//! The model is managed like the embedding model: `zhishu init --rerank-model` downloads the
//! pinned revision, `--offline-rerank-model DIR` imports it, and every file is verified
//! against its SHA-256 before use (see assets/rerank-model-manifest.json). It is loaded on
//! first use and released after [`RELEASE_IDLE`] without reranking. Without a usable model
//! `retrieve` keeps the fused order, reports `rerank_applied: false` with the reason, and
//! never fails because of reranking.
use std::{fs::File, io::Write, path::{Path, PathBuf}, time::{Duration, Instant}};
use fastembed::{OnnxSource, RerankInitOptionsUserDefined, TextRerank, TokenizerFiles, UserDefinedRerankingModel};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use crate::{embedding::{ModelFile, hash_file}, error::{Error, Result},
    knowledge::{Knowledge, types::{Evidence, MatchQuality, Retrieval, RetrieveRequest}}, paths::Paths};

/// A pinned reranking model. `threshold` is the relevance gate on the raw model logit,
/// computed by `evaluate_retrieve --rerank-calibrate` from the calibration split only.
pub struct ModelSpec {
    pub id: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    pub license: &'static str,
    pub onnx: &'static str,
    pub files: &'static [ModelFile],
    pub threshold: Option<f32>,
}

/// BAAI/bge-reranker-base: MIT, Chinese and English, XLM-RoBERTa base (278M parameters).
pub const BGE_RERANKER_BASE: ModelSpec = ModelSpec {
    id: "bge-reranker-base", repository: "BAAI/bge-reranker-base", revision: "2cfc18c9415c912f9d8155881c133215df768a70", license: "MIT",
    onnx: "onnx/model.onnx",
    files: &[
        ModelFile { path: "onnx/model.onnx", sha256: "15b9a8c3da82eddf263df571281166e00e9308fe19d077084b642ebfcaf06d2b" },
        ModelFile { path: "tokenizer.json", sha256: "9eb652ac4e40cc093272bbbe0f55d521cf67570060227109b5cdc20945a4489e" },
        ModelFile { path: "config.json", sha256: "289adf7ada1eb6b4afa7589a48a032d45a076cf2e46dcdb3b4cabc33be14f708" },
        ModelFile { path: "special_tokens_map.json", sha256: "d5469a60db23249c7f8945013d78df30b44b6bf686c6bb4740f4223f77b1b535" },
        ModelFile { path: "tokenizer_config.json", sha256: "a1d6bc8734a6f635dc158508bef000f8e2e5a759c7d92f984b2c86e5ff53425b" },
    ],
    // `evaluate_retrieve --rerank-calibrate` on the calibration split: the midpoint between the
    // lowest positive (c14, -3.725) and the highest negative below it (c31, -8.051).
    threshold: Some(-5.888),
};

/// jinaai/jina-reranker-v2-base-multilingual (fp32): CC-BY-NC-4.0, evaluated for comparison only.
pub const JINA_RERANKER_V2: ModelSpec = ModelSpec {
    id: "jina-reranker-v2-base-multilingual", repository: "jinaai/jina-reranker-v2-base-multilingual", revision: "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9", license: "CC-BY-NC-4.0",
    onnx: "onnx/model.onnx",
    files: &[
        ModelFile { path: "onnx/model.onnx", sha256: "0ef3f7978f7bc52360864d74edc1a0e03d159af770a7767c4d5943496e616012" },
        ModelFile { path: "tokenizer.json", sha256: "3a56def25aa40facc030ea8b0b87f3688e4b3c39eb8b45d5702b3a1300fe2a20" },
        ModelFile { path: "config.json", sha256: JINA_CONFIG },
        ModelFile { path: "special_tokens_map.json", sha256: JINA_SPECIAL_TOKENS },
        ModelFile { path: "tokenizer_config.json", sha256: JINA_TOKENIZER_CONFIG },
    ],
    threshold: None,
};

/// The int8 export from the same jina revision, evaluated for latency only.
pub const JINA_RERANKER_V2_INT8: ModelSpec = ModelSpec {
    id: "jina-reranker-v2-base-multilingual-int8", repository: "jinaai/jina-reranker-v2-base-multilingual", revision: "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9", license: "CC-BY-NC-4.0",
    onnx: "onnx/model_int8.onnx",
    files: &[
        ModelFile { path: "onnx/model_int8.onnx", sha256: "c5220cf8fe023f8aa0ed2a3eb787d4451a7f17cf53f6b787e35718dd4b8815c3" },
        ModelFile { path: "tokenizer.json", sha256: "3a56def25aa40facc030ea8b0b87f3688e4b3c39eb8b45d5702b3a1300fe2a20" },
        ModelFile { path: "config.json", sha256: JINA_CONFIG },
        ModelFile { path: "special_tokens_map.json", sha256: JINA_SPECIAL_TOKENS },
        ModelFile { path: "tokenizer_config.json", sha256: JINA_TOKENIZER_CONFIG },
    ],
    threshold: None,
};

const JINA_CONFIG: &str = "af16fe07e9b623d5a47b42bde0daba1b6510344212c03363145c51a81e9e4572";
const JINA_SPECIAL_TOKENS: &str = "8c785abebea9ae3257b61681b4e6fd8365ceafde980c21970d001e834cf10835";
const JINA_TOKENIZER_CONFIG: &str = "4bf8eb7ce5367af6f7bcef4bef6fa5945c345ee5a7ecbe6464712a7d96f98015";

/// rozgo/bge-reranker-v2-m3: the ONNX export fastembed uses for BAAI/bge-reranker-v2-m3
/// (Apache-2.0); 568M parameters with external weights.
pub const BGE_RERANKER_V2_M3: ModelSpec = ModelSpec {
    id: "bge-reranker-v2-m3", repository: "rozgo/bge-reranker-v2-m3", revision: "fbd57b17b4db111a9d16813bb08b4c804fac18e9", license: "Apache-2.0 (BAAI/bge-reranker-v2-m3)",
    onnx: "model.onnx",
    files: &[
        ModelFile { path: "model.onnx", sha256: "3af844cd2de818a95d2b5de5893a336836312c8ade03f53b286ac6beae080321" },
        ModelFile { path: "model.onnx.data", sha256: "84b66c787b9b98977a16d5c993a3959210a214c98fc3466da263c949c2068945" },
        ModelFile { path: "tokenizer.json", sha256: "8bf8afbfd11306bd872018c53bfdf2e160a56f8edbcf49933324404791c148d3" },
        ModelFile { path: "config.json", sha256: "835fe05211a0d1535b5cd2accb6d788ad142bdc507f8a8bd7287727915d9d61f" },
        ModelFile { path: "special_tokens_map.json", sha256: JINA_SPECIAL_TOKENS },
        ModelFile { path: "tokenizer_config.json", sha256: "7e4c1cc848840aeccdd763458c18dd525eb0f795c992e00ebe9c28554e7db2d4" },
    ],
    threshold: None,
};

/// Every model the evaluation compares; [`MODEL`] is the one `init` installs.
pub const MODELS: &[&ModelSpec] = &[&BGE_RERANKER_BASE, &JINA_RERANKER_V2, &JINA_RERANKER_V2_INT8, &BGE_RERANKER_V2_M3];
pub const MODEL: &ModelSpec = &BGE_RERANKER_BASE;

/// ONNX Runtime intra-op threads, the same budget as the embedding model.
pub const THREADS: usize = 2;
/// Token window of one (query, passage) pair; longer passages are truncated.
pub const MAX_TOKENS: usize = 512;
/// Passage bytes handed to the tokenizer; more cannot fit into the token window anyway.
pub const PASSAGE_BYTES: usize = 4096;
/// Pairs per model call. Candidates are batched in length order to limit padding.
pub const BATCH: usize = 8;
/// A loaded model is released after this long without reranking, the same period after
/// which an automatically started worker exits.
pub const RELEASE_IDLE: Duration = Duration::from_secs(300);
/// A model that failed to load is not retried (and re-hashed) before this delay.
pub const RETRY_AFTER: Duration = Duration::from_secs(60);

/// Off by default: on two cores the P95 increment of every evaluated model is seconds, far over
/// the 300 ms budget (see the retrieve evaluation in the README).
pub const DEFAULT_ENABLED: bool = false;
pub const DEFAULT_CANDIDATES: usize = 30;
/// `Knowledge::retrieve` accepts at most 50 results; the candidate window stays within it.
pub const MAX_CANDIDATES: usize = 50;

pub fn model_dir(paths: &Paths) -> PathBuf { paths.root.join("rerank-model") }

pub fn find(id: &str) -> Option<&'static ModelSpec> { MODELS.iter().copied().find(|spec| spec.id == id) }

pub fn present(directory: &Path, spec: &ModelSpec) -> bool { spec.files.iter().all(|file| directory.join(file.path).is_file()) }

pub fn verify(directory: &Path, spec: &ModelSpec) -> Result<()> {
    for file in spec.files {
        let path = directory.join(file.path);
        let hash = hash_file(&path).map_err(|error| Error::ModelUnavailable(format!("{}: {error}", path.display())))?;
        if hash != file.sha256 { return Err(Error::ModelMismatch(format!("Reranking model checksum mismatch: {}", path.display()))); }
    }
    Ok(())
}

/// Bytes of the model files on disk.
pub fn size(directory: &Path, spec: &ModelSpec) -> Result<u64> {
    spec.files.iter().map(|file| Ok(std::fs::metadata(directory.join(file.path))?.len())).sum()
}

/// Downloads (or copies from `offline`) only the pinned files, verifying each before it
/// replaces the installed one. Retrieval never uses the network.
pub fn install(directory: &Path, spec: &ModelSpec, offline: Option<&Path>) -> Result<()> {
    std::fs::create_dir_all(directory)?;
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(directory.join("install.lock"))?;
    fs2::FileExt::lock_exclusive(&lock)?;
    let client = reqwest::blocking::Client::builder().connect_timeout(Duration::from_secs(30))
        .timeout(Duration::from_secs(3600)).build().map_err(|error| Error::Unavailable(error.to_string()))?;
    for file in spec.files {
        let target = directory.join(file.path);
        if hash_file(&target).ok().as_deref() == Some(file.sha256) { continue; }
        if let Some(parent) = target.parent() { std::fs::create_dir_all(parent)?; }
        let mut temporary = target.clone().into_os_string();
        temporary.push(".download");
        let temporary = PathBuf::from(temporary);
        if let Some(source) = offline {
            std::fs::copy(source.join(file.path), &temporary)
                .map_err(|error| Error::Invalid(format!("Cannot import reranking model file {}: {error}", source.join(file.path).display())))?;
        } else {
            eprintln!("Downloading pinned reranking model file: {}", file.path);
            let url = format!("https://huggingface.co/{}/resolve/{}/{}", spec.repository, spec.revision, file.path);
            let mut response = client.get(url).send().and_then(|response| response.error_for_status())
                .map_err(|error| Error::Unavailable(format!("Reranking model download failed: {error}; an offline import is supported")))?;
            let mut output = File::create(&temporary)?;
            std::io::copy(&mut response, &mut output)?;
            output.flush()?;
            output.sync_all()?;
        }
        if hash_file(&temporary)? != file.sha256 {
            let _ = std::fs::remove_file(&temporary);
            return Err(Error::ModelMismatch(format!("Downloaded/imported reranking model file has incorrect checksum: {}", file.path)));
        }
        // Windows rename cannot replace an existing file; the verified replacement is kept.
        if target.exists() { std::fs::remove_file(&target)?; }
        std::fs::rename(&temporary, &target)?;
    }
    verify(directory, spec)
}

/// Scores (query, passage) pairs. Implemented by the ONNX cross-encoder and by test doubles.
pub trait Scorer: Send {
    /// Raw relevance logits, one per passage, in input order.
    fn score(&mut self, query: &str, passages: &[String]) -> Result<Vec<f32>>;
}

pub struct CrossEncoder { model: TextRerank }

impl CrossEncoder {
    pub fn load(directory: &Path, spec: &ModelSpec) -> Result<Self> {
        verify(directory, spec)?;
        let files = TokenizerFiles {
            tokenizer_file: std::fs::read(directory.join("tokenizer.json"))?,
            config_file: std::fs::read(directory.join("config.json"))?,
            special_tokens_map_file: std::fs::read(directory.join("special_tokens_map.json"))?,
            tokenizer_config_file: std::fs::read(directory.join("tokenizer_config.json"))?,
        };
        // Loading from the file lets ONNX Runtime resolve external weight files.
        let model = UserDefinedRerankingModel::new(OnnxSource::File(directory.join(spec.onnx)), files);
        let model = TextRerank::try_new_from_user_defined(model, RerankInitOptionsUserDefined::new()
            .with_max_length(MAX_TOKENS).with_intra_threads(THREADS)
            .with_session_config("session.intra_op.allow_spinning", "0")
            .with_session_config("session.inter_op.allow_spinning", "0"))
            .map_err(|error| Error::ModelUnavailable(error.to_string()))?;
        Ok(Self { model })
    }
}

impl Scorer for CrossEncoder {
    fn score(&mut self, query: &str, passages: &[String]) -> Result<Vec<f32>> {
        let mut order: Vec<usize> = (0..passages.len()).collect();
        order.sort_by_key(|index| passages[*index].len());
        let mut scores = vec![f32::NAN; passages.len()];
        for batch in order.chunks(BATCH) {
            let texts: Vec<&str> = batch.iter().map(|index| passages[*index].as_str()).collect();
            for result in self.model.rerank(query, texts.as_slice(), false, Some(BATCH)).map_err(|error| Error::Internal(error.to_string()))? {
                let slot = batch.get(result.index).ok_or_else(|| Error::Internal("Reranker returned an unknown passage index".into()))?;
                scores[*slot] = result.score;
            }
        }
        if scores.iter().any(|score| !score.is_finite()) { return Err(Error::Internal("Reranker returned a missing or non-finite score".into())); }
        Ok(scores)
    }
}

/// Work done by the most recent [`retrieve`], for diagnostics and the evaluation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RerankStats {
    /// Candidates that were scored.
    pub candidates: usize,
    /// Candidates removed by the relevance gate.
    pub dropped: usize,
    /// Model loading time when this call loaded it.
    pub load_ms: Option<f64>,
    /// Passage preparation and model inference.
    pub score_ms: f64,
}

/// Lazily loaded reranking model with its relevance gate.
pub struct Reranker {
    directory: PathBuf,
    spec: Option<&'static ModelSpec>,
    threshold: Option<f32>,
    scorer: Option<Box<dyn Scorer>>,
    last_used: Instant,
    failed: Option<(Instant, String)>,
    stats: RerankStats,
}

impl Reranker {
    /// The pinned product model in `directory`, gated by its calibrated threshold.
    pub fn new(directory: PathBuf) -> Self { Self::with_model(directory, MODEL) }

    pub fn with_model(directory: PathBuf, spec: &'static ModelSpec) -> Self {
        Self { directory, spec: Some(spec), threshold: spec.threshold, scorer: None, last_used: Instant::now(), failed: None, stats: RerankStats::default() }
    }

    /// An already loaded scorer; it is never released for idleness because it cannot be reloaded.
    pub fn with_scorer(scorer: Box<dyn Scorer>, threshold: Option<f32>) -> Self {
        Self { directory: PathBuf::new(), spec: None, threshold, scorer: Some(scorer), last_used: Instant::now(), failed: None, stats: RerankStats::default() }
    }

    pub fn spec(&self) -> Option<&'static ModelSpec> { self.spec }
    pub fn directory(&self) -> &Path { &self.directory }
    pub fn threshold(&self) -> Option<f32> { self.threshold }
    pub fn set_threshold(&mut self, threshold: Option<f32>) { self.threshold = threshold; }
    pub fn loaded(&self) -> bool { self.scorer.is_some() }
    pub fn present(&self) -> bool { self.spec.is_none_or(|spec| present(&self.directory, spec)) }
    pub fn last_stats(&self) -> RerankStats { self.stats }

    /// Name recorded in the retrieval policy when reranking applied.
    pub fn policy(&self) -> String {
        let model = self.spec.map_or_else(|| "custom".to_owned(), |spec| format!("{}@{}", spec.id, &spec.revision[..7]));
        match self.threshold { Some(threshold) => format!("rerank:{model}:gate{threshold}"), None => format!("rerank:{model}") }
    }

    /// Loads the model if needed. The error is the `rerank_reason` reported to the client.
    pub fn prepare(&mut self) -> std::result::Result<(), String> {
        self.last_used = Instant::now();
        if self.scorer.is_some() { return Ok(()); }
        let Some(spec) = self.spec else { return Err("model_unavailable: no reranking model is configured".into()) };
        if !present(&self.directory, spec) {
            return Err(format!("model_missing: {} is not installed in {}; run `zhishu init --rerank-model` or import it with `zhishu init --offline-rerank-model DIR`",
                spec.repository, self.directory.display()));
        }
        if let Some((at, reason)) = &self.failed && at.elapsed() < RETRY_AFTER { return Err(reason.clone()); }
        let start = Instant::now();
        match CrossEncoder::load(&self.directory, spec) {
            Ok(model) => {
                self.scorer = Some(Box::new(model));
                self.failed = None;
                self.stats.load_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                Ok(())
            }
            Err(error) => {
                let reason = format!("model_unavailable: {error}");
                self.failed = Some((Instant::now(), reason.clone()));
                Err(reason)
            }
        }
    }

    /// Drops a loaded model after [`RELEASE_IDLE`] (or `idle`) without use. Returns whether it did.
    pub fn release_if_idle(&mut self, idle: Duration) -> bool {
        if self.scorer.is_none() || self.spec.is_none() || self.last_used.elapsed() < idle { return false; }
        self.scorer = None;
        true
    }

    /// Scores and reorders `hits`, drops those below the gate and keeps at most `limit`.
    fn rerank(&mut self, query: &str, hits: &mut Vec<Evidence>, limit: usize) -> Result<()> {
        let start = Instant::now();
        let passages: Vec<String> = hits.iter().map(passage).collect();
        let scorer = self.scorer.as_mut().ok_or_else(|| Error::Internal("Reranking model is not loaded".into()))?;
        let scores = scorer.score(query.trim(), &passages)?;
        if scores.len() != hits.len() { return Err(Error::Internal("Reranker returned an incorrect score count".into())); }
        self.stats.candidates = hits.len();
        self.stats.dropped = apply(hits, &scores, self.threshold, limit);
        self.stats.score_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }
}

/// The text a candidate is scored by: its title and cited excerpt.
pub fn passage(hit: &Evidence) -> String {
    let mut end = hit.excerpt.len().min(PASSAGE_BYTES);
    while !hit.excerpt.is_char_boundary(end) { end -= 1; }
    format!("{}\n{}", hit.title, &hit.excerpt[..end])
}

/// Probability-like score reported as `rerank_score`; monotonic in the logit.
pub fn probability(logit: f32) -> f64 { 1.0 / (1.0 + (-f64::from(logit)).exp()) }

/// Drops hits whose logit is below `threshold`, orders the rest by logit (ties keep the fused
/// order), keeps at most `limit`, renumbers citations and records `rerank_score`. Returns the
/// number of hits removed by the gate.
pub fn apply(hits: &mut Vec<Evidence>, logits: &[f32], threshold: Option<f32>, limit: usize) -> usize {
    let mut scored: Vec<(Evidence, f32)> = hits.drain(..).zip(logits.iter().copied()).collect();
    let before = scored.len();
    if let Some(threshold) = threshold { scored.retain(|(_, logit)| *logit >= threshold); }
    let dropped = before - scored.len();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    scored.truncate(limit);
    for (index, (mut hit, logit)) in scored.into_iter().enumerate() {
        hit.citation = index + 1;
        hit.rerank_score = Some(probability(logit));
        hits.push(hit);
    }
    dropped
}

/// `Knowledge::retrieve` followed by reranking when the request or the global setting asks
/// for it. When reranking does not apply, `Knowledge::retrieve` runs with the request
/// unchanged. Otherwise it runs with the limit widened to the candidate window; this relies on
/// its results for a smaller limit being a prefix of those for a larger one (asserted by
/// tests/rerank.rs). Reranking never turns a successful retrieval into an error.
pub fn retrieve(knowledge: &mut Knowledge, reranker: &mut Reranker, request: &RetrieveRequest, vector: Option<&[f32]>) -> Result<Retrieval> {
    retrieve_with(knowledge, reranker, request, vector, false)
}

/// Like `retrieve`; `truncated` says the vector covers only the beginning of the query, so
/// every retrieval below admits full-text candidates as `Knowledge::retrieve_with` does.
pub fn retrieve_with(knowledge: &mut Knowledge, reranker: &mut Reranker, request: &RetrieveRequest, vector: Option<&[f32]>, truncated: bool) -> Result<Retrieval> {
    request.validate()?;
    reranker.stats = RerankStats::default();
    let settings = settings(&knowledge.db.connection)?;
    let skip = if request.keyword { Some("keyword: literal retrieval does not use models") }
        else if request.rerank == Some(false) { Some("disabled: the request set rerank=false") }
        else if !request.rerank.unwrap_or(settings.enabled) { Some("disabled: reranking is off in the global setting; pass rerank=true to rerank this request") }
        else { None };
    if let Some(reason) = skip {
        let mut retrieval = knowledge.retrieve_with(request, vector, truncated)?;
        retrieval.rerank_reason = Some(reason.into());
        return Ok(retrieval);
    }
    if let Err(reason) = reranker.prepare() {
        let mut retrieval = knowledge.retrieve_with(request, vector, truncated)?;
        retrieval.degrade(format!("rerank_unavailable: {reason}; results keep the fused order"));
        retrieval.rerank_reason = Some(reason);
        return Ok(retrieval);
    }
    let widened = RetrieveRequest { limit: settings.candidates.max(request.limit).min(MAX_CANDIDATES), ..request.clone() };
    let mut retrieval = knowledge.retrieve_with(&widened, vector, truncated)?;
    if retrieval.hits.is_empty() {
        retrieval.rerank_reason = Some("no_candidates: nothing to rerank".into());
        return Ok(retrieval);
    }
    match reranker.rerank(&request.query, &mut retrieval.hits, request.limit) {
        Ok(()) => {
            retrieval.rerank_applied = true;
            retrieval.policy = format!("{}+{}", retrieval.policy, reranker.policy());
            // The reranker's gate may leave nothing to return.
            if retrieval.hits.is_empty() { retrieval.match_quality = MatchQuality::Empty; }
        }
        Err(error) => {
            // Keep exactly what the unreranked request would have returned.
            retrieval.hits.truncate(request.limit);
            for hit in &mut retrieval.hits { hit.rerank_score = None; }
            let reason = format!("rerank_failed: {error}");
            retrieval.degrade(format!("{reason}; results keep the fused order"));
            retrieval.rerank_reason = Some(reason);
        }
    }
    Ok(retrieval)
}

/// Global reranking defaults, stored in the knowledge database and changed only through the
/// local `rerank_settings` operation. A request's `rerank` field overrides `enabled`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankSettings {
    pub enabled: bool,
    /// Fused candidates scored per retrieval (the effective window is at least the limit).
    pub candidates: usize,
}

impl Default for RerankSettings {
    fn default() -> Self { Self { enabled: DEFAULT_ENABLED, candidates: DEFAULT_CANDIDATES } }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RerankSettingsUpdate {
    #[serde(default)] pub enabled: Option<bool>,
    #[serde(default)] pub candidates: Option<usize>,
}

impl RerankSettingsUpdate {
    pub fn validate(&self) -> Result<()> {
        if self.candidates.is_some_and(|count| !(1..=MAX_CANDIDATES).contains(&count)) {
            return Err(Error::Invalid(format!("candidates must be 1..{MAX_CANDIDATES}")));
        }
        Ok(())
    }
}

pub fn settings(connection: &Connection) -> Result<RerankSettings> {
    let value = |key: &str| -> Result<Option<String>> { Ok(connection.query_row("SELECT value FROM metadata WHERE key=?1", [key], |row| row.get(0)).optional()?) };
    let defaults = RerankSettings::default();
    Ok(RerankSettings {
        enabled: value("rerank_enabled")?.map_or(defaults.enabled, |value| value == "1"),
        candidates: value("rerank_candidates")?.and_then(|value| value.parse().ok())
            .filter(|count| (1..=MAX_CANDIDATES).contains(count)).unwrap_or(defaults.candidates),
    })
}

pub fn update_settings(connection: &Connection, update: &RerankSettingsUpdate) -> Result<RerankSettings> {
    update.validate()?;
    let mut current = settings(connection)?;
    if let Some(enabled) = update.enabled { current.enabled = enabled; }
    if let Some(candidates) = update.candidates { current.candidates = candidates; }
    let transaction = connection.unchecked_transaction()?;
    for (key, value) in [("rerank_enabled", u8::from(current.enabled).to_string()), ("rerank_candidates", current.candidates.to_string())] {
        transaction.execute("INSERT INTO metadata(key,value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![key, value])?;
    }
    transaction.commit()?;
    Ok(current)
}

/// Status fields for `zhishu status`.
pub fn status(reranker: &Reranker, connection: &Connection) -> Result<serde_json::Value> {
    let spec = reranker.spec();
    Ok(serde_json::json!({"model":spec.map(|spec| spec.repository),"revision":spec.map(|spec| spec.revision),"license":spec.map(|spec| spec.license),
        "files_present":reranker.present(),"loaded":reranker.loaded(),"threshold_logit":reranker.threshold(),
        "threshold_score":reranker.threshold().map(probability),"settings":settings(connection)?}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knowledge::types::Location;

    fn hit(source: &str) -> Evidence {
        Evidence { excerpt_truncated: false, citation: 0, chunk_id: 1, source_id: source.into(), kind: "document".into(), revision: 1, title: format!("title {source}"),
            project: String::new(), tags: Vec::new(), excerpt: format!("excerpt {source}"), location: Location::default(), relevance: 0.1,
            relative_score: None, semantic_similarity: None, score: None, sources: Vec::new(), applicability: None, score_reason: None, updated_at_ms: None, section_path: None,
            context: None, duplicates: Vec::new(), rerank_score: None }
    }

    fn sources(hits: &[Evidence]) -> Vec<&str> { hits.iter().map(|hit| hit.source_id.as_str()).collect() }

    #[test]
    fn apply_reorders_by_score_and_renumbers_citations() {
        let mut hits = vec![hit("a"), hit("b"), hit("c"), hit("d")];
        let dropped = apply(&mut hits, &[-1.0, 3.0, 0.5, 3.0], None, 10);
        assert_eq!(dropped, 0);
        // Equal scores keep the fused order (b before d).
        assert_eq!(sources(&hits), ["b", "d", "c", "a"]);
        assert_eq!(hits.iter().map(|hit| hit.citation).collect::<Vec<_>>(), [1, 2, 3, 4]);
        assert!((hits[0].rerank_score.unwrap() - probability(3.0)).abs() < 1e-12);
        assert!(hits.windows(2).all(|pair| pair[0].rerank_score >= pair[1].rerank_score));
    }

    #[test]
    fn apply_gate_drops_low_scores_before_truncating() {
        let mut hits = vec![hit("a"), hit("b"), hit("c"), hit("d")];
        let dropped = apply(&mut hits, &[-2.0, 1.0, -0.5, 4.0], Some(-0.5), 2);
        assert_eq!(dropped, 1);
        assert_eq!(sources(&hits), ["d", "b"]);
        let mut hits = vec![hit("a"), hit("b")];
        assert_eq!(apply(&mut hits, &[-3.0, -4.0], Some(0.0), 5), 2);
        assert!(hits.is_empty());
    }

    #[test]
    fn passage_is_title_and_a_bounded_excerpt() {
        let mut long = hit("x");
        long.excerpt = "汉".repeat(2000);
        let text = passage(&long);
        assert!(text.starts_with("title x\n"));
        assert!(text.len() <= "title x\n".len() + PASSAGE_BYTES);
        assert!(probability(0.0) == 0.5 && probability(10.0) > 0.99);
    }

    #[test]
    fn missing_model_is_reported_without_loading() {
        let directory = tempfile::tempdir().unwrap();
        let mut reranker = Reranker::new(directory.path().join("absent"));
        let reason = reranker.prepare().unwrap_err();
        assert!(reason.starts_with("model_missing:"), "{reason}");
        assert!(!reranker.loaded() && !reranker.present());
    }

    #[test]
    fn manifest_matches_the_pinned_product_model() {
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../assets/rerank-model-manifest.json")).unwrap();
        assert_eq!(manifest["model"], MODEL.repository);
        assert_eq!(manifest["revision"], MODEL.revision);
        assert_eq!(manifest["license"], MODEL.license);
        assert_eq!(manifest["relevance_gate_logit"].as_f64().map(|gate| gate as f32), MODEL.threshold);
        let files = manifest["files"].as_object().unwrap();
        assert_eq!(files.len(), MODEL.files.len());
        for file in MODEL.files { assert_eq!(files[file.path], file.sha256, "{}", file.path); }
        for spec in MODELS { assert!(spec.files.iter().all(|file| file.sha256.len() == 64), "{}", spec.id); }
    }

    #[test]
    fn offline_install_verifies_every_file_and_keeps_the_installed_one_on_mismatch() {
        const SPEC: ModelSpec = ModelSpec { id: "test", repository: "test/test", revision: "0000000000", license: "MIT", onnx: "onnx/a.onnx",
            files: &[ModelFile { path: "onnx/a.onnx", sha256: "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03" },
                ModelFile { path: "b.json", sha256: "e258d248fda94c63753607f7c4494ee0fcbe92f1a76bfdac795c9d84101eb317" }], threshold: None };
        let source = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(source.path().join("onnx")).unwrap();
        std::fs::write(source.path().join("onnx/a.onnx"), "hello\n").unwrap();
        std::fs::write(source.path().join("b.json"), "world\n").unwrap();
        let target = tempfile::tempdir().unwrap();
        install(target.path(), &SPEC, Some(source.path())).unwrap();
        assert!(present(target.path(), &SPEC));
        verify(target.path(), &SPEC).unwrap();
        // A modified installed file is replaced; a modified source is rejected.
        std::fs::write(target.path().join("b.json"), "changed\n").unwrap();
        assert!(matches!(verify(target.path(), &SPEC), Err(Error::ModelMismatch(_))));
        install(target.path(), &SPEC, Some(source.path())).unwrap();
        std::fs::write(target.path().join("b.json"), "changed\n").unwrap();
        std::fs::write(source.path().join("b.json"), "tampered\n").unwrap();
        let error = install(target.path(), &SPEC, Some(source.path())).unwrap_err().to_string();
        assert!(error.contains("incorrect checksum"), "{error}");
        assert_eq!(std::fs::read_to_string(target.path().join("b.json")).unwrap(), "changed\n");
        assert!(!target.path().join("b.json.download").exists());
    }

    #[test]
    fn settings_default_update_and_validate() {
        let connection = Connection::open_in_memory().unwrap();
        connection.execute_batch("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);").unwrap();
        assert_eq!(settings(&connection).unwrap(), RerankSettings::default());
        let updated = update_settings(&connection, &RerankSettingsUpdate { enabled: Some(true), candidates: Some(40) }).unwrap();
        assert_eq!(updated, RerankSettings { enabled: true, candidates: 40 });
        assert_eq!(settings(&connection).unwrap(), updated);
        assert!(update_settings(&connection, &RerankSettingsUpdate { enabled: None, candidates: Some(51) }).is_err());
        assert!(update_settings(&connection, &RerankSettingsUpdate { enabled: None, candidates: Some(0) }).is_err());
        assert_eq!(settings(&connection).unwrap(), updated);
    }
}
