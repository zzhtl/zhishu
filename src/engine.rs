use std::{sync::Arc, time::{Duration, Instant}};
#[cfg(feature = "server")]
use std::sync::atomic::{AtomicU64, Ordering};
use serde_json::{Value, json};
use crate::{embedding::{self, Embedder}, error::{Error, Result}, model::*, paths::Paths,
    protocol::{Operation, PROTOCOL_VERSION, Request, Response}, store::Store};

/// What the read side of a daemon shares with its writer (see `Engine::open_reader`).
#[derive(Default)]
pub struct Shared {
    #[cfg(feature = "server")]
    visibility: Arc<crate::knowledge::Visibility>,
    /// Counts installations of the reranking model; the read side then forgets its reranker,
    /// which may remember a failed load.
    #[cfg(feature = "server")]
    rerank_installs: AtomicU64,
    /// The tokenizer both sides' embedding models use.
    tokenizer: embedding::SharedTokenizer,
}

/// The writer's embedding model serves writes and background work only (the read side has
/// its own for queries); it is released after this long without such work. Besides the
/// tokenizer, which both sides share, and the word-embedding table, which ONNX Runtime maps
/// from the model file, one loaded model holds about 100 MB plus its working memory.
const WRITER_MODEL_IDLE: Duration = Duration::from_secs(300);

/// The retrieval a resident service runs once at startup (`Engine::warm_up`): Chinese and
/// English words, so that both analysers and the model's vocabulary are exercised.
#[cfg(feature = "server")]
const WARM_UP_QUERY: &str = "服务启动预热 retrieval warm-up";

/// Operations the read side of a daemon answers. They change no knowledge: the read side
/// writes only the query log and the messages of a prepared question, each in a short
/// transaction of its own.
pub fn read_side(operation: &Operation) -> bool {
    match operation {
        Operation::Get { .. } | Operation::List { .. } | Operation::Search { .. } | Operation::Status => true,
        #[cfg(feature = "server")]
        Operation::Retrieve { .. } | Operation::Documents { .. } | Operation::ExperienceSummaries { .. } | Operation::Document { .. }
            | Operation::Context { .. } | Operation::Original { .. } | Operation::Conversations | Operation::Conversation { .. }
            | Operation::PrepareAsk { .. } | Operation::Settings | Operation::IndexStatus | Operation::QueryLog { .. } => true,
        #[cfg(feature = "server")]
        Operation::Jobs { retry, .. } => !retry,
        _ => false,
    }
}

pub struct Engine {
    pub store: Store,
    paths: Paths,
    shared: Arc<Shared>,
    /// The read side of a daemon: answers `read_side` operations only.
    reader: bool,
    #[cfg(feature = "server")]
    rerank_installs: u64,
    embedder: Option<Embedder>,
    /// When the embedding model was last used or needed.
    model_used: Instant,
    /// Recent query vectors; the flag marks vectors of queries cut to the model window.
    query_vectors: std::collections::VecDeque<(String,Vec<f32>,bool)>,
    #[cfg(feature = "server")]
    knowledge: crate::knowledge::Knowledge,
    /// Optional cross-encoder for `retrieve`, loaded on first use and released when idle.
    #[cfg(feature = "server")]
    reranker: crate::rerank::Reranker,
}

impl Engine {
    pub fn open(paths: Paths) -> Result<Self> {
        let store = Store::open(&paths.database())?;
        #[cfg(feature = "server")]
        let knowledge = crate::knowledge::Knowledge::open(&paths)?;
        #[cfg(feature = "server")]
        let reranker = crate::rerank::Reranker::new(crate::rerank::model_dir(&paths));
        #[cfg(feature = "server")]
        let shared = Arc::new(Shared { visibility: knowledge.visibility(), rerank_installs: AtomicU64::new(0), tokenizer: Default::default() });
        #[cfg(not(feature = "server"))]
        let shared = Arc::new(Shared::default());
        Ok(Self { store, paths, shared, reader: false, #[cfg(feature = "server")] rerank_installs: 0, embedder: None, model_used: Instant::now(), query_vectors: Default::default(),
            #[cfg(feature = "server")] knowledge, #[cfg(feature = "server")] reranker })
    }

    /// The read side of a daemon, on its own SQLite connections, vector-table handle,
    /// embedding model and reranker, so that queries never wait for writes or background
    /// work. Open it after the writer, which migrates the database. Each request reads one
    /// committed state (see `knowledge::Visibility`), and a write is visible to every request
    /// that starts after the writer answered it.
    pub fn open_reader(paths: Paths, shared: Arc<Shared>) -> Result<Self> {
        let store = Store::open_reader(&paths.database())?;
        #[cfg(feature = "server")]
        let knowledge = crate::knowledge::Knowledge::open_reader(&paths, shared.visibility.clone())?;
        #[cfg(feature = "server")]
        let reranker = crate::rerank::Reranker::new(crate::rerank::model_dir(&paths));
        #[cfg(feature = "server")]
        let rerank_installs = shared.rerank_installs.load(Ordering::SeqCst);
        Ok(Self { store, paths, shared, reader: true, #[cfg(feature = "server")] rerank_installs, embedder: None, model_used: Instant::now(), query_vectors: Default::default(),
            #[cfg(feature = "server")] knowledge, #[cfg(feature = "server")] reranker })
    }

    /// What `open_reader` needs from this writer.
    pub fn shared(&self) -> Arc<Shared> { self.shared.clone() }
    /// Replaces the reranking model, e.g. with another pinned model or a test double.
    #[cfg(feature = "server")]
    pub fn set_reranker(&mut self, reranker: crate::rerank::Reranker) { self.reranker = reranker; }

    #[cfg(feature = "server")]
    pub fn reranker(&self) -> &crate::rerank::Reranker { &self.reranker }

    fn model(&mut self) -> Result<&mut Embedder> {
        self.store.check_model(embedding::FINGERPRINT)?;
        self.model_used = Instant::now();
        if self.embedder.is_none() {
            // The writer embeds batches of long passages; queries leave little in the arena.
            let options = embedding::LoadOptions { shrink_arena: !self.reader, ..Default::default() };
            self.embedder = Some(Embedder::load_with(&self.paths.model(), &self.shared.tokenizer, options)?);
        }
        self.embedder.as_mut().ok_or_else(|| Error::Internal("Model initialization failed".into()))
    }

    /// The legacy search keeps rejecting queries longer than the model window.
    fn query_vector(&mut self, query: &str) -> Result<Vec<f32>> {
        let (vector,truncated) = self.query_prefix_vector(query)?;
        if truncated { return Err(Error::Invalid("Query exceeds the model's 512-token window; shorten the query".into())); }
        Ok(vector)
    }

    /// Embeds the query, cut to the model window when longer; the flag reports a cut.
    fn query_prefix_vector(&mut self, query: &str) -> Result<(Vec<f32>,bool)> {
        self.store.check_model(embedding::FINGERPRINT)?;
        let query = query.trim();
        if let Some(position) = self.query_vectors.iter().position(|(key,_,_)| key == query)
            && let Some(cached) = self.query_vectors.remove(position) {
                let result = (cached.1.clone(),cached.2);
                self.query_vectors.push_back(cached);
                return Ok(result);
        }
        let (vector,covered) = self.model()?.query_prefix(query)?;
        let truncated = covered < query.len();
        if self.query_vectors.len() >= 128 { self.query_vectors.pop_front(); }
        self.query_vectors.push_back((query.to_owned(),vector.clone(),truncated));
        Ok((vector,truncated))
    }

    /// Unified retrieval that degrades instead of failing: an over-long query is embedded up
    /// to the model window while full-text search uses the complete query, and without a
    /// usable model only full-text search runs. Both cases mark the response degraded.
    #[cfg(feature = "server")]
    fn retrieve(&mut self, request: &crate::knowledge::types::RetrieveRequest) -> Result<crate::knowledge::types::Retrieval> {
        request.validate()?;
        let start = std::time::Instant::now();
        let mut reasons = Vec::new();
        let vector = if request.keyword { None } else {
            match self.query_prefix_vector(&request.query) {
                Ok((vector,truncated)) => {
                    if truncated { reasons.push("query_truncated: the query exceeds the model's 512-token window; vector search used its beginning and full-text search the complete query".to_owned()); }
                    Some(vector)
                }
                Err(error) => { reasons.push(format!("model_unavailable: {error}; results use full-text search only")); None }
            }
        };
        // Reranks when requested and available; never fails because of the reranker. A query
        // cut to the model window keeps full-text admission without the coverage requirement.
        let truncated = reasons.iter().any(|reason| reason.starts_with("query_truncated"));
        // The query is embedded before the snapshot starts, which keeps it short.
        self.knowledge.begin_read()?;
        let result = crate::rerank::retrieve_with(&mut self.knowledge, &mut self.reranker, request, vector.as_deref(), truncated);
        self.knowledge.end_read();
        let mut result = result?;
        if let Some(reason) = result.degraded_reason.take() { reasons.push(reason); }
        result.degraded = false;
        for reason in reasons { result.degrade(reason); }
        if let Some(chars) = request.excerpt_chars { result.shorten_excerpts(chars); }
        result.elapsed_ms = start.elapsed().as_millis() as u64;
        Ok(result)
    }

    /// Loads what the first query needs, so that it is answered as fast as later ones: the
    /// embedding model with one inference, the vector table, and the pages one retrieval
    /// reads. Nothing is written to the query log, and the query-vector cache stays empty.
    #[cfg(feature = "server")]
    pub fn warm_up(&mut self) -> Result<()> {
        let request = crate::knowledge::types::RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: WARM_UP_QUERY.into(), filter: Filter::default(), kind: None, limit: 10,
            keyword: false, exact: false, context: 0, rerank: Some(false) };
        let result = self.retrieve(&request);
        self.query_vectors.clear();
        // Loading the model and reading the vector table's in-memory copy leave freed memory
        // behind; this trim covers the copy just read.
        self.knowledge.take_matrix_reloaded();
        crate::heap::trim();
        result.map(|_| ())
    }

    pub fn handle(&mut self, request: Request) -> Response {
        let result = if request.protocol_version != PROTOCOL_VERSION {
            Err(Error::Invalid(format!("Unsupported protocol version {}; expected {PROTOCOL_VERSION}", request.protocol_version)))
        } else if self.reader { self.read(request.operation) } else { self.execute(request.operation) };
        Response::from_result(request.request_id,result)
    }

    fn read(&mut self, operation: Operation) -> Result<Value> {
        if !read_side(&operation) { return Err(Error::Internal("The read side received an operation that writes".into())); }
        #[cfg(feature = "server")]
        {
            let installs = self.shared.rerank_installs.load(Ordering::SeqCst);
            if installs != self.rerank_installs {
                self.reranker = crate::rerank::Reranker::new(crate::rerank::model_dir(&self.paths));
                self.rerank_installs = installs;
            }
            // Retrieval, search and ask preparation keep their snapshot around their reads only:
            // the query log and the prepared messages are written after it.
            if !matches!(operation, Operation::Retrieve { .. } | Operation::Search { .. } | Operation::PrepareAsk { .. }) {
                self.knowledge.begin_read()?;
                let result = self.execute(operation);
                self.knowledge.end_read();
                return result;
            }
        }
        self.execute(operation)
    }

    fn execute(&mut self, operation: Operation) -> Result<Value> {
        match operation {
            Operation::Init { offline_model, rerank_model, offline_rerank_model } => {
                self.store.check_model(embedding::FINGERPRINT)?;
                embedding::install_model(&self.paths.model(),offline_model.as_deref())?;
                self.model()?;
                #[allow(unused_mut)]
                let mut value = json!({"initialized":true,"model_fingerprint":embedding::FINGERPRINT});
                if rerank_model || offline_rerank_model.is_some() {
                    #[cfg(feature = "server")]
                    {
                        let spec = crate::rerank::MODEL;
                        let directory = crate::rerank::model_dir(&self.paths);
                        crate::rerank::install(&directory, spec, offline_rerank_model.as_deref())?;
                        // Forget an earlier load failure; the verified model loads on first use.
                        self.reranker = crate::rerank::Reranker::new(directory);
                        self.shared.rerank_installs.fetch_add(1, Ordering::SeqCst);
                        value["rerank_model"] = json!({"installed":true,"model":spec.repository,"revision":spec.revision,"license":spec.license});
                    }
                    #[cfg(not(feature = "server"))]
                    return Err(Error::Invalid("Reranking requires the server feature".into()));
                }
                Ok(value)
            }
            Operation::Add { id, input } => {
                input.validate()?;
                let chunks = self.model()?.document(&input)?;
                let entry = self.store.put(&id,&input,None,&chunks,embedding::FINGERPRINT)?;
                #[cfg(feature = "server")]
                self.knowledge.refresh_experience(&id, &self.store)?;
                Ok(serde_json::to_value(entry)?)
            }
            Operation::Update { id, if_revision, input } => {
                let old = self.store.get(&id)?;
                if old.revision != if_revision { return Err(Error::Conflict { expected:if_revision,current:old.revision }); }
                input.validate()?;
                let chunks = self.model()?.document(&input)?;
                let entry = self.store.put(&id,&input,Some(if_revision),&chunks,embedding::FINGERPRINT)?;
                #[cfg(feature = "server")]
                self.knowledge.refresh_experience(&id, &self.store)?;
                Ok(serde_json::to_value(entry)?)
            }
            Operation::Get { id } => Ok(serde_json::to_value(self.store.get(&id)?)?),
            Operation::Rate { id, if_revision, score, reason } => {
                let entry = self.store.rate(&id,if_revision,score,&reason)?;
                #[cfg(feature = "server")]
                self.knowledge.refresh_experience(&id, &self.store)?;
                Ok(serde_json::to_value(entry)?)
            }
            Operation::Delete { id, if_revision } => {
                self.store.delete(&id,if_revision)?;
                Ok(json!({"deleted":true,"id":id}))
            }
            Operation::Search { request } => {
                request.validate()?;
                let start = std::time::Instant::now();
                let (hits,threshold) = match request.mode {
                    SearchMode::Keyword => (self.store.keyword_search(&request)?,None),
                    SearchMode::Hybrid | SearchMode::Semantic => {
                        let vector = self.query_vector(&request.query)?;
                        let threshold = embedding::threshold(&request.query);
                        let hits = self.store.ranked_search(&request,&vector,threshold)?;
                        (hits,Some(threshold))
                    }
                };
                let result = SearchResult { hits,threshold,elapsed_ms:start.elapsed().as_millis() as u64 };
                #[cfg(feature = "server")]
                log_failure(self.knowledge.db.log_search(&request,&result));
                Ok(serde_json::to_value(result)?)
            }
            Operation::List { filter, offset, limit } => Ok(serde_json::to_value(self.store.list(&filter,offset,limit)?)?),
            Operation::Status => {
                #[allow(unused_mut)]
                let mut value = json!({"entries":self.store.count()?,"chunks":self.store.chunk_count()?,
                "app_version":env!("CARGO_PKG_VERSION"),
                "data_dir":self.paths.root,"pid":std::process::id(),"model_files_present":embedding::model_present(&self.paths.model()),
                "model_loaded":self.embedder.is_some(),"model_fingerprint":self.store.model_id()?,
                "semantic_threshold":embedding::THRESHOLD,"ascii_threshold":embedding::ASCII_THRESHOLD,"retrieval_policy":embedding::RETRIEVAL_POLICY});
                #[cfg(feature = "server")]
                { value["rerank"] = crate::rerank::status(&self.reranker, &self.knowledge.db.connection)?; }
                Ok(value)
            }
            Operation::Stop => {
                self.store.checkpoint()?;
                Ok(json!({"stopping":true}))
            }
            #[cfg(feature = "server")]
            Operation::Retrieve { request } => {
                let result = self.retrieve(&request)?;
                log_failure(self.knowledge.db.log_retrieval(&request, &result, None));
                result.to_value(request.fields.as_deref())
            }
            #[cfg(feature = "server")]
            Operation::Import { path, options } => Ok(serde_json::to_value(crate::knowledge::ingest::enqueue(&self.knowledge.db, &self.paths, &path, &options)?)?),
            #[cfg(feature = "server")]
            Operation::Jobs { id, retry } => {
                if retry { self.knowledge.db.retry(id.as_deref().ok_or_else(|| Error::Invalid("Retry requires a job id".into()))?)?; }
                Ok(serde_json::to_value(self.knowledge.db.jobs(id.as_deref())?)?)
            }
            #[cfg(feature = "server")]
            Operation::Documents { filter, offset, limit } => Ok(serde_json::to_value(self.knowledge.db.documents(&filter, offset, limit)?)?),
            #[cfg(feature = "server")]
            Operation::ExperienceSummaries { filter, offset, limit } => self.knowledge.db.experience_summaries(&filter, offset, limit),
            #[cfg(feature = "server")]
            Operation::Document { id, offset } => Ok(serde_json::to_value(self.knowledge.db.document(&id, offset)?)?),
            #[cfg(feature = "server")]
            Operation::Context { chunk_id, before, after } => Ok(serde_json::to_value(self.knowledge.db.context(chunk_id, before, after)?)?),
            #[cfg(feature = "server")]
            Operation::Original { id } => { let (path, filename, media_type) = self.knowledge.db.original(&id)?; Ok(json!({"path":self.paths.root.join(path),"filename":filename,"media_type":media_type})) }
            #[cfg(feature = "server")]
            Operation::DeleteDocument { id, if_revision } => { self.knowledge.db.delete_document(&id, if_revision)?; Ok(json!({"deleted":true,"id":id})) }
            #[cfg(feature = "server")]
            Operation::Conversations => Ok(serde_json::to_value(self.knowledge.db.conversations()?)?),
            #[cfg(feature = "server")]
            Operation::Conversation { id, before } => Ok(serde_json::to_value(self.knowledge.db.message_page(&id, before.as_deref())?)?),
            #[cfg(feature = "server")]
            Operation::DeleteConversation { id } => { self.knowledge.db.delete_conversation(&id)?; Ok(json!({"deleted":true})) }
            #[cfg(feature = "server")]
            Operation::PrepareAsk { request, retrieval_query } => {
                let retrieval_request = crate::knowledge::types::RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: retrieval_query.unwrap_or_else(|| request.question.clone()), filter: request.filter.clone(), kind: request.kind.clone(), limit: 10, keyword: false, exact: false, context: 1, rerank: None };
                let retrieval = self.retrieve(&retrieval_request)?;
                log_failure(self.knowledge.db.log_retrieval(&retrieval_request, &retrieval, Some("ask")));
                let (conversation_id, message_id, history) = self.knowledge.db.prepare_messages(&request)?;
                Ok(serde_json::to_value(crate::knowledge::types::AskContext { conversation_id, message_id, history, retrieval_query: retrieval_request.query, retrieval })?)
            }
            #[cfg(feature = "server")]
            Operation::FinishAsk { id, body, citations, state, error } => {
                self.knowledge.db.finish_message(&id, &body, &citations, &state, error.as_deref())?;
                Ok(json!({"saved":true}))
            }
            #[cfg(feature = "server")]
            Operation::Settings => Ok(crate::knowledge::db::KnowledgeDb::load_settings(&self.paths)?.public()),
            #[cfg(feature = "server")]
            Operation::SaveSettings { settings, clear_api_key } => Ok(crate::knowledge::db::KnowledgeDb::save_settings(&self.paths, settings, clear_api_key)?.public()),
            #[cfg(feature = "server")]
            Operation::IndexStatus => self.knowledge.statistics(),
            #[cfg(feature = "server")]
            Operation::OptimizeIndex => self.knowledge.optimize(),
            #[cfg(feature = "server")]
            Operation::QueryLog { request } => Ok(serde_json::to_value(self.knowledge.db.query_log(&request)?)?),
            #[cfg(feature = "server")]
            Operation::QueryLogSettings { update } => Ok(serde_json::to_value(self.knowledge.db.update_query_log_settings(&update)?)?),
            #[cfg(feature = "server")]
            Operation::RerankSettings { update } => {
                let settings = crate::rerank::update_settings(&self.knowledge.db.connection, &update)?;
                Ok(json!({"settings":settings,"model_files_present":self.reranker.present()}))
            }
        }
    }

    #[cfg(feature = "server")]
    pub fn background(&mut self) {
        if self.reranker.release_if_idle(crate::rerank::RELEASE_IDLE) { crate::heap::trim(); }
        if !self.knowledge.background_due() { return; }
        let needs_model = self.knowledge.needs_model().unwrap_or(false);
        if needs_model && self.embedder.is_none()
            && let Err(error) = self.model() { self.knowledge.background_error = Some(error.to_string()); }
        if needs_model { self.model_used = Instant::now(); }
        self.knowledge.tick(&self.store, self.embedder.as_mut());
    }

    #[cfg(feature = "server")]
    pub fn has_pending_work(&self) -> bool { self.knowledge.background_active() }

    /// When the writer's next background step is due; None without background work.
    pub fn next_background(&self) -> Option<std::time::Instant> {
        #[cfg(feature = "server")]
        return Some(self.knowledge.next_background());
        #[cfg(not(feature = "server"))]
        None
    }

    /// Releases models that sat idle: the reranker, and on the writer its embedding model
    /// after `WRITER_MODEL_IDLE`; the read side keeps its embedding model for queries. Then
    /// hands the freed memory back to the system, on the read side also after it read a new
    /// version of the vector table into memory.
    pub fn release_idle(&mut self) {
        #[cfg(feature = "server")]
        let mut released = self.reranker.release_if_idle(crate::rerank::RELEASE_IDLE);
        #[cfg(feature = "server")]
        if self.reader && self.knowledge.take_matrix_reloaded() { released = true; }
        #[cfg(not(feature = "server"))]
        let mut released = false;
        if !self.reader && self.embedder.is_some() && self.model_used.elapsed() >= WRITER_MODEL_IDLE { self.embedder = None; released = true; }
        if released { crate::heap::trim(); }
    }
}

/// The query log is diagnostic: a failed write never turns a successful search into an error.
#[cfg(feature = "server")]
fn log_failure(result: Result<bool>) {
    if let Err(error) = result { eprintln!("Query log write failed: {error}"); }
}
