use serde_json::{Value, json};
use crate::{embedding::{self, Embedder}, error::{Error, Result}, model::*, paths::Paths,
    protocol::{Operation, PROTOCOL_VERSION, Request, Response}, store::Store};

pub struct Engine {
    pub store: Store,
    paths: Paths,
    embedder: Option<Embedder>,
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
        Ok(Self { store, paths, embedder: None, query_vectors: Default::default(),
            #[cfg(feature = "server")] knowledge, #[cfg(feature = "server")] reranker })
    }

    /// Replaces the reranking model, e.g. with another pinned model or a test double.
    #[cfg(feature = "server")]
    pub fn set_reranker(&mut self, reranker: crate::rerank::Reranker) { self.reranker = reranker; }

    #[cfg(feature = "server")]
    pub fn reranker(&self) -> &crate::rerank::Reranker { &self.reranker }

    fn model(&mut self) -> Result<&mut Embedder> {
        self.store.check_model(embedding::FINGERPRINT)?;
        if self.embedder.is_none() { self.embedder = Some(Embedder::load(&self.paths.model())?); }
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
        let mut result = crate::rerank::retrieve_with(&mut self.knowledge, &mut self.reranker, request, vector.as_deref(), truncated)?;
        if let Some(reason) = result.degraded_reason.take() { reasons.push(reason); }
        result.degraded = false;
        for reason in reasons { result.degrade(reason); }
        result.elapsed_ms = start.elapsed().as_millis() as u64;
        Ok(result)
    }

    pub fn handle(&mut self, request: Request) -> Response {
        let result = if request.protocol_version != PROTOCOL_VERSION {
            Err(Error::Invalid(format!("Unsupported protocol version {}; expected {PROTOCOL_VERSION}", request.protocol_version)))
        } else { self.execute(request.operation) };
        Response::from_result(request.request_id,result)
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
                Ok(serde_json::to_value(result)?)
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
                let retrieval_request = crate::knowledge::types::RetrieveRequest { query: retrieval_query.unwrap_or_else(|| request.question.clone()), filter: request.filter.clone(), kind: request.kind.clone(), limit: 10, keyword: false, exact: false, context: 1, rerank: None };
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
        self.reranker.release_if_idle(crate::rerank::RELEASE_IDLE);
        if !self.knowledge.background_due() { return; }
        if self.knowledge.needs_model().unwrap_or(false) && self.embedder.is_none()
            && let Err(error) = self.model() { self.knowledge.background_error = Some(error.to_string()); }
        self.knowledge.tick(&self.store, self.embedder.as_mut());
    }

    #[cfg(feature = "server")]
    pub fn has_pending_work(&self) -> bool { self.knowledge.background_active() }
}

/// The query log is diagnostic: a failed write never turns a successful search into an error.
#[cfg(feature = "server")]
fn log_failure(result: Result<bool>) {
    if let Err(error) = result { eprintln!("Query log write failed: {error}"); }
}
