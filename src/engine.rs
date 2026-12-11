use serde_json::{Value, json};
use crate::{embedding::{self, Embedder}, error::{Error, Result}, model::*, paths::Paths,
    protocol::{Operation, PROTOCOL_VERSION, Request, Response}, store::Store};

pub struct Engine {
    pub store: Store,
    paths: Paths,
    embedder: Option<Embedder>,
    query_vectors: std::collections::VecDeque<(String,Vec<f32>)>,
    #[cfg(feature = "server")]
    knowledge: crate::knowledge::Knowledge,
}

impl Engine {
    pub fn open(paths: Paths) -> Result<Self> {
        let store = Store::open(&paths.database())?;
        #[cfg(feature = "server")]
        let knowledge = crate::knowledge::Knowledge::open(&paths)?;
        Ok(Self { store, paths, embedder: None, query_vectors: Default::default(),
            #[cfg(feature = "server")] knowledge })
    }

    fn model(&mut self) -> Result<&mut Embedder> {
        self.store.check_model(embedding::FINGERPRINT)?;
        if self.embedder.is_none() { self.embedder = Some(Embedder::load(&self.paths.model())?); }
        self.embedder.as_mut().ok_or_else(|| Error::Internal("Model initialization failed".into()))
    }

    fn query_vector(&mut self, query: &str) -> Result<Vec<f32>> {
        self.store.check_model(embedding::FINGERPRINT)?;
        let query = query.trim();
        if let Some(position) = self.query_vectors.iter().position(|(key,_)| key == query)
            && let Some(cached) = self.query_vectors.remove(position) {
                let vector = cached.1.clone();
                self.query_vectors.push_back(cached);
                return Ok(vector);
        }
        let vector = self.model()?.query(query)?;
        if self.query_vectors.len() >= 128 { self.query_vectors.pop_front(); }
        self.query_vectors.push_back((query.to_owned(),vector.clone()));
        Ok(vector)
    }

    pub fn handle(&mut self, request: Request) -> Response {
        let result = if request.protocol_version != PROTOCOL_VERSION {
            Err(Error::Invalid(format!("Unsupported protocol version {}; expected {PROTOCOL_VERSION}", request.protocol_version)))
        } else { self.execute(request.operation) };
        Response::from_result(request.request_id,result)
    }

    fn execute(&mut self, operation: Operation) -> Result<Value> {
        match operation {
            Operation::Init { offline_model } => {
                self.store.check_model(embedding::FINGERPRINT)?;
                embedding::install_model(&self.paths.model(),offline_model.as_deref())?;
                self.model()?;
                Ok(json!({"initialized":true,"model_fingerprint":embedding::FINGERPRINT}))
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
            Operation::Status => Ok(json!({"entries":self.store.count()?,"chunks":self.store.chunk_count()?,
                "app_version":env!("CARGO_PKG_VERSION"),
                "data_dir":self.paths.root,"pid":std::process::id(),"model_files_present":embedding::model_present(&self.paths.model()),
                "model_loaded":self.embedder.is_some(),"model_fingerprint":self.store.model_id()?,
                "semantic_threshold":embedding::THRESHOLD,"ascii_threshold":embedding::ASCII_THRESHOLD,"retrieval_policy":embedding::RETRIEVAL_POLICY})),
            Operation::Stop => {
                self.store.checkpoint()?;
                Ok(json!({"stopping":true}))
            }
            #[cfg(feature = "server")]
            Operation::Retrieve { request } => {
                request.validate()?;
                let start = std::time::Instant::now();
                let vector = if request.keyword { None } else { Some(self.query_vector(&request.query)?) };
                let mut result = self.knowledge.retrieve(&request, vector.as_deref())?;
                result.elapsed_ms = start.elapsed().as_millis() as u64;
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
                let retrieval_request = crate::knowledge::types::RetrieveRequest { query: retrieval_query.unwrap_or_else(|| request.question.clone()), filter: request.filter.clone(), kind: request.kind.clone(), limit: 10, keyword: false, exact: false };
                retrieval_request.validate()?;
                let start = std::time::Instant::now();
                let vector = self.query_vector(&retrieval_request.query)?;
                let mut retrieval = self.knowledge.retrieve(&retrieval_request, Some(&vector))?;
                retrieval.elapsed_ms = start.elapsed().as_millis() as u64;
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
        }
    }

    #[cfg(feature = "server")]
    pub fn background(&mut self) {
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
