use serde_json::{Value, json};
use crate::{embedding::{self, Embedder}, error::{Error, Result}, model::*, paths::Paths,
    protocol::{Operation, PROTOCOL_VERSION, Request, Response}, store::Store};

pub struct Engine {
    pub store: Store,
    paths: Paths,
    embedder: Option<Embedder>,
    query_vectors: std::collections::VecDeque<(String,Vec<f32>)>,
}

impl Engine {
    pub fn open(paths: Paths) -> Result<Self> {
        Ok(Self { store: Store::open(&paths.database())?, paths, embedder: None, query_vectors: Default::default() })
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
                Ok(serde_json::to_value(self.store.put(&id,&input,None,&chunks,embedding::FINGERPRINT)?)?)
            }
            Operation::Update { id, if_revision, input } => {
                let old = self.store.get(&id)?;
                if old.revision != if_revision { return Err(Error::Conflict { expected:if_revision,current:old.revision }); }
                input.validate()?;
                let chunks = self.model()?.document(&input)?;
                Ok(serde_json::to_value(self.store.put(&id,&input,Some(if_revision),&chunks,embedding::FINGERPRINT)?)?)
            }
            Operation::Get { id } => Ok(serde_json::to_value(self.store.get(&id)?)?),
            Operation::Rate { id, if_revision, score, reason } => Ok(serde_json::to_value(self.store.rate(&id,if_revision,score,&reason)?)?),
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
                Ok(serde_json::to_value(SearchResult { hits,threshold,elapsed_ms:start.elapsed().as_millis() as u64 })?)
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
        }
    }
}
