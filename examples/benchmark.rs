//! Reproducible synthetic scale benchmark; excludes model download and ingestion from query latency.
//!
//! `--scenario search` (default) measures `search`, the in-memory scan of store.rs in every build.
//! `--scenario retrieve` (server feature) measures the unified `retrieve`. Both report latency
//! percentiles, cold start (model load, opening the index, first query), RSS and the hardware.
use std::{path::PathBuf,time::Instant};
use clap::Parser;
use zhishu::{embedding::{Embedder,FINGERPRINT},model::*,store::Store};

// Reports name the hardware and the source; the other helpers serve the evaluations.
#[allow(dead_code)]
#[path = "support/provenance.rs"]
mod provenance;

#[derive(Parser)]
struct Args {
    #[arg(long)] data_dir: PathBuf,
    #[arg(long)] model_dir: PathBuf,
    #[arg(long,default_value_t=10000)] entries: usize,
    #[arg(long,default_value_t=30)] queries: usize,
    #[arg(long)] output: Option<PathBuf>,
    /// search or retrieve.
    #[arg(long,default_value="search")] scenario: String,
    /// Hits per query (search: 1..100, retrieve: 1..50).
    #[arg(long,default_value_t=5)] limit: usize,
    /// Measure the data directory as it is, without adding synthetic entries; point it at a
    /// copy, never at a directory a running worker uses.
    #[arg(long)] existing: bool,
    /// JSON array of query strings to use instead of the fixture's evaluation questions.
    #[arg(long)] queries_file: Option<PathBuf>,
    /// Retrieve scenario: answer exact vector queries with Lance's scan instead of the
    /// in-memory copy of the vector table, for a before/after comparison.
    #[arg(long)] no_vector_matrix: bool,
}

fn percentile(times:&[f64],fraction:f64) -> f64 {
    let mut values = times.to_vec();
    values.sort_by(f64::total_cmp);
    values[((values.len() as f64*fraction).ceil() as usize).saturating_sub(1).min(values.len()-1)]
}

fn rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmRSS:").and_then(|s| s.split_whitespace().next()?.parse().ok()))
}

fn milliseconds(start:Instant) -> f64 { start.elapsed().as_secs_f64()*1000.0 }

/// The indexes a query runs against: the store, which answers `search`, and for the retrieve
/// scenario the unified index (server feature only).
struct Corpus {
    store:Store,
    #[cfg(feature = "server")]
    knowledge:Option<zhishu::knowledge::Knowledge>,
}

impl Corpus {
    fn open(paths:&zhishu::paths::Paths,_unified:bool,_matrix:bool) -> anyhow::Result<Self> {
        let store = Store::open(&paths.database())?;
        #[cfg(feature = "server")]
        let knowledge = if _unified {
            let mut knowledge = zhishu::knowledge::Knowledge::open(paths)?;
            // Maintenance compacts the synthetic writes and prunes old versions before queries run.
            knowledge.set_maintenance_delays(0,zhishu::knowledge::MAINTENANCE_MAX_DELAY_MS);
            knowledge.set_version_retention_ms(0);
            knowledge.set_vector_matrix(_matrix);
            Some(knowledge)
        } else { None };
        Ok(Self { store,#[cfg(feature = "server")] knowledge })
    }

    fn put(&mut self,id:&str,input:&ExperienceInput,chunks:&[EmbeddedChunk]) -> anyhow::Result<()> {
        self.store.put(id,input,None,chunks,FINGERPRINT)?;
        #[cfg(feature = "server")]
        if let Some(knowledge) = &mut self.knowledge { knowledge.refresh_experience(id,&self.store)?; }
        Ok(())
    }

    /// Runs background work of the unified index (indexing, maintenance, pruning) until none is left.
    fn settle(&mut self,_embedder:&mut Embedder) -> anyhow::Result<()> {
        #[cfg(feature = "server")]
        if let Some(knowledge) = &mut self.knowledge {
            while knowledge.has_background_work()? {
                knowledge.tick(&self.store,Some(&mut *_embedder));
                if let Some(error) = &knowledge.background_error { anyhow::bail!("Background work failed: {error}"); }
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        Ok(())
    }

    /// Chunks the scenario searches.
    fn chunks(&self) -> anyhow::Result<u64> {
        #[cfg(feature = "server")]
        if let Some(knowledge) = &self.knowledge { return Ok(knowledge.statistics()?["indexed_chunks"].as_u64().unwrap_or(0)); }
        Ok(self.store.chunk_count()?)
    }

    /// One query of the scenario; returns the number of hits.
    fn query(&mut self,scenario:&str,query:&str,vector:&[f32],limit:usize) -> anyhow::Result<usize> {
        match scenario {
            "search" => {
                let request = SearchRequest { query:query.into(),mode:SearchMode::Hybrid,limit,filter:Filter::default() };
                Ok(self.store.ranked_search(&request,vector,zhishu::embedding::threshold(query))?.len())
            }
            #[cfg(feature = "server")]
            "retrieve" => {
                let knowledge = self.knowledge.as_mut().ok_or_else(|| anyhow::anyhow!("The unified index was not opened"))?;
                let request = zhishu::knowledge::types::RetrieveRequest { query:query.into(),filter:Filter::default(),kind:None,limit,keyword:false,exact:false,
                    context:0,rerank:Some(false),excerpt_chars:None,fields:None,drop_weak:false };
                Ok(knowledge.retrieve(&request,Some(vector))?.hits.len())
            }
            other => anyhow::bail!("Unknown scenario {other:?}"),
        }
    }
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!((args.existing || args.entries>0) && args.queries>=10,"entries must be positive and queries at least 10");
    let unified = args.scenario=="retrieve";
    anyhow::ensure!(args.scenario=="search" || (unified && cfg!(feature = "server")),
        "Unknown scenario {:?}; this build supports {}",args.scenario,if cfg!(feature = "server") { "search and retrieve" } else { "search" });
    std::fs::create_dir_all(&args.data_dir)?;
    let paths = zhishu::paths::Paths::new(Some(args.data_dir.clone()))?;
    let mut corpus = Corpus::open(&paths,unified,!args.no_vector_matrix)?;
    let started = Instant::now();
    let mut embedder = Embedder::load(&args.model_dir)?;
    let model_load_ms = milliseconds(started);
    let fixture:serde_json::Value = serde_json::from_str(include_str!("../assets/retrieval-fixtures.json"))?;
    let initial = corpus.store.count()? as usize;
    let ingestion_start = Instant::now();
    if !args.existing {
        let mut templates = Vec::new();
        for entry in fixture["entries"].as_array().ok_or_else(|| anyhow::anyhow!("invalid fixture"))? {
            let input = ExperienceInput { title:entry["title"].as_str().unwrap_or_default().into(),body:entry["body"].as_str().unwrap_or_default().into(),..Default::default() };
            let chunks = embedder.document(&input)?;
            anyhow::ensure!(chunks.len()==1,"Benchmark fixture must fit one chunk");
            templates.push((input,chunks[0].vector.clone()));
        }
        anyhow::ensure!(initial<=args.entries,"Use a new benchmark directory when reducing entries");
        for i in initial..args.entries {
            let (template,base) = &templates[i%templates.len()];
            let mut input = template.clone();
            input.project = format!("project-{}",i%10);
            input.score = if i%3==0 { None } else { Some((i%101) as u8) };
            input.sources = vec!["synthetic:benchmark-template-with-vector-perturbation".into()];
            let mut vector = base.clone();
            // Fixed deterministic perturbation creates distinct vectors without pretending
            // that 100,000 independent documents were run through the embedding model.
            vector[i%DIMENSIONS] += (i%17) as f32*0.0001;
            let chunks = [EmbeddedChunk { start:0,end:input.body.len(),vector }];
            corpus.put(&uuid::Uuid::now_v7().to_string(),&input,&chunks)?;
            // Each experience is a commit of the vector table: compact now and then, as the
            // service's maintenance would, or every commit slows down with the fragments.
            if unified && (i+1)%500==0 { corpus.settle(&mut embedder)?; }
            if (i+1)%10000==0 { eprintln!("Inserted {} synthetic entries",i+1); }
        }
    }
    corpus.settle(&mut embedder)?;
    let ingestion_seconds = ingestion_start.elapsed().as_secs_f64();
    let questions:Vec<String> = match &args.queries_file {
        Some(path) => serde_json::from_slice(&std::fs::read(path)?)?,
        None => fixture["evaluation"].as_array().ok_or_else(|| anyhow::anyhow!("invalid queries"))?.iter()
            .filter(|q| q["expected"].as_array().is_some_and(|e| !e.is_empty())).filter_map(|q| q["query"].as_str().map(str::to_owned)).collect(),
    };
    anyhow::ensure!(!questions.is_empty(),"No queries to run");
    // Cold start of the index: reopen it, so the first query opens the tables and caches again.
    drop(corpus);
    let opened = Instant::now();
    let mut corpus = Corpus::open(&paths,unified,!args.no_vector_matrix)?;
    let open_ms = milliseconds(opened);
    let rss_before_queries = rss_kib();
    let mut embedding_ms = Vec::new();
    let mut database_ms = Vec::new();
    let mut total_ms = Vec::new();
    let mut hits = Vec::new();
    let mut first_query_ms = 0.0;
    for i in 0..args.queries+3 {
        let query = &questions[i%questions.len()];
        let start = Instant::now();
        let vector = embedder.query(query)?;
        let embedded = milliseconds(start);
        let db = Instant::now();
        let count = corpus.query(&args.scenario,query,&vector,args.limit)?;
        if i==0 { first_query_ms = milliseconds(start); }
        if i>=3 {
            embedding_ms.push(embedded);
            database_ms.push(milliseconds(db));
            total_ms.push(milliseconds(start));
            hits.push(count as f64);
        }
    }
    let report = serde_json::json!({"scenario":args.scenario,"limit":args.limit,"entries":corpus.store.count()?,"vectors":corpus.chunks()?,"queries":args.queries,"warmups":3,
        "synthetic":!args.existing,"vector_matrix":unified && !args.no_vector_matrix,"query_vector_cache":false,"retrieval_policy":zhishu::embedding::RETRIEVAL_POLICY,
        "corpus":if args.existing { "existing data directory (a copy)" } else { "16 technical templates, independently perturbed float32 vectors; not 100k unique embedded documents" },
        "query_source":if args.queries_file.is_some() { "queries file" } else { "fixture evaluation questions with expected results" },
        "model":FINGERPRINT,"ingestion_seconds":ingestion_seconds,
        "cold_start":{"model_load_ms":model_load_ms,"open_ms":open_ms,"first_query_ms":first_query_ms,"total_ms":model_load_ms+open_ms+first_query_ms},
        "first_search_ms":first_query_ms,"model_load_ms":model_load_ms,
        "embedding_p95_ms":percentile(&embedding_ms,0.95),"database_p50_ms":percentile(&database_ms,0.5),"database_p95_ms":percentile(&database_ms,0.95),
        "total_p50_ms":percentile(&total_ms,0.5),"total_p95_ms":percentile(&total_ms,0.95),"hits_median":percentile(&hits,0.5),
        "rss_kib_before_queries":rss_before_queries,"rss_kib":rss_kib(),"environment":provenance::environment(),"source":provenance::source()});
    if let Some(path) = args.output { std::fs::write(path,serde_json::to_vec_pretty(&report)?)?; }
    println!("{}",serde_json::to_string_pretty(&report)?);
    Ok(())
}
