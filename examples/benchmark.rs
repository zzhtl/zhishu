//! Reproducible synthetic scale benchmark; excludes model download and ingestion from query latency.
use std::{path::PathBuf,time::Instant};
use clap::Parser;
use zhishu::{embedding::{Embedder,FINGERPRINT,threshold},model::*,store::Store};

#[derive(Parser)]
struct Args {
    #[arg(long)] data_dir: PathBuf,
    #[arg(long)] model_dir: PathBuf,
    #[arg(long,default_value_t=10000)] entries: usize,
    #[arg(long,default_value_t=30)] queries: usize,
    #[arg(long)] output: Option<PathBuf>,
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

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    anyhow::ensure!(args.entries>0 && args.queries>=10,"entries must be positive and queries at least 10");
    std::fs::create_dir_all(&args.data_dir)?;
    let mut store = Store::open(&args.data_dir.join("benchmark.sqlite3"))?;
    let started = Instant::now();
    let mut embedder = Embedder::load(&args.model_dir)?;
    let model_load_ms = started.elapsed().as_secs_f64()*1000.0;
    let fixture:serde_json::Value = serde_json::from_str(include_str!("../assets/retrieval-fixtures.json"))?;
    let mut templates = Vec::new();
    for entry in fixture["entries"].as_array().ok_or_else(|| anyhow::anyhow!("invalid fixture"))? {
        let input = ExperienceInput { title:entry["title"].as_str().unwrap_or_default().into(),body:entry["body"].as_str().unwrap_or_default().into(),..Default::default() };
        let chunks = embedder.document(&input)?;
        anyhow::ensure!(chunks.len()==1,"Benchmark fixture must fit one chunk");
        templates.push((input,chunks[0].vector.clone()));
    }
    let initial = store.count()? as usize;
    anyhow::ensure!(initial<=args.entries,"Use a new benchmark directory when reducing entries");
    let ingestion_start = Instant::now();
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
        store.put(&uuid::Uuid::now_v7().to_string(),&input,None,&chunks,FINGERPRINT)?;
        if (i+1)%10000==0 { eprintln!("Inserted {} synthetic entries",i+1); }
    }
    let ingestion_seconds = ingestion_start.elapsed().as_secs_f64();
    let questions:Vec<_> = fixture["evaluation"].as_array().ok_or_else(|| anyhow::anyhow!("invalid queries"))?.iter()
        .filter(|q| q["expected"].as_array().is_some_and(|e| !e.is_empty())).filter_map(|q| q["query"].as_str()).collect();
    let mut embedding_ms = Vec::new();
    let mut database_ms = Vec::new();
    let mut total_ms = Vec::new();
    let mut first_search_ms = 0.0;
    for i in 0..args.queries+3 {
        let query = questions[i%questions.len()];
        let start = Instant::now();
        let vector = embedder.query(query)?;
        let embedded = start.elapsed().as_secs_f64()*1000.0;
        let request = SearchRequest { query:query.into(),mode:SearchMode::Hybrid,limit:5,filter:Filter::default() };
        let db = Instant::now();
        let _hits = store.ranked_search(&request,&vector,threshold(query))?;
        if i==0 { first_search_ms = start.elapsed().as_secs_f64()*1000.0; }
        if i>=3 {
            embedding_ms.push(embedded);
            database_ms.push(db.elapsed().as_secs_f64()*1000.0);
            total_ms.push(start.elapsed().as_secs_f64()*1000.0);
        }
    }
    let report = serde_json::json!({"entries":store.count()?,"vectors":store.chunk_count()?,"queries":args.queries,"warmups":3,
        "synthetic":true,"query_vector_cache":false,"first_search_ms":first_search_ms,"retrieval_policy":zhishu::embedding::RETRIEVAL_POLICY,"corpus":"16 technical templates, independently perturbed float32 vectors; not 100k unique embedded documents",
        "model":FINGERPRINT,"model_load_ms":model_load_ms,"ingestion_seconds":ingestion_seconds,
        "embedding_p95_ms":percentile(&embedding_ms,0.95),"database_p95_ms":percentile(&database_ms,0.95),
        "total_p50_ms":percentile(&total_ms,0.5),"total_p95_ms":percentile(&total_ms,0.95),"rss_kib":rss_kib()});
    if let Some(path) = args.output { std::fs::write(path,serde_json::to_vec_pretty(&report)?)?; }
    println!("{}",serde_json::to_string_pretty(&report)?);
    Ok(())
}
