//! Run with --model-dir pointing to the pinned model initialized by `zhishu init`.
use std::{collections::{HashMap,HashSet},path::PathBuf};
use clap::Parser;
use serde::{Deserialize,Serialize};
use zhishu::{embedding::{Embedder,FINGERPRINT,THRESHOLD,ASCII_THRESHOLD},model::*,store::Store};

#[path = "support/provenance.rs"]
mod provenance;

#[derive(Parser)]
struct Args {
    #[arg(long)] model_dir: PathBuf,
    #[arg(long)] calibrate: bool,
    #[arg(long)] output: Option<PathBuf>,
    /// Labelled corpus in the retrieval-fixtures.json format; defaults to that file.
    #[arg(long)] fixtures: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Fixture { entries:Vec<Entry>,calibration:Vec<Query>,evaluation:Vec<Query>,#[serde(default)] regression:Vec<Query> }
#[derive(Deserialize)]
struct Entry { key:String,title:String,body:String }
#[derive(Deserialize)]
struct Query { query:String,expected:Vec<String> }
#[derive(Serialize)]
struct Observation { query:String,expected:Vec<String>,candidates:Vec<(String,f64)> }
#[derive(Debug,Clone,Serialize)]
struct Metrics { precision:f64,recall_at_5:f64,empty_queries:usize,empty_correct:usize,returned:usize }

#[derive(Clone,Copy,Serialize)]
struct Thresholds { ascii:f64,other:f64 }

fn metrics(rows:&[Observation],thresholds:Option<Thresholds>) -> Metrics {
    let mut correct = 0;
    let mut returned = 0;
    let mut positives = 0;
    let mut recalled = 0;
    let mut empty_queries = 0;
    let mut empty_correct = 0;
    for row in rows {
        let threshold = thresholds.map(|t| if row.query.is_ascii() { t.ascii } else { t.other });
        let expected:HashSet<_> = row.expected.iter().collect();
        let best = row.candidates.iter().map(|(_,score)| *score).fold(-1.0,f64::max);
        let hits:Vec<_> = row.candidates.iter().filter(|(_,score)| threshold.is_none_or(|t| *score>=t && *score>=best-0.01)).take(5).collect();
        if expected.is_empty() {
            empty_queries += 1;
            empty_correct += usize::from(hits.is_empty());
        } else {
            positives += 1;
            recalled += usize::from(hits.iter().any(|(key,_)| expected.contains(key)));
        }
        returned += hits.len();
        correct += hits.iter().filter(|(key,_)| expected.contains(key)).count();
    }
    Metrics { precision:if returned==0 { 0.0 } else { correct as f64/returned as f64 },recall_at_5:recalled as f64/positives.max(1) as f64,empty_queries,empty_correct,returned }
}

fn observe(queries:Vec<Query>,store:&Store,embedder:&mut Embedder,keys:&HashMap<String,String>) -> anyhow::Result<Vec<Observation>> {
    let mut results = Vec::new();
    for q in queries {
        let vector = embedder.query(&q.query)?;
        let request = SearchRequest { query:q.query.clone(),mode:SearchMode::Semantic,limit:100,filter:Filter::default() };
        let hits = store.semantic_search(&request,&vector,-1.0)?;
        let lexical = store.lexical_scores(&request)?;
        let best = hits.iter().map(|h| h.relevance).fold(-1.0,f64::max);
        let mut candidates:Vec<_> = hits.into_iter().map(|h| {
            let bonus = if h.relevance>=best-0.02 { 0.05*lexical.get(&h.experience.id).copied().unwrap_or(0.0) } else { 0.0 };
            (keys[&h.experience.id].clone(),h.relevance+bonus)
        }).collect();
        candidates.sort_by(|a,b| b.1.total_cmp(&a.1));
        results.push(Observation { query:q.query,expected:q.expected,candidates });
    }
    Ok(results)
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/evaluation");
    std::fs::create_dir_all(&root)?;
    let directory = tempfile::tempdir_in(root)?;
    let mut store = Store::open(&directory.path().join("db"))?;
    let mut embedder = Embedder::load(&args.model_dir)?;
    let fixture_path = args.fixtures.clone().unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/retrieval-fixtures.json"));
    let fixture_bytes = std::fs::read(&fixture_path)?;
    let fixture:Fixture = serde_json::from_slice(&fixture_bytes)?;
    let mut keys = HashMap::new();
    for entry in fixture.entries {
        let id = uuid::Uuid::now_v7().to_string();
        let input = ExperienceInput { title:entry.title,body:entry.body,sources:vec!["synthetic:retrieval-fixtures:v1".into()],..Default::default() };
        let chunks = embedder.document(&input)?;
        store.put(&id,&input,None,&chunks,FINGERPRINT)?;
        keys.insert(id,entry.key);
    }
    let calibration = observe(fixture.calibration,&store,&mut embedder,&keys)?;
    let mut chosen = Thresholds { ascii:ASCII_THRESHOLD,other:THRESHOLD };
    if args.calibrate {
        for ascii in [false,true] {
            let subset:Vec<_> = calibration.iter().filter(|r| r.query.is_ascii()==ascii).map(|r| Observation { query:r.query.clone(),expected:r.expected.clone(),candidates:r.candidates.clone() }).collect();
            let mut best:Option<(f64,Metrics)> = None;
            for i in 700..=990 {
                let threshold = i as f64/1000.0;
                let metric = metrics(&subset,Some(Thresholds { ascii:threshold,other:threshold }));
                if metric.empty_correct==metric.empty_queries && metric.precision>=0.95
                    && best.as_ref().is_none_or(|(_,b)| metric.recall_at_5>b.recall_at_5 || (metric.recall_at_5==b.recall_at_5 && metric.precision>b.precision)) {
                    best = Some((threshold,metric));
                }
            }
            let threshold = best.ok_or_else(|| anyhow::anyhow!("No threshold satisfies calibration precision and empty-query criteria"))?.0;
            if ascii { chosen.ascii=threshold; } else { chosen.other=threshold; }
        }
    }
    let evaluation = observe(fixture.evaluation,&store,&mut embedder,&keys)?;
    let mut production = Vec::new();
    for row in &evaluation {
        let request = SearchRequest { query:row.query.clone(),mode:SearchMode::Hybrid,limit:5,filter:Filter::default() };
        let vector = embedder.query(&row.query)?;
        let threshold = if row.query.is_ascii() { chosen.ascii } else { chosen.other };
        let hits = store.ranked_search(&request,&vector,threshold)?;
        production.push(Observation { query:row.query.clone(),expected:row.expected.clone(),candidates:hits.into_iter().map(|h| (keys[&h.experience.id].clone(),h.relevance)).collect() });
    }
    let mut regression = Vec::new();
    for q in fixture.regression {
        let request = SearchRequest { query:q.query.clone(),mode:SearchMode::Hybrid,limit:5,filter:Filter::default() };
        let vector = embedder.query(&q.query)?;
        let hits = store.ranked_search(&request,&vector,zhishu::embedding::threshold(&q.query))?;
        regression.push(Observation { query:q.query,expected:q.expected,candidates:hits.into_iter().map(|h| (keys[&h.experience.id].clone(),h.relevance)).collect() });
    }
    // Production hits have already been gated and sorted; never filter them again
    // here, which would hide false positives and discard exact lexical matches.
    let measured = metrics(&production,None);
    let regression_metrics = metrics(&regression,None);
    let report = serde_json::json!({"model":FINGERPRINT,"threshold":chosen,"configured_threshold":THRESHOLD,
        "calibration":metrics(&calibration,Some(chosen)),"evaluation":measured,"calibration_observations":calibration,"evaluation_observations":evaluation,"production_observations":production,"keyword_regression":regression_metrics,"keyword_observations":regression,
        "scope":"Synthetic, manually labelled regression corpus; not an open-domain accuracy guarantee",
        "environment":provenance::environment(),"source":provenance::source(),"retrieval_policy":zhishu::embedding::RETRIEVAL_POLICY,
        "fixtures":{"path":provenance::display_path(&fixture_path),"sha256":provenance::sha256(&fixture_bytes)},"corpus":{"entries":store.count()?,"chunks":store.chunk_count()?}});
    if let Some(path) = args.output { std::fs::write(path,serde_json::to_vec_pretty(&report)?)?; }
    println!("{}",serde_json::to_string_pretty(&serde_json::json!({"threshold":chosen,"calibration":report["calibration"],"evaluation":report["evaluation"],"keyword_regression":report["keyword_regression"]}))?);
    anyhow::ensure!(measured.empty_correct==measured.empty_queries && measured.precision>=0.95 && measured.recall_at_5>=0.8,
        "Held-out retrieval acceptance failed; inspect the report, do not tune on held-out queries");
    anyhow::ensure!(regression_metrics.empty_correct==regression_metrics.empty_queries && regression_metrics.precision>=0.95 && regression_metrics.recall_at_5>=0.95,
        "Keyword regression failed; inspect the actual returned hits");
    Ok(())
}
