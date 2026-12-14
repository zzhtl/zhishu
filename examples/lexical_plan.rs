//! Diagnostics of the SQLite side of `retrieve` on a copy of a data directory: for each query
//! the full-text MATCH expression, the query plan of the bundled SQLite for the candidate
//! query, and the time of the candidate query, of the per-unit document frequencies and of
//! loading the candidates' chunks. The data directory is copied to --work first; the source is
//! only read. Queries come from a JSON file (`{"queries":[{"query":..}]}` or a list of strings).
//! With --model-dir it also times the query embedding of each query. First it explains and
//! times the counts of pending background work that every `retrieve` runs.
use std::{path::PathBuf, time::Instant};
use anyhow::{Context, Result};
use clap::Parser;
use serde_json::{Value, json};
use zhishu::{embedding::Embedder, knowledge::{db::KnowledgeDb, types::RetrieveRequest}, paths::Paths};

#[derive(Parser)]
struct Args {
    /// Data directory whose knowledge.sqlite3 is measured (copied first).
    #[arg(long)] data_dir: PathBuf,
    /// Empty scratch directory for the copy.
    #[arg(long)] work: PathBuf,
    #[arg(long)] queries: PathBuf,
    /// Timed repetitions per query; the median is reported.
    #[arg(long, default_value_t = 3)] repeat: usize,
    /// Print the query plan of every query, not only of the first.
    #[arg(long)] all_plans: bool,
    /// Another full-text candidate query with the parameters of the built-in one (MATCH
    /// expression, project, kind, tags JSON, limit; chunk id first): also explained and timed.
    #[arg(long)] lexical_sql: Option<PathBuf>,
    /// Verified model directory: also time each query's embedding.
    #[arg(long)] model_dir: Option<PathBuf>,
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn timed<T>(repeat: usize, mut run: impl FnMut() -> Result<T>) -> Result<(T, f64)> {
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..repeat.max(1) {
        let started = Instant::now();
        last = Some(run()?);
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    Ok((last.context("no run")?, median(times)))
}

fn main() -> Result<()> {
    let args = Args::parse();
    std::fs::create_dir_all(&args.work)?;
    anyhow::ensure!(std::fs::read_dir(&args.work)?.next().is_none(), "--work must be empty");
    std::fs::copy(args.data_dir.join("knowledge.sqlite3"), args.work.join("knowledge.sqlite3"))?;
    let paths = Paths::new(Some(args.work.clone()))?;
    let db = KnowledgeDb::open(&paths)?;
    let queries: Value = serde_json::from_slice(&std::fs::read(&args.queries)?)?;
    let queries: Vec<String> = match &queries { Value::Object(object) => object["queries"].as_array(), _ => queries.as_array() }
        .context("queries must be a list or an object with a queries list")?.iter()
        .map(|query| query.get("query").unwrap_or(query).as_str().map(str::to_owned).context("query text")).collect::<Result<_>>()?;
    eprintln!("sqlite {} ({} queries)", rusqlite::version(), queries.len());
    let (_, status_ms) = timed(args.repeat, || Ok(db.pending()? + db.rebuild_pending()? + db.vector_rebuild_pending()?))?;
    let (_, pending_ms) = timed(args.repeat, || Ok(db.pending()?))?;
    let (_, rebuild_ms) = timed(args.repeat, || Ok(db.rebuild_pending()?))?;
    let (_, vector_ms) = timed(args.repeat, || Ok(db.vector_rebuild_pending()?))?;
    println!("{}", json!({"status_counts_ms": status_ms, "pending_ms": pending_ms, "rebuild_pending_ms": rebuild_ms, "vector_rebuild_pending_ms": vector_ms,
        "status_plans": db.explain_status()?.into_iter().map(|(name, plan)| (name.to_owned(), json!(plan))).collect::<serde_json::Map<_, _>>()}));
    let mut model = args.model_dir.as_deref().map(Embedder::load).transpose()?;
    let other_sql = args.lexical_sql.as_deref().map(std::fs::read_to_string).transpose()?;
    for (index, query) in queries.iter().enumerate() {
        for keyword in [false, true] {
            let request = RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.clone(), filter: Default::default(), kind: None, limit: 30, keyword, exact: false, context: 0, rerank: None };
            let plan = db.explain_lexical(&request, None)?;
            let (candidates, lexical_ms) = timed(args.repeat, || Ok(db.lexical(&request, 100)?))?;
            let (matched, match_ms): (i64, f64) = if plan.expression.is_empty() { (0, 0.0) } else {
                timed(args.repeat, || Ok(db.connection.query_row("SELECT count(*) FROM kb_fts WHERE kb_fts MATCH ?1", [&plan.expression], |row| row.get(0))?))?
            };
            let (_, weights_ms) = timed(args.repeat, || Ok(db.unit_frequencies(query)?))?;
            let ids: Vec<i64> = candidates.iter().map(|candidate| candidate.id).collect();
            let (_, load_ms) = timed(args.repeat, || Ok(db.chunks(&ids, true)?.len()))?;
            let (_, load_vectors_ms) = timed(args.repeat, || Ok(db.chunks_with_vectors(&ids)?.len()))?;
            let show_plan = args.all_plans || index == 0;
            let other = match other_sql.as_deref() {
                Some(sql) if !plan.expression.is_empty() => {
                    let (ids, ms) = timed(args.repeat, || Ok(db.run_lexical_sql(sql, &plan.expression, &request, 100)?))?;
                    let explained = db.explain_lexical(&request, Some(sql))?;
                    json!({"ms": ms, "same_ids": ids == candidates.iter().map(|candidate| candidate.id).collect::<Vec<_>>(),
                        "plan": if show_plan { json!(explained.plan) } else { Value::Null }})
                }
                _ => Value::Null,
            };
            let embedding_ms = match model.as_mut() {
                Some(model) if !keyword => Some(timed(args.repeat, || Ok(model.query_prefix(query)?))?.1),
                _ => None,
            };
            println!("{}", json!({"index": index, "keyword": keyword, "units": plan.units, "expression_chars": plan.expression.chars().count(),
                "matched": matched, "candidates": ids.len(), "lexical_ms": lexical_ms, "match_count_ms": match_ms, "unit_frequencies_ms": weights_ms,
                "load_chunks_ms": load_ms, "load_chunks_vectors_ms": load_vectors_ms, "embedding_ms": embedding_ms, "other_sql": other,
                "plan": if show_plan { json!(plan.plan) } else { Value::Null }, "load_plan": if show_plan { json!(plan.load_plan) } else { Value::Null },
                "sql": if show_plan && keyword { json!(plan.sql) } else { Value::Null }}));
        }
    }
    Ok(())
}
