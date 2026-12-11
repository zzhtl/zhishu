//! Latency of exact vector scans against the IVF index, for choosing the row count from which
//! the knowledge base builds an IVF index (ADR-006). Queries have the shape of `retrieve`'s
//! vector stage: the 100 nearest rows by cosine distance, and the exact similarities of 30
//! given rows. Synthetic tables have clustered random 384-dimensional unit vectors; `--table`
//! measures an existing `vectors` directory (a copy, opened read-only).
use std::{path::PathBuf, sync::Arc, time::Instant};
use arrow_array::{FixedSizeListArray, Int64Array, RecordBatch, StringArray, types::Float32Type};
use arrow_schema::{DataType, Field, Schema};
use clap::Parser;
use futures_util::TryStreamExt;
use lancedb::{DistanceType, Table, index::{Index, scalar::BTreeIndexBuilder, vector::IvfFlatIndexBuilder}, query::{ExecutableQuery, QueryBase, Select}, table::OptimizeAction};

const DIMENSIONS: usize = zhishu::model::DIMENSIONS;

#[derive(Parser)]
struct Args {
    /// Row counts of synthetic tables, written under --work.
    #[arg(long, value_delimiter = ',')] rows: Vec<usize>,
    #[arg(long)] work: Option<PathBuf>,
    /// Existing vectors directories (table `chunks`) to measure exact scans on.
    #[arg(long)] table: Vec<PathBuf>,
    #[arg(long, default_value_t = 60)] queries: usize,
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn unit(state: &mut u64, centre: Option<&[f32]>) -> Vec<f32> {
    let mut vector: Vec<f32> = (0..DIMENSIONS).map(|index| {
        let noise = (splitmix(state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        centre.map_or(noise, |centre| centre[index] + 0.1 * noise)
    }).collect();
    let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
    vector.iter_mut().for_each(|value| *value /= norm);
    vector
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("vector", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIMENSIONS as i32), true),
    ]))
}

fn percentile(times: &[f64], fraction: f64) -> f64 {
    let mut values = times.to_vec();
    values.sort_by(f64::total_cmp);
    values[((values.len() as f64 * fraction).ceil() as usize).saturating_sub(1).min(values.len() - 1)]
}

fn summary(name: &str, times: &[f64]) {
    let mean = times.iter().sum::<f64>() / times.len() as f64;
    println!("  {name:<28} mean {mean:7.2} ms  p50 {:7.2} ms  p95 {:7.2} ms", percentile(times, 0.5), percentile(times, 0.95));
}

async fn ids(table: &Table) -> anyhow::Result<Vec<i64>> {
    let mut ids = Vec::new();
    for batch in table.query().select(Select::columns(&["id"])).execute().await?.try_collect::<Vec<_>>().await? {
        let column = batch.column_by_name("id").and_then(|column| column.as_any().downcast_ref::<Int64Array>()).ok_or_else(|| anyhow::anyhow!("no id column"))?;
        ids.extend(column.iter().flatten());
    }
    Ok(ids)
}

/// Times `queries` searches of each kind; `nprobes` adds approximate searches with the index.
async fn measure(table: &Table, queries: usize, nprobes: Option<usize>) -> anyhow::Result<()> {
    let ids = ids(table).await?;
    let mut state = 42u64;
    let vectors: Vec<Vec<f32>> = (0..queries).map(|_| unit(&mut state, None)).collect();
    let (mut exact, mut given, mut approximate) = (Vec::new(), Vec::new(), Vec::new());
    for (index, vector) in vectors.iter().enumerate() {
        let started = Instant::now();
        let found = table.query().nearest_to(vector.as_slice())?.distance_type(DistanceType::Cosine).limit(100)
            .select(Select::columns(&["id", "_distance"])).bypass_vector_index().execute().await?.try_collect::<Vec<_>>().await?;
        // The first query of a table warms its caches and is not counted.
        if index > 0 { exact.push(started.elapsed().as_secs_f64() * 1000.0); }
        anyhow::ensure!(found.iter().map(RecordBatch::num_rows).sum::<usize>() == 100.min(ids.len()));
        let chosen: Vec<String> = (0..30).map(|_| ids[(splitmix(&mut state) % ids.len() as u64) as usize].to_string()).collect();
        let started = Instant::now();
        table.query().nearest_to(vector.as_slice())?.distance_type(DistanceType::Cosine).limit(30).select(Select::columns(&["id", "_distance"]))
            .only_if(format!("id IN ({})", chosen.join(","))).bypass_vector_index().execute().await?.try_collect::<Vec<_>>().await?;
        if index > 0 { given.push(started.elapsed().as_secs_f64() * 1000.0); }
        if let Some(nprobes) = nprobes {
            let started = Instant::now();
            table.query().nearest_to(vector.as_slice())?.distance_type(DistanceType::Cosine).nprobes(nprobes).limit(100)
                .select(Select::columns(&["id", "_distance"])).execute().await?.try_collect::<Vec<_>>().await?;
            if index > 0 { approximate.push(started.elapsed().as_secs_f64() * 1000.0); }
        }
    }
    summary("exact top 100", &exact);
    summary("exact, 30 given ids", &given);
    if let Some(nprobes) = nprobes { summary(&format!("ivf top 100, nprobes {nprobes}"), &approximate); }
    Ok(())
}

async fn open(directory: &std::path::Path) -> anyhow::Result<lancedb::Connection> {
    // The session limits of the knowledge base's vector table.
    let session = Arc::new(lance::session::Session::new(64 * 1024 * 1024, 32 * 1024 * 1024, Default::default()));
    Ok(lancedb::connect(directory.to_string_lossy().as_ref()).session(session).execute().await?)
}

async fn synthetic(work: &std::path::Path, rows: usize, queries: usize) -> anyhow::Result<()> {
    let directory = work.join(format!("synthetic-{rows}"));
    if directory.exists() { std::fs::remove_dir_all(&directory)?; }
    let db = open(&directory).await?;
    let table = db.create_empty_table("chunks", schema()).execute().await?;
    let mut state = 7u64;
    let centres: Vec<Vec<f32>> = (0..64).map(|_| unit(&mut state, None)).collect();
    let started = Instant::now();
    for first in (0..rows).step_by(10_000) {
        let ids: Vec<i64> = (first..(first + 10_000).min(rows)).map(|id| id as i64).collect();
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(ids.iter().map(|_| {
            let centre = &centres[(splitmix(&mut state) % 64) as usize];
            Some(unit(&mut state, Some(centre)).into_iter().map(Some))
        }), DIMENSIONS as i32);
        let batch = RecordBatch::try_new(schema(), vec![Arc::new(Int64Array::from(ids.clone())),
            Arc::new(StringArray::from_iter_values(ids.iter().map(|_| "document"))), Arc::new(vectors)])?;
        table.add(batch).execute().await?;
    }
    table.create_index(&["id"], Index::BTree(BTreeIndexBuilder::default())).execute().await?;
    table.optimize(OptimizeAction::Compact { options: Default::default(), remap_options: None }).await?;
    println!("synthetic table, {rows} rows (written in {:.1} s)", started.elapsed().as_secs_f64());
    measure(&table, queries, None).await?;
    // The index the knowledge base would build: about √rows partitions, 1/8 of them probed.
    let partitions = ((rows as f64).sqrt().ceil() as usize).clamp(16, 1024);
    let started = Instant::now();
    table.create_index(&["vector"], Index::IvfFlat(IvfFlatIndexBuilder::default().distance_type(DistanceType::Cosine)
        .target_partition_size(rows.div_ceil(partitions) as u32).sample_rate(64))).execute().await?;
    let nprobes = partitions.div_ceil(8).clamp(16, partitions);
    println!("  ivf index built in {:.1} s", started.elapsed().as_secs_f64());
    measure(&table, queries, Some(nprobes)).await?;
    drop(table);
    std::fs::remove_dir_all(&directory)?;
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let args = Args::parse();
    // The runtime of the knowledge base's vector table: two worker threads.
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).max_blocking_threads(2).enable_all().build()?;
    runtime.block_on(async {
        for directory in &args.table {
            let table = open(directory).await?.open_table("chunks").execute().await?;
            println!("{}: {} rows", directory.display(), table.count_rows(None).await?);
            measure(&table, args.queries, None).await?;
        }
        if !args.rows.is_empty() {
            let work = args.work.as_deref().ok_or_else(|| anyhow::anyhow!("--rows needs --work"))?;
            for rows in &args.rows { synthetic(work, *rows, args.queries).await?; }
        }
        Ok(())
    })
}
