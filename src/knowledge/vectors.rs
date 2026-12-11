use std::{collections::HashSet, path::Path, sync::Arc, time::Instant};
use arrow_array::{Array, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray, builder::{ListBuilder, StringBuilder}, types::Float32Type};
use arrow_schema::{DataType, Field, Schema};
use futures_util::TryStreamExt;
use lancedb::{DistanceType, Table, index::{Index, scalar::{BTreeIndexBuilder, BitmapIndexBuilder, LabelListIndexBuilder}, vector::IvfFlatIndexBuilder}, query::{ExecutableQuery, QueryBase, Select}, table::OptimizeAction};
use serde::{Deserialize, Serialize};
use crate::{error::{Error, Result}, model::{DIMENSIONS, now_ms}};
use super::types::RetrieveRequest;

/// The IVF index is built once the table holds this many rows; smaller tables are scanned.
pub const MIN_INDEX_ROWS: usize = 1024;
/// The index is retrained when the table has grown to this multiple of its rows at build time.
pub const REBUILD_GROWTH: usize = 4;
/// Queries probe 1/8 (12.5 %) of the partitions, within the 10–15 % target, but at least
/// MIN_NPROBES and at most every partition.
pub const NPROBES_DIVISOR: u32 = 8;
pub const MIN_NPROBES: usize = 16;
/// Probes of an index built before its parameters were recorded.
pub const LEGACY_NPROBES: usize = 32;
/// Self-check: Recall@RECALL_K of the index against an exact scan, for RECALL_SAMPLES
/// chunks of the table used as queries. Below RECALL_TARGET the index is rebuilt.
pub const RECALL_K: usize = 20;
pub const RECALL_SAMPLES: usize = 32;
pub const RECALL_TARGET: f64 = 0.95;
/// A recall check is repeated after a rebuild, after a day, or when the row count has
/// changed by a tenth since the last check.
pub const RECALL_CHECK_INTERVAL_MS: i64 = 86_400_000;

/// IVF partitions for a table of `rows` rows: √rows, clamped to 16..=1024.
pub fn partitions_for(rows: usize) -> u32 { ((rows as f64).sqrt().ceil() as u32).clamp(16, 1024) }

/// Rows per partition that give `partitions_for(rows)` partitions. The index is built with this
/// target rather than a partition count, because Lance records the target in the index and
/// keeps partitions near it when the index is optimized: partitions below a quarter of it are
/// joined and those above four times it are split. Without a recorded target Lance assumes
/// 4096 rows per IVF_FLAT partition and joins √rows-sized partitions until few remain.
pub fn target_partition_size_for(rows: usize) -> usize { rows.div_ceil(partitions_for(rows) as usize).max(1) }

pub fn nprobes_for(partitions: u32) -> usize {
    (partitions.div_ceil(NPROBES_DIVISOR) as usize).max(MIN_NPROBES).min(partitions as usize)
}

/// Vector index bookkeeping, persisted by the caller between maintenance runs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct IndexState {
    /// The current IVF index; None before it is built (or when it was built without records).
    pub build: Option<IndexBuild>,
    pub check: Option<RecallCheck>,
    /// Set by a failed recall check: the next maintenance rebuilds the index.
    pub rebuild: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexBuild {
    /// Why it was built: missing, unrecorded, growth, shrink or recall.
    #[serde(default)] pub reason: String,
    pub rows: usize,
    pub partitions: u32,
    pub nprobes: usize,
    pub built_at_ms: i64,
    pub duration_ms: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecallCheck {
    pub recall_at_20: f64,
    pub samples: usize,
    pub rows: usize,
    pub nprobes: usize,
    pub checked_at_ms: i64,
}

impl IndexState {
    /// Probes for queries against the current index.
    pub fn nprobes(&self) -> usize { self.build.as_ref().map_or(LEGACY_NPROBES, |build| build.nprobes) }

    /// Why maintenance has to (re)build the index of a table with `rows` rows, if it has to.
    /// `indexed` tells whether the table has a vector index at all.
    pub fn rebuild_reason(&self, rows: usize, indexed: bool) -> Option<String> {
        if rows < MIN_INDEX_ROWS { return None; }
        if !indexed { return Some("missing".into()); }
        let Some(build) = &self.build else { return Some("unrecorded".into()) };
        if let Some(reason) = &self.rebuild { return Some(reason.clone()); }
        if rows >= build.rows.saturating_mul(REBUILD_GROWTH) { return Some("growth".into()); }
        // Deletions left at least twice the partitions that the remaining rows need.
        if partitions_for(rows).saturating_mul(2) <= build.partitions { return Some("shrink".into()); }
        None
    }

    fn check_due(&self, rows: usize, now: i64) -> bool {
        self.check.as_ref().is_none_or(|check| now.saturating_sub(check.checked_at_ms) >= RECALL_CHECK_INTERVAL_MS
            || rows.abs_diff(check.rows).saturating_mul(10) >= check.rows)
    }
}

pub struct VectorRow {
    pub id: i64,
    pub source_id: String,
    pub kind: String,
    pub project: String,
    pub tags: Vec<String>,
    pub vector: Vec<f32>,
}

pub struct Vectors {
    runtime: tokio::runtime::Runtime,
    table: Table,
    maintenance: Option<tokio::task::JoinHandle<std::result::Result<IndexState, lancedb::Error>>>,
    pub created: bool,
    indexed_columns: HashSet<String>,
    nprobes: usize,
}

fn index_error(error: impl std::fmt::Display) -> Error { Error::Unavailable(format!("Vector index: {error}")) }

impl Vectors {
    pub fn open(directory: &Path) -> Result<Self> {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).max_blocking_threads(2).enable_all().build()?;
        let (table, created) = runtime.block_on(async {
            let session = Arc::new(lance::session::Session::new(64 * 1024 * 1024, 32 * 1024 * 1024, Default::default()));
            let db = lancedb::connect(directory.to_string_lossy().as_ref()).session(session).execute().await?;
            match db.open_table("chunks").execute().await {
                Ok(table) => Ok((table, false)),
                Err(lancedb::Error::TableNotFound { .. }) => db.create_empty_table("chunks", schema()).execute().await.map(|table| (table, true)),
                Err(error) => Err(error),
            }
        }).map_err(index_error)?;
        let indexed_columns = runtime.block_on(table.list_indices()).map_err(index_error)?.into_iter().flat_map(|index| index.columns).collect();
        Ok(Self { runtime, table, maintenance: None, created, indexed_columns, nprobes: LEGACY_NPROBES })
    }

    pub fn upsert(&mut self, rows: &[VectorRow]) -> Result<()> {
        if rows.is_empty() { return Ok(()); }
        let vectors = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            rows.iter().map(|row| Some(row.vector.iter().copied().map(Some))), DIMENSIONS as i32);
        let mut tags = ListBuilder::new(StringBuilder::new());
        for row in rows {
            for tag in &row.tags { tags.values().append_value(tag); }
            tags.append(true);
        }
        let batch = RecordBatch::try_new(schema(), vec![
            Arc::new(Int64Array::from_iter_values(rows.iter().map(|row| row.id))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|row| row.source_id.as_str()))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|row| row.kind.as_str()))),
            Arc::new(StringArray::from_iter_values(rows.iter().map(|row| row.project.as_str()))),
            Arc::new(tags.finish()),
            Arc::new(vectors),
        ]).map_err(index_error)?;
        let data = Box::new(RecordBatchIterator::new(vec![Ok(batch)], schema()));
        self.runtime.block_on(async {
            let mut merge = self.table.merge_insert(&["id"]);
            merge.when_matched_update_all(None).when_not_matched_insert_all();
            merge.execute(data).await
        }).map_err(index_error)?;
        // An indexed merge key avoids scanning the complete corpus for every
        // ingestion batch; metadata indexes apply filters before ANN truncation.
        for (column, index) in [("id", Index::BTree(BTreeIndexBuilder::default())),
            ("project", Index::BTree(BTreeIndexBuilder::default())), ("kind", Index::Bitmap(BitmapIndexBuilder::default())),
            ("tags", Index::LabelList(LabelListIndexBuilder::default()))] {
            if !self.indexed_columns.contains(column) && (column != "tags" || rows.iter().any(|row| !row.tags.is_empty())) {
                self.runtime.block_on(self.table.create_index(&[column], index).execute()).map_err(index_error)?;
                self.indexed_columns.insert(column.into());
            }
        }
        Ok(())
    }

    /// Partitions probed by approximate queries; set from the recorded index build.
    pub fn set_nprobes(&mut self, nprobes: usize) { self.nprobes = nprobes.max(1); }

    pub fn search(&self, vector: &[f32], request: &RetrieveRequest, limit: usize) -> Result<Vec<(i64, f64)>> {
        self.nearest(vector, request, limit, None)
    }

    /// Exact similarities of the given chunks that also satisfy the request filters.
    pub fn similarities(&self, vector: &[f32], request: &RetrieveRequest, ids: &[i64]) -> Result<Vec<(i64, f64)>> {
        if ids.is_empty() { return Ok(Vec::new()); }
        self.nearest(vector, request, ids.len(), Some(ids))
    }

    fn nearest(&self, vector: &[f32], request: &RetrieveRequest, limit: usize, ids: Option<&[i64]>) -> Result<Vec<(i64, f64)>> {
        let mut filters = Vec::new();
        if let Some(ids) = ids { filters.push(format!("id IN ({})", ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(","))); }
        if let Some(project) = &request.filter.project { filters.push(format!("project = '{}'", project.replace('\'', "''"))); }
        if let Some(kind) = &request.kind { filters.push(format!("kind = '{}'", kind.replace('\'', "''"))); }
        if !request.filter.tags.is_empty() {
            let tags = request.filter.tags.iter().map(|tag| format!("'{}'",tag.replace('\'',"''"))).collect::<Vec<_>>().join(",");
            filters.push(format!("array_has_all(tags, [{tags}])"));
        }
        let batches = self.runtime.block_on(async {
            let mut query = self.table.query().nearest_to(vector)?.distance_type(DistanceType::Cosine)
                .nprobes(self.nprobes).limit(limit).select(Select::columns(&["id", "_distance"]));
            if !filters.is_empty() { query = query.only_if(filters.join(" AND ")); }
            if request.exact || ids.is_some() { query = query.bypass_vector_index(); }
            query.execute().await?.try_collect::<Vec<_>>().await
        }).map_err(index_error)?;
        let mut hits = Vec::new();
        for batch in batches {
            let ids = batch.column_by_name("id").and_then(|column| column.as_any().downcast_ref::<Int64Array>())
                .ok_or_else(|| Error::Internal("Vector index did not return chunk IDs".into()))?;
            let distances = batch.column_by_name("_distance").and_then(|column| column.as_any().downcast_ref::<Float32Array>())
                .ok_or_else(|| Error::Internal("Vector index did not return distances".into()))?;
            for index in 0..batch.num_rows() {
                if !ids.is_null(index) && !distances.is_null(index) {
                    hits.push((ids.value(index), (1.0 - f64::from(distances.value(index))).clamp(-1.0, 1.0)));
                }
            }
        }
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(hits)
    }

    pub fn delete(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() { return Ok(()); }
        let expression = format!("id IN ({})", ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(","));
        self.runtime.block_on(self.table.delete(expression.as_str())).map_err(index_error)?;
        Ok(())
    }

    /// Starts compaction, index (re)building and the recall self-check in the background,
    /// from the persisted `state`. Returns false while a previous run is still active.
    pub fn start_maintenance(&mut self, state: IndexState) -> bool {
        if self.maintenance.is_some() { return false; }
        let table = self.table.clone();
        self.maintenance = Some(self.runtime.spawn(maintain(table, state)));
        true
    }

    /// None: no maintenance started. Some(None): still running. Some(Some(state)): finished;
    /// the caller persists the new index state. Query probes follow its build.
    pub fn poll_maintenance(&mut self) -> Result<Option<Option<IndexState>>> {
        if !self.maintenance.as_ref().is_some_and(|task| task.is_finished()) {
            return Ok(self.maintenance.as_ref().map(|_| None));
        }
        let Some(task) = self.maintenance.take() else { return Ok(None) };
        let state = self.runtime.block_on(task).map_err(index_error)?.map_err(index_error)?;
        self.set_nprobes(state.nprobes());
        Ok(Some(Some(state)))
    }
}

async fn maintain(table: Table, mut state: IndexState) -> std::result::Result<IndexState, lancedb::Error> {
    let rows = table.count_rows(None).await?;
    let mut rebuilt = false;
    if rows > 0 {
        table.optimize(OptimizeAction::Compact { options: Default::default(), remap_options: None }).await?;
        let indexes = table.list_indices().await?;
        let indexed = indexes.iter().any(|index| index.columns.iter().any(|column| column == "vector"));
        if let Some(reason) = state.rebuild_reason(rows, indexed) {
            let started = Instant::now();
            // Replaces the previous index in one commit; queries use the old one until then.
            table.create_index(&["vector"], Index::IvfFlat(IvfFlatIndexBuilder::default().distance_type(DistanceType::Cosine)
                .target_partition_size(target_partition_size_for(rows) as u32).sample_rate(64))).replace(true).execute().await?;
            // Partitions and probes are taken from the index below.
            state.build = Some(IndexBuild { reason, rows, partitions: 0, nprobes: 0, built_at_ms: now_ms(), duration_ms: started.elapsed().as_millis() as u64 });
            state.check = None;
            state.rebuild = None;
            rebuilt = true;
        }
        table.optimize(OptimizeAction::Index(Default::default())).await?;
        // Optimizing may join or split partitions, so their number is read from the index. A
        // change keeps any probes added for recall, scales the rest, and is checked again.
        if let Some(build) = state.build.as_mut() && let Some(partitions) = vector_partitions(&table).await?
            && partitions != build.partitions {
            build.partitions = partitions;
            build.nprobes = build.nprobes.max(nprobes_for(partitions)).min(partitions as usize);
            state.check = None;
        }
        let now = now_ms();
        let due = (indexed || rebuilt) && state.check_due(rows, now);
        if let Some(build) = state.build.as_mut() && due {
            let seed = (now as u64) ^ (rows as u64).rotate_left(32);
            let mut measured = sampled_recall(&table, build.nprobes, seed).await?;
            if rebuilt {
                // A new index that misses the target probes more partitions rather than being
                // rebuilt again; probing every partition is an exact search.
                while measured.is_some_and(|(recall, _)| recall < RECALL_TARGET) && build.nprobes < build.partitions as usize {
                    build.nprobes = (build.nprobes * 2).min(build.partitions as usize);
                    measured = sampled_recall(&table, build.nprobes, seed).await?;
                }
            }
            if let Some((recall, samples)) = measured {
                state.check = Some(RecallCheck { recall_at_20: recall, samples, rows, nprobes: build.nprobes, checked_at_ms: now_ms() });
                if !rebuilt && recall < RECALL_TARGET { state.rebuild = Some("recall".into()); }
            }
        }
    }
    table.optimize(OptimizeAction::Prune { older_than: None, delete_unverified: None, error_if_tagged_old_versions: None }).await?;
    Ok(state)
}

/// Recall@RECALL_K of approximate search with `nprobes` against an exact scan, using up to
/// RECALL_SAMPLES rows of the table as queries (each query's own row is not counted).
/// None when the table is too small to measure.
async fn sampled_recall(table: &Table, nprobes: usize, seed: u64) -> std::result::Result<Option<(f64, usize)>, lancedb::Error> {
    let ids = column_ids(table.query().select(Select::columns(&["id"])).execute().await?.try_collect::<Vec<_>>().await?)?;
    if ids.len() <= RECALL_K { return Ok(None); }
    let mut sample = Vec::with_capacity(RECALL_SAMPLES);
    let mut state = seed;
    while sample.len() < RECALL_SAMPLES.min(ids.len()) {
        // splitmix64: a deterministic sample for a given seed, without a random crate.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        let id = ids[((value ^ (value >> 31)) % ids.len() as u64) as usize];
        if !sample.contains(&id) { sample.push(id); }
    }
    let filter = format!("id IN ({})", sample.iter().map(ToString::to_string).collect::<Vec<_>>().join(","));
    let batches = table.query().only_if(filter).select(Select::columns(&["id", "vector"])).execute().await?.try_collect::<Vec<_>>().await?;
    let mut queries = Vec::new();
    for batch in &batches {
        let ids = batch.column_by_name("id").and_then(|column| column.as_any().downcast_ref::<Int64Array>());
        let vectors = batch.column_by_name("vector").and_then(|column| column.as_any().downcast_ref::<FixedSizeListArray>());
        let (Some(ids), Some(vectors)) = (ids, vectors) else { return Err(lancedb::Error::Runtime { message: "Vector table lacks id or vector columns".into() }) };
        for row in 0..batch.num_rows() {
            if ids.is_null(row) || vectors.is_null(row) { continue; }
            let values = vectors.value(row);
            let Some(values) = values.as_any().downcast_ref::<Float32Array>() else { continue };
            queries.push((ids.value(row), values.values().to_vec()));
        }
    }
    let (mut found, mut expected) = (0, 0);
    for (id, vector) in &queries {
        let neighbours = |exact: bool| {
            let table = table.clone();
            let vector = vector.clone();
            async move {
                let mut query = table.query().nearest_to(vector.as_slice())?.distance_type(DistanceType::Cosine).nprobes(nprobes)
                    .limit(RECALL_K + 1).select(Select::columns(&["id"]));
                if exact { query = query.bypass_vector_index(); }
                column_ids(query.execute().await?.try_collect::<Vec<_>>().await?)
            }
        };
        let exact: Vec<i64> = neighbours(true).await?.into_iter().filter(|other| other != id).take(RECALL_K).collect();
        let approximate: HashSet<i64> = neighbours(false).await?.into_iter().filter(|other| other != id).take(RECALL_K).collect();
        expected += exact.len();
        found += exact.iter().filter(|other| approximate.contains(other)).count();
    }
    Ok((expected > 0).then(|| (found as f64 / expected as f64, queries.len())))
}

/// Partitions of the vector index, from Lance's index statistics; None without an index.
async fn vector_partitions(table: &Table) -> std::result::Result<Option<u32>, lancedb::Error> {
    use lance::index::DatasetIndexExt;
    let indexes = table.list_indices().await?;
    let (Some(index), Some(dataset)) = (indexes.iter().find(|index| index.columns.iter().any(|column| column == "vector")), table.dataset()) else { return Ok(None) };
    let statistics = dataset.get().await?.index_statistics(&index.name).await
        .map_err(|error| lancedb::Error::Runtime { message: format!("Vector index statistics: {error}") })?;
    let statistics: serde_json::Value = serde_json::from_str(&statistics)
        .map_err(|error| lancedb::Error::Runtime { message: format!("Vector index statistics: {error}") })?;
    Ok(statistics["indices"].as_array().and_then(|indices| indices.iter().filter_map(|index| index["num_partitions"].as_u64()).max()).map(|partitions| partitions as u32))
}

fn column_ids(batches: Vec<RecordBatch>) -> std::result::Result<Vec<i64>, lancedb::Error> {
    let mut ids = Vec::new();
    for batch in batches {
        let column = batch.column_by_name("id").and_then(|column| column.as_any().downcast_ref::<Int64Array>())
            .ok_or_else(|| lancedb::Error::Runtime { message: "Vector table did not return chunk IDs".into() })?;
        ids.extend(column.iter().flatten());
    }
    Ok(ids)
}

fn schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("source_id", DataType::Utf8, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("project", DataType::Utf8, false),
        Field::new("tags", DataType::List(Arc::new(Field::new("item", DataType::Utf8, true))), false),
        Field::new("vector", DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), DIMENSIONS as i32), true),
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn splitmix(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = *state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn random_vector(state: &mut u64) -> Vec<f32> {
        (0..DIMENSIONS).map(|_| (splitmix(state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect()
    }

    fn normalized(mut vector: Vec<f32>) -> Vec<f32> {
        let norm = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        vector.iter_mut().for_each(|value| *value /= norm);
        vector
    }

    /// Rows `ids` of a synthetic corpus: with `clusters`, each vector is one of that many
    /// topic centres plus noise (like embeddings of related passages); with 0 the vectors are
    /// uniformly random, the hardest case for an IVF index.
    fn rows(ids: std::ops::Range<i64>, clusters: u64) -> Vec<VectorRow> {
        let mut centres = 7u64;
        let centres: Vec<Vec<f32>> = (0..clusters).map(|_| normalized(random_vector(&mut centres))).collect();
        ids.map(|id| {
            let mut state = id as u64 ^ 0x5eed;
            let noise = random_vector(&mut state);
            let vector = match centres.get((splitmix(&mut state) % clusters.max(1)) as usize) {
                Some(centre) => centre.iter().zip(&noise).map(|(centre, noise)| centre + 0.04 * noise).collect(),
                None => noise,
            };
            VectorRow { id, source_id: format!("s{id}"), kind: "document".into(), project: String::new(), tags: Vec::new(), vector: normalized(vector) }
        }).collect()
    }

    fn run(vectors: &mut Vectors, state: IndexState) -> IndexState {
        assert!(vectors.start_maintenance(state));
        let start = Instant::now();
        loop {
            if let Some(Some(state)) = vectors.poll_maintenance().unwrap() {
                assert_eq!(vectors.nprobes, state.nprobes(), "queries probe what the build recorded");
                return state;
            }
            assert!(start.elapsed() < Duration::from_secs(600), "maintenance did not finish");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn directory() -> tempfile::TempDir {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
        std::fs::create_dir_all(&root).unwrap();
        tempfile::tempdir_in(root).unwrap()
    }

    fn build(rows: usize, partitions: u32) -> IndexBuild {
        IndexBuild { reason: "growth".into(), rows, partitions, nprobes: nprobes_for(partitions), built_at_ms: 0, duration_ms: 0 }
    }

    #[test]
    fn partitions_and_probes_follow_the_row_count() {
        assert_eq!([100, 1024, 4096, 8192, 100_000, 2_000_000].map(partitions_for), [16, 32, 64, 91, 317, 1024]);
        assert_eq!([16, 32, 64, 128, 317, 1024].map(nprobes_for), [16, 16, 16, 16, 40, 128]);
        assert_eq!([1024, 2048, 4096, 100_000].map(target_partition_size_for), [32, 45, 64, 316]);
        for partitions in 128..=1024 {
            let share = nprobes_for(partitions) as f64 / f64::from(partitions);
            assert!((0.10..=0.15).contains(&share), "{partitions}: {share}");
        }
        assert_eq!(IndexState::default().nprobes(), LEGACY_NPROBES);
    }

    #[test]
    fn rebuild_reasons() {
        let recorded = IndexState { build: Some(build(2048, 46)), check: None, rebuild: None };
        assert_eq!(IndexState::default().rebuild_reason(MIN_INDEX_ROWS - 1, false), None, "small tables are scanned");
        assert_eq!(IndexState::default().rebuild_reason(MIN_INDEX_ROWS, false).as_deref(), Some("missing"));
        assert_eq!(IndexState::default().rebuild_reason(5000, true).as_deref(), Some("unrecorded"));
        assert_eq!(recorded.rebuild_reason(2048 * 4 - 1, true), None);
        assert_eq!(recorded.rebuild_reason(2048 * 4, true).as_deref(), Some("growth"));
        assert_eq!(recorded.rebuild_reason(2048, false).as_deref(), Some("missing"), "a deleted index is rebuilt");
        let flagged = IndexState { rebuild: Some("recall".into()), ..recorded.clone() };
        assert_eq!(flagged.rebuild_reason(2048, true).as_deref(), Some("recall"));
        // 100 000 rows had 317 partitions; 20 000 rows need 142, so most partitions are sparse.
        let shrunk = IndexState { build: Some(build(100_000, 317)), ..Default::default() };
        assert_eq!(shrunk.rebuild_reason(20_000, true).as_deref(), Some("shrink"));
        assert_eq!(shrunk.rebuild_reason(30_000, true), None);
        assert_eq!(shrunk.rebuild_reason(1000, true), None, "below the index threshold again");
    }

    fn reason(state: &IndexState) -> &str { state.build.as_ref().map_or("", |build| build.reason.as_str()) }

    #[test]
    fn index_is_retrained_when_the_table_grows_fourfold() {
        let dir = directory();
        let mut vectors = Vectors::open(dir.path()).unwrap();
        vectors.upsert(&rows(0..1024, 32)).unwrap();
        let first = run(&mut vectors, IndexState::default());
        let built = first.build.clone().unwrap();
        assert_eq!((built.reason.as_str(), built.rows, built.nprobes), ("missing", 1024, 16));
        // Lance may join a few sparse partitions of the 32 it trained, never most of them.
        assert!((24..=32).contains(&built.partitions), "{built:?}");
        let check = first.check.clone().unwrap();
        assert!(check.recall_at_20 >= RECALL_TARGET, "{check:?}");
        assert_eq!((check.samples, check.rows), (RECALL_SAMPLES, 1024));

        // Three times the rows: new rows join the existing partitions (Lance splits those that
        // outgrow the target), and the self-check, due because the table grew by more than a
        // tenth, still passes without retraining.
        vectors.upsert(&rows(1024..3072, 32)).unwrap();
        let grown = run(&mut vectors, first.clone());
        let (before, after) = (first.build.as_ref().unwrap(), grown.build.as_ref().unwrap());
        assert_eq!((after.reason.as_str(), after.rows, after.built_at_ms), ("missing", 1024, before.built_at_ms), "not rebuilt");
        assert!(after.partitions >= before.partitions && after.nprobes >= nprobes_for(after.partitions), "{after:?}");
        let check = grown.check.clone().unwrap();
        assert_eq!(check.rows, 3072);
        assert!(check.recall_at_20 >= RECALL_TARGET, "{check:?}");
        assert_eq!(grown.rebuild, None);

        vectors.upsert(&rows(3072..4096, 32)).unwrap();
        let retrained = run(&mut vectors, grown.clone());
        let built = retrained.build.clone().unwrap();
        assert_eq!((built.reason.as_str(), built.rows), ("growth", 4096));
        assert!((48..=64).contains(&built.partitions), "{built:?}");
        assert!(built.nprobes >= 16 && built.built_at_ms >= first.build.unwrap().built_at_ms);
        assert!(retrained.check.as_ref().unwrap().recall_at_20 >= RECALL_TARGET);

        // Nothing changed: no rebuild and no new check.
        assert_eq!(run(&mut vectors, retrained.clone()), retrained);
        let request = RetrieveRequest { query: String::new(), filter: Default::default(), kind: None, limit: 5, keyword: false, exact: false, context: 0, rerank: None };
        let probe = rows(17..18, 32).remove(0).vector;
        assert_eq!(vectors.search(&probe, &request, 1).unwrap()[0].0, 17);
        // The probes cover a fraction of the partitions, so a query reads a fraction of the rows.
        let reached = vectors.search(&probe, &request, 4096).unwrap().len();
        assert!(reached < 4096 / 2, "{reached} rows reached with {} of {} partitions", built.nprobes, built.partitions);
    }

    #[test]
    fn low_recall_flags_a_rebuild_that_probes_more_partitions() {
        let dir = directory();
        let mut vectors = Vectors::open(dir.path()).unwrap();
        vectors.upsert(&rows(0..2048, 0)).unwrap();
        let first = run(&mut vectors, IndexState::default());
        assert_eq!(reason(&first), "missing");
        assert!(first.check.as_ref().unwrap().recall_at_20 >= RECALL_TARGET, "{first:?}");

        // The same index probed far too narrowly: the periodic check measures the loss and
        // flags the index; maintenance itself does not lower or raise the probes.
        let mut narrow = first.clone();
        narrow.build.as_mut().unwrap().nprobes = 1;
        narrow.check = None;
        let checked = run(&mut vectors, narrow.clone());
        assert_eq!(checked.build, narrow.build, "not rebuilt");
        let check = checked.check.clone().unwrap();
        assert!(check.recall_at_20 < RECALL_TARGET && check.nprobes == 1, "{check:?}");
        assert_eq!(checked.rebuild.as_deref(), Some("recall"));

        // The next run rebuilds and probes enough partitions to reach the target again.
        let rebuilt = run(&mut vectors, checked);
        assert_eq!((reason(&rebuilt), rebuilt.rebuild.as_deref()), ("recall", None));
        let build = rebuilt.build.unwrap();
        let check = rebuilt.check.unwrap();
        assert!(check.recall_at_20 >= RECALL_TARGET && check.nprobes == build.nprobes && build.nprobes >= nprobes_for(build.partitions), "{check:?}");
    }

    #[test]
    fn an_index_built_without_records_is_rebuilt_once() {
        let dir = directory();
        let mut vectors = Vectors::open(dir.path()).unwrap();
        vectors.upsert(&rows(0..1100, 16)).unwrap();
        vectors.runtime.block_on(vectors.table.create_index(&["vector"], Index::IvfFlat(IvfFlatIndexBuilder::default()
            .distance_type(DistanceType::Cosine).num_partitions(8))).execute()).unwrap();
        let first = run(&mut vectors, IndexState::default());
        assert_eq!(reason(&first), "unrecorded");
        let partitions = first.build.as_ref().unwrap().partitions;
        assert!((24..=34).contains(&partitions), "{first:?}");
        assert_eq!(run(&mut vectors, first.clone()).build, first.build);
    }
}
