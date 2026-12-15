use std::{collections::HashSet, path::Path, sync::Arc, time::Instant};
use arrow_array::{Array, FixedSizeListArray, Float32Array, Int64Array, ListArray, RecordBatch, RecordBatchIterator, StringArray, UInt64Array, builder::{ListBuilder, StringBuilder}, types::Float32Type};
use arrow_schema::{DataType, Field, Schema};
use futures_util::TryStreamExt;
use lancedb::{DistanceType, Table, index::{Index, scalar::{BTreeIndexBuilder, BitmapIndexBuilder, LabelListIndexBuilder}, vector::IvfFlatIndexBuilder}, query::{ExecutableQuery, QueryBase, Select}, table::OptimizeAction};
use serde::{Deserialize, Serialize};
use crate::{error::{Error, Result}, model::{DIMENSIONS, now_ms}};
use super::types::RetrieveRequest;

/// The IVF index is built once the table holds this many rows. Smaller tables have no vector
/// index and every query is an exact scan, which stays fast at this size (ADR-006).
pub const MIN_INDEX_ROWS: usize = 50_000;
/// The index is retrained when the table has grown to this multiple of its rows at build time.
pub const REBUILD_GROWTH: usize = 4;
/// Queries probe 1/8 (12.5 %) of the partitions, within the 10–15 % target, but at least
/// MIN_NPROBES and at most every partition.
pub const NPROBES_DIVISOR: u32 = 8;
pub const MIN_NPROBES: usize = 16;
/// Probes of an index built before its parameters were recorded.
pub const LEGACY_NPROBES: usize = 32;
/// Self-check: Recall@RECALL_K of the index against an exact scan, for up to RECALL_SAMPLES
/// query-like vectors (sampled chunk titles and heading paths embedded as queries). Below
/// RECALL_TARGET the index is rebuilt.
pub const RECALL_K: usize = 20;
pub const RECALL_SAMPLES: usize = 32;
pub const RECALL_TARGET: f64 = 0.95;
/// A recall check is repeated after a rebuild, after a day, or when the row count has
/// changed by a tenth since the last check.
pub const RECALL_CHECK_INTERVAL_MS: i64 = 86_400_000;

/// Maintenance deletes table versions that were superseded at least this long ago, with the
/// files only they reference. A query reads the version that was current when it started, so
/// a version is deleted only after a newer one has existed for the whole retention; the
/// latest version is never deleted.
pub const VERSION_RETENTION_MS: i64 = 300_000;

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

    /// How queries search the vectors: `ivf` with the recorded build, otherwise `exact`
    /// (below the index threshold, and above it until the index has been built).
    pub fn mode(&self) -> &'static str { if self.build.is_some() { "ivf" } else { "exact" } }

    /// Why maintenance has to (re)build the index of a table with `rows` rows, if it has to.
    /// `indexed` tells whether the table has a vector index at all; tables below `min_rows`
    /// have none.
    pub fn rebuild_reason(&self, rows: usize, indexed: bool, min_rows: usize) -> Option<String> {
        if rows < min_rows { return None; }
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
    maintenance: Option<Task<(IndexState, Option<i64>)>>,
    pruning: Option<Task<Option<i64>>>,
    /// When the versions that maintenance or pruning left can be deleted (Unix ms); None when
    /// the latest version was the only one.
    pub prune_due_ms: Option<i64>,
    pub created: bool,
    indexed_columns: HashSet<String>,
    nprobes: usize,
    /// Queries bypass the vector index: the table has no recorded IVF build.
    exact: bool,
    min_index_rows: usize,
    retention_ms: i64,
    /// Exact-mode copy of the table version the handle reads; see `Matrix`.
    matrix: Option<Matrix>,
    matrix_enabled: bool,
    /// Whether `matrix` was read again since `take_matrix_reloaded`.
    matrix_reloaded: bool,
}

/// The rows of one table version in memory, for exact queries on tables below the IVF
/// threshold. It answers exactly as Lance's exact scan: the same cosine kernel on the same
/// float32 values, the same filters applied before the top-k cut, and distance ties broken by
/// `_rowid` as Lance's sort does. It is read again whenever the handle's version changes,
/// that is after every committed write, maintenance or refresh, so it never mixes versions.
struct Matrix {
    version: u64,
    /// None when the version has MIN_INDEX_ROWS rows or more: queries scan the table.
    rows: Option<MatrixRows>,
}

#[derive(Default)]
struct MatrixRows {
    /// Per row in `_rowid` order: the chunk id, `_rowid`, project, kind and tags.
    ids: Vec<i64>,
    row_ids: Vec<u64>,
    projects: Vec<String>,
    kinds: Vec<String>,
    tags: Vec<Vec<String>>,
    /// The vectors, row after row, DIMENSIONS values each.
    values: Vec<f32>,
}

/// Maintenance or pruning running on the Lance runtime.
type Task<T> = tokio::task::JoinHandle<std::result::Result<T, lancedb::Error>>;

fn index_error(error: impl std::fmt::Display) -> Error { Error::Unavailable(format!("Vector index: {error}")) }

impl Vectors {
    pub fn open(directory: &Path) -> Result<Self> {
        Self::open_with(directory, true)?.ok_or_else(|| Error::Internal("Vector table was not created".into()))
    }

    /// Opens the table for queries only, on a runtime of its own so that maintenance on the
    /// writer's runtime never delays it; None while the table does not exist. The handle keeps
    /// the version it opened until `refresh`.
    pub fn open_existing(directory: &Path) -> Result<Option<Self>> {
        if !directory.exists() { return Ok(None); }
        Self::open_with(directory, false)
    }

    fn open_with(directory: &Path, create: bool) -> Result<Option<Self>> {
        let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).max_blocking_threads(2).enable_all().build()?;
        let opened = runtime.block_on(async {
            let session = Arc::new(lance::session::Session::new(64 * 1024 * 1024, 32 * 1024 * 1024, Default::default()));
            let db = lancedb::connect(directory.to_string_lossy().as_ref()).session(session).execute().await?;
            match db.open_table("chunks").execute().await {
                Ok(table) => Ok(Some((table, false))),
                Err(lancedb::Error::TableNotFound { .. }) if create => db.create_empty_table("chunks", schema()).execute().await.map(|table| Some((table, true))),
                Err(lancedb::Error::TableNotFound { .. }) => Ok(None),
                Err(error) => Err(error),
            }
        }).map_err(index_error)?;
        let Some((table, created)) = opened else { return Ok(None); };
        let indexed_columns = runtime.block_on(table.list_indices()).map_err(index_error)?.into_iter().flat_map(|index| index.columns).collect();
        Ok(Some(Self { runtime, table, maintenance: None, pruning: None, prune_due_ms: None, created, indexed_columns, nprobes: LEGACY_NPROBES, exact: true,
            min_index_rows: MIN_INDEX_ROWS, retention_ms: VERSION_RETENTION_MS, matrix: None, matrix_enabled: true, matrix_reloaded: false }))
    }

    /// Whether the in-memory copy (`Matrix`) was read again since the last call. The memory of
    /// the previous copy and of reading the new one is then free, but glibc keeps it resident
    /// until `heap::trim`.
    pub fn take_matrix_reloaded(&mut self) -> bool { std::mem::take(&mut self.matrix_reloaded) }

    /// Moves a query handle to the latest committed version of the table.
    pub fn refresh(&mut self) -> Result<()> {
        self.runtime.block_on(self.table.checkout_latest()).map_err(index_error)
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

    /// Queries follow the persisted index state: the probes of its IVF build, or an exact
    /// scan without one.
    pub fn follow(&mut self, state: &IndexState) {
        self.nprobes = state.nprobes().max(1);
        self.exact = state.build.is_none();
    }

    /// Rows from which maintenance builds an IVF index; MIN_INDEX_ROWS outside tests.
    pub fn set_min_index_rows(&mut self, rows: usize) { self.min_index_rows = rows.max(1); }

    /// How long superseded versions are kept; VERSION_RETENTION_MS outside tests.
    pub fn set_version_retention_ms(&mut self, retention_ms: i64) { self.retention_ms = retention_ms.max(0); }

    /// Whether exact queries may use the in-memory copy (`Matrix`); on by default. Off, every
    /// query runs on Lance, which the parity checks compare against.
    pub fn set_matrix_enabled(&mut self, enabled: bool) {
        self.matrix_enabled = enabled;
        if !enabled { self.matrix = None; }
    }

    pub fn search(&mut self, vector: &[f32], request: &RetrieveRequest, limit: usize) -> Result<Vec<(i64, f64)>> {
        self.nearest(vector, request, limit, None)
    }

    /// Exact similarities of the given chunks that also satisfy the request filters.
    pub fn similarities(&mut self, vector: &[f32], request: &RetrieveRequest, ids: &[i64]) -> Result<Vec<(i64, f64)>> {
        if ids.is_empty() { return Ok(Vec::new()); }
        self.nearest(vector, request, ids.len(), Some(ids))
    }

    fn nearest(&mut self, vector: &[f32], request: &RetrieveRequest, limit: usize, ids: Option<&[i64]>) -> Result<Vec<(i64, f64)>> {
        let exact = self.exact || request.exact || ids.is_some();
        if exact && let Some(hits) = self.matrix_nearest(vector, request, limit, ids)? { return Ok(hits); }
        self.scan(vector, request, limit, ids)
    }

    /// `nearest` on Lance: an exact scan, or the IVF index with the recorded probes.
    fn scan(&self, vector: &[f32], request: &RetrieveRequest, limit: usize, ids: Option<&[i64]>) -> Result<Vec<(i64, f64)>> {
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
            if self.exact || request.exact || ids.is_some() { query = query.bypass_vector_index(); }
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

    /// The exact scan of `nearest` on the in-memory copy of the table version this handle
    /// reads; None when the copy does not apply (disabled, a table of MIN_INDEX_ROWS rows or
    /// more, or a version that changed while it was read), and Lance answers instead.
    fn matrix_nearest(&mut self, vector: &[f32], request: &RetrieveRequest, limit: usize, ids: Option<&[i64]>) -> Result<Option<Vec<(i64, f64)>>> {
        if !self.matrix_enabled || vector.len() != DIMENSIONS { return Ok(None); }
        let version = self.runtime.block_on(self.table.version()).map_err(index_error)?;
        if self.matrix.as_ref().is_none_or(|matrix| matrix.version != version) {
            self.matrix = None;
            self.matrix_reloaded = true;
            self.matrix = self.runtime.block_on(read_matrix(&self.table, self.min_index_rows)).map_err(index_error)?;
        }
        let Some(rows) = self.matrix.as_ref().and_then(|matrix| matrix.rows.as_ref()) else { return Ok(None); };
        let ids: Option<HashSet<i64>> = ids.map(|ids| ids.iter().copied().collect());
        let project = request.filter.project.as_deref();
        let kind = request.kind.as_deref();
        // Lance computes the distances of the rows that pass the filters with this kernel, drops
        // NaN, sorts by (distance, _rowid) and keeps `limit`; a row's distance does not depend
        // on the other rows of its batch.
        let mut candidates: Vec<(f32, u64, i64)> = lance_linalg::distance::cosine_distance_batch(vector, &rows.values, DIMENSIONS).enumerate()
            .filter(|(row, distance)| !distance.is_nan()
                && ids.as_ref().is_none_or(|ids| ids.contains(&rows.ids[*row]))
                && project.is_none_or(|project| rows.projects[*row] == project)
                && kind.is_none_or(|kind| rows.kinds[*row] == kind)
                && request.filter.tags.iter().all(|tag| rows.tags[*row].contains(tag)))
            .map(|(row, distance)| (distance, rows.row_ids[row], rows.ids[row])).collect();
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        candidates.truncate(limit);
        let mut hits: Vec<(i64, f64)> = candidates.into_iter().map(|(distance, _, id)| (id, (1.0 - f64::from(distance)).clamp(-1.0, 1.0))).collect();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        Ok(Some(hits))
    }

    pub fn delete(&self, ids: &[i64]) -> Result<()> {
        if ids.is_empty() { return Ok(()); }
        let expression = format!("id IN ({})", ids.iter().map(ToString::to_string).collect::<Vec<_>>().join(","));
        self.runtime.block_on(self.table.delete(expression.as_str())).map_err(index_error)?;
        Ok(())
    }

    /// Starts compaction, index (re)building and the recall self-check in the background,
    /// from the persisted `state`. `queries` are the query-like vectors of the self-check;
    /// without them an IVF index is not checked. Returns false while a previous run is active.
    pub fn start_maintenance(&mut self, state: IndexState, queries: Vec<Vec<f32>>) -> bool {
        if self.busy() { return false; }
        let table = self.table.clone();
        self.maintenance = Some(self.runtime.spawn(maintain(table, state, self.min_index_rows, queries, self.retention_ms)));
        true
    }

    /// Maintenance or pruning runs in the background.
    pub fn busy(&self) -> bool { self.maintenance.is_some() || self.pruning.is_some() }

    /// Deletes, in the background, the versions superseded for the retention period; their
    /// deletion is otherwise part of maintenance. Returns false while either runs.
    pub fn start_pruning(&mut self) -> bool {
        if self.busy() { return false; }
        let (table, retention) = (self.table.clone(), self.retention_ms);
        self.pruning = Some(self.runtime.spawn(async move { prune(&table, now_ms() - retention, retention).await.map(|(_, due)| due) }));
        true
    }

    /// None: no pruning started. Some(false): still running. Some(true): finished, and
    /// `prune_due_ms` says when the next pruning is due.
    pub fn poll_pruning(&mut self) -> Result<Option<bool>> {
        if !self.pruning.as_ref().is_some_and(|task| task.is_finished()) { return Ok(self.pruning.as_ref().map(|_| false)); }
        let Some(task) = self.pruning.take() else { return Ok(None) };
        self.prune_due_ms = self.runtime.block_on(task).map_err(index_error)?.map_err(index_error)?;
        Ok(Some(true))
    }

    /// None: no maintenance started. Some(None): still running. Some(Some(state)): finished;
    /// the caller persists the new index state. Query probes follow its build.
    pub fn poll_maintenance(&mut self) -> Result<Option<Option<IndexState>>> {
        if !self.maintenance.as_ref().is_some_and(|task| task.is_finished()) {
            return Ok(self.maintenance.as_ref().map(|_| None));
        }
        let Some(task) = self.maintenance.take() else { return Ok(None) };
        let (state, prune_due) = self.runtime.block_on(task).map_err(index_error)?.map_err(index_error)?;
        self.prune_due_ms = prune_due;
        self.follow(&state);
        Ok(Some(Some(state)))
    }
}

async fn maintain(table: Table, mut state: IndexState, min_rows: usize, queries: Vec<Vec<f32>>, retention_ms: i64) -> std::result::Result<(IndexState, Option<i64>), lancedb::Error> {
    let rows = table.count_rows(None).await?;
    let mut rebuilt = false;
    if rows > 0 {
        table.optimize(OptimizeAction::Compact { options: Default::default(), remap_options: None }).await?;
        let index = vector_index_name(&table).await?;
        if rows < min_rows {
            // Small tables are scanned exactly. An index left from a larger table or built by an
            // older version is dropped; queries already bypass it without a recorded build.
            if let Some(name) = &index { table.drop_index(name).await?; }
            state = IndexState::default();
        } else if let Some(reason) = state.rebuild_reason(rows, index.is_some(), min_rows) {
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
        let due = state.check_due(rows, now_ms());
        if let Some(build) = state.build.as_mut() && due && !queries.is_empty() {
            let mut measured = sampled_recall(&table, &queries, build.nprobes).await?;
            if rebuilt {
                // A new index that misses the target probes more partitions rather than being
                // rebuilt again; probing every partition is an exact search.
                while measured.is_some_and(|(recall, _)| recall < RECALL_TARGET) && build.nprobes < build.partitions as usize {
                    build.nprobes = (build.nprobes * 2).min(build.partitions as usize);
                    measured = sampled_recall(&table, &queries, build.nprobes).await?;
                }
            }
            if let Some((recall, samples)) = measured {
                state.check = Some(RecallCheck { recall_at_20: recall, samples, rows, nprobes: build.nprobes, checked_at_ms: now_ms() });
                if !rebuilt && recall < RECALL_TARGET { state.rebuild = Some("recall".into()); }
            }
        }
    }
    let (_, prune_due) = prune(&table, now_ms() - retention_ms, retention_ms).await?;
    Ok((state, prune_due))
}

/// Deletes the versions older than the one that was current at `cutoff_ms` (a Unix time in
/// milliseconds): each was replaced by a newer version no later than the cutoff. Lance's own
/// age-based pruning deletes a version by its creation time instead, which would also delete
/// the version a running query reads when the table was not written for a while before it was
/// replaced. Returns the number of deleted versions and, when older versions remain, when
/// the latest one will have been current for `retention_ms`: all others can then be deleted.
async fn prune(table: &Table, cutoff_ms: i64, retention_ms: i64) -> std::result::Result<(u64, Option<i64>), lancedb::Error> {
    let Some(dataset) = table.dataset() else { return Ok((0, None)) };
    let dataset = dataset.get().await?;
    let versions = dataset.versions().await?;
    let Some(latest) = versions.iter().max_by_key(|version| version.version) else { return Ok((0, None)) };
    let keep = versions.iter().filter(|version| version.timestamp.timestamp_millis() <= cutoff_ms).map(|version| version.version).max().unwrap_or(0);
    let deleted = if versions.iter().any(|version| version.version < keep) {
        let policy = lance::dataset::cleanup::CleanupPolicy { before_version: Some(keep), ..Default::default() };
        dataset.cleanup_with_policy(policy).await?.old_versions
    } else { 0 };
    let remaining = versions.iter().filter(|version| version.version >= keep).count();
    Ok((deleted, (remaining > 1).then(|| latest.timestamp.timestamp_millis() + retention_ms)))
}

/// Recall@RECALL_K of approximate search with `nprobes` against an exact scan, for each of the
/// query vectors. Self-similar chunk vectors would overstate it: a chunk lies inside its own
/// partition, while questions fall between topics. None when nothing could be measured.
async fn sampled_recall(table: &Table, queries: &[Vec<f32>], nprobes: usize) -> std::result::Result<Option<(f64, usize)>, lancedb::Error> {
    let (mut found, mut expected) = (0, 0);
    for vector in queries {
        let neighbours = |exact: bool| {
            let table = table.clone();
            async move {
                let mut query = table.query().nearest_to(vector.as_slice())?.distance_type(DistanceType::Cosine).nprobes(nprobes)
                    .limit(RECALL_K).select(Select::columns(&["id"]));
                if exact { query = query.bypass_vector_index(); }
                column_ids(query.execute().await?.try_collect::<Vec<_>>().await?)
            }
        };
        let exact = neighbours(true).await?;
        let approximate: HashSet<i64> = neighbours(false).await?.into_iter().collect();
        expected += exact.len();
        found += exact.iter().filter(|id| approximate.contains(id)).count();
    }
    Ok((expected > 0).then(|| (found as f64 / expected as f64, queries.len())))
}

/// One row read for `Matrix`: `_rowid`, chunk id, project, kind, tags and vector.
type ScannedRow = (u64, i64, String, String, Vec<String>, Vec<f32>);

/// Reads every row of the table's current version for `Matrix`, in `_rowid` order; only the
/// row count when there are `max_rows` or more. None when a commit replaced the version
/// while it was being read.
async fn read_matrix(table: &Table, max_rows: usize) -> std::result::Result<Option<Matrix>, lancedb::Error> {
    let version = table.version().await?;
    if table.count_rows(None).await? >= max_rows {
        return Ok((table.version().await? == version).then_some(Matrix { version, rows: None }));
    }
    let batches = table.query().with_row_id().select(Select::columns(&["id", "project", "kind", "tags", "vector"]))
        .execute().await?.try_collect::<Vec<_>>().await?;
    if table.version().await? != version { return Ok(None); }
    let mut rows: Vec<ScannedRow> = Vec::new();
    for batch in &batches {
        let column = |name: &str| batch.column_by_name(name).ok_or_else(|| lancedb::Error::Runtime { message: format!("Vector table scan lacks {name}") });
        let missing = |name: &str| lancedb::Error::Runtime { message: format!("Vector table column {name} has an unexpected type") };
        let row_ids = column("_rowid")?.as_any().downcast_ref::<UInt64Array>().ok_or_else(|| missing("_rowid"))?;
        let ids = column("id")?.as_any().downcast_ref::<Int64Array>().ok_or_else(|| missing("id"))?;
        let projects = column("project")?.as_any().downcast_ref::<StringArray>().ok_or_else(|| missing("project"))?;
        let kinds = column("kind")?.as_any().downcast_ref::<StringArray>().ok_or_else(|| missing("kind"))?;
        let tags = column("tags")?.as_any().downcast_ref::<ListArray>().ok_or_else(|| missing("tags"))?;
        let vectors = column("vector")?.as_any().downcast_ref::<FixedSizeListArray>().ok_or_else(|| missing("vector"))?;
        let values = vectors.values().as_any().downcast_ref::<Float32Array>().ok_or_else(|| missing("vector"))?;
        if vectors.value_length() as usize != DIMENSIONS { return Err(missing("vector")); }
        for index in 0..batch.num_rows() {
            // Lance's scan gives a null vector a null distance and leaves it out.
            if vectors.is_null(index) || row_ids.is_null(index) || ids.is_null(index) { continue; }
            let row_tags = if tags.is_null(index) { Vec::new() } else {
                let list = tags.value(index);
                let list = list.as_any().downcast_ref::<StringArray>().ok_or_else(|| missing("tags"))?;
                list.iter().flatten().map(str::to_owned).collect()
            };
            let start = vectors.value_offset(index) as usize;
            rows.push((row_ids.value(index), ids.value(index), projects.value(index).to_owned(), kinds.value(index).to_owned(), row_tags,
                values.values()[start..start + DIMENSIONS].to_vec()));
        }
    }
    rows.sort_by_key(|row| row.0);
    let mut matrix = MatrixRows { values: Vec::with_capacity(rows.len() * DIMENSIONS), ..Default::default() };
    for (row_id, id, project, kind, tags, values) in rows {
        matrix.row_ids.push(row_id);
        matrix.ids.push(id);
        matrix.projects.push(project);
        matrix.kinds.push(kind);
        matrix.tags.push(tags);
        matrix.values.extend_from_slice(&values);
    }
    Ok(Some(Matrix { version, rows: Some(matrix) }))
}

/// Name of the table's vector index, if it has one.
async fn vector_index_name(table: &Table) -> std::result::Result<Option<String>, lancedb::Error> {
    Ok(table.list_indices().await?.into_iter().find(|index| index.columns.iter().any(|column| column == "vector")).map(|index| index.name))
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
    fn rows(ids: std::ops::Range<i64>, clusters: u64) -> Vec<VectorRow> { rows_with(ids, clusters, 0.04) }

    fn centres(clusters: u64) -> Vec<Vec<f32>> {
        let mut state = 7u64;
        (0..clusters).map(|_| normalized(random_vector(&mut state))).collect()
    }

    /// Like `rows`, with `noise` times a uniform vector added to the centre.
    fn rows_with(ids: std::ops::Range<i64>, clusters: u64, noise: f32) -> Vec<VectorRow> {
        let centres = centres(clusters);
        ids.map(|id| {
            let mut state = id as u64 ^ 0x5eed;
            let offset = random_vector(&mut state);
            let vector = match centres.get((splitmix(&mut state) % clusters.max(1)) as usize) {
                Some(centre) => centre.iter().zip(&offset).map(|(centre, offset)| centre + noise * offset).collect(),
                None => offset,
            };
            VectorRow { id, source_id: format!("s{id}"), kind: "document".into(), project: String::new(), tags: Vec::new(), vector: normalized(vector) }
        }).collect()
    }

    /// Query vectors that resemble passages of the corpus: rows that are not in the table.
    fn passage_queries(clusters: u64) -> Vec<Vec<f32>> { rows(1_000_000..1_000_032, clusters).into_iter().map(|row| row.vector).collect() }

    /// Questions lie far from every passage: their nearest passages are only a little closer
    /// than the rest, so the passages' own variation rather than their topic decides them, and
    /// they are spread over many partitions. Random directions have that property.
    fn question_queries() -> Vec<Vec<f32>> {
        let mut state = 99u64;
        (0..32).map(|_| normalized(random_vector(&mut state))).collect()
    }

    fn run(vectors: &mut Vectors, state: IndexState, queries: &[Vec<f32>]) -> IndexState {
        assert!(vectors.start_maintenance(state, queries.to_vec()));
        let start = Instant::now();
        loop {
            if let Some(Some(state)) = vectors.poll_maintenance().unwrap() {
                assert_eq!(vectors.nprobes, state.nprobes(), "queries probe what the build recorded");
                assert_eq!(vectors.exact, state.mode() == "exact");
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

    /// Vectors that build their IVF index from 1024 rows, so tests stay small.
    fn open(dir: &Path) -> Vectors {
        let mut vectors = Vectors::open(dir).unwrap();
        vectors.set_min_index_rows(1024);
        vectors
    }

    fn indexed(vectors: &Vectors) -> bool { vectors.runtime.block_on(vector_index_name(&vectors.table)).unwrap().is_some() }

    fn build(rows: usize, partitions: u32) -> IndexBuild {
        IndexBuild { reason: "growth".into(), rows, partitions, nprobes: nprobes_for(partitions), built_at_ms: 0, duration_ms: 0 }
    }

    fn request(exact: bool) -> RetrieveRequest {
        RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: String::new(), filter: Default::default(), kind: None, limit: 5, keyword: false, exact, context: 0, rerank: None }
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
        assert_eq!((IndexState::default().mode(), recorded.mode()), ("exact", "ivf"));
        assert_eq!(IndexState::default().rebuild_reason(MIN_INDEX_ROWS - 1, false, MIN_INDEX_ROWS), None, "small tables are scanned");
        assert_eq!(IndexState::default().rebuild_reason(8069, true, MIN_INDEX_ROWS), None, "an old index of a small table is not rebuilt");
        assert_eq!(IndexState::default().rebuild_reason(MIN_INDEX_ROWS, false, MIN_INDEX_ROWS).as_deref(), Some("missing"));
        assert_eq!(IndexState::default().rebuild_reason(1024, false, 1024).as_deref(), Some("missing"));
        assert_eq!(IndexState::default().rebuild_reason(5000, true, 1024).as_deref(), Some("unrecorded"));
        assert_eq!(recorded.rebuild_reason(2048 * 4 - 1, true, 1024), None);
        assert_eq!(recorded.rebuild_reason(2048 * 4, true, 1024).as_deref(), Some("growth"));
        assert_eq!(recorded.rebuild_reason(2048, false, 1024).as_deref(), Some("missing"), "a deleted index is rebuilt");
        let flagged = IndexState { rebuild: Some("recall".into()), ..recorded.clone() };
        assert_eq!(flagged.rebuild_reason(2048, true, 1024).as_deref(), Some("recall"));
        // 100 000 rows had 317 partitions; 20 000 rows need 142, so most partitions are sparse.
        let shrunk = IndexState { build: Some(build(100_000, 317)), ..Default::default() };
        assert_eq!(shrunk.rebuild_reason(20_000, true, 1024).as_deref(), Some("shrink"));
        assert_eq!(shrunk.rebuild_reason(30_000, true, 1024), None);
        assert_eq!(shrunk.rebuild_reason(30_000, true, MIN_INDEX_ROWS), None, "below the index threshold again");
    }

    /// Rows for the parity test: written in descending id order, so `_rowid` order differs
    /// from id order; every fifth row repeats one vector, so distances tie; projects, kinds and
    /// tags vary, including a project with a quote and a backslash.
    fn shaped(ids: impl Iterator<Item = i64>, repeated: &[f32]) -> Vec<VectorRow> {
        ids.map(|id| {
            let mut row = rows(id..id + 1, 4).remove(0);
            if id % 5 == 0 { row.vector = repeated.to_vec(); }
            row.project = ["", "alpha", "o'brien\\x"][(id % 3) as usize].into();
            row.kind = if id % 2 == 0 { "document" } else { "experience" }.into();
            row.tags = [vec![], vec!["red".to_owned()], vec!["red".to_owned(), "blue".to_owned()], vec!["blue".to_owned()]][(id % 4) as usize].clone();
            row
        }).collect()
    }

    /// Every exact query of `queries` with each filter and limit, and the similarities of a
    /// set of ids, answered from the in-memory copy and by Lance: they must be identical.
    fn assert_parity(vectors: &mut Vectors, queries: &[Vec<f32>], step: &str) {
        let filters: Vec<(Option<&str>, Option<&str>, Vec<&str>)> = vec![(None, None, vec![]), (Some("alpha"), None, vec![]), (Some("o'brien\\x"), None, vec![]),
            (Some(""), None, vec![]), (None, Some("experience"), vec![]), (None, None, vec!["red"]), (None, None, vec!["red", "blue"]),
            (Some("alpha"), Some("document"), vec!["blue"]), (Some("missing"), None, vec![])];
        let ids: Vec<i64> = (0..700).step_by(7).chain([10_000]).collect();
        for (number, query) in queries.iter().enumerate() {
            for (project, kind, tags) in &filters {
                let mut request = request(true);
                request.filter.project = project.map(str::to_owned);
                request.kind = kind.map(str::to_owned);
                request.filter.tags = tags.iter().map(|tag| (*tag).to_owned()).collect();
                for limit in [1, 3, 7, 50, 1000] {
                    let copied = vectors.search(query, &request, limit).unwrap();
                    assert!(vectors.matrix.as_ref().is_some_and(|matrix| matrix.rows.is_some()), "{step}: the copy answered");
                    let scanned = vectors.scan(query, &request, limit, None).unwrap();
                    assert_eq!(copied, scanned, "{step}: query {number}, {project:?} {kind:?} {tags:?}, limit {limit}");
                }
                let copied = vectors.similarities(query, &request, &ids).unwrap();
                assert_eq!(copied, vectors.scan(query, &request, ids.len(), Some(&ids)).unwrap(), "{step}: similarities of query {number}, {project:?} {kind:?} {tags:?}");
            }
        }
    }

    #[test]
    fn reading_the_copy_again_is_reported_once() {
        let dir = directory();
        let mut vectors = Vectors::open(dir.path()).unwrap();
        vectors.upsert(&rows(0..10, 4)).unwrap();
        let query = rows(3..4, 4).remove(0).vector;
        assert!(!vectors.take_matrix_reloaded());
        vectors.search(&query, &request(true), 3).unwrap();
        assert!(vectors.take_matrix_reloaded(), "the first exact query reads the copy");
        assert!(!vectors.take_matrix_reloaded(), "and is reported once");
        vectors.search(&query, &request(true), 3).unwrap();
        assert!(!vectors.take_matrix_reloaded(), "the same version keeps its copy");
        vectors.upsert(&rows(10..11, 4)).unwrap();
        vectors.search(&query, &request(true), 3).unwrap();
        assert!(vectors.take_matrix_reloaded(), "a new version is read again");
    }

    #[test]
    fn the_in_memory_copy_answers_exact_queries_like_the_lance_scan() {
        let dir = directory();
        let mut vectors = Vectors::open(dir.path()).unwrap();
        let repeated = rows(10_000..10_001, 4).remove(0).vector;
        let mut queries = vec![repeated.clone(), rows(7..8, 4).remove(0).vector];
        queries.extend(question_queries().into_iter().take(3));
        // Six batches, the highest ids first: rows 599, 598, ... get the lowest `_rowid`.
        for first in [500, 400, 300, 200, 100, 0] { vectors.upsert(&shaped((first..first + 100).rev(), &repeated)).unwrap(); }
        let mut reader = Vectors::open_existing(dir.path()).unwrap().unwrap();
        // 120 rows share the repeated vector; Lance keeps the lowest `_rowid` among them.
        let tied: Vec<i64> = vectors.scan(&repeated, &request(true), 3, None).unwrap().into_iter().map(|(id, _)| id).collect();
        assert_eq!(tied, [585, 590, 595], "Lance breaks distance ties by _rowid, not by id");
        assert_parity(&mut vectors, &queries, "written");
        assert_parity(&mut reader, &queries, "reader");

        // Updates move rows to new `_rowid`s; deletions leave holes; every commit is a new
        // version, which the copy follows.
        // The updated rows repeat another vector: a copy that kept the old version would
        // still return the old one.
        let other = queries[1].clone();
        vectors.upsert(&shaped((0..100).rev(), &other)).unwrap();
        assert_parity(&mut vectors, &queries, "updated");
        vectors.delete(&(100..150).collect::<Vec<_>>()).unwrap();
        assert_parity(&mut vectors, &queries, "deleted");
        // A reader keeps its version until it refreshes, and its copy with it.
        assert_parity(&mut reader, &queries, "reader before refresh");
        assert!(reader.search(&repeated, &request(true), 1000).unwrap().iter().any(|(id, _)| (100..150).contains(id)), "the reader still reads its version");
        reader.refresh().unwrap();
        assert_parity(&mut reader, &queries, "reader after refresh");

        // Compaction rewrites the fragments and with them `_rowid`.
        let state = run(&mut vectors, IndexState::default(), &[]);
        assert_eq!(state.mode(), "exact");
        assert_parity(&mut vectors, &queries, "compacted");

        // From the index threshold on the copy is not kept and Lance answers.
        vectors.set_min_index_rows(500);
        vectors.upsert(&shaped(600..601, &repeated)).unwrap();
        let found = vectors.search(&repeated, &request(true), 5).unwrap();
        assert!(vectors.matrix.as_ref().is_some_and(|matrix| matrix.rows.is_none()), "no copy at the threshold");
        assert_eq!(found, vectors.scan(&repeated, &request(true), 5, None).unwrap());
        vectors.set_matrix_enabled(false);
        assert!(vectors.matrix.is_none(), "switching the copy off releases it");
    }

    fn reason(state: &IndexState) -> &str { state.build.as_ref().map_or("", |build| build.reason.as_str()) }

    #[test]
    fn small_tables_are_scanned_exactly_and_get_an_index_at_the_threshold() {
        let dir = directory();
        let mut vectors = Vectors::open(dir.path()).unwrap();
        vectors.set_min_index_rows(2048);
        vectors.upsert(&rows(0..1500, 32)).unwrap();
        // An index built by an older version (or for a larger table) is dropped below the
        // threshold, and queries scan every row: the same results as an exact request.
        vectors.runtime.block_on(vectors.table.create_index(&["vector"], Index::IvfFlat(IvfFlatIndexBuilder::default()
            .distance_type(DistanceType::Cosine).num_partitions(8))).execute()).unwrap();
        let small = run(&mut vectors, IndexState::default(), &passage_queries(32));
        assert_eq!((small.clone(), small.mode()), (IndexState::default(), "exact"));
        assert!(!indexed(&vectors));
        let probe = rows(17..18, 32).remove(0).vector;
        let found = vectors.search(&probe, &request(false), 1500).unwrap();
        assert_eq!(found.len(), 1500, "every row is reached");
        assert_eq!(found, vectors.search(&probe, &request(true), 1500).unwrap());

        // At the threshold maintenance builds the index and checks it with the query vectors.
        vectors.upsert(&rows(1500..2048, 32)).unwrap();
        let large = run(&mut vectors, small, &passage_queries(32));
        let built = large.build.clone().unwrap();
        assert_eq!((large.mode(), built.reason.as_str(), built.rows), ("ivf", "missing", 2048));
        assert!(indexed(&vectors));
        let check = large.check.clone().unwrap();
        assert_eq!((check.samples, check.rows), (32, 2048));
        assert!(vectors.search(&probe, &request(false), 2048).unwrap().len() < 2048, "probes reach part of the rows");

        // Deletions below the threshold drop the index again.
        vectors.delete(&(1000..2048).collect::<Vec<_>>()).unwrap();
        let shrunk = run(&mut vectors, large, &passage_queries(32));
        assert_eq!((shrunk.clone(), shrunk.mode()), (IndexState::default(), "exact"));
        assert!(!indexed(&vectors));
        assert_eq!(vectors.search(&probe, &request(false), 2048).unwrap().len(), 1000);
    }

    #[test]
    fn the_recall_check_measures_question_like_queries() {
        // Loose topics: a passage's nearest passages share its topic, and so its partition,
        // while a question about several topics has neighbours in many partitions.
        let dir = directory();
        let mut vectors = open(dir.path());
        vectors.upsert(&rows_with(0..2048, 32, 0.15)).unwrap();
        let passages = run(&mut vectors, IndexState::default(), &passage_queries(32));
        let build = passages.build.clone().unwrap();
        let check = passages.check.clone().unwrap();
        assert!(check.recall_at_20 >= RECALL_TARGET && check.nprobes == nprobes_for(build.partitions), "{passages:?}");

        // The same corpus checked with questions: the default probes miss the target, so the
        // rebuilt index probes more partitions until it is reached.
        let questions = question_queries();
        let narrow = sampled_recall_now(&vectors, &questions, check.nprobes);
        assert!(narrow < RECALL_TARGET, "questions at {} probes: {narrow}", check.nprobes);
        let flagged = IndexState { rebuild: Some("recall".into()), ..passages };
        let rebuilt = run(&mut vectors, flagged, &questions);
        let (build, check) = (rebuilt.build.clone().unwrap(), rebuilt.check.clone().unwrap());
        assert_eq!((build.reason.as_str(), check.samples), ("recall", 32));
        assert!(check.recall_at_20 >= RECALL_TARGET && check.nprobes > nprobes_for(build.partitions) && check.nprobes == build.nprobes, "{rebuilt:?}");

        // Without query vectors (no model) the index is built but not checked.
        let unchecked = run(&mut vectors, IndexState { rebuild: Some("recall".into()), ..rebuilt }, &[]);
        assert!(unchecked.build.is_some() && unchecked.check.is_none(), "{unchecked:?}");
    }

    fn sampled_recall_now(vectors: &Vectors, queries: &[Vec<f32>], nprobes: usize) -> f64 {
        vectors.runtime.block_on(sampled_recall(&vectors.table, queries, nprobes)).unwrap().unwrap().0
    }

    #[test]
    fn index_is_retrained_when_the_table_grows_fourfold() {
        let dir = directory();
        let mut vectors = open(dir.path());
        let queries = passage_queries(32);
        vectors.upsert(&rows(0..1024, 32)).unwrap();
        let first = run(&mut vectors, IndexState::default(), &queries);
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
        let grown = run(&mut vectors, first.clone(), &queries);
        let (before, after) = (first.build.as_ref().unwrap(), grown.build.as_ref().unwrap());
        assert_eq!((after.reason.as_str(), after.rows, after.built_at_ms), ("missing", 1024, before.built_at_ms), "not rebuilt");
        assert!(after.partitions >= before.partitions && after.nprobes >= nprobes_for(after.partitions), "{after:?}");
        let check = grown.check.clone().unwrap();
        assert_eq!(check.rows, 3072);
        assert!(check.recall_at_20 >= RECALL_TARGET, "{check:?}");
        assert_eq!(grown.rebuild, None);

        vectors.upsert(&rows(3072..4096, 32)).unwrap();
        let retrained = run(&mut vectors, grown.clone(), &queries);
        let built = retrained.build.clone().unwrap();
        assert_eq!((built.reason.as_str(), built.rows), ("growth", 4096));
        assert!((48..=64).contains(&built.partitions), "{built:?}");
        assert!(built.nprobes >= 16 && built.built_at_ms >= first.build.unwrap().built_at_ms);
        assert!(retrained.check.as_ref().unwrap().recall_at_20 >= RECALL_TARGET);

        // Nothing changed: no rebuild and no new check.
        assert_eq!(run(&mut vectors, retrained.clone(), &queries), retrained);
        let probe = rows(17..18, 32).remove(0).vector;
        assert_eq!(vectors.search(&probe, &request(false), 1).unwrap()[0].0, 17);
        // The probes cover a fraction of the partitions, so a query reads a fraction of the rows.
        let reached = vectors.search(&probe, &request(false), 4096).unwrap().len();
        assert!(reached < 4096 / 2, "{reached} rows reached with {} of {} partitions", built.nprobes, built.partitions);
    }

    #[test]
    fn low_recall_flags_a_rebuild_that_probes_more_partitions() {
        let dir = directory();
        let mut vectors = open(dir.path());
        let queries = passage_queries(0);
        vectors.upsert(&rows(0..2048, 0)).unwrap();
        let first = run(&mut vectors, IndexState::default(), &queries);
        assert_eq!(reason(&first), "missing");
        assert!(first.check.as_ref().unwrap().recall_at_20 >= RECALL_TARGET, "{first:?}");

        // The same index probed far too narrowly: the periodic check measures the loss and
        // flags the index; maintenance itself does not lower or raise the probes.
        let mut narrow = first.clone();
        narrow.build.as_mut().unwrap().nprobes = 1;
        narrow.check = None;
        let checked = run(&mut vectors, narrow.clone(), &queries);
        assert_eq!(checked.build, narrow.build, "not rebuilt");
        let check = checked.check.clone().unwrap();
        assert!(check.recall_at_20 < RECALL_TARGET && check.nprobes == 1, "{check:?}");
        assert_eq!(checked.rebuild.as_deref(), Some("recall"));

        // The next run rebuilds and probes enough partitions to reach the target again.
        let rebuilt = run(&mut vectors, checked, &queries);
        assert_eq!((reason(&rebuilt), rebuilt.rebuild.as_deref()), ("recall", None));
        let build = rebuilt.build.unwrap();
        let check = rebuilt.check.unwrap();
        assert!(check.recall_at_20 >= RECALL_TARGET && check.nprobes == build.nprobes && build.nprobes >= nprobes_for(build.partitions), "{check:?}");
    }

    #[test]
    fn an_index_built_without_records_is_rebuilt_once() {
        let dir = directory();
        let mut vectors = open(dir.path());
        vectors.upsert(&rows(0..1100, 16)).unwrap();
        vectors.runtime.block_on(vectors.table.create_index(&["vector"], Index::IvfFlat(IvfFlatIndexBuilder::default()
            .distance_type(DistanceType::Cosine).num_partitions(8))).execute()).unwrap();
        let first = run(&mut vectors, IndexState::default(), &passage_queries(16));
        assert_eq!(reason(&first), "unrecorded");
        let partitions = first.build.as_ref().unwrap().partitions;
        assert!((24..=34).contains(&partitions), "{first:?}");
        assert_eq!(run(&mut vectors, first.clone(), &passage_queries(16)).build, first.build);
    }

    /// Versions on disk with their commit times (Unix ms), oldest first.
    fn versions(vectors: &Vectors) -> Vec<(u64, i64)> {
        let mut versions: Vec<(u64, i64)> = vectors.runtime.block_on(async { vectors.table.dataset().unwrap().get().await.unwrap().versions().await.unwrap() })
            .into_iter().map(|version| (version.version, version.timestamp.timestamp_millis())).collect();
        versions.sort_unstable();
        versions
    }

    fn files(dir: &Path, part: &str) -> usize { std::fs::read_dir(dir.join("chunks.lance").join(part)).map_or(0, Iterator::count) }

    #[test]
    fn superseded_versions_are_deleted_after_the_retention_and_running_reads_keep_theirs() {
        let dir = directory();
        let mut vectors = open(dir.path());
        for first in (0..400).step_by(100) { vectors.upsert(&rows(first..first + 100, 8)).unwrap(); }
        // A read that started on the current version, like a query still running.
        let reader = vectors.runtime.block_on(vectors.table.dataset().unwrap().get()).unwrap();
        let held = reader.version().version;
        std::thread::sleep(Duration::from_millis(20));
        let cutoff = now_ms();
        std::thread::sleep(Duration::from_millis(20));
        vectors.upsert(&rows(400..500, 8)).unwrap();
        vectors.delete(&[0, 1]).unwrap();
        let before = versions(&vectors);
        let (latest, latest_ms) = *before.last().unwrap();
        assert!(held > 1 && latest > held + 1, "{before:?}");

        // The versions replaced before the cutoff are deleted. The version that was current at
        // the cutoff stays with its files, and the read finishes on it.
        let (deleted, due) = vectors.runtime.block_on(prune(&vectors.table, cutoff, 60_000)).unwrap();
        assert_eq!(deleted, held - 1);
        assert_eq!(versions(&vectors).into_iter().map(|(version, _)| version).collect::<Vec<_>>(), (held..=latest).collect::<Vec<_>>());
        assert_eq!(due, Some(latest_ms + 60_000), "the rest can go once the latest version has been current for the retention");
        let scanned: usize = vectors.runtime.block_on(async { reader.scan().try_into_stream().await.unwrap().try_collect::<Vec<_>>().await.unwrap() })
            .iter().map(RecordBatch::num_rows).sum();
        assert_eq!(scanned, 400);

        // Once the latest version is older than the retention it is the only one left, and only
        // its files remain.
        std::thread::sleep(Duration::from_millis(20));
        let (deleted, due) = vectors.runtime.block_on(prune(&vectors.table, now_ms(), 60_000)).unwrap();
        assert_eq!((deleted, due), (latest - held, None));
        assert_eq!(versions(&vectors), vec![(latest, latest_ms)]);
        let manifests = std::fs::read_dir(dir.path().join("chunks.lance/_versions")).unwrap()
            .filter(|entry| entry.as_ref().unwrap().path().extension().is_some_and(|extension| extension == "manifest")).count();
        assert_eq!(manifests, 1);
        let dataset = vectors.runtime.block_on(vectors.table.dataset().unwrap().get()).unwrap();
        let referenced: usize = dataset.get_fragments().iter().map(|fragment| fragment.metadata().files.len()).sum();
        assert_eq!(files(dir.path(), "data"), referenced);
        assert_eq!(vectors.runtime.block_on(prune(&vectors.table, now_ms(), 60_000)).unwrap(), (0, None));
        let probe = rows(7..8, 8).remove(0).vector;
        assert_eq!(vectors.search(&probe, &request(true), 1000).unwrap().len(), 498);
    }

    #[test]
    fn maintenance_compacts_upserts_and_the_versions_it_leaves_are_pruned_later() {
        let dir = directory();
        let mut vectors = open(dir.path());
        vectors.set_version_retention_ms(60_000);
        for first in (0..600).step_by(50) { vectors.upsert(&rows(first..first + 50, 8)).unwrap(); }
        vectors.upsert(&rows(0..100, 8)).unwrap();
        let fragments = |vectors: &Vectors| vectors.runtime.block_on(vectors.table.dataset().unwrap().get()).unwrap().get_fragments().len();
        // Twelve appended fragments; replacing rows 0..100 deletes the first two whole and
        // appends one more.
        assert_eq!(fragments(&vectors), 11);
        run(&mut vectors, IndexState::default(), &[]);
        assert!(fragments(&vectors) <= 2, "{} fragments", fragments(&vectors));
        // Every version is younger than the retention: nothing is deleted yet, and the next
        // pruning is due when the latest version has been current for the retention.
        let left = versions(&vectors);
        assert_eq!(left.first().map(|(version, _)| *version), Some(1));
        assert_eq!(vectors.prune_due_ms, Some(left.last().unwrap().1 + 60_000));

        vectors.set_version_retention_ms(0);
        std::thread::sleep(Duration::from_millis(5));
        assert!(vectors.start_pruning());
        assert!(!vectors.start_maintenance(IndexState::default(), Vec::new()), "one background task at a time");
        let start = Instant::now();
        while vectors.poll_pruning().unwrap() != Some(true) {
            assert!(start.elapsed() < Duration::from_secs(60), "pruning did not finish");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!((versions(&vectors), vectors.prune_due_ms), (vec![*left.last().unwrap()], None));
        assert_eq!(vectors.poll_pruning().unwrap(), None);
        let probe = rows(7..8, 8).remove(0).vector;
        assert_eq!(vectors.search(&probe, &request(true), 1000).unwrap().len(), 600);
    }
}
