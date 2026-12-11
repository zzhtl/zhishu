use std::{collections::HashSet, path::Path, sync::Arc};
use arrow_array::{Array, FixedSizeListArray, Float32Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray, builder::{ListBuilder, StringBuilder}, types::Float32Type};
use arrow_schema::{DataType, Field, Schema};
use futures_util::TryStreamExt;
use lancedb::{DistanceType, Table, index::{Index, scalar::{BTreeIndexBuilder, BitmapIndexBuilder, LabelListIndexBuilder}, vector::IvfFlatIndexBuilder}, query::{ExecutableQuery, QueryBase, Select}, table::OptimizeAction};
use crate::{error::{Error, Result}, model::DIMENSIONS};
use super::types::RetrieveRequest;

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
    maintenance: Option<tokio::task::JoinHandle<std::result::Result<(), lancedb::Error>>>,
    pub created: bool,
    indexed_columns: HashSet<String>,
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
        Ok(Self { runtime, table, maintenance: None, created, indexed_columns })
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
                .nprobes(32).limit(limit).select(Select::columns(&["id", "_distance"]));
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

    pub fn start_maintenance(&mut self) -> bool {
        if self.maintenance.is_some() { return false; }
        let table = self.table.clone();
        self.maintenance = Some(self.runtime.spawn(async move {
            let count = table.count_rows(None).await?;
            if count > 0 {
                table.optimize(OptimizeAction::Compact { options: Default::default(), remap_options: None }).await?;
                let indexes = table.list_indices().await?;
                if count >= 1024 && !indexes.iter().any(|index| index.columns.iter().any(|column| column == "vector")) {
                    let partitions = ((count as f64).sqrt().ceil() as u32).clamp(16, 1024);
                    table.create_index(&["vector"], Index::IvfFlat(IvfFlatIndexBuilder::default()
                        .distance_type(DistanceType::Cosine).num_partitions(partitions).sample_rate(64))).execute().await?;
                }
                table.optimize(OptimizeAction::Index(Default::default())).await?;
            }
            table.optimize(OptimizeAction::Prune { older_than: None, delete_unverified: None, error_if_tagged_old_versions: None }).await?;
            Ok(())
        }));
        true
    }

    pub fn poll_maintenance(&mut self) -> Result<Option<bool>> {
        if !self.maintenance.as_ref().is_some_and(|task| task.is_finished()) {
            return Ok(self.maintenance.as_ref().map(|_| false));
        }
        if let Some(task) = self.maintenance.take() { self.runtime.block_on(task).map_err(index_error)?.map_err(index_error)?; }
        Ok(Some(true))
    }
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
