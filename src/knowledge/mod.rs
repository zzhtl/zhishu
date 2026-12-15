pub mod db;
pub mod dedup;
pub mod ingest;
pub mod types;
mod vectors;

use std::{collections::{HashMap, HashSet}, sync::{Arc, Mutex, PoisonError, RwLock, RwLockWriteGuard, atomic::{AtomicU64, Ordering}, mpsc}, time::{Duration, Instant}};
use rusqlite::{OptionalExtension, params};
use crate::{embedding::Embedder, error::{Error, Result}, model::{Experience, now_ms}, paths::Paths, store::Store};
use db::KnowledgeDb;
use types::*;
use vectors::{IndexState, MIN_INDEX_ROWS, RECALL_SAMPLES, VectorRow, Vectors};

pub struct Knowledge {
    pub db: KnowledgeDb,
    paths: Paths,
    vectors: Option<Vectors>,
    parser: Option<(String, mpsc::Receiver<Result<ingest::ParsedDocument>>)>,
    next_background: Instant,
    index_dirty: usize,
    maintenance_dirty: usize,
    last_maintenance_ms: i64,
    /// When the vector table was last written (Unix ms); 0 after opening, so dirty chunks left
    /// by an earlier process are maintained at the first idle moment.
    last_index_write_ms: i64,
    /// When the first dirty chunk the next maintenance run takes in was written (Unix ms).
    dirty_since_ms: Option<i64>,
    /// MAINTENANCE_QUIET_MS and MAINTENANCE_MAX_DELAY_MS outside tests.
    maintenance_quiet_ms: i64,
    maintenance_max_delay_ms: i64,
    background_active: bool,
    /// Index maintenance failed and waits for its next retry; dirty chunks alone are then
    /// not background work, so an idle daemon may exit.
    maintenance_backoff: bool,
    pub background_error: Option<String>,
    last_retrieve: RetrieveStats,
    gate: Gate,
    /// Shortest exact run of query symbols that puts a passage on the phrase list; 0 disables it.
    phrase_min: usize,
    /// Embeddings wait for the next prefix policy but the last background step ran without
    /// the model; the rebuild then does not keep the daemon busy.
    vector_waiting: bool,
    /// Rows from which the vectors get an IVF index; MIN_INDEX_ROWS outside tests.
    min_index_rows: usize,
    /// Maintenance of an IVF-sized table waits one tick for the model, which embeds the
    /// query-like vectors of its recall self-check.
    recall_waiting: bool,
    /// When superseded vector-table versions are next deleted outside maintenance (Unix ms):
    /// once after opening, then when the versions left by the last run have aged.
    prune_at_ms: Option<i64>,
    version_retention_ms: i64,
    /// Exact vector queries may use the in-memory copy of the table (`Vectors::set_matrix_enabled`).
    vector_matrix: bool,
    visibility: Arc<Visibility>,
    /// Read side only: the writer generation its vector-table handle has caught up with.
    /// None on the writer.
    read_generation: Option<u64>,
    /// Read side only: why the vector table could not be opened or refreshed. With neither a
    /// handle nor an error the table does not exist yet and vector search finds nothing, as
    /// on the writer, which would create it empty.
    vector_error: Option<String>,
}

/// What the read side of a daemon shares with its writer.
///
/// A request on the read side reads SQLite in one read transaction and the vector table at
/// the version that was latest when that transaction began; both are committed states. The
/// writer counts its vector-table changes in `generation`, and the read side moves its own
/// table handle to the latest version when the count has changed since its last request.
/// The writer commits new vectors (and counts them) before the SQLite rows that make their
/// chunks visible, so a snapshot never shows a chunk whose vector is missing. Changes to the
/// vectors of chunks that a snapshot may still see (re-embedding, and deleting the vectors of
/// removed chunks) happen under `gate`, which the read side holds only while it starts a
/// snapshot: its SQLite snapshot and vector version then both fall before or both after
/// such a change.
#[derive(Default)]
pub struct Visibility {
    gate: RwLock<()>,
    generation: AtomicU64,
    status: Mutex<BackgroundStatus>,
}

/// In-memory state of the writer's background work that `index_status` reports.
#[derive(Clone, Default)]
struct BackgroundStatus { error: Option<String>, vector_waiting: bool }

impl Visibility {
    fn advance(&self) { self.generation.fetch_add(1, Ordering::SeqCst); }
    fn exclusive(&self) -> RwLockWriteGuard<'_, ()> { self.gate.write().unwrap_or_else(PoisonError::into_inner) }
}

/// Admission rules of `retrieve`. Every value is reproduced from the calibration split of
/// assets/retrieve-fixtures.json by `examples/evaluate_retrieve --calibrate`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gate {
    /// Minimum IDF-weighted share of the query's content units that a full-text candidate
    /// needs when it has neither semantic support nor every hard identifier of the query.
    pub coverage: f64,
    /// Semantic thresholds of document passages, indexed by [Latin query][Latin passage].
    pub document: [[f64; 2]; 2],
    /// Semantic thresholds of experience passages, indexed like `document`.
    pub experience: [[f64; 2]; 2],
}

/// Each value lies just above the highest value any calibration negative reaches; a cell
/// without calibration positives takes the stricter value of its script pair (see
/// docs/architecture.md, ADR-005).
pub const GATE: Gate = Gate { coverage: 0.63,
    document: [[0.890, 0.808], [0.777, 0.863]],
    experience: [[0.898, 0.808], [0.784, 0.863]] };

impl Gate {
    /// Semantic threshold of a passage kind for a query and passage script. Similarities
    /// across scripts run lower for related and unrelated text alike, so every pair of
    /// scripts has its own threshold.
    pub fn similarity(&self, kind: &str, latin_query: bool, latin_passage: bool) -> f64 {
        let table = if kind == "experience" { self.experience } else { self.document };
        table[usize::from(latin_query)][usize::from(latin_passage)]
    }

    fn lowest(&self, latin_query: bool) -> f64 {
        let row = usize::from(latin_query);
        self.document[row].into_iter().chain(self.experience[row]).fold(f64::INFINITY, f64::min)
    }
}

/// Thresholds of `Retrieval::match_quality`: a retrieval is a strong match when any passage
/// it assembled reaches either value, and a weak one otherwise. The values come from the
/// calibration split of a labelled set of real field questions (including questions with no
/// answer in the knowledge base), which is not in the repository: weak flags at most 2% of the
/// answerable questions there and as many unanswerable ones as possible. One value each serves
/// every query and passage script, because no script cell had enough questions to tune it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quality {
    /// Cosine similarity of the passage closest in meaning.
    pub similarity: f64,
    /// IDF-weighted share of the query's content units in the best-covered full-text passage.
    pub coverage: f64,
}

pub const QUALITY: Quality = Quality { similarity: 0.908, coverage: 0.42 };

/// Shortest run of consecutive query symbols (Han characters or words, see
/// `lexical::Phrase`) that a passage must contain word for word to join the phrase list of
/// default retrieval.
pub const PHRASE_MIN: usize = 6;

impl Quality {
    /// The quality of hits whose best passages reach `similarity` and `coverage`; `None` is a
    /// signal no passage had (no vector, or no full-text match).
    pub fn judge(&self, similarity: Option<f64>, coverage: Option<f64>) -> MatchQuality {
        if similarity.is_some_and(|value| value >= self.similarity) || coverage.is_some_and(|value| value >= self.coverage) { MatchQuality::Strong } else { MatchQuality::Weak }
    }
}

/// The larger of two optional signals; a missing one does not count.
/// Ids of the passages that contain at least `min` consecutive symbols of `phrase`, the
/// longest stretch first, then by fused score and id.
fn phrase_list<'a>(phrase: &crate::lexical::Phrase, min: usize, candidates: impl Iterator<Item = (i64, f64, &'a str)>) -> Vec<i64> {
    let mut listed: Vec<(usize, f64, i64)> = candidates.filter_map(|(id, score, text)| {
        let run = phrase.longest(text);
        (run >= min).then_some((run, score, id))
    }).collect();
    listed.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)).then_with(|| a.2.cmp(&b.2)));
    listed.into_iter().map(|(_, _, id)| id).collect()
}

fn higher(a: Option<f64>, b: Option<f64>) -> Option<f64> {
    match (a, b) { (Some(a), Some(b)) => Some(a.max(b)), (a, b) => a.or(b) }
}

/// One candidate passage of a query before any gate or fusion, for calibration.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct CandidateSignal {
    pub chunk_id: i64,
    pub source_id: String,
    pub kind: String,
    pub section: Option<String>,
    pub start: usize,
    pub text: String,
    /// Position in the BM25 order and IDF-weighted unit coverage; None if not a full-text candidate.
    pub lexical: Option<(usize, f64)>,
    /// A full-text candidate containing every hard identifier of the query.
    pub anchored: bool,
    pub similarity: Option<f64>,
}

/// Metadata key of the persisted vector index state (build parameters and recall check).
const VECTOR_INDEX_KEY: &str = "knowledge_vector_index";

/// First retry delay after a failed index maintenance; doubles per failure up to the maximum.
pub const MAINTENANCE_RETRY_MS: i64 = 60_000;
pub const MAINTENANCE_RETRY_MAX_MS: i64 = 3_600_000;

/// Index maintenance compacts the vector table, which rewrites every row of a table below the
/// compaction target. Dirty chunks therefore wait until the table has had no writes for this
/// long, so that a stream of small writes (an import, an agent adding experiences) costs one
/// rewrite instead of one per write…
pub const MAINTENANCE_QUIET_MS: i64 = 60_000;
/// …but no longer than this after the first of them was written, so that a steady trickle of
/// writes cannot postpone maintenance forever…
pub const MAINTENANCE_MAX_DELAY_MS: i64 = 600_000;
/// …and not at all once this many chunks are dirty.
pub const MAINTENANCE_DIRTY_CHUNKS: usize = 1024;

/// Work done by one retrieval: vector-index rounds and SQLite chunk lookups.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RetrieveStats {
    pub vector_rounds: usize,
    pub chunk_queries: usize,
}

/// Chunks one retrieval has loaded (published ones, with text and embedding) and every id it
/// requested, published or not.
#[derive(Default)]
struct Loaded { chunks: HashMap<i64, (db::Chunk, bool)>, requested: HashSet<i64> }

impl Knowledge {
    pub fn open(paths: &Paths) -> Result<Self> {
        let db = KnowledgeDb::open(paths)?;
        let index_dirty = db.connection.query_row("SELECT CAST(value AS INTEGER) FROM metadata WHERE key='knowledge_index_dirty'", [], |row| db::unsigned(row, 0)).optional()?.unwrap_or(0) as usize;
        let last_maintenance_ms = db.connection.query_row("SELECT CAST(value AS INTEGER) FROM metadata WHERE key='knowledge_index_maintained_at'", [], |row| row.get(0)).optional()?.unwrap_or_else(now_ms);
        // A vector table from before index parameters were recorded: maintenance records (and,
        // when it is large enough, rebuilds) its index once; until then the work is pending.
        let recorded: bool = db.connection.query_row("SELECT EXISTS(SELECT 1 FROM metadata WHERE key=?1)", [VECTOR_INDEX_KEY], |row| row.get(0))?;
        if !recorded && paths.root.join("vectors").exists() {
            db.connection.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_maintenance','queued') ON CONFLICT(key) DO UPDATE SET value='queued' WHERE value NOT IN ('running','failed')", [])?;
        }
        Ok(Self { index_dirty, last_maintenance_ms, background_active: true, dirty_since_ms: (index_dirty > 0).then(now_ms),
            prune_at_ms: paths.root.join("vectors").exists().then(now_ms), ..Self::assemble(db, paths, Arc::default(), None) })
    }

    /// The read side of a daemon whose writer has opened the same data directory and shares
    /// `visibility`. It answers queries only; see `Visibility` for what a request reads.
    pub fn open_reader(paths: &Paths, visibility: Arc<Visibility>) -> Result<Self> {
        Ok(Self::assemble(KnowledgeDb::open_reader(paths)?, paths, visibility, Some(u64::MAX)))
    }

    fn assemble(db: KnowledgeDb, paths: &Paths, visibility: Arc<Visibility>, read_generation: Option<u64>) -> Self {
        Self { db, paths: paths.clone(), vectors: None, parser: None, next_background: Instant::now(), index_dirty: 0, maintenance_dirty: 0, last_maintenance_ms: now_ms(),
            last_index_write_ms: 0, dirty_since_ms: None, maintenance_quiet_ms: MAINTENANCE_QUIET_MS, maintenance_max_delay_ms: MAINTENANCE_MAX_DELAY_MS,
            background_active: false, maintenance_backoff: false, background_error: None, last_retrieve: RetrieveStats::default(), gate: GATE, phrase_min: PHRASE_MIN, vector_waiting: false,
            min_index_rows: MIN_INDEX_ROWS, recall_waiting: false, prune_at_ms: None, version_retention_ms: vectors::VERSION_RETENTION_MS, vector_matrix: true,
            visibility, read_generation, vector_error: None }
    }

    /// What a read side opened with `open_reader` shares with this writer.
    pub fn visibility(&self) -> Arc<Visibility> { self.visibility.clone() }

    /// Read side: starts the snapshot of one request, a SQLite read transaction and the
    /// vector-table version that was latest when it began (see `Visibility`); a no-op on the
    /// writer. Every `begin_read` must be followed by `end_read`.
    pub fn begin_read(&mut self) -> Result<()> {
        let Some(seen) = self.read_generation else { return Ok(()); };
        let visibility = self.visibility.clone();
        let _gate = visibility.gate.read().unwrap_or_else(PoisonError::into_inner);
        self.db.connection.execute_batch("BEGIN")?;
        // The first read fixes the SQLite snapshot; the vector version is taken after it.
        let state = match self.index_state() {
            Ok(state) => state,
            Err(error) => { let _ = self.db.connection.execute_batch("ROLLBACK"); return Err(error); }
        };
        let generation = visibility.generation.load(Ordering::SeqCst);
        if generation != seen {
            let refreshed = match self.vectors.as_mut() {
                Some(vectors) => vectors.refresh(),
                None => Vectors::open_existing(&self.paths.root.join("vectors")).map(|opened| self.vectors = opened.map(|mut vectors| {
                    vectors.set_matrix_enabled(self.vector_matrix);
                    vectors
                })),
            };
            match refreshed {
                Ok(()) => { self.vector_error = None; self.read_generation = Some(generation); }
                // Retried at the next request; until then vector search reports itself unavailable.
                Err(error) => { self.vectors = None; self.vector_error = Some(error.to_string()); }
            }
        }
        if let Some(vectors) = self.vectors.as_mut() { vectors.follow(&state); }
        Ok(())
    }

    /// Whether the vector table's in-memory copy was read again since the last call (see
    /// `Vectors::take_matrix_reloaded`).
    pub fn take_matrix_reloaded(&mut self) -> bool { self.vectors.as_mut().is_some_and(Vectors::take_matrix_reloaded) }

    /// Read side: ends the snapshot `begin_read` started.
    pub fn end_read(&mut self) {
        if self.read_generation.is_some() && !self.db.connection.is_autocommit() { let _ = self.db.connection.execute_batch("COMMIT"); }
    }

    /// The `limit` nearest passages; none while a read side has no vector table to read.
    fn vector_search(&mut self, vector: &[f32], request: &RetrieveRequest, limit: usize) -> Result<Vec<(i64, f64)>> {
        if self.vector_table_missing() { return Ok(Vec::new()); }
        self.vectors()?.search(vector, request, limit)
    }

    fn vector_similarities(&mut self, vector: &[f32], request: &RetrieveRequest, ids: &[i64]) -> Result<Vec<(i64, f64)>> {
        if self.vector_table_missing() { return Ok(Vec::new()); }
        self.vectors()?.similarities(vector, request, ids)
    }

    fn vector_table_missing(&self) -> bool { self.read_generation.is_some() && self.vectors.is_none() && self.vector_error.is_none() }

    /// Publishes the writer's background state for `index_status` on the read side.
    fn publish_status(&self) {
        *self.visibility.status.lock().unwrap_or_else(PoisonError::into_inner) = BackgroundStatus { error: self.background_error.clone(), vector_waiting: self.vector_waiting };
    }

    fn vectors(&mut self) -> Result<&mut Vectors> {
        if self.read_generation.is_some() {
            let error = self.vector_error.clone().unwrap_or_else(|| "Vector index is not open".into());
            return self.vectors.as_mut().ok_or(Error::Unavailable(error));
        }
        if self.vectors.is_none() {
            let mut vectors = Vectors::open(&self.paths.root.join("vectors"))?;
            if vectors.created {
                self.visibility.advance();
                self.db.connection.execute("UPDATE kb_chunks SET indexed=0 WHERE version_id IN (SELECT id FROM kb_versions WHERE state='ready')", [])?;
                self.save_index_state(&IndexState::default())?;
            }
            vectors.follow(&self.index_state()?);
            vectors.set_min_index_rows(self.min_index_rows);
            vectors.set_version_retention_ms(self.version_retention_ms);
            vectors.set_matrix_enabled(self.vector_matrix);
            self.vectors = Some(vectors);
        }
        self.vectors.as_mut().ok_or_else(|| Error::Internal("Vector index was not initialized".into()))
    }

    fn index_state(&self) -> Result<IndexState> {
        let value: Option<String> = self.db.connection.query_row("SELECT value FROM metadata WHERE key=?1", [VECTOR_INDEX_KEY], |row| row.get(0)).optional()?;
        Ok(value.map(|value| serde_json::from_str(&value)).transpose()?.unwrap_or_default())
    }

    fn save_index_state(&self, state: &IndexState) -> Result<()> {
        self.db.connection.execute("INSERT INTO metadata(key,value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![VECTOR_INDEX_KEY, serde_json::to_string(state)?])?;
        Ok(())
    }

    /// Counters from the most recent `retrieve`, for diagnostics and regression tests.
    pub fn last_retrieve_stats(&self) -> RetrieveStats { self.last_retrieve }

    /// Rows from which the vectors get an IVF index instead of exact scans; tests lower it.
    #[doc(hidden)]
    pub fn set_min_index_rows(&mut self, rows: usize) {
        self.min_index_rows = rows.max(1);
        if let Some(vectors) = self.vectors.as_mut() { vectors.set_min_index_rows(self.min_index_rows); }
    }

    /// Whether exact vector queries may use the in-memory copy of the table; on by default.
    /// Parity checks turn it off to compare with Lance's exact scan.
    #[doc(hidden)]
    pub fn set_vector_matrix(&mut self, enabled: bool) {
        self.vector_matrix = enabled;
        if let Some(vectors) = self.vectors.as_mut() { vectors.set_matrix_enabled(enabled); }
    }

    /// How long superseded vector-table versions are kept; tests shorten it.
    #[doc(hidden)]
    pub fn set_version_retention_ms(&mut self, retention_ms: i64) {
        self.version_retention_ms = retention_ms.max(0);
        if let Some(vectors) = self.vectors.as_mut() { vectors.set_version_retention_ms(self.version_retention_ms); }
    }

    /// How long dirty chunks wait for a quiet vector table, and at most; tests shorten both.
    #[doc(hidden)]
    pub fn set_maintenance_delays(&mut self, quiet_ms: i64, max_delay_ms: i64) {
        self.maintenance_quiet_ms = quiet_ms.max(0);
        self.maintenance_max_delay_ms = max_delay_ms.max(0);
    }

    /// Replaces the admission rules; only calibration runs use other rules than `GATE`.
    #[doc(hidden)]
    pub fn set_gate(&mut self, gate: Gate) { self.gate = gate; }

    /// Replaces PHRASE_MIN, for evaluations; 0 turns the phrase list off.
    #[doc(hidden)]
    pub fn set_phrase_min(&mut self, symbols: usize) { self.phrase_min = symbols; }

    /// Every full-text candidate and the `limit` nearest passages of a query with their raw
    /// signals, before thresholds, the coverage gate and fusion. Passages whose source lacks
    /// a hard identifier of the query are left out, as retrieve leaves them out.
    #[doc(hidden)]
    pub fn candidate_signals(&mut self, request: &RetrieveRequest, vector: &[f32], limit: usize) -> Result<Vec<CandidateSignal>> {
        request.validate()?;
        let lexical = self.db.lexical(request, 100)?;
        let mut similarities: HashMap<i64, f64> = self.vector_search(vector, request, limit)?.into_iter().collect();
        let missing: Vec<i64> = lexical.iter().map(|candidate| candidate.id).filter(|id| !similarities.contains_key(id)).collect();
        similarities.extend(self.vector_similarities(vector, request, &missing)?);
        let mut ids: Vec<i64> = similarities.keys().copied().collect();
        ids.extend(lexical.iter().map(|candidate| candidate.id));
        ids.sort_unstable(); ids.dedup();
        let mut chunks = self.db.chunks(&ids, true)?;
        let anchors = crate::store::identifier_anchors(&request.query);
        let mut signals = Vec::new();
        for id in ids {
            let Some((chunk, true)) = chunks.remove(&id) else { continue; };
            if !request.filter.tags.iter().all(|tag| chunk.tags.contains(tag)) { continue; }
            // Passages that retrieve drops for a missing hard identifier never reach the gate.
            let text = format!("{}\n{}", chunk.title, chunk.text).to_ascii_lowercase();
            if !anchors.iter().all(|anchor| text.contains(anchor.as_str())) && !self.db.version_contains(&chunk.version, &anchors)? { continue; }
            signals.push(CandidateSignal { chunk_id: id, source_id: chunk.source_id, kind: chunk.kind, section: chunk.location.section, start: chunk.location.start,
                text: chunk.text, lexical: lexical.iter().position(|candidate| candidate.id == id).map(|position| (position, lexical[position].coverage)),
                anchored: lexical.iter().any(|candidate| candidate.id == id && candidate.anchored),
                similarity: similarities.get(&id).copied() });
        }
        Ok(signals)
    }

    /// Full-text and vector candidates fused by RRF. If the vector index cannot be opened or
    /// queried, the full-text results are returned and the response is marked degraded.
    pub fn retrieve(&mut self, request: &RetrieveRequest, vector: Option<&[f32]>) -> Result<Retrieval> {
        self.retrieve_with(request, vector, false)
    }

    /// Like `retrieve`; `truncated` says the vector covers only the beginning of the query.
    /// The rest of such a query is judged by full-text search alone, so its candidates skip
    /// the coverage requirement, which was calibrated on questions within the model window.
    pub fn retrieve_with(&mut self, request: &RetrieveRequest, vector: Option<&[f32]>, truncated: bool) -> Result<Retrieval> {
        request.validate()?;
        let start = Instant::now();
        self.last_retrieve = RetrieveStats::default();
        let lexical = self.db.lexical(request, 100)?;
        let mut degraded = None;
        let mut semantic = Vec::new();
        // Chunks loaded so far, with their text and embedding; ids that were requested but are
        // not published are remembered so that they are not requested again.
        let mut loaded = Loaded::default();
        if let Some(vector) = vector {
            match self.semantic(request, vector, &lexical.iter().map(|candidate| candidate.id).collect::<Vec<_>>(), &mut loaded) {
                Ok(found) => semantic = found,
                Err(Error::Unavailable(reason)) => degraded = Some(format!("vector_index_unavailable: {reason}; results use full-text search only")),
                Err(error) => return Err(error),
            }
        }
        // A full-text candidate without semantic support must contain enough of the query.
        let supported: HashSet<i64> = semantic.iter().filter(|(_, _, above)| *above).map(|(id, _, _)| *id).collect();
        let admitted: Vec<i64> = lexical.iter().filter(|candidate| truncated || candidate.coverage >= self.gate.coverage || candidate.anchored || supported.contains(&candidate.id))
            .map(|candidate| candidate.id).collect();
        let coverage: HashMap<i64, f64> = lexical.iter().filter(|candidate| admitted.contains(&candidate.id)).map(|candidate| (candidate.id, candidate.coverage)).collect();
        let mut ranks: HashMap<i64, (f64, Option<f64>)> = HashMap::new();
        for (index, id) in admitted.iter().enumerate() { ranks.insert(*id, (1.0 / (61 + index) as f64, None)); }
        let admitted: HashSet<i64> = admitted.into_iter().collect();
        let semantic = semantic.into_iter().filter(|(id, _, above)| *above || admitted.contains(id));
        for (position, (id, similarity, _)) in semantic.enumerate() {
            let rank = ranks.entry(id).or_insert((0.0, None));
            rank.0 += 1.0 / (61 + position) as f64;
            rank.1 = Some(similarity);
        }
        self.load(&mut loaded, ranks.keys().copied())?;
        if !request.keyword && self.phrase_min > 0 {
            // Passages that contain a long stretch of the question word for word form a third
            // list, longest stretch first: the vector list misses them when the stretch is a
            // small part of a long passage, and BM25 scores the words, not their order.
            let phrase = crate::lexical::Phrase::new(&request.query);
            if phrase.len() >= self.phrase_min {
                let candidates = ranks.iter().filter_map(|(id, (score, _))| Some((*id, *score, loaded.chunks.get(id)?.0.text.as_str())));
                for (position, id) in phrase_list(&phrase, self.phrase_min, candidates).into_iter().enumerate() {
                    if let Some(rank) = ranks.get_mut(&id) { rank.0 += 1.0 / (61 + position) as f64; }
                }
            }
        }
        let mut ranked: Vec<_> = ranks.into_iter().collect();
        ranked.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then_with(|| a.0.cmp(&b.0)));
        let mut hits: Vec<Evidence> = Vec::new();
        // Per hit: the content fingerprint and the version and chunk-id span it covers.
        let mut shown: Vec<(dedup::Fingerprint, String, i64, i64)> = Vec::new();
        let anchors = crate::store::identifier_anchors(&request.query);
        let mut anchored: HashMap<String, bool> = HashMap::new();
        let mut per_source: HashMap<String, usize> = HashMap::new();
        let mut chunks = loaded.chunks;
        let identifiers = crate::lexical::identifiers(&request.query);
        if !identifiers.is_empty() {
            // Passages that themselves contain every identifier of the query (hard or soft)
            // rank before the rest; the order inside each tier is unchanged.
            let complete: HashSet<i64> = ranked.iter().map(|(id, _)| *id).filter(|id| chunks.get(id).is_some_and(|(chunk, _)| {
                let text = format!("{}\n{}", chunk.title, chunk.text).to_ascii_lowercase();
                identifiers.iter().all(|identifier| crate::lexical::contains_identifier(&text, &identifier.literal))
            })).collect();
            ranked.sort_by_key(|(id, _)| !complete.contains(id));
        }
        // Hits are assembled for the largest limit and cut afterwards: whether a passage merges
        // into, or is listed as a duplicate of, a higher-ranked hit never depends on the
        // requested limit, so a smaller limit returns a prefix of a larger one (reranking widens
        // the limit and relies on this). Match quality and relative scores are judged on the
        // assembled hits for the same reason.
        let (mut best_similarity, mut best_coverage) = (None::<f64>, None::<f64>);
        for (id, (rank, similarity)) in ranked {
            let Some((mut chunk, true)) = chunks.remove(&id) else { continue; };
            if !anchors.is_empty() {
                // An identifier may occur anywhere in the source, not only in this passage.
                let text = format!("{}\n{}", chunk.title, chunk.text).to_ascii_lowercase();
                let matched = anchors.iter().all(|anchor| text.contains(anchor.as_str())) || match anchored.get(&chunk.version) {
                    Some(matched) => *matched,
                    None => { let matched = self.db.version_contains(&chunk.version, &anchors)?; anchored.insert(chunk.version.clone(), matched); matched }
                };
                if !matched { continue; }
            }
            // Every passage that survives the identifier check counts, also when it merges into
            // a hit, is listed as a duplicate or exceeds its source's share.
            best_similarity = higher(best_similarity, similarity);
            best_coverage = higher(best_coverage, coverage.get(&id).copied());
            // A passage that largely overlaps a hit of the same source extends that hit.
            if let Some(index) = hits.iter().position(|hit| hit.source_id == chunk.source_id && dedup::overlap_share(&hit.location, &chunk.location) >= dedup::MERGE_OVERLAP)
                && dedup::merge(&mut hits[index], &chunk.text, &chunk.location) {
                let (fingerprint, _, first, last) = &mut shown[index];
                fingerprint.extend(&hits[index].excerpt);
                (*first, *last) = ((*first).min(chunk.id), (*last).max(chunk.id));
                continue;
            }
            let count = per_source.entry(chunk.source_id.clone()).or_default();
            if *count >= 3 { continue; }
            // The same content in another source is listed on the higher-ranked hit instead.
            let fingerprint = dedup::Fingerprint::new(&chunk.text, chunk.vector.take());
            if let Some(index) = shown.iter().zip(&hits).position(|((shown, ..), hit)| hit.source_id != chunk.source_id && shown.duplicates(&fingerprint)) {
                hits[index].duplicates.push(DuplicateRef { source_id: chunk.source_id, chunk_id: chunk.id });
                continue;
            }
            *count += 1;
            shown.push((fingerprint, chunk.version.clone(), chunk.id, chunk.id));
            let mut evidence = self.db.evidence(chunk, rank, similarity);
            evidence.citation = hits.len() + 1;
            hits.push(evidence);
            if hits.len() >= MAX_RETRIEVE_LIMIT { break; }
        }
        let match_quality = if hits.is_empty() { MatchQuality::Empty } else { QUALITY.judge(best_similarity, best_coverage) };
        let top = hits.iter().map(|hit| hit.relevance).fold(0.0, f64::max);
        for hit in &mut hits { hit.relative_score = Some(if top > 0.0 { hit.relevance / top } else { 0.0 }); }
        if request.drop_weak && match_quality == MatchQuality::Weak { hits.clear(); }
        hits.truncate(request.limit);
        shown.truncate(request.limit);
        for hit in &mut hits { self.db.describe(hit)?; }
        if request.context > 0 {
            for (hit, (_, version, first, last)) in hits.iter_mut().zip(&shown) {
                hit.context = Some(self.db.neighbours(version, *first, *last, &hit.location, request.context, request.context)?.0);
                self.last_retrieve.chunk_queries += 1;
            }
        }
        let mut retrieval = Retrieval { hits, elapsed_ms: start.elapsed().as_millis() as u64, indexing_pending: self.db.pending()? + self.db.rebuild_pending()? + self.db.vector_rebuild_pending()?,
            policy: if request.keyword { "chunk-keyword-v3" } else { "chunk-rrf-v3" }.into(), degraded: false, degraded_reason: None,
            rerank_applied: false, rerank_reason: None, match_quality };
        if let Some(reason) = degraded { retrieval.degrade(reason); }
        Ok(retrieval)
    }

    /// Loads the chunks among `ids` that were not requested yet, in one query.
    fn load(&mut self, loaded: &mut Loaded, ids: impl IntoIterator<Item = i64>) -> Result<()> {
        let missing: Vec<i64> = ids.into_iter().filter(|id| loaded.requested.insert(*id)).collect();
        if missing.is_empty() { return Ok(()); }
        loaded.chunks.extend(self.db.chunks_with_vectors(&missing)?);
        self.last_retrieve.chunk_queries += 1;
        Ok(())
    }

    /// Vector candidates in similarity order with whether they reach their kind's threshold;
    /// below it only full-text candidates are kept. Lance errors are returned as `Unavailable`.
    /// The first round also loads the full-text candidates, which fusion needs as well.
    fn semantic(&mut self, request: &RetrieveRequest, vector: &[f32], lexical: &[i64], loaded: &mut Loaded) -> Result<Vec<(i64, f64, bool)>> {
        let latin = crate::embedding::latin(&request.query);
        let lowest = self.gate.lowest(latin);
        let full_text = lexical;
        let lexical: HashSet<i64> = lexical.iter().copied().collect();
        let mut limit = 100;
        loop {
            self.last_retrieve.vector_rounds += 1;
            let found = self.vector_search(vector, request, limit)?;
            // The passage text decides its script, and with it the threshold.
            self.load(loaded, found.iter().map(|(id, _)| *id).chain(full_text.iter().copied()))?;
            let candidates = &loaded.chunks;
            let mut semantic = Vec::new();
            let mut below_threshold = false;
            for (id, similarity) in &found {
                let Some((chunk, true)) = candidates.get(id) else { continue; };
                if !request.filter.tags.iter().all(|tag| chunk.tags.contains(tag)) { continue; }
                // Unlike the legacy search, independent relevant passages are not
                // discarded just because another passage has a higher score.
                let above = *similarity >= self.gate.similarity(&chunk.kind, latin, crate::embedding::latin(&chunk.text));
                if *similarity < lowest { below_threshold = true; }
                if !above && !lexical.contains(id) { continue; }
                semantic.push((*id, *similarity, above));
                if semantic.len() >= 100 { break; }
            }
            let exhausted = found.len() < limit || limit >= 3200;
            if semantic.len() >= 100 || exhausted { return Ok(semantic); }
            if below_threshold {
                // Results are in descending similarity: a wider window cannot add passages
                // above the threshold. Full-text matches further down still receive their
                // vector rank, exactly as a wider window would assign it.
                let seen: HashSet<i64> = found.iter().map(|(id, _)| *id).collect();
                let missing: Vec<i64> = lexical.iter().copied().filter(|id| !seen.contains(id)).collect();
                let mut rest = self.vector_similarities(vector, request, &missing)?;
                rest.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                semantic.extend(rest.into_iter().take(100 - semantic.len()).map(|(id, similarity)| (id, similarity, false)));
                return Ok(semantic);
            }
            // Only filtered passages (stale versions, unmatched tags) left the window short.
            limit *= 2;
        }
    }

    pub fn refresh_experience(&mut self, id: &str, store: &Store) -> Result<()> {
        let entry = match store.get(id) {
            Ok(entry) => entry,
            Err(Error::NotFound(_)) => {
                self.db.connection.execute("UPDATE kb_versions SET state='obsolete' WHERE source_id=?1 AND kind='experience'", [id])?;
                self.db.connection.execute("DELETE FROM kb_changes WHERE source_id=?1 AND revision=0", [id])?;
                return Ok(());
            }
            Err(error) => return Err(error),
        };
        let version = self.stage_experience(&entry)?;
        if let Some(version) = version {
            loop {
                let chunks = self.db.pending_chunks(&version, 32)?;
                if chunks.is_empty() { break; }
                self.index_chunks(chunks)?;
            }
            self.publish_experience(&entry, &version)?;
        }
        Ok(())
    }

    fn stage_experience(&mut self, entry: &Experience) -> Result<Option<String>> {
        let existing: Option<(String, String)> = self.db.connection.query_row("SELECT id,state FROM kb_versions WHERE kind='experience' AND source_id=?1 AND revision=?2 AND state IN ('ready','staging') LIMIT 1", params![entry.id, entry.revision as i64], |row| Ok((row.get(0)?,row.get(1)?))).optional()?;
        if let Some((version, state)) = existing {
            if state == "ready" {
                self.db.connection.execute("DELETE FROM kb_changes WHERE source_id=?1 AND revision=?2", params![entry.id, entry.revision as i64])?;
                return Ok(None);
            }
            return Ok(Some(version));
        }
        let version = uuid::Uuid::now_v7().to_string();
        let transaction = self.db.connection.transaction()?;
        transaction.execute("INSERT INTO kb_versions(id,source_id,kind,revision,title,project,tags,body,applicability,created_at_ms) VALUES(?1,?2,'experience',?3,?4,?5,?6,?7,?8,?9)", params![version, entry.id, entry.revision as i64, entry.content.title, entry.content.project, serde_json::to_string(&entry.content.tags)?, entry.content.body, entry.content.applicability, now_ms()])?;
        {
            let mut statement = transaction.prepare("SELECT c.start_byte,c.end_byte,v.embedding FROM chunks c JOIN vec_chunks v ON v.rowid=c.id WHERE c.entry_id=?1 ORDER BY c.id")?;
            let rows = statement.query_map([&entry.id], |row| Ok((db::unsigned(row,0)? as usize,db::unsigned(row,1)? as usize,row.get::<_, Vec<u8>>(2)?)))?;
            for row in rows {
                let (start, end, vector) = row?;
                let text = entry.content.body.get(start..end).ok_or_else(|| Error::Internal("Corrupt experience chunk offsets".into()))?;
                let location = Location { start, end, ..Default::default() };
                transaction.execute("INSERT INTO kb_chunks(version_id,text,location,vector) VALUES(?1,?2,?3,?4)", params![version, text, serde_json::to_string(&location)?, vector])?;
            }
        }
        transaction.execute("UPDATE kb_versions SET chunk_count=(SELECT count(*) FROM kb_chunks WHERE version_id=?1),text_bytes=?2 WHERE id=?1", params![version,entry.content.body.len() as i64])?;
        transaction.commit()?;
        Ok(Some(version))
    }

    fn publish_experience(&mut self, entry: &Experience, version: &str) -> Result<()> {
        let transaction = self.db.connection.transaction()?;
        let current = transaction.query_row("SELECT revision FROM experiences WHERE id=?1", [&entry.id], |row| db::unsigned(row,0)).optional()?;
        if current != Some(entry.revision) { return Err(Error::Conflict { expected: entry.revision, current: current.unwrap_or(0) }); }
        transaction.execute("UPDATE kb_versions SET state='obsolete' WHERE source_id=?1 AND kind='experience' AND state='ready'", [&entry.id])?;
        transaction.execute("UPDATE kb_versions SET state='ready' WHERE id=?1", [version])?;
        transaction.execute("DELETE FROM kb_changes WHERE source_id=?1 AND revision=?2", params![entry.id, entry.revision as i64])?;
        transaction.commit()?;
        Ok(())
    }

    fn index_chunks(&mut self, chunks: Vec<db::Chunk>) -> Result<()> {
        let mut rows = Vec::with_capacity(chunks.len());
        for chunk in &chunks {
            let vector = chunk.vector.clone().ok_or_else(|| Error::Internal("Chunk embedding is missing".into()))?;
            crate::store::validate_vector(&vector)?;
            rows.push(VectorRow { id: chunk.id, source_id: chunk.source_id.clone(), kind: chunk.kind.clone(), project: chunk.project.clone(), tags: chunk.tags.clone(), vector });
        }
        self.vectors()?.upsert(&rows)?;
        // Counted before the commit below makes the chunks visible to a read side.
        self.visibility.advance();
        let lexicon = self.db.lexicon()?;
        let transaction = self.db.connection.transaction()?;
        for chunk in chunks {
            KnowledgeDb::write_fts(&transaction, &lexicon, &chunk)?;
            transaction.execute("UPDATE kb_chunks SET indexed=1 WHERE id=?1", [chunk.id])?;
        }
        transaction.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_dirty',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [(self.index_dirty + rows.len()).to_string()])?;
        transaction.commit()?;
        self.note_index_writes(rows.len());
        Ok(())
    }

    /// Whether background work needs the embedding model. Embeddings of an older prefix
    /// policy ask for it only when the model is installed; otherwise they wait.
    pub fn needs_model(&self) -> Result<bool> {
        Ok(self.db.connection.query_row("SELECT EXISTS(SELECT 1 FROM kb_jobs WHERE state IN ('queued','parsing','embedding'))", [], |row| row.get(0))?
            || ((self.recall_waiting || self.db.vector_rebuild_pending()? > 0) && crate::embedding::model_present(&self.paths.model())))
    }

    pub fn background_due(&self) -> bool { Instant::now() >= self.next_background }

    /// When the next background step is due.
    pub fn next_background(&self) -> Instant { self.next_background }

    pub fn background_active(&self) -> bool { self.background_active || self.maintenance_due() || self.parser.is_some() }

    /// Whether maintenance starts at the next tick that reaches it: dirty chunks waiting for a
    /// quiet vector table are not background work yet, so ticks slow down and an idle daemon
    /// may exit (the next process maintains them when it is first idle).
    fn maintenance_due(&self) -> bool {
        let now = now_ms();
        self.index_dirty > 0 && !self.maintenance_backoff && (self.index_dirty >= MAINTENANCE_DIRTY_CHUNKS || self.maintenance_overdue(now) || self.index_quiet(now))
    }

    /// Dirty chunks have waited the longest delay, whatever writes followed them.
    fn maintenance_overdue(&self, now: i64) -> bool {
        self.index_dirty > 0 && self.dirty_since_ms.is_some_and(|since| now.saturating_sub(since) >= self.maintenance_max_delay_ms)
    }

    /// The vector table has had no writes for the quiet period.
    fn index_quiet(&self, now: i64) -> bool { now.saturating_sub(self.last_index_write_ms) >= self.maintenance_quiet_ms }

    /// Counts vector-table writes (upserts and deletes) of `count` chunks toward maintenance.
    fn note_index_writes(&mut self, count: usize) {
        if count == 0 { return; }
        let now = now_ms();
        self.index_dirty += count;
        self.last_index_write_ms = now;
        self.dirty_since_ms.get_or_insert(now);
    }

    pub fn has_background_work(&self) -> Result<bool> {
        if self.vectors.as_ref().is_some_and(Vectors::busy) || self.prune_at_ms.is_some_and(|at| now_ms() >= at) { return Ok(true); }
        if self.maintenance_due() || self.db.pending()? > 0 || self.db.rebuild_pending()? > 0
            || (!self.vector_waiting && self.db.vector_rebuild_pending()? > 0) { return Ok(true); }
        Ok(self.db.connection.query_row("SELECT EXISTS(SELECT 1 FROM kb_versions WHERE state='obsolete') OR EXISTS(SELECT 1 FROM kb_jobs WHERE state='cancelled' AND path!='')
            OR EXISTS(SELECT 1 FROM kb_versions v JOIN kb_chunks c ON c.version_id=v.id WHERE v.state='failed' AND c.indexed=1)", [], |row| row.get(0))?)
    }

    pub fn tick(&mut self, store: &Store, model: Option<&mut Embedder>) {
        if Instant::now() < self.next_background { return; }
        match self.tick_inner(store, model) {
            Ok(()) => {
                self.background_error = None;
                self.background_active = self.has_background_work().unwrap_or(true);
                let delay = if self.background_active { 20 } else { 1000 };
                self.next_background = Instant::now() + Duration::from_millis(delay);
            }
            Err(error) => { self.background_active = true; self.background_error = Some(error.to_string()); self.next_background = Instant::now() + Duration::from_secs(10); }
        }
        self.publish_status();
    }

    fn tick_inner(&mut self, store: &Store, model: Option<&mut Embedder>) -> Result<()> {
        if let Some(vectors) = self.vectors.as_mut() {
            match vectors.poll_pruning() {
                Ok(Some(false)) => return Ok(()),
                Ok(Some(true)) => self.prune_at_ms = vectors.prune_due_ms,
                Ok(None) => {}
                Err(error) => { self.prune_at_ms = Some(now_ms() + MAINTENANCE_RETRY_MS); return Err(error); }
            }
        }
        if let Some(vectors) = self.vectors.as_mut() {
            match vectors.poll_maintenance() {
                Ok(Some(None)) => return Ok(()),
                Ok(Some(Some(state))) => {
                    self.prune_at_ms = vectors.prune_due_ms;
                    // Compaction and index changes are committed; the read side follows them
                    // (and the index state saved below) from its next request.
                    self.visibility.advance();
                    self.save_index_state(&state)?;
                    self.index_dirty = self.index_dirty.saturating_sub(self.maintenance_dirty);
                    self.db.connection.execute("UPDATE metadata SET value=?1 WHERE key='knowledge_index_dirty'", [self.index_dirty.to_string()])?;
                    self.last_maintenance_ms = now_ms();
                    self.db.connection.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_maintained_at',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [self.last_maintenance_ms.to_string()])?;
                    self.db.connection.execute("DELETE FROM metadata WHERE key IN ('knowledge_index_error','knowledge_index_failures','knowledge_index_retry_at')", [])?;
                    // A failed recall check rebuilds the index in the next run.
                    self.set_maintenance(if state.rebuild.is_some() { "queued" } else { "idle" })?;
                }
                Ok(None) => {}
                Err(error) => {
                    // A failed run may have committed part of its work.
                    self.visibility.advance();
                    // Retry with exponential backoff instead of staying failed (and busy) forever.
                    let failures = self.metadata_integer("knowledge_index_failures")?.unwrap_or(0).saturating_add(1).max(1);
                    let delay = MAINTENANCE_RETRY_MS.saturating_mul(1_i64 << (failures - 1).min(20)).min(MAINTENANCE_RETRY_MAX_MS);
                    let transaction = self.db.connection.transaction()?;
                    for (key, value) in [("knowledge_index_error", error.to_string()), ("knowledge_index_failures", failures.to_string()),
                        ("knowledge_index_retry_at", (now_ms() + delay).to_string()), ("knowledge_index_maintenance", "failed".into())] {
                        transaction.execute("INSERT INTO metadata(key,value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![key, value])?;
                    }
                    transaction.commit()?;
                    self.maintenance_backoff = true;
                    return Ok(());
                }
            }
        }
        let maintenance: Option<String> = self.db.connection.query_row("SELECT value FROM metadata WHERE key='knowledge_index_maintenance'", [], |row| row.get(0)).optional()?;
        let failed = maintenance.as_deref() == Some("failed");
        // A failure recorded without a retry time (older versions) is retried immediately.
        let retry_due = failed && self.metadata_integer("knowledge_index_retry_at")?.is_none_or(|at| now_ms() >= at);
        self.maintenance_backoff = failed && !retry_due;
        let now = now_ms();
        let daily = now.saturating_sub(self.last_maintenance_ms) >= 86_400_000 && self.paths.root.join("vectors").exists();
        if self.index_dirty > 0 && self.dirty_since_ms.is_none() { self.dirty_since_ms = Some(now); }
        // Many dirty chunks, or dirty chunks that have waited the longest delay, are maintained
        // even while other background work goes on; the rest wait for an idle quiet moment below.
        if maintenance.as_deref() == Some("queued") || retry_due || ((self.index_dirty >= MAINTENANCE_DIRTY_CHUNKS || self.maintenance_overdue(now) || daily) && !failed) {
            let state = self.index_state()?;
            // An IVF index is checked with questions embedded by the model; the engine loads it
            // for the next tick when it is installed but not loaded yet.
            let queries = if self.indexed_rows()? < self.min_index_rows { Vec::new() }
                else if let Some(model) = model { self.recall_waiting = false; self.recall_queries(model)? }
                else if !self.recall_waiting && crate::embedding::model_present(&self.paths.model()) { self.recall_waiting = true; return Ok(()); }
                else { self.recall_waiting = false; Vec::new() };
            self.vectors()?.start_maintenance(state, queries);
            self.maintenance_dirty = self.index_dirty;
            // Writes from here on are left for the next run.
            self.dirty_since_ms = None;
            self.maintenance_backoff = false;
            self.set_maintenance("running")?;
            return Ok(());
        }
        if self.prune_at_ms.is_some_and(|at| now_ms() >= at) {
            self.prune_at_ms = None;
            self.vectors()?.start_pruning();
            return Ok(());
        }
        let repair: Option<String> = self.db.connection.query_row("SELECT c.version_id FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.indexed=0 AND v.state='ready' LIMIT 1", [], |row| row.get(0)).optional()?;
        if let Some(version) = repair { let chunks = self.db.pending_chunks(&version, 32)?; self.index_chunks(chunks)?; return Ok(()); }
        let change: Option<String> = self.db.connection.query_row("SELECT source_id FROM kb_changes LIMIT 1", [], |row| row.get(0)).optional()?;
        if let Some(id) = change { self.refresh_experience(&id, store)?; return Ok(()); }
        if let Some((id, receiver)) = self.parser.as_ref() {
            match receiver.try_recv() {
                Ok(parsed) => {
                    let id = id.clone(); self.parser = None;
                    let result = parsed.and_then(|parsed| {
                        let model = model.ok_or_else(|| Error::ModelUnavailable("Prepare the local embedding model before importing".into()))?;
                        ingest::stage(&mut self.db, &self.paths, &id, parsed, model)
                    });
                    if let Err(error) = result { self.db.fail_job(&id, &error.to_string())?; }
                }
                Err(mpsc::TryRecvError::Disconnected) => {
                    let id = id.clone(); self.parser = None; self.db.fail_job(&id, "Document parser stopped unexpectedly")?;
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            return Ok(());
        }
        let job: Option<(String, String)> = self.db.connection.query_row("SELECT id,version_id FROM kb_jobs WHERE state IN ('embedding','publishing') ORDER BY created_at_ms LIMIT 1", [], |row| Ok((row.get(0)?,row.get(1)?))).optional()?;
        if let Some((job, version)) = job {
            let result = self.advance_job(&job, &version, model);
            if let Err(error) = result { self.db.fail_job(&job, &error.to_string())?; }
            return Ok(());
        }
        let next: Option<(String, String, String)> = self.db.connection.query_row("SELECT id,path,filename FROM kb_jobs WHERE state='queued' ORDER BY created_at_ms LIMIT 1", [], |row| Ok((row.get(0)?,row.get(1)?,row.get(2)?))).optional()?;
        if let Some((id, path, filename)) = next {
            if model.is_none() { self.db.fail_job(&id, "Prepare the local embedding model before importing; then retry this job")?; return Ok(()); }
            self.db.connection.execute("UPDATE kb_jobs SET state='parsing',updated_at_ms=?2 WHERE id=?1", params![id, now_ms()])?;
            let (sender, receiver) = mpsc::sync_channel(1);
            let path = self.paths.root.join(path);
            std::thread::spawn(move || { let _ = sender.send(ingest::parse(&path, &filename)); });
            self.parser = Some((id, receiver));
            return Ok(());
        }
        if self.rebuild_text_index()? { return Ok(()); }
        if self.rebuild_vectors(model)? { return Ok(()); }
        self.cleanup()?;
        if self.index_dirty > 0 && !failed && self.index_quiet(now_ms()) { self.set_maintenance("queued")?; }
        Ok(())
    }

    /// Rewrites one batch of full-text rows analysed with an older tokenizer policy or
    /// lexicon. Needs no model; returns whether there was work.
    fn rebuild_text_index(&mut self) -> Result<bool> {
        if self.db.apply_lexicon()? { return Ok(true); }
        let chunks = self.db.stale_fts_chunks(256)?;
        if chunks.is_empty() { return Ok(false); }
        let lexicon = self.db.lexicon()?;
        let transaction = self.db.connection.transaction()?;
        for chunk in &chunks { KnowledgeDb::write_fts(&transaction, &lexicon, chunk)?; }
        transaction.commit()?;
        Ok(true)
    }

    /// Embeds again one batch of published chunks whose embedding has an older passage
    /// prefix, and replaces their vector-index rows. Chunks whose prefix did not change keep
    /// their embedding. Returns whether there was work; without the model the work waits.
    fn rebuild_vectors(&mut self, model: Option<&mut Embedder>) -> Result<bool> {
        let mut chunks = self.db.stale_vector_chunks(4)?;
        if chunks.is_empty() { self.vector_waiting = false; return Ok(false); }
        let Some(model) = model else { self.vector_waiting = true; return Ok(false); };
        self.vector_waiting = false;
        let mut inputs = Vec::new();
        let mut changed = Vec::new();
        for (index, chunk) in chunks.iter().enumerate() {
            let (input, differs) = passage_input(model, chunk)?;
            if differs || chunk.vector.is_none() { inputs.push(input); changed.push(index); }
        }
        let vectors = if inputs.is_empty() { Vec::new() } else { model.passages(inputs)? };
        let mut rows = Vec::with_capacity(changed.len());
        for (index, vector) in changed.into_iter().zip(vectors) {
            let chunk = &mut chunks[index];
            rows.push(VectorRow { id: chunk.id, source_id: chunk.source_id.clone(), kind: chunk.kind.clone(), project: chunk.project.clone(), tags: chunk.tags.clone(), vector: vector.clone() });
            chunk.vector = Some(vector);
        }
        // The chunks are visible: a read side starts no snapshot between the two commits.
        let visibility = self.visibility.clone();
        let _gate = visibility.exclusive();
        if !rows.is_empty() { self.vectors()?.upsert(&rows)?; visibility.advance(); }
        let transaction = self.db.connection.transaction()?;
        for chunk in &chunks {
            let vector = chunk.vector.as_ref().ok_or_else(|| Error::Internal("Chunk embedding is missing".into()))?;
            transaction.execute("UPDATE kb_chunks SET vector=?2,vector_policy=?3 WHERE id=?1", params![chunk.id, crate::store::vector_bytes(vector), crate::embedding::VECTOR_POLICY])?;
        }
        transaction.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_dirty',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [(self.index_dirty + rows.len()).to_string()])?;
        transaction.commit()?;
        self.note_index_writes(rows.len());
        Ok(true)
    }

    fn advance_job(&mut self, job: &str, version: &str, model: Option<&mut Embedder>) -> Result<()> {
        let mut chunks = self.db.pending_chunks(version, 4)?;
        if chunks.is_empty() { ingest::publish(&mut self.db, job, version)?; return Ok(()); }
        let missing: Vec<_> = chunks.iter().enumerate().filter(|(_, chunk)| chunk.vector.is_none()).map(|(index, _)| index).collect();
        if !missing.is_empty() {
            let model = model.ok_or_else(|| Error::ModelUnavailable("Local embedding model unavailable".into()))?;
            let inputs = missing.iter().map(|index| Ok(passage_input(model, &chunks[*index])?.0)).collect::<Result<Vec<_>>>()?;
            let vectors = model.passages(inputs)?;
            let transaction = self.db.connection.transaction()?;
            for (index, vector) in missing.into_iter().zip(vectors) {
                transaction.execute("UPDATE kb_chunks SET vector=?2,vector_policy=?3 WHERE id=?1", params![chunks[index].id, crate::store::vector_bytes(&vector), crate::embedding::VECTOR_POLICY])?;
                chunks[index].vector = Some(vector);
            }
            transaction.commit()?;
        }
        self.index_chunks(chunks)?;
        self.db.connection.execute("UPDATE kb_jobs SET completed=(SELECT count(*) FROM kb_chunks WHERE version_id=?2 AND indexed=1),updated_at_ms=?3 WHERE id=?1", params![job, version, now_ms()])?;
        Ok(())
    }

    fn cleanup(&mut self) -> Result<()> {
        // An unpublished version of a cancelled job is never needed again.
        self.db.connection.execute("UPDATE kb_versions SET state='obsolete' WHERE state IN ('staging','failed') AND id IN (SELECT version_id FROM kb_jobs WHERE state='cancelled' AND version_id IS NOT NULL)", [])?;
        let ids: Vec<i64> = {
            let mut statement = self.db.connection.prepare("SELECT c.id FROM kb_chunks c JOIN kb_versions v ON c.version_id=v.id WHERE v.state='obsolete' LIMIT 128")?;
            statement.query_map([], |row| row.get(0))?.collect::<std::result::Result<_, _>>()?
        };
        if ids.is_empty() {
            // A failed job keeps its chunk text and embeddings for a retry, but its indexed
            // chunks must not occupy vector-search candidates.
            let failed: Vec<i64> = {
                let mut statement = self.db.connection.prepare("SELECT c.id FROM kb_chunks c JOIN kb_versions v ON c.version_id=v.id WHERE v.state='failed' AND c.indexed=1 LIMIT 128")?;
                statement.query_map([], |row| row.get(0))?.collect::<std::result::Result<_, _>>()?
            };
            if !failed.is_empty() {
                // A snapshot taken before the job failed still shows these chunks.
                let visibility = self.visibility.clone();
                let _gate = visibility.exclusive();
                self.vectors()?.delete(&failed)?;
                visibility.advance();
                let transaction = self.db.connection.transaction()?;
                for id in &failed {
                    transaction.execute("DELETE FROM kb_fts WHERE rowid=?1", [id])?;
                    transaction.execute("UPDATE kb_chunks SET indexed=0 WHERE id=?1", [id])?;
                }
                transaction.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_dirty',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [(self.index_dirty + failed.len()).to_string()])?;
                transaction.commit()?;
                self.note_index_writes(failed.len());
                return Ok(());
            }
            let obsolete: Option<(String, String)> = self.db.connection.query_row("SELECT id,original_path FROM kb_versions WHERE state='obsolete' AND NOT EXISTS(SELECT 1 FROM kb_chunks WHERE version_id=kb_versions.id) LIMIT 1", [], |row| Ok((row.get(0)?,row.get(1)?))).optional()?;
            if let Some((id, path)) = obsolete {
                if !path.is_empty() {
                    let path = self.paths.root.join(&path);
                    if path.parent() != Some(self.paths.root.join("sources").as_path()) { return Err(Error::Internal("Source file is outside the managed directory".into())); }
                    match std::fs::remove_file(&path) { Ok(()) => {}, Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}, Err(error) => return Err(error.into()) }
                }
                self.db.connection.execute("DELETE FROM kb_versions WHERE id=?1 AND state='obsolete'", [id])?;
            } else {
                let cancelled: Option<(String,String)> = self.db.connection.query_row("SELECT id,path FROM kb_jobs WHERE state='cancelled' AND path!='' LIMIT 1", [], |row| Ok((row.get(0)?,row.get(1)?))).optional()?;
                if let Some((id,path)) = cancelled {
                    let path = self.paths.root.join(path);
                    if path.parent() != Some(self.paths.root.join("sources").as_path()) { return Err(Error::Internal("Source file is outside the managed directory".into())); }
                    match std::fs::remove_file(&path) { Ok(()) => {}, Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}, Err(error) => return Err(error.into()) }
                    self.db.connection.execute("UPDATE kb_jobs SET path='' WHERE id=?1 AND state='cancelled'", [id])?;
                }
            }
            return Ok(());
        }
        // A snapshot taken before these versions became obsolete still shows their chunks.
        let visibility = self.visibility.clone();
        let _gate = visibility.exclusive();
        self.vectors()?.delete(&ids)?;
        visibility.advance();
        let transaction = self.db.connection.transaction()?;
        let removed = ids.len();
        for id in ids {
            transaction.execute("DELETE FROM kb_fts WHERE rowid=?1", [id])?;
            transaction.execute("DELETE FROM kb_chunks WHERE id=?1", [id])?;
        }
        transaction.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_dirty',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [(self.index_dirty + removed).to_string()])?;
        transaction.commit()?;
        self.note_index_writes(removed);
        Ok(())
    }

    fn metadata_integer(&self, key: &str) -> Result<Option<i64>> {
        Ok(self.db.connection.query_row("SELECT CAST(value AS INTEGER) FROM metadata WHERE key=?1", [key], |row| row.get(0)).optional()?)
    }

    pub fn optimize(&mut self) -> Result<serde_json::Value> {
        self.db.connection.execute("DELETE FROM metadata WHERE key IN ('knowledge_index_error','knowledge_index_retry_at')", [])?;
        let current: Option<String> = self.db.connection.query_row("SELECT value FROM metadata WHERE key='knowledge_index_maintenance'", [], |row| row.get(0)).optional()?;
        if current.as_deref() != Some("running") { self.set_maintenance("queued")?; }
        Ok(serde_json::json!({"queued":true}))
    }

    fn set_maintenance(&self, state: &str) -> Result<()> {
        self.db.connection.execute("INSERT INTO metadata(key,value) VALUES('knowledge_index_maintenance',?1) ON CONFLICT(key) DO UPDATE SET value=excluded.value", [state])?;
        Ok(())
    }

    pub fn statistics(&self) -> Result<serde_json::Value> {
        let count = |sql| -> Result<i64> { Ok(self.db.connection.query_row(sql, [], |row| row.get(0))?) };
        let maintenance: Option<String> = self.db.connection.query_row("SELECT value FROM metadata WHERE key='knowledge_index_maintenance'", [], |row| row.get(0)).optional()?;
        let maintenance_error: Option<String> = self.db.connection.query_row("SELECT value FROM metadata WHERE key='knowledge_index_error'", [], |row| row.get(0)).optional()?;
        let failed = maintenance.as_deref() == Some("failed");
        let retry_at = if failed { self.metadata_integer("knowledge_index_retry_at")? } else { None };
        let failures = self.metadata_integer("knowledge_index_failures")?.unwrap_or(0);
        // The read side takes the writer's in-memory state from what it published; the dirty
        // count is written to the metadata with every change.
        let (background_error, vector_waiting, index_dirty) = if self.read_generation.is_some() {
            let status = self.visibility.status.lock().unwrap_or_else(PoisonError::into_inner).clone();
            (status.error, status.vector_waiting, self.metadata_integer("knowledge_index_dirty")?.unwrap_or(0).max(0) as usize)
        } else { (self.background_error.clone(), self.vector_waiting, self.index_dirty) };
        Ok(serde_json::json!({"documents":count("SELECT documents FROM kb_stats WHERE id=1")?,
            "indexed_chunks":count("SELECT chunks FROM kb_stats WHERE id=1")?,
            "pending":self.db.pending()?,"index_rebuild_pending":self.db.rebuild_pending()?,
            "vector_rebuild_pending":self.db.vector_rebuild_pending()?,"vector_rebuild_waiting_for_model":vector_waiting,"failed_jobs":count("SELECT count(*) FROM kb_jobs WHERE state='failed'")?,
            "background_error":background_error.as_ref().or(maintenance_error.as_ref()),"index_dirty_chunks":index_dirty,"index_maintenance":maintenance.unwrap_or_else(|| "idle".into()),"retrieval_policy":"chunk-rrf-v3",
            "index_maintenance_error":maintenance_error,"index_maintenance_failures":failures,"index_maintenance_retry_at_ms":retry_at,
            "vector_index":self.vector_index_status()?}))
    }

    /// Rows of the vector table: every indexed chunk is one.
    fn indexed_rows(&self) -> Result<usize> {
        Ok(self.db.connection.query_row("SELECT count(*) FROM kb_chunks WHERE indexed=1", [], |row| db::unsigned(row, 0))? as usize)
    }

    /// Query-like vectors for the recall self-check of an IVF index: the heading paths (or
    /// titles) of sampled current chunks, embedded with the query prefix as questions are.
    /// Chunk vectors would overstate recall, because a chunk lies inside its own partition.
    fn recall_queries(&self, model: &mut Embedder) -> Result<Vec<Vec<f32>>> {
        let ids: Vec<i64> = self.db.connection.prepare("SELECT id FROM kb_chunks WHERE indexed=1 ORDER BY random() LIMIT ?1")?
            .query_map([(RECALL_SAMPLES * 4) as i64], |row| row.get(0))?.collect::<rusqlite::Result<_>>()?;
        let chunks = self.db.chunks(&ids, false)?;
        let mut texts: Vec<String> = Vec::new();
        for (chunk, _) in ids.iter().filter_map(|id| chunks.get(id)).filter(|(_, current)| *current) {
            let text = recall_query_text(chunk);
            if !text.is_empty() && !texts.contains(&text) { texts.push(text); }
            if texts.len() >= RECALL_SAMPLES { break; }
        }
        texts.iter().map(|text| model.query_prefix(text).map(|(vector, _)| vector)).collect()
    }

    fn vector_index_status(&self) -> Result<VectorIndexStatus> {
        let state = self.index_state()?;
        let rows_now = self.indexed_rows()?;
        let rebuild_pending = state.rebuild_reason(rows_now, state.build.is_some(), self.min_index_rows);
        let build = state.build.as_ref();
        Ok(VectorIndexStatus { mode: state.mode().into(), index_min_rows: self.min_index_rows, rows_at_build: build.map(|build| build.rows), partitions: build.map(|build| build.partitions), nprobes: build.map(|build| build.nprobes),
            rows_now, last_build_ms: build.map(|build| build.built_at_ms), last_build_reason: build.map(|build| build.reason.clone()), sampled_recall_at_20: state.check.as_ref().map(|check| check.recall_at_20),
            build_duration_ms: build.map(|build| build.duration_ms), recall_checked_at_ms: state.check.as_ref().map(|check| check.checked_at_ms), rebuild_pending })
    }
}

/// Query text of a chunk for the recall self-check: its innermost two headings, which read
/// like a short question about the passage, or the source title without headings.
fn recall_query_text(chunk: &db::Chunk) -> String {
    match chunk.section_path.as_deref() {
        Some(path) if !path.is_empty() => path[path.len().saturating_sub(2)..].join(" "),
        _ => chunk.title.clone(),
    }.trim().to_string()
}

/// Model input of a chunk with the current passage prefix, and whether that prefix differs
/// from the one before `VECTOR_POLICY` 2.
fn passage_input(model: &Embedder, chunk: &db::Chunk) -> Result<(String, bool)> {
    let context = if chunk.kind == "experience" { crate::embedding::PassageContext::Experience { applicability: &chunk.applicability, tags: &chunk.tags } }
        else { crate::embedding::PassageContext::Document { path: chunk.section_path.as_deref().unwrap_or_default(), page: chunk.location.page } };
    model.passage_input(&chunk.title, &context, &chunk.text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_quality_is_strong_from_either_bar_on() {
        assert_eq!(QUALITY.judge(Some(QUALITY.similarity), None), MatchQuality::Strong);
        assert_eq!(QUALITY.judge(None, Some(QUALITY.coverage)), MatchQuality::Strong);
        assert_eq!(QUALITY.judge(Some(QUALITY.similarity - 1e-9), Some(QUALITY.coverage - 1e-9)), MatchQuality::Weak);
        assert_eq!(QUALITY.judge(None, None), MatchQuality::Weak);
        assert_eq!((higher(None, Some(0.3)), higher(Some(0.5), Some(0.3)), higher(Some(0.2), None), higher(None, None)), (Some(0.3), Some(0.5), Some(0.2), None));
    }

    #[test]
    fn the_phrase_list_puts_the_longest_stretch_first() {
        let phrase = crate::lexical::Phrase::new("客户端上传日志时提示非法的会话请求");
        let candidates = [(1, 0.5, "提示非法的会话请求"), (2, 0.1, "客户端上传日志时提示非法的会话请求"), (3, 0.9, "非法的会话请求出现"),
            (4, 0.9, "会话请求"), (5, 0.8, "提示：非法的会话请求"), (6, 0.8, "提示非法的会话请求")];
        assert_eq!(phrase_list(&phrase, 6, candidates.into_iter()), vec![2, 5, 6, 1, 3]);
        assert_eq!(phrase_list(&phrase, 10, candidates.into_iter()), vec![2]);
    }

    #[test]
    fn match_quality_names_do_not_change() {
        let names: Vec<String> = [MatchQuality::Strong, MatchQuality::Weak, MatchQuality::Empty].iter().map(|quality| serde_json::to_string(quality).unwrap()).collect();
        assert_eq!(names, ["\"strong\"", "\"weak\"", "\"none\""]);
    }
}
