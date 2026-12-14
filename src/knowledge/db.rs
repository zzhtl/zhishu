use std::{cell::RefCell, io::{Read, Seek, SeekFrom}, path::Path, rc::Rc};
use rusqlite::{Connection, OptionalExtension, params};
use crate::{error::{Error, Result}, lexical::{self, Lexicon}, model::{Filter, now_ms}, paths::Paths};
use super::types::*;

pub struct KnowledgeDb { pub connection: Connection, lexicon: RefCell<Rc<Lexicon>>, frequencies: RefCell<Frequencies> }

/// Document frequencies of query units, valid for one state of the full-text index: FTS5
/// rewrites its structure record (row 10 of `kb_fts_data`) with every change it commits, so
/// a different record means the counts may have changed.
#[derive(Default)]
struct Frequencies { structure: Option<Vec<u8>>, counts: std::collections::HashMap<String, i64>, misses: usize }

/// Units whose frequency is kept per index state; a full cache starts over.
const FREQUENCY_CACHE_UNITS: usize = 4096;

pub struct Chunk {
    pub id: i64,
    pub version: String,
    pub source_id: String,
    pub kind: String,
    pub revision: u64,
    pub title: String,
    pub project: String,
    pub tags: Vec<String>,
    pub text: String,
    pub location: Location,
    pub vector: Option<Vec<f32>>,
    /// Experience applicability; empty for documents.
    pub applicability: String,
    /// Markdown heading path, outermost first; None for other sources.
    pub section_path: Option<Vec<String>>,
}

impl KnowledgeDb {
    pub fn save_token(path: &Path, token: &str) -> Result<()> {
        use std::io::Write;
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)] { use std::os::unix::fs::OpenOptionsExt; options.mode(0o600); }
        let mut file = options.open(path)?;
        file.write_all(token.as_bytes())?;
        file.sync_all()?;
        Ok(())
    }
    pub fn open(paths: &Paths) -> Result<Self> {
        let connection = Connection::open(paths.database())?;
        connection.busy_timeout(std::time::Duration::from_secs(5))?;
        connection.execute_batch("PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-16384;")?;
        let exists: bool = connection.query_row("SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE name='kb_versions')", [], |row| row.get(0))?;
        if !exists {
            let count: i64 = connection.query_row("SELECT count(*) FROM experiences", [], |row| row.get(0))?;
            if count > 0 {
                let directory = paths.root.join("backups");
                std::fs::create_dir_all(&directory)?;
                connection.backup("main", directory.join(format!("before-knowledge-{}.sqlite3", now_ms())), None)?;
            }
            connection.execute_batch(include_str!("schema.sql"))?;
        }
        // State polls must not visit the overflow pages of every long document.
        connection.execute_batch("CREATE INDEX IF NOT EXISTS kb_versions_state ON kb_versions(state,id);")?;
        migrate_index_columns(&connection)?;
        // Neighbouring chunks of a hit are a range of ids within one version.
        connection.execute_batch("CREATE INDEX IF NOT EXISTS kb_chunks_neighbours ON kb_chunks(version_id,id);")?;
        // The query log lives in its own file: commits to the main database change its
        // data_version and would invalidate the legacy search index cache on every query.
        let log = paths.root.join("query-log.sqlite3");
        connection.execute("ATTACH DATABASE ?1 AS query_log", [log.to_str().ok_or_else(|| Error::Invalid("Data directory path must be UTF-8".into()))?])?;
        // Bounded diagnostic data: WAL without a per-commit fsync; a crash may lose its tail.
        connection.execute_batch("PRAGMA query_log.journal_mode=WAL; PRAGMA query_log.synchronous=NORMAL;")?;
        connection.execute_batch(QUERY_LOG_SCHEMA)?;
        migrate_query_log(&connection)?;
        connection.execute("UPDATE kb_jobs SET state='queued',error=NULL WHERE state='parsing'", [])?;
        connection.execute("UPDATE kb_messages SET state='interrupted',error='Service restarted before generation completed' WHERE state='generating'", [])?;
        connection.execute("UPDATE metadata SET value='queued' WHERE key='knowledge_index_maintenance' AND value='running'", [])?;
        let settings = query_log_settings(&connection)?;
        prune_query_log(&connection, &settings)?;
        let lexicon = Lexicon::load(&connection)?;
        Ok(Self { connection, lexicon: RefCell::new(Rc::new(lexicon)), frequencies: Default::default() })
    }

    /// A connection for the read side of a daemon whose writer has already opened (and
    /// migrated) the database: no schema changes and no recovery of interrupted work, which
    /// belongs to the writer. It still writes the query log and the messages of a prepared
    /// question.
    pub fn open_reader(paths: &Paths) -> Result<Self> {
        let connection = Connection::open(paths.database())?;
        connection.busy_timeout(std::time::Duration::from_secs(5))?;
        connection.execute_batch("PRAGMA foreign_keys=ON; PRAGMA synchronous=FULL; PRAGMA cache_size=-16384;")?;
        let log = paths.root.join("query-log.sqlite3");
        connection.execute("ATTACH DATABASE ?1 AS query_log", [log.to_str().ok_or_else(|| Error::Invalid("Data directory path must be UTF-8".into()))?])?;
        connection.execute_batch("PRAGMA query_log.synchronous=NORMAL;")?;
        let lexicon = Lexicon::load(&connection)?;
        Ok(Self { connection, lexicon: RefCell::new(Rc::new(lexicon)), frequencies: Default::default() })
    }

    /// The database's current lexicon; reloaded when a writer added terms.
    pub fn lexicon(&self) -> Result<Rc<Lexicon>> {
        let generation = lexical::generation(&self.connection)?;
        if self.lexicon.borrow().generation() != generation {
            *self.lexicon.borrow_mut() = Rc::new(Lexicon::load(&self.connection)?);
        }
        Ok(self.lexicon.borrow().clone())
    }

    /// Published chunks whose full-text row was analysed with an older tokenizer policy or
    /// lexicon. They are still found by their old analysis until the background rewrites them.
    pub fn rebuild_pending(&self) -> Result<usize> {
        let count: i64 = self.connection.prepare_cached(REBUILD_PENDING_SQL)?.query_row([lexical::TOKENIZER_POLICY], |row| row.get(0))?;
        Ok(count as usize + usize::from(self.lexicon_unapplied()?))
    }

    fn lexicon_unapplied(&self) -> Result<bool> {
        Ok(lexical::applied(&self.connection, KB_FTS_LEXICON)?.unwrap_or(0) < lexical::generation(&self.connection)?)
    }

    /// Marks the full-text rows that contain lexicon terms added since the index last
    /// applied the lexicon. Returns whether there was anything to apply.
    pub fn apply_lexicon(&self) -> Result<bool> {
        if !self.lexicon_unapplied()? { return Ok(false); }
        let applied = lexical::applied(&self.connection, KB_FTS_LEXICON)?.unwrap_or(0);
        let generation = lexical::generation(&self.connection)?;
        let terms = lexical::terms_since(&self.connection, applied)?;
        let transaction = self.connection.unchecked_transaction()?;
        transaction.execute("UPDATE kb_chunks SET fts_policy=0 WHERE fts_policy!=0 AND id IN (SELECT c.id FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id, json_each(?1) t
            WHERE instr(c.text,t.value)>0 OR instr(v.title,t.value)>0 OR instr(v.tags,t.value)>0 OR instr(c.location,t.value)>0
              OR instr(v.applicability,t.value)>0 OR instr(coalesce(c.section_path,''),t.value)>0)", [serde_json::to_string(&terms)?])?;
        lexical::set_applied(&transaction, KB_FTS_LEXICON, generation)?;
        transaction.commit()?;
        Ok(true)
    }

    /// Published chunks whose full-text row must be rewritten, oldest first.
    pub fn stale_fts_chunks(&self, limit: usize) -> Result<Vec<Chunk>> {
        let mut statement = self.connection.prepare("SELECT c.id,c.version_id,v.source_id,v.kind,v.revision,v.title,v.project,v.tags,c.text,c.location,NULL,v.applicability,c.section_path
            FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.fts_policy<?1 AND c.indexed=1 AND v.state='ready' ORDER BY c.id LIMIT ?2")?;
        Ok(statement.query_map(params![lexical::TOKENIZER_POLICY, limit as i64], read_chunk)?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    /// Published chunks whose embedding was computed with an older passage prefix. They are
    /// still found by their old embedding until the background embeds them again.
    pub fn vector_rebuild_pending(&self) -> Result<usize> {
        let count: i64 = self.connection.prepare_cached(VECTOR_REBUILD_PENDING_SQL)?.query_row([crate::embedding::VECTOR_POLICY], |row| row.get(0))?;
        Ok(count as usize)
    }

    /// Published chunks to embed again with the current passage prefix, oldest first.
    pub fn stale_vector_chunks(&self, limit: usize) -> Result<Vec<Chunk>> {
        let mut statement = self.connection.prepare("SELECT c.id,c.version_id,v.source_id,v.kind,v.revision,v.title,v.project,v.tags,c.text,c.location,c.vector,v.applicability,c.section_path
            FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.vector_policy<?1 AND c.indexed=1 AND v.state='ready' ORDER BY c.id LIMIT ?2")?;
        Ok(statement.query_map(params![crate::embedding::VECTOR_POLICY, limit as i64], read_chunk)?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    /// Writes the analysed full-text row of a chunk and records the tokenizer policy. The
    /// title field also holds the passage's metadata: the applicability and tags of an
    /// experience, the heading path of a document section.
    pub fn write_fts(connection: &Connection, lexicon: &Lexicon, chunk: &Chunk) -> Result<()> {
        let mut fields = vec![chunk.title.as_str()];
        if chunk.kind == "experience" {
            fields.push(&chunk.applicability);
            fields.extend(chunk.tags.iter().map(String::as_str));
        } else if let Some(path) = &chunk.section_path { fields.extend(path.iter().map(String::as_str)); }
        // The separator is no token to FTS5 but keeps coverage phrases inside one field.
        let title = fields.into_iter().map(|field| lexical::index_text(lexicon, field)).filter(|field| !field.is_empty()).collect::<Vec<_>>().join(" \u{1} ");
        connection.execute("INSERT OR REPLACE INTO kb_fts(rowid,title,body) VALUES(?1,?2,?3)",
            params![chunk.id, title, lexical::index_text(lexicon, &chunk.text)])?;
        connection.execute("UPDATE kb_chunks SET fts_policy=?2 WHERE id=?1", params![chunk.id, lexical::TOKENIZER_POLICY])?;
        Ok(())
    }

    pub fn jobs(&self, id: Option<&str>) -> Result<Vec<ImportJob>> {
        let mut statement = self.connection.prepare("SELECT id,source_id,filename,state,completed,total,error,created_at_ms,updated_at_ms FROM kb_jobs WHERE (?1 IS NULL OR id=?1) ORDER BY created_at_ms DESC LIMIT 100")?;
        let jobs = statement.query_map([id], |row| Ok(ImportJob {
            id: row.get(0)?, document_id: row.get(1)?, filename: row.get(2)?, state: row.get(3)?,
            completed_chunks: row.get::<_, i64>(4)? as usize, total_chunks: row.get::<_, i64>(5)? as usize,
            error: row.get(6)?, created_at_ms: row.get(7)?, updated_at_ms: row.get(8)?,
        }))?.collect::<std::result::Result<Vec<_>, _>>()?;
        if id.is_some() && jobs.is_empty() { return Err(Error::NotFound(id.unwrap_or_default().into())); }
        Ok(jobs)
    }

    pub fn retry(&self, id: &str) -> Result<()> {
        let transaction = self.connection.unchecked_transaction()?;
        let count = transaction.execute("UPDATE kb_jobs SET state=CASE WHEN version_id IS NULL THEN 'queued' ELSE 'embedding' END,error=NULL,updated_at_ms=?2 WHERE id=?1 AND state='failed'", params![id, now_ms()])?;
        if count == 0 { return Err(Error::Invalid("Only failed import jobs can be retried".into())); }
        // Chunk text and embeddings were kept; the job indexes them again before publishing.
        transaction.execute("UPDATE kb_versions SET state='staging' WHERE id=(SELECT version_id FROM kb_jobs WHERE id=?1) AND state='failed'", [id])?;
        transaction.commit()?;
        Ok(())
    }

    /// Marks the job failed. Its unpublished version becomes `failed`, so background cleanup
    /// removes the chunks it had already added to the vector and full-text indexes.
    pub fn fail_job(&self, id: &str, error: &str) -> Result<()> {
        let transaction = self.connection.unchecked_transaction()?;
        transaction.execute("UPDATE kb_jobs SET state='failed',error=?2,updated_at_ms=?3 WHERE id=?1 AND state NOT IN ('ready','cancelled')", params![id, error, now_ms()])?;
        transaction.execute("UPDATE kb_versions SET state='failed' WHERE id=(SELECT version_id FROM kb_jobs WHERE id=?1 AND state='failed') AND state='staging'", [id])?;
        transaction.commit()?;
        Ok(())
    }

    pub fn pending(&self) -> Result<usize> {
        let count: i64 = self.connection.prepare_cached(PENDING_SQL)?.query_row([], |row| row.get(0))?;
        Ok(count as usize)
    }

    pub fn active(&self, chunk: &Chunk) -> Result<bool> {
        if chunk.kind == "experience" {
            return Ok(self.connection.query_row("SELECT revision FROM experiences WHERE id=?1", [&chunk.source_id], |row| unsigned(row, 0)).optional()? == Some(chunk.revision));
        }
        let version: Option<String> = self.connection.query_row("SELECT version_id FROM kb_documents WHERE id=?1", [&chunk.source_id], |row| row.get(0)).optional()?;
        Ok(version.as_deref() == Some(chunk.version.as_str()))
    }

    pub fn chunk(&self, id: i64) -> Result<Option<Chunk>> {
        self.connection.query_row("SELECT c.id,c.version_id,v.source_id,v.kind,v.revision,v.title,v.project,v.tags,c.text,c.location,c.vector,v.applicability,c.section_path FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.id=?1 AND v.state='ready'", [id], read_chunk).optional().map_err(Error::from)
    }

    /// Loads published chunks with their current-version status in one query. Embeddings are
    /// not read; chunk text is read only when `text` is set.
    pub fn chunks(&self, ids: &[i64], text: bool) -> Result<std::collections::HashMap<i64, (Chunk, bool)>> {
        self.load_chunks(ids, text, false)
    }

    /// Like `chunks` with text, and also reads each chunk's embedding.
    pub fn chunks_with_vectors(&self, ids: &[i64]) -> Result<std::collections::HashMap<i64, (Chunk, bool)>> {
        self.load_chunks(ids, true, true)
    }

    fn load_chunks(&self, ids: &[i64], text: bool, vector: bool) -> Result<std::collections::HashMap<i64, (Chunk, bool)>> {
        if ids.is_empty() { return Ok(Default::default()); }
        let mut statement = self.connection.prepare_cached(&load_sql(text, vector))?;
        let rows = statement.query_map([serde_json::to_string(ids)?], |row| Ok((read_chunk(row)?, row.get::<_, bool>(13)?)))?;
        let mut chunks = std::collections::HashMap::with_capacity(ids.len());
        for row in rows { let (chunk, active) = row?; chunks.insert(chunk.id, (chunk, active)); }
        Ok(chunks)
    }

    /// Whether the title, complete text, applicability or tags of a source version contain
    /// every lowercase ASCII anchor.
    pub fn version_contains(&self, version: &str, anchors: &[String]) -> Result<bool> {
        // SQLite lower() folds ASCII only, matching the anchors' ASCII case folding.
        Ok(self.connection.query_row("SELECT NOT EXISTS(SELECT 1 FROM json_each(?2) a WHERE instr(lower(v.title),a.value)=0 AND instr(lower(v.body),a.value)=0
            AND instr(lower(v.applicability),a.value)=0 AND instr(lower(v.tags),a.value)=0) FROM kb_versions v WHERE v.id=?1",
            params![version, serde_json::to_string(anchors)?], |row| row.get(0)).optional()?.unwrap_or(false))
    }

    pub fn pending_chunks(&self, version: &str, limit: usize) -> Result<Vec<Chunk>> {
        let mut statement = self.connection.prepare("SELECT c.id,c.version_id,v.source_id,v.kind,v.revision,v.title,v.project,v.tags,c.text,c.location,c.vector,v.applicability,c.section_path FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.version_id=?1 AND c.indexed=0 ORDER BY c.id LIMIT ?2")?;
        Ok(statement.query_map(params![version, limit as i64], read_chunk)?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    /// Full-text candidates in BM25 order with the IDF-weighted share of the query's
    /// content units each one contains (title and text). In keyword mode every candidate
    /// contains every word.
    pub fn lexical(&self, request: &RetrieveRequest, limit: usize) -> Result<Vec<LexicalCandidate>> {
        let analysis = self.analysis(&request.query)?;
        let (expression, units) = lexical_query(request, &analysis);
        if expression.is_empty() { return Ok(Vec::new()); }
        let rows = self.lexical_rows(&expression, request, limit)?;
        if rows.is_empty() { return Ok(Vec::new()); }
        let anchors = lexical::identifier_anchors(&request.query);
        let anchor_units: Vec<&lexical::Unit> = units.iter().filter(|unit| unit.identifier && anchors.contains(&unit.literal)).collect();
        let weights = self.unit_weights(units)?;
        let total: f64 = weights.iter().sum();
        Ok(rows.into_iter().map(|(id, title, body)| {
            // The separator keeps phrases from spanning the title and the text.
            let tokens: Vec<&str> = title.split(' ').chain(std::iter::once("\u{1}")).chain(body.split(' ')).collect();
            let matched: f64 = units.iter().zip(&weights).filter(|(unit, _)| unit.found_in(&tokens)).map(|(_, weight)| weight).sum();
            let anchored = !anchor_units.is_empty() && anchor_units.iter().all(|unit| unit.found_in(&tokens));
            LexicalCandidate { id, coverage: if total > 0.0 { matched / total } else { 0.0 }, anchored }
        }).collect())
    }

    /// Full-text candidates of a MATCH expression: chunk id, analysed title and text.
    fn lexical_rows(&self, expression: &str, request: &RetrieveRequest, limit: usize) -> Result<Vec<(i64, String, String)>> {
        let mut statement = self.connection.prepare_cached(LEXICAL_SQL)?;
        let rows = statement.query_map(self.lexical_parameters(expression, request, limit)?,
            |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?)))?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    /// Diagnostics (examples/lexical_plan.rs): the full-text query `lexical` runs for a
    /// request, or `sql` with the same parameters, and SQLite's plans for it and for loading
    /// chunks.
    #[doc(hidden)]
    pub fn explain_lexical(&self, request: &RetrieveRequest, sql: Option<&str>) -> Result<LexicalPlan> {
        let analysis = self.analysis(&request.query)?;
        let (expression, units) = lexical_query(request, &analysis);
        let sql = sql.unwrap_or(LEXICAL_SQL);
        let plan = if expression.is_empty() { Vec::new() } else { self.query_plan(sql, self.lexical_parameters(&expression, request, 100)?)? };
        let load_plan = self.query_plan(&load_sql(true, true), ["[1,2,3]"])?;
        Ok(LexicalPlan { units: units.iter().map(lexical::Unit::phrase).collect(), expression, sql: sql.into(), plan, load_plan })
    }

    /// Diagnostics (examples/lexical_plan.rs): SQLite's plans for the counts of pending
    /// background work.
    #[doc(hidden)]
    pub fn explain_status(&self) -> Result<Vec<(&'static str, Vec<String>)>> {
        Ok(vec![("pending", self.query_plan(PENDING_SQL, [])?),
            ("rebuild_pending", self.query_plan(REBUILD_PENDING_SQL, [lexical::TOKENIZER_POLICY])?),
            ("vector_rebuild_pending", self.query_plan(VECTOR_REBUILD_PENDING_SQL, [crate::embedding::VECTOR_POLICY])?)])
    }

    /// Runs a full-text candidate query with the parameters of `lexical`; diagnostics only.
    #[doc(hidden)]
    pub fn run_lexical_sql(&self, sql: &str, expression: &str, request: &RetrieveRequest, limit: usize) -> Result<Vec<i64>> {
        let mut statement = self.connection.prepare_cached(sql)?;
        let rows = statement.query_map(self.lexical_parameters(expression, request, limit)?, |row| row.get(0))?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    fn lexical_parameters(&self, expression: &str, request: &RetrieveRequest, limit: usize) -> Result<LexicalParameters> {
        Ok((expression.to_owned(), request.filter.project.clone(), request.kind.clone(), serde_json::to_string(&request.filter.tags)?, limit as i64))
    }

    /// `EXPLAIN QUERY PLAN` of a statement, one line per step, indented by depth.
    fn query_plan(&self, sql: &str, parameters: impl rusqlite::Params) -> Result<Vec<String>> {
        let mut statement = self.connection.prepare(&format!("EXPLAIN QUERY PLAN {sql}"))?;
        let steps = statement.query_map(parameters, |row| Ok((row.get::<_, i64>(0)?, row.get::<_, i64>(1)?, row.get::<_, String>(3)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut depth = std::collections::HashMap::new();
        Ok(steps.into_iter().map(|(id, parent, detail)| {
            let level = depth.get(&parent).map_or(0, |level| level + 1);
            depth.insert(id, level);
            format!("{}{detail}", "  ".repeat(level))
        }).collect())
    }

    /// Content units of a query with the number of indexed passages containing each one.
    #[doc(hidden)]
    pub fn unit_frequencies(&self, query: &str) -> Result<Vec<(String, i64)>> {
        let analysis = self.analysis(query)?;
        let mut statement = self.connection.prepare_cached("SELECT count(*) FROM kb_fts WHERE kb_fts MATCH ?1")?;
        analysis.units.iter().map(|unit| Ok((unit.phrase(), statement.query_row([unit.phrase()], |row| row.get(0))?))).collect()
    }

    /// The query's content units, with English compounds matched both ways
    /// (`lexical::compounds`) against the indexed words.
    fn analysis(&self, query: &str) -> Result<lexical::Analysis> {
        let mut analysis = lexical::analyze(&*self.lexicon()?, query);
        let mut occurs = |tokens: &[String]| -> Result<bool> {
            Ok(self.document_frequencies(&[lexical::Unit { tokens: tokens.to_vec(), ..Default::default() }])?[0] > 0)
        };
        lexical::compounds(&mut analysis, query, &mut occurs)?;
        Ok(analysis)
    }

    /// BM25 inverse document frequency of each unit over the indexed passages.
    fn unit_weights(&self, units: &[lexical::Unit]) -> Result<Vec<f64>> {
        let passages = self.connection.query_row("SELECT chunks FROM kb_stats WHERE id=1", [], |row| row.get::<_, i64>(0)).optional()?.unwrap_or(0).max(1) as f64;
        Ok(self.document_frequencies(units)?.into_iter().map(|frequency| {
            let frequency = (frequency as f64).min(passages);
            (1.0 + (passages - frequency + 0.5) / (frequency + 0.5)).ln()
        }).collect())
    }

    /// Full-text rows containing each unit (as a phrase, in the title or the text), counted
    /// once per unit and state of the full-text index.
    fn document_frequencies(&self, units: &[lexical::Unit]) -> Result<Vec<i64>> {
        let structure: Option<Vec<u8>> = self.connection.prepare_cached("SELECT block FROM kb_fts_data WHERE id=10")?.query_row([], |row| row.get(0)).optional()?;
        let mut cache = self.frequencies.borrow_mut();
        if cache.structure != structure || cache.counts.len() >= FREQUENCY_CACHE_UNITS {
            cache.structure = structure;
            cache.counts.clear();
        }
        let mut statement = self.connection.prepare_cached("SELECT count(*) FROM kb_fts WHERE kb_fts MATCH ?1")?;
        units.iter().map(|unit| {
            let phrase = unit.phrase();
            if let Some(count) = cache.counts.get(&phrase) { return Ok(*count); }
            let count: i64 = statement.query_row([&phrase], |row| row.get(0))?;
            cache.misses += 1;
            cache.counts.insert(phrase, count);
            Ok(count)
        }).collect()
    }

    /// Evidence from the chunk alone; `describe` adds what the source row holds. The excerpt is
    /// the chunk itself; neighbouring text is returned only on request (context).
    pub fn evidence(&self, chunk: Chunk, relevance: f64, similarity: Option<f64>) -> Evidence {
        Evidence { excerpt_truncated: false, citation: 0, chunk_id: chunk.id, source_id: chunk.source_id, kind: chunk.kind,
            revision: chunk.revision, title: chunk.title, project: chunk.project, tags: chunk.tags, excerpt: chunk.text,
            location: chunk.location, relevance, relative_score: None, semantic_similarity: similarity, score: None, sources: Vec::new(),
            applicability: Some(chunk.applicability).filter(|text| !text.is_empty()), score_reason: None,
            updated_at_ms: None, section_path: chunk.section_path.filter(|path| !path.is_empty()), context: None, duplicates: Vec::new(),
            rerank_score: None }
    }

    /// Adds the score, cited sources, score reason and update time of the hit's source.
    pub fn describe(&self, hit: &mut Evidence) -> Result<()> {
        if hit.kind == "experience" {
            let row = self.connection.prepare_cached("SELECT score,sources,score_reason,updated_at_ms FROM experiences WHERE id=?1")?.query_row([&hit.source_id],
                |row| Ok((row.get::<_, Option<u8>>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?, row.get::<_, Option<i64>>(3)?))).optional()?;
            if let Some((score, sources, reason, updated)) = row {
                hit.score = score;
                hit.sources = serde_json::from_str(&sources)?;
                hit.score_reason = Some(reason).filter(|text| !text.is_empty());
                hit.updated_at_ms = updated;
            }
        } else {
            hit.updated_at_ms = self.connection.prepare_cached("SELECT updated_at_ms FROM kb_documents WHERE id=?1")?.query_row([&hit.source_id], |row| row.get(0)).optional()?;
        }
        Ok(())
    }

    /// Up to `before` chunks preceding chunk `first` and `after` chunks following chunk `last`
    /// in one source version, in document order. Each passage is cut where the next one (or
    /// `range`, the text already shown) begins, so no text is repeated. The flags tell whether
    /// further chunks exist beyond the returned ones.
    pub fn neighbours(&self, version: &str, first: i64, last: i64, range: &Location, before: usize, after: usize) -> Result<(EvidenceContext, bool, bool)> {
        let rows = |sql: &str, id: i64, count: usize| -> Result<Vec<(i64, String, Location)>> {
            if count == 0 { return Ok(Vec::new()); }
            let mut statement = self.connection.prepare_cached(sql)?;
            let rows = statement.query_map(params![version, id, count as i64 + 1], |row| {
                let location: String = row.get(2)?;
                Ok((row.get(0)?, row.get(1)?, parse_json(&location)?))
            })?;
            Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
        };
        let preceding = rows("SELECT id,text,location FROM kb_chunks WHERE version_id=?1 AND id<?2 ORDER BY id DESC LIMIT ?3", first, before)?;
        let following = rows("SELECT id,text,location FROM kb_chunks WHERE version_id=?1 AND id>?2 ORDER BY id LIMIT ?3", last, after)?;
        let (more_before, more_after) = (preceding.len() > before, following.len() > after);
        let mut context = EvidenceContext::default();
        let mut boundary = range.start;
        for (id, text, location) in preceding.into_iter().take(before) {
            let end = location.end.min(boundary);
            if end > location.start && let Some(part) = text.get(..end - location.start) {
                context.before.push(Passage { chunk_id: id, text: part.to_owned(), location: Location { end, ..location.clone() } });
            }
            boundary = boundary.min(location.start);
        }
        context.before.reverse();
        let mut boundary = range.end;
        for (id, text, location) in following.into_iter().take(after) {
            let start = location.start.max(boundary);
            if start < location.end && let Some(part) = text.get(start - location.start..) {
                context.after.push(Passage { chunk_id: id, text: part.to_owned(), location: Location { start, ..location.clone() } });
            }
            boundary = boundary.max(location.end);
        }
        Ok((context, more_before, more_after))
    }

    /// A chunk of the current version of its source with up to `before`/`after` neighbours.
    pub fn context(&self, chunk_id: i64, before: usize, after: usize) -> Result<ContextPage> {
        if before > MAX_CONTEXT_CHUNKS || after > MAX_CONTEXT_CHUNKS { return Err(Error::Invalid(format!("before and after must be 0..={MAX_CONTEXT_CHUNKS}"))); }
        let Some((chunk, true)) = self.chunks(&[chunk_id], true)?.remove(&chunk_id)
            else { return Err(Error::NotFound(format!("chunk {chunk_id} is not part of the current version of a source"))) };
        let (context, more_before, more_after) = self.neighbours(&chunk.version, chunk.id, chunk.id, &chunk.location, before, after)?;
        Ok(ContextPage { source_id: chunk.source_id, kind: chunk.kind, revision: chunk.revision, title: chunk.title, project: chunk.project, tags: chunk.tags,
            chunk: Passage { chunk_id: chunk.id, text: chunk.text, location: chunk.location }, before: context.before, after: context.after, more_before, more_after })
    }

    pub fn documents(&self, filter: &Filter, offset: usize, limit: usize) -> Result<Vec<Document>> {
        if !(1..=100).contains(&limit) || offset > i64::MAX as usize { return Err(Error::Invalid("Invalid document page".into())); }
        let mut statement = self.connection.prepare("SELECT d.id,v.title,v.project,v.tags,v.revision,v.filename,v.media_type,v.sha256,v.text_bytes,v.chunk_count,d.created_at_ms,d.updated_at_ms
            FROM kb_documents d JOIN kb_versions v ON v.id=d.version_id WHERE (?1 IS NULL OR v.project=?1)
            AND NOT EXISTS(SELECT 1 FROM json_each(?2) t WHERE t.value NOT IN (SELECT value FROM json_each(v.tags))) ORDER BY d.updated_at_ms DESC,d.id LIMIT ?3 OFFSET ?4")?;
        Ok(statement.query_map(params![filter.project, serde_json::to_string(&filter.tags)?, limit as i64, offset as i64], read_document)?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn experience_summaries(&self, filter: &Filter, offset: usize, limit: usize) -> Result<serde_json::Value> {
        if !(1..=100).contains(&limit) || offset > i64::MAX as usize { return Err(Error::Invalid("Invalid experience page".into())); }
        let mut statement = self.connection.prepare("SELECT e.id,e.title,e.project,e.tags,e.score,e.revision,e.updated_at_ms,substr(e.body,1,160) FROM experiences e WHERE (?1 IS NULL OR e.project=?1) AND NOT EXISTS(SELECT 1 FROM json_each(?2) t WHERE t.value NOT IN (SELECT value FROM json_each(e.tags))) ORDER BY e.created_at_ms DESC,e.id LIMIT ?3 OFFSET ?4")?;
        let rows = statement.query_map(params![filter.project, serde_json::to_string(&filter.tags)?, limit as i64, offset as i64], |row| {
            let tags: String = row.get(3)?;
            let tags: Vec<String> = parse_json(&tags)?;
            Ok(serde_json::json!({"id":row.get::<_,String>(0)?,"title":row.get::<_,String>(1)?,"project":row.get::<_,String>(2)?,
                "tags":tags,"score":row.get::<_,Option<u8>>(4)?,"revision":unsigned(row,5)?,"updated_at_ms":row.get::<_,i64>(6)?,"excerpt":row.get::<_,String>(7)?}))
        })?.collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(serde_json::Value::Array(rows))
    }

    pub fn document(&self, id: &str, offset: usize) -> Result<DocumentPage> {
        validate_id(id)?;
        let document = self.connection.query_row("SELECT d.id,v.title,v.project,v.tags,v.revision,v.filename,v.media_type,v.sha256,v.text_bytes,v.chunk_count,d.created_at_ms,d.updated_at_ms FROM kb_documents d JOIN kb_versions v ON v.id=d.version_id WHERE d.id=?1", [id], read_document).optional()?.ok_or_else(|| Error::NotFound(id.into()))?;
        if offset > document.text_bytes { return Err(Error::Invalid("Offset is outside the document".into())); }
        // Read one bounded byte window; do not deserialize the whole long document per page.
        let (rowid, locations): (i64, String) = self.connection.query_row("SELECT v.rowid,v.locations FROM kb_versions v JOIN kb_documents d ON d.version_id=v.id WHERE d.id=?1", [id], |row| Ok((row.get(0)?, row.get(1)?)))?;
        let mut blob = self.connection.blob_open("main", "kb_versions", "body", rowid, true)?;
        blob.seek(SeekFrom::Start(offset as u64))?;
        let mut bytes = Vec::new();
        blob.take((TEXT_PAGE_BYTES + 4) as u64).read_to_end(&mut bytes)?;
        let mut skip = 0;
        while skip < bytes.len() && bytes[skip] & 0xc0 == 0x80 { skip += 1; }
        let mut length = (bytes.len() - skip).min(TEXT_PAGE_BYTES);
        while length > 0 && std::str::from_utf8(&bytes[skip..skip+length]).is_err() { length -= 1; }
        let body = std::str::from_utf8(&bytes[skip..skip+length]).map_err(|_| Error::Internal("Corrupt document UTF-8".into()))?.to_owned();
        let start = offset + skip;
        let end = start + length;
        let locations: Vec<Location> = serde_json::from_str(&locations)?;
        Ok(DocumentPage { next_offset: (end < document.text_bytes).then_some(end), document, body, offset: start,
            locations: locations.into_iter().filter(|loc| loc.end > start && loc.start < end).collect() })
    }

    pub fn original(&self, id: &str) -> Result<(String, String, String)> {
        validate_id(id)?;
        self.connection.query_row("SELECT v.original_path,v.filename,v.media_type FROM kb_versions v JOIN kb_documents d ON d.version_id=v.id WHERE d.id=?1", [id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?))).optional()?.ok_or_else(|| Error::NotFound(id.into()))
    }

    pub fn delete_document(&mut self, id: &str, expected: u64) -> Result<()> {
        let transaction = self.connection.transaction()?;
        let revision: u64 = transaction.query_row("SELECT v.revision FROM kb_documents d JOIN kb_versions v ON d.version_id=v.id WHERE d.id=?1", [id], |row| unsigned(row,0)).optional()?.ok_or_else(|| Error::NotFound(id.into()))?;
        if revision != expected { return Err(Error::Conflict { expected, current: revision }); }
        transaction.execute("DELETE FROM kb_documents WHERE id=?1", [id])?;
        transaction.execute("UPDATE kb_versions SET state='obsolete' WHERE source_id=?1 AND kind='document'", [id])?;
        transaction.execute("UPDATE kb_jobs SET state='cancelled',error='Document deleted',updated_at_ms=?2 WHERE source_id=?1 AND state NOT IN ('ready','cancelled')", params![id, now_ms()])?;
        transaction.commit()?;
        Ok(())
    }

    pub fn conversations(&self) -> Result<Vec<Conversation>> {
        let mut statement = self.connection.prepare("SELECT id,title,created_at_ms,updated_at_ms FROM kb_conversations ORDER BY updated_at_ms DESC LIMIT 100")?;
        Ok(statement.query_map([], |row| Ok(Conversation { id: row.get(0)?, title: row.get(1)?, created_at_ms: row.get(2)?, updated_at_ms: row.get(3)? }))?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn messages(&self, id: &str) -> Result<Vec<Message>> {
        self.message_page(id, None)
    }

    pub fn message_page(&self, id: &str, before: Option<&str>) -> Result<Vec<Message>> {
        validate_id(id)?;
        if !self.connection.query_row("SELECT EXISTS(SELECT 1 FROM kb_conversations WHERE id=?1)", [id], |row| row.get::<_, bool>(0))? { return Err(Error::NotFound(id.into())); }
        if let Some(before) = before {
            validate_id(before)?;
            if !self.connection.query_row("SELECT EXISTS(SELECT 1 FROM kb_messages WHERE conversation_id=?1 AND id=?2)", params![id,before], |row| row.get::<_,bool>(0))? { return Err(Error::NotFound(before.into())); }
        }
        let mut statement = self.connection.prepare("SELECT id,conversation_id,role,body,state,citations,error,created_at_ms FROM (SELECT * FROM kb_messages WHERE conversation_id=?1 AND (?2 IS NULL OR seq<(SELECT seq FROM kb_messages WHERE id=?2)) ORDER BY seq DESC LIMIT 20) ORDER BY seq")?;
        Ok(statement.query_map(params![id,before], |row| {
            let citations: String = row.get(5)?;
            Ok(Message { id: row.get(0)?, conversation_id: row.get(1)?, role: row.get(2)?, body: row.get(3)?, state: row.get(4)?, citations: parse_json(&citations)?, error: row.get(6)?, created_at_ms: row.get(7)? })
        })?.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn prepare_messages(&mut self, request: &AskRequest) -> Result<(String, String, Vec<Message>)> {
        let history = match &request.conversation_id { Some(id) => self.messages(id)?, None => Vec::new() };
        if history.iter().any(|message| message.state == "generating") { return Err(Error::Invalid("This conversation already has a running answer".into())); }
        let id = request.conversation_id.clone().unwrap_or_else(|| uuid::Uuid::now_v7().to_string());
        let answer_id = uuid::Uuid::now_v7().to_string();
        let transaction = self.connection.transaction()?;
        transaction.execute("INSERT INTO kb_conversations(id,title,created_at_ms,updated_at_ms) VALUES(?1,?2,?3,?3) ON CONFLICT(id) DO UPDATE SET updated_at_ms=excluded.updated_at_ms", params![id, request.question.chars().take(60).collect::<String>(), now_ms()])?;
        transaction.execute("INSERT INTO kb_messages(id,conversation_id,role,body,state,citations,created_at_ms) VALUES(?1,?2,'user',?3,'complete','[]',?4)", params![uuid::Uuid::now_v7().to_string(), id, request.question, now_ms()])?;
        transaction.execute("INSERT INTO kb_messages(id,conversation_id,role,body,state,citations,created_at_ms) VALUES(?1,?2,'assistant','','generating','[]',?3)", params![answer_id, id, now_ms()])?;
        transaction.commit()?;
        Ok((id, answer_id, history))
    }

    pub fn finish_message(&self, id: &str, body: &str, citations: &[Evidence], state: &str, error: Option<&str>) -> Result<()> {
        if !matches!(state, "complete" | "failed" | "cancelled") || body.len() > 128 * 1024 { return Err(Error::Invalid("Invalid answer completion".into())); }
        self.connection.execute("UPDATE kb_messages SET body=?2,citations=?3,state=?4,error=?5 WHERE id=?1 AND state='generating'", params![id, body, serde_json::to_string(citations)?, state, error])?;
        Ok(())
    }

    pub fn delete_conversation(&self, id: &str) -> Result<()> {
        if self.messages(id)?.iter().any(|message| message.state == "generating") { return Err(Error::Invalid("Stop the running answer before deleting the conversation".into())); }
        self.connection.execute("DELETE FROM kb_conversations WHERE id=?1", [id])?;
        Ok(())
    }

    pub fn load_settings(paths: &Paths) -> Result<ModelSettings> {
        let path = paths.root.join("model-settings.json");
        if !path.exists() { return Ok(ModelSettings::default()); }
        let settings: ModelSettings = serde_json::from_slice(&std::fs::read(path)?)?;
        settings.validate()?;
        Ok(settings)
    }

    pub fn save_settings(paths: &Paths, mut settings: ModelSettings, clear_key: bool) -> Result<ModelSettings> {
        settings.validate()?;
        if clear_key && !settings.api_key.is_empty() { return Err(Error::Invalid("Choose either a replacement API key or clearing the existing key".into())); }
        if settings.api_key.is_empty() && !clear_key {
            let previous = Self::load_settings(paths)?;
            let origin = |url: &str| reqwest::Url::parse(url).ok().map(|url| url.origin().ascii_serialization());
            if !previous.api_key.is_empty() && origin(&settings.base_url) != origin(&previous.base_url) {
                return Err(Error::Invalid("Changing the model API origin requires a new key or explicitly clearing the previous key".into()));
            }
            settings.api_key = previous.api_key;
        }
        if clear_key { settings.api_key.clear(); }
        settings.validate()?;
        atomic_private(&paths.root.join("model-settings.json"), &serde_json::to_vec_pretty(&settings)?)?;
        Ok(settings)
    }
}

pub fn atomic_private(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let parent = path.parent().ok_or_else(|| Error::Invalid("Path requires a parent directory".into()))?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(bytes)?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|error| Error::Io(error.error))?;
    #[cfg(unix)] std::fs::File::open(parent)?.sync_all()?;
    Ok(())
}

fn parse_json<T: serde::de::DeserializeOwned>(value: &str) -> rusqlite::Result<T> {
    serde_json::from_str(value).map_err(|error| rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(error)))
}

fn read_chunk(row: &rusqlite::Row<'_>) -> rusqlite::Result<Chunk> {
    let tags: String = row.get(7)?;
    let location: String = row.get(9)?;
    let vector: Option<Vec<u8>> = row.get(10)?;
    let section_path: Option<String> = row.get(12)?;
    if vector.as_ref().is_some_and(|bytes| bytes.len() != crate::model::DIMENSIONS * 4) {
        return Err(rusqlite::Error::FromSqlConversionFailure(10, rusqlite::types::Type::Blob,
            Box::new(std::io::Error::new(std::io::ErrorKind::InvalidData, "Corrupt embedding byte length"))));
    }
    Ok(Chunk { id: row.get(0)?, version: row.get(1)?, source_id: row.get(2)?, kind: row.get(3)?, revision: unsigned(row,4)?,
        title: row.get(5)?, project: row.get(6)?, tags: parse_json(&tags)?, text: row.get(8)?, location: parse_json(&location)?,
        vector: vector.map(|bytes| bytes.as_chunks::<4>().0.iter().map(|part| f32::from_le_bytes(*part)).collect()),
        applicability: row.get(11)?, section_path: section_path.map(|path| parse_json(&path)).transpose()? })
}

fn read_document(row: &rusqlite::Row<'_>) -> rusqlite::Result<Document> {
    let tags: String = row.get(3)?;
    Ok(Document { id: row.get(0)?, title: row.get(1)?, project: row.get(2)?, tags: parse_json(&tags)?, revision: unsigned(row,4)?,
        filename: row.get(5)?, media_type: row.get(6)?, sha256: row.get(7)?, text_bytes: row.get::<_, i64>(8)? as usize,
        chunks: row.get::<_, i64>(9)? as usize, created_at_ms: row.get(10)?, updated_at_ms: row.get(11)? })
}

pub fn unsigned(row: &rusqlite::Row<'_>, column: usize) -> rusqlite::Result<u64> {
    u64::try_from(row.get::<_, i64>(column)?).map_err(|error| rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Integer, Box::new(error)))
}

const KB_FTS_LEXICON: &str = "kb_fts_lexicon";

/// Full-text candidates of `lexical`: chunks of current source versions that match the
/// expression and the request's filters, in BM25 order (title weight 3).
///
/// The full-text match drives the join: `CROSS JOIN` keeps that order. With a plain join the
/// planner may start from the versions (by `kb_versions_state`) and their chunks (by
/// `kb_chunks_neighbours`) and run the MATCH again, restricted to one rowid, for every chunk
/// of the corpus. Title and text are read only for the rows within the limit; the inner
/// query computes BM25 and the filters for every match, so the result is the same as
/// filtering all matches and ordering them.
const LEXICAL_SQL: &str = "SELECT r.id,f.title,f.body FROM (SELECT c.id AS id,bm25(kb_fts,3.0,1.0) AS score
    FROM kb_fts CROSS JOIN kb_chunks c ON c.id=kb_fts.rowid CROSS JOIN kb_versions v ON v.id=c.version_id
    WHERE kb_fts MATCH ?1 AND v.state='ready' AND (?2 IS NULL OR v.project=?2) AND (?3 IS NULL OR v.kind=?3)
    AND NOT EXISTS(SELECT 1 FROM json_each(?4) t WHERE t.value NOT IN (SELECT value FROM json_each(v.tags)))
    AND ((v.kind='document' AND EXISTS(SELECT 1 FROM kb_documents d WHERE d.id=v.source_id AND d.version_id=v.id))
      OR (v.kind='experience' AND EXISTS(SELECT 1 FROM experiences e WHERE e.id=v.source_id AND e.revision=v.revision)))
    ORDER BY score,c.id LIMIT ?5) r CROSS JOIN kb_fts f ON f.rowid=r.id ORDER BY r.score,r.id";

/// Counts of pending background work, run by every `retrieve` (for `indexing_pending`) and
/// every background tick. Each join starts from the chunk index of its selective condition
/// (`CROSS JOIN`; `+c.indexed` keeps the planner off `kb_chunks_indexed`, which matches nearly
/// every chunk), so with nothing pending no chunk row is read. With a plain join the planner
/// may visit every chunk of every ready version and read its row.
const PENDING_SQL: &str = "SELECT (SELECT count(*) FROM kb_jobs WHERE state IN ('queued','parsing','embedding','publishing'))+(SELECT count(*) FROM kb_changes)
    +(SELECT count(*) FROM kb_chunks c CROSS JOIN kb_versions v ON v.id=c.version_id WHERE c.indexed=0 AND v.state='ready')
    +(SELECT count(*) FROM metadata WHERE key='knowledge_index_maintenance' AND value IN ('queued','running'))";
const REBUILD_PENDING_SQL: &str = "SELECT count(*) FROM kb_chunks c CROSS JOIN kb_versions v ON v.id=c.version_id
    WHERE c.fts_policy<?1 AND +c.indexed=1 AND v.state='ready'";
const VECTOR_REBUILD_PENDING_SQL: &str = "SELECT count(*) FROM kb_chunks c CROSS JOIN kb_versions v ON v.id=c.version_id
    WHERE c.vector_policy<?1 AND +c.indexed=1 AND v.state='ready'";

/// Published chunks with their current-version status; `text` and `vector` select whether the
/// chunk text and embedding are read. The chunk ids drive the join (`CROSS JOIN`): with a
/// plain join the planner may scan every ready version and probe `kb_chunks_neighbours`
/// for each requested id.
fn load_sql(text: bool, vector: bool) -> String {
    format!("SELECT c.id,c.version_id,v.source_id,v.kind,v.revision,v.title,v.project,v.tags,{},c.location,{},v.applicability,c.section_path,
        CASE v.kind WHEN 'experience' THEN EXISTS(SELECT 1 FROM experiences e WHERE e.id=v.source_id AND e.revision=v.revision)
          ELSE EXISTS(SELECT 1 FROM kb_documents d WHERE d.id=v.source_id AND d.version_id=v.id) END
        FROM kb_chunks c CROSS JOIN kb_versions v ON v.id=c.version_id WHERE c.id IN (SELECT value FROM json_each(?1)) AND v.state='ready'",
        if text { "c.text" } else { "''" }, if vector { "c.vector" } else { "NULL" })
}

/// The MATCH expression of a request and the content units whose IDF-weighted share a
/// candidate covers. Keyword mode: every content unit; with only stopwords left, every word.
fn lexical_query<'a>(request: &RetrieveRequest, analysis: &'a lexical::Analysis) -> (String, &'a [lexical::Unit]) {
    if request.keyword { (analysis.all_expression(), if analysis.units.is_empty() { &analysis.literal_units } else { &analysis.units }) }
    else { (analysis.any_expression(), &analysis.units) }
}

/// Parameters of the full-text candidate query: MATCH expression, project, kind, tags JSON
/// and limit.
type LexicalParameters = (String, Option<String>, Option<String>, String, i64);

/// Diagnostics of the full-text candidate query: the request's content units, its MATCH
/// expression, the SQL and SQLite's plans for it and for loading chunks.
#[doc(hidden)]
#[derive(Debug)]
pub struct LexicalPlan { pub units: Vec<String>, pub expression: String, pub sql: String, pub plan: Vec<String>, pub load_plan: Vec<String> }

/// A full-text candidate passage, the weighted share of query units it contains and
/// whether it contains every hard identifier of the query.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LexicalCandidate { pub id: i64, pub coverage: f64, pub anchored: bool }

/// Adds the per-chunk index policy and metadata columns. Additive and idempotent like the
/// query log migration; the policy defaults mark existing rows for a background rebuild of
/// their full-text row and embedding. Applicability and heading paths of existing versions
/// are filled here, once. The upgrade snapshot is taken by the legacy store, which opens
/// the database first.
fn migrate_index_columns(connection: &Connection) -> Result<()> {
    let columns = |table: &str| -> Result<Vec<String>> {
        let mut statement = connection.prepare(&format!("SELECT name FROM pragma_table_info('{table}')"))?;
        Ok(statement.query_map([], |row| row.get::<_, String>(0))?.collect::<std::result::Result<Vec<_>, _>>()?)
    };
    let (chunk_columns, version_columns) = (columns("kb_chunks")?, columns("kb_versions")?);
    let transaction = connection.unchecked_transaction()?;
    for (table, existing, column, definition) in [("kb_chunks", &chunk_columns, "fts_policy", "INTEGER NOT NULL DEFAULT 0"),
        ("kb_chunks", &chunk_columns, "vector_policy", "INTEGER NOT NULL DEFAULT 1"), ("kb_chunks", &chunk_columns, "section_path", "TEXT"),
        ("kb_versions", &version_columns, "applicability", "TEXT NOT NULL DEFAULT ''")] {
        if !existing.iter().any(|name| name == column) {
            transaction.execute_batch(&format!("ALTER TABLE {table} ADD COLUMN {column} {definition}"))?;
        }
    }
    transaction.execute_batch("CREATE INDEX IF NOT EXISTS kb_chunks_fts_policy ON kb_chunks(fts_policy);
        CREATE INDEX IF NOT EXISTS kb_chunks_vector_policy ON kb_chunks(vector_policy);")?;
    if !version_columns.iter().any(|name| name == "applicability") {
        // Versions of earlier revisions are never published again; only current ones matter.
        transaction.execute("UPDATE kb_versions SET applicability=coalesce((SELECT e.applicability FROM experiences e
            WHERE e.id=kb_versions.source_id AND e.revision=kb_versions.revision),'') WHERE kind='experience'", [])?;
    }
    if !chunk_columns.iter().any(|name| name == "section_path") {
        let versions: Vec<String> = {
            let mut statement = transaction.prepare("SELECT id FROM kb_versions WHERE kind='document' AND media_type='text/markdown' AND state!='obsolete'")?;
            statement.query_map([], |row| row.get(0))?.collect::<std::result::Result<_, _>>()?
        };
        for version in versions {
            let (body, locations): (String, String) = transaction.query_row("SELECT body,locations FROM kb_versions WHERE id=?1", [&version], |row| Ok((row.get(0)?, row.get(1)?)))?;
            let locations: Vec<Location> = serde_json::from_str(&locations)?;
            let paths = super::ingest::section_paths(&body, &locations);
            let chunks: Vec<(i64, String)> = {
                let mut statement = transaction.prepare("SELECT id,location FROM kb_chunks WHERE version_id=?1")?;
                statement.query_map([&version], |row| Ok((row.get(0)?, row.get(1)?)))?.collect::<std::result::Result<_, _>>()?
            };
            for (id, location) in chunks {
                let location: Location = serde_json::from_str(&location)?;
                let index = locations.partition_point(|section| section.start <= location.start).saturating_sub(1);
                let path = paths.get(index).cloned().unwrap_or_default();
                transaction.execute("UPDATE kb_chunks SET section_path=?2 WHERE id=?1", params![id, serde_json::to_string(&path)?])?;
            }
        }
    }
    transaction.commit()?;
    Ok(())
}

// Additive and idempotent, like the index migration in open(): no schema version change.
const QUERY_LOG_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS query_log.kb_query_log(
 id INTEGER PRIMARY KEY AUTOINCREMENT,created_at_ms INTEGER NOT NULL,command TEXT NOT NULL,mode TEXT NOT NULL,
 query TEXT NOT NULL,filter TEXT NOT NULL,kind TEXT,request_limit INTEGER NOT NULL,hit_count INTEGER NOT NULL,
 hits TEXT NOT NULL,elapsed_ms INTEGER NOT NULL,policy TEXT NOT NULL,degraded INTEGER NOT NULL DEFAULT 0,
 degraded_reason TEXT,index_stale INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS query_log.kb_query_log_time ON kb_query_log(created_at_ms);";

/// A completed search or retrieve call. Only successful calls are recorded.
struct QueryRecord<'a> {
    command: &'static str,
    mode: &'a str,
    query: &'a str,
    filter: &'a Filter,
    kind: Option<&'a str>,
    limit: usize,
    hits: Vec<QueryLogHit>,
    elapsed_ms: u64,
    policy: &'a str,
    degraded: bool,
    degraded_reason: Option<&'a str>,
    index_stale: bool,
}

impl KnowledgeDb {
    /// Records a legacy experience search. Returns false when the log is disabled.
    pub fn log_search(&self, request: &crate::model::SearchRequest, result: &crate::model::SearchResult) -> Result<bool> {
        let settings = query_log_settings(&self.connection)?;
        if !settings.enabled { return Ok(false); }
        let mode = match request.mode { crate::model::SearchMode::Hybrid => "hybrid", crate::model::SearchMode::Semantic => "semantic", crate::model::SearchMode::Keyword => "keyword" };
        let hits = result.hits.iter().map(|hit| QueryLogHit { source_id: hit.experience.id.clone(), kind: "experience".into(),
            revision: hit.experience.revision, chunk_id: None, start: hit.excerpt_start, end: hit.excerpt_end }).collect();
        self.write_query_log(&QueryRecord { command: "search", mode, query: &request.query, filter: &request.filter, kind: None, limit: request.limit,
            hits, elapsed_ms: result.elapsed_ms, policy: crate::embedding::RETRIEVAL_POLICY,
            degraded: false, degraded_reason: None, index_stale: false }, &settings)?;
        Ok(true)
    }

    /// Records a unified retrieval. `mode` names internal callers (question answering);
    /// otherwise it is keyword, exact or default from the request.
    pub fn log_retrieval(&self, request: &RetrieveRequest, retrieval: &Retrieval, mode: Option<&str>) -> Result<bool> {
        let settings = query_log_settings(&self.connection)?;
        if !settings.enabled { return Ok(false); }
        let mode = mode.unwrap_or(if request.keyword { "keyword" } else if request.exact { "exact" } else { "default" });
        let hits = retrieval.hits.iter().map(|hit| QueryLogHit { source_id: hit.source_id.clone(), kind: hit.kind.clone(),
            revision: hit.revision, chunk_id: Some(hit.chunk_id), start: hit.location.start, end: hit.location.end }).collect();
        // Degraded is the response's own flag: part of the retrieval could not run (missing
        // model, unusable vector index, query truncated to the model window).
        // Index staleness is separate: published content was waiting for the unified index,
        // so it could not be returned. Pending imports and routine index maintenance are not stale.
        let index_stale = self.connection.query_row("SELECT EXISTS(SELECT 1 FROM kb_changes)
            OR EXISTS(SELECT 1 FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.indexed=0 AND v.state='ready')", [], |row| row.get(0))?;
        self.write_query_log(&QueryRecord { command: "retrieve", mode, query: &request.query, filter: &request.filter, kind: request.kind.as_deref(),
            limit: request.limit, hits, elapsed_ms: retrieval.elapsed_ms, policy: &retrieval.policy,
            degraded: retrieval.degraded, degraded_reason: retrieval.degraded_reason.as_deref(), index_stale }, &settings)?;
        Ok(true)
    }

    fn write_query_log(&self, record: &QueryRecord<'_>, settings: &QueryLogSettings) -> Result<()> {
        // Touches only the attached log database, never the main knowledge database.
        let transaction = self.connection.unchecked_transaction()?;
        transaction.execute("INSERT INTO query_log.kb_query_log(created_at_ms,command,mode,query,filter,kind,request_limit,hit_count,hits,elapsed_ms,policy,degraded,degraded_reason,index_stale) VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            params![now_ms(), record.command, record.mode, record.query, serde_json::to_string(record.filter)?, record.kind, record.limit as i64,
                record.hits.len() as i64, serde_json::to_string(&record.hits)?, i64::try_from(record.elapsed_ms).unwrap_or(i64::MAX), record.policy, record.degraded,
                record.degraded_reason, record.index_stale])?;
        prune_query_log(&transaction, settings)?;
        transaction.commit()?;
        Ok(())
    }

    /// Newest first. Reading never prunes or otherwise modifies the log.
    pub fn query_log(&self, request: &QueryLogRequest) -> Result<QueryLogPage> {
        request.validate()?;
        let filter = "(?1=0 OR hit_count=0) AND (?2 IS NULL OR command=?2)";
        let total: i64 = self.connection.query_row(&format!("SELECT count(*) FROM query_log.kb_query_log WHERE {filter}"), params![request.zero_hits, request.command], |row| row.get(0))?;
        let mut statement = self.connection.prepare(&format!("SELECT id,created_at_ms,command,mode,query,filter,kind,request_limit,hit_count,hits,elapsed_ms,policy,degraded,degraded_reason,index_stale
            FROM query_log.kb_query_log WHERE {filter} AND (?3 IS NULL OR id<?3) ORDER BY id DESC LIMIT ?4"))?;
        let mut entries = statement.query_map(params![request.zero_hits, request.command, request.before, request.limit as i64 + 1], read_query_log)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let next_before = if entries.len() > request.limit { entries.truncate(request.limit); entries.last().map(|entry| entry.id) } else { None };
        Ok(QueryLogPage { settings: query_log_settings(&self.connection)?, total: total as usize, entries, next_before })
    }

    /// Local-only settings change; shrinking limits takes effect immediately. Settings are
    /// kept in the main metadata table so that deleting the log file never re-enables it.
    pub fn update_query_log_settings(&self, update: &QueryLogSettingsUpdate) -> Result<QueryLogStatus> {
        update.validate()?;
        let mut settings = query_log_settings(&self.connection)?;
        if let Some(enabled) = update.enabled { settings.enabled = enabled; }
        if let Some(days) = update.retention_days { settings.retention_days = days; }
        if let Some(count) = update.max_entries { settings.max_entries = count; }
        let transaction = self.connection.unchecked_transaction()?;
        for (key, value) in [("query_log_enabled", u8::from(settings.enabled).to_string()), ("query_log_retention_days", settings.retention_days.to_string()),
            ("query_log_max_entries", settings.max_entries.to_string())] {
            transaction.execute("INSERT INTO main.metadata(key,value) VALUES(?1,?2) ON CONFLICT(key) DO UPDATE SET value=excluded.value", params![key, value])?;
        }
        let mut removed = if update.clear { transaction.execute("DELETE FROM query_log.kb_query_log", [])? } else { 0 };
        removed += prune_query_log(&transaction, &settings)?;
        let stored: i64 = transaction.query_row("SELECT count(*) FROM query_log.kb_query_log", [], |row| row.get(0))?;
        transaction.commit()?;
        Ok(QueryLogStatus { settings, stored_entries: stored as usize, removed_entries: removed })
    }
}

/// Adds columns introduced after the first query log schema to a log file that already exists.
fn migrate_query_log(connection: &Connection) -> Result<()> {
    let mut statement = connection.prepare("SELECT name FROM pragma_table_info('kb_query_log','query_log')")?;
    let columns = statement.query_map([], |row| row.get::<_, String>(0))?.collect::<std::result::Result<Vec<_>, _>>()?;
    for (column, definition) in [("degraded_reason", "TEXT"), ("index_stale", "INTEGER NOT NULL DEFAULT 0")] {
        if !columns.iter().any(|name| name == column) {
            connection.execute_batch(&format!("ALTER TABLE query_log.kb_query_log ADD COLUMN {column} {definition}"))?;
        }
    }
    Ok(())
}

fn query_log_settings(connection: &Connection) -> Result<QueryLogSettings> {
    let mut settings = QueryLogSettings::default();
    let mut statement = connection.prepare_cached("SELECT key,value FROM main.metadata WHERE key IN ('query_log_enabled','query_log_retention_days','query_log_max_entries')")?;
    let rows = statement.query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?;
    for row in rows {
        let (key, value) = row?;
        let invalid = || Error::Internal(format!("Invalid query log setting {key}={value}"));
        match key.as_str() {
            "query_log_enabled" => settings.enabled = match value.as_str() { "1" => true, "0" => false, _ => return Err(invalid()) },
            "query_log_retention_days" => settings.retention_days = value.parse().map_err(|_| invalid())?,
            _ => settings.max_entries = value.parse().map_err(|_| invalid())?,
        }
    }
    Ok(settings)
}

fn prune_query_log(connection: &Connection, settings: &QueryLogSettings) -> Result<usize> {
    let cutoff = now_ms().saturating_sub(i64::from(settings.retention_days) * 86_400_000);
    let expired = connection.execute("DELETE FROM query_log.kb_query_log WHERE created_at_ms<?1", [cutoff])?;
    // Ids have gaps after retention or clearing, so the bound is the newest id beyond the cap, not max(id)-cap.
    // With fewer rows the subquery is NULL and nothing is removed.
    let excess = connection.execute("DELETE FROM query_log.kb_query_log WHERE id<=(SELECT id FROM query_log.kb_query_log ORDER BY id DESC LIMIT 1 OFFSET ?1)", [i64::from(settings.max_entries)])?;
    Ok(expired + excess)
}

fn read_query_log(row: &rusqlite::Row<'_>) -> rusqlite::Result<QueryLogEntry> {
    let filter: String = row.get(5)?;
    let hits: String = row.get(9)?;
    Ok(QueryLogEntry { id: row.get(0)?, created_at_ms: row.get(1)?, command: row.get(2)?, mode: row.get(3)?, query: row.get(4)?,
        filter: parse_json(&filter)?, kind: row.get(6)?, limit: unsigned(row, 7)? as usize, hit_count: unsigned(row, 8)? as usize,
        hits: parse_json(&hits)?, elapsed_ms: unsigned(row, 10)?, policy: row.get(11)?, degraded: row.get(12)?,
        degraded_reason: row.get(13)?, index_stale: row.get(14)? })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::Store;

    /// The candidate query before the join order was fixed: the reference the rewritten
    /// query must reproduce row for row.
    const LEXICAL_SQL_V1: &str = "SELECT c.id,kb_fts.title,kb_fts.body FROM kb_fts JOIN kb_chunks c ON c.id=kb_fts.rowid JOIN kb_versions v ON v.id=c.version_id
        WHERE kb_fts MATCH ?1 AND v.state='ready' AND (?2 IS NULL OR v.project=?2) AND (?3 IS NULL OR v.kind=?3)
        AND NOT EXISTS(SELECT 1 FROM json_each(?4) t WHERE t.value NOT IN (SELECT value FROM json_each(v.tags)))
        AND ((v.kind='document' AND EXISTS(SELECT 1 FROM kb_documents d WHERE d.id=v.source_id AND d.version_id=v.id))
          OR (v.kind='experience' AND EXISTS(SELECT 1 FROM experiences e WHERE e.id=v.source_id AND e.revision=v.revision)))
        ORDER BY bm25(kb_fts,3.0,1.0),c.id LIMIT ?5";

    /// Chunk loading before the join order was fixed.
    const LOAD_SQL_V1: &str = "SELECT c.id,c.version_id,v.source_id,v.kind,v.revision,v.title,v.project,v.tags,c.text,c.location,c.vector,v.applicability,c.section_path,
        CASE v.kind WHEN 'experience' THEN EXISTS(SELECT 1 FROM experiences e WHERE e.id=v.source_id AND e.revision=v.revision)
          ELSE EXISTS(SELECT 1 FROM kb_documents d WHERE d.id=v.source_id AND d.version_id=v.id) END
        FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.id IN (SELECT value FROM json_each(?1)) AND v.state='ready'";

    struct Random(u64);
    impl Random {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = self.0;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^ (value >> 31)
        }
        fn below(&mut self, bound: usize) -> usize { (self.next() % bound as u64) as usize }
        /// Skewed towards the first words, so some words are common and some rare.
        fn word(&mut self) -> String {
            let bound = self.below(40) + 1;
            format!("w{}", self.below(bound))
        }
        fn text(&mut self, words: usize) -> String { (0..words).map(|_| self.word()).collect::<Vec<_>>().join(" ") }
    }

    fn directory() -> tempfile::TempDir {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
        std::fs::create_dir_all(&root).unwrap();
        tempfile::tempdir_in(root).unwrap()
    }

    /// Documents and experiences with several versions each in every state; the source row
    /// names the current version, which is not always the ready one. Every chunk of a version
    /// that is not staging has a full-text row.
    fn corpus(random: &mut Random) -> (tempfile::TempDir, KnowledgeDb, Vec<i64>) {
        let dir = directory();
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        drop(Store::open(&paths.database()).unwrap());
        let db = KnowledgeDb::open(&paths).unwrap();
        let mut chunks = Vec::new();
        for source in 0..80 {
            let kind = if source % 2 == 0 { "document" } else { "experience" };
            let id = format!("s{source}");
            let project = ["alpha", "beta", ""][random.below(3)];
            let versions = random.below(3) + 1;
            let current = random.below(versions + 1) + 1;
            for revision in 1..=versions {
                let version = format!("{id}-v{revision}");
                let state = ["ready", "ready", "ready", "obsolete", "staging", "failed"][random.below(6)];
                let tags: Vec<&str> = ["red", "green", "blue"].into_iter().filter(|_| random.below(2) == 0).collect();
                db.connection.execute("INSERT INTO kb_versions(id,source_id,kind,revision,title,project,tags,body,state,created_at_ms) VALUES(?1,?2,?3,?4,?5,?6,?7,'',?8,0)",
                    params![version, id, kind, revision as i64, random.text(3), project, serde_json::to_string(&tags).unwrap(), state]).unwrap();
                for _ in 0..random.below(5) + 1 {
                    db.connection.execute("INSERT INTO kb_chunks(version_id,text,location,vector,indexed) VALUES(?1,?2,'{\"start\":0,\"end\":1}',NULL,1)",
                        params![version, random.text(8)]).unwrap();
                    let chunk = db.connection.last_insert_rowid();
                    chunks.push(chunk);
                    if state != "staging" || random.below(2) == 0 {
                        db.connection.execute("INSERT INTO kb_fts(rowid,title,body) VALUES(?1,?2,?3)", params![chunk, random.text(4), random.text(12)]).unwrap();
                    }
                }
            }
            if kind == "document" {
                db.connection.execute("INSERT INTO kb_documents(id,version_id,created_at_ms,updated_at_ms) VALUES(?1,?2,0,0)", params![id, format!("{id}-v{current}")]).unwrap();
            } else {
                db.connection.execute("INSERT INTO experiences(id,title,body,project,tags,applicability,sources,score_reason,revision,created_at_ms,updated_at_ms) VALUES(?1,'','',?2,'[]','','[]','',?3,0,0)",
                    params![id, project, current as i64]).unwrap();
            }
        }
        (dir, db, chunks)
    }

    fn request(random: &mut Random) -> RetrieveRequest {
        let tags: Vec<String> = ["red", "green", "blue"].into_iter().filter(|_| random.below(4) == 0).map(str::to_owned).collect();
        RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: String::new(), filter: Filter { project: [None, None, Some("alpha".to_owned()), Some(String::new())][random.below(4)].clone(), tags },
            kind: [None, None, Some("document".to_owned()), Some("experience".to_owned())][random.below(4)].clone(),
            limit: 10, keyword: false, exact: false, context: 0, rerank: None }
    }

    #[test]
    fn lexical_candidates_match_the_original_query_row_for_row() {
        let mut random = Random(11);
        let (_dir, db, _) = corpus(&mut random);
        let mut compared = 0;
        for round in 0..400 {
            let request = request(&mut random);
            let words: Vec<String> = (0..random.below(6) + 1).map(|_| format!("\"{}\"", random.word())).collect();
            let expression = words.join(if round % 5 == 0 { " AND " } else { " OR " });
            let limit = [1, 3, 10, 100][random.below(4)];
            let expected: Vec<(i64, String, String)> = db.connection.prepare(LEXICAL_SQL_V1).unwrap()
                .query_map(params![expression, request.filter.project, request.kind, serde_json::to_string(&request.filter.tags).unwrap(), limit as i64],
                    |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?))).unwrap().collect::<std::result::Result<_, _>>().unwrap();
            assert_eq!(db.lexical_rows(&expression, &request, limit).unwrap(), expected, "{expression} {:?} {:?} {limit}", request.filter, request.kind);
            compared += expected.len();
        }
        assert!(compared > 2000, "the corpus produced too few candidates: {compared}");
    }

    #[test]
    fn chunk_loading_matches_the_original_query() {
        let mut random = Random(12);
        let (_dir, db, chunks) = corpus(&mut random);
        for _ in 0..100 {
            let mut ids: Vec<i64> = (0..random.below(60) + 1).map(|_| chunks[random.below(chunks.len())]).collect();
            ids.push(i64::MAX);
            let expected: std::collections::BTreeMap<i64, (String, String, bool)> = db.connection.prepare(LOAD_SQL_V1).unwrap()
                .query_map([serde_json::to_string(&ids).unwrap()], |row| Ok((row.get(0)?, (row.get(1)?, row.get(8)?, row.get(13)?)))).unwrap()
                .collect::<std::result::Result<_, _>>().unwrap();
            let loaded: std::collections::BTreeMap<i64, (String, String, bool)> = db.chunks_with_vectors(&ids).unwrap().into_iter()
                .map(|(id, (chunk, current))| (id, (chunk.version, chunk.text, current))).collect();
            assert_eq!(loaded, expected);
        }
    }

    #[test]
    fn pending_counts_match_the_original_queries() {
        let mut random = Random(14);
        let (_dir, db, chunks) = corpus(&mut random);
        let original = |db: &KnowledgeDb| -> (i64, i64, i64) {
            let count = |sql: &str, policy: i64| db.connection.query_row(sql, [policy], |row| row.get::<_, i64>(0)).unwrap();
            (count("SELECT (SELECT count(*) FROM kb_jobs WHERE state IN ('queued','parsing','embedding','publishing'))+(SELECT count(*) FROM kb_changes)+(SELECT count(*) FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.indexed=0 AND v.state='ready')+(SELECT count(*) FROM metadata WHERE key='knowledge_index_maintenance' AND value IN ('queued','running'))+0*?1", 0),
             count("SELECT count(*) FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.fts_policy<?1 AND c.indexed=1 AND v.state='ready'", lexical::TOKENIZER_POLICY),
             count("SELECT count(*) FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE c.vector_policy<?1 AND c.indexed=1 AND v.state='ready'", crate::embedding::VECTOR_POLICY))
        };
        db.connection.execute("UPDATE kb_chunks SET fts_policy=?1,vector_policy=?2", [lexical::TOKENIZER_POLICY, crate::embedding::VECTOR_POLICY]).unwrap();
        assert_eq!((db.rebuild_pending().unwrap() - usize::from(db.lexicon_unapplied().unwrap()), db.vector_rebuild_pending().unwrap()), (0, 0));
        assert_eq!(db.pending().unwrap() as i64, original(&db).0);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..30 {
            for &chunk in &chunks {
                if random.below(4) == 0 {
                    db.connection.execute("UPDATE kb_chunks SET indexed=?2,fts_policy=?3,vector_policy=?4 WHERE id=?1", params![chunk, random.below(5) != 0,
                        lexical::TOKENIZER_POLICY - random.below(2) as i64, crate::embedding::VECTOR_POLICY - random.below(2) as i64]).unwrap();
                }
            }
            let (pending, rebuild, vector) = original(&db);
            assert_eq!(db.pending().unwrap() as i64, pending);
            assert_eq!(db.rebuild_pending().unwrap() as i64 - i64::from(db.lexicon_unapplied().unwrap()), rebuild);
            assert_eq!(db.vector_rebuild_pending().unwrap() as i64, vector);
            seen.insert((pending > 0, rebuild > 0, vector > 0));
        }
        assert!(seen.contains(&(true, true, true)), "{seen:?}");
    }

    #[test]
    fn document_frequencies_are_cached_until_the_full_text_index_changes() {
        let mut random = Random(13);
        let (_dir, db, chunks) = corpus(&mut random);
        let unit = |word: &str| lexical::Unit { tokens: vec![word.to_owned()], literal: word.to_owned(), ..Default::default() };
        let units = vec![unit("w1"), unit("w7"), unit("zebra")];
        let counted = |db: &KnowledgeDb| -> Vec<i64> {
            units.iter().map(|unit| db.connection.query_row("SELECT count(*) FROM kb_fts WHERE kb_fts MATCH ?1", [unit.phrase()], |row| row.get(0)).unwrap()).collect()
        };
        let misses = |db: &KnowledgeDb| db.frequencies.borrow().misses;
        let before = counted(&db);
        assert_eq!((db.document_frequencies(&units).unwrap(), misses(&db)), (before.clone(), 3));
        assert_eq!((db.document_frequencies(&units).unwrap(), misses(&db)), (before.clone(), 3), "an unchanged index answers from the cache");
        // Every write to the index is seen: a new row, a replaced row, a row written by the
        // indexing path inside a transaction, a deleted row.
        let chunk = Chunk { id: chunks[0], version: String::new(), source_id: String::new(), kind: "document".into(), revision: 1, title: "zebra".into(),
            project: String::new(), tags: Vec::new(), text: "w7 zebra".into(), location: Location::default(), vector: None, applicability: String::new(), section_path: None };
        type Write<'a> = (&'static str, Box<dyn Fn(&KnowledgeDb) + 'a>);
        let writes: [Write; 4] = [
            ("insert", Box::new(|db| { db.connection.execute("INSERT INTO kb_fts(rowid,title,body) VALUES(1000000,'zebra','w1 w7')", []).unwrap(); })),
            ("replace", Box::new(|db| { db.connection.execute("INSERT OR REPLACE INTO kb_fts(rowid,title,body) VALUES(1000000,'zebra zebra','w9')", []).unwrap(); })),
            ("write_fts", Box::new(|db| {
                let transaction = db.connection.unchecked_transaction().unwrap();
                KnowledgeDb::write_fts(&transaction, &Lexicon::default(), &chunk).unwrap();
                transaction.commit().unwrap();
            })),
            ("delete", Box::new(|db| { db.connection.execute("DELETE FROM kb_fts WHERE rowid=1000000", []).unwrap(); })),
        ];
        let mut seen = vec![before];
        for (name, write) in writes {
            write(&db);
            let now = counted(&db);
            assert_eq!(db.document_frequencies(&units).unwrap(), now, "after {name}");
            seen.push(now);
        }
        assert!(seen.windows(2).all(|pair| pair[0] != pair[1]), "every write changed a count: {seen:?}");
    }
}
