use std::{cell::RefCell, collections::HashSet, path::Path, sync::{LazyLock, OnceLock}};
use rusqlite::{Connection, OptionalExtension, params};
use crate::{error::{Error, Result}, model::*};

const COLUMNS: &str = "e.id,e.title,e.body,e.project,e.tags,e.applicability,e.sources,e.score,e.score_reason,e.revision,e.created_at_ms,e.updated_at_ms";
const FILTER: &str = "(?2 IS NULL OR e.project=?2) AND NOT EXISTS (SELECT 1 FROM json_each(?3) wanted WHERE wanted.value NOT IN (SELECT value FROM json_each(e.tags)))";
static JIEBA: LazyLock<jieba_rs::Jieba> = LazyLock::new(jieba_rs::Jieba::new);

pub struct Store { connection: Connection, search_index: RefCell<Option<SearchIndex>> }

struct SearchIndex {
    stamp: (u64,i64),
    documents: Vec<IndexedDocument>,
    chunks: Vec<IndexedChunk>,
}

struct IndexedDocument {
    seq: i64,
    id: String,
    project: String,
    tags: Vec<String>,
    score: Option<u8>,
    created_at_ms: i64,
    chunks: std::ops::Range<usize>,
}

struct IndexedChunk { start: usize, end: usize, vector: [f32;DIMENSIONS] }

fn register_vectors() -> Result<()> {
    static INIT: OnceLock<i32> = OnceLock::new();
    let result = *INIT.get_or_init(|| {
        // SAFETY: sqlite-vec exposes the SQLite extension ABI; it is statically linked
        // against the same bundled SQLite as rusqlite and registered once per process.
        unsafe {
            rusqlite::ffi::sqlite3_auto_extension(Some(std::mem::transmute::<
                unsafe extern "C" fn(),
                unsafe extern "C" fn(*mut rusqlite::ffi::sqlite3, *mut *mut std::ffi::c_char,
                    *const rusqlite::ffi::sqlite3_api_routines) -> std::ffi::c_int,
            >(sqlite_vec::sqlite3_vec_init)))
        }
    });
    if result != rusqlite::ffi::SQLITE_OK {
        return Err(Error::Internal(format!("sqlite-vec registration failed: {result}")));
    }
    Ok(())
}

impl Store {
    pub fn open(path: &Path) -> Result<Self> {
        register_vectors()?;
        let connection = Connection::open(path)?;
        connection.busy_timeout(std::time::Duration::from_secs(5))?;
        connection.execute_batch("PRAGMA foreign_keys=ON; PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA cache_size=-65536; PRAGMA mmap_size=268435456;")?;
        let version: i64 = connection.pragma_query_value(None, "user_version", |r| r.get(0))?;
        if version > 3 {
            return Err(Error::Invalid(format!("Database schema {version} is newer than this application")));
        }
        if version == 0 {
            connection.execute_batch("BEGIN IMMEDIATE;
                CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);
                CREATE TABLE experiences(
                    seq INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                    title TEXT NOT NULL,body TEXT NOT NULL,project TEXT NOT NULL,
                    tags TEXT NOT NULL,applicability TEXT NOT NULL,sources TEXT NOT NULL,
                    score INTEGER CHECK(score BETWEEN 0 AND 100),score_reason TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK(revision>0),
                    created_at_ms INTEGER NOT NULL,updated_at_ms INTEGER NOT NULL
                );
                CREATE INDEX experiences_project ON experiences(project);
                CREATE INDEX experiences_created ON experiences(created_at_ms DESC,id);
                CREATE TABLE chunks(id INTEGER PRIMARY KEY,entry_id TEXT NOT NULL REFERENCES experiences(id) ON DELETE CASCADE,
                    start_byte INTEGER NOT NULL,end_byte INTEGER NOT NULL);
                CREATE INDEX chunks_entry ON chunks(entry_id);
                CREATE TABLE vec_chunks(rowid INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    embedding BLOB NOT NULL CHECK(typeof(embedding)='blob' AND vec_length(embedding)=384));
                CREATE VIRTUAL TABLE experience_fts USING fts5(title,body,tokenize='unicode61');
                PRAGMA user_version=2;
                COMMIT;")?;
        }
        if version == 1 {
            // vec0 point lookups fetch shadow pages per chunk. Exact full-scan ranking
            // is faster with ordinary BLOB rows and sqlite-vec's SIMD distance function.
            // Migrate the initial development format atomically without re-embedding.
            connection.execute_batch("BEGIN IMMEDIATE;
                CREATE TABLE vec_chunks_new(rowid INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
                    embedding BLOB NOT NULL CHECK(typeof(embedding)='blob' AND vec_length(embedding)=384));
                INSERT INTO vec_chunks_new(rowid,embedding) SELECT rowid,embedding FROM vec_chunks;
                DROP TABLE vec_chunks;
                ALTER TABLE vec_chunks_new RENAME TO vec_chunks;
                PRAGMA user_version=2;
                COMMIT;")?;
        }
        Ok(Self { connection, search_index: RefCell::new(None) })
    }

    pub fn count(&self) -> Result<u64> {
        Ok(self.connection.query_row("SELECT count(*) FROM experiences", [], |r| r.get::<_,i64>(0))? as u64)
    }

    pub fn chunk_count(&self) -> Result<u64> {
        Ok(self.connection.query_row("SELECT count(*) FROM chunks", [], |r| r.get::<_,i64>(0))? as u64)
    }

    pub fn model_id(&self) -> Result<Option<String>> {
        Ok(self.connection.query_row("SELECT value FROM metadata WHERE key='embedding_fingerprint'", [], |r| r.get(0)).optional()?)
    }

    pub fn check_model(&self, fingerprint: &str) -> Result<()> {
        if let Some(current) = self.model_id()? && current != fingerprint {
                return Err(Error::ModelMismatch(format!("Database embedding fingerprint differs: {current}; use the original model, never mix vector spaces")));
        }
        Ok(())
    }

    pub fn get(&self, id: &str) -> Result<Experience> {
        get_connection(&self.connection, id)
    }

    pub fn list(&self, filter: &Filter, offset: usize, limit: usize) -> Result<Vec<Experience>> {
        if !(1..=100).contains(&limit) || offset > i64::MAX as usize {
            return Err(Error::Invalid("list limit must be 1..100 and offset must fit i64".into()));
        }
        let sql = format!("SELECT {COLUMNS} FROM experiences e WHERE {FILTER} ORDER BY e.created_at_ms DESC,e.id LIMIT ?4 OFFSET ?1");
        let mut statement = self.connection.prepare(&sql)?;
        let rows = statement.query_map(params![offset as i64, filter.project, serde_json::to_string(&filter.tags)?, limit as i64], row_entry)?;
        Ok(rows.collect::<std::result::Result<Vec<_>, _>>()?)
    }

    pub fn put(&mut self, id: &str, input: &ExperienceInput, expected_revision: Option<u64>, chunks: &[EmbeddedChunk], fingerprint: &str) -> Result<Experience> {
        input.validate()?;
        if uuid::Uuid::parse_str(id).is_err() {
            return Err(Error::Invalid("id must be a UUID".into()));
        }
        if chunks.is_empty() {
            return Err(Error::Invalid("At least one embedding chunk is required".into()));
        }
        for chunk in chunks {
            validate_vector(&chunk.vector)?;
            if chunk.start >= chunk.end || input.body.get(chunk.start..chunk.end).is_none() {
                return Err(Error::Invalid("Invalid UTF-8 chunk offsets".into()));
            }
        }
        self.check_model(fingerprint)?;
        let tx = self.connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let old = match expected_revision {
            Some(expected) => {
                let old = get_connection(&tx, id)?;
                check_revision(&old, expected)?;
                Some(old)
            }
            None => {
                if tx.query_row("SELECT 1 FROM experiences WHERE id=?1", [id], |_| Ok(())).optional()?.is_some() {
                    return Err(Error::Invalid(format!("Experience {id} already exists; use update with its current revision")));
                }
                None
            }
        };
        let now = now_ms();
        let created = old.as_ref().map_or(now, |e| e.created_at_ms);
        let revision = old.as_ref().map_or(1, |e| e.revision + 1);
        if old.is_some() { remove_indexes(&tx, id)?; }
        tx.execute("INSERT INTO experiences(id,title,body,project,tags,applicability,sources,score,score_reason,revision,created_at_ms,updated_at_ms)
            VALUES(?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)
            ON CONFLICT(id) DO UPDATE SET title=excluded.title,body=excluded.body,project=excluded.project,
            tags=excluded.tags,applicability=excluded.applicability,sources=excluded.sources,score=excluded.score,
            score_reason=excluded.score_reason,revision=excluded.revision,updated_at_ms=excluded.updated_at_ms",
            params![id, input.title, input.body, input.project, serde_json::to_string(&input.tags)?, input.applicability,
                serde_json::to_string(&input.sources)?, input.score, input.score_reason, revision as i64, created, now])?;
        tx.execute("INSERT INTO experience_fts(rowid,title,body) SELECT seq,?2,?3 FROM experiences WHERE id=?1",
            params![id, tokenize(&input.title), tokenize(&format!("{} {} {} {}", input.body, input.project, input.applicability, input.tags.join(" ")))])?;
        for chunk in chunks {
            tx.execute("INSERT INTO chunks(entry_id,start_byte,end_byte) VALUES(?1,?2,?3)", params![id,chunk.start as i64,chunk.end as i64])?;
            let chunk_id = tx.last_insert_rowid();
            tx.execute("INSERT INTO vec_chunks(rowid,embedding) VALUES(?1,?2)", params![chunk_id, vector_bytes(&chunk.vector)])?;
        }
        tx.execute("INSERT INTO metadata(key,value) VALUES('embedding_fingerprint',?1) ON CONFLICT(key) DO NOTHING", [fingerprint])?;
        tx.commit()?;
        self.get(id)
    }

    pub fn rate(&mut self, id: &str, expected: u64, score: Option<u8>, reason: &str) -> Result<Experience> {
        validate_score(score)?;
        if reason.len() > 8192 { return Err(Error::Invalid("score_reason exceeds 8192 bytes".into())); }
        let previous_changes = self.connection.total_changes();
        let tx = self.connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let old = get_connection(&tx, id)?;
        check_revision(&old, expected)?;
        tx.execute("UPDATE experiences SET score=?2,score_reason=?3,revision=revision+1,updated_at_ms=?4 WHERE id=?1", params![id,score,reason,now_ms()])?;
        tx.commit()?;
        if let Some(index) = self.search_index.get_mut().as_mut() && index.stamp.0 == previous_changes {
            if let Some(document) = index.documents.iter_mut().find(|d| d.id == id) { document.score = score; }
            // Only the local change counter advances. An external commit still
            // changes data_version and forces a complete refresh on the next search.
            index.stamp.0 = self.connection.total_changes();
        }
        self.get(id)
    }

    pub fn delete(&mut self, id: &str, expected: u64) -> Result<()> {
        let tx = self.connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        check_revision(&get_connection(&tx, id)?, expected)?;
        remove_indexes(&tx, id)?;
        tx.execute("DELETE FROM experiences WHERE id=?1", [id])?;
        tx.commit()?;
        Ok(())
    }

    pub fn keyword_search(&self, request: &SearchRequest) -> Result<Vec<SearchHit>> {
        request.validate()?;
        let expression = keyword_expression(&request.query);
        if expression.is_empty() { return Ok(Vec::new()); }
        // Rank every literal match by BM25 before reading full bodies; only the returned
        // entries are loaded. Ratings order entries only within one relevance band.
        let tx = self.connection.unchecked_transaction()?;
        let sql = format!("SELECT e.id,e.score,e.created_at_ms,-bm25(experience_fts,3.0,1.0) FROM experience_fts
            JOIN experiences e ON e.seq=experience_fts.rowid WHERE experience_fts MATCH ?1 AND {FILTER}");
        let mut candidates = {
            let mut statement = self.connection.prepare_cached(&sql)?;
            let rows = statement.query_map(params![expression,request.filter.project,serde_json::to_string(&request.filter.tags)?],
                |r| Ok((r.get::<_,String>(0)?,r.get::<_,Option<u8>>(1)?,r.get::<_,i64>(2)?,r.get::<_,f64>(3)?)))?;
            rows.collect::<std::result::Result<Vec<_>,_>>()?
        };
        // BM25 has no fixed scale; bands use scores relative to the best match.
        let best = candidates.iter().map(|c| c.3).fold(0.0,f64::max);
        let scale = if best > 0.0 { best } else { 1.0 };
        rank_by_relevance_then_rating(&mut candidates, |c| (c.3/scale,c.1,c.2,c.0.as_str()));
        let mut hits = Vec::new();
        for (id,_,_,relevance) in candidates.into_iter().take(request.limit) {
            let experience = self.get(&id)?;
            let (start,end) = keyword_excerpt(&experience.content.body,&request.query);
            hits.push(SearchHit { excerpt: experience.content.body[start..end].to_owned(), excerpt_start: start, excerpt_end: end,
                experience, mode: SearchMode::Keyword, relevance, semantic_similarity:None });
        }
        tx.commit()?;
        Ok(hits)
    }

    pub fn lexical_scores(&self, request: &SearchRequest) -> Result<std::collections::HashMap<String,f64>> {
        self.lexical_scores_by(request,"e.id")
    }

    fn lexical_scores_by<T: rusqlite::types::FromSql + Eq + std::hash::Hash>(&self, request: &SearchRequest, key: &str) -> Result<std::collections::HashMap<T,f64>> {
        request.validate()?;
        let terms = tokenize(&request.query);
        let stop = ["的","了","怎么","如何","什么","应该","可以","为什么","是否","一个","the","a","an","to","of","in","is","are","how","what","why","and","or","with","should","can","i"];
        let expression = terms.split_whitespace().filter(|s| !stop.contains(s))
            .map(|s| format!("\"{}\"",s.replace('"',"\"\""))).collect::<Vec<_>>().join(" OR ");
        if expression.is_empty() { return Ok(Default::default()); }
        let filtered = request.filter.project.is_some() || !request.filter.tags.is_empty();
        let join = if filtered || key == "e.id" { "JOIN experiences e ON e.seq=experience_fts.rowid" } else { "" };
        let filter = if filtered { FILTER } else { "?2 IS NULL AND ?3='[]'" };
        let sql = format!("SELECT {key},-bm25(experience_fts,3.0,1.0) FROM experience_fts {join} WHERE experience_fts MATCH ?1 AND {filter}");
        let mut statement = self.connection.prepare_cached(&sql)?;
        let rows = statement.query_map(params![expression,request.filter.project,serde_json::to_string(&request.filter.tags)?],|r| Ok((r.get::<_,T>(0)?,r.get::<_,f64>(1)?)))?;
        let mut scores:std::collections::HashMap<_,_> = rows.collect::<std::result::Result<_,_>>()?;
        let max = scores.values().copied().fold(0.0,f64::max);
        if max>0.0 { for value in scores.values_mut() { *value /= max; } }
        Ok(scores)
    }

    pub fn semantic_search(&self, request: &SearchRequest, vector: &[f32], threshold: f64) -> Result<Vec<SearchHit>> {
        self.vector_search(request,vector,threshold,false)
    }

    pub fn ranked_search(&self, request: &SearchRequest, vector: &[f32], threshold: f64) -> Result<Vec<SearchHit>> {
        self.vector_search(request,vector,threshold,true)
    }

    fn vector_search(&self, request: &SearchRequest, vector: &[f32], threshold: f64, hybrid: bool) -> Result<Vec<SearchHit>> {
        request.validate()?;
        validate_vector(vector)?;
        if !threshold.is_finite() || !(-1.0..=1.0).contains(&threshold) {
            return Err(Error::Invalid("Invalid relevance threshold".into()));
        }
        // Keep the index, FTS matches and returned documents in one SQLite read snapshot.
        let tx = self.connection.unchecked_transaction()?;
        let identifiers = identifier_anchors(&request.query).into_iter()
            .map(|term| format!("\"{term}\"")).collect::<Vec<_>>().join(" AND ");
        let anchors = if hybrid && !identifiers.is_empty() { Some(self.matching_rows(&identifiers)?) } else { None };
        if anchors.as_ref().is_some_and(HashSet::is_empty) { tx.commit()?; return Ok(Vec::new()); }
        let stamp = (self.connection.total_changes(),self.connection.pragma_query_value(None,"data_version",|r| r.get::<_,i64>(0))?);
        let mut cache = self.search_index.borrow_mut();
        if cache.as_ref().is_none_or(|index| index.stamp != stamp) {
            *cache = None;
            *cache = Some(self.load_search_index(stamp)?);
        }
        let index = cache.as_ref().ok_or_else(|| Error::Internal("Search index not initialized".into()))?;
        let query = normalize_vector(vector);
        let mut candidates = Vec::new();
        for document in &index.documents {
            if anchors.as_ref().is_some_and(|ids| !ids.contains(&document.seq))
                || request.filter.project.as_ref().is_some_and(|p| p != &document.project)
                || !request.filter.tags.iter().all(|tag| document.tags.contains(tag)) { continue; }
            let mut best: Option<(&IndexedChunk,f64)> = None;
            for chunk in &index.chunks[document.chunks.clone()] {
                let similarity = cosine(&chunk.vector,&query);
                if best.is_none_or(|(_,previous)| similarity > previous) { best = Some((chunk,similarity)); }
            }
            if let Some((chunk,similarity)) = best { candidates.push((document,chunk,similarity,similarity,anchors.is_some())); }
        }
        if hybrid && anchors.is_none() {
            let best = candidates.iter().map(|c| c.2).fold(-1.0,f64::max);
            let scores = self.lexical_scores_by::<i64>(request,"experience_fts.rowid")?;
            let expression = keyword_expression(&request.query);
            let mut exact = HashSet::new();
            // Stopword-only questions must not bypass the semantic gate.
            if !expression.is_empty() && !scores.is_empty() {
                exact = self.matching_rows(&expression)?;
            }
            for (document,_,similarity,relevance,matched) in &mut candidates {
                if *similarity >= best-RELEVANCE_BAND {
                    *relevance += crate::embedding::LEXICAL_BONUS*scores.get(&document.seq).copied().unwrap_or(0.0);
                }
                *matched = exact.contains(&document.seq);
            }
        }
        let best = candidates.iter().map(|c| c.3).fold(-1.0,f64::max);
        candidates.retain(|c| c.4 || (c.3 >= threshold && (!hybrid || c.3 >= best-crate::embedding::CANDIDATE_WINDOW)));
        // Apply the relevance gate before ratings and LIMIT. Exact keyword matches
        // qualify independently, including identifiers the embedding model does not know.
        rank_by_relevance_then_rating(&mut candidates, |c| (c.3,c.0.score,c.0.created_at_ms,c.0.id.as_str()));
        let mut hits = Vec::new();
        for (document,chunk,similarity,relevance,exact) in candidates.into_iter().take(request.limit) {
            let experience = self.get(&document.id)?;
            let (start,end) = if exact { keyword_excerpt(&experience.content.body,&request.query) } else { (chunk.start,chunk.end) };
            let excerpt = experience.content.body.get(start..end)
                .ok_or_else(|| Error::Internal("Corrupt chunk offsets".into()))?.to_owned();
            // Preserve the legacy wire name for existing AI clients that only know semantic/keyword.
            let mode = if hybrid && !matches!(request.mode,SearchMode::Semantic) { SearchMode::Hybrid } else { SearchMode::Semantic };
            hits.push(SearchHit { experience,mode,relevance,semantic_similarity:Some(similarity),excerpt,excerpt_start:start,excerpt_end:end });
        }
        tx.commit()?;
        Ok(hits)
    }

    fn matching_rows(&self, expression: &str) -> Result<HashSet<i64>> {
        // Filters are applied to the vector candidates before ranking.
        let mut statement = self.connection.prepare_cached("SELECT rowid FROM experience_fts WHERE experience_fts MATCH ?1")?;
        let rows = statement.query_map([expression],|r| r.get::<_,i64>(0))?;
        Ok(rows.collect::<std::result::Result<_,_>>()?)
    }

    fn load_search_index(&self, stamp: (u64,i64)) -> Result<SearchIndex> {
        let mut index = SearchIndex { stamp,documents:Vec::new(),chunks:Vec::new() };
        let mut statement = self.connection.prepare("SELECT e.seq,e.id,e.project,e.tags,e.score,e.created_at_ms,c.start_byte,c.end_byte,v.embedding
            FROM experiences e JOIN chunks c ON c.entry_id=e.id JOIN vec_chunks v ON v.rowid=c.id ORDER BY e.seq,c.id")?;
        let mut rows = statement.query([])?;
        while let Some(row) = rows.next()? {
            let seq = row.get(0)?;
            if index.documents.last().is_none_or(|d| d.seq != seq) {
                index.documents.push(IndexedDocument { seq,id:row.get(1)?,project:row.get(2)?,tags:serde_json::from_str(&row.get::<_,String>(3)?)?,
                    score:row.get(4)?,created_at_ms:row.get(5)?,chunks:index.chunks.len()..index.chunks.len() });
            }
            let bytes = row.get_ref(8)?.as_blob().map_err(|_| Error::Internal("Corrupt vector storage".into()))?;
            if bytes.len() != DIMENSIONS*4 { return Err(Error::Internal("Corrupt vector dimensions".into())); }
            let mut vector = [0.0;DIMENSIONS];
            for (value,bytes) in vector.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *value = f32::from_le_bytes(*bytes);
            }
            validate_vector(&vector)?;
            index.chunks.push(IndexedChunk { start:row.get::<_,i64>(6)? as usize,end:row.get::<_,i64>(7)? as usize,vector:normalize_vector(&vector) });
            if let Some(document) = index.documents.last_mut() { document.chunks.end = index.chunks.len(); }
        }
        Ok(index)
    }

    pub fn checkpoint(&self) -> Result<()> {
        self.connection.execute_batch("PRAGMA wal_checkpoint(TRUNCATE)")?;
        Ok(())
    }
}

fn get_connection(connection: &Connection, id: &str) -> Result<Experience> {
    connection.query_row(&format!("SELECT {COLUMNS} FROM experiences e WHERE e.id=?1"), [id], row_entry)
        .optional()?.ok_or_else(|| Error::NotFound(id.into()))
}

fn row_entry(row: &rusqlite::Row<'_>) -> rusqlite::Result<Experience> {
    fn string_list(row: &rusqlite::Row<'_>, index: usize) -> rusqlite::Result<Vec<String>> {
        let value: String = row.get(index)?;
        serde_json::from_str(&value).map_err(|e| rusqlite::Error::FromSqlConversionFailure(index, rusqlite::types::Type::Text, Box::new(e)))
    }
    Ok(Experience { id: row.get(0)?, content: ExperienceInput {
        title: row.get(1)?,body: row.get(2)?,project: row.get(3)?,tags: string_list(row,4)?,applicability: row.get(5)?,
        sources: string_list(row,6)?,score: row.get(7)?,score_reason: row.get(8)?,
    }, revision: row.get::<_,i64>(9)? as u64,created_at_ms: row.get(10)?,updated_at_ms: row.get(11)? })
}

fn check_revision(entry: &Experience, expected: u64) -> Result<()> {
    if entry.revision != expected { return Err(Error::Conflict { expected, current: entry.revision }); }
    Ok(())
}

fn remove_indexes(connection: &Connection, id: &str) -> Result<()> {
    connection.execute("DELETE FROM experience_fts WHERE rowid=(SELECT seq FROM experiences WHERE id=?1)", [id])?;
    connection.execute("DELETE FROM vec_chunks WHERE rowid IN (SELECT id FROM chunks WHERE entry_id=?1)", [id])?;
    connection.execute("DELETE FROM chunks WHERE entry_id=?1", [id])?;
    Ok(())
}

pub fn validate_vector(vector: &[f32]) -> Result<()> {
    if vector.len() != DIMENSIONS || vector.iter().any(|x| !x.is_finite()) || vector.iter().all(|x| *x == 0.0) {
        return Err(Error::Invalid(format!("Expected {DIMENSIONS} finite, nonzero vector components")));
    }
    Ok(())
}

pub fn vector_bytes(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|x| x.to_le_bytes()).collect()
}

pub fn tokenize(text: &str) -> String {
    JIEBA.cut_for_search(text, false).into_iter().filter(|s| s.chars().any(char::is_alphanumeric))
        .map(|s| s.to_lowercase()).collect::<Vec<_>>().join(" ")
}

fn excerpt_end(text: &str, characters: usize) -> usize {
    text.char_indices().nth(characters).map_or(text.len(), |(i,_)| i)
}

fn keyword_terms(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut ascii = String::new();
    let mut other = String::new();
    for character in text.chars().chain(std::iter::once(' ')) {
        if character.is_ascii_alphanumeric() || matches!(character,'_'|'-'|'.'|'+'|'/'|':') {
            ascii.push(character.to_ascii_lowercase());
            other.push(' ');
        } else {
            if ascii.chars().any(char::is_alphanumeric) { terms.push(std::mem::take(&mut ascii)); }
            ascii.clear();
            other.push(character);
        }
    }
    terms.extend(tokenize(&other).split_whitespace().map(str::to_owned));
    terms.sort_unstable();
    terms.dedup();
    terms
}

/// Identifiers (containing `_` or `::`) that a result must contain literally. Leading and
/// trailing `.`, `:` and `-` are sentence punctuation, not part of the identifier. The
/// legacy search and the unified retrieval share this extraction.
pub fn identifier_anchors(query: &str) -> Vec<String> {
    let mut anchors: Vec<String> = query.split(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | ':' | '-' | '.')))
        .map(|word| word.trim_matches(|c: char| matches!(c, '.' | ':' | '-')))
        .filter(|word| word.contains('_') || word.contains("::")).map(str::to_ascii_lowercase).collect();
    anchors.sort_unstable();
    anchors.dedup();
    anchors
}

/// Ratings below this value rank after unrated entries of the same relevance band.
pub const LOW_SCORE: u8 = 30;

fn rating_tier(score: Option<u8>) -> (u8,u8) {
    match score { Some(score) if score >= LOW_SCORE => (2,score), None => (1,0), Some(score) => (0,score) }
}

/// Sorts by relevance first. Entries within RELEVANCE_BAND of the most relevant entry of
/// their band form one band; only inside a band do ratings order entries, then relevance,
/// insertion time (newest first) and ID.
fn rank_by_relevance_then_rating<T>(items: &mut Vec<T>, key: impl Fn(&T) -> (f64,Option<u8>,i64,&str)) {
    items.sort_by(|a,b| { let (a,b) = (key(a),key(b)); b.0.total_cmp(&a.0).then_with(|| b.2.cmp(&a.2)).then_with(|| a.3.cmp(b.3)) });
    let mut keyed: Vec<(usize,T)> = Vec::with_capacity(items.len());
    let mut band = 0;
    let mut leader = f64::INFINITY;
    for item in items.drain(..) {
        let relevance = key(&item).0;
        if relevance < leader - RELEVANCE_BAND {
            if leader.is_finite() { band += 1; }
            leader = relevance;
        }
        keyed.push((band,item));
    }
    keyed.sort_by(|(band_a,a),(band_b,b)| {
        let (a,b) = (key(a),key(b));
        band_a.cmp(band_b).then_with(|| rating_tier(b.1).cmp(&rating_tier(a.1))).then_with(|| b.0.total_cmp(&a.0))
            .then_with(|| b.2.cmp(&a.2)).then_with(|| a.3.cmp(b.3))
    });
    items.extend(keyed.into_iter().map(|(_,item)| item));
}

pub(crate) fn keyword_expression(text: &str) -> String {
    // Keep ASCII identifiers as FTS phrases: ERR_CONN_42 must not become
    // three independent words that can match unrelated parts of a document.
    keyword_terms(text).iter().map(|s| format!("\"{}\"",s.replace('"',"\"\""))).collect::<Vec<_>>().join(" AND ")
}

fn keyword_excerpt(body: &str, query: &str) -> (usize,usize) {
    // ASCII case folding preserves byte offsets, including preceding Unicode text.
    let folded = body.to_ascii_lowercase();
    let mut terms = keyword_terms(query);
    terms.sort_by_key(|term| std::cmp::Reverse(term.len()));
    let position = folded.find(&query.trim().to_ascii_lowercase())
        .or_else(|| terms.iter().find_map(|term| folded.find(term))).unwrap_or(0);
    let start = body[..position].char_indices().rev().nth(80).map_or(0,|(i,_)| i);
    (start,start+excerpt_end(&body[start..],400))
}

fn normalize_vector(vector: &[f32]) -> [f32;DIMENSIONS] {
    let norm = vector.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    std::array::from_fn(|i| (f64::from(vector[i])/norm) as f32)
}

fn cosine(left: &[f32;DIMENSIONS], right: &[f32;DIMENSIONS]) -> f64 {
    // Independent accumulators let LLVM vectorize the exact scan without unsafe
    // intrinsics, quantization, or dropping any eligible chunks.
    let mut sums = [0.0_f32;8];
    for (a,b) in left.as_chunks::<8>().0.iter().zip(right.as_chunks::<8>().0) {
        for i in 0..8 { sums[i] += a[i]*b[i]; }
    }
    f64::from(sums.iter().sum::<f32>()).clamp(-1.0,1.0)
}
