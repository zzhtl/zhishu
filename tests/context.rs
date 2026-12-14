//! Neighbouring chunks: the retrieve context and the context operation.
#![cfg(feature = "server")]
use serde_json::{Value, json};
use zhishu::{embedding, error::Error, knowledge::{Knowledge, types::*}, model::*, paths::Paths, protocol::*, store::Store};

fn directory() -> tempfile::TempDir {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

/// A unit vector with the given cosine similarity to the query vector `unit(1.0, 0)`. The rest
/// of its length points along axis `1 + direction`, so different directions are orthogonal.
fn unit(similarity: f32, direction: usize) -> Vec<f32> {
    let mut vector = vec![0.0; DIMENSIONS];
    vector[0] = similarity;
    vector[1 + direction] += (1.0 - similarity * similarity).sqrt();
    vector
}

fn request(query: &str, context: usize) -> RetrieveRequest {
    RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.into(), filter: Filter::default(), kind: None, limit: 10, keyword: false, exact: false, context, rerank: None }
}

struct Fixture { _dir: tempfile::TempDir, store: Store, knowledge: Knowledge }

impl Fixture {
    fn new() -> Self {
        let dir = directory();
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        let store = Store::open(&paths.database()).unwrap();
        let knowledge = Knowledge::open(&paths).unwrap();
        Self { _dir: dir, store, knowledge }
    }

    /// Writes an experience (a new one, or a new revision of `id`) whose chunks are the given
    /// byte ranges of `body` with their vectors, and publishes it to the unified index.
    fn experience(&mut self, id: Option<&str>, title: &str, body: &str, chunks: &[(usize, usize, Vec<f32>)]) -> String {
        let (id, revision) = match id { Some(id) => (id.to_owned(), Some(self.store.get(id).unwrap().revision)), None => (uuid::Uuid::now_v7().to_string(), None) };
        let input = ExperienceInput { title: title.into(), body: body.into(), ..Default::default() };
        let chunks: Vec<_> = chunks.iter().map(|(start, end, vector)| EmbeddedChunk { start: *start, end: *end, vector: vector.clone() }).collect();
        self.store.put(&id, &input, revision, &chunks, embedding::FINGERPRINT).unwrap();
        self.knowledge.refresh_experience(&id, &self.store).unwrap();
        id
    }

    fn retrieve(&mut self, query: &str, context: usize) -> Value {
        serde_json::to_value(self.knowledge.retrieve(&request(query, context), Some(&unit(1.0, 0))).unwrap()).unwrap()
    }

    /// Chunk ids of the current version of a source, in document order.
    fn chunk_ids(&self, source: &str) -> Vec<i64> {
        let mut statement = self.knowledge.db.connection.prepare("SELECT c.id FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE v.source_id=?1 AND v.state='ready' ORDER BY c.id").unwrap();
        statement.query_map([source], |row| row.get(0)).unwrap().collect::<Result<_, _>>().unwrap()
    }
}

const BODY: &str = "alpha one is first. bravo two follows. charlie three matches. delta four continues. echo five ends.";

/// Five chunks, one per sentence; each also repeats the last 6 bytes of the previous sentence,
/// like the token overlap of real chunks. Only the charlie chunk is similar to the query.
fn sentences() -> Vec<(usize, usize, Vec<f32>)> {
    let mut chunks = Vec::new();
    let mut start = 0;
    for (index, sentence) in BODY.split_inclusive(". ").enumerate() {
        let end = start + sentence.len();
        let similarity = if index == 2 { 0.95 } else { 0.1 };
        chunks.push((start.saturating_sub(6), end, unit(similarity, index)));
        start = end;
    }
    assert_eq!(chunks.len(), 5);
    chunks
}

fn texts(passages: &Value) -> Vec<String> {
    passages.as_array().unwrap().iter().map(|passage| passage["text"].as_str().unwrap().to_owned()).collect()
}

#[test]
fn retrieve_context_returns_neighbouring_text_without_repeating_the_hit() {
    let mut fixture = Fixture::new();
    let id = fixture.experience(None, "sentences", BODY, &sentences());
    let chunks = sentences();

    let plain = fixture.retrieve("charlie", 0);
    let hits = plain["hits"].as_array().unwrap();
    assert_eq!(hits.len(), 1, "{plain}");
    assert_eq!(hits[0]["source_id"], id.as_str());
    // The excerpt is the chunk alone; the next chunk is no longer appended by default.
    assert_eq!(hits[0]["excerpt"], &BODY[chunks[2].0..chunks[2].1]);
    assert!(hits[0].get("context").is_none() && hits[0].get("duplicates").is_none(), "{plain}");

    let one = fixture.retrieve("charlie", 1);
    let hit = &one["hits"][0];
    assert_eq!(hit["excerpt"], plain["hits"][0]["excerpt"], "the hit itself does not change");
    assert_eq!(texts(&hit["context"]["before"]), [&BODY[chunks[1].0..chunks[2].0]], "cut where the hit starts");
    assert_eq!(texts(&hit["context"]["after"]), [&BODY[chunks[2].1..chunks[3].1]], "starts where the hit ends");
    assert_eq!(hit["context"]["before"][0]["location"]["end"], chunks[2].0);
    assert_eq!(hit["context"]["after"][0]["location"]["start"], chunks[2].1);

    // Two neighbours on each side cover the whole body exactly once, in document order.
    let two = fixture.retrieve("charlie", 2);
    let hit = &two["hits"][0];
    let joined = [texts(&hit["context"]["before"]), vec![hit["excerpt"].as_str().unwrap().to_owned()], texts(&hit["context"]["after"])].concat().concat();
    assert_eq!(joined, BODY);
    let ids: Vec<i64> = ["before", "after"].iter().flat_map(|side| hit["context"][side].as_array().unwrap().iter().map(|passage| passage["chunk_id"].as_i64().unwrap())).collect();
    let all = fixture.chunk_ids(&id);
    assert_eq!(ids, [all[0], all[1], all[3], all[4]]);

    assert!(fixture.knowledge.retrieve(&request("charlie", 3), Some(&unit(1.0, 0))).is_err(), "context is limited to 2");
}

#[test]
fn context_operation_stops_at_the_start_and_end_of_the_source() {
    let mut fixture = Fixture::new();
    let id = fixture.experience(None, "sentences", BODY, &sentences());
    let chunks = sentences();
    let ids = fixture.chunk_ids(&id);

    let first = fixture.knowledge.db.context(ids[0], 2, 2).unwrap();
    assert_eq!((first.source_id.as_str(), first.kind.as_str(), first.revision), (id.as_str(), "experience", 1));
    assert_eq!(first.chunk.text, &BODY[chunks[0].0..chunks[0].1]);
    assert!(first.before.is_empty() && !first.more_before);
    assert_eq!(first.after.iter().map(|passage| passage.text.as_str()).collect::<String>(), &BODY[chunks[0].1..chunks[2].1]);
    assert!(first.more_after, "delta and echo remain");

    let last = fixture.knowledge.db.context(ids[4], 1, 1).unwrap();
    assert!(last.after.is_empty() && !last.more_after);
    assert_eq!(last.before.len(), 1);
    assert_eq!(last.before[0].text, &BODY[chunks[3].0..chunks[4].0]);
    assert!(last.more_before);

    let whole = fixture.knowledge.db.context(ids[2], 10, 10).unwrap();
    assert_eq!((whole.before.len(), whole.after.len(), whole.more_before, whole.more_after), (2, 2, false, false));

    assert!(matches!(fixture.knowledge.db.context(ids[2], 11, 0), Err(Error::Invalid(_))));
    assert!(matches!(fixture.knowledge.db.context(ids[4] + 1000, 1, 1), Err(Error::NotFound(_))));
}

#[test]
fn context_never_crosses_into_another_version() {
    let mut fixture = Fixture::new();
    let id = fixture.experience(None, "sentences", BODY, &sentences());
    let old = fixture.chunk_ids(&id);
    let body = "new first passage. new matching charlie passage. new last passage.";
    let parts: Vec<(usize, usize)> = {
        let mut start = 0;
        body.split_inclusive(". ").map(|part| { let range = (start, start + part.len()); start += part.len(); range }).collect()
    };
    let chunks: Vec<_> = parts.iter().enumerate().map(|(index, (start, end))| (*start, *end, unit(if index == 1 { 0.95 } else { 0.1 }, index))).collect();
    fixture.experience(Some(&id), "sentences", body, &chunks);
    let new = fixture.chunk_ids(&id);
    assert!(new.iter().all(|chunk| !old.contains(chunk)));

    // The previous revision's chunks are no longer readable, even before cleanup removes them.
    for chunk in &old {
        assert!(matches!(fixture.knowledge.db.context(*chunk, 1, 1), Err(Error::NotFound(_))), "chunk {chunk}");
    }
    let page = fixture.knowledge.db.context(new[0], 5, 5).unwrap();
    assert_eq!(page.revision, 2);
    assert!(page.before.is_empty() && !page.more_before, "older chunk ids belong to the old version");
    assert_eq!(page.after.iter().map(|passage| passage.text.as_str()).collect::<String>(), &body[parts[1].0..]);

    let retrieval = fixture.retrieve("charlie", 1);
    let hit = &retrieval["hits"][0];
    assert_eq!(hit["revision"], 2);
    assert_eq!(texts(&hit["context"]["before"]), [&body[parts[0].0..parts[0].1]]);
    assert_eq!(texts(&hit["context"]["after"]), [&body[parts[2].0..parts[2].1]]);
}

#[test]
fn context_of_a_merged_hit_follows_its_last_chunk() {
    let mut fixture = Fixture::new();
    let body = "x".repeat(1400);
    // The first two chunks overlap like consecutive chunks and are merged into one hit.
    fixture.experience(None, "overlap", &body, &[(0, 448, unit(0.95, 0)), (384, 832, unit(0.94, 1)), (826, 1400, unit(0.2, 2))]);
    let retrieval = fixture.retrieve("anything relevant", 1);
    let hit = &retrieval["hits"][0];
    assert_eq!((hit["location"]["start"].as_u64(), hit["location"]["end"].as_u64()), (Some(0), Some(832)), "{retrieval}");
    assert!(hit["context"]["before"].as_array().unwrap().is_empty());
    let after = &hit["context"]["after"][0];
    assert_eq!((after["location"]["start"].as_u64(), after["location"]["end"].as_u64()), (Some(832), Some(1400)));
}

#[test]
fn context_operation_defaults_to_one_neighbour_on_each_side() {
    let request: Request = serde_json::from_value(json!({"protocol_version":1,"request_id":"r","operation":{"command":"context","chunk_id":7}})).unwrap();
    assert!(matches!(request.operation, Operation::Context { chunk_id: 7, before: 1, after: 1 }));
    let request: Request = serde_json::from_value(json!({"protocol_version":1,"request_id":"r","operation":{"command":"retrieve","request":{"query":"q","context":2}}})).unwrap();
    assert!(matches!(request.operation, Operation::Retrieve { request } if request.context == 2));
}
