//! De-duplication of retrieve results (overlapping passages of one source, the same content
//! in different sources) and of imports whose tags differ only in order.
#![cfg(feature = "server")]
use std::time::{Duration, Instant};
use serde_json::{Value, json};
use zhishu::{embedding, knowledge::{Knowledge, ingest, types::*}, model::*, paths::Paths, store::Store};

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

struct Fixture { _dir: tempfile::TempDir, paths: Paths, store: Store, knowledge: Knowledge }

impl Fixture {
    fn new() -> Self {
        let dir = directory();
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        let store = Store::open(&paths.database()).unwrap();
        let knowledge = Knowledge::open(&paths).unwrap();
        Self { _dir: dir, paths, store, knowledge }
    }

    /// Writes an experience whose chunks are the given byte ranges of `body` with their vectors,
    /// and publishes it to the unified index.
    fn experience(&mut self, title: &str, body: &str, chunks: &[(usize, usize, Vec<f32>)]) -> String {
        let id = uuid::Uuid::now_v7().to_string();
        let input = ExperienceInput { title: title.into(), body: body.into(), ..Default::default() };
        let chunks: Vec<_> = chunks.iter().map(|(start, end, vector)| EmbeddedChunk { start: *start, end: *end, vector: vector.clone() }).collect();
        self.store.put(&id, &input, None, &chunks, embedding::FINGERPRINT).unwrap();
        self.knowledge.refresh_experience(&id, &self.store).unwrap();
        id
    }

    fn retrieve(&mut self, query: &str) -> Value {
        let request = RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.into(), filter: Filter::default(), kind: None, limit: 10, keyword: false, exact: false, context: 0, rerank: None };
        serde_json::to_value(self.knowledge.retrieve(&request, Some(&unit(1.0, 0))).unwrap()).unwrap()
    }

    /// Chunk ids of the current version of a source, in document order.
    fn chunk_ids(&self, source: &str) -> Vec<i64> {
        let mut statement = self.knowledge.db.connection.prepare("SELECT c.id FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE v.source_id=?1 AND v.state='ready' ORDER BY c.id").unwrap();
        statement.query_map([source], |row| row.get(0)).unwrap().collect::<Result<_, _>>().unwrap()
    }
}

#[test]
fn overlapping_passages_of_one_source_are_merged_into_one_hit() {
    let mut fixture = Fixture::new();
    let body = "x".repeat(1400);
    // Consecutive chunks with the usual overlap (64 of 448 bytes) and a chunk that touches the
    // second one by 6 bytes, under MERGE_OVERLAP of the shorter passage.
    let id = fixture.experience("overlap", &body, &[(0, 448, unit(0.95, 0)), (384, 832, unit(0.94, 1)), (826, 1400, unit(0.93, 2))]);
    let retrieval = fixture.retrieve("anything relevant");
    let hits = retrieval["hits"].as_array().unwrap();
    let ranges: Vec<_> = hits.iter().map(|hit| (hit["location"]["start"].as_u64().unwrap(), hit["location"]["end"].as_u64().unwrap())).collect();
    assert_eq!(ranges, [(0, 832), (826, 1400)], "{retrieval}");
    assert_eq!(hits[0]["excerpt"].as_str().unwrap().len(), 832);
    assert_eq!(hits[0]["chunk_id"], fixture.chunk_ids(&id)[0], "the best-ranked chunk names the hit");
    assert_eq!(hits[1]["citation"], 2);
}

#[test]
fn near_duplicates_of_other_sources_are_listed_on_the_best_hit() {
    let mut fixture = Fixture::new();
    let text = "Rotate the signing key before it expires and keep the previous key for verification during the overlap window.";
    let original = fixture.experience("original", text, &[(0, text.len(), unit(0.95, 0))]);
    // Same text in another source; its vector alone (cosine 0.89) would not mark it.
    let copy = fixture.experience("copied note", text, &[(0, text.len(), unit(0.94, 1))]);
    // Different words, but an embedding with cosine 0.994 to the original.
    let mut similar = vec![0.0; DIMENSIONS];
    similar[0] = 0.948;
    similar[1] = 0.30;
    similar[3] = (1.0f32 - 0.948 * 0.948 - 0.30 * 0.30).sqrt();
    let other = "Key rotation: replace the signing key ahead of expiry; the old key still verifies tokens for a while.";
    let paraphrase = fixture.experience("paraphrase", other, &[(0, other.len(), similar)]);
    // Related but distinct (cosine 0.88): kept as its own hit.
    let distinct_text = "Expired certificates break TLS handshakes; monitor their expiry dates.";
    let distinct = fixture.experience("distinct", distinct_text, &[(0, distinct_text.len(), unit(0.93, 3))]);

    let retrieval = fixture.retrieve("anything relevant");
    let hits = retrieval["hits"].as_array().unwrap();
    let sources: Vec<_> = hits.iter().map(|hit| hit["source_id"].as_str().unwrap()).collect();
    assert_eq!(sources, [original.as_str(), distinct.as_str()], "{retrieval}");
    let duplicates: Vec<_> = hits[0]["duplicates"].as_array().unwrap().iter().map(|duplicate| duplicate["source_id"].as_str().unwrap()).collect();
    assert_eq!(duplicates, [paraphrase.as_str(), copy.as_str()], "in rank order");
    assert_eq!(hits[0]["duplicates"][1]["chunk_id"], fixture.chunk_ids(&copy)[0]);
    assert!(hits[1].get("duplicates").is_none());
    assert_eq!(hits[1]["citation"], 2, "citations stay consecutive");
}

#[test]
fn import_duplicates_ignore_tag_order_and_spacing() {
    let fixture = Fixture::new();
    let connection = &fixture.knowledge.db.connection;
    let document = uuid::Uuid::now_v7().to_string();
    let version = uuid::Uuid::now_v7().to_string();
    connection.execute("INSERT INTO kb_versions(id,source_id,kind,revision,title,project,tags,body,sha256,state,created_at_ms) VALUES(?1,?2,'document',1,'guide.md','ops',?3,'body','hash-1','ready',1)",
        rusqlite::params![version, document, json!(["runbook", "db"]).to_string()]).unwrap();
    connection.execute("INSERT INTO kb_documents(id,version_id,created_at_ms,updated_at_ms) VALUES(?1,?2,1,1)", rusqlite::params![document, version]).unwrap();
    let options = |project: &str, tags: &[&str]| ImportOptions { project: project.into(), tags: tags.iter().map(|tag| (*tag).to_owned()).collect(), ..Default::default() };
    let find = |options: &ImportOptions| ingest::duplicate_document(&fixture.knowledge.db, "hash-1", options).unwrap();
    assert_eq!(find(&options("ops", &["db", "runbook"])), Some(document.clone()), "order");
    assert_eq!(find(&options("ops", &[" runbook", "db ", "db"])), Some(document.clone()), "spacing and repeats");
    assert_eq!(find(&options("ops", &["db"])), None, "a different tag set is a different document");
    assert_eq!(find(&options("dev", &["db", "runbook"])), None, "a different project");
    assert_eq!(ingest::duplicate_document(&fixture.knowledge.db, "hash-2", &options("ops", &["db", "runbook"])).unwrap(), None, "different content");
    let titled = ImportOptions { title: "Other title".into(), ..options("ops", &["db", "runbook"]) };
    assert_eq!(find(&titled), None, "an explicit title must match");
}

fn model_directory() -> std::path::PathBuf {
    std::env::var_os("ZHISHU_MODEL_DIR").map_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model"), Into::into)
}

#[test]
#[ignore = "requires the pinned model in ZHISHU_MODEL_DIR or .local/validation/model"]
fn importing_the_same_file_with_reordered_tags_keeps_one_document() {
    let mut fixture = Fixture::new();
    let mut embedder = embedding::Embedder::load(&model_directory()).unwrap();
    let file = fixture.paths.root.join("notes.md");
    std::fs::write(&file, "# Notes\n\nRotate signing keys before they expire.\n").unwrap();
    let mut documents = Vec::new();
    for tags in [["security", "keys"], ["keys", "security"]] {
        let options = ImportOptions { project: "ops".into(), tags: tags.map(str::to_owned).to_vec(), ..Default::default() };
        let job = ingest::enqueue(&fixture.knowledge.db, &fixture.paths, &file, &options).unwrap();
        let start = Instant::now();
        while fixture.knowledge.db.jobs(Some(&job.id)).unwrap()[0].state != "ready" {
            assert!(start.elapsed() < Duration::from_secs(120), "import did not finish");
            fixture.knowledge.tick(&fixture.store, Some(&mut embedder));
            assert!(fixture.knowledge.background_error.is_none(), "{:?}", fixture.knowledge.background_error);
            std::thread::sleep(Duration::from_millis(5));
        }
        documents.push(fixture.knowledge.db.jobs(Some(&job.id)).unwrap()[0].document_id.clone());
    }
    assert_eq!(documents[0], documents[1]);
    assert_eq!(fixture.knowledge.db.documents(&Filter::default(), 0, 10).unwrap().len(), 1);
}
