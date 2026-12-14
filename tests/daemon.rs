#![cfg(feature = "server")]
//! The daemon's two sides: queries are answered on a read side of their own and never wait
//! for the writer, and requests are picked up as soon as they arrive.

use std::{path::Path, sync::mpsc, time::{Duration, Instant}};
use zhishu::{client, daemon, error::Result, knowledge::types::RetrieveRequest, model::Filter, paths::Paths, protocol::{Operation, Outcome}, rerank::RerankSettingsUpdate};

fn directory() -> tempfile::TempDir {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-data");
    std::fs::create_dir_all(&root).unwrap();
    tempfile::tempdir_in(root).unwrap()
}

/// A daemon serving a temporary data directory in this process, as `zhishu serve` runs it.
struct Daemon { paths: Paths, worker: Option<std::thread::JoinHandle<Result<()>>>, _dir: tempfile::TempDir }

impl Daemon {
    fn start() -> Self { Self::start_in(directory()) }

    /// With the pinned model installed (real-model tests only).
    #[cfg(unix)]
    fn start_with_model() -> Self {
        let dir = directory();
        let model = std::env::var_os("ZHISHU_MODEL_DIR").map_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join(".local/validation/model"), Into::into);
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        std::os::unix::fs::symlink(model.canonicalize().unwrap(), paths.model()).unwrap();
        Self::start_in(dir)
    }

    fn start_in(dir: tempfile::TempDir) -> Self {
        let paths = Paths::new(Some(dir.path().to_owned())).unwrap();
        let (ready, started) = mpsc::sync_channel(1);
        let worker_paths = paths.clone();
        let worker = std::thread::spawn(move || daemon::run_service(worker_paths, ready));
        started.recv().unwrap().unwrap();
        Self { paths, worker: Some(worker), _dir: dir }
    }

    fn call(&self, operation: Operation) -> Outcome { client::call(&self.paths, operation).unwrap().result }

    fn data(&self, operation: Operation) -> serde_json::Value {
        match self.call(operation) { Outcome::Ok { data } => data, Outcome::Error { error } => panic!("{}: {}", error.code, error.message) }
    }
}

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = client::call(&self.paths, Operation::Stop);
        if let Some(worker) = self.worker.take() { worker.join().unwrap().unwrap(); }
    }
}

fn keyword(query: &str) -> Operation {
    Operation::Retrieve { request: RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: query.into(), filter: Filter::default(), kind: None, limit: 5, keyword: true, exact: false, context: 0, rerank: None } }
}

/// Median time of 20 sequential requests, after three to warm up.
fn median(daemon: &Daemon, operation: impl Fn() -> Operation) -> (Duration, Vec<Duration>) {
    for _ in 0..3 { daemon.call(operation()); }
    let mut times: Vec<Duration> = (0..20).map(|_| {
        let start = Instant::now();
        daemon.call(operation());
        start.elapsed()
    }).collect();
    times.sort();
    (times[10], times)
}

/// The former single loop polled for connections between 20 ms waits on its request
/// channel, so each of a series of requests waited about 20 ms before it was even read.
#[test]
fn sequential_requests_are_answered_without_a_polling_delay() {
    let daemon = Daemon::start();
    // A query (read side) and a write that fails fast (writer): both measure the hand-off.
    let (read, times) = median(&daemon, || Operation::Status);
    assert!(read < Duration::from_millis(10), "read side: median {read:?} ({times:?})");
    let (write, times) = median(&daemon, || Operation::Delete { id: "missing".into(), if_revision: 1 });
    assert!(write < Duration::from_millis(10), "writer: median {write:?} ({times:?})");
}

/// A write that waits (here for the database's write lock, held by another connection)
/// keeps the writer busy; queries are still answered meanwhile.
#[test]
fn queries_are_answered_while_the_writer_waits() {
    let daemon = Daemon::start();
    daemon.data(Operation::Status);
    let blocker = rusqlite::Connection::open(daemon.paths.database()).unwrap();
    blocker.execute_batch("BEGIN IMMEDIATE").unwrap();
    let (finished, write_done) = mpsc::channel();
    let paths = daemon.paths.clone();
    let write = std::thread::spawn(move || {
        let response = client::call(&paths, Operation::OptimizeIndex).unwrap();
        finished.send(()).unwrap();
        response
    });
    // Give the write time to reach the writer and wait in SQLite's busy handler.
    std::thread::sleep(Duration::from_millis(300));
    let start = Instant::now();
    for operation in [Operation::Status, Operation::IndexStatus, keyword("anything"), Operation::Documents { filter: Filter::default(), offset: 0, limit: 10 }] {
        daemon.data(operation);
    }
    let elapsed = start.elapsed();
    assert!(write_done.try_recv().is_err(), "the write must still be waiting for the lock");
    assert!(elapsed < Duration::from_secs(2), "queries took {elapsed:?} while the writer waited");
    blocker.execute_batch("ROLLBACK").unwrap();
    assert!(matches!(write.join().unwrap().result, Outcome::Ok { .. }), "the write completes once the lock is free");
}

/// A request on the read side that starts after the writer answered sees that write.
#[test]
fn a_write_is_visible_to_the_next_query() {
    let daemon = Daemon::start();
    assert_eq!(daemon.data(Operation::Status)["rerank"]["settings"]["enabled"], false);
    for enabled in [true, false, true] {
        daemon.data(Operation::RerankSettings { update: RerankSettingsUpdate { enabled: Some(enabled), candidates: None } });
        assert_eq!(daemon.data(Operation::Status)["rerank"]["settings"]["enabled"], enabled);
    }
}

fn logged(daemon: &Daemon) -> u64 {
    daemon.data(Operation::QueryLog { request: serde_json::from_value(serde_json::json!({})).unwrap() })["total"].as_u64().unwrap()
}

/// The service runs one retrieval at startup to prepare its read side; it is not a query and
/// is not logged. Without a model it degrades like any retrieval and the service still starts.
#[test]
fn the_startup_warm_up_is_not_logged() {
    let daemon = Daemon::start();
    assert_eq!(logged(&daemon), 0);
    daemon.data(keyword("anything"));
    assert_eq!(logged(&daemon), 1);
}

/// The first request on the read side waits for the warm-up, which has loaded the model.
#[cfg(unix)]
#[test]
#[ignore = "requires the pinned model in ZHISHU_MODEL_DIR or .local/validation/model"]
fn the_service_loads_the_model_before_the_first_query() {
    let daemon = Daemon::start_with_model();
    let status = daemon.data(Operation::Status);
    assert_eq!(status["model_loaded"], true, "{status}");
    assert_eq!(logged(&daemon), 0);
}
