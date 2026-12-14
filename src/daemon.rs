use std::{io::BufReader, sync::{Arc, atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering}, mpsc}, thread::JoinHandle, time::{Duration, Instant}};
use interprocess::local_socket::{prelude::*, Listener, ListenerOptions, Stream};
use crate::{client::socket_name, engine::{Engine, Shared, read_side}, error::{Error,Result}, paths::Paths, protocol::*};

pub fn run(paths: Paths, idle_seconds: u64) -> Result<()> {
    if idle_seconds == 0 { return Err(Error::Invalid("idle-seconds must be positive".into())); }
    run_inner(paths, Some(idle_seconds), None)
}

#[cfg(feature = "server")]
pub fn run_service(paths: Paths, ready: mpsc::SyncSender<std::result::Result<(), String>>) -> Result<()> {
    let result = run_inner(paths, None, Some(ready.clone()));
    if let Err(error) = &result { let _ = ready.try_send(Err(error.to_string())); }
    result
}

/// Work for the writer or the read side.
enum Message {
    Request(Request, mpsc::SyncSender<Response>),
    /// The listener failed; the daemon stops with this error.
    Failed(Error),
    /// The read side finishes the requests queued before this and stops.
    Stop,
}

/// Connections and request activity, shared by the accept loop, the connection threads and
/// the writer loop.
struct Activity {
    start: Instant,
    /// Milliseconds after `start` when the last request was answered or background work ran.
    last_ms: AtomicU64,
    clients: AtomicUsize,
    stopping: AtomicBool,
}

impl Activity {
    fn touch(&self) { self.last_ms.store(self.start.elapsed().as_millis() as u64, Ordering::Relaxed); }
    fn last(&self) -> Instant { self.start + Duration::from_millis(self.last_ms.load(Ordering::Relaxed)) }
}

/// The daemon answers requests on two threads: a writer, which runs every operation that
/// changes knowledge and the background work, and a read side, which answers queries on its
/// own connections (see `Engine::open_reader` and `engine::read_side`). A query therefore
/// never waits for an import, an embedding, a large write or a maintenance step. Connections
/// are accepted on a thread of their own, and each loop waits on its channel, so a request is
/// picked up as soon as it arrives.
fn run_inner(paths: Paths, idle_seconds: Option<u64>, ready: Option<mpsc::SyncSender<std::result::Result<(), String>>>) -> Result<()> {
    let lock = std::fs::OpenOptions::new().create(true).truncate(false).read(true).write(true).open(paths.lock())?;
    if let Err(error) = fs2::FileExt::try_lock_exclusive(&lock) {
        if error.kind() == std::io::ErrorKind::WouldBlock {
            if ready.is_some() { return Err(Error::Unavailable("Another worker owns this data directory; stop it with `zhishu daemon stop` before serving".into())); }
            return Ok(());
        }
        return Err(error.into());
    }
    let mut engine = Engine::open(paths.clone())?;
    let (read_sender, read_receiver) = mpsc::sync_channel::<Message>(32);
    // A resident service (no idle exit) prepares its read side for the first query.
    let reader = start_reader(paths.clone(), engine.shared(), read_receiver, idle_seconds.is_none())?;
    let options = ListenerOptions::new().name(socket_name(&paths)?).try_overwrite(true);
    #[cfg(windows)]
    let options = {
        use interprocess::os::windows::{local_socket::ListenerOptionsExt, security_descriptor::SecurityDescriptor};
        let sddl = widestring::U16CString::from_str("D:P(A;;GA;;;OW)").map_err(|e| Error::Internal(e.to_string()))?;
        options.security_descriptor(SecurityDescriptor::deserialize(&sddl)?)
    };
    let listener = options.create_sync()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(paths.socket(),std::fs::Permissions::from_mode(0o600))?;
    }
    let (sender,receiver) = mpsc::sync_channel::<Message>(32);
    let activity = Arc::new(Activity { start: Instant::now(), last_ms: AtomicU64::new(0), clients: AtomicUsize::new(0), stopping: AtomicBool::new(false) });
    let acceptor = {
        let (activity, sender, read_sender) = (activity.clone(), sender.clone(), read_sender.clone());
        std::thread::Builder::new().name("zhishu-accept".into()).spawn(move || accept(listener, &activity, &sender, &read_sender))?
    };
    drop(sender);
    if let Some(ready) = ready { let _ = ready.send(Ok(())); }
    let result = serve(&mut engine, &receiver, &activity, idle_seconds, &reader);
    // Stop accepting, let the read side finish what it has queued, then close.
    activity.stopping.store(true, Ordering::SeqCst);
    let woken = Stream::connect(socket_name(&paths)?).is_ok();
    let _ = read_sender.send(Message::Stop);
    drop(read_sender);
    if woken { let _ = acceptor.join(); }
    let read_result = reader.join().unwrap_or_else(|_| Err(Error::Internal("The read side stopped unexpectedly".into())));
    engine.store.checkpoint()?;
    fs2::FileExt::unlock(&lock)?;
    result.and(read_result)
}

/// The writer loop: runs write requests, and background steps when they are due.
fn serve(engine: &mut Engine, receiver: &mpsc::Receiver<Message>, activity: &Activity, idle_seconds: Option<u64>, reader: &JoinHandle<Result<()>>) -> Result<()> {
    loop {
        let idle_deadline = idle_seconds.map(|seconds| activity.last() + Duration::from_secs(seconds));
        let deadline = match (engine.next_background(), idle_deadline) {
            (Some(due), Some(idle)) => Some(due.min(idle)),
            (due, idle) => due.or(idle),
        };
        let message = match deadline {
            Some(deadline) => receiver.recv_timeout(deadline.saturating_duration_since(Instant::now())),
            None => receiver.recv().map_err(|_| mpsc::RecvTimeoutError::Disconnected),
        };
        match message {
            Ok(Message::Request(request, reply)) => {
                let stop = request.protocol_version == PROTOCOL_VERSION && matches!(request.operation, Operation::Stop);
                let response = engine.handle(request);
                let success = matches!(response.result, Outcome::Ok { .. });
                let _ = reply.send(response);
                activity.touch();
                if stop && success {
                    // Allow the socket writers to flush the acknowledged stop response.
                    let until = Instant::now() + Duration::from_secs(1);
                    while activity.clients.load(Ordering::SeqCst) > 0 && Instant::now() < until {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    return Ok(());
                }
            }
            Ok(Message::Failed(error)) => return Err(error),
            Ok(Message::Stop) => return Ok(()),
            Err(mpsc::RecvTimeoutError::Timeout) => {
                #[cfg(feature = "server")]
                {
                    if engine.has_pending_work() { activity.touch(); }
                    engine.background();
                    if engine.has_pending_work() { activity.touch(); }
                }
                engine.release_idle();
                let idle = idle_seconds.is_some_and(|seconds| activity.last().elapsed() >= Duration::from_secs(seconds));
                if idle && activity.clients.load(Ordering::SeqCst) == 0 { return Ok(()); }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
        }
        if reader.is_finished() { return Err(Error::Internal("The read side stopped unexpectedly".into())); }
    }
}

/// Opens the read side on a thread of its own (its engine stays on that thread) and waits
/// until it is open. With `warm_up` it then loads the model and the vector table before the
/// first request (see `Engine::warm_up`); requests that arrive meanwhile wait for it.
fn start_reader(paths: Paths, shared: Arc<Shared>, receiver: mpsc::Receiver<Message>, warm_up: bool) -> Result<JoinHandle<Result<()>>> {
    let (opened_sender, opened) = mpsc::sync_channel(1);
    let reader = std::thread::Builder::new().name("zhishu-reader".into()).spawn(move || {
        let mut engine = match Engine::open_reader(paths, shared) {
            Ok(engine) => { let _ = opened_sender.send(Ok(())); engine }
            Err(error) => { let message = error.to_string(); let _ = opened_sender.send(Err(error)); return Err(Error::Internal(message)); }
        };
        #[cfg(feature = "server")]
        if warm_up {
            let start = Instant::now();
            match engine.warm_up() {
                Ok(()) => eprintln!("Query side warmed up in {} ms", start.elapsed().as_millis()),
                Err(error) => eprintln!("Query side warm-up failed after {} ms: {error}", start.elapsed().as_millis()),
            }
        }
        #[cfg(not(feature = "server"))]
        let _ = warm_up;
        loop {
            match receiver.recv_timeout(Duration::from_secs(10)) {
                Ok(Message::Request(request, reply)) => { let _ = reply.send(engine.handle(request)); }
                Ok(Message::Stop | Message::Failed(_)) | Err(mpsc::RecvTimeoutError::Disconnected) => return Ok(()),
                Err(mpsc::RecvTimeoutError::Timeout) => engine.release_idle(),
            }
        }
    })?;
    match opened.recv() {
        Ok(Ok(())) => Ok(reader),
        Ok(Err(error)) => { let _ = reader.join(); Err(error) }
        Err(_) => Err(Error::Internal("The read side stopped while opening".into())),
    }
}

/// Accepts connections until the daemon stops; each connection gets a thread that passes its
/// request to the read side or the writer and returns the response.
fn accept(listener: Listener, activity: &Arc<Activity>, sender: &mpsc::SyncSender<Message>, read_sender: &mpsc::SyncSender<Message>) {
    let mut failures = 0_u32;
    loop {
        let connection = match listener.accept() {
            Ok(connection) => connection,
            Err(error) => {
                if activity.stopping.load(Ordering::SeqCst) { return; }
                // A listener that keeps failing stops the daemon, as before; a client may then
                // start a new one.
                failures += 1;
                if failures >= 100 { let _ = sender.send(Message::Failed(error.into())); return; }
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
        };
        failures = 0;
        if activity.stopping.load(Ordering::SeqCst) { return; }
        if activity.clients.load(Ordering::SeqCst) >= 32 { drop(connection); continue; }
        activity.clients.fetch_add(1, Ordering::SeqCst);
        let (shared, sender, read_sender) = (activity.clone(), sender.clone(), read_sender.clone());
        let spawned = std::thread::Builder::new().name("zhishu-connection".into()).spawn(move || {
            let activity = shared;
            let mut stream = BufReader::new(connection);
            let response = match read_message::<Request>(&mut stream) {
                Ok(request) => {
                    let id = request.request_id.clone();
                    let (reply, response) = mpsc::sync_channel(1);
                    let target = if request.protocol_version == PROTOCOL_VERSION && read_side(&request.operation) { &read_sender } else { &sender };
                    let stopped = || Response::from_result(id.clone(), Err(Error::Unavailable("Daemon stopped".into())));
                    if target.send(Message::Request(request, reply)).is_ok() { response.recv().unwrap_or_else(|_| stopped()) } else { stopped() }
                }
                Err(error) => Response::from_result(String::new(), Err(error)),
            };
            if let Err(error) = write_message(&response, stream.get_mut()) {
                let fallback = Response::from_result(response.request_id, Err(error));
                let _ = write_message(&fallback, stream.get_mut());
            }
            activity.touch();
            activity.clients.fetch_sub(1, Ordering::SeqCst);
        });
        if spawned.is_err() { activity.clients.fetch_sub(1, Ordering::SeqCst); }
    }
}
