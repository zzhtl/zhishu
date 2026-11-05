use std::{io::BufReader, sync::{Arc, atomic::{AtomicUsize,Ordering}, mpsc}, time::{Duration,Instant}};
use interprocess::local_socket::{prelude::*, ListenerOptions, ListenerNonblockingMode};
use crate::{client::socket_name, engine::Engine, error::{Error,Result}, paths::Paths, protocol::*};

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
    let options = ListenerOptions::new().name(socket_name(&paths)?)
        .nonblocking(ListenerNonblockingMode::Accept).try_overwrite(true);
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
    let (sender,receiver) = mpsc::sync_channel::<(Request,mpsc::SyncSender<Response>)>(32);
    let clients = Arc::new(AtomicUsize::new(0));
    let mut last_request = Instant::now();
    if let Some(ready) = ready { let _ = ready.send(Ok(())); }
    loop {
        match listener.accept() {
            Ok(connection) => {
                if clients.load(Ordering::Relaxed) >= 32 { drop(connection); continue; }
                clients.fetch_add(1,Ordering::Relaxed);
                let clients = clients.clone();
                let sender = sender.clone();
                std::thread::spawn(move || {
                    let mut stream = BufReader::new(connection);
                    let response = match read_message::<Request>(&mut stream) {
                        Ok(request) => {
                            let id = request.request_id.clone();
                            let (reply,response) = mpsc::sync_channel(1);
                            if sender.send((request,reply)).is_ok() {
                                response.recv().unwrap_or_else(|_| Response::from_result(id,Err(Error::Unavailable("Daemon stopped".into()))))
                            } else { Response::from_result(id,Err(Error::Unavailable("Daemon stopped".into()))) }
                        }
                        Err(error) => Response::from_result(String::new(),Err(error)),
                    };
                    if let Err(error) = write_message(&response,stream.get_mut()) {
                        let fallback = Response::from_result(response.request_id,Err(error));
                        let _ = write_message(&fallback,stream.get_mut());
                    }
                    clients.fetch_sub(1,Ordering::Relaxed);
                });
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(error) => return Err(error.into()),
        }
        match receiver.recv_timeout(Duration::from_millis(20)) {
            Ok((request,reply)) => {
                let stop = request.protocol_version == PROTOCOL_VERSION && matches!(request.operation,Operation::Stop);
                let response = engine.handle(request);
                let success = matches!(response.result,Outcome::Ok { .. });
                let _ = reply.send(response);
                last_request = Instant::now();
                if stop && success {
                    // Allow the socket writer to flush the acknowledged stop response.
                    let until = Instant::now() + Duration::from_secs(1);
                    while clients.load(Ordering::Relaxed) > 0 && Instant::now() < until {
                        std::thread::sleep(Duration::from_millis(5));
                    }
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                #[cfg(feature = "server")]
                if engine.has_pending_work() { last_request = Instant::now(); }
                #[cfg(feature = "server")]
                engine.background();
                let pending = false;
                #[cfg(feature = "server")]
                let pending = pending || engine.has_pending_work();
                if !pending && idle_seconds.is_some_and(|seconds| last_request.elapsed() >= Duration::from_secs(seconds)) { break; }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    engine.store.checkpoint()?;
    drop(listener);
    fs2::FileExt::unlock(&lock)?;
    Ok(())
}
