use std::{io::BufReader, path::PathBuf, process::{Command, Stdio}, time::{Duration, Instant}};
use interprocess::local_socket::{prelude::*, Name, Stream};
use crate::{error::{Error, Result}, paths::Paths, protocol::*};

pub fn socket_name(paths: &Paths) -> Result<Name<'static>> {
    #[cfg(unix)]
    {
        use interprocess::local_socket::GenericFilePath;
        if paths.socket().as_os_str().len() >= 100 {
            return Err(Error::Invalid("Data directory path is too long for local IPC; use a shorter --data-dir".into()));
        }
        Ok(paths.socket().to_fs_name::<GenericFilePath>()?.into_owned())
    }
    #[cfg(windows)]
    {
        use interprocess::local_socket::GenericNamespaced;
        use sha2::{Digest, Sha256};
        let hash = format!("{:x}",Sha256::digest(paths.root.to_string_lossy().to_lowercase().as_bytes()));
        Ok(format!("zhishu-{hash}").to_ns_name::<GenericNamespaced>()?.into_owned())
    }
}

pub fn call(paths: &Paths, operation: Operation) -> Result<Response> {
    let request = Request::new(operation);
    let may_start = !matches!(request.operation,Operation::Stop);
    let connection = match Stream::connect(socket_name(paths)?) {
        Ok(connection) => connection,
        Err(_) if may_start => {
            spawn_daemon(paths)?;
            let start = Instant::now();
            loop {
                match Stream::connect(socket_name(paths)?) {
                    Ok(connection) => break connection,
                    Err(error) => {
                        if start.elapsed() >= Duration::from_secs(30) {
                            return Err(Error::Unavailable(format!("Daemon did not start: {error}; inspect {}",paths.log().display())));
                        }
                        std::thread::sleep(Duration::from_millis(50));
                    }
                }
            }
        }
        Err(error) => return Err(Error::Unavailable(format!("Daemon is not running: {error}"))),
    };
    let request_id = request.request_id.clone();
    let timeout = match request.operation {
        Operation::Init { .. } | Operation::Add { .. } | Operation::Update { .. } => Duration::from_secs(1200),
        _ => Duration::from_secs(120),
    };
    let (sender,receiver) = std::sync::mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let result = exchange(connection,&request);
        let _ = sender.send(result);
    });
    receiver.recv_timeout(timeout).map_err(|_| Error::Unavailable(format!(
        "Request {request_id} timed out; its write outcome is unknown. Read the experience before retrying a mutation.")))?
}

fn exchange(mut connection: Stream, request: &Request) -> Result<Response> {
    let entity = match &request.operation {
        Operation::Add { id,.. } | Operation::Update { id,.. } | Operation::Rate { id,.. } | Operation::Delete { id,.. } => format!(" for experience {id}"),
        _ => String::new(),
    };
    write_message(request,&mut connection).map_err(|e| Error::Unavailable(format!("Request {}{entity} was interrupted ({e}); check the experience before retrying",request.request_id)))?;
    let response: Response = read_message(&mut BufReader::new(connection)).map_err(|e| Error::Unavailable(format!(
        "Request {}{entity} has no confirmed response ({e}); read the experience before retrying a mutation",request.request_id)))?;
    if response.request_id != request.request_id || response.protocol_version != PROTOCOL_VERSION {
        return Err(Error::Invalid("Incompatible or mismatched IPC response".into()));
    }
    Ok(response)
}

fn daemon_binary() -> Result<PathBuf> {
    let current = std::env::current_exe()?;
    if current.file_stem().is_some_and(|name| name == "zhishu") { return Ok(current); }
    let sibling = current.with_file_name(if cfg!(windows) { "zhishu.exe" } else { "zhishu" });
    if sibling.is_file() { return Ok(sibling); }
    Err(Error::Unavailable("The desktop installation must include the zhishu CLI binary beside it".into()))
}

/// Environment variable with the idle time, in seconds, after which a daemon started on demand
/// exits; the daemon's default (300) applies when it is unset.
pub const DAEMON_IDLE_VARIABLE: &str = "ZHISHU_DAEMON_IDLE_SECONDS";

fn daemon_idle_seconds() -> Result<Option<u64>> {
    let Some(value) = std::env::var_os(DAEMON_IDLE_VARIABLE) else { return Ok(None) };
    match value.to_str().and_then(|value| value.trim().parse::<u64>().ok()) {
        Some(seconds) if seconds > 0 => Ok(Some(seconds)),
        _ => Err(Error::Invalid(format!("{DAEMON_IDLE_VARIABLE} must be a positive whole number of seconds"))),
    }
}

fn spawn_daemon(paths: &Paths) -> Result<()> {
    let idle_seconds = daemon_idle_seconds()?;
    // Truncate at startup rather than growing an unbounded log for a local desktop tool.
    let log = std::fs::OpenOptions::new().create(true).write(true).truncate(true).open(paths.log())?;
    let mut command = Command::new(daemon_binary()?);
    command.arg("--data-dir").arg(&paths.root).arg("daemon").arg("run")
        .stdin(Stdio::null()).stdout(Stdio::null()).stderr(log);
    if let Some(seconds) = idle_seconds { command.arg("--idle-seconds").arg(seconds.to_string()); }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x08000000); // CREATE_NO_WINDOW; CLI keeps normal terminal semantics.
    }
    let mut child = command.spawn()?;
    std::thread::spawn(move || { let _ = child.wait(); });
    Ok(())
}
