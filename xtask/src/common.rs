use std::{fs::{self, File}, io::{Read, Write}, path::Path, process::{Command, Output, Stdio}};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub fn checked_output(command: &mut Command) -> Result<Output> {
    let output = command.output().with_context(|| format!("Run {command:?}"))?;
    ensure!(output.status.success(), "Command {command:?} failed ({}):\n{}{}",
        output.status, String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    Ok(output)
}

pub fn run(command: &mut Command) -> Result<()> {
    let output = checked_output(command)?;
    std::io::stderr().write_all(&output.stdout)?;
    std::io::stderr().write_all(&output.stderr)?;
    Ok(())
}

pub fn hash_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("Open {}", path.display()))?;
    let mut hash = Sha256::new();
    let mut buffer = [0_u8; 65536];
    loop {
        let length = file.read(&mut buffer)?;
        if length == 0 { break; }
        hash.update(&buffer[..length]);
    }
    Ok(format!("{:x}", hash.finalize()))
}

pub fn copy(source: &Path, destination: &Path) -> Result<()> {
    fs::copy(source, destination).with_context(|| format!("Copy {} to {}", source.display(), destination.display()))?;
    Ok(())
}

pub fn copy_atomic(source: &Path, destination: &Path) -> Result<()> {
    let parent = destination.parent().context("Destination must have a parent")?;
    let temporary = tempfile::NamedTempFile::new_in(parent)?;
    copy(source, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary.persist(destination).map_err(|e| e.error)?;
    Ok(())
}

pub fn write_atomic(path: &Path, contents: &[u8], executable: bool) -> Result<()> {
    let mut temporary = tempfile::NamedTempFile::new_in(path.parent().context("Destination must have a parent")?)?;
    temporary.write_all(contents)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        temporary.as_file().set_permissions(fs::Permissions::from_mode(if executable { 0o755 } else { 0o644 }))?;
    }
    #[cfg(not(unix))]
    let _ = executable;
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|e| e.error)?;
    Ok(())
}

pub fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut contents = serde_json::to_vec_pretty(value)?;
    contents.push(b'\n');
    write_atomic(path, &contents, false)
}

/// Invoke the installed CLI protocol rather than bypassing it through database APIs.
pub fn cli(binary: &Path, data_dir: &Path, args: &[&str], input: Option<&Value>, expected: &str) -> Result<Value> {
    let mut child = Command::new(binary).arg("--data-dir").arg(data_dir).args(args)
        .stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() })
        .stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()
        .with_context(|| format!("Start CLI {}", binary.display()))?;
    if let Some(value) = input {
        let mut stdin = child.stdin.take().context("CLI stdin pipe is missing")?;
        serde_json::to_writer(&mut stdin, value)?;
    }
    let output = child.wait_with_output()?;
    let response: Value = serde_json::from_slice(&output.stdout).with_context(|| format!(
        "Invalid CLI response: {} {}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr)))?;
    ensure!(response["protocol_version"] == 1 && response["status"] == expected
        && output.status.code() == Some(if expected == "ok" { 0 } else { 1 }), "CLI {args:?} failed: {response}");
    Ok(if expected == "ok" { response["data"].clone() } else { response["error"].clone() })
}
