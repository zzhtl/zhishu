use std::{env, fs, io::Write, os::unix::fs::{PermissionsExt, symlink}, path::{Path, PathBuf}, process::Command};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};

pub fn run(prefix: Option<PathBuf>) -> Result<Value> {
    let base = directories::BaseDirs::new().context("Cannot locate the user home directory")?;
    let data = env::var_os("XDG_DATA_HOME").map(PathBuf::from).filter(|path| path.is_absolute())
        .unwrap_or_else(|| base.home_dir().join(".local/share"));
    let prefix = prefix.unwrap_or_else(|| data.join("zhishu-app"));
    let bin = base.home_dir().join(".local/bin");
    let desktop = directories::UserDirs::new().and_then(|dirs| dirs.desktop_dir().map(Path::to_owned))
        .filter(|path| path != base.home_dir());
    let executable = env::current_exe()?.canonicalize()?;
    let source = executable.parent().context("Cannot locate release binaries")?;
    let mut result = install(source, &prefix, &bin, &data, desktop.as_deref())?;
    let mut warnings = Vec::new();
    let mut trusted = false;
    if let Some(path) = &desktop {
        trusted = Command::new("gio").arg("set").arg(path.join("知书.desktop")).args(["metadata::trusted", "true"])
            .output().is_ok_and(|output| output.status.success());
        if !trusted { warnings.push("Desktop shortcut created; this desktop may require choosing Allow Launching once.".to_owned()); }
    } else {
        warnings.push("Desktop directory is disabled or unavailable; use the application menu.".to_owned());
    }
    // Menu caches are optional desktop integration; installation also works without these tools.
    let _ = Command::new("update-desktop-database").arg(data.join("applications")).output();
    if !env::var_os("PATH").is_some_and(|paths| env::split_paths(&paths).any(|path| path == bin)) {
        warnings.push(format!("Add {} to PATH to invoke zhishu by name.", bin.display()));
    }
    result["desktop_trusted"] = json!(trusted);
    result["warnings"] = json!(warnings);
    Ok(result)
}

fn install(source: &Path, prefix: &Path, bin: &Path, data: &Path, desktop: Option<&Path>) -> Result<Value> {
    for name in ["zhishu", "zhishu-desktop"] {
        let path = source.join(name);
        ensure!(path.is_file() && fs::metadata(&path)?.permissions().mode() & 0o111 != 0,
            "Missing executable {}; keep both release binaries in the same directory", path.display());
    }
    fs::create_dir_all(prefix)?;
    let prefix = prefix.canonicalize()?;
    // Validate desktop paths and existing commands before replacing installed files.
    let entry = desktop_entry(&prefix)?;
    for name in ["zhishu", "zhishu-desktop"] {
        let link = bin.join(name);
        match fs::symlink_metadata(&link) {
            Ok(metadata) => ensure!(metadata.file_type().is_symlink() && fs::read_link(&link)? == prefix.join(name),
                "Refusing to replace an unrelated command: {}", link.display()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {},
            Err(error) => return Err(error.into()),
        }
    }
    fs::create_dir_all(bin)?;
    for name in ["zhishu", "zhishu-desktop"] {
        copy_atomic(&source.join(name), &prefix.join(name))?;
    }
    // Some release configurations ship ONNX Runtime alongside the executables.
    for item in fs::read_dir(source)? {
        let item = item?;
        if item.path().is_file() && item.file_name().to_string_lossy().contains(".so") {
            copy_atomic(&item.path(), &prefix.join(item.file_name()))?;
        }
    }
    for (name, contents) in [
        ("assets/zhishu.svg", include_str!("../assets/zhishu.svg")),
        ("assets/model-manifest.json", include_str!("../assets/model-manifest.json")),
        ("assets/FONT-LICENSE.txt", include_str!("../assets/FONT-LICENSE.txt")),
        ("assets/FONT-NOTICE.txt", include_str!("../assets/FONT-NOTICE.txt")),
        ("LICENSE", include_str!("../LICENSE")),
    ] {
        write_atomic(&prefix.join(name), contents.as_bytes(), false)?;
    }
    let icon = data.join("icons/hicolor/scalable/apps/zhishu.svg");
    write_atomic(&icon, include_bytes!("../assets/zhishu.svg"), false)?;
    for name in ["zhishu", "zhishu-desktop"] {
        let link = bin.join(name);
        if fs::symlink_metadata(&link).is_err() { symlink(prefix.join(name), link)?; }
    }
    let menu = data.join("applications/zhishu.desktop");
    write_atomic(&menu, entry.as_bytes(), false)?;
    let shortcut = desktop.map(|path| path.join("知书.desktop"));
    if let Some(path) = &shortcut {
        write_atomic(path, entry.as_bytes(), true)?;
    }
    Ok(json!({"prefix":prefix, "cli":bin.join("zhishu"), "application_entry":menu,
        "desktop_entry":shortcut, "icon":icon}))
}

fn copy_atomic(source: &Path, destination: &Path) -> Result<()> {
    if destination.canonicalize().ok().as_deref() == Some(source.canonicalize()?.as_path()) { return Ok(()); }
    let temporary = tempfile::NamedTempFile::new_in(destination.parent().context("Missing destination parent")?)?;
    fs::copy(source, temporary.path())?;
    temporary.as_file().sync_all()?;
    temporary.persist(destination).map_err(|error| error.error)?;
    Ok(())
}

fn write_atomic(path: &Path, contents: &[u8], executable: bool) -> Result<()> {
    let parent = path.parent().context("Missing destination parent")?;
    fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(contents)?;
    temporary.as_file().set_permissions(fs::Permissions::from_mode(if executable { 0o755 } else { 0o644 }))?;
    temporary.as_file().sync_all()?;
    temporary.persist(path).map_err(|error| error.error)?;
    Ok(())
}

fn escape_value(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r").replace('\t', "\\t")
}

fn desktop_entry(prefix: &Path) -> Result<String> {
    let executable = prefix.join("zhishu-desktop");
    let executable = executable.to_str().context("Installation path is not UTF-8")?;
    ensure!(!executable.contains('='), "Desktop executable paths cannot contain '='");
    let quoted = executable.replace('\\', "\\\\").replace('"', "\\\"").replace('$', "\\$")
        .replace('`', "\\`").replace('%', "%%");
    let icon = prefix.join("assets/zhishu.svg");
    let icon = escape_value(icon.to_str().context("Icon path is not UTF-8")?);
    Ok(include_str!("../assets/zhishu.desktop")
        .replace("Exec=zhishu-desktop", &format!("Exec={}", escape_value(&format!("\"{quoted}\""))))
        .replace("Icon=zhishu", &format!("Icon={icon}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_install_creates_shortcuts_and_preserves_data_on_upgrade() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/install-tests");
        fs::create_dir_all(&root).unwrap();
        let temporary = tempfile::tempdir_in(root).unwrap();
        let root = temporary.path();
        let source = root.join("release");
        fs::create_dir_all(&source).unwrap();
        for name in ["zhishu", "zhishu-desktop"] {
            write_atomic(&source.join(name), b"#!/bin/sh\nexit 0\n", true).unwrap();
        }
        let prefix = root.join("app's $dir % `test`");
        let bin = root.join("bin");
        let data = root.join("share");
        let desktop = root.join("桌面");
        let first = install(&source, &prefix, &bin, &data, Some(&desktop)).unwrap();
        assert_eq!(first["prefix"], json!(prefix));
        assert_eq!(fs::read(prefix.join("assets/zhishu.svg")).unwrap(), include_bytes!("../assets/zhishu.svg"));
        assert_eq!(fs::read_link(bin.join("zhishu")).unwrap(), prefix.join("zhishu"));
        let shortcut = desktop.join("知书.desktop");
        assert_ne!(fs::metadata(&shortcut).unwrap().permissions().mode() & 0o111, 0);
        assert_eq!(fs::read(&shortcut).unwrap(), fs::read(data.join("applications/zhishu.desktop")).unwrap());
        fs::create_dir_all(prefix.join("data/model")).unwrap();
        fs::write(prefix.join("data/knowledge.sqlite3"), "existing knowledge").unwrap();
        fs::write(prefix.join("data/model/model.onnx"), "existing model").unwrap();
        write_atomic(&source.join("zhishu"), b"#!/bin/sh\nexit 42\n", true).unwrap();
        install(&source, &prefix, &bin, &data, Some(&desktop)).unwrap();
        assert_eq!(Command::new(bin.join("zhishu")).status().unwrap().code(), Some(42));
        assert_eq!(fs::read_to_string(prefix.join("data/knowledge.sqlite3")).unwrap(), "existing knowledge");
        assert_eq!(fs::read_to_string(prefix.join("data/model/model.onnx")).unwrap(), "existing model");
        install(&prefix, &prefix, &bin, &data, Some(&desktop)).unwrap();
        fs::remove_file(bin.join("zhishu")).unwrap();
        fs::write(bin.join("zhishu"), "unrelated command").unwrap();
        assert!(install(&source, &prefix, &bin, &data, Some(&desktop)).is_err());
        assert_eq!(fs::read_to_string(bin.join("zhishu")).unwrap(), "unrelated command");
        fs::remove_file(source.join("zhishu-desktop")).unwrap();
        assert!(install(&source, &root.join("missing"), &bin, &data, Some(&desktop)).is_err());
        assert!(!root.join("missing").exists());
    }
}
