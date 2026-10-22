use std::{env, fs, path::{Path, PathBuf}, process::Command};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use crate::{absolute, common::{checked_output, cli, copy_atomic, hash_file, run as command, write_atomic}, package::symlink, smoke::wait_for_stop};

struct Locations { prefix: PathBuf, bin: PathBuf, applications: PathBuf, desktop: PathBuf }

pub fn run(root: &Path, prefix: &Path, model: &Path) -> Result<Value> {
    ensure!(cfg!(target_os = "linux"), "Desktop deployment currently supports Linux; use native packages on other systems");
    let base = directories::BaseDirs::new().context("Cannot locate the user home directory")?;
    let data = env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| base.home_dir().join(".local/share"));
    let desktop = String::from_utf8(checked_output(Command::new("xdg-user-dir").arg("DESKTOP"))?.stdout)?;
    install(root, &Locations { prefix: absolute(prefix)?, bin: base.home_dir().join(".local/bin"), applications: data.join("applications"), desktop: PathBuf::from(desktop.trim()) }, model)
}

fn install(root: &Path, locations: &Locations, model: &Path) -> Result<Value> {
    ensure!(locations.desktop.is_dir(), "Desktop directory does not exist: {}", locations.desktop.display());
    let model = model.canonicalize().context("Find offline model directory")?;
    fs::create_dir_all(&locations.prefix)?;
    let prefix = locations.prefix.canonicalize()?;
    for name in ["zhishu", "zhishu-desktop"] {
        ensure!(root.join("target/release").join(name).is_file(), "Build release binaries before deploying");
        check_link(&locations.bin.join(name), &prefix.join(name))?;
    }
    for path in [prefix.join("bin"), prefix.join("assets"), prefix.join("data"), locations.bin.clone(), locations.applications.clone()] {
        fs::create_dir_all(path)?;
    }
    let data = prefix.join("data");
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(&data, fs::Permissions::from_mode(0o700))?; }
    let binary = prefix.join("bin/zhishu");
    if binary.exists() && data.join("daemon.sock").exists() {
        cli(&binary, &data, &["daemon", "stop"], None, "ok")?;
        wait_for_stop(&data)?;
    }
    for name in ["zhishu", "zhishu-desktop"] {
        copy_atomic(&root.join("target/release").join(name), &prefix.join("bin").join(name))?;
        let script = format!("#!/bin/sh\nexec {} --data-dir {} \"$@\"\n", shell_quote(&prefix.join("bin").join(name))?, shell_quote(&data)?);
        write_atomic(&prefix.join(name), script.as_bytes(), true)?;
    }
    for name in ["zhishu.svg", "model-manifest.json", "validation-report.json", "search-validation-report.json", "FONT-LICENSE.txt", "FONT-NOTICE.txt"] {
        copy_atomic(&root.join("assets").join(name), &prefix.join("assets").join(name))?;
    }
    for name in ["README.md", "LICENSE"] { copy_atomic(&root.join(name), &prefix.join(name))?; }
    cli(&binary, &data, &["init", "--offline-model", model.to_str().context("Model path is not UTF-8")?], None, "ok")?;
    for name in ["zhishu", "zhishu-desktop"] {
        let link = locations.bin.join(name);
        if fs::symlink_metadata(&link).is_err() { symlink(&prefix.join(name), &link)?; }
    }
    let executable = desktop_exec(&prefix.join("zhishu-desktop"))?;
    let desktop = format!("[Desktop Entry]\nType=Application\nName=知书\nName[en]=Zhishu\nComment=本地经验知识库\nExec={executable}\nTryExec={}\nIcon={}\nTerminal=false\nCategories=Utility;\nStartupWMClass=zhishu\n",
        desktop_value(&prefix.join("zhishu-desktop"))?, desktop_value(&prefix.join("assets/zhishu.svg"))?);
    let menu = locations.applications.join("zhishu.desktop");
    let shortcut = locations.desktop.join("知书.desktop");
    for path in [&menu, &shortcut] {
        write_atomic(path, desktop.as_bytes(), true)?;
        command(Command::new("desktop-file-validate").arg(path))?;
    }
    command(Command::new("update-desktop-database").arg(&locations.applications))?;
    let trusted = Command::new("gio").arg("set").arg(&shortcut).args(["metadata::trusted", "true"]).output()?;
    let status = cli(&binary, &data, &["status"], None, "ok")?;
    Ok(json!({"prefix":prefix, "data_dir":data, "cli":prefix.join("zhishu"),
        "desktop_entry":shortcut, "application_entry":menu, "desktop_trusted":trusted.status.success(),
        "desktop_trust_error":if trusted.status.success() { None } else { Some(String::from_utf8_lossy(&trusted.stderr).into_owned()) },
        "status":status, "binaries_sha256":{"zhishu":hash_file(&binary)?, "zhishu-desktop":hash_file(&prefix.join("bin/zhishu-desktop"))?}}))
}

fn check_link(link: &Path, expected: &Path) -> Result<()> {
    match fs::symlink_metadata(link) {
        Ok(metadata) => ensure!(metadata.file_type().is_symlink()
            && (fs::read_link(link)? == expected || link.canonicalize().ok().as_deref() == Some(expected)),
            "Refusing to replace an unrelated command: {}", link.display()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {},
        Err(e) => return Err(e.into()),
    }
    Ok(())
}

fn shell_quote(path: &Path) -> Result<String> {
    Ok(format!("'{}'", path.to_str().context("Launcher path is not UTF-8")?.replace('\'', "'\"'\"'")))
}

fn escape_desktop(text: &str) -> String {
    text.replace('\\', "\\\\").replace('\n', "\\n").replace('\r', "\\r").replace('\t', "\\t")
}

fn desktop_value(path: &Path) -> Result<String> {
    Ok(escape_desktop(path.to_str().context("Desktop path is not UTF-8")?))
}

fn desktop_exec(path: &Path) -> Result<String> {
    let text = path.to_str().context("Desktop path is not UTF-8")?;
    let quoted = text.replace('\\', "\\\\").replace('"', "\\\"").replace('$', "\\$").replace('`', "\\`").replace('%', "%%");
    Ok(escape_desktop(&format!("\"{quoted}\"")))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn shell_paths_are_literal_and_unrelated_commands_are_preserved() {
        let path = Path::new("/a b/'$(printf unsafe)`suffix`");
        let output = checked_output(Command::new("sh").args(["-c", &format!("printf '%s' {}", shell_quote(path).unwrap())])).unwrap();
        assert_eq!(String::from_utf8(output.stdout).unwrap(), path.to_str().unwrap());
        let root = crate::project_root().join("target/xtask-tests");
        fs::create_dir_all(&root).unwrap();
        let directory = tempfile::tempdir_in(root).unwrap();
        let command = directory.path().join("zhishu");
        fs::write(&command, "existing command").unwrap();
        assert!(check_link(&command, Path::new("/another/zhishu")).is_err());
        assert_eq!(fs::read_to_string(command).unwrap(), "existing command");
    }

    #[test]
    #[ignore = "requires release binaries, local pinned model, and Linux desktop tools"]
    fn deployment_preserves_data_and_uses_isolated_desktop_locations() {
        let root = crate::project_root();
        fs::create_dir_all(root.join(".local")).unwrap();
        let temporary = tempfile::Builder::new().prefix("i-").tempdir_in(root.join(".local")).unwrap();
        let locations = Locations { prefix:temporary.path().join("app's dir"), bin:temporary.path().join("bin"),
            applications:temporary.path().join("menu"), desktop:temporary.path().join("desktop") };
        fs::create_dir_all(&locations.desktop).unwrap();
        let model = root.join(".local/validation/model");
        let first = install(root, &locations, &model).unwrap();
        assert_eq!(first["status"]["entries"], 0);
        let entry = fs::read_to_string(locations.applications.join("zhishu.desktop")).unwrap();
        let expected = include_str!("../../assets/zhishu.desktop").lines().find(|line| line.starts_with("StartupWMClass=")).unwrap();
        assert!(entry.lines().any(|line| line==expected));
        let binary = locations.prefix.join("bin/zhishu");
        let data = locations.prefix.join("data");
        let id = uuid::Uuid::now_v7().to_string();
        let entry = cli(&binary, &data, &["add", "--id", &id], Some(&json!({"title":"部署保留验证", "body":"重复部署必须保留已经写入的经验。", "score":87})), "ok").unwrap();
        let second = install(root, &locations, &model).unwrap();
        assert_eq!(second["status"]["entries"], 1);
        assert_eq!(cli(&binary, &data, &["get", &id], None, "ok").unwrap(), entry);
        let response: Value = serde_json::from_slice(&checked_output(Command::new(locations.bin.join("zhishu")).arg("status")).unwrap().stdout).unwrap();
        assert_eq!(response["data"]["data_dir"], json!(data));
        cli(&binary, &data, &["daemon", "stop"], None, "ok").unwrap();
        wait_for_stop(&data).unwrap();
    }
}
