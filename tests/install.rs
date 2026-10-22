#![cfg(all(target_os = "linux", feature = "desktop"))]

use std::{fs, path::Path, process::Command};
use serde_json::{Value, json};

fn isolated(binary: &Path, home: &Path) -> Command {
    let mut command = Command::new(binary);
    command.env("HOME", home).env("XDG_DATA_HOME", home.join("share"))
        .env("XDG_CONFIG_HOME", home.join("config")).env("XDG_CACHE_HOME", home.join("cache"))
        .env("XDG_RUNTIME_DIR", home.join("runtime")).env("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
        .env("GIO_USE_VFS", "local").current_dir(home);
    command
}

fn response(command: &mut Command) -> Value {
    let output = command.output().unwrap();
    assert!(output.status.success(), "{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    let value: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(value["status"], "ok");
    value["data"].clone()
}

#[test]
fn release_binaries_install_without_external_assets_or_a_model() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/install-tests");
    fs::create_dir_all(&root).unwrap();
    let directory = tempfile::tempdir_in(root).unwrap();
    let home = directory.path();
    let payload = home.join("payload");
    for name in ["payload", "config", "runtime"] { fs::create_dir_all(home.join(name)).unwrap(); }
    fs::write(home.join("config/user-dirs.dirs"), "XDG_DESKTOP_DIR=\"$HOME/桌面\"\n").unwrap();
    fs::copy(env!("CARGO_BIN_EXE_zhishu"), payload.join("zhishu")).unwrap();
    fs::copy(env!("CARGO_BIN_EXE_zhishu-desktop"), payload.join("zhishu-desktop")).unwrap();
    let prefix = home.join("app with spaces");
    let result = response(isolated(&payload.join("zhishu"), home).arg("install").arg("--prefix").arg(&prefix));
    assert_eq!(result["prefix"], json!(prefix));
    assert_eq!(result["desktop_entry"], json!(home.join("桌面/知书.desktop")));
    assert!(home.join("share/icons/hicolor/scalable/apps/zhishu.svg").is_file());
    let menu = fs::read_to_string(home.join("share/applications/zhishu.desktop")).unwrap();
    assert!(menu.contains(&format!("Exec=\"{}/zhishu-desktop\"", prefix.display())));
    assert!(menu.contains(&format!("Icon={}/assets/zhishu.svg", prefix.display())));
    assert!(menu.contains("Name=知书"));
    assert_eq!(response(isolated(&home.join(".local/bin/zhishu"), home).arg("schema"))["protocol_version"], 1);
    let desktop = isolated(&home.join(".local/bin/zhishu-desktop"), home).arg("--help").output().unwrap();
    assert!(desktop.status.success(), "{}", String::from_utf8_lossy(&desktop.stderr));
    let second = response(isolated(&home.join(".local/bin/zhishu"), home).arg("install").arg("--prefix").arg(&prefix));
    assert_eq!(second["prefix"], result["prefix"]);
    assert!(!prefix.join("data").exists());
    assert!(!home.join("share/zhishu").exists());
}
