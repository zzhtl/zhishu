use std::{collections::BTreeMap, env, fs, path::{Path, PathBuf}, process::Command};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use crate::common::{checked_output, copy, hash_file, run as command, write_json};

pub fn run(root: &Path) -> Result<Value> {
    let metadata: Value = serde_json::from_slice(&checked_output(Command::new("cargo")
        .current_dir(root).args(["metadata", "--no-deps", "--format-version", "1"]))?.stdout)?;
    let version = metadata["packages"].as_array().context("Cargo metadata lacks packages")?.iter()
        .find(|p| p["name"] == "zhishu").and_then(|p| p["version"].as_str()).context("Find zhishu version")?;
    let system = match env::consts::OS { "macos" => "darwin", other => other };
    let arch = match (system, env::consts::ARCH) { ("windows", "x86_64") => "amd64", ("darwin", "aarch64") => "arm64", (_, arch) => arch };
    let name = format!("zhishu-{version}-{system}-{arch}");
    let dist = root.join("dist");
    fs::create_dir_all(&dist)?;
    // A fresh stage prevents stale files from earlier packages entering a new release.
    let staging = tempfile::Builder::new().prefix(".package-").tempdir_in(&dist)?;
    let stage = staging.path().join(&name);
    let artifacts = match system {
        "linux" => linux(root, &dist, &stage, &name, version)?,
        "windows" => windows(root, &dist, &stage, &name, version)?,
        "darwin" => macos(root, &dist, &stage, &name, version)?,
        _ => bail!("Unsupported packaging system: {system}"),
    };
    let mut hashes = BTreeMap::new();
    for artifact in artifacts {
        hashes.insert(artifact.file_name().context("Missing artifact filename")?.to_string_lossy().into_owned(), hash_file(&artifact)?);
    }
    let report = json!(hashes);
    write_json(&dist.join(format!("{name}-checksums.json")), &report)?;
    Ok(report)
}

fn payload(root: &Path, destination: &Path) -> Result<()> {
    fs::create_dir_all(destination.join("assets"))?;
    let release = root.join("target/release");
    for binary in ["zhishu", "zhishu-desktop"] {
        let filename = format!("{binary}{}", env::consts::EXE_SUFFIX);
        copy(&release.join(&filename), &destination.join(&filename))?;
    }
    for entry in fs::read_dir(&release)? {
        let entry = entry?;
        let name = entry.file_name();
        let text = name.to_string_lossy();
        if entry.path().is_file() && (text.ends_with(".dll") || text.ends_with(".dylib") || text.contains(".so")) {
            copy(&entry.path(), &destination.join(name))?;
        }
    }
    for name in ["README.md", "LICENSE"] { copy(&root.join(name), &destination.join(name))?; }
    fs::create_dir_all(destination.join("docs"))?;
    for name in ["server.md", "api.md", "architecture.md"] { copy(&root.join("docs").join(name), &destination.join("docs").join(name))?; }
    for name in ["model-manifest.json", "validation-report.json", "search-validation-report.json", "server-validation-report.json", "FONT-LICENSE.txt", "FONT-NOTICE.txt"] {
        copy(&root.join("assets").join(name), &destination.join("assets").join(name))?;
    }
    Ok(())
}

fn linux(root: &Path, dist: &Path, stage: &Path, name: &str, version: &str) -> Result<Vec<PathBuf>> {
    payload(root, &stage.join("bin"))?;
    copy(&root.join("scripts/install-linux.sh"), &stage.join("install.sh"))?;
    #[cfg(unix)]
    { use std::os::unix::fs::PermissionsExt; fs::set_permissions(stage.join("install.sh"), fs::Permissions::from_mode(0o755))?; }
    for name in ["zhishu.desktop", "zhishu.svg"] { copy(&root.join("assets").join(name), &stage.join(name))?; }
    let archive = dist.join(format!("{name}.tar.gz"));
    command(Command::new("tar").arg("-czf").arg(&archive).arg("-C").arg(stage.parent().context("Missing stage parent")?).arg(name))?;
    let package = stage.with_file_name(format!("{name}-deb"));
    payload(root, &package.join("usr/lib/zhishu"))?;
    fs::create_dir_all(package.join("usr/bin"))?;
    for binary in ["zhishu", "zhishu-desktop"] {
        symlink(Path::new(&format!("../lib/zhishu/{binary}")), &package.join("usr/bin").join(binary))?;
    }
    for (folder, asset) in [("usr/share/applications", "zhishu.desktop"), ("usr/share/icons/hicolor/scalable/apps", "zhishu.svg")] {
        fs::create_dir_all(package.join(folder))?;
        copy(&root.join("assets").join(asset), &package.join(folder).join(asset))?;
    }
    let mut versions = String::new();
    for binary in ["zhishu", "zhishu-desktop"] {
        versions.push_str(&String::from_utf8(checked_output(Command::new("readelf").arg("--version-info").arg(root.join("target/release").join(binary)))?.stdout)?);
    }
    let glibc = required_glibc(&versions)?;
    let architecture = match env::consts::ARCH { "x86_64" => "amd64", "aarch64" => "arm64", arch => bail!("Unsupported deb architecture: {arch}") };
    fs::create_dir_all(package.join("DEBIAN"))?;
    fs::write(package.join("DEBIAN/control"), format!(
        "Package: zhishu\nVersion: {version}\nArchitecture: {architecture}\nMaintainer: zhishu contributors\nSection: utils\nPriority: optional\nDepends: libc6 (>= {glibc}), libgcc-s1, libstdc++6, libx11-6, libxkbcommon0, libgl1\nDescription: Local, correctable experience knowledge base with CLI and egui desktop\n"))?;
    let deb = dist.join(format!("{name}.deb"));
    command(Command::new("dpkg-deb").args(["--root-owner-group", "--build"]).arg(package).arg(&deb))?;
    Ok(vec![archive, deb])
}

fn windows(root: &Path, dist: &Path, stage: &Path, name: &str, version: &str) -> Result<Vec<PathBuf>> {
    payload(root, stage)?;
    copy(&root.join("scripts/windows-path.ps1"), &stage.join("windows-path.ps1"))?;
    let archive = dist.join(format!("{name}.zip"));
    command(Command::new("powershell.exe").args(["-NoProfile", "-NonInteractive", "-Command",
        "$ErrorActionPreference='Stop'; Compress-Archive -LiteralPath $env:ZHISHU_STAGE_PATH -DestinationPath $env:ZHISHU_ARCHIVE_PATH -Force"])
        .env("ZHISHU_STAGE_PATH", stage).env("ZHISHU_ARCHIVE_PATH", &archive))?;
    let mut paths = Vec::new();
    collect_paths(stage, &mut paths)?;
    let mut removals = String::new();
    for path in paths.iter().filter(|p| p.is_file()) {
        removals.push_str(&format!("Delete \"$INSTDIR\\{}\"\n", nsis_escape(&path.strip_prefix(stage)?.to_string_lossy().replace('/', "\\"))));
    }
    paths.sort_by_key(|p| std::cmp::Reverse(p.components().count()));
    for path in paths.iter().filter(|p| p.is_dir()) {
        removals.push_str(&format!("RMDir \"$INSTDIR\\{}\"\n", nsis_escape(&path.strip_prefix(stage)?.to_string_lossy().replace('/', "\\"))));
    }
    let manifest = stage.with_file_name("uninstall-files.nsh");
    fs::write(&manifest, removals)?;
    let compiler = env::var_os("ProgramFiles(x86)").map(PathBuf::from)
        .map(|p| p.join("NSIS/makensis.exe")).filter(|p| p.is_file()).unwrap_or_else(|| "makensis".into());
    let installer = dist.join(format!("{name}-setup.exe"));
    command(Command::new(compiler).arg(format!("/DVERSION={version}"))
        .arg(format!("/DPAYLOAD={}", stage.display())).arg(format!("/DDELETE_MANIFEST={}", manifest.display()))
        .arg(format!("/DOUTPUT={}", installer.display())).arg(root.join("scripts/installer.nsi")))?;
    Ok(vec![archive, installer])
}

fn macos(root: &Path, dist: &Path, stage: &Path, name: &str, version: &str) -> Result<Vec<PathBuf>> {
    let app = stage.join("知书.app");
    payload(root, &app.join("Contents/MacOS"))?;
    // Cargo package versions cannot contain XML delimiters.
    fs::write(app.join("Contents/Info.plist"), format!(r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>知书</string><key>CFBundleDisplayName</key><string>知书</string>
<key>CFBundleIdentifier</key><string>cn.zhishu.desktop</string>
<key>CFBundleVersion</key><string>{version}</string><key>CFBundleShortVersionString</key><string>{version}</string>
<key>CFBundleExecutable</key><string>zhishu-desktop</string><key>CFBundlePackageType</key><string>APPL</string>
<key>LSMinimumSystemVersion</key><string>12.0</string><key>NSHighResolutionCapable</key><true/>
</dict></plist>
"#))?;
    command(Command::new("codesign").args(["--force", "--deep", "--sign", "-"]).arg(&app))?;
    symlink(Path::new("/Applications"), &stage.join("Applications"))?;
    let dmg = dist.join(format!("{name}.dmg"));
    command(Command::new("hdiutil").args(["create", "-ov", "-volname", "知书", "-srcfolder"]).arg(stage).arg(&dmg))?;
    Ok(vec![dmg])
}

pub fn symlink(source: &Path, destination: &Path) -> Result<()> {
    #[cfg(unix)]
    std::os::unix::fs::symlink(source, destination)?;
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(source, destination)?;
    Ok(())
}

fn collect_paths(directory: &Path, output: &mut Vec<PathBuf>) -> Result<()> {
    let mut entries = fs::read_dir(directory)?.map(|e| e.map(|e| e.path())).collect::<std::io::Result<Vec<_>>>()?;
    entries.sort();
    for path in entries {
        if path.is_dir() { collect_paths(&path, output)?; }
        output.push(path);
    }
    Ok(())
}

fn nsis_escape(text: &str) -> String { text.replace('$', "$$").replace('"', "$\\\"") }

fn required_glibc(text: &str) -> Result<String> {
    let versions = text.split("GLIBC_").skip(1).filter_map(|part| {
        let version: String = part.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
        let components = version.split('.').map(str::parse::<u32>).collect::<std::result::Result<Vec<_>, _>>().ok()?;
        Some((components, version))
    });
    let (_, version) = versions.max().context("No GLIBC symbol version found in Linux release binaries")?;
    ensure!(!version.is_empty(), "Missing GLIBC version");
    Ok(version)
}

#[cfg(test)]
mod tests {
    #[test]
    fn glibc_versions_are_compared_numerically() {
        assert_eq!(super::required_glibc("GLIBC_2.9 GLIBC_2.39 GLIBC_2.3.4 GLIBC_PRIVATE").unwrap(), "2.39");
        assert!(super::required_glibc("GLIBCXX_3.4.30").is_err());
    }
}
