//! Shared by the evaluation examples: where and from which source a report was produced.
use std::{path::Path, process::Command};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Hardware and toolchain of the measuring machine. Missing facts are null, not guessed.
pub fn environment() -> Value {
    let cpu = std::fs::read_to_string("/proc/cpuinfo").ok()
        .and_then(|text| text.lines().find_map(|line| line.strip_prefix("model name").and_then(|rest| rest.split_once(':')).map(|(_, name)| name.trim().to_owned())));
    let memory_gib = std::fs::read_to_string("/proc/meminfo").ok()
        .and_then(|text| text.lines().find_map(|line| line.strip_prefix("MemTotal:").map(str::trim).and_then(|value| value.trim_end_matches("kB").trim().parse::<f64>().ok())))
        .map(|kib| (kib / 1024.0 / 1024.0 * 10.0).round() / 10.0);
    let distribution = std::fs::read_to_string("/etc/os-release").ok()
        .and_then(|text| text.lines().find_map(|line| line.strip_prefix("PRETTY_NAME=").map(|name| name.trim_matches('"').to_owned())));
    json!({"os":std::env::consts::OS,"arch":std::env::consts::ARCH,"distribution":distribution,
        "kernel":std::fs::read_to_string("/proc/sys/kernel/osrelease").ok().map(|value| value.trim().to_owned()),
        "cpu":cpu,"logical_cpus":std::thread::available_parallelism().ok().map(|count| count.get()),"memory_gib":memory_gib,
        "rustc":output("rustc", &["--version"], None),"profile":if cfg!(debug_assertions) { "debug" } else { "release" },
        "embedding_intra_threads":2})
}

/// Commit, branch and local modifications of the evaluated source tree.
pub fn source() -> Value {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let git = |args: &[&str]| output("git", args, Some(root));
    let base = git(&["merge-base", "HEAD", "main"]);
    // Working-tree and committed changes since main, limited to the library sources
    // that can affect retrieval results or timing.
    let changed: Option<Vec<String>> = base.as_deref().and_then(|base| git(&["diff", "--name-only", base, "--", "src"]))
        .map(|names| names.lines().map(str::to_owned).collect());
    json!({"commit":git(&["rev-parse", "HEAD"]),"branch":git(&["rev-parse", "--abbrev-ref", "HEAD"]),
        "uncommitted_changes":git(&["status", "--porcelain", "--untracked-files=no"]).map(|status| !status.is_empty()),
        "main_merge_base":base,"src_files_changed_since_main":changed,"app_version":env!("CARGO_PKG_VERSION")})
}

pub fn sha256(bytes: &[u8]) -> String { format!("{:x}", Sha256::digest(bytes)) }

/// Paths inside the repository are reported relative to it, so committed reports do not
/// depend on the checkout location; other paths are kept as given.
pub fn display_path(path: &Path) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    path.strip_prefix(root).unwrap_or(path).display().to_string()
}

fn output(program: &str, args: &[&str], directory: Option<&Path>) -> Option<String> {
    let mut command = Command::new(program);
    command.args(args);
    if let Some(directory) = directory { command.current_dir(directory); }
    let result = command.output().ok()?;
    result.status.success().then(|| String::from_utf8_lossy(&result.stdout).trim().to_owned())
}
