mod common;
mod deploy;
mod package;
mod smoke;

use std::path::{Path, PathBuf};
use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(about = "Build, deploy and verify zhishu using Rust and native platform tools")]
struct Arguments {
    #[command(subcommand)]
    command: Task,
}

#[derive(Subcommand)]
enum Task {
    /// Build the embedded web UI and the standalone Rust server.
    BuildServer {
        #[arg(long)] debug: bool,
        #[arg(long,default_value_t=2)] jobs: usize,
    },
    /// Package existing target/release binaries for the current operating system.
    Package,
    /// Install Linux launchers, model files and desktop entries, preserving knowledge data.
    DeployLocal {
        #[arg(long)] prefix: PathBuf,
        #[arg(long)] model_dir: PathBuf,
    },
    /// Exercise the real CLI/model and remove the generated test experience afterwards.
    Smoke {
        #[arg(long)] binary: PathBuf,
        #[arg(long)] data_dir: PathBuf,
        #[arg(long)] model_dir: PathBuf,
        #[arg(long)] output: PathBuf,
    },
}

fn main() -> Result<()> {
    let root = project_root();
    let result = match Arguments::parse().command {
        Task::BuildServer { debug, jobs } => build_server(root, debug, jobs),
        Task::Package => package::run(root),
        Task::DeployLocal { prefix, model_dir } => deploy::run(root, &prefix, &model_dir),
        Task::Smoke { binary, data_dir, model_dir, output } => smoke::run(&binary, &data_dir, &model_dir, &output),
    }?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn build_server(root: &Path, debug: bool, jobs: usize) -> Result<serde_json::Value> {
    use std::process::Command;
    anyhow::ensure!(jobs > 0, "jobs must be positive");
    let local_bun = root.join(".local/tooling").join(if cfg!(windows) { "bun.exe" } else { "bun" });
    let bun = if local_bun.is_file() { local_bun } else { PathBuf::from("bun") };
    common::run(Command::new(&bun).current_dir(root).args(["install", "--cwd", "web", "--frozen-lockfile"]))?;
    common::run(Command::new(&bun).current_dir(root).args(["--bun", "run", "--cwd", "web", "build"]))?;
    let mut cargo = Command::new("cargo");
    cargo.current_dir(root).args(["build", "--locked", "--no-default-features", "--features", "server", "--bin", "zhishu", "-j"]).arg(jobs.to_string());
    if !debug { cargo.arg("--release"); }
    let protoc = root.join(".local/tooling/protoc/bin").join(if cfg!(windows) { "protoc.exe" } else { "protoc" });
    if std::env::var_os("PROTOC").is_none() && protoc.is_file() { cargo.env("PROTOC", protoc); }
    common::run(&mut cargo)?;
    let binary = root.join("target").join(if debug { "debug" } else { "release" }).join(format!("zhishu{}", std::env::consts::EXE_SUFFIX));
    Ok(serde_json::json!({"binary":binary,"sha256":common::hash_file(&binary)?,"profile":if debug { "debug" } else { "release" }}))
}

fn project_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is inside the workspace")
}

fn absolute(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() { return Ok(path.to_owned()); }
    Ok(std::env::current_dir().context("Read current directory")?.join(path))
}
