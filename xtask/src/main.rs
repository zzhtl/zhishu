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
        Task::Package => package::run(root),
        Task::DeployLocal { prefix, model_dir } => deploy::run(root, &prefix, &model_dir),
        Task::Smoke { binary, data_dir, model_dir, output } => smoke::run(&binary, &data_dir, &model_dir, &output),
    }?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

fn project_root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("xtask is inside the workspace")
}

fn absolute(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() { return Ok(path.to_owned()); }
    Ok(std::env::current_dir().context("Read current directory")?.join(path))
}
