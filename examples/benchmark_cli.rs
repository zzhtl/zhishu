//! Measure actual CLI round trips against an existing, isolated benchmark database.
use std::{path::{Path,PathBuf},process::Command,time::{Duration,Instant}};
use clap::Parser;
use serde_json::{Value,json};

#[derive(Parser)]
struct Args {
    #[arg(long)] binary: PathBuf,
    #[arg(long)] data_dir: PathBuf,
    #[arg(long,default_value_t=60)] queries: usize,
    #[arg(long)] output: Option<PathBuf>,
}

fn call(binary:&Path,directory:&Path,args:&[&str]) -> anyhow::Result<(Value,f64)> {
    let start = Instant::now();
    let result = Command::new(binary).arg("--data-dir").arg(directory).args(args).output()?;
    let elapsed = start.elapsed().as_secs_f64()*1000.0;
    anyhow::ensure!(result.status.success(),"CLI failed: {} {}",String::from_utf8_lossy(&result.stdout),String::from_utf8_lossy(&result.stderr));
    let response:Value = serde_json::from_slice(&result.stdout)?;
    anyhow::ensure!(response["status"]=="ok","CLI returned an error: {response}");
    Ok((response["data"].clone(),elapsed))
}

fn stop(binary:&Path,directory:&Path) -> anyhow::Result<()> {
    let _ = Command::new(binary).arg("--data-dir").arg(directory).args(["daemon","stop"]).output()?;
    let lock = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(false).open(directory.join("daemon.lock"))?;
    let start = Instant::now();
    loop {
        match fs2::FileExt::try_lock_exclusive(&lock) {
            Ok(()) => { fs2::FileExt::unlock(&lock)?; return Ok(()); }
            Err(error) if error.kind()==std::io::ErrorKind::WouldBlock => {
                anyhow::ensure!(start.elapsed()<Duration::from_secs(10),"daemon did not stop");
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

fn summary(times:&[f64]) -> Value {
    let mut sorted = times.to_vec();
    sorted.sort_by(f64::total_cmp);
    let percentile = |fraction:f64| sorted[(sorted.len() as f64*fraction).ceil() as usize-1];
    json!({"queries":times.len(),"p50_ms":percentile(0.5),"p95_ms":percentile(0.95)})
}

fn measure(args:&Args,questions:&[&str],extra:&[&str]) -> anyhow::Result<Value> {
    let mut times = Vec::new();
    for i in 0..args.queries {
        let mut command = vec!["search",questions[i%questions.len()]];
        command.extend_from_slice(extra);
        let (data,elapsed) = call(&args.binary,&args.data_dir,&command)?;
        anyhow::ensure!(data["hits"].is_array(),"search did not return hits");
        times.push(elapsed);
    }
    Ok(summary(&times))
}

fn run(args:&Args) -> anyhow::Result<Value> {
    let fixture:Value = serde_json::from_str(include_str!("../assets/retrieval-fixtures.json"))?;
    let positive = |queries:&Value| -> Vec<String> {
        queries.as_array().into_iter().flatten().filter(|q| q["expected"].as_array().is_some_and(|v| !v.is_empty()))
            .filter_map(|q| q["query"].as_str().map(str::to_owned)).collect()
    };
    let semantic = positive(&fixture["evaluation"]);
    let keyword = positive(&fixture["regression"]);
    let semantic:Vec<_> = semantic.iter().map(String::as_str).collect();
    let keyword:Vec<_> = keyword.iter().map(String::as_str).collect();
    let (_,cold_cli_ms) = call(&args.binary,&args.data_dir,&["search",semantic[0]])?;
    for question in &semantic { call(&args.binary,&args.data_dir,&["search",question])?; }
    let mixed = measure(args,&semantic,&[])?;
    let repeated = measure(args,&semantic[..1],&[])?;
    let keyword = measure(args,&keyword,&["--mode","keyword"])?;
    let filtered = measure(args,&semantic,&["--project","project-0"])?;
    let (status,_) = call(&args.binary,&args.data_dir,&["status"])?;
    let rss_kib = status["pid"].as_u64().and_then(|pid| std::fs::read_to_string(format!("/proc/{pid}/status")).ok())
        .and_then(|text| text.lines().find_map(|line| line.strip_prefix("VmRSS:").and_then(|s| s.split_whitespace().next()?.parse::<u64>().ok())));
    Ok(json!({"binary":args.binary,"binary_sha256":zhishu::embedding::hash_file(&args.binary)?,"synthetic":true,
        "entries":status["entries"],"vectors":status["chunks"],"retrieval_policy":status["retrieval_policy"],
        "scope":"Existing synthetic scale corpus; one CLI process per query; warm mixed/repeated/keyword/project-filtered queries",
        "cold_cli_ms":cold_cli_ms,"mixed":mixed,"repeated":repeated,"keyword":keyword,"filtered":filtered,"rss_kib":rss_kib}))
}

fn main() -> anyhow::Result<()> {
    let mut args = Args::parse();
    anyhow::ensure!(args.queries>=10,"queries must be at least 10");
    args.binary = args.binary.canonicalize()?;
    args.data_dir = args.data_dir.canonicalize()?;
    anyhow::ensure!(args.data_dir.join("knowledge.sqlite3").is_file(),"Use an existing isolated benchmark database");
    stop(&args.binary,&args.data_dir)?;
    let result = run(&args);
    stop(&args.binary,&args.data_dir)?;
    let report = result?;
    if let Some(path) = args.output { std::fs::write(path,serde_json::to_vec_pretty(&report)?)?; }
    println!("{}",serde_json::to_string_pretty(&report)?);
    Ok(())
}
