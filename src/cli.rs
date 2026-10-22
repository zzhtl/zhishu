use std::{io::{Read, Write}, path::PathBuf};
use clap::{Parser,Subcommand};
use crate::{client, daemon, embedding, error::{Error,Result}, model::*, paths::Paths, protocol::*};

#[derive(Parser)]
#[command(name="zhishu",version,about="Local, correctable experience knowledge base. JSON on stdout; diagnostics on stderr.")]
pub struct Cli {
    #[arg(long,global=true,help="Knowledge and model directory; defaults to the OS user data directory")]
    pub data_dir: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Install Linux release binaries, embedded icon and desktop shortcuts for this user.
    #[cfg(target_os = "linux")]
    Install { #[arg(long)] prefix: Option<PathBuf> },
    /// Initialize storage and download the pinned local model (or import it offline).
    Init { #[arg(long)] offline_model: Option<PathBuf> },
    /// Create an experience from JSON. Supplying --id allows checking an uncertain write.
    Add { #[arg(long,default_value="-")] input: String, #[arg(long)] id: Option<String> },
    /// Retrieve an experience, including its revision and full original body.
    Get { id: String },
    /// Replace the complete experience. Omitted score becomes null; no history is kept.
    Update { id: String, #[arg(long)] if_revision: u64, #[arg(long,default_value="-")] input: String },
    /// Set or clear the current score, without loading the model.
    Rate { id: String, #[arg(long)] if_revision: u64,
        #[arg(long,required_unless_present="clear",conflicts_with="clear")] score: Option<u8>,
        #[arg(long)] clear: bool, #[arg(long,default_value="")] reason: String },
    /// Permanently remove an experience and all its indexes.
    Delete { id: String, #[arg(long)] if_revision: u64 },
    /// Search with a relevance gate; no match is a successful empty result.
    Search { query: String, #[arg(long,value_enum,default_value_t=SearchMode::Hybrid)] mode: SearchMode,
        #[arg(long,default_value_t=5)] limit: usize, #[arg(long)] project: Option<String>, #[arg(long="tag")] tags: Vec<String> },
    /// Browse by insertion time, with optional exact project and tag filters.
    List { #[arg(long,default_value_t=20)] limit: usize, #[arg(long,default_value_t=0)] offset: usize,
        #[arg(long)] project: Option<String>, #[arg(long="tag")] tags: Vec<String> },
    Status,
    /// Print the stable input/output contract and field limits.
    Schema,
    /// Control the automatically started local worker.
    Daemon { #[command(subcommand)] action: DaemonCommand },
}

#[derive(Subcommand)]
pub enum DaemonCommand {
    Run { #[arg(long,default_value_t=300)] idle_seconds: u64 },
    Stop,
}

pub fn run() -> i32 {
    let cli = Cli::parse();
    match execute(cli) {
        Ok(Some(response)) => {
            let success = matches!(response.result,Outcome::Ok { .. });
            if let Err(error) = output(&response) { eprintln!("{error}"); return 1; }
            if success { 0 } else { 1 }
        }
        Ok(None) => 0,
        Err(error) => {
            let response = Response::from_result(String::new(),Err(error));
            if let Err(error) = output(&response) { eprintln!("{error}"); }
            1
        }
    }
}

fn output(response: &Response) -> Result<()> {
    let mut stdout = std::io::stdout().lock();
    serde_json::to_writer(&mut stdout,response)?;
    stdout.write_all(b"\n")?;
    Ok(())
}

fn input(path: &str) -> Result<ExperienceInput> {
    let reader: Box<dyn Read> = if path == "-" { Box::new(std::io::stdin()) } else { Box::new(std::fs::File::open(path)?) };
    let mut bytes = Vec::new();
    reader.take(MAX_MESSAGE_BYTES+1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MESSAGE_BYTES { return Err(Error::Invalid("Input exceeds 8 MiB".into())); }
    let input: ExperienceInput = serde_json::from_slice(&bytes)?;
    input.validate()?;
    Ok(input)
}

fn execute(cli: Cli) -> Result<Option<Response>> {
    #[cfg(target_os = "linux")]
    if let Commands::Install { prefix } = cli.command {
        if cli.data_dir.is_some() { return Err(Error::Invalid("install uses the default user data directory; omit --data-dir".into())); }
        let installed = crate::install::run(prefix).map_err(|error| Error::Internal(format!("{error:#}")))?;
        return Ok(Some(Response::from_result(String::new(),Ok(installed))));
    }
    if matches!(cli.command,Commands::Schema) {
        return Ok(Some(Response::from_result(String::new(),Ok(schema()))));
    }
    let paths = Paths::new(cli.data_dir)?;
    let operation = match cli.command {
        Commands::Init { offline_model } => Operation::Init { offline_model:embedding::offline_path(offline_model)? },
        Commands::Add { input:path,id } => Operation::Add { input:input(&path)?,id:id.unwrap_or_else(|| uuid::Uuid::now_v7().to_string()) },
        Commands::Get { id } => Operation::Get { id },
        Commands::Update { id,if_revision,input:path } => Operation::Update { id,if_revision,input:input(&path)? },
        Commands::Rate { id,if_revision,score,clear:_,reason } => Operation::Rate { id,if_revision,score,reason },
        Commands::Delete { id,if_revision } => Operation::Delete { id,if_revision },
        Commands::Search { query,mode,limit,project,tags } => Operation::Search { request:SearchRequest { query,mode,limit,filter:Filter { project,tags } } },
        Commands::List { limit,offset,project,tags } => Operation::List { limit,offset,filter:Filter { project,tags } },
        Commands::Status => Operation::Status,
        Commands::Daemon { action:DaemonCommand::Stop } => Operation::Stop,
        Commands::Daemon { action:DaemonCommand::Run { idle_seconds } } => { daemon::run(paths,idle_seconds)?; return Ok(None); }
        Commands::Schema => return Err(Error::Internal("schema dispatch failed".into())),
        #[cfg(target_os = "linux")]
        Commands::Install { .. } => return Err(Error::Internal("install dispatch failed".into())),
    };
    Ok(Some(client::call(&paths,operation)?))
}

pub fn schema() -> serde_json::Value {
    serde_json::json!({"protocol_version":PROTOCOL_VERSION,"input":{
        "title":"required string, nonempty, <=2048 UTF-8 bytes",
        "body":"required string, nonempty, <=1048576 UTF-8 bytes",
        "project":"optional string, <=512 UTF-8 bytes, default empty",
        "tags":"optional string array, <=64 nonempty tags of <=256 bytes",
        "applicability":"optional string, <=8192 bytes; title + applicability <=192 model tokens",
        "sources":"optional string array, <=64 nonempty source references of <=4096 bytes",
        "score":"optional integer 0..100 or null; default null",
        "score_reason":"optional string, <=8192 bytes"},
        "semantics":{"update":"complete replacement, omitted optional fields reset; original creation time retained; no history",
        "concurrency":"update/rate/delete require the current revision from get/search/list",
        "search_modes":"hybrid (default): independent exact/full-text and semantic retrieval; keyword: literal terms only; semantic: compatibility name for hybrid, preserving the semantic result mode for existing AI clients",
        "ranking":"exact keywords or gated semantic matches; score present first, score descending, relevance descending, created_at_ms descending, id ascending",
        "keyword":"all literal segmented terms must match; identifiers stay adjacent; score present first, score descending, BM25 ascending, created_at_ms descending, id ascending",
        "identifiers":"semantic queries containing underscore or namespace identifiers require those literal phrases; unknown identifiers return no matches",
        "timestamps":"UTC Unix milliseconds","offsets":"UTF-8 byte offsets into body",
        "no_match":"status=ok, data.hits=[]; operational failures are status=error and exit 1",
        "truth":"scores and similarity are not factual verification; inspect sources and applicability"}})
}
