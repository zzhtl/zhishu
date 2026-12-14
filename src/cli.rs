use std::{io::{Read, Write}, path::PathBuf};
use clap::{Parser,Subcommand};
use crate::{client, daemon, embedding, error::{Error,Result}, model::*, paths::Paths, protocol::*};

#[derive(Parser)]
#[command(name="zhishu",version,about="Local, correctable experience knowledge base. JSON on stdout; diagnostics on stderr.")]
pub struct Cli {
    #[arg(long,global=true,help="Knowledge and model directory; defaults to the OS user data directory")]
    pub data_dir: Option<PathBuf>,
    #[cfg(feature = "server")]
    #[arg(long,global=true,help="Remote service URL; also reads ZHISHU_SERVER. Never falls back to local data")]
    pub server: Option<String>,
    #[cfg(feature = "server")]
    #[arg(long,global=true,help="Remote access-token file; alternatively set ZHISHU_TOKEN")]
    pub token_file: Option<PathBuf>,
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Install Linux release binaries, embedded icon and desktop shortcuts for this user.
    #[cfg(target_os = "linux")]
    Install { #[arg(long)] prefix: Option<PathBuf> },
    /// Initialize storage and download the pinned local model (or import it offline).
    Init { #[arg(long)] offline_model: Option<PathBuf>,
        #[arg(long,help="Also download the pinned reranking model (about 1.1 GB)")] rerank_model: bool,
        #[arg(long,help="Import the pinned reranking model from a directory instead of downloading it")] offline_rerank_model: Option<PathBuf> },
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
    /// Run the web application and local worker in one process.
    #[cfg(feature = "server")]
    Serve(crate::server::ServeArgs),
    /// Import a Markdown, UTF-8 text or text PDF file. Returns a durable job ID.
    #[cfg(feature = "server")]
    Import { path: PathBuf, #[arg(long,default_value="")] title: String, #[arg(long,default_value="")] project: String,
        #[arg(long="tag")] tags: Vec<String>, #[arg(long)] document_id: Option<String>, #[arg(long)] if_revision: Option<u64> },
    /// Search document and experience passages, ordered by relevance.
    #[cfg(feature = "server")]
    Retrieve { query: String, #[arg(long,default_value_t=10)] limit: usize, #[arg(long)] project: Option<String>,
        #[arg(long="tag")] tags: Vec<String>, #[arg(long)] kind: Option<String>, #[arg(long)] keyword: bool,
        #[arg(long,help="Bypass ANN for a bounded-memory exact retrieval comparison")] exact: bool,
        #[arg(long,conflicts_with="no_rerank",help="Rerank with the local cross-encoder (default: the global setting)")] rerank: bool,
        #[arg(long,help="Do not rerank this retrieval")] no_rerank: bool,
        #[arg(long,default_value_t=0,help="Also return 0..2 neighbouring chunks before and after each hit")] context: usize,
        #[arg(long,help="Cut each excerpt to at most this many characters")] excerpt_chars: Option<usize>,
        #[arg(long,value_delimiter=',',help="Return only these hit fields (comma separated)")] fields: Option<Vec<String>>,
        #[arg(long,help="Return no hits when the best match is weak (match_quality=weak)")] drop_weak: bool },
    /// Read a retrieved chunk with its neighbouring chunks from the current source version.
    #[cfg(feature = "server")]
    Context { chunk_id: i64, #[arg(long,default_value_t=1)] before: usize, #[arg(long,default_value_t=1)] after: usize },
    /// Inspect import jobs, or retry a failed job.
    #[cfg(feature = "server")]
    Jobs { id: Option<String>, #[arg(long)] retry: bool },
    #[cfg(feature = "server")]
    Documents { #[arg(long)] project: Option<String>, #[arg(long="tag")] tags: Vec<String>,
        #[arg(long,default_value_t=0)] offset: usize, #[arg(long,default_value_t=20)] limit: usize },
    #[cfg(feature = "server")]
    Document { id: String, #[arg(long,default_value_t=0)] offset: usize },
    #[cfg(feature = "server")]
    DeleteDocument { id: String, #[arg(long)] if_revision: u64 },
    /// Ask the configured server. Prints one final JSON response, including citations.
    #[cfg(feature = "server")]
    Ask { question: String, #[arg(long)] conversation_id: Option<String>, #[arg(long)] project: Option<String>,
        #[arg(long="tag")] tags: Vec<String>, #[arg(long)] kind: Option<String> },
    #[cfg(feature = "server")]
    IndexStatus,
    #[cfg(feature = "server")]
    OptimizeIndex,
    /// Read the local query log, newest first; --before takes the previous page's next_before.
    #[cfg(feature = "server")]
    QueryLog { #[arg(long)] zero_hits: bool, #[arg(long)] command: Option<String>,
        #[arg(long,default_value_t=50)] limit: usize, #[arg(long)] before: Option<i64> },
    /// Enable, disable, bound or clear the query log. Local only; rejected by remote servers.
    #[cfg(feature = "server")]
    QueryLogSettings { #[arg(long,conflicts_with="disable")] enable: bool, #[arg(long)] disable: bool,
        #[arg(long)] retention_days: Option<u32>, #[arg(long)] max_entries: Option<u32>, #[arg(long)] clear: bool },
    /// Show or change whether retrieve reranks by default and how many candidates it scores. Local only.
    #[cfg(feature = "server")]
    RerankSettings { #[arg(long,conflicts_with="disable")] enable: bool, #[arg(long)] disable: bool, #[arg(long)] candidates: Option<usize> },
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
    #[cfg(feature = "server")]
    let remote = crate::remote::Remote::from_options(cli.server.as_deref(), cli.token_file.as_deref())?;
    #[cfg(feature = "server")]
    if remote.is_some() && (cli.data_dir.is_some() || matches!(cli.command, Commands::Serve(_) | Commands::Daemon { .. } | Commands::Init { .. })) {
        return Err(Error::Invalid("Remote mode cannot be combined with --data-dir, serve, daemon or init".into()));
    }
    #[cfg(target_os = "linux")]
    if let Commands::Install { prefix } = cli.command {
        #[cfg(feature = "server")]
        if remote.is_some() { return Err(Error::Invalid("install is a local-only command".into())); }
        if cli.data_dir.is_some() { return Err(Error::Invalid("install uses the default user data directory; omit --data-dir".into())); }
        let installed = crate::install::run(prefix).map_err(|error| Error::Internal(format!("{error:#}")))?;
        return Ok(Some(Response::from_result(String::new(),Ok(installed))));
    }
    if matches!(cli.command,Commands::Schema) {
        return Ok(Some(Response::from_result(String::new(),Ok(schema()))));
    }
    let operation = match cli.command {
        Commands::Init { offline_model, rerank_model, offline_rerank_model } => Operation::Init { offline_model:embedding::offline_path(offline_model)?,
            rerank_model, offline_rerank_model:embedding::offline_path(offline_rerank_model)? },
        Commands::Add { input:path,id } => Operation::Add { input:input(&path)?,id:id.unwrap_or_else(|| uuid::Uuid::now_v7().to_string()) },
        Commands::Get { id } => Operation::Get { id },
        Commands::Update { id,if_revision,input:path } => Operation::Update { id,if_revision,input:input(&path)? },
        Commands::Rate { id,if_revision,score,clear:_,reason } => Operation::Rate { id,if_revision,score,reason },
        Commands::Delete { id,if_revision } => Operation::Delete { id,if_revision },
        Commands::Search { query,mode,limit,project,tags } => Operation::Search { request:SearchRequest { query,mode,limit,filter:Filter { project,tags } } },
        Commands::List { limit,offset,project,tags } => Operation::List { limit,offset,filter:Filter { project,tags } },
        Commands::Status => Operation::Status,
        Commands::Daemon { action:DaemonCommand::Stop } => Operation::Stop,
        Commands::Daemon { action:DaemonCommand::Run { idle_seconds } } => { daemon::run(Paths::new(cli.data_dir)?,idle_seconds)?; return Ok(None); }
        Commands::Schema => return Err(Error::Internal("schema dispatch failed".into())),
        #[cfg(target_os = "linux")]
        Commands::Install { .. } => return Err(Error::Internal("install dispatch failed".into())),
        #[cfg(feature = "server")]
        Commands::Serve(args) => { crate::server::run(Paths::new(cli.data_dir)?, args)?; return Ok(None); }
        #[cfg(feature = "server")]
        Commands::Import { path, title, project, tags, document_id, if_revision } => Operation::Import { path, options: crate::knowledge::types::ImportOptions { title, project, tags, document_id, if_revision } },
        #[cfg(feature = "server")]
        Commands::Retrieve { query, limit, project, tags, kind, keyword, exact, context, rerank, no_rerank, excerpt_chars, fields, drop_weak } => Operation::Retrieve { request: crate::knowledge::types::RetrieveRequest { excerpt_chars, fields, drop_weak, query, limit, filter: Filter { project, tags }, kind, keyword, exact, context,
            rerank: if rerank { Some(true) } else if no_rerank { Some(false) } else { None } } },
        #[cfg(feature = "server")]
        Commands::Context { chunk_id, before, after } => Operation::Context { chunk_id, before, after },
        #[cfg(feature = "server")]
        Commands::Jobs { id, retry } => Operation::Jobs { id, retry },
        #[cfg(feature = "server")]
        Commands::Documents { project, tags, offset, limit } => Operation::Documents { filter: Filter { project, tags }, offset, limit },
        #[cfg(feature = "server")]
        Commands::Document { id, offset } => Operation::Document { id, offset },
        #[cfg(feature = "server")]
        Commands::DeleteDocument { id, if_revision } => Operation::DeleteDocument { id, if_revision },
        #[cfg(feature = "server")]
        Commands::Ask { question, conversation_id, project, tags, kind } => {
            let remote = remote.ok_or_else(|| Error::Invalid("ask requires --server (use your local serve URL for local questions)".into()))?;
            return Ok(Some(remote.ask(&crate::knowledge::types::AskRequest { question, conversation_id, filter: Filter { project, tags }, kind })?));
        }
        #[cfg(feature = "server")]
        Commands::IndexStatus => Operation::IndexStatus,
        #[cfg(feature = "server")]
        Commands::OptimizeIndex => Operation::OptimizeIndex,
        #[cfg(feature = "server")]
        Commands::QueryLog { zero_hits, command, limit, before } => Operation::QueryLog { request: crate::knowledge::types::QueryLogRequest { before, limit, zero_hits, command } },
        #[cfg(feature = "server")]
        Commands::QueryLogSettings { enable, disable, retention_days, max_entries, clear } => Operation::QueryLogSettings { update: crate::knowledge::types::QueryLogSettingsUpdate {
            enabled: (enable || disable).then_some(enable), retention_days, max_entries, clear } },
        #[cfg(feature = "server")]
        Commands::RerankSettings { enable, disable, candidates } => Operation::RerankSettings { update: crate::rerank::RerankSettingsUpdate {
            enabled: (enable || disable).then_some(enable), candidates } },
    };
    #[cfg(feature = "server")]
    if let Some(remote) = remote { return Ok(Some(remote.call(operation)?)); }
    let paths = Paths::new(cli.data_dir)?;
    Ok(Some(client::call(&paths,operation)?))
}

pub fn schema() -> serde_json::Value {
    let value = serde_json::json!({"protocol_version":PROTOCOL_VERSION,"input":{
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
        "truth":"scores and similarity are not factual verification; inspect sources and applicability"}});
    #[cfg(feature = "server")]
    let value = {
        let mut value = value;
        value["knowledge"] = serde_json::json!({
            "recommended_search":"retrieve queries documents and experiences by relevance; search remains the legacy experience-only contract",
            "retrieve":{"query":"required nonempty string <=16384 UTF-8 bytes; semantic queries must fit the embedding token window", "limit":"1..50, default 10", "kind":"document, experience, or omitted", "filters":"exact project and all requested tags", "keyword":"literal full-text retrieval without a model", "exact":"bypass ANN for a retrieval comparison", "context":"0..2, default 0: neighbouring chunks of the same source version returned before and after each hit",
                "rerank":"optional boolean; true reranks the fused candidates with the local cross-encoder and drops those below its calibrated relevance gate, false never reranks, omitted follows `rerank-settings`; the response reports rerank_applied and rerank_reason"},
            "evidence":"source_id, kind, revision, title, chunk_id, excerpt (the matched chunk), location (UTF-8 offsets, optional page/section); context.before/after with context>0; duplicates lists other sources with the same content; rerank_score (0..1) only when reranked; relevance is not correctness",
            "context":"chunk_id with before/after 0..10 (default 1): the chunk and its neighbours from the current version of its source; more_before/more_after mark further chunks",
            "import":"md/markdown/txt/pdf, <=50 MiB file and <=20 MiB extracted text; returns a durable job; wait for state=ready",
            "document":"read bounded body windows using next_offset; get remains the full experience reader",
            "ask":"requires --server and an access token; final JSON contains answer, citations and conversation_id",
            "remote":"--server or ZHISHU_SERVER, --token-file or ZHISHU_TOKEN; remote failures never fall back to a local database"});
        value
    };
    value
}
