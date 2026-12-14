//! Labelled evaluation of the unified `retrieve` path and the legacy `search` path.
//!
//! Synthetic mode (default) builds a temporary corpus from the fixture's documents and
//! experiences. `--data-dir` evaluates a snapshot copy of an existing data directory:
//! the source is only read, and the program refuses to run while its worker is active.
//! Run in release mode with --model-dir pointing to the pinned model from `zhishu init`.
//! The report measures current behaviour; it contains no acceptance thresholds.
//!
//! `--rerank DIR` adds the `retrieve.rerank` route: the same retrieval reranked by the
//! cross-encoder in DIR (`--rerank-model` selects which pinned model it holds). Its relevance
//! gate is the model's pinned value, `--rerank-threshold`, or with `--rerank-calibrate` the
//! value derived from the calibration split by the rule in `method.rerank_calibration`.
use std::{collections::{BTreeMap, BTreeSet, HashMap}, path::{Path, PathBuf}, time::{Duration, Instant}};
use anyhow::{Context, Result, bail, ensure};
use clap::Parser;
use serde::Deserialize;
use serde_json::{Value, json};
use zhishu::{embedding::{self, Embedder}, knowledge::{CandidateSignal, GATE, Gate, Knowledge, dedup, ingest, types::{ImportOptions, Location, MatchQuality, RetrieveRequest}},
    model::*, paths::Paths, rerank::{self, Reranker}, store::Store};

#[path = "support/provenance.rs"]
mod provenance;

#[derive(Parser)]
struct Args {
    /// Verified model directory, e.g. <data-dir>/model after `zhishu init`.
    #[arg(long)] model_dir: PathBuf,
    /// Labelled queries; defaults to assets/retrieve-fixtures.json.
    #[arg(long)] fixtures: Option<PathBuf>,
    /// Evaluate a snapshot of this existing data directory instead of building a corpus.
    #[arg(long)] data_dir: Option<PathBuf>,
    #[arg(long)] output: Option<PathBuf>,
    /// Timed passes over every query; quality metrics come from the first pass.
    #[arg(long, default_value_t = 3)] repeat: usize,
    /// Result limit for both paths (10..=50); Recall@10 and MRR@10 need at least 10.
    #[arg(long, default_value_t = 10)] limit: usize,
    /// Indexes and queries without the light English stemming, to measure what it adds.
    #[arg(long)] no_stemming: bool,
    /// Shortest exact phrase run for the phrase list instead of PHRASE_MIN; 0 turns the list off.
    #[arg(long)] phrase_min: Option<usize>,
    /// Derives the retrieve admission rules (zhishu::knowledge::GATE) from the calibration
    /// split instead of evaluating: prints them, compares them with the compiled values and
    /// writes the per-query signals to --output.
    #[arg(long)] calibrate: bool,
    /// With --calibrate: evaluate with the derived rules instead of exiting, to check a
    /// calibration before it is compiled in. The calibration is written next to --output.
    #[arg(long, requires = "calibrate")] apply_calibration: bool,
    /// Add the similarity of labelled near duplicates and of all other cross-source chunk
    /// pairs, and the overlap of consecutive chunks, to check the de-duplication thresholds.
    #[arg(long)] dedup_stats: bool,
    /// Also evaluate `retrieve.rerank` with the verified reranking model in this directory.
    #[arg(long)] rerank: Option<PathBuf>,
    /// Pinned reranking model held by --rerank (an id from zhishu::rerank::MODELS).
    #[arg(long, default_value = rerank::MODEL.id)] rerank_model: String,
    /// Fused candidates the reranker scores per query.
    #[arg(long, default_value_t = rerank::DEFAULT_CANDIDATES)] rerank_candidates: usize,
    /// Relevance gate on the model logit, or `none`; defaults to the model's pinned gate.
    #[arg(long)] rerank_threshold: Option<String>,
    /// Derive the relevance gate from the calibration split and evaluate with it.
    #[arg(long, conflicts_with = "rerank_threshold")] rerank_calibrate: bool,
}

#[derive(Deserialize)]
struct Fixture {
    #[serde(default)] description: String,
    #[serde(default)] synthetic: bool,
    #[serde(default)] source_tag: Option<String>,
    #[serde(default)] experiences: Vec<FixtureExperience>,
    #[serde(default)] documents: Vec<FixtureDocument>,
    #[serde(default)] calibration: Vec<LabelledQuery>,
    #[serde(default)] evaluation: Vec<LabelledQuery>,
    /// Passages with the same content in different sources; see duplicate_slots.
    #[serde(default)] near_duplicate_groups: Vec<DuplicateGroup>,
    /// Further labelled splits: every top-level array whose key starts with `holdout_`.
    #[serde(flatten)] extra: BTreeMap<String, Value>,
}

impl Fixture {
    /// The `holdout_*` splits in key order; reported like calibration and evaluation.
    fn holdouts(&self) -> Result<Vec<(&'static str, Vec<LabelledQuery>)>> {
        self.extra.iter().filter(|(key, _)| key.starts_with("holdout_")).map(|(key, value)| {
            let queries = serde_json::from_value(value.clone()).with_context(|| format!("Parse split {key}"))?;
            // Split names live for the whole run, like the built-in split literals.
            Ok((&*Box::leak(key.clone().into_boxed_str()), queries))
        }).collect()
    }
}

#[derive(Deserialize)]
struct FixtureExperience {
    key: String, title: String, body: String,
    #[serde(default)] project: String, #[serde(default)] tags: Vec<String>, #[serde(default)] applicability: String,
}

#[derive(Deserialize)]
struct FixtureDocument {
    key: String, path: PathBuf,
    #[serde(default)] title: String, #[serde(default)] project: String, #[serde(default)] tags: Vec<String>,
}

#[derive(Deserialize)]
struct LabelledQuery {
    id: String, query: String,
    #[serde(default)] categories: Vec<String>,
    #[serde(default)] filter: Filter,
    #[serde(default)] expected: Vec<Expectation>,
    /// Anchors in the chunks next to the expected passage that the answer also needs.
    #[serde(default)] adjacent: Vec<Expectation>,
}

#[derive(Deserialize)]
struct DuplicateGroup { members: Vec<Expectation> }

#[derive(Deserialize)]
struct Expectation {
    /// Fixture key in synthetic mode; a real source_id with --data-dir.
    source: String,
    #[serde(default)] section: Option<String>,
    #[serde(default)] anchor: Option<String>,
}

struct Target { source_id: String, kind: String, section: Option<String>, anchor: Option<String> }

impl Target {
    fn matches(&self, hit: &Hit) -> bool {
        hit.source_id == self.source_id && self.section.as_ref().is_none_or(|section| hit.section.as_ref() == Some(section))
            && self.anchor.as_ref().is_none_or(|anchor| hit.excerpt.contains(anchor.as_str()))
    }
}

struct Case { split: &'static str, id: String, query: String, categories: Vec<String>, filter: Filter, targets: Vec<Target>, adjacent: Vec<Target> }

impl Case {
    fn group(&self) -> &'static str {
        let kinds: BTreeSet<_> = self.targets.iter().map(|target| target.kind.as_str()).collect();
        match (kinds.contains("document"), kinds.contains("experience")) {
            (false, false) => "negative", (true, false) => "document", (false, true) => "experience", (true, true) => "mixed",
        }
    }
    fn language(&self) -> &'static str {
        if self.query.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c)) { "zh" } else { "en" }
    }
}

/// `context` holds the text of the neighbouring chunks returned with the hit, if any.
/// `rerank_score` is the cross-encoder relevance when the retrieval was reranked.
struct Hit { source_id: String, kind: String, section: Option<String>, start: usize, excerpt: String, context: String, rerank_score: Option<f64> }

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Route { RetrieveDefault, RetrieveKeyword, SearchHybrid, SearchKeyword, RetrieveRerank }

impl Route {
    const ALL: [Route; 4] = [Route::RetrieveDefault, Route::RetrieveKeyword, Route::SearchHybrid, Route::SearchKeyword];
    fn name(self) -> &'static str {
        match self { Route::RetrieveDefault => "retrieve.default", Route::RetrieveKeyword => "retrieve.keyword", Route::SearchHybrid => "search.hybrid", Route::SearchKeyword => "search.keyword",
            Route::RetrieveRerank => "retrieve.rerank" }
    }
    fn is_search(self) -> bool { matches!(self, Route::SearchHybrid | Route::SearchKeyword) }
}

struct Corpus {
    store: Store,
    knowledge: Knowledge,
    /// source_id -> (kind, fixture key or source_id) for every labelled source.
    sources: HashMap<String, (String, String)>,
    _directory: tempfile::TempDir,
}

/// `response_bytes` is the serialized retrieve result (0 for search).
struct Outcome { hits: Vec<Hit>, total: Duration, embedding: Option<Duration>, policy: String, degraded_reason: Option<String>, response_bytes: usize,
    rerank: Option<rerank::RerankStats>, match_quality: Option<MatchQuality> }

fn main() -> Result<()> {
    let args = Args::parse();
    zhishu::lexical::set_stemming(!args.no_stemming);
    ensure!((10..=50).contains(&args.limit) && args.repeat >= 1, "--limit must be 10..50 and --repeat at least 1");
    let fixture_path = args.fixtures.clone().unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/retrieve-fixtures.json"));
    let fixture_bytes = std::fs::read(&fixture_path).with_context(|| format!("Read fixtures {}", fixture_path.display()))?;
    let fixture: Fixture = serde_json::from_slice(&fixture_bytes).context("Parse fixtures")?;
    let holdouts = fixture.holdouts()?;
    let splits: Vec<&'static str> = ["calibration", "evaluation"].into_iter().chain(holdouts.iter().map(|(name, _)| *name)).collect();
    let started = Instant::now();
    let model_load = Instant::now();
    let mut embedder = Embedder::load(&args.model_dir).context("Load the pinned embedding model")?;
    let model_load = model_load.elapsed();
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/evaluation");
    std::fs::create_dir_all(&root)?;
    let directory = tempfile::tempdir_in(&root)?;
    let ingest_started = Instant::now();
    let (mut corpus, keys, documents) = match &args.data_dir {
        Some(source) => {
            ensure!(fixture.experiences.is_empty() && fixture.documents.is_empty(), "--data-dir uses the existing corpus; remove experiences/documents from the fixtures");
            let copied = snapshot(source, directory.path())?;
            let (store, knowledge) = open(directory.path())?;
            store.check_model(embedding::FINGERPRINT)?;
            let corpus = Corpus { store, knowledge, sources: HashMap::new(), _directory: directory };
            (corpus, HashMap::new(), json!({"mode":"data_dir_snapshot","copied_bytes":copied}))
        }
        None => build(&fixture, &fixture_path, directory, &mut embedder)?,
    };
    let ingest_seconds = ingest_started.elapsed().as_secs_f64();
    let cases = resolve(&fixture, &holdouts, &keys, &mut corpus)?;
    let duplicate_groups = resolve_groups(&fixture, &keys, &corpus)?;
    ensure!(!cases.is_empty(), "The fixture contains no calibration or evaluation queries");
    let corpus_report = corpus_statistics(&corpus, documents)?;
    if args.calibrate {
        let target = args.output.as_ref().map(|path| if args.apply_calibration { path.with_extension("calibration.json") } else { path.clone() });
        let gate = calibrate(&mut corpus, &mut embedder, &cases, target.as_deref())?;
        if !args.apply_calibration { return Ok(()); }
        corpus.knowledge.set_gate(gate);
    }
    if let Some(symbols) = args.phrase_min { corpus.knowledge.set_phrase_min(symbols); }

    // retrieve.default never reranks and retrieve.rerank always does, whatever the snapshot's
    // global setting; only the evaluation copy is changed.
    rerank::update_settings(&corpus.knowledge.db.connection, &rerank::RerankSettingsUpdate { enabled: Some(false), candidates: Some(args.rerank_candidates) })?;
    let routes: Vec<Route> = Route::ALL.into_iter().chain(args.rerank.is_some().then_some(Route::RetrieveRerank)).collect();
    let spec = rerank::find(&args.rerank_model).with_context(|| format!("Unknown --rerank-model {}", args.rerank_model))?;
    let mut reranker = match &args.rerank {
        Some(directory) => Reranker::with_model(directory.clone(), spec),
        None => Reranker::new(corpus._directory.path().join("rerank-model")),
    };
    let mut rerank_report = Value::Null;
    if let Some(directory) = &args.rerank {
        let (source, threshold) = match args.rerank_threshold.as_deref() {
            Some("none") => ("argument", None),
            Some(value) => ("argument", Some(value.parse::<f32>().context("--rerank-threshold must be a number or none")?)),
            None => ("pinned", spec.threshold),
        };
        reranker.set_threshold(threshold);
        let rss_before_load = rss_kib();
        let load = Instant::now();
        reranker.prepare().map_err(anyhow::Error::msg).context("Load the reranking model")?;
        let load_ms = millis(load.elapsed());
        let rss_after_load = rss_kib();
        let calibration = if args.rerank_calibrate {
            let (threshold, report) = calibrate_rerank(&mut corpus, &mut embedder, &mut reranker, &cases, args.limit)?;
            reranker.set_threshold(threshold);
            report
        } else { Value::Null };
        rerank_report = json!({"model":spec.id,"repository":spec.repository,"revision":spec.revision,"license":spec.license,"directory":directory,
            "model_bytes":rerank::size(directory, spec)?,"threads":rerank::THREADS,"max_tokens":rerank::MAX_TOKENS,"batch":rerank::BATCH,"candidates":args.rerank_candidates,
            "threshold_source":if args.rerank_calibrate { "calibrated" } else { source },"threshold_logit":reranker.threshold(),"threshold_score":reranker.threshold().map(rerank::probability),
            "calibration":calibration,"load_ms":load_ms,"rss_kib":{"before_load":rss_before_load,"after_load":rss_after_load}});
    }

    // Warm lazily initialized indexes (LanceDB table, legacy vector cache) before timing.
    let mut first_query_ms = BTreeMap::new();
    for &route in &routes {
        for (index, case) in cases.iter().take(3).enumerate() {
            let outcome = execute(&mut corpus, &mut embedder, &mut reranker, route, case, None, args.limit, 0)?;
            if index == 0 { first_query_ms.insert(route.name(), millis(outcome.total)); }
        }
    }
    let mut tallies: BTreeMap<(Route, &str), Groups> = BTreeMap::new();
    let mut qualities: BTreeMap<(Route, &str, &str), BTreeMap<String, usize>> = BTreeMap::new();
    let mut filtered: BTreeMap<(Route, &str, &str), Tally> = BTreeMap::new();
    let mut latency: BTreeMap<Route, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut identities: HashMap<(Route, usize), Vec<(String, usize)>> = HashMap::new();
    let mut unstable: BTreeMap<&str, usize> = BTreeMap::new();
    let mut policies: BTreeMap<&str, String> = BTreeMap::new();
    let mut observations = Vec::new();
    let mut extras = Extras::default();
    // Reranking step time, and each rerank call minus the default call for the same query and pass.
    let (mut rerank_step, mut rerank_increment) = (Vec::new(), Vec::new());
    for pass in 0..args.repeat {
        for (index, case) in cases.iter().enumerate() {
            if index % 20 == 0 { eprintln!("pass {}/{}: query {}/{} after {:.0} s", pass + 1, args.repeat, index + 1, cases.len(), started.elapsed().as_secs_f64()); }
            let mut runs = serde_json::Map::new();
            let mut default_ms = None;
            for &route in &routes {
                let outcome = execute(&mut corpus, &mut embedder, &mut reranker, route, case, None, args.limit, 0)?;
                let samples = latency.entry(route).or_default();
                samples.0.push(millis(outcome.total));
                if let Some(embedding) = outcome.embedding { samples.1.push(millis(embedding)); }
                if route == Route::RetrieveDefault { default_ms = Some(millis(outcome.total)); }
                if route == Route::RetrieveRerank {
                    if let Some(stats) = outcome.rerank { rerank_step.push(stats.score_ms); }
                    if let Some(default) = default_ms { rerank_increment.push(millis(outcome.total) - default); }
                }
                let identity: Vec<_> = outcome.hits.iter().map(|hit| (hit.source_id.clone(), hit.start)).collect();
                if pass > 0 {
                    if identities.get(&(route, index)) != Some(&identity) { *unstable.entry(route.name()).or_default() += 1; }
                    continue;
                }
                identities.insert((route, index), identity);
                policies.insert(route.name(), outcome.policy.clone());
                let targets = targets_for(route, case, None);
                if route.is_search() && targets.is_empty() && case.group() != "negative" {
                    runs.insert(route.name().into(), json!("not applicable: no experience is expected"));
                    continue;
                }
                tallies.entry((route, case.split)).or_default().add(case, &targets, &outcome.hits);
                if route == Route::RetrieveDefault { extras.add(case, 0, &outcome, &duplicate_groups); }
                let rank = outcome.hits.iter().position(|hit| targets.iter().any(|target| target.matches(hit))).map(|rank| rank + 1);
                let mut run = json!({"rank":rank,"ms":(millis(outcome.total) * 10.0).round() / 10.0,
                    "top":outcome.hits.iter().take(5).map(|hit| label(&corpus, hit)).collect::<Vec<_>>()});
                if route == Route::RetrieveDefault {
                    if !case.adjacent.is_empty() { run["answer_visible"] = json!(VISIBLE_AT.map(|k| answer_visible(case, &outcome.hits, k))); }
                    let slots = duplicate_slots(&outcome.hits, &duplicate_groups);
                    if slots > 0 { run["duplicate_slots"] = json!(slots); }
                }
                if let Some(quality) = outcome.match_quality {
                    run["match_quality"] = json!(quality);
                    *qualities.entry((route, case.split, if targets.is_empty() { "negatives" } else { "positives" })).or_default().entry(json!(quality).as_str().unwrap_or_default().to_owned()).or_default() += 1;
                }
                // Only present when retrieve degraded, so a degraded run is visible per query.
                if let Some(reason) = &outcome.degraded_reason { run["degraded_reason"] = json!(reason); }
                if let Some(stats) = outcome.rerank {
                    run["rerank_scores"] = json!(outcome.hits.iter().map(|hit| hit.rerank_score.map(|score| (score * 10000.0).round() / 10000.0)).collect::<Vec<_>>());
                    // Logits of every returned hit, so other gates can be replayed offline from an ungated run.
                    run["rerank_logits"] = json!(outcome.hits.iter().map(|hit| hit.rerank_score.map(|score| ((score / (1.0 - score)).ln() * 1000.0).round() / 1000.0)).collect::<Vec<_>>());
                    run["rerank_dropped"] = json!(stats.dropped);
                }
                runs.insert(route.name().into(), run);
            }
            if pass == 0 {
                // Neighbouring chunks, measured once per level: answer visibility and response size.
                for context in 1..=2u8 {
                    let outcome = execute(&mut corpus, &mut embedder, &mut reranker, Route::RetrieveDefault, case, None, args.limit, context.into())?;
                    extras.add(case, context, &outcome, &duplicate_groups);
                    if !case.adjacent.is_empty() && let Some(run) = runs.get_mut(Route::RetrieveDefault.name()) {
                        run[format!("answer_visible_context_{context}")] = json!(VISIBLE_AT.map(|k| answer_visible(case, &outcome.hits, k)));
                    }
                }
                // Kind filters, measured once: positives keep only targets of that kind.
                // retrieve.rerank is not repeated per kind: a kind filter only narrows its candidates.
                for route in [Route::RetrieveDefault, Route::RetrieveKeyword] {
                    for kind in ["document", "experience"] {
                        let targets = targets_for(route, case, Some(kind));
                        if targets.is_empty() && case.group() != "negative" { continue; }
                        let outcome = execute(&mut corpus, &mut embedder, &mut reranker, route, case, Some(kind), args.limit, 0)?;
                        filtered.entry((route, kind, case.split)).or_default().add(&targets, &outcome.hits);
                    }
                }
                observations.push(json!({"id":case.id,"split":case.split,"query":case.query,"categories":case.categories,
                    "expected":case.targets.iter().map(|target| target_label(&corpus, target)).collect::<Vec<_>>(),"runs":runs}));
            }
        }
    }

    if !rerank_report.is_null() {
        rerank_report["rss_kib"]["after_queries"] = json!(rss_kib());
        reranker.release_if_idle(Duration::ZERO);
        rerank_report["rss_kib"]["after_release"] = json!(rss_kib());
        rerank_report["latency_ms"] = json!({"rerank_step":summary(&rerank_step),"increment_over_default":summary(&rerank_increment),
            "note":"rerank_step is scoring and reordering only; increment_over_default is each retrieve.rerank call minus the retrieve.default call for the same query and pass"});
    }
    let mut retrieve = serde_json::Map::new();
    let mut search = serde_json::Map::new();
    for &route in &routes {
        let mut value = serde_json::Map::new();
        value.insert("policy".into(), json!(policies.get(route.name())));
        if route == Route::SearchHybrid { value.insert("thresholds".into(), json!({"ascii":embedding::ASCII_THRESHOLD,"other":embedding::THRESHOLD})); }
        let (totals, embeddings) = latency.remove(&route).unwrap_or_default();
        value.insert("latency_ms".into(), json!({"samples":totals.len(),"first_query":first_query_ms.get(route.name()),
            "total":summary(&totals),"query_embedding":(!embeddings.is_empty()).then(|| summary(&embeddings))}));
        value.insert("unstable_results".into(), json!(unstable.get(route.name()).copied().unwrap_or(0)));
        for &split in &splits {
            if let Some(groups) = tallies.get(&(route, split)) { value.insert(split.into(), groups.report(route.is_search())); }
        }
        if !route.is_search() {
            let per_split: serde_json::Map<String, Value> = splits.iter().map(|&split| (split.to_owned(),
                json!(["positives", "negatives"].map(|group| (group, qualities.get(&(route, split, group)))).into_iter().collect::<BTreeMap<_, _>>()))).collect();
            value.insert("match_quality".into(), Value::Object(per_split));
        }
        if matches!(route, Route::RetrieveDefault | Route::RetrieveKeyword) {
            let mut kinds = serde_json::Map::new();
            for kind in ["document", "experience"] {
                let mut per_split = serde_json::Map::new();
                for &split in &splits {
                    if let Some(tally) = filtered.get(&(route, kind, split)) { per_split.insert(split.into(), json!({"positives":tally.positives(),"negatives":tally.negatives()})); }
                }
                kinds.insert(kind.into(), Value::Object(per_split));
            }
            value.insert("kind_filter".into(), Value::Object(kinds));
        }
        let (target, name) = match route {
            Route::RetrieveDefault => (&mut retrieve, "default"), Route::RetrieveKeyword => (&mut retrieve, "keyword"), Route::RetrieveRerank => (&mut retrieve, "rerank"),
            Route::SearchHybrid => (&mut search, "hybrid"), Route::SearchKeyword => (&mut search, "keyword"),
        };
        target.insert(name.into(), Value::Object(value));
    }
    let count = |split| cases.iter().filter(|case| case.split == split).count();
    let report = json!({
        "report":"zhishu retrieval baseline","created_at_ms":now_ms(),
        "scope":if args.data_dir.is_some() { "Snapshot of an existing data directory with the supplied labels." } else { "Synthetic, manually written corpus and labels; a regression baseline, not an open-domain accuracy guarantee." },
        "environment":provenance::environment(),"source":provenance::source(),
        "fixtures":{"path":provenance::display_path(&fixture_path),"sha256":provenance::sha256(&fixture_bytes),"synthetic":fixture.synthetic,"source_tag":fixture.source_tag,"description":fixture.description,
            "calibration_queries":count("calibration"),"evaluation_queries":count("evaluation"),
            "holdout_queries":holdouts.iter().map(|(name, _)| (name.to_string(), json!(count(*name)))).collect::<serde_json::Map<_, _>>(),"splits":splits},
        "corpus":corpus_report,
        "model":{"fingerprint":embedding::FINGERPRINT,"load_ms":millis(model_load)},
        "method":{"limit":args.limit,"stemming":!args.no_stemming,"timed_passes":args.repeat,"warmup":"3 queries per route before timing, reported as first_query",
            "latency":"in-process wall time per call: uncached query embedding plus retrieval or search; excludes IPC, process start and HTTP",
            "percentiles":"nearest rank over every query of both splits and every timed pass",
            "recall_at_k":"share of positive queries with at least one expected source/section/anchor in the top k returned hits",
            "mrr":"mean reciprocal rank of the first matching hit within the returned list (0 when absent)",
            "source_recall_at_10":"as recall_at_10 but only the source must match, ignoring section and anchor",
            "source_coverage_at_10":"mean share of distinct expected sources found in the top 10; below 1 for mixed queries means one kind was missed",
            "top1_other_kind":"positive queries whose first hit is of a kind that no expectation has",
            "negatives":"queries without expectations; empty_rate is the share that returned no hits",
            "search_scope":"search covers experiences only: it is scored on experience expectations and negative queries",
            "kind_filter":"retrieve.default and retrieve.keyword with kind=document or kind=experience; positives keep only expectations of that kind",
            "rerank":"retrieve.rerank reranks the fused candidates (rerank_candidates) with the cross-encoder, drops those below the gate and keeps limit; retrieve.default never reranks",
            "rerank_calibration":"calibration split only, gate off: each positive query contributes the highest logit among its matching hits (queries without a matching hit are skipped), each negative query its highest logit; the gate is the midpoint between the lowest positive and the highest negative below it, so no calibration positive loses a matching hit; null when no negative is below the lowest positive"},
        "ingest_seconds":ingest_seconds,"elapsed_seconds":started.elapsed().as_secs_f64(),
        "retrieve":retrieve,"search":search,"context_and_duplicates":extras.report(&splits),"rerank":rerank_report,"observations":observations,
    });
    let mut report = report;
    if args.dedup_stats { report["dedup_stats"] = dedup_stats(&corpus, &duplicate_groups)?; }
    if let Some(path) = &args.output { std::fs::write(path, serde_json::to_vec_pretty(&report)?)?; }
    print_summary(&report);
    print_extras(&report);
    if args.dedup_stats { println!("dedup_stats: {}", serde_json::to_string_pretty(&report["dedup_stats"])?); }
    Ok(())
}

fn open(root: &Path) -> Result<(Store, Knowledge)> {
    let paths = Paths::new(Some(root.to_owned()))?;
    // Same order as the engine: the legacy store creates the shared metadata tables.
    let store = Store::open(&paths.database())?;
    let mut knowledge = Knowledge::open(&paths)?;
    // Index maintenance runs at the first idle tick instead of after the daemon's quiet minute.
    knowledge.set_maintenance_delays(0, zhishu::knowledge::MAINTENANCE_MAX_DELAY_MS);
    Ok((store, knowledge))
}

fn build(fixture: &Fixture, fixture_path: &Path, directory: tempfile::TempDir, embedder: &mut Embedder) -> Result<(Corpus, HashMap<String, String>, Value)> {
    ensure!(!fixture.experiences.is_empty() || !fixture.documents.is_empty(), "Synthetic mode requires experiences or documents in the fixtures");
    let (mut store, mut knowledge) = open(directory.path())?;
    let paths = Paths::new(Some(directory.path().to_owned()))?;
    let source_tag = fixture.source_tag.clone().unwrap_or_else(|| "synthetic:retrieve-fixtures".into());
    let mut keys = HashMap::new();
    let mut sources = HashMap::new();
    for entry in &fixture.experiences {
        let id = uuid::Uuid::now_v7().to_string();
        let input = ExperienceInput { title: entry.title.clone(), body: entry.body.clone(), project: entry.project.clone(), tags: entry.tags.clone(),
            applicability: entry.applicability.clone(), sources: vec![source_tag.clone()], ..Default::default() };
        // Same sequence as the engine's add operation.
        let chunks = embedder.document(&input)?;
        store.put(&id, &input, None, &chunks, embedding::FINGERPRINT)?;
        knowledge.refresh_experience(&id, &store)?;
        ensure!(keys.insert(entry.key.clone(), id.clone()).is_none(), "Duplicate fixture key {}", entry.key);
        sources.insert(id, ("experience".to_owned(), entry.key.clone()));
    }
    let base = fixture_path.parent().unwrap_or(Path::new("."));
    let mut jobs = Vec::new();
    for document in &fixture.documents {
        let options = ImportOptions { title: document.title.clone(), project: document.project.clone(), tags: document.tags.clone(), document_id: None, if_revision: None };
        let job = ingest::enqueue(&knowledge.db, &paths, &base.join(&document.path), &options).with_context(|| format!("Import {}", document.path.display()))?;
        jobs.push((document, job.id));
    }
    // Drive the worker's background loop until parsing, embedding, publishing and index
    // maintenance are finished, as the daemon would between requests.
    let deadline = Instant::now() + Duration::from_secs(1800);
    loop {
        knowledge.tick(&store, Some(&mut *embedder));
        if let Some(error) = &knowledge.background_error { bail!("Background indexing failed: {error}"); }
        if !knowledge.background_active() && knowledge.db.pending()? == 0 { break; }
        ensure!(Instant::now() < deadline, "Indexing did not finish within 30 minutes");
        std::thread::sleep(Duration::from_millis(2));
    }
    let mut documents = Vec::new();
    for (document, job) in jobs {
        let state = knowledge.db.jobs(Some(job.as_str()))?.pop().context("Import job disappeared")?;
        ensure!(state.state == "ready", "Import of {} ended as {}: {:?}", document.path.display(), state.state, state.error);
        let (chunks, bytes, locations): (i64, i64, String) = knowledge.db.connection.query_row(
            "SELECT v.chunk_count,v.text_bytes,v.locations FROM kb_documents d JOIN kb_versions v ON v.id=d.version_id WHERE d.id=?1", [&state.document_id], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?;
        let locations: Vec<Location> = serde_json::from_str(&locations)?;
        let sections: BTreeSet<_> = locations.iter().filter_map(|location| location.section.clone()).collect();
        documents.push(json!({"key":document.key,"path":document.path,"chunks":chunks,"text_bytes":bytes,"sections":sections.len()}));
        ensure!(keys.insert(document.key.clone(), state.document_id.clone()).is_none(), "Duplicate fixture key {}", document.key);
        sources.insert(state.document_id, ("document".to_owned(), document.key.clone()));
    }
    let corpus = Corpus { store, knowledge, sources, _directory: directory };
    Ok((corpus, keys, json!({"mode":"synthetic","documents":documents})))
}

/// Copies the SQLite database (with any committed WAL frames) and the derived vector
/// index. The source directory is only read; a running worker would make the copy
/// inconsistent, so its lock is checked and held shared while copying.
fn snapshot(source: &Path, target: &Path) -> Result<u64> {
    let source = source.canonicalize().with_context(|| format!("Find data directory {}", source.display()))?;
    let database = source.join("knowledge.sqlite3");
    ensure!(database.is_file(), "{} is not a zhishu data directory", source.display());
    let lock_path = source.join("daemon.lock");
    let _lock = if lock_path.is_file() {
        let file = std::fs::File::open(&lock_path)?;
        match fs2::FileExt::try_lock_shared(&file) {
            Ok(()) => Some(file),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => bail!("A zhishu worker is using {}; stop it (zhishu daemon stop or the serve process) before evaluating", source.display()),
            Err(error) => return Err(error.into()),
        }
    } else { None };
    let mut bytes = std::fs::copy(&database, target.join("knowledge.sqlite3"))?;
    let wal = source.join("knowledge.sqlite3-wal");
    if wal.is_file() { bytes += std::fs::copy(&wal, target.join("knowledge.sqlite3-wal"))?; }
    let vectors = source.join("vectors");
    if vectors.is_dir() { bytes += copy_tree(&vectors, &target.join("vectors"))?; }
    else { eprintln!("warning: {} has no vectors/ index; semantic retrieval of the snapshot will be empty", source.display()); }
    Ok(bytes)
}

fn copy_tree(from: &Path, to: &Path) -> Result<u64> {
    std::fs::create_dir_all(to)?;
    let mut bytes = 0;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        // Links are not followed: the snapshot never reads outside the data directory.
        if kind.is_dir() { bytes += copy_tree(&entry.path(), &to.join(entry.file_name()))?; }
        else if kind.is_file() { bytes += std::fs::copy(entry.path(), to.join(entry.file_name()))?; }
    }
    Ok(bytes)
}

fn resolve(fixture: &Fixture, holdouts: &[(&'static str, Vec<LabelledQuery>)], keys: &HashMap<String, String>, corpus: &mut Corpus) -> Result<Vec<Case>> {
    let mut cases = Vec::new();
    let mut seen = BTreeSet::new();
    let builtin = [("calibration", &fixture.calibration), ("evaluation", &fixture.evaluation)];
    for (split, queries) in builtin.into_iter().chain(holdouts.iter().map(|(name, queries)| (*name, queries))) {
        for query in queries {
            ensure!(seen.insert(query.query.trim().to_owned()), "Query {} is repeated; queries must be distinct across all splits", query.id);
            let mut targets = Vec::new();
            for expectation in &query.expected {
                let source_id = keys.get(&expectation.source).cloned().unwrap_or_else(|| expectation.source.clone());
                if !corpus.sources.contains_key(&source_id) {
                    let kind = source_kind(&corpus.knowledge, &source_id)?
                        .with_context(|| format!("Query {} expects unknown source {}", query.id, expectation.source))?;
                    corpus.sources.insert(source_id.clone(), (kind, expectation.source.clone()));
                }
                let kind = corpus.sources[&source_id].0.clone();
                validate_target(&corpus.knowledge, &query.id, &source_id, expectation)?;
                targets.push(Target { source_id, kind, section: expectation.section.clone(), anchor: expectation.anchor.clone() });
            }
            let mut adjacent = Vec::new();
            for expectation in &query.adjacent {
                let source_id = keys.get(&expectation.source).cloned().unwrap_or_else(|| expectation.source.clone());
                let (kind, _) = corpus.sources.get(&source_id).cloned().with_context(|| format!("Query {}: adjacent source {} is not expected", query.id, expectation.source))?;
                ensure!(expectation.anchor.is_some(), "Query {}: adjacent labels need an anchor", query.id);
                validate_target(&corpus.knowledge, &query.id, &source_id, expectation)?;
                adjacent.push(Target { source_id, kind, section: expectation.section.clone(), anchor: expectation.anchor.clone() });
            }
            cases.push(Case { split, id: query.id.clone(), query: query.query.clone(), categories: query.categories.clone(), filter: query.filter.clone(), targets, adjacent });
        }
    }
    Ok(cases)
}

fn source_kind(knowledge: &Knowledge, id: &str) -> Result<Option<String>> {
    use rusqlite::OptionalExtension;
    Ok(knowledge.db.connection.query_row("SELECT 'document' FROM kb_documents WHERE id=?1 UNION ALL SELECT 'experience' FROM experiences WHERE id=?1 LIMIT 1", [id], |row| row.get(0)).optional()?)
}

/// Labels must point at text that exists in the indexed source; a typo would otherwise
/// look like a retrieval miss.
fn validate_target(knowledge: &Knowledge, query: &str, source_id: &str, expectation: &Expectation) -> Result<()> {
    let (body, locations): (String, String) = knowledge.db.connection.query_row(
        "SELECT v.body,v.locations FROM kb_versions v WHERE v.source_id=?1 AND v.state='ready' ORDER BY v.revision DESC LIMIT 1", [source_id], |row| Ok((row.get(0)?, row.get(1)?)))
        .with_context(|| format!("Query {query}: source {} has no published version", expectation.source))?;
    if let Some(section) = &expectation.section {
        let locations: Vec<Location> = serde_json::from_str(&locations)?;
        ensure!(locations.iter().any(|location| location.section.as_ref() == Some(section)), "Query {query}: section {section:?} does not exist in {}", expectation.source);
    }
    if let Some(anchor) = &expectation.anchor { ensure!(body.contains(anchor.as_str()), "Query {query}: anchor {anchor:?} does not occur in {}", expectation.source); }
    Ok(())
}

fn targets_for<'a>(route: Route, case: &'a Case, kind: Option<&str>) -> Vec<&'a Target> {
    let kind = if route.is_search() { Some("experience") } else { kind };
    case.targets.iter().filter(|target| kind.is_none_or(|kind| target.kind == kind)).collect()
}

// One call per route and query: the corpus, models and request options are all needed here.
#[expect(clippy::too_many_arguments)]
fn execute(corpus: &mut Corpus, embedder: &mut Embedder, reranker: &mut Reranker, route: Route, case: &Case, kind: Option<&str>, limit: usize, context: usize) -> Result<Outcome> {
    // Mirrors Engine::execute: vectors are computed from the trimmed query and never cached here;
    // retrieve embeds at most the model window like Engine::retrieve and reports truncation as degraded.
    if route.is_search() {
        let mode = if route == Route::SearchKeyword { SearchMode::Keyword } else { SearchMode::Hybrid };
        let request = SearchRequest { query: case.query.clone(), mode, limit, filter: case.filter.clone() };
        request.validate()?;
        let start = Instant::now();
        let (hits, embedding) = if route == Route::SearchKeyword { (corpus.store.keyword_search(&request)?, None) } else {
            let vector = embedder.query(request.query.trim())?;
            let embedded = start.elapsed();
            (corpus.store.ranked_search(&request, &vector, embedding::threshold(&request.query))?, Some(embedded))
        };
        let total = start.elapsed();
        let hits = hits.into_iter().map(|hit| Hit { source_id: hit.experience.id, kind: "experience".into(), section: None, start: hit.excerpt_start, excerpt: hit.excerpt,
            context: String::new(), rerank_score: None }).collect();
        return Ok(Outcome { hits, total, embedding, policy: embedding::RETRIEVAL_POLICY.into(), degraded_reason: None, response_bytes: 0, rerank: None, match_quality: None });
    }
    let request = RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: case.query.clone(), filter: case.filter.clone(), kind: kind.map(str::to_owned), limit,
        keyword: route == Route::RetrieveKeyword, exact: false, context, rerank: (route == Route::RetrieveRerank).then_some(true) };
    request.validate()?;
    let start = Instant::now();
    let query = request.query.trim();
    let (vector, truncated) = if request.keyword { (None, false) } else {
        let (vector, covered) = embedder.query_prefix(query)?;
        (Some(vector), covered < query.len())
    };
    let embedding = vector.is_some().then(|| start.elapsed());
    // Same call as Engine::retrieve: reranks only when the request asks for it, and a query
    // cut to the model window admits full-text candidates without the coverage requirement.
    let mut result = rerank::retrieve_with(&mut corpus.knowledge, reranker, &request, vector.as_deref(), truncated)?;
    if truncated { result.degrade("query_truncated".into()); }
    let total = start.elapsed();
    let response_bytes = serde_json::to_vec(&result)?.len();
    // A rerank route that did not rerank would be measured as something it is not.
    ensure!(route != Route::RetrieveRerank || result.rerank_applied || result.rerank_reason.as_deref().is_some_and(|reason| reason.starts_with("no_candidates")),
        "Query {} was not reranked: {:?}", case.id, result.rerank_reason);
    let stats = result.rerank_applied.then(|| reranker.last_stats());
    let hits = result.hits.into_iter().map(|hit| {
        let context = hit.context.map(|context| context.before.iter().chain(&context.after).map(|passage| passage.text.as_str()).collect::<Vec<_>>().join("\n")).unwrap_or_default();
        Hit { source_id: hit.source_id, kind: hit.kind, section: hit.location.section, start: hit.location.start, excerpt: hit.excerpt, context, rerank_score: hit.rerank_score }
    }).collect();
    Ok(Outcome { hits, total, embedding, policy: result.policy, degraded_reason: result.degraded_reason, response_bytes, rerank: stats, match_quality: Some(result.match_quality) })
}

/// Grid steps of the calibrated values: each is the smallest grid value above every
/// calibration negative, so the result is reproducible from the fixtures alone.
const SIMILARITY_STEP: f64 = 0.001;
const COVERAGE_STEP: f64 = 0.01;

fn above(value: f64, step: f64) -> f64 { (((value / step + 1e-9).floor() + 1.0) * step * 1e6).round() / 1e6 }

/// Derives `Gate` from the calibration split:
/// 1. the semantic threshold of each passage kind and query script lies just above the most
///    similar passage of that kind for any negative query of that script;
/// 2. the coverage floor lies just above the best-covered full-text candidate of any
///    negative query that has no semantic support under those thresholds.
///
/// Positives are then checked: a positive is admitted when a passage matching one of its
/// expectations passes either rule. The rules before this gate (one threshold per script,
/// every full-text candidate admitted) are reported alongside.
fn calibrate(corpus: &mut Corpus, embedder: &mut Embedder, cases: &[Case], output: Option<&Path>) -> Result<Gate> {
    let mut rows: Vec<(&Case, bool, Vec<CandidateSignal>)> = Vec::new();
    for case in cases.iter().filter(|case| case.split == "calibration") {
        let request = RetrieveRequest { excerpt_chars: None, fields: None, drop_weak: false, query: case.query.clone(), filter: case.filter.clone(), kind: None, limit: 10, keyword: false, exact: false, context: 0, rerank: None };
        let (vector, _) = embedder.query_prefix(case.query.trim())?;
        let signals = corpus.knowledge.candidate_signals(&request, &vector, 1000)?;
        rows.push((case, embedding::latin(&case.query), signals));
    }
    let script = |latin: bool| if latin { "latin" } else { "other" };
    let hit = |signal: &CandidateSignal| Hit { source_id: signal.source_id.clone(), kind: signal.kind.clone(), section: signal.section.clone(), start: signal.start, excerpt: signal.text.clone(), context: String::new(), rerank_score: None };
    // Semantic thresholds: one per passage kind, query script and passage script.
    let mut similarity_worst: BTreeMap<(String, bool, bool), (f64, String)> = BTreeMap::new();
    for (case, latin, signals) in rows.iter().filter(|(case, _, _)| case.targets.is_empty()) {
        for signal in signals {
            let Some(similarity) = signal.similarity else { continue; };
            let worst = similarity_worst.entry((signal.kind.clone(), *latin, embedding::latin(&signal.text))).or_insert((f64::MIN, String::new()));
            if similarity > worst.0 { *worst = (similarity, case.id.clone()); }
        }
    }
    // Positive queries with a target passage in each cell.
    let mut positives: BTreeMap<(String, bool, bool), BTreeSet<&str>> = BTreeMap::new();
    for (case, latin, signals) in rows.iter().filter(|(case, _, _)| !case.targets.is_empty()) {
        for signal in signals.iter().filter(|signal| signal.similarity.is_some() && case.targets.iter().any(|target| target.matches(&hit(signal)))) {
            positives.entry((signal.kind.clone(), *latin, embedding::latin(&signal.text))).or_default().insert(case.id.as_str());
        }
    }
    let own = |kind: &str, query: bool, passage: bool| similarity_worst.get(&(kind.to_owned(), query, passage)).map_or(1.0, |(value, _)| above(*value, SIMILARITY_STEP));
    // A cell without calibration positives cannot be tuned for recall: it takes the stricter value of its script pair.
    let calibrated = |kind: &str, query: bool, passage: bool| positives.contains_key(&(kind.to_owned(), query, passage));
    let threshold = |kind: &str, query: bool, passage: bool| if calibrated(kind, query, passage) { own(kind, query, passage) } else { own("document", query, passage).max(own("experience", query, passage)) };
    let table = |kind: &str| [[threshold(kind, false, false), threshold(kind, false, true)], [threshold(kind, true, false), threshold(kind, true, true)]];
    let mut gate = Gate { coverage: 0.0, document: table("document"), experience: table("experience") };
    let supported = |gate: &Gate, signal: &CandidateSignal, latin: bool| signal.similarity.is_some_and(|similarity| similarity >= gate.similarity(&signal.kind, latin, embedding::latin(&signal.text)));
    // Coverage: above every negative's full-text candidate without semantic support or anchors.
    let mut coverage_worst = (0.0_f64, String::new());
    for (case, latin, signals) in rows.iter().filter(|(case, _, _)| case.targets.is_empty()) {
        for signal in signals {
            let Some((_, coverage)) = signal.lexical else { continue; };
            if signal.anchored || supported(&gate, signal, *latin) { continue; }
            if coverage > coverage_worst.0 { coverage_worst = (coverage, case.id.clone()); }
        }
    }
    gate.coverage = if coverage_worst.1.is_empty() { 0.0 } else { above(coverage_worst.0, COVERAGE_STEP) };
    // The rules before this gate: one threshold per query script, every full-text candidate admitted.
    let before = Gate { coverage: 0.0, document: [[embedding::THRESHOLD; 2], [embedding::ASCII_THRESHOLD; 2]], experience: [[embedding::THRESHOLD; 2], [embedding::ASCII_THRESHOLD; 2]] };
    let admits = |gate: &Gate, signal: &CandidateSignal, latin: bool| supported(gate, signal, latin)
        || signal.lexical.is_some_and(|(_, coverage)| signal.anchored || coverage >= gate.coverage);
    let mut details = Vec::new();
    let (mut lost, mut negatives_open) = (Vec::new(), Vec::new());
    for (case, latin, signals) in &rows {
        let matching: Vec<&CandidateSignal> = signals.iter().filter(|signal| case.targets.iter().any(|target| target.matches(&hit(signal)))).collect();
        let mut by_similarity: Vec<&CandidateSignal> = signals.iter().filter(|signal| signal.similarity.is_some()).collect();
        by_similarity.sort_by(|a, b| b.similarity.unwrap_or(0.0).total_cmp(&a.similarity.unwrap_or(0.0)));
        let best = |kind: Option<&str>, targets: bool| -> Value {
            let pool: Vec<&&CandidateSignal> = if targets { matching.iter().collect() } else { by_similarity.iter().filter(|signal| !matching.iter().any(|m| m.chunk_id == signal.chunk_id)).collect() };
            pool.iter().filter(|signal| kind.is_none_or(|kind| signal.kind == kind)).filter_map(|signal| signal.similarity).fold(None, |best: Option<f64>, value| Some(best.map_or(value, |best| best.max(value))))
                .map_or(Value::Null, |value| json!(round(value)))
        };
        let identifiers: Vec<String> = zhishu::lexical::identifiers(&case.query).into_iter().map(|identifier| identifier.literal).collect();
        let target_rank = by_similarity.iter().position(|signal| matching.iter().any(|m| m.chunk_id == signal.chunk_id)).map(|rank| rank + 1);
        let target_coverage = matching.iter().filter_map(|signal| signal.lexical.map(|(_, coverage)| coverage)).fold(None, |best: Option<f64>, value| Some(best.map_or(value, |best| best.max(value))));
        let admitted_before = signals.iter().filter(|signal| admits(&before, signal, *latin)).count();
        let admitted_after = signals.iter().filter(|signal| admits(&gate, signal, *latin)).count();
        if case.targets.is_empty() {
            if admitted_after > 0 { negatives_open.push(case.id.clone()); }
        } else if !matching.iter().any(|signal| admits(&gate, signal, *latin)) {
            lost.push(json!({"id":case.id,"query":case.query,"admitted_before":matching.iter().any(|signal| admits(&before, signal, *latin)),"target_best_similarity":best(None, true),"target_best_coverage":target_coverage.map(round)}));
        }
        details.push(json!({"id":case.id,"query":case.query,"script":script(*latin),"categories":case.categories,"negative":case.targets.is_empty(),
            "target_best_similarity":best(None, true),"target_similarity_rank":target_rank,"target_best_coverage":target_coverage.map(round),
            "other_best_similarity":{"document":best(Some("document"), false),"experience":best(Some("experience"), false)},
            "admitted_passages":{"before":admitted_before,"after":admitted_after},
            "units":corpus.knowledge.db.unit_frequencies(&case.query)?,"identifiers":identifiers,
            // Raw signals of the full-text candidates and of passages with similarity >= 0.7.
            "signals":signals.iter().filter(|signal| signal.lexical.is_some() || signal.similarity.is_some_and(|value| value >= 0.7)).map(|signal| json!({
                "passage":label(corpus, &hit(signal)),"kind":signal.kind,"script":script(embedding::latin(&signal.text)),"similarity":signal.similarity.map(round),
                "lexical_position":signal.lexical.map(|(position, _)| position),"coverage":signal.lexical.map(|(_, coverage)| round(coverage)),
                "target":matching.iter().any(|m| m.chunk_id == signal.chunk_id),"anchored":signal.anchored,
                "identifiers_contained":!identifiers.is_empty() && identifiers.iter().all(|literal| signal.text.to_ascii_lowercase().contains(literal.as_str()))})).collect::<Vec<_>>()}));
    }
    let gate_json = |gate: &Gate| {
        let table = |values: [[f64; 2]; 2]| json!({"other_query":{"other_passage":values[0][0],"latin_passage":values[0][1]},"latin_query":{"other_passage":values[1][0],"latin_passage":values[1][1]}});
        json!({"coverage":gate.coverage,"document":table(gate.document),"experience":table(gate.experience)})
    };
    let cells: Vec<Value> = ["document", "experience"].into_iter().flat_map(|kind| [false, true].into_iter().flat_map(move |query| [false, true].into_iter().map(move |passage| (kind, query, passage))))
        .map(|(kind, query, passage)| {
            let worst = similarity_worst.get(&(kind.to_owned(), query, passage));
            json!({"kind":kind,"query":script(query),"passage":script(passage),"threshold":threshold(kind, query, passage),
                "negative":worst.map(|(_, id)| id),"similarity":worst.map(|(value, _)| round(*value)),
                "positives":positives.get(&(kind.to_owned(), query, passage)).map_or(0, BTreeSet::len),"script_pair_fallback":!calibrated(kind, query, passage)})
        }).collect();
    let report = json!({
        "calibrated":gate_json(&gate),"compiled":gate_json(&GATE),"matches_compiled":gate == GATE,
        "determined_by":{"similarity":cells,
            "coverage":{"negative":coverage_worst.1,"coverage":round(coverage_worst.0)}},
        "positives_lost":lost,"negatives_with_admitted_passages":negatives_open,"queries":details,
    });
    println!("{}", serde_json::to_string_pretty(&json!({"calibrated":report["calibrated"],"compiled":report["compiled"],"matches_compiled":report["matches_compiled"],
        "determined_by":report["determined_by"],"positives_lost":report["positives_lost"],"negatives_with_admitted_passages":report["negatives_with_admitted_passages"]}))?);
    if let Some(path) = output { std::fs::write(path, serde_json::to_vec_pretty(&report)?)?; }
    Ok(gate)
}

/// Derives the reranking gate from the calibration split; see `method.rerank_calibration`.
fn calibrate_rerank(corpus: &mut Corpus, embedder: &mut Embedder, reranker: &mut Reranker, cases: &[Case], limit: usize) -> Result<(Option<f32>, Value)> {
    let logit = |hit: &Hit| hit.rerank_score.map(|score| (score / (1.0 - score)).ln());
    reranker.set_threshold(None);
    let (mut positives, mut negatives, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    for case in cases.iter().filter(|case| case.split == "calibration") {
        let outcome = execute(corpus, embedder, reranker, Route::RetrieveRerank, case, None, limit, 0)?;
        let targets = targets_for(Route::RetrieveRerank, case, None);
        if targets.is_empty() {
            // The first hit carries the highest score; an empty result needs no gate.
            if let Some(score) = outcome.hits.first().and_then(logit) { negatives.push((case.id.clone(), score)); }
        } else {
            match outcome.hits.iter().find(|hit| targets.iter().any(|target| target.matches(hit))).and_then(logit) {
                Some(score) => positives.push((case.id.clone(), score)),
                None => skipped.push(case.id.clone()),
            }
        }
    }
    ensure!(!positives.is_empty(), "The calibration split has no positive query with a matching reranked hit");
    let lowest = positives.iter().map(|(_, score)| *score).fold(f64::INFINITY, f64::min);
    let below = negatives.iter().map(|(_, score)| *score).filter(|score| *score < lowest).fold(f64::NEG_INFINITY, f64::max);
    // Rounded to three decimals unless rounding would leave the gap between the two sides.
    let threshold = below.is_finite().then(|| {
        let midpoint = (lowest + below) / 2.0;
        let rounded = (midpoint * 1000.0).round() / 1000.0;
        if rounded > below && rounded <= lowest { rounded } else { midpoint }
    });
    let emptied = threshold.map_or(0, |threshold| negatives.iter().filter(|(_, score)| *score < threshold).count());
    let round = |items: &[(String, f64)]| items.iter().map(|(id, score)| json!({"id":id,"logit":(score * 1000.0).round() / 1000.0})).collect::<Vec<_>>();
    Ok((threshold.map(|threshold| threshold as f32), json!({"threshold_logit":threshold,"lowest_positive":lowest,"highest_negative_below":below.is_finite().then_some(below),
        "negatives_emptied":emptied,"negatives_with_hits":negatives.len(),"positives":round(&positives),"negatives":round(&negatives),"positives_without_match":skipped})))
}

/// Resident set size of this process in KiB (Linux only).
fn rss_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| line.strip_prefix("VmRSS:")).and_then(|value| value.trim().trim_end_matches("kB").trim().parse().ok())
}

fn label(corpus: &Corpus, hit: &Hit) -> String {
    let name = corpus.sources.get(&hit.source_id).map_or(hit.source_id.as_str(), |(_, key)| key.as_str());
    match &hit.section {
        Some(section) => format!("{name}#{section}"),
        None if hit.kind == "document" => format!("{name}@{}", hit.start),
        None => name.to_owned(),
    }
}

fn target_label(corpus: &Corpus, target: &Target) -> String {
    let name = corpus.sources.get(&target.source_id).map_or(target.source_id.as_str(), |(_, key)| key.as_str());
    match (&target.section, &target.anchor) {
        (Some(section), _) => format!("{name}#{section}"),
        (None, Some(anchor)) => format!("{name}~{anchor}"),
        (None, None) => name.to_owned(),
    }
}

fn corpus_statistics(corpus: &Corpus, documents: Value) -> Result<Value> {
    let connection = &corpus.knowledge.db.connection;
    let count = |sql: &str| -> Result<i64> { Ok(connection.query_row(sql, [], |row| row.get(0))?) };
    let mut statement = connection.prepare("SELECT v.kind,count(*) FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id WHERE v.state='ready' GROUP BY v.kind ORDER BY v.kind")?;
    let chunks: BTreeMap<String, i64> = statement.query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?.collect::<std::result::Result<_, _>>()?;
    Ok(json!({"documents":count("SELECT count(*) FROM kb_documents")?,"experiences":corpus.store.count()?,
        "document_text_bytes":count("SELECT coalesce(sum(v.text_bytes),0) FROM kb_documents d JOIN kb_versions v ON v.id=d.version_id")?,
        "unified_chunks":chunks.values().sum::<i64>(),"unified_chunks_by_kind":chunks,"legacy_experience_chunks":corpus.store.chunk_count()?,
        "indexing_pending":corpus.knowledge.db.pending()?,"source":documents}))
}

#[derive(Default)]
struct Tally {
    positives: usize, at5: usize, at10: usize, source_at10: usize, reciprocal: f64, coverage: f64, empty: usize, other_kind: usize,
    negatives: usize, negatives_empty: usize, negative_hits: usize,
}

impl Tally {
    fn add(&mut self, targets: &[&Target], hits: &[Hit]) {
        if targets.is_empty() {
            self.negatives += 1;
            self.negatives_empty += usize::from(hits.is_empty());
            self.negative_hits += hits.len();
            return;
        }
        self.positives += 1;
        let rank = hits.iter().position(|hit| targets.iter().any(|target| target.matches(hit)));
        self.at5 += usize::from(rank.is_some_and(|rank| rank < 5));
        self.at10 += usize::from(rank.is_some_and(|rank| rank < 10));
        self.reciprocal += rank.map_or(0.0, |rank| 1.0 / (rank + 1) as f64);
        self.source_at10 += usize::from(hits.iter().take(10).any(|hit| targets.iter().any(|target| target.source_id == hit.source_id)));
        let sources: BTreeSet<_> = targets.iter().map(|target| target.source_id.as_str()).collect();
        let covered = sources.iter().filter(|source| targets.iter().any(|target| target.source_id == **source && hits.iter().take(10).any(|hit| target.matches(hit)))).count();
        self.coverage += covered as f64 / sources.len() as f64;
        self.empty += usize::from(hits.is_empty());
        self.other_kind += usize::from(hits.first().is_some_and(|top| !targets.iter().any(|target| target.kind == top.kind)));
    }

    fn positives(&self) -> Value {
        if self.positives == 0 { return Value::Null; }
        let share = |count: usize| round(count as f64 / self.positives as f64);
        json!({"queries":self.positives,"recall_at_5":share(self.at5),"recall_at_10":share(self.at10),"mrr":round(self.reciprocal / self.positives as f64),
            "source_recall_at_10":share(self.source_at10),"source_coverage_at_10":round(self.coverage / self.positives as f64),
            "empty_results":self.empty,"top1_other_kind":self.other_kind})
    }

    fn negatives(&self) -> Value {
        if self.negatives == 0 { return Value::Null; }
        json!({"queries":self.negatives,"empty":self.negatives_empty,"empty_rate":round(self.negatives_empty as f64 / self.negatives as f64),"returned_hits":self.negative_hits})
    }
}

#[derive(Default)]
struct Groups { overall: Tally, by_kind: BTreeMap<String, Tally>, by_category: BTreeMap<String, Tally>, by_language: BTreeMap<String, Tally> }

impl Groups {
    fn add(&mut self, case: &Case, targets: &[&Target], hits: &[Hit]) {
        self.overall.add(targets, hits);
        if !targets.is_empty() { self.by_kind.entry(case.group().into()).or_default().add(targets, hits); }
        for category in &case.categories { self.by_category.entry(category.clone()).or_default().add(targets, hits); }
        self.by_language.entry(case.language().into()).or_default().add(targets, hits);
    }

    fn report(&self, search: bool) -> Value {
        let both = |tally: &Tally| json!({"positives":tally.positives(),"negatives":tally.negatives()});
        let mut value = json!({"positives":self.overall.positives(),"negatives":self.overall.negatives(),
            "by_category":self.by_category.iter().map(|(name, tally)| (name.clone(), both(tally))).collect::<serde_json::Map<_, _>>(),
            "by_language":self.by_language.iter().map(|(name, tally)| (name.clone(), both(tally))).collect::<serde_json::Map<_, _>>()});
        // Legacy search sees experience expectations only, so its kind groups are not comparable.
        if !search { value["by_expected_kind"] = self.by_kind.iter().map(|(name, tally)| (name.clone(), tally.positives())).collect::<serde_json::Map<_, _>>().into(); }
        value
    }
}

fn summary(samples: &[f64]) -> Value {
    if samples.is_empty() { return Value::Null; }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let rank = |p: f64| sorted[((p * sorted.len() as f64).ceil() as usize).clamp(1, sorted.len()) - 1];
    json!({"p50":round(rank(0.50)),"p95":round(rank(0.95)),"mean":round(sorted.iter().sum::<f64>() / sorted.len() as f64),"max":round(sorted[sorted.len() - 1])})
}

fn millis(duration: Duration) -> f64 { duration.as_secs_f64() * 1000.0 }
fn round(value: f64) -> f64 { (value * 10000.0).round() / 10000.0 }

fn print_summary(report: &Value) {
    println!("corpus: {} documents, {} experiences, {} unified chunks", report["corpus"]["documents"], report["corpus"]["experiences"], report["corpus"]["unified_chunks"]);
    println!("{:<18} {:<20} {:>9} {:>7} {:>7} {:>7} {:>9} {:>8} {:>8}", "route", "split", "positives", "R@5", "R@10", "MRR", "neg empty", "P50 ms", "P95 ms");
    for (path, name) in [("retrieve", "default"), ("retrieve", "keyword"), ("retrieve", "rerank"), ("search", "hybrid"), ("search", "keyword")] {
        let route = &report[path][name];
        if route.is_null() { continue; }
        for split in report["fixtures"]["splits"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            let positives = &route[split]["positives"];
            let negatives = &route[split]["negatives"];
            let cell = |value: &Value| match value { Value::Null => "-".to_owned(), Value::Number(number) => number.as_f64().map_or_else(|| number.to_string(), |x| if x.fract() == 0.0 { format!("{x}") } else { format!("{x:.3}") }), other => other.to_string() };
            println!("{:<18} {:<20} {:>9} {:>7} {:>7} {:>7} {:>9} {:>8} {:>8}", format!("{path}.{name}"), split, cell(&positives["queries"]), cell(&positives["recall_at_5"]), cell(&positives["recall_at_10"]),
                cell(&positives["mrr"]), format!("{}/{}", cell(&negatives["empty"]), cell(&negatives["queries"])), cell(&route["latency_ms"]["total"]["p50"]), cell(&route["latency_ms"]["total"]["p95"]));
        }
    }    let rerank = &report["rerank"];
    if !rerank.is_null() {
        println!("rerank {}: gate logit {} ({}), step P50/P95 {}/{} ms, increment P50/P95 {}/{} ms, load {} ms, RSS KiB before/after load/after queries/after release {}/{}/{}/{}",
            rerank["model"], rerank["threshold_logit"], rerank["threshold_source"], rerank["latency_ms"]["rerank_step"]["p50"], rerank["latency_ms"]["rerank_step"]["p95"],
            rerank["latency_ms"]["increment_over_default"]["p50"], rerank["latency_ms"]["increment_over_default"]["p95"], rerank["load_ms"],
            rerank["rss_kib"]["before_load"], rerank["rss_kib"]["after_load"], rerank["rss_kib"]["after_queries"], rerank["rss_kib"]["after_release"]);
    }
}

fn resolve_groups(fixture: &Fixture, keys: &HashMap<String, String>, corpus: &Corpus) -> Result<Vec<Vec<Target>>> {
    fixture.near_duplicate_groups.iter().enumerate().map(|(index, group)| group.members.iter().map(|member| {
        let source_id = keys.get(&member.source).cloned().unwrap_or_else(|| member.source.clone());
        let kind = match corpus.sources.get(&source_id) { Some((kind, _)) => kind.clone(),
            None => source_kind(&corpus.knowledge, &source_id)?.with_context(|| format!("near_duplicate_groups[{index}]: unknown source {}", member.source))? };
        validate_target(&corpus.knowledge, &format!("near_duplicate_groups[{index}]"), &source_id, member)?;
        Ok(Target { source_id, kind, section: member.section.clone(), anchor: member.anchor.clone() })
    }).collect()).collect()
}

/// Cut-offs for answer_visible: the top hit alone, the first three and the first ten.
const VISIBLE_AT: [usize; 3] = [1, 3, 10];

/// Whether the first `k` hits together show every anchor of the expected passage and of its
/// neighbours, counting each hit's excerpt and any context returned with it.
fn answer_visible(case: &Case, hits: &[Hit], k: usize) -> bool {
    case.targets.iter().chain(&case.adjacent).filter_map(|target| target.anchor.as_ref().map(|anchor| (target, anchor)))
        .all(|(target, anchor)| hits.iter().take(k).any(|hit| hit.source_id == target.source_id && (hit.excerpt.contains(anchor.as_str()) || hit.context.contains(anchor.as_str()))))
}

/// Hits in the first ten that repeat a near-duplicate group already shown by an earlier hit.
fn duplicate_slots(hits: &[Hit], groups: &[Vec<Target>]) -> usize {
    let mut seen = BTreeSet::new();
    let mut slots = 0;
    for hit in hits.iter().take(10) {
        let matched: BTreeSet<usize> = groups.iter().enumerate()
            .filter(|(_, members)| members.iter().any(|member| hit.source_id == member.source_id && member.section.as_ref().is_none_or(|section| hit.section.as_ref() == Some(section))))
            .map(|(index, _)| index).collect();
        if !matched.is_disjoint(&seen) { slots += 1; }
        seen.extend(matched);
    }
    slots
}

/// retrieve.default measurements beyond recall, per split and context level.
#[derive(Default)]
struct Extras {
    /// (split, context) -> (context queries, visible counts at VISIBLE_AT)
    visible: BTreeMap<(&'static str, u8), (usize, [usize; 3])>,
    /// split -> (queries, duplicate slots, queries with a duplicate slot)
    duplicates: BTreeMap<&'static str, (usize, usize, usize)>,
    /// (split, context) -> response sizes
    bytes: BTreeMap<(&'static str, u8), Vec<f64>>,
}

impl Extras {
    fn add(&mut self, case: &Case, context: u8, outcome: &Outcome, groups: &[Vec<Target>]) {
        self.bytes.entry((case.split, context)).or_default().push(outcome.response_bytes as f64);
        if !case.adjacent.is_empty() {
            let entry = self.visible.entry((case.split, context)).or_default();
            entry.0 += 1;
            for (count, k) in entry.1.iter_mut().zip(VISIBLE_AT) { *count += usize::from(answer_visible(case, &outcome.hits, k)); }
        }
        if context == 0 {
            let slots = duplicate_slots(&outcome.hits, groups);
            let entry = self.duplicates.entry(case.split).or_default();
            entry.0 += 1;
            entry.1 += slots;
            entry.2 += usize::from(slots > 0);
        }
    }

    fn report(&self, splits: &[&'static str]) -> Value {
        let mut value = serde_json::Map::new();
        for &split in splits {
            let mut visible = serde_json::Map::new();
            let mut bytes = serde_json::Map::new();
            for context in 0..=2u8 {
                if let Some((queries, counts)) = self.visible.get(&(split, context)) {
                    visible.insert(format!("context_{context}"), json!({"queries":queries,"at_1":round(counts[0] as f64 / *queries as f64),
                        "at_3":round(counts[1] as f64 / *queries as f64),"at_10":round(counts[2] as f64 / *queries as f64)}));
                }
                if let Some(samples) = self.bytes.get(&(split, context)) { bytes.insert(format!("context_{context}"), summary(samples)); }
            }
            let (queries, slots, affected) = self.duplicates.get(split).copied().unwrap_or_default();
            value.insert(split.into(), json!({"answer_visible":visible,"response_bytes":bytes,
                "duplicate_slots_at_10":{"queries":queries,"slots":slots,"queries_with_duplicates":affected}}));
        }
        json!({"route":"retrieve.default","method":{
            "answer_visible":"queries with adjacent labels; share whose first k hits show every expected and adjacent anchor in an excerpt or in the context returned with a hit",
            "duplicate_slots_at_10":"hits in the first ten that belong to a near_duplicate_groups entry already shown by an earlier hit",
            "response_bytes":"size of the serialized retrieve result per query"},"splits":value})
    }
}

fn print_extras(report: &Value) {
    let extras = &report["context_and_duplicates"]["splits"];
    println!("{:<20} {:>9} {:>22} {:>10} {:>12}", "retrieve.default", "dup slots", "visible@1/3/10 (ctx 0)", "bytes P50", "bytes max");
    for split in report["fixtures"]["splits"].as_array().into_iter().flatten().filter_map(Value::as_str) {
        let value = &extras[split];
        let visible = &value["answer_visible"]["context_0"];
        let visible = if visible.is_null() { "-".to_owned() } else { format!("{}/{}/{}", visible["at_1"], visible["at_3"], visible["at_10"]) };
        println!("{:<20} {:>9} {:>22} {:>10} {:>12}", split, value["duplicate_slots_at_10"]["slots"], visible,
            value["response_bytes"]["context_0"]["p50"], value["response_bytes"]["context_0"]["max"]);
    }
}

/// Similarity of every pair of current chunks from different sources, split into pairs inside
/// one near_duplicate_groups entry and all others, and the overlap share of consecutive chunks
/// of one version. Shows whether DUPLICATE_COSINE and MERGE_OVERLAP separate the corpus.
fn dedup_stats(corpus: &Corpus, groups: &[Vec<Target>]) -> Result<Value> {
    let connection = &corpus.knowledge.db.connection;
    let mut statement = connection.prepare("SELECT c.id,c.version_id,v.source_id,c.text,c.location,c.vector FROM kb_chunks c JOIN kb_versions v ON v.id=c.version_id
        WHERE v.state='ready' AND ((v.kind='document' AND EXISTS(SELECT 1 FROM kb_documents d WHERE d.id=v.source_id AND d.version_id=v.id))
          OR (v.kind='experience' AND EXISTS(SELECT 1 FROM experiences e WHERE e.id=v.source_id AND e.revision=v.revision))) ORDER BY c.id")?;
    struct Row { id: i64, version: String, source: String, location: Location, fingerprint: dedup::Fingerprint, vector: Vec<f32>, groups: BTreeSet<usize> }
    let rows = statement.query_map([], |row| Ok((row.get::<_, i64>(0)?, row.get::<_, String>(1)?, row.get::<_, String>(2)?, row.get::<_, String>(3)?, row.get::<_, String>(4)?, row.get::<_, Vec<u8>>(5)?)))?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let rows: Vec<Row> = rows.into_iter().map(|(id, version, source, text, location, vector)| {
        let location: Location = serde_json::from_str(&location)?;
        let groups = groups.iter().enumerate().filter(|(_, members)| members.iter().any(|member| member.source_id == source
            && member.section.as_ref().is_none_or(|section| location.section.as_ref() == Some(section)))).map(|(index, _)| index).collect();
        let vector = vector.as_chunks::<4>().0.iter().map(|bytes| f32::from_le_bytes(*bytes)).collect();
        Ok(Row { id, version, source, location, fingerprint: dedup::Fingerprint::new(&text, None), vector, groups })
    }).collect::<Result<_>>()?;
    let (mut labelled, mut other) = (Vec::new(), Vec::new());
    let (mut labelled_text, mut other_text, mut labelled_either, mut other_either) = (0, 0, 0, 0);
    let mut closest_other = Vec::new();
    for (index, a) in rows.iter().enumerate() {
        for b in &rows[index + 1..] {
            if a.source == b.source { continue; }
            let cosine = dedup::cosine(&a.vector, &b.vector);
            let text = a.fingerprint.duplicates(&b.fingerprint);
            let either = text || cosine > dedup::DUPLICATE_COSINE;
            if a.groups.is_disjoint(&b.groups) {
                other.push(cosine); other_text += usize::from(text); other_either += usize::from(either);
                closest_other.push((cosine, label_chunk(corpus, a.source.as_str(), &a.location), label_chunk(corpus, b.source.as_str(), &b.location)));
            } else { labelled.push(cosine); labelled_text += usize::from(text); labelled_either += usize::from(either); }
        }
    }
    closest_other.sort_by(|x, y| y.0.total_cmp(&x.0));
    let mut shares = Vec::new();
    for pair in rows.windows(2) {
        if pair[0].version == pair[1].version && pair[1].id > pair[0].id {
            let share = dedup::overlap_share(&pair[0].location, &pair[1].location);
            if share > 0.0 { shares.push(share); }
        }
    }
    let distribution = |values: &mut Vec<f64>| -> Value {
        if values.is_empty() { return Value::Null; }
        values.sort_by(f64::total_cmp);
        let at = |p: f64| values[((p * values.len() as f64).ceil() as usize).clamp(1, values.len()) - 1];
        json!({"count":values.len(),"min":round(values[0]),"p50":round(at(0.5)),"p99":round(at(0.99)),"max":round(values[values.len() - 1])})
    };
    let above = |values: &[f64]| values.iter().filter(|value| **value > dedup::DUPLICATE_COSINE).count();
    let merged = shares.iter().filter(|share| **share >= dedup::MERGE_OVERLAP).count();
    Ok(json!({"duplicate_cosine":dedup::DUPLICATE_COSINE,"merge_overlap":dedup::MERGE_OVERLAP,
        "labelled_near_duplicate_pairs":{"cosine":distribution(&mut labelled.clone()),"above_cosine":above(&labelled),"text_rule":labelled_text,"detected":labelled_either},
        "other_cross_source_pairs":{"cosine":distribution(&mut other.clone()),"above_cosine":above(&other),"text_rule":other_text,"detected":other_either,
            "closest":closest_other.iter().take(5).map(|(cosine, a, b)| json!({"cosine":round(*cosine),"a":a,"b":b})).collect::<Vec<_>>()},
        "consecutive_chunk_overlap_share":{"overlapping_pairs":distribution(&mut shares),"merged":merged},
        "method":"all pairs of current chunks from different sources; labelled pairs share a near_duplicate_groups entry; text_rule is equal or contained normalized text; detected applies text_rule or cosine > duplicate_cosine"}))
}

fn label_chunk(corpus: &Corpus, source: &str, location: &Location) -> String {
    let name = corpus.sources.get(source).map_or(source, |(_, key)| key.as_str());
    match &location.section { Some(section) => format!("{name}#{section}"), None => format!("{name}@{}", location.start) }
}
