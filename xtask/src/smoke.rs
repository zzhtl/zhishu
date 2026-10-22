use std::{fs, path::Path, thread, time::{Duration, Instant}};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use crate::{absolute, common::{cli, write_json}};

pub fn run(binary: &Path, data_dir: &Path, model_dir: &Path, output: &Path) -> Result<Value> {
    let binary = binary.canonicalize().context("Find CLI binary")?;
    let data_dir = absolute(data_dir)?;
    let model_dir = model_dir.canonicalize().context("Find offline model")?;
    fs::create_dir_all(&data_dir)?;
    cli(&binary, &data_dir, &["init", "--offline-model", model_dir.to_str().context("Model path is not UTF-8")?], None, "ok")?;
    let identifier = uuid::Uuid::now_v7().to_string();
    let result = scenario(&binary, &data_dir, &identifier);
    // A failing check must not leave a synthetic experience in the selected database.
    let cleanup = cleanup(&binary, &data_dir, &identifier);
    let stop = cli(&binary, &data_dir, &["daemon", "stop"], None, "ok");
    result?;
    cleanup?;
    stop?;
    let report = json!({"result":"passed", "synthetic":true, "runner":"cargo xtask smoke",
        "checks":["real-model init", "CLI add", "keyword and hybrid retrieval", "legacy semantic mode compatibility",
            "warm query cache observes correction, rating and deletion",
            "correction replaces indexes and clears score", "stale revision rejected", "explicit rating",
            "restart persistence", "deletion"]});
    write_json(output, &report)?;
    Ok(report)
}

fn scenario(binary: &Path, data: &Path, id: &str) -> Result<()> {
    let project = format!("smoke-{id}");
    let mut value = json!({"title":"[模拟验证] SQLite 写入锁冲突",
        "body":"SQLite 报 database is locked 时检查长事务。original_marker_72651。",
        "project":project, "tags":["sqlite"], "sources":["synthetic:cli-smoke"], "score":90});
    let entry = cli(binary, data, &["add", "--id", id], Some(&value), "ok")?;
    ensure!(entry["revision"] == 1, "Unexpected initial revision: {entry}");
    let keyword = cli(binary, data, &["search", "original_marker_72651", "--mode", "keyword", "--project", &project], None, "ok")?;
    let hits = keyword["hits"].as_array().context("Missing keyword results")?;
    ensure!(hits.len() == 1 && hits[0]["experience"]["id"] == id, "Keyword retrieval failed: {keyword}");
    for (mode,expected) in [(None,"hybrid"),(Some("semantic"),"semantic")] {
        let mut args = vec!["search","original_marker_72651","--project",&project];
        if let Some(mode) = mode { args.extend_from_slice(&["--mode",mode]); }
        let result = cli(binary,data,&args,None,"ok")?;
        let hits = result["hits"].as_array().context("Missing hybrid results")?;
        ensure!(hits.len()==1 && hits[0]["experience"]["id"]==id && hits[0]["mode"]==expected,"Hybrid mode compatibility failed: {result}");
    }
    let semantic = cli(binary, data, &["search", "SQLite database is locked 写入锁冲突", "--project", &project], None, "ok")?;
    ensure!(semantic["hits"].as_array().context("Missing semantic results")?.iter().any(|h| h["experience"]["id"] == id),
        "Semantic retrieval failed: {semantic}");
    value["body"] = json!("SQLite 同时只允许一个写事务。出现写锁冲突应缩短事务，并设置合理 busy_timeout。corrected_marker_83762。");
    value.as_object_mut().context("Input must be an object")?.remove("score");
    let corrected = cli(binary, data, &["update", id, "--if-revision", "1"], Some(&value), "ok")?;
    ensure!(corrected["revision"] == 2 && corrected["score"].is_null() && corrected["created_at_ms"] == entry["created_at_ms"],
        "Correction did not preserve the contract: {corrected}");
    let old = cli(binary, data, &["search", "original_marker_72651", "--mode", "keyword", "--project", &project], None, "ok")?;
    ensure!(old["hits"] == json!([]), "Old index remains searchable: {old}");
    let old = cli(binary,data,&["search","original_marker_72651","--project",&project],None,"ok")?;
    ensure!(old["hits"]==json!([]),"Warm hybrid query returned corrected content: {old}");
    let new = cli(binary, data, &["search", "corrected_marker_83762", "--mode", "keyword", "--project", &project], None, "ok")?;
    ensure!(!new["hits"].as_array().context("Missing corrected results")?.is_empty(), "Corrected index is missing");
    let warm = cli(binary,data,&["search","corrected_marker_83762","--project",&project],None,"ok")?;
    ensure!(warm["hits"][0]["experience"]["score"].is_null(),"Hybrid query retained the previous score");
    let conflict = cli(binary, data, &["rate", id, "--if-revision", "1", "--score", "99"], None, "error")?;
    ensure!(conflict["code"] == "revision_conflict", "Expected revision conflict: {conflict}");
    let rated = cli(binary, data, &["rate", id, "--if-revision", "2", "--score", "85", "--reason", "模拟验证"], None, "ok")?;
    ensure!(rated["revision"] == 3 && rated["score"] == 85, "Rating failed: {rated}");
    let warm = cli(binary,data,&["search","corrected_marker_83762","--project",&project],None,"ok")?;
    ensure!(warm["hits"][0]["experience"]["score"]==85,"Warm hybrid query did not observe rating");
    cli(binary, data, &["daemon", "stop"], None, "ok")?;
    wait_for_stop(data)?;
    let persisted = cli(binary, data, &["get", id], None, "ok")?;
    ensure!(persisted["body"] == value["body"] && persisted["score"] == 85, "Restart lost committed data");
    cli(binary, data, &["delete", id, "--if-revision", "3"], None, "ok")?;
    let missing = cli(binary, data, &["get", id], None, "error")?;
    ensure!(missing["code"] == "not_found", "Deleted experience remains: {missing}");
    let deleted = cli(binary, data, &["search", "corrected_marker_83762", "--mode", "keyword", "--project", &project], None, "ok")?;
    ensure!(deleted["hits"] == json!([]), "Deleted index remains searchable");
    let deleted = cli(binary,data,&["search","corrected_marker_83762","--project",&project],None,"ok")?;
    ensure!(deleted["hits"]==json!([]),"Hybrid query returned a deleted experience");
    Ok(())
}

fn cleanup(binary: &Path, data: &Path, id: &str) -> Result<()> {
    // list is model-free and confined to the unique project generated by this run.
    let entries = cli(binary, data, &["list", "--project", &format!("smoke-{id}")], None, "ok")?;
    for entry in entries.as_array().context("Invalid cleanup listing")? {
        if entry["id"] == id {
            let revision = entry["revision"].as_u64().context("Missing cleanup revision")?.to_string();
            cli(binary, data, &["delete", id, "--if-revision", &revision], None, "ok")?;
        }
    }
    Ok(())
}

pub fn wait_for_stop(data: &Path) -> Result<()> {
    let start = Instant::now();
    #[cfg(unix)]
    while data.join("daemon.sock").exists() {
        ensure!(start.elapsed() < Duration::from_secs(5), "Worker did not stop in time");
        thread::sleep(Duration::from_millis(20));
    }
    #[cfg(not(unix))]
    { let _ = (data, start); thread::sleep(Duration::from_millis(200)); }
    Ok(())
}
