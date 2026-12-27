//! The report of a battery on disk, written while it runs, so that a stop, a crash or a power cut still leaves a usable report.
//!
//! One file in the data folder, readable by its owner only, replaced whole each time (`fsafe::write_atomic_private`), and already cleaned the way
//! the report is (nothing private reaches the disk that would not reach the report). It is written at the start of every step, at the end of
//! every model, at the end of the battery, and otherwise at most every few seconds. After a restart of the program the page finds it again; a
//! battery that did not end says so, with the step it was in and the last lines of its log.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::{
    eyes,
    report::{render_json, Item, Report, Status, SECTIONS},
};
use crate::report::{redact, Private};

const FILE: &str = "helpme-report.json";
const VERSION: u64 = 1;
const MAX_BYTES: u64 = 8 << 20;
/// Lines of the log kept with it.
pub const LOG_LINES: usize = 15;

pub fn path(home: &Path) -> PathBuf {
    home.join(FILE)
}

pub struct Saved {
    /// `done`, `stopped`, `failed` or `interrupted`
    pub state: &'static str,
    pub started_unix: u64,
    pub elapsed_s: u64,
    pub report: Report,
}

pub struct Now<'a> {
    pub state: &'a str,
    pub step: &'a str,
    pub started_unix: u64,
    pub elapsed_s: u64,
    pub log: &'a [String],
    pub report: &'a Report,
}

fn is_over(state: &str) -> bool {
    matches!(state, "done" | "stopped" | "failed" | "interrupted")
}

pub fn to_value(n: &Now, p: &Private) -> Value {
    json!({
        "v": VERSION,
        "state": n.state,
        "step": redact(n.step, p),
        "started_unix": n.started_unix,
        "elapsed_s": n.elapsed_s,
        "log": n.log.iter().rev().take(LOG_LINES).rev().map(|l| redact(l, p)).collect::<Vec<_>>(),
        "report": render_json(n.report, p, !is_over(n.state)),
    })
}

pub fn write(home: &Path, v: &Value) -> std::io::Result<()> {
    crate::fsafe::write_atomic_private(&path(home), &serde_json::to_vec(v).unwrap_or_default())
}

pub fn read(home: &Path) -> Option<Saved> {
    let p = path(home);
    if std::fs::metadata(&p).ok()?.len() > MAX_BYTES {
        return None;
    }
    from_value(&serde_json::from_slice(&std::fs::read(p).ok()?).ok()?)
}

fn texts(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// The saved report as the program knows it. A section or a question this version does not have is left out.
pub fn from_value(v: &Value) -> Option<Saved> {
    if v["v"].as_u64() != Some(VERSION) {
        return None;
    }
    let r = &v["report"];
    let mut rep = Report::new();
    rep.header = texts(&r["header"]);
    rep.notes = texts(&r["notes"]);
    rep.final_state = r["final_state"].as_str().unwrap_or("").to_string();
    for s in r["sections"].as_array()? {
        let Some((id, _)) = SECTIONS.iter().find(|(id, _)| Some(*id) == s["id"].as_str()) else { continue };
        if s["status"].as_str() == Some("not run") {
            continue;
        }
        let sec = rep.section(id);
        sec.lines = texts(&s["lines"]);
        sec.items = s["items"]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|i| {
                        Some(Item {
                            status: Status::parse(i["status"].as_str()?)?,
                            name: i["name"].as_str()?.to_string(),
                            detail: i["detail"].as_str().unwrap_or("").to_string(),
                            group: i["model"].as_str().map(str::to_string),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
    }
    for a in r["person"].as_array().into_iter().flatten() {
        // the check of the page's own answers; the cleaning may have made a comment longer than the limit
        let mut a = a.clone();
        a["comment"] = json!(a["comment"].as_str().unwrap_or("").chars().take(eyes::COMMENT_MAX).collect::<String>());
        if let Ok(a) = eyes::parse(&a, std::env::consts::OS) {
            eyes::merge(&mut rep.answers, a);
        }
    }
    let state = match v["state"].as_str()? {
        "done" => "done",
        "stopped" => "stopped",
        "failed" => "failed",
        _ if plant(2) => "done",
        _ => "interrupted",
    };
    // the second time it is read the words below are already in it
    if state == "interrupted" && v["state"].as_str() != Some("interrupted") {
        let step = v["step"].as_str().unwrap_or("");
        rep.final_state = format!("INTERRUPTED: the program ended before the battery did, during \"{step}\". This is a PARTIAL report: everything above was written before that.");
        for l in texts(&v["log"]) {
            rep.notes.push(format!("last lines of the log: {l}"));
        }
    }
    Some(Saved { state, started_unix: v["started_unix"].as_u64().unwrap_or(0), elapsed_s: v["elapsed_s"].as_u64().unwrap_or(0), report: rep })
}

/// Test-only, `BURITI_PLANT_A68_SAVED=<n>`: 1 nothing is written while the battery runs, 2 an interrupted battery is shown as done, 3 a report too long
/// for an issue does not say so. Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A68_SAVED").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
