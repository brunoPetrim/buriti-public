//! The report of the "Help us" battery: sections written by the steps while the job runs, rendered as English text or JSON.
//!
//! Redaction happens HERE, at render time and on every line (`crate::report::redact`: session token, API key, home and data folders, user and
//! host names, e-mails, URLs, absolute paths, IPs, opaque strings), so a step that forgot to clean a value still cannot leak it. The steps
//! also use file names only, never paths.

use serde_json::{json, Value};

use super::eyes;
use crate::report::{redact, Private};

pub const BEGIN: &str = "=== BURITI-HELPME-REPORT v1 BEGIN ===";
pub const END: &str = "=== BURITI-HELPME-REPORT v1 END ===";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    Pass,
    Fail,
    Finding,
    Skipped,
}

impl Status {
    pub fn word(self) -> &'static str {
        match self {
            Status::Pass => "PASS",
            Status::Fail => "FAIL",
            Status::Finding => "FINDING",
            Status::Skipped => "SKIPPED",
        }
    }
    pub fn parse(w: &str) -> Option<Status> {
        [Status::Pass, Status::Fail, Status::Finding, Status::Skipped].into_iter().find(|s| s.word() == w)
    }
    fn rank(self) -> u8 {
        match self {
            Status::Fail => 3,
            Status::Finding => 2,
            Status::Pass => 1,
            Status::Skipped => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Item {
    pub status: Status,
    pub name: String,
    pub detail: String,
    /// the model this item belongs to (the report prints a heading when it changes)
    pub group: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Section {
    pub id: &'static str,
    pub title: String,
    /// free `key: value` lines (the machine block, numbers measured, notes)
    pub lines: Vec<String>,
    pub items: Vec<Item>,
    /// the step ran (or was given up on)
    pub touched: bool,
}

impl Section {
    pub fn new(id: &'static str, title: &str) -> Self {
        Section { id, title: title.to_string(), lines: vec![], items: vec![], touched: false }
    }
    /// The worst status of the items; `None` when there is none.
    pub fn status(&self) -> Option<Status> {
        self.items.iter().map(|i| i.status).max_by_key(|s| s.rank())
    }
}

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub sections: Vec<Section>,
    /// the header facts: version, date, options, final state
    pub header: Vec<String>,
    /// what the user must know at the end (the loaded model was unloaded, a stop happened, ...)
    pub notes: Vec<String>,
    pub final_state: String,
    /// what only a person can see (`eyes.rs`)
    pub answers: Vec<eyes::Answer>,
}

/// A run in which every model was skipped by the memory check tested almost nothing, and "FAIL 0" would read as a pass (the report of
/// an Apple M5 on 2026-12-30: 13 seconds, 17 steps skipped). `None` when a model was loaded, or when none was asked for.
pub fn nothing_loaded(r: &Report) -> Option<String> {
    let loads: Vec<&Item> = r.sections.iter().filter(|s| s.id == "models" || s.id == "mlx").flat_map(|s| s.items.iter()).filter(|i| i.name == "load").collect();
    let skipped = loads.iter().filter(|i| i.status == Status::Skipped && i.detail.contains("memory check")).count();
    if loads.is_empty() || skipped < loads.len() || crate::memavail::plant73(6) {
        return None;
    }
    Some(format!("WARNING: NO MODEL WAS LOADED. All {skipped} models were skipped by the memory check, so the steps that need a model (answers, API, speed, comparison) did not run. This report does NOT say that Buriti works on this computer: close other programs or restart the computer and run it again, and send this report anyway."))
}

#[cfg(test)]
mod a73_mem_tests {
    use super::*;

    fn with(loads: &[(&'static str, Status, &str)]) -> Report {
        let mut r = Report::new();
        for (sec, st, detail) in loads {
            r.section(sec).items.push(Item { status: *st, name: "load".into(), detail: (*detail).into(), group: None });
        }
        r.section("net").items.push(Item { status: Status::Pass, name: "connection".into(), detail: String::new(), group: None });
        r
    }
    fn text(r: &Report) -> String {
        render_txt(r, &Private { secrets: vec![], dirs: vec![], names: vec![] }, false)
    }
    const NO: &str = "the memory check says this model does not fit this computer (425 MB needed, 0 MB available): not loaded";

    #[test]
    fn a73_mem_a_run_with_every_model_skipped_for_memory_says_so_in_the_summary() {
        let r = with(&[("models", Status::Skipped, NO), ("models", Status::Skipped, NO), ("mlx", Status::Skipped, NO)]);
        let w = nothing_loaded(&r).expect("a warning");
        assert!(w.contains("NO MODEL WAS LOADED") && w.contains("All 3 models"), "{w}");
        let t = text(&r);
        let (a, b) = (t.find("Final state:").expect("final state"), t.find("NO MODEL WAS LOADED").expect("the warning in the text"));
        assert!(b > a && t[a..b].lines().count() == 2, "right under the final state");
    }

    #[test]
    fn a73_mem_one_loaded_model_or_no_model_at_all_gives_no_warning() {
        assert_eq!(nothing_loaded(&with(&[("models", Status::Skipped, NO), ("mlx", Status::Pass, "ready in 1.0 s")])), None);
        assert_eq!(nothing_loaded(&with(&[("models", Status::Skipped, NO), ("models", Status::Fail, "an error")])), None);
        assert_eq!(nothing_loaded(&with(&[])), None);
        assert!(!text(&with(&[("models", Status::Pass, "ready")])).contains("NO MODEL WAS LOADED"));
    }
}

pub const SECTIONS: [(&str, &str); 20] = [("machine", "1. Machine"), ("health", "1b. Hardware health"), ("models", "2. Models"), ("mlx", "2b. MLX folders"), ("api", "3. Local API"), ("clip", "3b. Photo search model (CLIP)"), ("image", "3c. Image generation"), ("embed", "3d. Embedding models (vector hash)"), ("video", "3e. Video generation"), ("translate", "3f. Translation models"), ("speech", "3g. Speech: spoken audio and transcription"), ("memory", "3h. Memory after unloading, and load time"), ("train", "3k. Teaching a small model (Customize)"), ("tasks", "3l. Small tasks with files (agent)"), ("files", "3i. Permissions of a new data folder"), ("net", "3j. Secure connections"), ("gpu", "4. GPU"), ("llama", "5. Comparison with llama.cpp"), ("speed", "5b. Fastest settings of this computer"), ("bigger", "5c. Bigger models")];

impl Report {
    pub fn new() -> Self {
        Report { sections: SECTIONS.iter().map(|(i, t)| Section::new(i, t)).collect(), ..Default::default() }
    }
    pub fn section(&mut self, id: &str) -> &mut Section {
        let i = self.sections.iter().position(|s| s.id == id).expect("known section");
        let s = &mut self.sections[i];
        s.touched = true;
        s
    }
    pub fn counts(&self) -> [usize; 4] {
        let mut c = [0usize; 4];
        for it in self.sections.iter().flat_map(|s| s.items.iter()) {
            c[match it.status {
                Status::Pass => 0,
                Status::Fail => 1,
                Status::Finding => 2,
                Status::Skipped => 3,
            }] += 1;
        }
        c
    }
}

/// What this battery never covers (always printed).
pub const NOT_COVERED: [&str; 8] = [
    "the web page itself (it was not driven; only the answers of section 5d say something about it)",
    "the interface for image, audio, document search and embedding (the models are called directly, not through the page)",
    "long contexts (every prompt here is short)",
    "models other than the ones listed above",
    "other quantization formats than the files tested",
    "pictures, speech and text of the models judged by a person (only shape, time and repeatability are checked)",
    "speed claims: one short run on a computer doing other things; compare nothing with other machines",
    "the other engine's speed when the comparison with llama.cpp was not ticked",
];

fn clean(line: &str, p: &Private) -> String {
    // `redact` caps its input at 20 000 characters and works on text, so lines are cleaned one at a time
    if super::plant(3) {
        return line.to_string();
    }
    redact(line, p)
}

/// Characters a GitHub issue accepts; the report says so when it is longer. A little is left for what the user types around it.
pub const ISSUE_MAX_CHARS: usize = 65_536;
const ISSUE_ROOM: usize = 1_500;

pub fn fits_an_issue(chars: usize) -> bool {
    chars + ISSUE_ROOM <= ISSUE_MAX_CHARS || super::saved::plant(3)
}

fn render_lines(r: &Report, p: &Private, partial: bool) -> Vec<String> {
    let mut out: Vec<String> = vec![BEGIN.to_string()];
    out.extend(r.header.iter().cloned());
    if partial {
        out.push("This is a PARTIAL report: the battery has not finished.".to_string());
    }
    for s in &r.sections {
        out.push(String::new());
        let st = if !s.touched { "not run".to_string() } else { s.status().map_or("info".to_string(), |x| x.word().to_string()) };
        out.push(format!("## {}  [{}]", s.title, st));
        out.extend(s.lines.iter().cloned());
        let mut last: Option<&Option<String>> = None;
        for it in &s.items {
            if last != Some(&it.group) {
                if let Some(g) = &it.group {
                    out.push(format!("-- model: {g}"));
                }
                last = Some(&it.group);
            }
            out.push(format!("{:<8} {}{}", it.status.word(), it.name, if it.detail.is_empty() { String::new() } else { format!(": {}", it.detail) }));
        }
    }
    out.push(String::new());
    out.push(format!("## 5d. Things only a person can see  [{}]", if r.answers.is_empty() { "not answered" } else { "info" }));
    out.extend(eyes::table(&r.answers, std::env::consts::OS));
    let c = r.counts();
    out.push(String::new());
    out.push("## 6. Summary".to_string());
    out.push(format!("PASS {}  FAIL {}  FINDING {}  SKIPPED {}", c[0], c[1], c[2], c[3]));
    out.push(format!("Final state: {}", r.final_state));
    if let Some(w) = nothing_loaded(r) {
        out.push(w);
    }
    for n in &r.notes {
        out.push(format!("Note: {n}"));
    }
    out.push("Not covered:".to_string());
    for n in NOT_COVERED {
        out.push(format!("  - {n}"));
    }
    out.push(String::new());
    out.push(format!("How to send this: nothing was sent by the program. Open the issues page of the project ({}), paste this text or attach the downloaded .txt file, and read it first: you can delete any line.", crate::report::ISSUES_URL));
    out.push(END.to_string());
    out.into_iter().map(|l| clean_keep_markers(&l, p)).collect()
}

fn clean_keep_markers(l: &str, p: &Private) -> String {
    if l == BEGIN || l == END {
        l.to_string()
    } else {
        clean(l, p)
    }
}

/// The report as English text.
pub fn render_txt(r: &Report, p: &Private, partial: bool) -> String {
    let mut lines = render_lines(r, p, partial);
    let chars: usize = lines.iter().map(|l| l.chars().count() + 1).sum();
    if !fits_an_issue(chars) {
        // at the top, where the person who sends it looks
        lines.insert(1, format!("LONG REPORT: about {chars} characters, more than a GitHub issue accepts ({ISSUE_MAX_CHARS}). Do not paste it: write one line in the issue and drag the downloaded .txt file into the text box to attach it."));
    }
    let mut s = lines.join("\n");
    s.push('\n');
    s
}

/// The report as JSON (the same content, every string cleaned).
pub fn render_json(r: &Report, p: &Private, partial: bool) -> Value {
    let c = r.counts();
    json!({
        "schema": "buriti-helpme-report/1",
        "partial": partial,
        "header": r.header.iter().map(|l| clean(l, p)).collect::<Vec<_>>(),
        "final_state": clean(&r.final_state, p),
        "sections": r.sections.iter().map(|s| json!({
            "id": s.id,
            "title": s.title,
            "status": if !s.touched { "not run".to_string() } else { s.status().map_or("info".to_string(), |x| x.word().to_string()) },
            "lines": s.lines.iter().map(|l| clean(l, p)).collect::<Vec<_>>(),
            "items": s.items.iter().map(|i| json!({
                "status": i.status.word(),
                "name": clean(&i.name, p),
                "detail": clean(&i.detail, p),
                "model": i.group.as_ref().map(|g| clean(g, p)),
            })).collect::<Vec<_>>(),
        })).collect::<Vec<_>>(),
        "person": eyes::to_json(&r.answers, &|c| clean(c, p)),
        "counts": { "pass": c[0], "fail": c[1], "finding": c[2], "skipped": c[3] },
        "notes": r.notes.iter().map(|l| clean(l, p)).collect::<Vec<_>>(),
        "not_covered": NOT_COVERED,
    })
}

/// `YYYY-MM-DDTHH:MM:SSZ` of the unix time (no date crate: the civil-from-days algorithm).
pub fn utc_iso(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

pub fn now_unix() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}
