//! "The computer stopped last time": reads the ring of the flight recorder when the program starts, finds a run that ended without its end
//! mark while a model worked, and says which of the two it was: the system has started again since (the computer was turned off, restarted
//! or lost power), or it has not (only Buriti was closed or killed). Which of the first group it was, only the system's own record can say.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

use serde_json::{json, Map, Value};

use super::{
    plant,
    recorder::{files, id_only, STAGES},
};

const KEEP: usize = 5;
/// Two answers of "when did the system start" for the same start differ a little (the clock is corrected while the system runs).
const SLACK: u64 = 90;

/// The start of the system the program runs on now.
#[derive(Clone, Debug, Default)]
pub struct Boot {
    pub at: u64,
    pub id: String,
}

/// One run of the program, as the ring tells it.
#[derive(Clone, Debug, Default)]
pub struct Run {
    pub session: String,
    pub pid: u32,
    pub boot: Boot,
    pub app: String,
    pub ended: bool,
    /// the time of the last line
    pub last: u64,
    /// work in progress at the last line
    pub active: BTreeMap<u64, Value>,
    /// the first and the last reading since the work in progress began
    pub first: Option<Value>,
    pub read: Option<Value>,
    pub readings: u64,
}

/// The runs of the ring, oldest first. A line that cannot be read is skipped: after a stop of the computer the end of a file may be cut or
/// filled with zero bytes.
pub fn runs(texts: &[Vec<u8>]) -> Vec<Run> {
    let mut v: Vec<Run> = vec![];
    for bytes in texts {
        for line in bytes.split(|b| *b == b'\n' || *b == 0) {
            let Ok(j) = serde_json::from_slice::<Value>(line) else { continue };
            let at = j["at"].as_u64().unwrap_or(0);
            if j["t"] == "head" {
                let session = j["session"].as_str().unwrap_or("").to_string();
                if v.last().is_none_or(|r| r.session != session) {
                    v.push(Run { session, pid: j["pid"].as_u64().unwrap_or(0) as u32, boot: Boot { at: j["boot"].as_u64().unwrap_or(0), id: j["boot_id"].as_str().unwrap_or("").to_string() }, app: j["app"].as_str().unwrap_or("").chars().take(20).collect(), ..Default::default() });
                }
            }
            let Some(r) = v.last_mut() else { continue };
            r.last = r.last.max(at);
            let id = j["id"].as_u64().unwrap_or(0);
            match j["t"].as_str() {
                Some("work") => {
                    if r.active.is_empty() {
                        (r.first, r.read, r.readings) = (None, None, 0);
                    }
                    r.ended = false;
                    r.active.entry(id).or_insert_with(|| j.clone());
                }
                Some("stage") => {
                    if let Some(w) = r.active.get_mut(&id) {
                        w["stage"] = j["stage"].clone();
                    }
                }
                Some("done") => {
                    r.active.remove(&id);
                }
                Some("read") if j["v"].is_object() => {
                    r.first.get_or_insert_with(|| j["v"].clone());
                    r.read = Some(j["v"].clone());
                    r.readings += 1;
                }
                Some("end") => {
                    // switched off in the middle of a work: that work has no line of its end, and is not one that was cut
                    r.active.clear();
                    r.ended = true;
                }
                _ => {}
            }
        }
    }
    v
}

/// `"restarted"`: the system has started again since that run. `"killed"`: it has not.
pub fn kind(then: &Boot, now: &Boot) -> &'static str {
    let again = if !then.id.is_empty() && !now.id.is_empty() {
        then.id != now.id
    } else {
        now.at > then.at + SLACK
    };
    if again != plant(5) {
        "restarted"
    } else {
        "killed"
    }
}

/// The page and the report get only known words, numbers and ids, even if somebody edited the file.
fn clean(r: &Run, kind: &'static str) -> Value {
    let work: Vec<Value> = r
        .active
        .values()
        .take(8)
        .map(|w| {
            json!({
                "stage": STAGES.iter().find(|s| w["stage"] == **s).copied().unwrap_or("prompt"),
                "engine": (["own", "llama.cpp"].iter().find(|s| w["engine"] == **s).copied().unwrap_or("other")),
                "model": id_only(w["model"].as_str().unwrap_or("")),
                "mb": w["mb"].as_u64().unwrap_or(0),
                "threads": w["threads"].as_u64().unwrap_or(0),
                "gpu": w["gpu"] == true,
                "secs": r.last.saturating_sub(w["at"].as_u64().unwrap_or(r.last)),
            })
        })
        .collect();
    json!({ "id": id_only(&r.session), "kind": kind, "at": r.last, "app": r.app, "work": work, "first": known(&r.first), "read": known(&r.read), "readings": r.readings, "dismissed": false })
}

fn known(v: &Option<Value>) -> Value {
    let mut m = Map::new();
    for k in super::reading::KEYS {
        match v.as_ref().map(|v| &v[k]) {
            Some(x) if x.is_number() || x.is_boolean() => drop(m.insert(k.to_string(), x.clone())),
            Some(x) if x.is_string() => drop(m.insert(k.to_string(), json!(id_only(x.as_str().unwrap_or(""))))),
            _ => {}
        }
    }
    Value::Object(m)
}

/// The runs of the ring that stopped in the middle of a work and are not in `seen`.
pub fn find(runs: &[Run], now: &Boot, alive: &dyn Fn(u32) -> bool, seen: &[String]) -> Vec<Value> {
    runs.iter()
        .filter(|r| !r.ended && !r.active.is_empty() && !seen.contains(&r.session))
        .filter_map(|r| {
            let k = kind(&r.boot, now);
            // another copy of the program with the same data folder is at work: the number of a process means something only in the same start
            (k == "restarted" || !alive(r.pid)).then(|| clean(r, k))
        })
        .collect()
}

pub struct Store {
    path: PathBuf,
    /// newest last
    list: Vec<Value>,
    seen: Vec<String>,
}

impl Store {
    pub fn open(dir: &Path) -> Store {
        let path = dir.join("incidents.json");
        let j: Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let list = j["list"].as_array().cloned().unwrap_or_default();
        let seen = j["seen"].as_array().map(|a| a.iter().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default();
        Store { path, list, seen }
    }

    /// Looks at the ring once, when the program starts. True = something new was found.
    pub fn look(&mut self, dir: &Path, now: &Boot, alive: &dyn Fn(u32) -> bool) -> bool {
        let texts: Vec<Vec<u8>> = files(dir).into_iter().filter_map(|(_, p)| std::fs::read(p).ok()).collect();
        let new = find(&runs(&texts), now, alive, &self.seen);
        if new.is_empty() {
            return false;
        }
        for i in new {
            self.seen.push(i["id"].as_str().unwrap_or("").to_string());
            self.list.push(i);
        }
        self.list.drain(..self.list.len().saturating_sub(KEEP));
        self.seen.drain(..self.seen.len().saturating_sub(4 * KEEP));
        self.save();
        true
    }

    fn save(&self) {
        let j = json!({ "list": self.list, "seen": self.seen });
        let _ = crate::fsafe::write_atomic_private(&self.path, j.to_string().as_bytes());
    }

    /// The newest one, dismissed or not.
    pub fn last(&self) -> Option<&Value> {
        self.list.last()
    }

    /// The one the card shows.
    pub fn open_one(&self) -> Option<&Value> {
        self.last().filter(|i| i["dismissed"] != true)
    }

    pub fn dismiss(&mut self) {
        if plant(6) {
            return;
        }
        for i in &mut self.list {
            i["dismissed"] = json!(true);
        }
        self.save();
    }
}

/// Did the system itself record an unexpected stop for this one? A start of the system after the last line, the first one after it.
/// `None` = the system does not say.
pub fn confirmed(i: &Value, log: Option<&super::events::Log>) -> Option<bool> {
    let log = log?;
    if i["kind"] != "restarted" || log.shutdowns.num().is_none() || (log.times.is_empty() && log.shutdowns.num() != Some(0.0)) {
        return None;
    }
    let at = i["at"].as_u64()?;
    Some(log.times.iter().any(|t| *t >= at && *t <= at + 86_400))
}

/// The lines of the report about one incident. English, no name, no path.
pub fn words(i: &Value, sure: Option<bool>) -> Vec<String> {
    let mut v = vec![match i["kind"].as_str() {
        Some("restarted") => "The record stops while a model was working, and the computer has started again since then.".to_string(),
        _ => "The record stops while a model was working, and the computer did not restart: only Buriti ended.".to_string(),
    }];
    if let Some(s) = sure {
        v.push(if s { "The system recorded an unexpected stop at that time." } else { "The system did not record an unexpected stop at that time." }.to_string());
    }
    v.push(format!("Last line: {} (UTC), Buriti {}, {} reading(s)", crate::helpme::report::utc_iso(i["at"].as_u64().unwrap_or(0)), i["app"].as_str().unwrap_or("?"), i["readings"]));
    for w in i["work"].as_array().into_iter().flatten() {
        let model = w["model"].as_str().filter(|m| !m.is_empty()).unwrap_or("a model that is not in the catalogue");
        let threads = match w["threads"].as_u64() {
            Some(0) | None => "all threads".to_string(),
            Some(n) => format!("{n} threads"),
        };
        v.push(format!("Running: {} for {} s, {model} ({} MB), engine {}, {threads}, graphics card allowed: {}", w["stage"].as_str().unwrap_or("?"), w["secs"], w["mb"], w["engine"].as_str().unwrap_or("?"), if w["gpu"] == true { "yes" } else { "no" }));
    }
    for (name, key) in [("First reading", "first"), ("Last reading", "read")] {
        let facts: Vec<String> = i[key].as_object().into_iter().flatten().map(|(k, x)| format!("{k}={}", x.as_str().map_or(x.to_string(), str::to_string))).collect();
        if !facts.is_empty() {
            v.push(format!("{name}: {}", facts.join(", ")));
        }
    }
    v
}
