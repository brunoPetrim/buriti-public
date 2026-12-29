//! Reads `data.json`, the rows of the catalog. The reading is strict: an unknown field, a missing field or a field written twice is an error, and
//! `problems` finds what the types cannot see (repeated ids, a hash that is not a SHA-256, an address that is not https, parts that do not add up).
//!
//! The text is compiled into the program. Only a development program (`BURITI_NO_EMBED=1`, `embed.rs`) reads it from the repository folder.
//! The hash of the rows (`rows-hash.txt`, written by `node tools/catalog-data.js stamp`) proves that the program and the tools read the same.

use super::{CatalogEntry, MmprojFile, SplitModel, SplitPart, Tried};
use serde::Deserialize;
use std::sync::OnceLock;

pub struct Data {
    pub models: &'static [CatalogEntry],
    pub mmproj: &'static [MmprojFile],
    pub splits: &'static [SplitModel],
    pub native_experimental: &'static [&'static str],
    pub audio_without_language_list: &'static [&'static str],
    pub tried: &'static [Tried],
}

/// The catalog of this program, read once at its first use.
pub fn get() -> &'static Data {
    static DATA: OnceLock<Data> = OnceLock::new();
    DATA.get_or_init(|| parse(crate::embed::embed_text!("src/catalog/data.json")).unwrap_or_else(|e| panic!("{e}")))
}

// ---- the file as it is written (every field is required; `note` explains a row to the developers and goes no further)

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFile {
    models: Vec<RawModel>,
    mmproj: Vec<RawMmproj>,
    splits: Vec<RawSplit>,
    native_experimental: Vec<RawId>,
    audio_without_language_list: Vec<RawId>,
    tried: Vec<RawTried>,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawModel {
    id: String,
    name: String,
    desc: String,
    file: String,
    url: String,
    size: u64,
    sha256: String,
    min_ram_gb: u32,
    native: bool,
    provider: String,
    released: String,
    params: String,
    ctx_k: u32,
    license: String,
    non_commercial: bool,
    langs: String,
    english_best: bool,
    thinking: bool,
    coding: bool,
    embedding: bool,
    translation: bool,
    rerank: bool,
    decision: bool,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMmproj {
    model_id: String,
    url: String,
    size: u64,
    sha256: String,
    audio_languages: Vec<String>,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPart {
    file: String,
    url: String,
    size: u64,
    sha256: String,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSplit {
    model_id: String,
    parts: Vec<RawPart>,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawId {
    id: String,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

/// Real runs only, written by `node tools/agent-trials.js record`. A pair is [right, counted runs].
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTried {
    model_id: String,
    set: u32,
    date: String,
    runs: u32,
    files: [u32; 2],
    sums: [u32; 2],
    sheet: [u32; 2],
    missing: [u32; 2],
    calls: [u32; 2],
    mistake: String,
    #[serde(default, rename = "note")]
    _note: Option<String>,
}

/// The rows live as long as the program (they used to be constants), so their texts are never freed.
fn keep(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}
fn keep_list<T: 'static>(v: Vec<T>) -> &'static [T] {
    Box::leak(v.into_boxed_slice())
}

fn model(r: RawModel) -> CatalogEntry {
    let (thinking, coding) = if plant(1) { (r.coding, r.thinking) } else { (r.thinking, r.coding) };
    CatalogEntry {
        id: keep(r.id),
        name: keep(r.name),
        desc: keep(r.desc),
        file: keep(r.file),
        url: keep(r.url),
        size: r.size,
        sha256: keep(r.sha256),
        min_ram_gb: r.min_ram_gb,
        native: r.native,
        provider: keep(r.provider),
        released: keep(r.released),
        params: keep(r.params),
        ctx_k: r.ctx_k,
        license: keep(r.license),
        non_commercial: r.non_commercial,
        langs: keep(r.langs),
        english_best: r.english_best,
        thinking,
        coding,
        embedding: r.embedding,
        translation: r.translation,
        rerank: r.rerank,
        decision: r.decision,
    }
}

fn mmproj(r: RawMmproj) -> MmprojFile {
    let langs = if plant(3) { Vec::new() } else { r.audio_languages };
    MmprojFile { model_id: keep(r.model_id), url: keep(r.url), size: r.size, sha256: keep(r.sha256), audio_languages: keep_list(langs.into_iter().map(keep).collect()) }
}

fn split(r: RawSplit) -> SplitModel {
    let parts = r.parts.into_iter().map(|p| SplitPart { file: keep(p.file), url: keep(p.url), size: p.size, sha256: keep(p.sha256) }).collect();
    SplitModel { model_id: keep(r.model_id), parts: keep_list(parts) }
}

fn tried(r: RawTried) -> Tried {
    Tried { model_id: keep(r.model_id), set: r.set, date: keep(r.date), runs: r.runs, files: r.files, sums: r.sums, sheet: r.sheet, missing: r.missing, calls: r.calls, mistake: keep(r.mistake) }
}

fn ids(v: Vec<RawId>) -> &'static [&'static str] {
    keep_list(v.into_iter().map(|r| keep(r.id)).collect())
}

fn parse(text: &str) -> Result<Data, String> {
    let mut f: RawFile = serde_json::from_str(text).map_err(|e| format!("src/catalog/data.json: {e}"))?;
    if plant(2) {
        f.models.pop();
    }
    Ok(Data {
        models: keep_list(f.models.into_iter().map(model).collect()),
        mmproj: keep_list(f.mmproj.into_iter().map(mmproj).collect()),
        splits: keep_list(f.splits.into_iter().map(split).collect()),
        native_experimental: ids(f.native_experimental),
        audio_without_language_list: ids(f.audio_without_language_list),
        tried: if plant(10) { &[] } else { keep_list(f.tried.into_iter().map(tried).collect()) },
    })
}

/// What a development program prints when it starts; an error when the catalog on the disk is wrong. (A normal program has no need of it: the
/// tests checked the text it carries.)
#[cfg(any(test, buriti_no_embed))]
pub fn dev_start() -> Result<String, String> {
    let root = crate::embed::repo_root().display();
    let d = parse(crate::embed::repo_text("src/catalog/data.json"))?;
    let p = problems(&d);
    if !p.is_empty() {
        return Err(format!("src/catalog/data.json is wrong:\n  {}", p.join("\n  ")));
    }
    Ok(format!("[dev] BURITI_NO_EMBED build: the page and the model catalog are read from {root}, not from the program; for development only"))
}

/// What is wrong with the rows, beyond their types.
#[cfg(any(test, buriti_no_embed))]
fn problems(d: &Data) -> Vec<String> {
    use std::collections::{HashMap, HashSet};
    fn twice<'a>(what: &str, ids: impl Iterator<Item = &'a str>, out: &mut Vec<String>) {
        let mut seen = HashSet::new();
        for id in ids {
            if !seen.insert(id) && !plant(4) {
                out.push(format!("{what} {id} appears twice"));
            }
        }
    }
    fn file(at: &str, url: &str, size: u64, sha256: &str, out: &mut Vec<String>) {
        if !(sha256.len() == 64 && sha256.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))) && !plant(5) {
            out.push(format!("{at}: sha256 is not 64 lower-case hex digits"));
        }
        if !url.starts_with("https://") && !plant(6) {
            out.push(format!("{at}: the url is not https"));
        }
        if size == 0 {
            out.push(format!("{at}: no size"));
        }
    }
    let plain = |name: &str| !name.is_empty() && !name.contains(['/', '\\']);
    let mut out = Vec::new();
    let by_id: HashMap<&str, &CatalogEntry> = d.models.iter().map(|m| (m.id, m)).collect();
    twice("the id", d.models.iter().map(|m| m.id), &mut out);
    twice("the file", d.models.iter().map(|m| m.file), &mut out);
    for m in d.models {
        file(m.id, m.url, m.size, m.sha256, &mut out);
        if m.id.is_empty() || m.name.is_empty() || m.desc.is_empty() || !plain(m.file) {
            out.push(format!("{}: an empty id, name or text, or a file that is not a plain name", m.id));
        }
    }
    let lists: [(&str, Vec<&str>); 5] = [
        ("mmproj", d.mmproj.iter().map(|m| m.model_id).collect()),
        ("splits", d.splits.iter().map(|s| s.model_id).collect()),
        ("native_experimental", d.native_experimental.to_vec()),
        ("audio_without_language_list", d.audio_without_language_list.to_vec()),
        ("tried", d.tried.iter().map(|t| t.model_id).collect()),
    ];
    for (what, ids) in &lists {
        twice(what, ids.iter().copied(), &mut out);
        for id in ids {
            if !by_id.contains_key(id) {
                out.push(format!("{what}: {id} is not a model of the catalog"));
            }
        }
    }
    for t in d.tried {
        let day = t.date.len() == 10 && t.date.bytes().enumerate().all(|(i, c)| if i == 4 || i == 7 { c == b'-' } else { c.is_ascii_digit() });
        let pairs = [t.files, t.sums, t.sheet, t.missing, t.calls];
        let numbers = t.set > 0 && t.runs > 0 && pairs.iter().all(|p| p[0] <= p[1]) && pairs.iter().any(|p| p[1] > 0);
        if !(day && numbers) && !plant(9) {
            out.push(format!("tried {}: the date or the numbers are wrong", t.model_id));
        }
        if !t.mistake.is_empty() && !crate::agent::trial::MISTAKES.contains(&t.mistake) {
            out.push(format!("tried {}: unknown mistake {}", t.model_id, t.mistake));
        }
    }
    for m in d.mmproj {
        file(&format!("mmproj {}", m.model_id), m.url, m.size, m.sha256, &mut out);
    }
    for s in d.splits {
        for (i, p) in s.parts.iter().enumerate() {
            let at = format!("{} part {}", s.model_id, i + 1);
            file(&at, p.url, p.size, p.sha256, &mut out);
            if !plain(p.file) {
                out.push(format!("{at}: not a plain file name"));
            }
        }
        let (Some(m), Some(first)) = (by_id.get(s.model_id), s.parts.first()) else {
            out.push(format!("{}: no parts, or no row", s.model_id));
            continue;
        };
        if s.parts.len() < 2 {
            out.push(format!("{}: a split model has at least two parts", s.model_id));
        }
        if (first.file, first.url, first.sha256) != (m.file, m.url, m.sha256) {
            out.push(format!("{}: the first part is not the file of the row", s.model_id));
        }
        if s.parts.iter().map(|p| p.size).sum::<u64>() != m.size && !plant(7) {
            out.push(format!("{}: the parts do not add up to the size of the row", s.model_id));
        }
    }
    out
}

/// Test hook `BURITI_PLANT_A69_P5`: 1 = thinking and coding swapped, 2 = the last model is lost, 3 = the languages of the audio encoders are lost,
/// 4 = repeated ids pass, 5 = any hash passes, 6 = any address passes, 7 = the sizes of the parts are not added up (8 is in `embed.rs`),
/// 9 = wrong numbers of a tried model pass, 10 = the tried models are lost.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A69_P5").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
#[path = "data_tests.rs"]
mod tests;
