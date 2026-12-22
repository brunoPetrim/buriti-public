//! The recorded goldens of the video step of the battery (`tools/fixtures/models/video-goldens.json`), embedded like the token goldens.
//!
//! A video golden is the fingerprint (SHA-256, first 16 hex characters) of every pixel of the tiny clip a model makes with the fixed
//! request of `steps::video` (size, frames, steps, seed, guidance). The table is EMPTY today: the engine has never run on real weights, so
//! nothing can be recorded. The table is data, so a recorded entry is added to the JSON file with no code change. A mismatch is a FINDING,
//! never a failure (float summation order can differ between CPUs). An entry applies only when the model id, the SHA-256 of `dit.gguf`
//! and every number of the request match: a golden of other weights or of another request is never compared.

use std::sync::OnceLock;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::videogen::catalog::VidEntry;

const RAW: &str = include_str!("../../tools/fixtures/models/video-goldens.json");

/// Test-only, `BURITI_PLANT_A37_VIDGOLD=<n>`: 1 = a golden of other weights is compared, 2 = a mismatch is reported as the same,
/// 3 = a golden of another request (steps, seed, size) is compared. Never true outside tests.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A37_VIDGOLD").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// The request a tiny clip is made with.
#[derive(Clone, Debug, PartialEq)]
pub struct Params {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    pub steps: u32,
    pub seed: u64,
    pub guidance: f32,
}

#[derive(Clone, Debug)]
pub struct VGolden {
    pub id: String,
    pub dit_sha256: String,
    pub params: Params,
    pub fingerprint: String,
    pub platform: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// no golden for this model and request: the output is not compared
    NoComparison,
    Same,
    Differs { expected: String },
}

/// Parses a table text. Err = the text is not a valid table (the embedded one is checked by a test).
pub fn parse(raw: &str) -> Result<Vec<VGolden>, String> {
    let v: Value = serde_json::from_str(raw).map_err(|e| format!("video goldens: {e}"))?;
    let entries = v["entries"].as_array().ok_or("video goldens: no entries array")?;
    let mut out = vec![];
    for (i, e) in entries.iter().enumerate() {
        let s = |k: &str| e[k].as_str().filter(|x| !x.is_empty()).map(str::to_string).ok_or(format!("video goldens: entry {i} has no {k}"));
        let n = |k: &str| e[k].as_u64().ok_or(format!("video goldens: entry {i} has no number {k}"));
        out.push(VGolden {
            id: s("id")?,
            dit_sha256: s("dit_sha256")?,
            params: Params { width: n("width")? as u32, height: n("height")? as u32, frames: n("frames")? as u32, steps: n("steps")? as u32, seed: n("seed")?, guidance: e["guidance"].as_f64().ok_or(format!("video goldens: entry {i} has no guidance"))? as f32 },
            fingerprint: s("fingerprint")?,
            platform: e["platform"].as_str().unwrap_or("").to_string(),
        });
    }
    Ok(out)
}

pub fn table() -> &'static [VGolden] {
    static T: OnceLock<Vec<VGolden>> = OnceLock::new();
    T.get_or_init(|| parse(RAW).unwrap_or_default())
}

/// The SHA-256 of the DiT file of an entry (the identity of its weights); empty when the entry has no such file.
pub fn dit_sha(e: &VidEntry) -> &'static str {
    e.files.iter().find(|f| f.name == "dit.gguf").map_or("", |f| f.sha256)
}

pub fn find_in<'a>(table: &'a [VGolden], e: &VidEntry, p: &Params) -> Option<&'a VGolden> {
    table.iter().find(|g| g.id == e.id && (plant(1) || (!dit_sha(e).is_empty() && g.dit_sha256 == dit_sha(e))) && (plant(3) || g.params == *p))
}

pub fn find(e: &VidEntry, p: &Params) -> Option<&'static VGolden> {
    find_in(table(), e, p)
}

/// The fingerprint of a clip: SHA-256 over every frame in order (the first 16 hex characters).
pub fn fingerprint(frames: &[Vec<u8>]) -> String {
    let mut h = Sha256::new();
    for f in frames {
        h.update(f);
    }
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

pub fn compare(g: Option<&VGolden>, fp: &str) -> Verdict {
    match g {
        None => Verdict::NoComparison,
        Some(g) if g.fingerprint == fp || plant(2) => Verdict::Same,
        Some(g) => Verdict::Differs { expected: g.fingerprint.clone() },
    }
}
