//! The split of a mixture of experts by expert, at the load (ROADMAP item 153, round a72): is it asked for, is there a card, which experts go there, how many picks of a
//! layer it takes, and the counts that the next load uses. The engine part is `expert_card.rs`.
//!
//! Everything is environment only in this version, never from the web page:
//! - `BURITI_EXPERT_SPLIT=1` asks for it. Without it nothing here runs and no session carries a card.
//! - `BURITI_EXPERT_SPLIT_MB=<n>`: at most that much video memory for the experts. Needed when the free memory of the card is not known.
//! - `BURITI_EXPERT_SPLIT_MOST=<n>`: the most picks of a layer for the card, instead of the short timing at the load.
//! - `BURITI_EXPERT_SPLIT_STRICT=1`: see `expert_card::end_of_answer`.
//!
//! The experts that answers use most are remembered per model file in `<data>/expert-use/<hash>.json`: numbers only, no text. They are read when a model loads and
//! never move an expert of a loaded model.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use super::expert_load::{Layer, Load};
use super::expert_split::{self, choose, Placement};
use super::model::expert_card::{self, Card};
use super::model::Model;

/// Tokens of answers after which the counts are written again.
const SAVE_EVERY: u64 = 64;
/// Tokens per layer above which the old counts are halved, so that a new habit can still win.
const FORGET_ABOVE: u64 = 100_000;
const MIB: u64 = 1 << 20;

/// What a loaded model keeps: the card and where its counts go.
pub(super) struct Split {
    pub card: Arc<Card>,
    uses: Option<Uses>,
}

struct Uses {
    file: PathBuf,
    /// the counts read at the load; the ones of this load are added to them, never twice
    before: Load,
    /// tokens of this load already in the file
    saved: Mutex<u64>,
}

impl Split {
    /// The card for a request that starts now: `None` when it failed earlier.
    pub(super) fn for_request(&self) -> Option<Arc<Card>> {
        self.card.on().then(|| self.card.clone())
    }

    /// Writes the counts when enough tokens were added. A failure only costs the counts.
    pub(super) fn after_answer(&self) {
        let Some(u) = &self.uses else { return };
        let now = self.card.load();
        let tokens = tokens_of(&now);
        let mut saved = u.saved.lock().unwrap_or_else(|e| e.into_inner());
        if tokens < *saved + SAVE_EVERY {
            return;
        }
        *saved = tokens;
        self.log_served();
        if let Some(part) = self.card.judge() {
            eprintln!("[native] experts on the card: the layers that used it took {:.0}% of the time of the processor alone", 100.0 * part);
        }
        if let Err(e) = write_uses(&u.file, &add(&u.before, &now)) {
            eprintln!("[native] experts on the card: their use was not saved: {e}");
        }
    }

    fn log_served(&self) {
        let (hits, all) = self.card.served().iter().fold((0u64, 0u64), |a, l| (a.0 + l.0, a.1 + l.1));
        if all > 0 {
            eprintln!("[native] experts on the card: {:.0}% of the picks since the load{}", 100.0 * hits as f64 / all as f64, if self.card.on() { "" } else { " (now switched off)" });
        }
    }
}

fn tokens_of(l: &Load) -> u64 {
    l.layers.iter().map(|l| l.tokens).max().unwrap_or(0)
}

fn add(a: &Load, b: &Load) -> Load {
    let mut out = b.clone();
    for (o, x) in out.layers.iter_mut().zip(&a.layers) {
        o.tokens += x.tokens;
        o.experts.iter_mut().zip(&x.experts).for_each(|(n, m)| *n += m);
    }
    out
}

/// `<dir>/<hash of the name, size and date of the model file>.json`.
fn uses_file(dir: &Path, identity: &str) -> PathBuf {
    use sha2::{Digest, Sha256};
    let name: String = Sha256::digest(identity.as_bytes())[..12].iter().map(|b| format!("{b:02x}")).collect();
    dir.join(format!("{name}.json"))
}

/// The counts of an earlier load, or nothing when there is no file, it cannot be read or it belongs to a model of another shape.
fn read_uses(file: &Path, n_layer: usize, n_expert: usize) -> Load {
    let read = || -> Option<Load> {
        if std::fs::metadata(file).ok()?.len() > 4 * MIB {
            return None;
        }
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(file).ok()?).ok()?;
        let nums = |v: &serde_json::Value| v.as_array()?.iter().map(|n| n.as_u64().map(|n| n.min(1 << 40))).collect::<Option<Vec<u64>>>();
        let tokens = nums(&v["tokens"])?;
        let experts = v["experts"].as_array()?.iter().map(nums).collect::<Option<Vec<_>>>()?;
        let fits = tokens.len() == n_layer && experts.len() == n_layer && experts.iter().all(|e| e.len() == n_expert);
        if !fits && !expert_card::plant(10) {
            return None;
        }
        let mut l = Load { layers: tokens.into_iter().zip(experts).map(|(tokens, experts)| Layer { tokens, experts }).collect() };
        while tokens_of(&l) > FORGET_ABOVE {
            l.layers.iter_mut().for_each(|l| {
                l.tokens /= 2;
                l.experts.iter_mut().for_each(|n| *n /= 2);
            });
        }
        Some(l)
    };
    read().unwrap_or_default()
}

fn write_uses(file: &Path, l: &Load) -> Result<(), String> {
    let v = serde_json::json!({
        "experts": l.layers.iter().map(|l| l.experts.clone()).collect::<Vec<_>>(),
        "tokens": l.layers.iter().map(|l| l.tokens).collect::<Vec<_>>(),
    });
    let dir = file.parent().ok_or("no folder")?;
    crate::fsafe::ensure_private_dir(dir).and_then(|_| crate::fsafe::write_atomic_private(file, v.to_string().as_bytes())).map_err(|e| e.to_string())
}

/// Bytes the experts may take. `free` and `total`: MiB of the card when they are known; `asked`: `BURITI_EXPERT_SPLIT_MB`. A part of the free memory is left
/// alone (15% of the card, at least 512 MiB) for the screen, the driver and the other programs, also when more was asked for. `None` = nobody knows how much is free.
fn limit(free: Option<u64>, total: Option<u64>, asked: Option<u64>) -> Option<u64> {
    let room = free.map(|f| f.saturating_sub((total.unwrap_or(f) * 15 / 100).max(512)));
    let mb = match (room, asked) {
        (Some(r), Some(a)) => r.min(a),
        (Some(r), None) => r,
        (None, a) => a?,
    };
    Some(mb.saturating_mul(MIB))
}

/// The places: the experts used most, then the fixed order in the room that is left.
fn places(uses: &Load, n_expert: usize, bytes: &[u64], limit: u64) -> Placement {
    expert_card::fill(choose(uses, bytes, limit, None), n_expert, bytes, limit)
}

fn number(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok())
}

/// What the load knows and the split needs.
pub(super) struct Ask<'a> {
    pub model: &'a Model,
    pub mode: &'a str,
    pub device: &'a str,
    pub plan: Option<&'a super::GpuPlan>,
    pub pool: &'a rayon::ThreadPool,
    /// `None` = the counts are not kept
    pub identity: Option<&'a str>,
    /// the folder of the counts
    pub dir: PathBuf,
    /// something else of this load that the split does not go with
    pub busy: Option<&'static str>,
}

/// Puts experts of the model on the card when it is asked for and possible. Every refusal is one line in the log and leaves the model as it is.
pub(super) fn open(ask: Ask) -> Option<Split> {
    if !expert_split::enabled() {
        return None;
    }
    match try_open(&ask) {
        Ok(s) => Some(s),
        Err(why) => {
            eprintln!("[native] experts on the card: not used: {why}");
            None
        }
    }
}

#[cfg(not(feature = "gpu"))]
fn try_open(_ask: &Ask) -> Result<Split, String> {
    Err("this build has no GPU support".into())
}

#[cfg(feature = "gpu")]
fn try_open(ask: &Ask) -> Result<Split, String> {
    use crate::gpu::select::{select_adapter, AdapterSelector};
    let m = ask.model;
    m.expert_split_support()?;
    if let Some(b) = ask.busy {
        return Err(format!("it does not go together with {b}"));
    }
    let plan = ask.plan.ok_or("the processor was chosen in the settings")?;
    let index = select_adapter(&plan.adapters, &AdapterSelector::parse(ask.device))?;
    let a = &plan.adapters[index];
    if a.software {
        return Err("only a software renderer was found".into());
    }
    // the rule of the automatic mode for whole models (`gpu::choose`): an integrated adapter shares the memory and the heat of the processor
    if a.device_type != "discrete" && ask.mode != "gpu" {
        return Err(format!("{} is not a separate card (choose GPU in the settings to try it)", a.name));
    }
    let rt = tokio::runtime::Handle::current();
    let (free, total) = rt.block_on(crate::gpu::free_memory(&a.name)).map_or((None, None), |(f, t)| (Some(f), Some(t)));
    let limit = limit(free, total, number("BURITI_EXPERT_SPLIT_MB")).ok_or("the free memory of the card is not known (set BURITI_EXPERT_SPLIT_MB)")?;
    let (n_layer, n_expert) = (m.cfg.n_layer, m.cfg.n_expert);
    let file = ask.identity.map(|id| uses_file(&ask.dir, id));
    let before = file.as_ref().map(|f| read_uses(f, n_layer, n_expert)).unwrap_or_default();
    let place = places(&before, n_expert, &m.expert_bytes(), limit);
    let n: usize = place.layers.iter().map(Vec::len).sum();
    if n == 0 {
        return Err(format!("no expert fits in {} MiB", limit / MIB));
    }
    // a driver that crashes when a device opens kills only this child (D64), as in `pick_backend`
    rt.block_on(crate::gpu::probe_isolated(&index.to_string(), std::time::Duration::from_secs(45)))?;
    // the same key as `pick_backend`: one device per process
    let dev = crate::gpu::device::GpuDevice::shared(&AdapterSelector::Index(index))?;
    let t = std::time::Instant::now();
    let side = crate::gpu::expert::CardExperts::new(dev, &m.expert_sources(&place), m.cfg.n_expert_used)?;
    let mib = side.bytes / MIB;
    ask.pool.install(|| m.expert_check(&side, &place))?;
    // always timed: the judge of the answers needs the time of the processor, also when the share is fixed by hand
    let timed = ask.pool.install(|| m.expert_times(&side, &place))?;
    eprintln!("[native] experts on the card: one expert takes {:.3} ms on the processor and {:.3} ms on the card, the trip {:.3} ms", timed.one.cpu, timed.one.card, timed.trip);
    let most = number("BURITI_EXPERT_SPLIT_MOST").map_or(timed.most, |n| n as usize);
    if most == 0 {
        return Err("the card would not make the answers faster on this computer".into());
    }
    let how = if tokens_of(&before) > 0 { format!("{:.0}% of the picks of earlier answers", 100.0 * place.hit_share(&before)) } else { "no counts of earlier answers yet, in a fixed order".to_string() };
    eprintln!("[native] experts on the card: {}, {n} of {} experts, {mib} MiB, at most {most} of {} per layer and token ({how}), ready in {:.1}s", a.name, n_layer * n_expert, m.cfg.n_expert_used, t.elapsed().as_secs_f32());
    let card = Arc::new(Card::new(place, most, n_layer, n_expert, Box::new(side)).timed(timed.one.cpu));
    Ok(Split { card, uses: file.map(|file| Uses { file, before, saved: Mutex::new(0) }) })
}

#[cfg(test)]
#[path = "expert_start_tests.rs"]
mod tests;
