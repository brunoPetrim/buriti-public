//! Memory plan for running ONE model on several machines by a pipeline split (ROADMAP item 78; a pure function, like `residency`).
//!
//! The model is cut BETWEEN layers: device 0 (the one that holds the chat) takes layers `[0, a1)` and the embedding, the next one
//! `[a1, a2)`, and so on; the last stage also holds the output head. Only the hidden vector of each token crosses a link.
//! It touches no network and no engine: the caller measures the speed of each device (tokens per second of the FULL model on it) and
//! the links (round trip and throughput, the link test of item 75) and passes them in.
//!
//! Arithmetic (every number is checked by a test):
//! - memory of a stage `[a, b)` = weights of its layers + embedding if `a == 0` + head if `b == L` + `kv_bytes_per_token * ctx` of its
//!   layers + the fixed state of its layers (conv / recurrent state of hybrid layers, which have NO KV) + overhead
//!   (`fit::OWN_BASE_MB` + two f32 hidden batches of 512 tokens, `2 * n_embd * 4 * 512` bytes);
//! - usable memory of a device = the smaller of (total minus `fit::system_margin_mb`) and (free now minus 512 MiB), as `fit::usable_ram_mb`;
//! - compute time of a stage per token = `bytes_computed / bytes_of_all_layers_and_head * 1000 / tokens_per_s` ms (the embedding is a
//!   lookup, it is not computed; the head is a matrix product, it is);
//! - hop time per token = `rtt_ms + 2 * n_embd * 4 * 8 / (Mbit/s * 1e6) * 1000` ms: the hidden vector (`n_embd` f32) goes one way and comes
//!   back the other way, both directions summed (conservative: a real chain may send less back). When a device between two chosen ones is
//!   left out, the hop uses the round trips of the links crossed ADDED and the smallest throughput (pessimistic);
//! - decoding one token goes through every stage in turn, so ONE conversation gets `1000 / (sum of compute times + sum of hop times)`
//!   tokens per second. That is never faster than the slowest machine alone: the split exists so that a model FITS, not to speed it up.
//!   `pipelined_tps = 1000 / (slowest stage + its incoming hop)` is the ceiling when several requests keep the stages busy (not the
//!   number to promise);
//! - prefill: a batch of 512 tokens crosses a hop in `rtt + 512 * n_embd * 32 bits / throughput`, so the link allows
//!   `512 / that` tokens per second; the compute side is only known when every device gives `prefill_tokens_per_s`.
//!
//! The search: devices are used in the order given (device 0 = the chat holder, then the chain), only as many as NEEDED (fewest devices
//! first: every extra machine adds a hop and a way to fail); inside one size every subset that contains the holder is tried and, for each,
//! a dynamic programme over the layer boundaries gives the cut that minimises the slowest stage (incoming hop included), then the total
//! time. Ties: the lowest device indices, then the smallest first cut. Exact for up to 4 devices and deterministic (no randomness).
//! Messages are English and plain: when this reaches the screen (item 79) each needs an `err_*` key and a `SERVER_MSGS` pattern.
#![allow(dead_code)]

const MIB: f64 = 1_048_576.0;
pub const MAX_DEVICES: usize = 4;
/// Tokens of a prefill batch used for the link bound and the activation buffers.
const PREFILL_BATCH: f64 = 512.0;
/// Room left over the free RAM, as in `fit::usable_ram_mb`.
const FREE_ROOM_MB: f64 = 512.0;
/// A split slower than this many tokens per second is refused (one token every two seconds).
pub const MIN_USEFUL_TPS: f64 = 0.5;

fn planted(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A22_PIPEPLAN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[derive(Clone, Debug)]
pub struct LayerCost {
    pub weight_bytes: u64,
    /// KV bytes per token of this layer (0 for a layer without attention)
    pub kv_bytes_per_token: u64,
    /// fixed state bytes of this layer, independent of the context (conv / recurrent state of hybrid layers; 0 otherwise)
    pub state_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct ModelCost {
    pub layers: Vec<LayerCost>,
    /// token embedding, kept only by the first stage (if the file ties it to the head, pass the head separately: the last stage needs its own copy)
    pub embed_bytes: u64,
    /// output norm + head, kept only by the last stage
    pub head_bytes: u64,
    pub n_embd: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub rtt_ms: f64,
    pub mbit: f64,
}

#[derive(Clone, Debug)]
pub struct Device {
    pub name: String,
    pub ram_total_mb: Option<u64>,
    pub ram_free_mb: u64,
    /// measured tokens per second of the FULL model on this device (or a relative number, the same scale for all)
    pub tokens_per_s: f64,
    /// same for prefill (optional)
    pub prefill_tokens_per_s: Option<f64>,
    /// link to the NEXT device of the list (None for the last one)
    pub link_to_next: Option<Link>,
    /// the device that holds the chat: it must be the first of the list
    pub holds_chat: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    InvalidInput,
    /// the model does not fit even using every device
    NoFit,
    /// the weights fit but not the wanted context
    Context,
    LinkTooSlow,
    TooSlow,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StagePlan {
    /// index in the list given
    pub device: usize,
    pub name: String,
    pub layer_start: usize,
    /// exclusive
    pub layer_end: usize,
    pub has_embedding: bool,
    pub has_head: bool,
    pub weights_mb: f64,
    pub kv_mb: f64,
    pub state_mb: f64,
    pub overhead_mb: f64,
    pub memory_mb: f64,
    pub usable_mb: f64,
    pub compute_ms_per_token: f64,
    /// time of the hop that feeds this stage (0 for the first)
    pub hop_in_ms: f64,
    /// the link used for that hop (composed when a device was left out between)
    pub link_in: Option<Link>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct PipePlan {
    pub stages: Vec<StagePlan>,
    pub left_out: Vec<usize>,
    pub ctx: u32,
    /// one conversation
    pub decode_tps: f64,
    /// ceiling with the stages kept busy by several requests
    pub pipelined_tps: f64,
    /// what the slowest hop allows for prefill (None with one stage)
    pub prefill_link_tps: Option<f64>,
    /// link and compute together, only when every used device gave a prefill speed
    pub prefill_tps: Option<f64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Plan(PipePlan),
    Refuse { why: Refusal, message: String, max_ctx: Option<u32> },
}

fn refuse(why: Refusal, message: String) -> Outcome {
    Outcome::Refuse { why, message, max_ctx: None }
}

// ---------------------------------------------------------------------------------------------------------------------------

struct Prep<'a> {
    m: &'a ModelCost,
    devs: &'a [Device],
    l: usize,
    pw: Vec<u64>,
    pk: Vec<u64>,
    ps: Vec<u64>,
    usable_b: Vec<f64>,
    overhead_b: u64,
    total_compute: f64,
}

fn prefix(m: &ModelCost, f: impl Fn(&LayerCost) -> u64) -> Vec<u64> {
    let mut v = vec![0u64];
    for l in &m.layers {
        let last = *v.last().unwrap_or(&0);
        v.push(last + f(l));
    }
    v
}

fn usable_bytes(d: &Device) -> f64 {
    let room = if planted(9) { 0.0 } else { FREE_ROOM_MB };
    let by_free = d.ram_free_mb as f64 - room;
    let usable = match d.ram_total_mb {
        Some(t) => by_free.min(t as f64 - crate::fit::system_margin_mb(t as f64)),
        None => by_free,
    };
    usable.max(0.0) * MIB
}

fn prep<'a>(m: &'a ModelCost, devs: &'a [Device]) -> Prep<'a> {
    let pw = prefix(m, |l| l.weight_bytes);
    let total_compute = (pw[m.layers.len()] + m.head_bytes) as f64;
    Prep {
        m,
        devs,
        l: m.layers.len(),
        pw,
        pk: prefix(m, |l| l.kv_bytes_per_token),
        ps: prefix(m, |l| l.state_bytes),
        usable_b: devs.iter().map(usable_bytes).collect(),
        overhead_b: (crate::fit::OWN_BASE_MB * MIB) as u64 + 2 * m.n_embd as u64 * 4 * PREFILL_BATCH as u64,
        total_compute,
    }
}

struct Mem {
    weights: u64,
    kv: u64,
    state: u64,
    overhead: u64,
}

impl Mem {
    fn total(&self) -> u64 {
        self.weights + self.kv + self.state + self.overhead
    }
}

impl<'a> Prep<'a> {
    fn mem(&self, a: usize, b: usize, ctx: u32) -> Mem {
        let mut weights = self.pw[b] - self.pw[a];
        if a == 0 || planted(5) {
            weights += self.m.embed_bytes;
        }
        if b == self.l || planted(1) {
            weights += self.m.head_bytes;
        }
        let kv = if planted(2) { 0 } else { (self.pk[b] - self.pk[a]) * ctx as u64 };
        let state = if planted(6) { 0 } else { self.ps[b] - self.ps[a] };
        Mem { weights, kv, state, overhead: self.overhead_b }
    }

    fn fits(&self, dev: usize, a: usize, b: usize, ctx: u32) -> bool {
        self.mem(a, b, ctx).total() as f64 <= self.usable_b[dev]
    }

    /// bytes this stage computes per token (the embedding is a lookup)
    fn compute_bytes(&self, a: usize, b: usize) -> f64 {
        let mut c = (self.pw[b] - self.pw[a]) as f64;
        if b == self.l {
            c += self.m.head_bytes as f64;
        }
        c
    }

    fn compute_ms(&self, dev: usize, a: usize, b: usize) -> f64 {
        self.compute_bytes(a, b) / self.total_compute * 1000.0 / self.devs[dev].tokens_per_s
    }

    /// the link from device `from` to the later device `to` along the chain (rtt added, smallest throughput)
    fn link_between(&self, from: usize, to: usize) -> Link {
        let mut rtt = 0.0;
        let mut mbit = f64::INFINITY;
        for i in from..to {
            if let Some(l) = &self.devs[i].link_to_next {
                rtt += l.rtt_ms;
                mbit = mbit.min(l.mbit);
            }
        }
        Link { rtt_ms: rtt, mbit }
    }

    fn hop_ms(&self, l: &Link) -> f64 {
        if planted(3) {
            return 0.0;
        }
        l.rtt_ms + 2.0 * self.m.n_embd as f64 * 4.0 * 8.0 / (l.mbit * 1e6) * 1000.0
    }
}

struct Found {
    sub: Vec<usize>,
    cuts: Vec<(usize, usize)>,
    max_cost: f64,
    sum_cost: f64,
}

/// Best cut of the layers over the devices `sub` (in order), or None when no cut fits the memory.
fn solve_subset(p: &Prep, sub: &[usize], ctx: u32) -> Option<Found> {
    let k = sub.len();
    let l = p.l;
    if k == 0 || k > l {
        return None;
    }
    // g[j][b] = (slowest stage, total time, first layer of stage j) for stages 0..=j covering [0, b)
    let mut g: Vec<Vec<Option<(f64, f64, usize)>>> = vec![vec![None; l + 1]; k];
    for j in 0..k {
        let hop = if j == 0 { 0.0 } else { p.hop_ms(&p.link_between(sub[j - 1], sub[j])) };
        for b in 1..=l {
            let mut best: Option<(f64, f64, usize)> = None;
            let a_lo = if j == 0 { 0 } else { 1 };
            let a_hi = if j == 0 { 1 } else { b };
            for a in a_lo..a_hi {
                let prev = if j == 0 {
                    (0.0, 0.0)
                } else {
                    match g[j - 1][a] {
                        Some((m, s, _)) => (m, s),
                        None => continue,
                    }
                };
                if !p.fits(sub[j], a, b, ctx) {
                    continue;
                }
                let cost = p.compute_ms(sub[j], a, b) + hop;
                let cand = (prev.0.max(cost), prev.1 + cost, a);
                let better = match best {
                    None => true,
                    Some(c) => cand.0 < c.0 || (cand.0 == c.0 && cand.1 < c.1),
                };
                if better {
                    best = Some(cand);
                }
            }
            g[j][b] = best;
        }
    }
    let (max_cost, sum_cost, _) = g[k - 1][l]?;
    let mut cuts = Vec::with_capacity(k);
    let mut b = l;
    for j in (0..k).rev() {
        let a = g[j][b].map(|x| x.2)?;
        cuts.push((a, b));
        b = a;
    }
    cuts.reverse();
    Some(Found { sub: sub.to_vec(), cuts, max_cost, sum_cost })
}

/// The best plan for `ctx` using the fewest devices; None when nothing fits.
fn best_for(p: &Prep, ctx: u32) -> Option<Found> {
    let n = p.devs.len();
    let sizes: Vec<usize> = if planted(7) { (1..=n).rev().collect() } else { (1..=n).collect() };
    for size in sizes {
        let mut best: Option<Found> = None;
        // masks over devices 1..n (device 0, the holder, is always in)
        for mask in 0u32..(1u32 << (n - 1)) {
            if mask.count_ones() as usize != size - 1 {
                continue;
            }
            let mut sub = vec![0usize];
            for i in 1..n {
                if mask & (1 << (i - 1)) != 0 {
                    sub.push(i);
                }
            }
            if let Some(f) = solve_subset(p, &sub, ctx) {
                let better = match &best {
                    None => true,
                    Some(c) => {
                        if planted(11) {
                            f.max_cost < c.max_cost || (f.max_cost == c.max_cost && f.sum_cost <= c.sum_cost)
                        } else {
                            f.max_cost < c.max_cost || (f.max_cost == c.max_cost && f.sum_cost < c.sum_cost)
                        }
                    }
                };
                if better {
                    best = Some(f);
                }
            }
        }
        if best.is_some() {
            return best;
        }
    }
    None
}

fn validate(m: &ModelCost, ctx: u32, devs: &[Device]) -> Result<(), String> {
    if m.layers.is_empty() || m.n_embd == 0 {
        return Err("The model has no layers or no embedding size.".into());
    }
    if m.layers.iter().map(|l| l.weight_bytes).sum::<u64>() + m.head_bytes == 0 {
        return Err("The model has no weights.".into());
    }
    if ctx == 0 {
        return Err("The wanted context must be at least 1 token.".into());
    }
    if devs.is_empty() {
        return Err("No device was given.".into());
    }
    if devs.len() > MAX_DEVICES {
        return Err(format!("At most {MAX_DEVICES} devices can share one model; {} were given.", devs.len()));
    }
    if devs.iter().filter(|d| d.holds_chat).count() != 1 || !devs[0].holds_chat {
        return Err("Exactly one device must hold the chat and it must be the first of the list.".into());
    }
    for (i, d) in devs.iter().enumerate() {
        if !(d.tokens_per_s.is_finite() && d.tokens_per_s > 0.0) {
            return Err(format!("The speed of {} is not a positive number.", d.name));
        }
        if let Some(pt) = d.prefill_tokens_per_s {
            if !(pt.is_finite() && pt > 0.0) {
                return Err(format!("The prefill speed of {} is not a positive number.", d.name));
            }
        }
        if i + 1 < devs.len() {
            match &d.link_to_next {
                Some(l) if l.rtt_ms.is_finite() && l.rtt_ms >= 0.0 && l.mbit.is_finite() && l.mbit > 0.0 => {}
                _ => return Err(format!("The link from {} to the next device is missing or not valid; run the link test first.", d.name)),
            }
        }
    }
    Ok(())
}

pub fn plan(m: &ModelCost, ctx: u32, devs: &[Device]) -> Outcome {
    if let Err(e) = validate(m, ctx, devs) {
        return refuse(Refusal::InvalidInput, e);
    }
    let p = prep(m, devs);
    let Some(found) = best_for(&p, ctx) else {
        return no_fit(&p, ctx);
    };
    let pl = build(&p, &found, ctx);
    if pl.stages.len() > 1 && pl.decode_tps < MIN_USEFUL_TPS && !planted(10) {
        return slow(&p, &pl);
    }
    Outcome::Plan(pl)
}

fn build(p: &Prep, f: &Found, ctx: u32) -> PipePlan {
    let mut stages = Vec::with_capacity(f.sub.len());
    for (j, &(a, b)) in f.cuts.iter().enumerate() {
        let dev = f.sub[j];
        let mem = p.mem(a, b, ctx);
        let (hop_in_ms, link_in) = if j == 0 {
            (0.0, None)
        } else {
            let l = p.link_between(f.sub[j - 1], dev);
            (p.hop_ms(&l), Some(l))
        };
        let start = if planted(4) && j == 1 { a + 1 } else { a };
        stages.push(StagePlan {
            device: dev,
            name: p.devs[dev].name.clone(),
            layer_start: start,
            layer_end: b,
            has_embedding: a == 0,
            has_head: b == p.l,
            weights_mb: mem.weights as f64 / MIB,
            kv_mb: mem.kv as f64 / MIB,
            state_mb: mem.state as f64 / MIB,
            overhead_mb: mem.overhead as f64 / MIB,
            memory_mb: mem.total() as f64 / MIB,
            usable_mb: p.usable_b[dev] / MIB,
            compute_ms_per_token: p.compute_ms(dev, a, b),
            hop_in_ms,
            link_in,
        });
    }
    let total_ms: f64 = stages.iter().map(|s| s.compute_ms_per_token + s.hop_in_ms).sum();
    let slowest = stages.iter().map(|s| s.compute_ms_per_token + s.hop_in_ms).fold(0.0, f64::max);
    let batch_bits = PREFILL_BATCH * p.m.n_embd as f64 * 32.0;
    let mut link_tps: Option<f64> = None;
    for s in stages.iter().skip(1) {
        if let Some(l) = &s.link_in {
            let t = PREFILL_BATCH / (l.rtt_ms / 1000.0 + batch_bits / (l.mbit * 1e6));
            link_tps = Some(link_tps.map_or(t, |c: f64| c.min(t)));
        }
    }
    // compute side of prefill: only when every used device gave a speed
    let mut prefill_tps = None;
    let mut all_known = true;
    let mut comp_min = f64::INFINITY;
    for (j, s) in stages.iter().enumerate() {
        let (a, b) = f.cuts[j];
        match p.devs[s.device].prefill_tokens_per_s {
            Some(pt) => comp_min = comp_min.min(pt * p.total_compute / p.compute_bytes(a, b)),
            None => all_known = false,
        }
    }
    if all_known {
        prefill_tps = Some(link_tps.map_or(comp_min, |l| l.min(comp_min)));
    }
    let used: Vec<usize> = f.sub.clone();
    let left_out: Vec<usize> = (0..p.devs.len()).filter(|i| !used.contains(i)).collect();
    PipePlan {
        stages,
        left_out,
        ctx,
        decode_tps: 1000.0 / total_ms,
        pipelined_tps: 1000.0 / slowest,
        prefill_link_tps: link_tps,
        prefill_tps,
    }
}

fn slow(p: &Prep, pl: &PipePlan) -> Outcome {
    let hops: f64 = pl.stages.iter().map(|s| s.hop_in_ms).sum();
    let total = 1000.0 / pl.decode_tps;
    if hops * 2.0 >= total {
        // name the worst hop
        let (j, worst) = pl.stages.iter().enumerate().skip(1).fold((1usize, 0.0f64), |acc, (j, s)| if s.hop_in_ms > acc.1 { (j, s.hop_in_ms) } else { acc });
        let _ = worst;
        let s = &pl.stages[j];
        let l = s.link_in.clone().unwrap_or(Link { rtt_ms: 0.0, mbit: 0.0 });
        let prev = &pl.stages[j - 1].name;
        return refuse(
            Refusal::LinkTooSlow,
            format!(
                "The link between {} and {} ({:.0} ms round trip, {:.0} Mbit/s) is too slow for this model: sharing it would decode at {:.2} tokens per second, and {:.2} is the least worth using. Use a cable or a faster Wi-Fi, or a smaller model.",
                prev, s.name, l.rtt_ms, l.mbit, pl.decode_tps, MIN_USEFUL_TPS
            ),
        );
    }
    let _ = p;
    refuse(
        Refusal::TooSlow,
        format!(
            "These computers are too slow for this model together: it would decode at {:.2} tokens per second, and {:.2} is the least worth using. Use a smaller model or a faster computer.",
            pl.decode_tps, MIN_USEFUL_TPS
        ),
    )
}

fn no_fit(p: &Prep, ctx: u32) -> Outcome {
    let n = p.devs.len();
    // does it fit with no context at all?
    if best_for(p, 0).is_none() {
        let need_b = p.pw[p.l] + p.m.embed_bytes + p.m.head_bytes + p.ps[p.l] + p.overhead_b;
        let have_b: f64 = p.usable_b.iter().sum();
        let need = need_b as f64 / MIB;
        let have = have_b / MIB;
        let message = if have >= need {
            format!(
                "The model does not fit even on all {n} devices together: it needs about {} but the layers cannot be divided so that each part fits its computer ({} usable in total).",
                crate::fit::fmt_mb(need),
                crate::fit::fmt_mb(have)
            )
        } else {
            format!(
                "The model does not fit even on all {n} devices together: it needs at least {} and they can give {}. Free memory on them or use a smaller model.",
                crate::fit::fmt_mb(need),
                crate::fit::fmt_mb(have)
            )
        };
        return refuse(Refusal::NoFit, message);
    }
    // the weights fit: find the largest context that does
    let mut lo = 0u32; // feasible
    let mut hi = ctx; // infeasible
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if best_for(p, mid).is_some() {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut max_ctx = if lo >= 256 { lo / 256 * 256 } else { lo };
    if planted(8) {
        max_ctx = hi;
    }
    let message = if max_ctx == 0 {
        format!("The model fits in memory but a context of {ctx} tokens does not, and not even a few tokens of context are left. Free memory on the devices or use a smaller model.")
    } else {
        format!(
            "A context of {ctx} tokens does not fit: the KV cache grows with the context. The largest context that fits on these devices is {max_ctx} tokens."
        )
    };
    Outcome::Refuse { why: Refusal::Context, message, max_ctx: Some(max_ctx) }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MI: u64 = 1_048_576;

    /// 10 layers of 100 MiB, KV 16384 bytes per token per layer, embedding 50 MiB, head 50 MiB, n_embd 4096.
    /// At ctx 2048 a layer is 100 + 32 = 132 MiB; overhead = 80 + 2*4096*4*512 bytes (16 MiB) = 96 MiB.
    fn model10() -> ModelCost {
        ModelCost {
            layers: (0..10).map(|_| LayerCost { weight_bytes: 100 * MI, kv_bytes_per_token: 16384, state_bytes: 0 }).collect(),
            embed_bytes: 50 * MI,
            head_bytes: 50 * MI,
            n_embd: 4096,
        }
    }

    /// a device whose usable memory is exactly `usable_mb` (free = usable + 512)
    fn dev(name: &str, usable_mb: u64, tps: f64) -> Device {
        Device { name: name.into(), ram_total_mb: None, ram_free_mb: usable_mb + 512, tokens_per_s: tps, prefill_tokens_per_s: None, link_to_next: None, holds_chat: false }
    }
    fn chain(mut v: Vec<Device>, links: &[(f64, f64)]) -> Vec<Device> {
        v[0].holds_chat = true;
        for (i, (rtt, mbit)) in links.iter().enumerate() {
            v[i].link_to_next = Some(Link { rtt_ms: *rtt, mbit: *mbit });
        }
        v
    }
    fn two(holder_mb: u64, helper_mb: u64, helper_tps: f64) -> Vec<Device> {
        chain(vec![dev("holder", holder_mb, 10.0), dev("helper", helper_mb, helper_tps)], &[(1.0, 1000.0)])
    }
    fn expect_plan(o: Outcome) -> PipePlan {
        match o {
            Outcome::Plan(p) => p,
            Outcome::Refuse { message, .. } => panic!("refused: {message}"),
        }
    }
    fn expect_refuse(o: Outcome, why: Refusal) -> (String, Option<u32>) {
        match o {
            Outcome::Refuse { why: w, message, max_ctx } => {
                assert_eq!(w, why, "{message}");
                (message, max_ctx)
            }
            Outcome::Plan(p) => panic!("planned: {p:?}"),
        }
    }
    /// hop of 1 ms round trip on 1000 Mbit/s with n_embd 4096: 2 * 4096 * 4 * 8 bits = 262144 bits = 0.262144 ms
    const HOP_1G: f64 = 1.262144;

    /// memory of a stage recomputed from the definition (independent of the code under test)
    fn expected_mb(m: &ModelCost, a: usize, b: usize, ctx: u64) -> f64 {
        let mut bytes = 0u64;
        for l in &m.layers[a..b] {
            bytes += l.weight_bytes + l.kv_bytes_per_token * ctx + l.state_bytes;
        }
        if a == 0 {
            bytes += m.embed_bytes;
        }
        if b == m.layers.len() {
            bytes += m.head_bytes;
        }
        bytes += 80 * MI + 2 * 4096 * 4 * 512;
        bytes as f64 / MI as f64
    }

    /// what every plan must satisfy
    fn check_invariants(m: &ModelCost, pl: &PipePlan, ctx: u64) {
        let l = m.layers.len();
        assert_eq!(pl.stages[0].layer_start, 0);
        assert_eq!(pl.stages.last().unwrap().layer_end, l);
        for w in pl.stages.windows(2) {
            assert_eq!(w[0].layer_end, w[1].layer_start, "stages must be contiguous");
        }
        for (j, s) in pl.stages.iter().enumerate() {
            assert!(s.layer_end > s.layer_start);
            assert_eq!(s.has_embedding, j == 0);
            assert_eq!(s.has_head, j == pl.stages.len() - 1);
            assert!((s.memory_mb - expected_mb(m, s.layer_start, s.layer_end, ctx)).abs() < 1e-6, "{} vs {}", s.memory_mb, expected_mb(m, s.layer_start, s.layer_end, ctx));
            assert!(s.memory_mb <= s.usable_mb + 1e-9);
        }
        assert!(pl.stages.windows(2).all(|w| w[0].device < w[1].device));
    }

    #[test]
    fn whole_model_on_the_holder_uses_one_device_and_exact_memory() {
        // 1516 MiB = 10*132 + 50 + 50 + 96; usable exactly 1516 fits (<=)
        let d = chain(vec![dev("holder", 1516, 10.0), dev("helper", 5000, 100.0)], &[(1.0, 1000.0)]);
        let pl = expect_plan(plan(&model10(), 2048, &d));
        assert_eq!(pl.stages.len(), 1);
        assert_eq!(pl.left_out, vec![1], "a faster helper is still not used when it is not needed");
        assert_eq!((pl.stages[0].layer_start, pl.stages[0].layer_end), (0, 10));
        assert!(pl.stages[0].has_embedding && pl.stages[0].has_head);
        assert!((pl.stages[0].memory_mb - 1516.0).abs() < 1e-9);
        assert!((pl.stages[0].kv_mb - 320.0).abs() < 1e-9);
        // one stage: 10 tok/s, no hop
        assert!((pl.decode_tps - 10.0).abs() < 1e-9);
        assert_eq!(pl.prefill_link_tps, None);
        check_invariants(&model10(), &pl, 2048);
    }

    #[test]
    fn one_mib_less_forces_the_split() {
        let d = chain(vec![dev("holder", 1515, 10.0), dev("helper", 1515, 10.0)], &[(1.0, 1000.0)]);
        let pl = expect_plan(plan(&model10(), 2048, &d));
        assert_eq!(pl.stages.len(), 2);
        check_invariants(&model10(), &pl, 2048);
    }

    #[test]
    fn two_equal_machines_split_five_and_five_hand_computed() {
        // usable 1000 each: the holder takes at most 6 layers (50+96+6*132 = 938), the helper at most 6 (same).
        // compute per layer = 100/1050 of the model; the head is 50/1050. Time of the full model = 100 ms (10 tok/s).
        // a = 5: first = 500/1050*100 = 47.619 ms; last = 550/1050*100 + hop = 52.381 + 1.262144 -> slowest 53.643
        // a = 6: first = 57.143 (slowest); a = 4: last = 650/1050*100 + hop = 63.167. So a = 5.
        let pl = expect_plan(plan(&model10(), 2048, &two(1000, 1000, 10.0)));
        assert_eq!(pl.stages.len(), 2);
        assert_eq!((pl.stages[0].layer_end, pl.stages[1].layer_start), (5, 5));
        assert!((pl.stages[0].compute_ms_per_token - 500.0 / 1050.0 * 100.0).abs() < 1e-9);
        assert!((pl.stages[1].compute_ms_per_token - 550.0 / 1050.0 * 100.0).abs() < 1e-9);
        assert!((pl.stages[1].hop_in_ms - HOP_1G).abs() < 1e-9);
        // one conversation: 100 ms of compute plus the hop
        assert!((pl.decode_tps - 1000.0 / (100.0 + HOP_1G)).abs() < 1e-9, "{}", pl.decode_tps);
        // slowest stage with its hop
        assert!((pl.pipelined_tps - 1000.0 / (550.0 / 1050.0 * 100.0 + HOP_1G)).abs() < 1e-9);
        // memory: first 5*132 + 50 + 96 = 806, last 5*132 + 50 + 96 = 806
        assert!((pl.stages[0].memory_mb - 806.0).abs() < 1e-9);
        assert!((pl.stages[1].memory_mb - 806.0).abs() < 1e-9);
        check_invariants(&model10(), &pl, 2048);
    }

    #[test]
    fn a_faster_helper_with_room_takes_more_layers() {
        // helper 40 tok/s with 3000 MiB: a = 2 gives first 19.05 ms, last 850/1050*25 + 1.262 = 21.5 ms (the slowest); a = 1: 23.88; a = 3: 28.57
        let pl = expect_plan(plan(&model10(), 2048, &two(1000, 3000, 40.0)));
        assert_eq!(pl.stages[0].layer_end, 2);
        assert_eq!(pl.stages[1].layer_end - pl.stages[1].layer_start, 8);
        check_invariants(&model10(), &pl, 2048);
    }

    #[test]
    fn a_device_that_cannot_hold_a_layer_is_left_out_and_the_hop_is_composed() {
        // device 1 has 100 MiB usable: not even one layer (132 + 96). Hop 0 -> 2 crosses both links: rtt 1 + 2 = 3 ms, throughput min(1000, 500) = 500
        let d = chain(vec![dev("holder", 1000, 10.0), dev("tiny", 100, 10.0), dev("big", 1000, 10.0)], &[(1.0, 1000.0), (2.0, 500.0)]);
        let pl = expect_plan(plan(&model10(), 2048, &d));
        assert_eq!(pl.left_out, vec![1]);
        assert_eq!(pl.stages[1].device, 2);
        let hop = 3.0 + 262144.0 / 500e6 * 1000.0; // 3.524288
        assert!((pl.stages[1].hop_in_ms - hop).abs() < 1e-9, "{}", pl.stages[1].hop_in_ms);
        assert_eq!(pl.stages[1].link_in, Some(Link { rtt_ms: 3.0, mbit: 500.0 }));
        check_invariants(&model10(), &pl, 2048);
    }

    #[test]
    fn ties_pick_the_lowest_indices_and_the_answer_is_stable() {
        let d = chain(vec![dev("holder", 1000, 10.0), dev("h1", 1000, 10.0), dev("h2", 1000, 10.0)], &[(1.0, 1000.0), (1.0, 1000.0)]);
        let a = plan(&model10(), 2048, &d);
        let b = plan(&model10(), 2048, &d);
        assert_eq!(a, b);
        let pl = expect_plan(a);
        // {0,1} and {0,2} differ in the hop (1 link vs 2 links added), so the nearer neighbour wins; and h2 is left out
        assert_eq!(pl.left_out, vec![2]);
        // exact tie: both helpers one hop away is impossible in a chain, so test the tie with equal composed links
        let mut d2 = d.clone();
        d2[0].link_to_next = Some(Link { rtt_ms: 0.0, mbit: 1e12 });
        d2[1].link_to_next = Some(Link { rtt_ms: 0.0, mbit: 1e12 });
        let pl2 = expect_plan(plan(&model10(), 2048, &d2));
        assert_eq!(pl2.left_out, vec![2], "equal cost: the lowest index stays");
    }

    #[test]
    fn kv_grows_with_the_context() {
        let d = chain(vec![dev("holder", 4000, 10.0)], &[]);
        let a = expect_plan(plan(&model10(), 2048, &d));
        let b = expect_plan(plan(&model10(), 4096, &d));
        // 10 layers * 16384 bytes * 2048 tokens = 320 MiB more
        assert!((b.stages[0].memory_mb - a.stages[0].memory_mb - 320.0).abs() < 1e-9);
        assert!((b.stages[0].kv_mb - 640.0).abs() < 1e-9);
    }

    #[test]
    fn hybrid_layers_have_state_instead_of_kv() {
        // two attention layers (100 MiB, KV 16384/token) and two recurrent ones (100 MiB, no KV, 30 MiB of state)
        let mut layers = Vec::new();
        for i in 0..4 {
            layers.push(if i % 2 == 0 {
                LayerCost { weight_bytes: 100 * MI, kv_bytes_per_token: 16384, state_bytes: 0 }
            } else {
                LayerCost { weight_bytes: 100 * MI, kv_bytes_per_token: 0, state_bytes: 30 * MI }
            });
        }
        let m = ModelCost { layers, embed_bytes: 50 * MI, head_bytes: 50 * MI, n_embd: 4096 };
        let d = chain(vec![dev("holder", 4000, 10.0)], &[]);
        // ctx 2048: 4*100 + 2*32 + 2*30 + 100 + 96 = 720
        let a = expect_plan(plan(&m, 2048, &d));
        assert!((a.stages[0].memory_mb - 720.0).abs() < 1e-9, "{}", a.stages[0].memory_mb);
        assert!((a.stages[0].state_mb - 60.0).abs() < 1e-9);
        // ctx 4096: only the two attention layers grow (+64)
        let b = expect_plan(plan(&m, 4096, &d));
        assert!((b.stages[0].memory_mb - 784.0).abs() < 1e-9);
        check_invariants(&m, &a, 2048);
    }

    #[test]
    fn does_not_fit_even_on_all_devices() {
        // usable 500 + 500 = 1000 MiB < 10*100 + 100 + 96
        let (msg, _) = expect_refuse(plan(&model10(), 2048, &two(500, 500, 10.0)), Refusal::NoFit);
        assert!(msg.contains("does not fit even on all 2 devices together"), "{msg}");
        assert!(msg.contains("they can give 1.0 GB"), "{msg}");
    }

    #[test]
    fn a_layer_too_big_for_every_part_says_it_cannot_be_divided() {
        let m = ModelCost { layers: vec![LayerCost { weight_bytes: 900 * MI, kv_bytes_per_token: 0, state_bytes: 0 }], embed_bytes: 50 * MI, head_bytes: 50 * MI, n_embd: 4096 };
        // total usable 1200 >= need 1096 but one layer cannot be split
        let (msg, _) = expect_refuse(plan(&m, 256, &two(600, 600, 10.0)), Refusal::NoFit);
        assert!(msg.contains("cannot be divided"), "{msg}");
    }

    #[test]
    fn too_much_context_says_the_largest_that_fits() {
        let d = two(1000, 1000, 10.0);
        let (msg, mx) = expect_refuse(plan(&model10(), 100_000, &d), Refusal::Context);
        let mx = mx.expect("a largest context");
        assert!(msg.contains(&format!("{mx} tokens")), "{msg}");
        assert!(mx >= 2048 && mx % 256 == 0, "{mx}");
        // that context really plans, and one step more really does not
        expect_plan(plan(&model10(), mx, &d));
        expect_refuse(plan(&model10(), mx + 256, &d), Refusal::Context);
    }

    #[test]
    fn a_slow_link_is_refused_with_the_number() {
        // 2000 ms round trip on 2 Mbit/s: hop = 2000 + 131.072 ms; decode = 1000 / (100 + 2131.072) = 0.448 tok/s
        let d = chain(vec![dev("holder", 1000, 10.0), dev("helper", 1000, 10.0)], &[(2000.0, 2.0)]);
        let (msg, _) = expect_refuse(plan(&model10(), 2048, &d), Refusal::LinkTooSlow);
        assert!(msg.contains("0.45 tokens per second"), "{msg}");
        assert!(msg.contains("2000 ms") && msg.contains("2 Mbit/s"), "{msg}");
        assert!(msg.contains("holder") && msg.contains("helper"), "{msg}");
    }

    #[test]
    fn slow_machines_without_a_slow_link_are_refused_as_slow_machines() {
        // 0.4 tok/s machines on a fast link
        let d = chain(vec![dev("holder", 1000, 0.4), dev("helper", 1000, 0.4)], &[(1.0, 1000.0)]);
        expect_refuse(plan(&model10(), 2048, &d), Refusal::TooSlow);
        // one machine alone is never refused for speed: it is the owner's own computer
        let one = chain(vec![dev("holder", 4000, 0.1)], &[]);
        assert_eq!(expect_plan(plan(&model10(), 2048, &one)).stages.len(), 1);
    }

    #[test]
    fn prefill_numbers() {
        // one batch of 512 tokens = 512 * 4096 * 32 bits = 67108864 bits: 0.067108864 s at 1000 Mbit/s, plus 1 ms rtt
        let want = 512.0 / (0.001 + 0.067108864);
        let pl = expect_plan(plan(&model10(), 2048, &two(1000, 1000, 10.0)));
        assert!((pl.prefill_link_tps.unwrap() - want).abs() < 1e-6);
        assert_eq!(pl.prefill_tps, None, "no prefill speed given: only the link bound is known");
        let mut d = two(1000, 1000, 10.0);
        d[0].prefill_tokens_per_s = Some(100.0);
        d[1].prefill_tokens_per_s = Some(100.0);
        let pl = expect_plan(plan(&model10(), 2048, &d));
        // the last stage computes 550/1050 of the model: 100 * 1050/550 = 190.9 tok/s, the first 210; link 7517 is not the limit
        assert!((pl.prefill_tps.unwrap() - 100.0 * 1050.0 / 550.0).abs() < 1e-9);
    }

    #[test]
    fn invalid_input_is_refused() {
        let m = model10();
        // holder not first
        let mut d = two(1000, 1000, 10.0);
        d[0].holds_chat = false;
        d[1].holds_chat = true;
        expect_refuse(plan(&m, 2048, &d), Refusal::InvalidInput);
        // missing link
        let mut d = two(1000, 1000, 10.0);
        d[0].link_to_next = None;
        let (msg, _) = expect_refuse(plan(&m, 2048, &d), Refusal::InvalidInput);
        assert!(msg.contains("link test"), "{msg}");
        // zero speed
        expect_refuse(plan(&m, 2048, &two(1000, 1000, 0.0)), Refusal::InvalidInput);
        // five devices
        let d5 = chain((0..5).map(|i| dev(&format!("d{i}"), 1000, 10.0)).collect(), &[(1.0, 1000.0); 4]);
        let (msg, _) = expect_refuse(plan(&m, 2048, &d5), Refusal::InvalidInput);
        assert!(msg.contains("At most 4"), "{msg}");
        // no context, no devices, no layers
        expect_refuse(plan(&m, 0, &two(1000, 1000, 10.0)), Refusal::InvalidInput);
        expect_refuse(plan(&m, 2048, &[]), Refusal::InvalidInput);
        let empty = ModelCost { layers: vec![], embed_bytes: 0, head_bytes: 0, n_embd: 4096 };
        expect_refuse(plan(&empty, 2048, &two(1000, 1000, 10.0)), Refusal::InvalidInput);
    }

    #[test]
    fn usable_memory_follows_the_fit_rule() {
        // total 16384 MiB: margin 2457.6, so total-based usable = 13926.4; free 20000 does not raise it; free 1000 -> 488
        let mut d = dev("a", 0, 10.0);
        d.ram_total_mb = Some(16384);
        d.ram_free_mb = 20000;
        assert!((usable_bytes(&d) / MIB - 13926.4).abs() < 1e-6);
        d.ram_free_mb = 1000;
        assert!((usable_bytes(&d) / MIB - 488.0).abs() < 1e-9);
        d.ram_free_mb = 100;
        assert_eq!(usable_bytes(&d), 0.0);
    }

    #[test]
    fn four_devices_chain_exact() {
        // every device holds at most 4 layers (usable 700: 96 + 4*132 = 624, +50 on the ends = 674; 5 layers = 756 > 700): 10 layers need 3+ devices
        let d = chain((0..4).map(|i| dev(&format!("d{i}"), 700, 10.0)).collect(), &[(1.0, 1000.0); 3]);
        let pl = expect_plan(plan(&model10(), 2048, &d));
        assert_eq!(pl.stages.len(), 3, "the fewest devices that fit");
        check_invariants(&model10(), &pl, 2048);
        // brute force over every cut of 10 layers into the chosen 3 devices: none has a smaller slowest stage
        let m10 = model10();
        let p = prep(&m10, &d);
        let mut best = f64::INFINITY;
        for a in 1..9usize {
            for b in (a + 1)..10usize {
                let cuts = [(0, a), (a, b), (b, 10)];
                let mut ok = true;
                let mut worst = 0.0f64;
                for (j, &(x, y)) in cuts.iter().enumerate() {
                    if !p.fits(j, x, y, 2048) {
                        ok = false;
                    }
                    let hop = if j == 0 { 0.0 } else { HOP_1G };
                    worst = worst.max(p.compute_ms(j, x, y) + hop);
                }
                if ok {
                    best = best.min(worst);
                }
            }
        }
        assert!((1000.0 / pl.pipelined_tps - best).abs() < 1e-9, "{} vs {}", 1000.0 / pl.pipelined_tps, best);
    }
}
