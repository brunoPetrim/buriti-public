//! The split of a mixture of experts by expert inside the engine (ROADMAP item 153, round a72): the busiest experts live on the card and compute their share
//! of a token while the processor computes the others. Child module of `model.rs` (it needs the private weights). `expert_split.rs` holds the pure
//! decisions, `gpu/expert.rs` the card, `expert_start.rs` the choice at the load. OFF unless `BURITI_EXPERT_SPLIT=1`.
//!
//! Which models: the ones whose experts go through `moe_token_l`, the path that OLMoE, Granite-MoE and Qwen3-MoE share. The other mixtures (gpt-oss,
//! Qwen3.5-MoE, Qwen4, DeepSeek, GLM, Laguna, LFM2-MoE, Gemma 4, ...) have a forward pass of their own and never ask for a card.
//!
//! What the answer depends on. An expert on the card has float activations, one on the processor int8 activations, so WHERE an expert lives shows in the
//! last digits. Hence: the places are chosen once, when the model loads, and never change until it is unloaded; at most `most` picks per layer go to the
//! card, a number that is also fixed at the load; and nothing here looks at a clock or at another request afterwards (a request that finds the card busy waits
//! for it). The prompt is always computed by the processor alone (`forward_batch`), and drafts (speculative decoding) are switched off, because they are
//! verified by the batch path and kept or dropped by the clock.
//!
//! A card that fails (an error, a lost device, a wrong number of values, a value that is not finite) is never asked again: the processor computes the experts that
//! are missing from this token, one line goes to the log, and the model continues on the processor. The sum is never taken with a part missing.

#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use super::super::expert_load::{self, Layer as LoadLayer, Load};
use super::super::expert_split::{best_share, divide, sum_in_order, ExpertMs, Placement};
use super::*;

/// Planted bugs of the a72 tests (`BURITI_PLANT_A72_EXPERT=n`, test builds only): 1 the card stays in use after an error; 2 the experts of a failed
/// call count as zero; 3 a value that is not finite is accepted; 4 the processor starts only when the card is finished; 5 the fixed order fills
/// layer after layer; 6 the fixed order ignores the memory limit; 7 drafts stay on; 8 the card stays on the session after the request; 9 the card hands
/// the outputs over in the opposite order; 10 the counts of a file with another shape are taken; 11 the saved states of the conversation do not know about
/// the card; 12 a token is counted for the wrong layer; 13 the judge never finds the card slow; 14 the time of a layer with the card is not added.
pub(crate) fn plant(_n: u32) -> bool {
    #[cfg(test)]
    let on = std::env::var("BURITI_PLANT_A72_EXPERT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(_n);
    #[cfg(not(test))]
    let on = false;
    on
}

/// Whoever computes the experts that are not on the processor: the card (`gpu/expert.rs`), or a stand-in of the tests.
pub(crate) trait Side: Send + Sync {
    /// Brings the card to its working clock before it is timed.
    fn warm_up(&self) {}
    /// The outputs of the experts `ids` of `layer` for the input `h`, one after the other in the order of `ids`. The work must be under way BEFORE `meanwhile`
    /// is called, and `meanwhile` is called at most once, on this thread. An error means that no value may be used.
    fn run(&self, layer: usize, ids: &[usize], h: &[f32], meanwhile: &mut dyn FnMut()) -> Result<Vec<f32>, String>;
}

/// The experts of one loaded model that live on the card.
pub(crate) struct Card {
    place: Placement,
    /// the most picks of a layer that go to the card, fixed at the load
    most: usize,
    side: Box<dyn Side>,
    on: AtomicBool,
    why: Mutex<Option<String>>,
    /// per layer: tokens seen, picks served by the card, and how often each expert was picked
    layers: Vec<Seen>,
    /// one expert on the processor, in ms, timed at the load (0 = not timed: the judge stays silent)
    cpu_ms: f64,
    /// the layers that asked the card since the last judgement: their time and their picks
    spent_ns: AtomicU64,
    spent_picks: AtomicU64,
    /// judgements in a row that found the card slower
    slow: AtomicU32,
}

/// Picks after which the judge speaks (about 16 tokens of a model with 16 layers and 8 picks, when half of the layers ask the card).
pub(crate) const JUDGE_PICKS: u64 = 1024;
/// The layers with the card may take this much of the time of the processor alone. Above 1 because the time of the processor is the one of the load, and a
/// processor that got warm since is slower on both sides.
pub(crate) const JUDGE_SLOWER: f64 = 1.25;

struct Seen {
    tokens: AtomicU64,
    served: AtomicU64,
    picks: Vec<AtomicU64>,
}

impl Card {
    pub(crate) fn new(place: Placement, most: usize, n_layer: usize, n_expert: usize, side: Box<dyn Side>) -> Card {
        let layers = (0..n_layer).map(|_| Seen { tokens: AtomicU64::new(0), served: AtomicU64::new(0), picks: (0..n_expert).map(|_| AtomicU64::new(0)).collect() }).collect();
        Card { place, most, side, on: AtomicBool::new(true), why: Mutex::new(None), layers, cpu_ms: 0.0, spent_ns: AtomicU64::new(0), spent_picks: AtomicU64::new(0), slow: AtomicU32::new(0) }
    }

    /// Gives the judge the time of one expert on the processor (`expert_times`).
    pub(crate) fn timed(mut self, cpu_ms: f64) -> Card {
        self.cpu_ms = cpu_ms;
        self
    }

    /// A layer that asked the card took `ns` for all of its `picks`, on both sides.
    pub(crate) fn spend(&self, ns: u64, picks: usize) {
        self.spent_ns.fetch_add(ns, Relaxed);
        self.spent_picks.fetch_add(picks as u64, Relaxed);
    }

    /// Time and picks waiting for the judge.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn spent(&self) -> (u64, u64) {
        (self.spent_ns.load(Relaxed), self.spent_picks.load(Relaxed))
    }

    /// Between two answers: the time of the layers that asked the card, as a part of what the processor alone would have needed for the same picks. `None`
    /// while too few picks were seen, or without a time of the processor. Twice in a row above `JUDGE_SLOWER` switches the card off for this load: the timing
    /// at the load said it would pay, and the answers say it does not (a card with little memory serves few picks and still costs the trip of every layer).
    pub(crate) fn judge(&self) -> Option<f64> {
        if self.cpu_ms <= 0.0 || !self.on() || self.spent_picks.load(Relaxed) < JUDGE_PICKS {
            return None;
        }
        let (ns, picks) = (self.spent_ns.swap(0, Relaxed), self.spent_picks.swap(0, Relaxed));
        let part = ns as f64 / 1e6 / (picks.max(1) as f64 * self.cpu_ms);
        if part > JUDGE_SLOWER && !plant(13) {
            if self.slow.fetch_add(1, Relaxed) + 1 >= 2 {
                self.fail(&format!("in two answers in a row the layers that used the card took {:.0}% of the time of the processor alone", 100.0 * part));
            }
        } else {
            self.slow.store(0, Relaxed);
        }
        Some(part)
    }

    /// Is the card still in use? Once false it stays false until the model is loaded again.
    pub(crate) fn on(&self) -> bool {
        self.on.load(Relaxed)
    }

    /// The error that switched it off.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn why_off(&self) -> Option<String> {
        self.why.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Switches the card off for the rest of this load. Only the first caller writes to the log. Returns whether it was the first.
    fn fail(&self, why: &str) -> bool {
        let was_on = if plant(1) { true } else { self.on.swap(false, Relaxed) };
        if was_on {
            *self.why.lock().unwrap_or_else(|e| e.into_inner()) = Some(why.to_string());
            eprintln!("[native] experts on the card: switched off, the processor computes all of them from here on: {why}");
        }
        was_on
    }

    pub(crate) fn count(&self, li: usize, picks: &[(usize, f32)], served: usize) {
        let li = if plant(12) { (li + 1) % self.layers.len().max(1) } else { li };
        let Some(l) = self.layers.get(li) else { return };
        l.tokens.fetch_add(1, Relaxed);
        l.served.fetch_add(served as u64, Relaxed);
        for (e, _) in picks {
            if let Some(n) = l.picks.get(*e) {
                n.fetch_add(1, Relaxed);
            }
        }
    }

    /// What the tokens of the answers asked for since the load.
    pub(crate) fn load(&self) -> Load {
        Load { layers: self.layers.iter().map(|l| LoadLayer { tokens: l.tokens.load(Relaxed), experts: l.picks.iter().map(|n| n.load(Relaxed)).collect() }).collect() }
    }

    /// Per layer: the picks that the card served and all the picks.
    pub(crate) fn served(&self) -> Vec<(u64, u64)> {
        self.layers.iter().map(|l| (l.served.load(Relaxed), l.picks.iter().map(|n| n.load(Relaxed)).sum())).collect()
    }

    /// Names the places and the share: two loads with the same tag compute an answer the same way.
    fn tag(&self) -> String {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.most as u64).to_le_bytes());
        for l in &self.place.layers {
            h.update((l.len() as u64).to_le_bytes());
            l.iter().for_each(|&e| h.update((e as u64).to_le_bytes()));
        }
        h.finalize()[..8].iter().map(|b| format!("{b:02x}")).collect()
    }
}

/// The name of the arithmetic for the saved states of a conversation (`convstate.rs`): rows written with the card must not be taken back by a load without it,
/// nor by one with other experts on it, and the other way round. Without a card it is `arch` as it was.
pub(crate) fn state_arch(arch: String, sess: &Session) -> String {
    match &sess.expert_card {
        Some(c) if !plant(11) => format!("{arch}|experts={}", c.tag()),
        _ => arch,
    }
}

/// May this request use drafts? Not with the card: they are verified by the batch path of the processor, and the clock decides how many are made, so the text
/// would depend on the speed of the moment.
pub(crate) fn drafts_allowed(sess: &Session) -> bool {
    sess.expert_card.is_none() || plant(7)
}

/// `BURITI_EXPERT_SPLIT_STRICT=1` (environment only): when an answer ends, the rows of the answer are dropped from the cache and only the prompt is kept. The
/// next turn then computes them again on the processor, so its text depends on its messages alone, at the price of reading the answer again.
pub(crate) fn end_of_answer(sess: &mut Session, prompt: usize) {
    if sess.expert_card.is_some() && std::env::var("BURITI_EXPERT_SPLIT_STRICT").is_ok_and(|v| v == "1") {
        keep_only_the_prompt(sess, prompt);
    }
}

fn keep_only_the_prompt(sess: &mut Session, prompt: usize) {
    sess.tokens.truncate(prompt);
}

/// Adds experts to `place` in an order that depends on nothing but the numbers, as long as they fit: expert 0 of every layer, then expert 1 of every layer, and so
/// on, so that every layer gets its share. The order when nobody counted yet, and what fills the room that the counted experts leave.
pub(crate) fn fill(mut place: Placement, n_expert: usize, expert_bytes: &[u64], limit: u64) -> Placement {
    place.layers.resize(place.layers.len().max(expert_bytes.len()), Vec::new());
    let mut order: Vec<(usize, usize)> = (0..n_expert).flat_map(|e| (0..expert_bytes.len()).map(move |l| (l, e))).collect();
    if plant(5) {
        order.sort_unstable();
    }
    for (l, e) in order {
        let b = expert_bytes[l];
        if b > 0 && !place.has(l, e) && (limit.saturating_sub(place.bytes) >= b || plant(6)) {
            let at = place.layers[l].partition_point(|&x| x < e);
            place.layers[l].insert(at, e);
            place.bytes += b;
        }
    }
    place
}

/// The times of one expert and of the trip, and what follows from them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Timed {
    pub one: ExpertMs,
    pub trip: f64,
    /// picks per layer for the card (0 = it does not pay)
    pub most: usize,
}

/// The share of the card from the times, for a token that uses `used` experts: none when even a layer with every pick on the card would not be 5% faster.
pub(crate) fn share(one: ExpertMs, trip: f64, used: usize) -> usize {
    let (most, t) = best_share(one, used, used);
    if t + trip < 0.95 * used as f64 * one.cpu {
        most
    } else {
        0
    }
}

impl Model {
    /// Can the experts of this model be divided? `Err` says why not (for the log).
    pub(crate) fn expert_split_support(&self) -> Result<(), String> {
        let arch = self.gguf.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("?");
        if self.cfg.n_expert == 0 {
            return Err("this model has no experts".into());
        }
        if !matches!(arch, "olmoe" | "granitemoe" | "qwen3moe") {
            return Err(format!("{arch} models compute their experts in another way"));
        }
        self.gpu_view().map(|_| ()).map_err(|e| crate::errcode::english(&e))?;
        if !self.gguf.mmap.is_map() {
            return Err("the weights are not a mapped GGUF file".into());
        }
        if self.expert_bytes().iter().all(|&b| b == 0) {
            return Err("the format of the experts has no kernel on the card".into());
        }
        Ok(())
    }

    /// Video memory of ONE expert of every layer: the weights as the card keeps them and its buffers. 0 for a layer without experts or in a format without a kernel.
    pub(crate) fn expert_bytes(&self) -> Vec<u64> {
        use crate::gpu::pack;
        let weight = |t: &Tensor| pack::array_row_bytes(t.dtype, t.cols).iter().sum::<u64>() * t.rows as u64;
        let of = |l: &Layer| -> u64 {
            let Some(moe) = l.moe.as_ref().filter(|m| m.oss.is_none()) else { return 0 };
            let ok = moe.experts.iter().all(|x| [&x.gate, &x.up, &x.down].iter().all(|t| pack::supported(t.dtype)));
            match moe.experts.first() {
                Some(x) if ok => weight(&x.gate) + weight(&x.up) + weight(&x.down) + 4 * (3 * self.cfg.n_ff + self.cfg.n_embd) as u64,
                _ => 0,
            }
        };
        self.layers.iter().map(of).collect()
    }

    /// The bytes of the experts of `place`, for the upload.
    #[cfg(feature = "gpu")]
    pub(crate) fn expert_sources(&self, place: &Placement) -> Vec<crate::gpu::expert::Source<'_>> {
        let mm = &self.gguf.mmap[..];
        let w = |t: &Tensor| crate::gpu::expert::Weight { dtype: t.dtype, rows: t.rows, cols: t.cols, bytes: &mm[t.off..t.off + t.rows * t.row_bytes] };
        let mut out = Vec::new();
        for (layer, ids) in place.layers.iter().enumerate() {
            let Some(moe) = self.layers.get(layer).and_then(|l| l.moe.as_ref()) else { continue };
            for &expert in ids {
                let x = &moe.experts[expert];
                out.push(crate::gpu::expert::Source { layer, expert, mats: [w(&x.gate), w(&x.up), w(&x.down)] });
            }
        }
        out
    }

    /// The experts `picks` of a layer for one token, exactly as `moe_token_l` computes them.
    fn experts_here(&self, moe: &Moe, picks: &[(usize, f32)], h: &[f32]) -> Vec<(usize, Vec<f32>)> {
        #[cfg(test)]
        tests::HERE.with(|c| c.set(c.get() + 1));
        let c = &self.cfg;
        let (mut gate, mut up) = (vec![0.0f32; c.n_ff], vec![0.0f32; c.n_ff]);
        let mut ac_h = ActCache::default();
        let mut out = Vec::with_capacity(picks.len());
        for &(e, _) in picks {
            let x = self.moe_expert(&moe.experts[e]);
            let mut down = vec![0.0f32; c.n_embd];
            self.matvec(&x.gate, h, &mut gate, &mut ac_h);
            self.matvec(&x.up, h, &mut up, &mut ac_h);
            silu_mul(&mut gate, &up);
            self.matvec(&x.down, &gate, &mut down, &mut ActCache::default());
            out.push((e, down));
        }
        out
    }

    /// `moe_token_l` with the experts of `card` computed there. The same bits as `moe_token_l` when none of the picks is on the card (or the card is off).
    pub(super) fn moe_token_card(&self, card: &Card, li: usize, moe: &Moe, h: &[f32], out: &mut [f32]) {
        if !card.on() {
            return self.moe_token_l(None, li, moe, h, out);
        }
        let c = &self.cfg;
        let picks = moe_select(&moe_logits(&moe.gate_inp, h), c.n_expert_used, c.moe_norm);
        if expert_load::enabled() {
            expert_load::record_token(li, c.n_expert, &picks);
        }
        let (theirs, ours) = divide(&picks, &card.place, li, card.most);
        self.moe_hint(&moe.experts, ours.iter().map(|p| p.0));
        let mut mine: Option<Vec<(usize, Vec<f32>)>> = None;
        let mut parts: Vec<(usize, Vec<f32>)> = Vec::new();
        let mut served = 0;
        let asked = (!theirs.is_empty()).then(std::time::Instant::now);
        if !theirs.is_empty() {
            let ids: Vec<usize> = theirs.iter().map(|p| p.0).collect();
            let r = card.side.run(li, &ids, h, &mut || {
                if !plant(4) && mine.is_none() {
                    mine = Some(self.experts_here(moe, &ours, h));
                }
            });
            let r = r.and_then(|v| {
                if v.len() != ids.len() * h.len() {
                    Err(format!("{} values came back instead of {}", v.len(), ids.len() * h.len()))
                } else if !v.iter().all(|x| x.is_finite()) && !plant(3) {
                    Err("a value that is not finite came back".to_string())
                } else {
                    Ok(v)
                }
            });
            parts = match r {
                Ok(v) => {
                    served = ids.len();
                    ids.iter().copied().zip(v.chunks_exact(h.len()).map(<[f32]>::to_vec)).collect()
                }
                Err(e) => {
                    card.fail(&format!("layer {li}: {e}"));
                    if plant(2) {
                        ids.iter().map(|&e| (e, vec![0.0; h.len()])).collect()
                    } else {
                        self.experts_here(moe, &theirs, h)
                    }
                }
            };
        }
        parts.extend(mine.unwrap_or_else(|| if ours.is_empty() { Vec::new() } else { self.experts_here(moe, &ours, h) }));
        if let Some(t) = asked.filter(|_| !plant(14)) {
            card.spend(t.elapsed().as_nanos() as u64, picks.len());
        }
        card.count(li, &picks, served);
        if let Err(e) = sum_in_order(&picks, |e| parts.iter().find(|p| p.0 == e).map(|p| &p.1[..]), out) {
            // cannot happen with the lists above; if it does, the whole layer is computed again rather than answered with a hole in it
            card.fail(&format!("layer {li}: {e}"));
            self.moe_token_l(None, li, moe, h, out);
        }
    }

    /// Asks the card for one expert of every layer that has any and compares it with the float product of the bytes of the file. An error = do not use the card.
    pub(crate) fn expert_check(&self, side: &dyn Side, place: &Placement) -> Result<(), String> {
        let mm = &self.gguf.mmap[..];
        let h = sample_input(self.cfg.n_embd);
        for (li, ids) in place.layers.iter().enumerate() {
            let (Some(&e), Some(moe)) = (ids.first(), self.layers.get(li).and_then(|l| l.moe.as_ref())) else { continue };
            let got = side.run(li, &[e], &h, &mut || {})?;
            let off = far_from(&got, &self.expert_float(mm, &moe.experts[e], &h))?;
            if off > CARD_TOL {
                return Err(format!("expert {e} of layer {li} is wrong on the card (off by {off:.1e} of the largest value)"));
            }
        }
        Ok(())
    }

    /// One expert in float, straight from the bytes of the file.
    fn expert_float(&self, mm: &[u8], x: &Expert, h: &[f32]) -> Vec<f32> {
        let mul = |t: &Tensor, v: &[f32]| (0..t.rows).into_par_iter().map(|r| dot_row(t.dtype, &mm[t.off + r * t.row_bytes..t.off + (r + 1) * t.row_bytes], v)).collect::<Vec<f32>>();
        let (mut g, u) = (mul(&x.gate, h), mul(&x.up, h));
        silu_mul(&mut g, &u);
        mul(&x.down, &g)
    }

    /// Times one expert on each side (medians of a dozen short rounds, a tenth of a second or so; run inside the pool of the engine) and says how many picks of a layer the card
    /// should take. Done once, at the load: afterwards the number is fixed.
    pub(crate) fn expert_times(&self, side: &dyn Side, place: &Placement) -> Result<Timed, String> {
        let used = self.cfg.n_expert_used;
        let many = place.layers.iter().map(Vec::len).max().unwrap_or(0).min(used);
        let layers: Vec<usize> = (0..place.layers.len()).filter(|&l| place.layers[l].len() >= many).collect();
        if many == 0 {
            return Err("no expert is on the card".into());
        }
        let h = sample_input(self.cfg.n_embd);
        side.warm_up();
        let (mut a, mut b, mut c) = (Vec::new(), Vec::new(), Vec::new());
        for round in 0..16 {
            let li = layers[round % layers.len()];
            let Some(moe) = &self.layers[li].moe else { continue };
            let have = &place.layers[li];
            // other experts in every round, so that no cache holds them
            let ids: Vec<usize> = (0..many).map(|i| have[(round * many + i) % have.len()]).collect();
            let t = std::time::Instant::now();
            side.run(li, &ids, &h, &mut || {})?;
            let t_many = t.elapsed().as_secs_f64() * 1e3;
            let t = std::time::Instant::now();
            side.run(li, &ids[..1], &h, &mut || {})?;
            let t_one = t.elapsed().as_secs_f64() * 1e3;
            let mine: Vec<(usize, f32)> = (0..used.min(moe.experts.len())).map(|i| ((round * used + i) % moe.experts.len(), 1.0)).collect();
            let t = std::time::Instant::now();
            std::hint::black_box(self.experts_here(moe, &mine, &h));
            let t_cpu = t.elapsed().as_secs_f64() * 1e3 / mine.len() as f64;
            if round >= 4 {
                a.push(t_many);
                b.push(t_one);
                c.push(t_cpu);
            }
        }
        let mid = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v.get(v.len() / 2).copied().unwrap_or(0.0)
        };
        let (t_many, t_one, cpu) = (mid(&mut a), mid(&mut b), mid(&mut c));
        let card = if many > 1 { ((t_many - t_one) / (many - 1) as f64).max(0.0) } else { t_one };
        let trip = (t_one - card).max(0.0);
        let one = ExpertMs { cpu, card };
        Ok(Timed { one, trip, most: share(one, trip, used) })
    }
}

/// How far a value of the card may be from the float product, as a part of the largest value: the bound the measurement of a71 used. Both sides do the same float
/// arithmetic in another order; a wrong weight, a wrong expert or a missing row is off by far more.
pub(crate) const CARD_TOL: f32 = 1e-3;

/// The largest difference between `got` and `want`, as a part of the largest value of `want`.
fn far_from(got: &[f32], want: &[f32]) -> Result<f32, String> {
    let top = want.iter().fold(0f32, |a, v| a.max(v.abs()));
    if got.len() != want.len() || !got.iter().all(|v| v.is_finite()) {
        return Err("the card gave no usable values".into());
    }
    let off = want.iter().zip(got).fold(0f32, |a, (w, g)| a.max((w - g).abs()));
    Ok(if off == 0.0 { 0.0 } else { off / top })
}

/// A hidden vector for the check and the timing: values between -0.25 and 0.25 without a pattern.
fn sample_input(n: usize) -> Vec<f32> {
    crate::gpu::pack::gen_x(n, 9).into_iter().map(|v| v * 0.25).collect()
}

#[cfg(test)]
#[path = "expert_card_tests.rs"]
mod tests;
