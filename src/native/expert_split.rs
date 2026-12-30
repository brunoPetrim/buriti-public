//! The parts of a split of a mixture of experts BY EXPERT between the card and the processor that are right whatever the measurement says
//! (ROADMAP item 153, round a71): which experts live on the card, how the picks of a token are divided, the sum in expert order, and the time
//! rule that says when a layer gains. The engine uses them through `expert_card.rs` (a72, off by default); `expert_split_tests.rs` measured one layer first.
//!
//! The idea (the busiest experts stay in the memory of the card, ranked again for every conversation, while the processor computes the others at the
//! same time) is the one of LocalMaxxer (MIT, github.com/LocalMaxxer/LocalMaxxer, revision 9e79fe7884d0c8d0e74fcb51e85db691d7022f88), read in
//! `engine/src/gmodel.rs` (`trade`, `serve_zs`). No code was copied. Two things of that program are NOT done here on purpose, because they change the
//! answer: its router prefers experts that are already on the card (`route_biased` in `engine/src/model.rs`, `LMX_CBIAS` 0.2 by default), and
//! some answers of the processor are added layers later than they belong (`write_late`). Here an expert is computed where it is, or not at all: the
//! router alone chooses, and a missing part is an error.
//!
//! An expert on the card is computed with float activations and one on the processor with int8 activations, so the answer depends (within the usual
//! rounding noise) on where each expert lives. `expert_card.rs` keeps one placement for as long as the model is loaded.

#![allow(dead_code)] // `break_even_trip` and the replacement of a placement (`now`) serve the measurement and the tests only

use super::expert_load::Load;

/// Planted bugs of the a71 tests (`BURITI_PLANT_A71_EXPERT=n`, test builds only): 1 the memory limit is ignored; 2 a tie goes to the higher expert;
/// 3 the parts are added in the opposite order; 4 a missing part is skipped; 5 an expert on the card has no advantage over a newcomer; 6 the switch
/// is on by default; 7 the picks of the card lose their weight; 8 the break-even forgets that the processor still has its own share.
fn plant(_n: u32) -> bool {
    #[cfg(test)]
    let on = std::env::var("BURITI_PLANT_A71_EXPERT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(_n);
    #[cfg(not(test))]
    let on = false;
    on
}

/// `BURITI_EXPERT_SPLIT=1` (environment only, never from the web page). Off by default; `expert_start.rs` asks this first.
pub(crate) fn enabled() -> bool {
    switch(std::env::var("BURITI_EXPERT_SPLIT").ok().as_deref())
}

fn switch(v: Option<&str>) -> bool {
    match v {
        None => plant(6),
        Some(v) => v == "1",
    }
}

/// Which experts are on the card: per layer, the expert numbers in rising order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Placement {
    pub layers: Vec<Vec<usize>>,
    pub bytes: u64,
}

impl Placement {
    pub(crate) fn has(&self, layer: usize, expert: usize) -> bool {
        self.layers.get(layer).is_some_and(|l| l.binary_search(&expert).is_ok())
    }

    /// The part of the calls in `load` that the card would have served (0 without calls).
    pub(crate) fn hit_share(&self, load: &Load) -> f64 {
        let (mut hits, mut all) = (0u64, 0u64);
        for (li, l) in load.layers.iter().enumerate() {
            for (e, &n) in l.experts.iter().enumerate() {
                all += n;
                if self.has(li, e) {
                    hits += n;
                }
            }
        }
        if all == 0 {
            0.0
        } else {
            hits as f64 / all as f64
        }
    }
}

/// The experts with the most calls per byte that fit in `limit` bytes. `expert_bytes[l]` is the size of ONE expert of layer `l` on the card (0 = the layer has
/// none to offer). An expert already on the card (`now`) counts half as much again, so that two experts of almost equal use do not change places at
/// every conversation (each change is an upload). An expert that was never called is not brought in, but one that is there stays while there is
/// room. The result depends only on the arguments: ties go to the lower layer, then to the lower expert.
pub(crate) fn choose(load: &Load, expert_bytes: &[u64], limit: u64, now: Option<&Placement>) -> Placement {
    struct Cand {
        layer: usize,
        expert: usize,
        score: u128,
        bytes: u64,
    }
    let mut cands = Vec::new();
    for (layer, l) in load.layers.iter().enumerate() {
        let bytes = expert_bytes.get(layer).copied().unwrap_or(0);
        if bytes == 0 {
            continue;
        }
        for (expert, &n) in l.experts.iter().enumerate() {
            let here = now.is_some_and(|p| p.has(layer, expert));
            if n > 0 || here {
                let times = if here && !plant(5) { 3 } else { 2 };
                cands.push(Cand { layer, expert, score: n as u128 * times, bytes });
            }
        }
    }
    // score / bytes, compared without a division
    cands.sort_by(|a, b| {
        let by_use = (b.score * a.bytes as u128).cmp(&(a.score * b.bytes as u128)).then(a.layer.cmp(&b.layer));
        by_use.then(if plant(2) { b.expert.cmp(&a.expert) } else { a.expert.cmp(&b.expert) })
    });
    let mut out = Placement { layers: vec![Vec::new(); load.layers.len()], bytes: 0 };
    for c in cands {
        // an expert that does not fit is passed over: a smaller one of another layer may still fit
        if limit.saturating_sub(out.bytes) >= c.bytes || plant(1) {
            out.layers[c.layer].push(c.expert);
            out.bytes += c.bytes;
        }
    }
    out.layers.iter_mut().for_each(|l| l.sort_unstable());
    out
}

/// The picks of a token (expert, weight) divided into those of the card and those of the processor. At most `most` go to the card: more would only make the
/// processor wait (`best_share`). Both lists keep the order of the picks.
pub(crate) fn divide(picks: &[(usize, f32)], place: &Placement, layer: usize, most: usize) -> (Vec<(usize, f32)>, Vec<(usize, f32)>) {
    let (mut card, mut cpu) = (Vec::new(), Vec::new());
    for &(e, w) in picks {
        if card.len() < most && place.has(layer, e) {
            card.push((e, if plant(7) { 1.0 } else { w }));
        } else {
            cpu.push((e, w));
        }
    }
    (card, cpu)
}

/// `out` = the weighted sum of the experts in rising expert number, whatever the order in which they were computed: the same additions as
/// `Model::moe_token`, so the same bits when the parts have the same bits. `part(e)` gives the output of expert `e`. A part that is missing or has another
/// length, or an expert picked twice, is an error: nothing is ever left out of the sum in silence (`out` is then not usable).
pub(crate) fn sum_in_order<'a>(picks: &[(usize, f32)], part: impl Fn(usize) -> Option<&'a [f32]>, out: &mut [f32]) -> Result<(), String> {
    let mut order = picks.to_vec();
    order.sort_by_key(|p| p.0);
    if let Some(w) = order.windows(2).find(|w| w[0].0 == w[1].0) {
        return Err(format!("expert {} was picked twice", w[0].0));
    }
    if plant(3) {
        order.reverse();
    }
    out.fill(0.0);
    for (e, w) in order {
        let d = match part(e) {
            Some(d) if d.len() == out.len() => d,
            Some(d) => return Err(format!("expert {e} gave {} values instead of {}", d.len(), out.len())),
            None if plant(4) => continue,
            None => return Err(format!("the output of expert {e} is missing")),
        };
        for (o, d) in out.iter_mut().zip(d) {
            *o += w * d;
        }
    }
    Ok(())
}

/// What one expert costs in milliseconds on each side.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ExpertMs {
    pub cpu: f64,
    pub card: f64,
}

/// How many of the `used` experts of a layer the card should take when `hits` of them are there, and the time of the layer without the trip: both sides work
/// at the same time and the slower one decides. (0, all on the processor) without hits.
pub(crate) fn best_share(ms: ExpertMs, used: usize, hits: usize) -> (usize, f64) {
    let mut best = (0, used as f64 * ms.cpu);
    for g in 1..=hits.min(used) {
        let cpu = if plant(8) { 0.0 } else { (used - g) as f64 * ms.cpu };
        let t = (g as f64 * ms.card).max(cpu);
        if t < best.1 {
            best = (g, t);
        }
    }
    best
}

/// The longest trip to the card and back (milliseconds per layer, all of it added to the layer) that still leaves the split as fast as the processor alone.
/// This is the careful reading: the part of the trip that runs while the processor computes costs less than that.
pub(crate) fn break_even_trip(ms: ExpertMs, used: usize, hits: usize) -> f64 {
    used as f64 * ms.cpu - best_share(ms, used, hits).1
}

#[cfg(test)]
mod tests {
    use super::super::expert_load::Layer;
    use super::*;

    fn load(rows: &[&[u64]]) -> Load {
        Load { layers: rows.iter().map(|r| Layer { tokens: 1, experts: r.to_vec() }).collect() }
    }

    #[test]
    fn a71_expert_choice_keeps_the_limit_and_takes_the_most_used_per_byte() {
        let l = load(&[&[5, 1, 9, 0], &[7, 7, 2, 0]]);
        // calls per byte: 0.9 (layer 0, expert 2), 0.58 twice (layer 1, experts 0 and 1), 0.5 (layer 0, expert 0). After 10 + 12 bytes the second
        // expert of layer 1 no longer fits in 32, the smaller one of layer 0 does.
        let p = choose(&l, &[10, 12], 32, None);
        assert_eq!(p, Placement { layers: vec![vec![0, 2], vec![0]], bytes: 32 });
        assert_eq!(p.hit_share(&l), 21.0 / 31.0);
        assert_eq!(choose(&l, &[10, 12], 9, None).bytes, 0, "nothing fits");
        let all = choose(&l, &[10, 12], u64::MAX, None);
        assert_eq!(all.layers, vec![vec![0, 1, 2], vec![0, 1, 2]], "an expert that nobody called is not brought in");
        assert_eq!(choose(&l, &[0, 12], 100, None).layers[0], Vec::<usize>::new(), "a layer without a size offers nothing");
        assert_eq!(choose(&Load::default(), &[], 100, None), Placement::default());
        assert_eq!(Placement::default().hit_share(&Load::default()), 0.0);
    }

    #[test]
    fn a71_expert_choice_does_not_swap_for_a_small_difference() {
        let now = Placement { layers: vec![vec![0]], bytes: 10 };
        assert_eq!(choose(&load(&[&[10, 12, 0]]), &[10], 10, Some(&now)).layers, vec![vec![0]], "12 calls against 10 are not worth an upload");
        assert_eq!(choose(&load(&[&[10, 16, 0]]), &[10], 10, Some(&now)).layers, vec![vec![1]], "16 against 10 are");
        assert_eq!(choose(&load(&[&[0, 1, 0]]), &[10], 20, Some(&now)).layers, vec![vec![0, 1]], "an expert that is there stays while there is room");
    }

    #[test]
    fn a71_expert_picks_are_divided_without_losing_any() {
        let p = Placement { layers: vec![vec![], vec![1, 4, 6]], bytes: 3 };
        let picks = [(1, 0.5), (2, 0.25), (4, 0.125), (6, 0.0625)];
        assert_eq!(divide(&picks, &p, 1, 8), (vec![(1, 0.5), (4, 0.125), (6, 0.0625)], vec![(2, 0.25)]));
        assert_eq!(divide(&picks, &p, 1, 2), (vec![(1, 0.5), (4, 0.125)], vec![(2, 0.25), (6, 0.0625)]), "what the card should not take goes to the processor");
        assert_eq!(divide(&picks, &p, 0, 8).1, picks.to_vec());
        assert_eq!(divide(&picks, &p, 9, 8).1, picks.to_vec(), "a layer that the placement does not know");
    }

    #[test]
    fn a71_expert_sum_refuses_what_is_missing() {
        let one = [1.0f32, 2.0];
        let mut out = [9.0f32; 2];
        assert_eq!(sum_in_order(&[(3, 0.5)], |_| Some(&one[..]), &mut out), Ok(()));
        assert_eq!(out, [0.5, 1.0], "what was in the output before is not part of the sum");
        // 1e8 - 1e8 + 1 is 1 in the order of the experts and 0 in the opposite one, however the picks arrive
        let v = [[1e8f32], [-1e8], [1.0]];
        let mut s = [0.0f32];
        assert_eq!(sum_in_order(&[(2, 1.0), (0, 1.0), (1, 1.0)], |e| v.get(e).map(|x| &x[..]), &mut s), Ok(()));
        assert_eq!(s, [1.0]);
        assert!(sum_in_order(&[(3, 0.5), (5, 0.5)], |e| (e == 3).then_some(&one[..]), &mut out).is_err(), "a missing expert must not be skipped");
        assert!(sum_in_order(&[(3, 0.5)], |_| Some(&one[..1]), &mut out).is_err());
        assert!(sum_in_order(&[(3, 0.5), (3, 0.5)], |_| Some(&one[..]), &mut out).is_err());
    }

    #[test]
    fn a71_expert_break_even_by_hand() {
        let ms = ExpertMs { cpu: 0.3, card: 0.2 };
        let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
        // 8 used: with 5 on the card max(1.0, 0.9) = 1.0 against 2.4 on the processor alone
        let (g, t) = best_share(ms, 8, 8);
        assert!(g == 5 && near(t, 1.0), "{g} {t}");
        assert!(near(break_even_trip(ms, 8, 8), 1.4));
        // only 3 of them are on the card: the processor still has 5, 1.5 ms
        let (g, t) = best_share(ms, 8, 3);
        assert!(g == 3 && near(t, 1.5), "{g} {t}");
        assert!(near(break_even_trip(ms, 8, 3), 0.9));
        assert_eq!(best_share(ms, 8, 0).0, 0);
        assert_eq!(break_even_trip(ms, 8, 0), 0.0);
        // a very slow card can never gain
        assert_eq!(break_even_trip(ExpertMs { cpu: 0.3, card: 3.0 }, 8, 8), 0.0);
    }

    #[test]
    fn a71_expert_split_is_off_unless_asked() {
        assert!(!switch(None) && !switch(Some("")) && !switch(Some("0")) && !switch(Some("yes")));
        assert!(switch(Some("1")));
    }
}
