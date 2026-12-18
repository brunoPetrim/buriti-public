//! Memory plan for keeping several chat models resident at once (opt-in; the default stays ONE resident model).
//!
//! This is the pure decision: given what is loaded, what each model costs, what the machine has and one request, it says
//! keep / unload / refuse. It touches no engine and no lock. The caller (not wired yet, see the A21 report) must hold the
//! `v1_swap` state while it applies a plan, and must mark a slot `busy` for the whole life of a request (the `idle::Busy` guard).
//!
//! Rules (each one has a test):
//! - a model that is already resident is a hit: nothing is unloaded;
//! - a model with a request in progress is never unloaded; if it is in the way the answer is `Refuse(Busy)`, never a swap;
//! - the number of resident models after the load never exceeds `max_resident` (1 = the legacy single slot, clamped to 1..=MAX);
//! - victims are the least recently used idle models; a model pinned by `keep_alive: -1` is only evictable in the legacy
//!   single-slot mode, where an explicit model switch has always replaced it;
//! - memory: the sum of the resident models plus the new one must fit in total RAM minus the system margin
//!   (`fit::system_margin_mb`), and the new one must fit in the RAM free now plus what the victims give back;
//! - all or nothing: if the request cannot fit even after evicting every allowed victim, NOTHING is unloaded and the plan is a refusal
//!   with a message that says what is needed and what is there.
#![allow(dead_code)]

pub const MAX_RESIDENT: usize = 4;
/// Room left over the free RAM, as in `fit::usable_ram_mb`.
const FREE_ROOM_MB: f64 = 512.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub id: String,
    /// weights + KV + overhead as `fit::fit` computes them (`FitResult::needed_mb`)
    pub mb: u64,
    /// a request is running on it now
    pub busy: bool,
    /// `keep_alive: -1`
    pub pinned: bool,
    /// larger = used more recently (a monotonic counter or seconds)
    pub last_used: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Want {
    pub id: String,
    pub mb: u64,
}

#[derive(Clone, Debug)]
pub struct Budget {
    pub ram_total_mb: u64,
    /// RAM free now (`None` = unknown: only the total is checked)
    pub ram_available_mb: Option<u64>,
    /// the opt-in setting; 0 or 1 = one resident model (default)
    pub max_resident: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// every model in the way has a request in progress
    Busy,
    /// would not fit in memory even after unloading everything allowed
    NoFit,
    /// the model alone is larger than the usable memory
    TooBig,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Plan {
    /// already loaded: use it, change nothing
    Hit,
    /// load it after unloading `unload` (ids, in unload order; may be empty)
    Load { unload: Vec<String> },
    Refuse { why: Refusal, message: String },
}

fn planted(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A21_RESIDENCY").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

pub fn clamp_max(n: usize) -> usize {
    n.clamp(1, MAX_RESIDENT)
}

fn usable_total_mb(b: &Budget) -> f64 {
    let t = b.ram_total_mb as f64;
    (t - crate::fit::system_margin_mb(t)).max(0.0)
}

pub fn plan(loaded: &[Slot], want: &Want, b: &Budget) -> Plan {
    if loaded.iter().any(|s| s.id == want.id) {
        return Plan::Hit;
    }
    let max = clamp_max(b.max_resident);
    let total_budget = usable_total_mb(b);
    if want.mb as f64 > total_budget {
        return Plan::Refuse {
            why: Refusal::TooBig,
            message: format!("Model {} needs {} MB but only {} MB of RAM can be used on this machine.", want.id, want.mb, total_budget as u64),
        };
    }
    if let Some(unload) = search(loaded, want, b, max, total_budget, false) {
        return Plan::Load { unload };
    }
    // Would it work if the busy models could leave? Then they are the only obstacle.
    if search(loaded, want, b, max, total_budget, true).is_some() {
        return Plan::Refuse {
            why: Refusal::Busy,
            message: format!("Cannot load {} now: a loaded model is answering a request. Try again when it finishes.", want.id),
        };
    }
    let used: u64 = loaded.iter().map(|s| s.mb).sum();
    Plan::Refuse {
        why: Refusal::NoFit,
        message: format!(
            "Not enough memory to load {} ({} MB) next to the models that must stay ({} MB held, {} MB usable). Unload a model first: no model was unloaded.",
            want.id, want.mb, used, total_budget as u64
        ),
    }
}

/// The eviction search: the ids to unload (LRU first), or None if nothing allowed makes room. All or nothing.
fn search(loaded: &[Slot], want: &Want, b: &Budget, max: usize, total_budget: f64, allow_busy: bool) -> Option<Vec<String>> {
    let legacy = max == 1;
    // Victim order: least recently used first (the planted bug reverses it); busy ones are never candidates unless asked.
    let mut cand: Vec<&Slot> = loaded.iter().filter(|s| (!s.busy || allow_busy || planted(1)) && (legacy || !s.pinned)).collect();
    cand.sort_by_key(|s| s.last_used);
    if planted(2) {
        cand.reverse();
    }
    let mut kept: Vec<&Slot> = loaded.iter().collect();
    let mut unload: Vec<String> = Vec::new();
    let mut next = 0usize;
    loop {
        let count_ok = kept.len() < max;
        let used: u64 = kept.iter().map(|s| s.mb).sum();
        let total_ok = (used + want.mb) as f64 <= total_budget || planted(3);
        let free_ok = match b.ram_available_mb {
            None => true,
            Some(a) => {
                let given_back: u64 = loaded.iter().filter(|s| unload.contains(&s.id)).map(|s| s.mb).sum();
                want.mb as f64 <= (a + given_back) as f64 - FREE_ROOM_MB
            }
        };
        if count_ok && total_ok && free_ok {
            return Some(unload);
        }
        match cand.get(next) {
            Some(v) => {
                next += 1;
                kept.retain(|s| s.id != v.id);
                unload.push(v.id.clone());
            }
            None => break, // nothing else may be unloaded: all or nothing, the partial list is dropped
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slot(id: &str, mb: u64, last: u64) -> Slot {
        Slot { id: id.into(), mb, busy: false, pinned: false, last_used: last }
    }
    fn want(id: &str, mb: u64) -> Want {
        Want { id: id.into(), mb }
    }
    // 16 GB machine: margin = max(15%, min(2048, 40%)) = 2457.6 -> usable 13926
    fn b(max: usize) -> Budget {
        Budget { ram_total_mb: 16384, ram_available_mb: Some(12000), max_resident: max }
    }

    #[test]
    fn hit_changes_nothing() {
        let l = vec![slot("a", 3000, 1)];
        assert_eq!(plan(&l, &want("a", 3000), &b(1)), Plan::Hit);
    }

    #[test]
    fn default_is_one_resident_and_the_old_one_is_unloaded() {
        let l = vec![slot("a", 3000, 1)];
        assert_eq!(plan(&l, &want("b", 3000), &b(1)), Plan::Load { unload: vec!["a".into()] });
        assert_eq!(plan(&l, &want("b", 3000), &b(0)), Plan::Load { unload: vec!["a".into()] }, "0 means one");
        assert_eq!(plan(&[], &want("b", 3000), &b(1)), Plan::Load { unload: vec![] });
    }

    #[test]
    fn two_resident_when_they_fit_and_lru_goes_first_at_the_limit() {
        let l = vec![slot("a", 3000, 5)];
        assert_eq!(plan(&l, &want("b", 3000), &b(2)), Plan::Load { unload: vec![] });
        let l = vec![slot("a", 3000, 9), slot("b", 3000, 2)];
        assert_eq!(plan(&l, &want("c", 3000), &b(2)), Plan::Load { unload: vec!["b".into()] }, "the least recently used leaves");
    }

    #[test]
    fn busy_model_is_never_unloaded() {
        let mut a = slot("a", 3000, 1);
        a.busy = true;
        let l = vec![a];
        match plan(&l, &want("b", 3000), &b(1)) {
            Plan::Refuse { why: Refusal::Busy, .. } => {}
            p => panic!("{p:?}"),
        }
        // with room for two, the busy one just stays
        let mut a = slot("a", 3000, 1);
        a.busy = true;
        assert_eq!(plan(&[a, slot("c", 3000, 0)], &want("b", 3000), &b(2)), Plan::Load { unload: vec!["c".into()] });
    }

    #[test]
    fn memory_limit_refuses_and_unloads_nothing() {
        // only 2000 MB free now: even after the idle 500 MB model leaves, 3000 MB do not fit
        let mut bd = b(2);
        bd.ram_available_mb = Some(2000);
        match plan(&[slot("small", 500, 2)], &want("n", 3000), &bd) {
            Plan::Refuse { why: Refusal::NoFit, message } => assert!(message.contains("no model was unloaded"), "{message}"),
            p => panic!("{p:?}"),
        }
    }

    #[test]
    fn total_budget_counts_every_resident() {
        // usable 13926: 9000 + 6000 does not fit with a 3-model limit, so the older idle one must leave (then 6000 + 6000 fits)
        let l = vec![slot("old", 9000, 1), slot("mid", 100, 2)];
        assert_eq!(plan(&l, &want("n", 6000), &b(3)), Plan::Load { unload: vec!["old".into()] });
    }

    #[test]
    fn too_big_alone_is_refused_with_its_own_reason() {
        match plan(&[], &want("huge", 20000), &b(1)) {
            Plan::Refuse { why: Refusal::TooBig, message } => assert!(message.contains("huge")),
            p => panic!("{p:?}"),
        }
    }

    #[test]
    fn free_ram_now_is_checked_and_victims_give_theirs_back() {
        let mut bd = b(2);
        bd.ram_available_mb = Some(2000);
        // 3000 MB wanted with 2000 free: refused when nothing can leave
        match plan(&[], &want("n", 3000), &bd) {
            Plan::Refuse { why: Refusal::NoFit, .. } => {}
            p => panic!("{p:?}"),
        }
        // the victim's 3000 MB come back: 2000 + 3000 - 512 >= 3000
        let l = vec![slot("a", 3000, 1), slot("z", 100, 2)];
        assert_eq!(plan(&l, &want("n", 3000), &bd), Plan::Load { unload: vec!["a".into()] });
    }

    #[test]
    fn pinned_is_protected_when_several_may_stay_but_not_in_single_mode() {
        let mut p = slot("p", 3000, 1);
        p.pinned = true;
        let l = vec![p.clone()];
        assert_eq!(plan(&l, &want("n", 3000), &b(1)), Plan::Load { unload: vec!["p".into()] });
        let l = vec![p, slot("o", 3000, 2)];
        assert_eq!(plan(&l, &want("n", 3000), &b(2)), Plan::Load { unload: vec!["o".into()] });
    }

    #[test]
    fn max_is_clamped() {
        assert_eq!(clamp_max(0), 1);
        assert_eq!(clamp_max(99), MAX_RESIDENT);
    }
}
