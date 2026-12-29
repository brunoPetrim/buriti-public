//! The KV cache of the conversation that was left behind, kept in MEMORY (ROADMAP-PERFORMANCE P25). A session holds one
//! sequence: when a request of another chat (or a short one-off request, such as a translation) overwrites it, coming back to the
//! first chat would compute its whole history again. Here the rows that are about to be lost are copied aside first; a later request
//! that shares more with that copy than with the live cache takes the copy back (and the live rows go aside in its place).
//!
//! * Nothing is written to disk and nothing is encrypted: it is the same kind of data as the live KV cache, gone with the session.
//! * The output cannot change: rows are reused only for the leading TOKEN IDS that equal the new prompt, under the same adapter set
//!   (model and context are those of the session), and at least the last token is always computed. Batch == token by token, bit for
//!   bit, so a restored row equals a recomputed one.
//! * Only what `prefix_kv_rows` supports (plain KV, f16 or 8-bit blocks): CPU text requests; not recurrent or sliding-window models.
//! * At most ONE copy per session, at most `MAX_BYTES`, and none when free memory is short. `BURITI_NO_CHAT_STASH=1` turns it off.

use super::model::Session;

/// Fewer lost tokens than this are simply computed again.
const MIN_LOST: usize = 256;
/// The copy is taken back only when it saves at least this many tokens over the live cache.
const MIN_GAIN: usize = 64;
const MAX_BYTES: usize = 256 << 20;

/// The rows set aside.
pub(crate) struct Stash {
    tokens: Vec<u32>,
    /// 16-bit units per position of every KV tensor (`prefix_kv_rows`)
    rows: Vec<usize>,
    data: Vec<u8>,
    lora_key: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct Limits {
    pub min_lost: usize,
    pub min_gain: usize,
    pub max_bytes: usize,
}

#[cfg(test)]
thread_local! {
    static TEST_LIMITS: std::cell::Cell<Option<Limits>> = const { std::cell::Cell::new(None) };
    static LAST_RESTORED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Small thresholds for the tests with synthetic models (this thread only).
#[cfg(test)]
pub(crate) fn test_limits(l: Option<Limits>) {
    TEST_LIMITS.with(|c| c.set(l));
}

/// Tokens the last `switch` of this thread took back.
#[cfg(test)]
pub(crate) fn last_restored() -> usize {
    LAST_RESTORED.with(|c| c.get())
}

fn limits() -> Limits {
    #[cfg(test)]
    if let Some(l) = TEST_LIMITS.with(|c| c.get()) {
        return l;
    }
    Limits { min_lost: MIN_LOST, min_gain: MIN_GAIN, max_bytes: MAX_BYTES }
}

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A30_STASH=<n>`.
fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        std::env::var("BURITI_PLANT_A30_STASH").ok().and_then(|v| v.parse::<u8>().ok()) == Some(n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

fn off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("BURITI_NO_CHAT_STASH").is_some_and(|v| !v.is_empty() && v != "0"))
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Call before the prefix of `prompt` is reused (CPU, text only). Returns how many positions came back from the copy (0 = the
/// live cache is left as it was; its rows may have been copied aside).
pub(crate) fn switch(sess: &mut Session, prompt: &[u32], lora_key: u64) -> usize {
    #[cfg(test)]
    LAST_RESTORED.with(|c| c.set(0));
    if off() {
        return 0;
    }
    let Some(rows) = sess.prefix_kv_rows() else { return 0 };
    let l = limits();
    let intact = sess.cache_owner == 1 && sess.img_key == 0 && sess.spans.is_empty() && sess.tokens.len() <= sess.ctx();
    let ours = intact && sess.lora_key == lora_key; // under another adapter set (a70) all of the live cache is lost
    let have = if ours { common(&sess.tokens, prompt) } else { 0 };
    let usable = prompt.len().saturating_sub(1);
    let old = sess.stash.take();
    let from_old = old
        .as_deref()
        .filter(|o| o.rows == rows && (o.lora_key == lora_key || plant(3) || super::lora::plant70(13)))
        .map(|o| if plant(1) { o.tokens.len().min(usable) } else { common(&o.tokens, prompt).min(usable) })
        .filter(|&n| n >= have.min(usable) + l.min_gain);
    let lost = sess.tokens.len().saturating_sub(have);
    // Another conversation's copy is replaced only by a real switch (more lost than kept), by a swap, or by a newer copy of the same
    // conversation: a regenerated or edited tail must not throw the other chat away. A request with other adapters does not either: the
    // copy it finds goes only in a swap.
    let may_replace = plant(4) || (ours && lost > have) || from_old.is_some() || old.as_deref().is_none_or(|o| common(&o.tokens, &sess.tokens) * 2 > o.tokens.len());
    let fresh = if intact && lost >= l.min_lost && may_replace && !plant(5) { copy_of(sess, &rows, sess.lora_key, l.max_bytes) } else { None };
    let mut taken = 0;
    if let (Some(n), Some(o)) = (from_old, old.as_deref()) {
        // keep positions 0..n of every tensor
        let saved = o.tokens.len();
        let mut data = Vec::with_capacity(rows.iter().map(|r| r * n * 2).sum());
        let mut from = 0usize;
        for &r in &rows {
            data.extend_from_slice(&o.data[from..from + r * n * 2]);
            from += r * if plant(2) { n } else { saved } * 2;
        }
        if sess.prefix_kv_import(&rows, n, &data) {
            sess.tokens = prompt[..n].to_vec();
            sess.cache_owner = 1;
            sess.lora_key = lora_key;
            sess.img_key = 0;
            sess.spans.clear();
            taken = n;
        }
    }
    sess.stash = match fresh {
        Some(f) => Some(f),
        None if taken > 0 => None, // consumed
        None => old,
    };
    #[cfg(test)]
    LAST_RESTORED.with(|c| c.set(taken));
    taken
}

fn copy_of(sess: &Session, rows: &[usize], lora_key: u64, max_bytes: usize) -> Option<Box<Stash>> {
    let n = sess.tokens.len();
    let size = rows.iter().sum::<usize>().checked_mul(n)?.checked_mul(2)?;
    if size > max_bytes {
        return None;
    }
    // the copy stays in memory: not on a machine that is short of it
    if size > 32 << 20 && crate::embeddings::measure_ram().1.is_some_and(|free_mb| free_mb < ((size >> 20) as u64) * 4 + 1024) {
        return None;
    }
    Some(Box::new(Stash { tokens: sess.tokens.clone(), rows: rows.to_vec(), data: sess.prefix_kv_export(rows, n), lora_key }))
}

#[cfg(test)]
mod tests {
    use super::super::model::lora_tests::*;
    use super::super::*;
    use super::{last_restored, switch, test_limits, Limits};

    fn greedy() -> Sampling {
        Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
    }

    fn go(model: &Model, sess: &mut Session, prompt: &[u32]) -> String {
        let (tx, mut rx) = mpsc::channel::<Bytes>(256);
        run(model, sess, prompt.to_vec(), 6, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
        drop(tx);
        let mut out = String::new();
        while let Ok(b) = rx.try_recv() {
            out.push_str(&String::from_utf8_lossy(&b));
        }
        crate::native::norm_cached(out)
    }

    /// The same with the 8-bit KV cache: the copy is of the blocks, so nothing is quantized twice.
    #[test]
    fn going_back_works_with_the_8_bit_cache_too() {
        test_limits(Some(SMALL));
        let m = model_hd32("llama");
        assert!(m.set_kv_type("q8_0"), "the synthetic model must be able to use the 8-bit cache");
        let mut s = m.new_session(128);
        assert!(s.kv_is_q8());
        go(&m, &mut s, &chat(1, 40));
        let a = s.tokens.clone();
        go(&m, &mut s, &chat(2, 20));
        assert!(same_as_new(&m, &mut s, &follow_up(&a)), "back to A differs from a new session");
        assert_eq!(LAST.with(|c| c.get()), a.len());
        test_limits(None);
    }

    #[test]
    fn a70_kvq4_going_back_works_with_the_4_bit_cache_too() {
        test_limits(Some(SMALL));
        let m = model_hd32("llama");
        assert!(m.set_kv_type("q4_0"), "the synthetic model must be able to use the 4-bit cache");
        let mut s = m.new_session(128);
        go(&m, &mut s, &chat(1, 40));
        let a = s.tokens.clone();
        go(&m, &mut s, &chat(2, 20));
        assert!(s.kv_kind().name() == "q4_0" && same_as_new(&m, &mut s, &follow_up(&a)), "back to A differs from a new session");
        assert_eq!(LAST.with(|c| c.get()), a.len());
        test_limits(None);
    }

    fn model(arch: &str) -> Model {
        let files = Files::new("stash");
        let p = files.path("m.gguf");
        write_base(&base_weights(arch, 7), Q8_0, arch, &p);
        Model::load_with(&p, false).unwrap()
    }

    fn chat(seed: u32, n: u32) -> Vec<u32> {
        (0..n).map(|i| 4 + (i * 7 + seed * 13 + (i * i) % 11) % 250).collect()
    }

    fn follow_up(tokens: &[u32]) -> Vec<u32> {
        let mut p = tokens.to_vec();
        p.extend([9, 17, 33, 65, 129, 201, 5, 6]);
        p
    }

    /// Runs `p` in `s` and in a new session; text, tokens, logit bits and KV bytes must be equal.
    fn same_as_new(m: &Model, s: &mut Session, p: &[u32]) -> bool {
        let got = go(m, s, p);
        let restored = last_restored();
        let mut cold = m.new_session(128);
        let want = go(m, &mut cold, p);
        LAST.with(|c| c.set(restored));
        let rows = cold.prefix_kv_rows().unwrap();
        got == want && s.tokens == cold.tokens && bits(&s.logits).eq(bits(&cold.logits)) && s.prefix_kv_export(&rows, s.tokens.len()) == cold.prefix_kv_export(&rows, cold.tokens.len())
    }

    thread_local! {
        /// tokens restored by the run under test in the last `same_as_new`
        static LAST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    const SMALL: Limits = Limits { min_lost: 8, min_gain: 4, max_bytes: 1 << 20 };

    #[test]
    fn going_back_to_the_previous_chat_reuses_it_and_gives_the_same_output() {
        for arch in ["qwen2", "llama"] {
            test_limits(Some(SMALL));
            let m = model(arch);
            let mut s = m.new_session(128);
            go(&m, &mut s, &chat(1, 40));
            let a = s.tokens.clone();
            go(&m, &mut s, &chat(2, 20));
            let b = s.tokens.clone();
            assert!(same_as_new(&m, &mut s, &follow_up(&a)), "{arch}: back to A differs from a new session");
            assert_eq!(LAST.with(|c| c.get()), a.len(), "{arch}: the whole of chat A comes back");
            assert!(same_as_new(&m, &mut s, &follow_up(&b)), "{arch}: back to B differs");
            assert_eq!(LAST.with(|c| c.get()), b.len(), "{arch}: chat B went aside when A came back");
            test_limits(None);
        }
    }

    #[test]
    fn an_edited_message_takes_back_only_the_shared_start() {
        test_limits(Some(SMALL));
        let m = model("qwen2");
        let mut s = m.new_session(128);
        go(&m, &mut s, &chat(1, 40));
        let a = s.tokens.clone();
        go(&m, &mut s, &chat(2, 20));
        let mut p = a[..25].to_vec();
        p.extend([200, 3, 77, 90, 111]);
        assert!(same_as_new(&m, &mut s, &p), "partial restore differs from a new session");
        assert_eq!(LAST.with(|c| c.get()), 25);
        test_limits(None);
    }

    #[test]
    fn a_rewritten_tail_keeps_the_other_chat_and_another_adapter_set_gets_nothing() {
        test_limits(Some(SMALL));
        let m = model("llama");
        let mut s = m.new_session(128);
        go(&m, &mut s, &chat(1, 30));
        let a = s.tokens.clone();
        go(&m, &mut s, &chat(2, 40));
        // regenerate: chat B loses its tail (more than min_lost) but keeps most of itself
        let mut p = s.tokens[..34].to_vec();
        p.extend([200, 3, 77]);
        assert!(same_as_new(&m, &mut s, &p));
        assert_eq!(switch(&mut s, &follow_up(&a), m.lora_key() ^ 1), 0, "a copy made under another adapter set is never used");
        assert!(same_as_new(&m, &mut s, &follow_up(&a)), "back to A differs");
        assert_eq!(LAST.with(|c| c.get()), a.len(), "chat A survived the regenerate of chat B");
        test_limits(None);
    }

    #[test]
    fn nothing_is_kept_over_the_size_limit() {
        test_limits(Some(Limits { max_bytes: 16, ..SMALL }));
        let m = model("qwen2");
        let mut s = m.new_session(128);
        go(&m, &mut s, &chat(1, 40));
        let a = s.tokens.clone();
        go(&m, &mut s, &chat(2, 20));
        assert!(same_as_new(&m, &mut s, &follow_up(&a)));
        assert_eq!(LAST.with(|c| c.get()), 0);
        test_limits(None);
    }
}
