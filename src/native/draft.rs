//! Speculative decoding with a SECOND model (a draft model), built on the prompt-lookup machinery of `spec.rs`.
//!
//! A small model of the same vocabulary as the chat model runs ahead, greedily, and proposes up to `max` tokens; `run()` verifies
//! them with ONE batched pass of the chat model exactly as it verifies a prompt-lookup draft. The output is therefore IDENTICAL to
//! normal decoding for the same reason the lookup is (see the header of `spec.rs`): the draft is only a PREDICTION of the sampled
//! token, the sampler still draws one token per row in order, and a wrong guess only costs time. This file adds no new way to
//! get a different token; it is only a new SOURCE of drafts.
//!
//! The draft model has its own `Session` (its own KV cache, same context length as the chat model's). Each call to `propose` is
//! given the committed tokens (the prompt and everything generated so far, including the token just sampled): the session keeps the
//! common prefix with the tokens it already holds (`reusable_prefix`, the bookkeeping `run()` uses), prefills only the new tail and
//! then takes `max - 1` greedy single-token steps. Tokens it forwarded for the guess stay in its `tokens`, so after the chat model
//! accepts some of them the next call finds them as common prefix and only the rejected tail is recomputed.
//!
//! Only CPU text requests use it (`run()` already restricts speculation to those). A draft model that does not share the chat
//! model's vocabulary is refused at load (`compatible`), because token ids would mean different texts.

use std::cell::RefCell;
use std::path::Path;
use std::sync::{Arc, Mutex, TryLockError};

use super::model::{Model, Session};

/// A loaded draft source: a draft model with its own session, or the Gemma 4 MTP assistant (`gemma4_mtp.rs`: no session, it reads the chat model's cache).
pub(crate) struct DraftModel {
    src: Src,
}

enum Src {
    Lm { model: Model, sess: Mutex<Session> },
    Mtp(super::model::gemma4_mtp::Mtp),
}

impl DraftModel {
    /// Loads `path` as the draft model of `target` (which was loaded from `target_path` with context `ctx`).
    /// Errors are plain English text (the caller logs them and shows a note).
    pub(crate) fn load(path: &Path, target_path: &Path, target: &Model, ctx: usize) -> Result<DraftModel, String> {
        if same_file(path, target_path) {
            return Err("the draft model is the chat model itself".into());
        }
        let model = Model::load(path).map_err(|e| crate::errcode::english(&e))?;
        Self::new(model, target, ctx)
    }

    /// Wraps an already loaded model: vocabulary check, architecture check, a session of context `ctx` (the chat model's).
    pub(crate) fn new(model: Model, target: &Model, ctx: usize) -> Result<DraftModel, String> {
        compatible(target, &model)?;
        if !model.spec_supported() {
            return Err("this architecture cannot be a draft model (its state cannot be cut back after a rejected draft)".into());
        }
        if model.cfg.n_embd >= target.cfg.n_embd && model.cfg.n_layer >= target.cfg.n_layer {
            eprintln!("[native] the draft model is not smaller than the chat model; it will probably slow generation down");
        }
        let sess = Mutex::new(model.new_session(ctx.max(2)));
        Ok(DraftModel { src: Src::Lm { model, sess } })
    }

    /// Is `path` a Gemma 4 assistant (MTP) file? (header only)
    pub(crate) fn is_mtp_file(path: &Path) -> bool {
        super::model::gemma4_mtp::Mtp::is_file(path)
    }

    /// `load` for either kind of file: a `gemma4-assistant` file becomes the MTP source (the chat model must be Gemma 4), any other a draft model.
    pub(crate) fn load_any(path: &Path, target_path: &Path, target: &Model, ctx: usize) -> Result<DraftModel, String> {
        if !Self::is_mtp_file(path) {
            return Self::load(path, target_path, target, ctx);
        }
        if same_file(path, target_path) {
            return Err("the draft model is the chat model itself".into());
        }
        Ok(DraftModel { src: Src::Mtp(super::model::gemma4_mtp::Mtp::load(path, target)?) })
    }

    /// Wraps an already loaded assistant (tests).
    #[cfg(test)]
    pub(crate) fn from_mtp(m: super::model::gemma4_mtp::Mtp) -> DraftModel {
        DraftModel { src: Src::Mtp(m) }
    }

    /// Does this source read the chat model's cache (the Gemma 4 MTP assistant)?
    pub(crate) fn is_mtp(&self) -> bool {
        matches!(self.src, Src::Mtp(_))
    }

    /// `propose` for either source: the MTP assistant needs the chat model and its session (read only), a draft model only the text.
    pub(crate) fn propose_with(&self, target: &Model, tsess: &Session, committed: &[u32], max: usize) -> Vec<u32> {
        match &self.src {
            Src::Lm { .. } => self.propose(committed, max),
            Src::Mtp(m) => m.propose(target, tsess, committed, max),
        }
    }

    /// Up to `max` tokens that the draft model expects after `committed` (greedy). Empty when it has nothing to say: `max` is 0, the
    /// text fills the context, a token is outside the vocabulary, the session is busy with another request (never waits), or the
    /// draft model wants to end the text right away. The end-of-text tokens themselves are never proposed. Never panics.
    pub(crate) fn propose(&self, committed: &[u32], max: usize) -> Vec<u32> {
        let Src::Lm { model, sess: sess_m } = &self.src else { return Vec::new() };
        let mut sess = match sess_m.try_lock() {
            Ok(g) => g,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return Vec::new(),
        };
        let n = committed.len();
        let vocab = model.cfg.n_vocab;
        // the draft writes positions n .. n + want - 2 (the last proposed token is not forwarded): all of them must be inside the context
        let want = max.min(sess.ctx().saturating_sub(n + 1));
        if want == 0 || n == 0 || committed.iter().any(|&t| t as usize >= vocab) {
            return Vec::new();
        }
        // bring the KV cache in line with the committed text: keep the common prefix, prefill the rest (at least the last token is
        // always computed, to get its logits)
        let common = super::reusable_prefix(&mut sess, committed, false, None);
        let mut i = common;
        #[cfg(test)]
        if plant() == 1 && common + 1 < n {
            // planted bug: one token of the tail is taken as computed although its KV row is stale
            sess.tokens.push(committed[common]);
            i = common + 1;
        }
        while i < n {
            let end = (i + super::prefill_batch()).min(n);
            model.forward_batch_embd(&mut sess, &committed[i..end], &[], i, end == n);
            sess.tokens.extend_from_slice(&committed[i..end]);
            i = end;
        }
        let mut out: Vec<u32> = Vec::with_capacity(want);
        let mut tok = argmax(&sess.logits);
        loop {
            if tok as usize >= vocab || model.tok.eos.contains(&tok) {
                break;
            }
            out.push(tok);
            if out.len() >= want {
                break;
            }
            let pos = sess.tokens.len();
            model.forward(&mut sess, tok, pos, true);
            sess.tokens.push(tok);
            tok = argmax(&sess.logits);
        }
        #[cfg(test)]
        if plant() == 2 && out.len() > 1 {
            out.remove(0); // planted bug: the proposal is shifted by one token
        }
        out
    }
}

#[cfg(test)]
impl DraftModel {
    /// The session, for the tests (they hold its lock to prove that a busy draft model is never waited for).
    pub(crate) fn session_for_test(&self) -> &Mutex<Session> {
        match &self.src {
            Src::Lm { sess, .. } => sess,
            Src::Mtp(_) => panic!("the MTP assistant has no session"),
        }
    }
}

/// Index of the largest logit (the LAST one on a tie, as `Iterator::max_by` in the greedy sampler; a NaN never wins). 0 for an empty slice.
fn argmax(v: &[f32]) -> u32 {
    let (mut best, mut bv) = (0usize, f32::NEG_INFINITY);
    for (i, &x) in v.iter().enumerate() {
        if x >= bv {
            bv = x;
            best = i;
        }
    }
    best as u32
}

fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((std::fs::canonicalize(a), std::fs::canonicalize(b)), (Ok(x), Ok(y)) if x == y)
}

/// Why a configured draft model is not loaded now (plain English), or `None` when it can be used.
pub(crate) fn skip_reason(on_gpu: bool, spec_supported: bool, spec_on: bool) -> Option<&'static str> {
    if !spec_on {
        Some("speculative decoding is turned off")
    } else if on_gpu {
        Some("the chat model computes on the GPU (speculative decoding is CPU only)")
    } else if !spec_supported {
        Some("this model architecture does not support speculative decoding")
    } else {
        None
    }
}

// ---------------------------------------------------------------- vocabulary check

/// What identifies a vocabulary: every token's text and type, the BOS and the end-of-text ids.
pub(crate) struct Vocab<'a> {
    pub texts: &'a [String],
    pub types: &'a [u8],
    pub bos: Option<u32>,
    pub eos: Vec<u32>,
}

impl<'a> Vocab<'a> {
    pub(crate) fn of(m: &'a Model) -> Vocab<'a> {
        let mut eos = m.tok.eos.clone();
        eos.sort_unstable();
        eos.dedup();
        Vocab { texts: m.tok.vocab_texts(), types: m.tok.token_types(), bos: m.tok.bos(), eos }
    }
}

/// Are the two models able to share token ids? The WHOLE vocabulary is compared (every id: the text and the type), so there is no
/// sample to be fooled by; it costs a few milliseconds once at load. The BOS and end-of-text ids must be equal too.
pub(crate) fn compatible(target: &Model, draft: &Model) -> Result<(), String> {
    compatible_views(&Vocab::of(target), &Vocab::of(draft))
}

/// `compatible` over the plain data (what the tests with synthetic vocabularies call).
pub(crate) fn compatible_views(t: &Vocab, d: &Vocab) -> Result<(), String> {
    if t.texts.len() != d.texts.len() {
        return Err(format!("the draft model has a different vocabulary size ({} tokens; the chat model has {})", d.texts.len(), t.texts.len()));
    }
    #[cfg(test)]
    let skip_texts = plant() == 3; // planted bug: the text comparison is skipped
    #[cfg(not(test))]
    let skip_texts = false;
    if !skip_texts {
        if let Some(i) = t.texts.iter().zip(d.texts).position(|(a, b)| a != b) {
            return Err(format!("the draft model's vocabulary differs from the chat model's at token {i} ({:?} against {:?}); a draft model must come from the same model family", d.texts[i], t.texts[i]));
        }
    }
    let ty = |v: &Vocab, i: usize| v.types.get(i).copied().unwrap_or(1);
    if let Some(i) = (0..t.texts.len()).find(|&i| ty(t, i) != ty(d, i)) {
        return Err(format!("the draft model's token {i} has another type than the chat model's ({} against {})", ty(d, i), ty(t, i)));
    }
    if t.bos != d.bos {
        return Err(format!("the draft model's start-of-text token ({:?}) differs from the chat model's ({:?})", d.bos, t.bos));
    }
    if t.eos != d.eos {
        return Err(format!("the draft model's end-of-text tokens ({:?}) differ from the chat model's ({:?})", d.eos, t.eos));
    }
    Ok(())
}

// ---------------------------------------------------------------- which draft model the current request thread uses

thread_local! {
    /// Set by the engine for the duration of one request (the same thread runs `run()`), so `run()` keeps its signature.
    static CURRENT: RefCell<Option<Arc<DraftModel>>> = const { RefCell::new(None) };
}

/// Restores the previous choice when dropped.
pub(crate) struct Scope(Option<Arc<DraftModel>>);

/// Makes `d` the draft model of the requests this thread runs until the returned guard is dropped (`None` = no draft model).
pub(crate) fn enter(d: Option<Arc<DraftModel>>) -> Scope {
    Scope(CURRENT.with(|c| c.replace(d)))
}

impl Drop for Scope {
    fn drop(&mut self) {
        let prev = self.0.take();
        CURRENT.with(|c| *c.borrow_mut() = prev);
    }
}

/// The draft model of the request running on this thread, if any.
pub(crate) fn current() -> Option<Arc<DraftModel>> {
    CURRENT.with(|c| c.borrow().clone())
}

// ---------------------------------------------------------------- test hooks

#[cfg(test)]
thread_local! {
    static PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Plants a bug of this module (per thread; `BURITI_PLANT_DRAFT=<n>` does the same for the whole process). 1 = one stale KV row in the
/// draft session, 2 = every proposal shifted by one token, 3 = the vocabulary text comparison skipped.
#[cfg(test)]
pub(crate) fn test_plant(n: u32) {
    PLANT.with(|c| c.set(n));
}

#[cfg(test)]
fn plant() -> u32 {
    let t = PLANT.with(|c| c.get());
    if t != 0 {
        return t;
    }
    std::env::var("BURITI_PLANT_DRAFT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("tok{i}")).collect()
    }

    fn view<'a>(t: &'a [String], ty: &'a [u8], bos: Option<u32>, eos: &[u32]) -> Vocab<'a> {
        let mut eos = eos.to_vec();
        eos.sort_unstable();
        Vocab { texts: t, types: ty, bos, eos }
    }

    #[test]
    fn identical_vocabularies_are_compatible() {
        let a = texts(300);
        let ty = vec![1u8; 300];
        assert_eq!(compatible_views(&view(&a, &ty, Some(1), &[2, 3]), &view(&a.clone(), &ty, Some(1), &[3, 2])), Ok(()), "the order of the end ids does not matter");
        // a type list that is missing in one of them means "normal" (1)
        assert_eq!(compatible_views(&view(&a, &ty, None, &[2]), &view(&a, &[], None, &[2])), Ok(()));
    }

    #[test]
    fn different_vocabularies_are_refused_with_an_english_message() {
        let a = texts(300);
        let ty = vec![1u8; 300];
        let base = view(&a, &ty, Some(1), &[2]);
        // another size
        let short = texts(299);
        let e = compatible_views(&base, &view(&short, &ty[..299], Some(1), &[2])).unwrap_err();
        assert!(e.contains("different vocabulary size") && e.contains("299") && e.contains("300"), "{e}");
        // one token with another text, far past the first 2000 ids of a big vocabulary would be found too: here the last one
        let mut other = a.clone();
        other[299] = "tokX".into();
        let e = compatible_views(&base, &view(&other, &ty, Some(1), &[2])).unwrap_err();
        assert!(e.contains("token 299") && e.contains("tokX"), "{e}");
        // one token of another type
        let mut ty2 = ty.clone();
        ty2[7] = 3;
        let e = compatible_views(&base, &view(&a, &ty2, Some(1), &[2])).unwrap_err();
        assert!(e.contains("token 7") && e.contains("type"), "{e}");
        // BOS and end-of-text
        assert!(compatible_views(&base, &view(&a, &ty, Some(5), &[2])).unwrap_err().contains("start-of-text"));
        assert!(compatible_views(&base, &view(&a, &ty, None, &[2])).is_err());
        assert!(compatible_views(&base, &view(&a, &ty, Some(1), &[2, 9])).unwrap_err().contains("end-of-text"));
        assert!(compatible_views(&base, &view(&a, &ty, Some(1), &[])).is_err());
    }

    /// Test with teeth: with the text comparison planted away the mismatching vocabulary passes (so the test above would fail).
    #[test]
    fn planted_bug_skipping_the_text_comparison_is_caught() {
        let a = texts(50);
        let ty = vec![1u8; 50];
        let mut other = a.clone();
        other[10] = "different".into();
        let base = view(&a, &ty, None, &[]);
        let other_v = view(&other, &ty, None, &[]);
        assert!(compatible_views(&base, &other_v).is_err(), "the check works");
        test_plant(3);
        let planted = compatible_views(&base, &other_v);
        test_plant(0);
        assert!(planted.is_ok(), "the planted bug must make the mismatching vocabulary pass, or the test above proves nothing");
    }

    #[test]
    fn argmax_takes_the_last_largest_like_the_greedy_sampler_and_never_a_nan() {
        assert_eq!(argmax(&[0.1, 0.9, 0.9, 0.2]), 2);
        assert_eq!(argmax(&[f32::NAN, -1.0, f32::NAN]), 1);
        assert_eq!(argmax(&[]), 0);
        assert_eq!(argmax(&[-5.0]), 0);
    }

    #[test]
    fn skip_reasons() {
        assert_eq!(skip_reason(false, true, true), None);
        assert!(skip_reason(true, true, true).unwrap().contains("GPU"));
        assert!(skip_reason(false, false, true).unwrap().contains("architecture"));
        assert!(skip_reason(false, true, false).unwrap().contains("turned off"));
    }

    #[test]
    fn scopes_nest_and_restore() {
        assert!(current().is_none());
        {
            let _a = enter(None);
            assert!(current().is_none());
            let _b = enter(None);
        }
        assert!(current().is_none());
    }
}
