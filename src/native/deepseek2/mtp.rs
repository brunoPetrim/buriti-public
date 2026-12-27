//! Multi-token-prediction (MTP) head of the DeepSeek-V2 family in the own engine (A56, ROADMAP-DEEPSEEK item DS-5, step 1: USE the head, do not train it).
//! Child module of `ds2.rs` (it sees `DsLayer`, `Ds2`, `Model::moe_batch_ds2`...).
//!
//! WHAT THE FILE HAS (DeepSeek-V3 style, as the llama.cpp converter writes it; FROM MEMORY, never read from a real file, see the REPORT of the round):
//! `<arch>.nextn_predict_layers = N` and `block_count` counting the trunk PLUS the N extra blocks. The extra block `blk.<L>` (L = the trunk size) is an
//! ordinary DeepSeek block (MLA attention + the MoE FFN with a shared expert) plus these tensors:
//!   `blk.<L>.nextn.eh_proj.weight`           `2 * n_embd -> n_embd`   (GGUF dims `[2 * n_embd, n_embd]`)
//!   `blk.<L>.nextn.enorm.weight`             RMS norm weight of the embedding of the NEXT token
//!   `blk.<L>.nextn.hnorm.weight`             RMS norm weight of the previous hidden state
//!   `blk.<L>.nextn.shared_head_norm.weight`  the norm of the shared output head (optional: falls back to `output_norm`)
//!   `blk.<L>.nextn.embed_tokens.weight`      its own copy of the token matrix (optional: falls back to `token_embd`)
//!   `blk.<L>.nextn.shared_head_head.weight`  its own copy of the output matrix (optional: falls back to `output`)
//!
//! THE STEP (DeepSeek-V3 paper section 2.2, vLLM `deepseek_mtp.py`): the trunk has processed the positions `0..pos` and sampled `next` at `pos`;
//! `h` is the trunk's final normalised hidden state of position `pos - 1` (the row its logits came from). The head predicts the token AFTER `next`:
//!   x = eh_proj . concat( enorm(embed(next)), hnorm(h) )     (embedding first, hidden second)
//!   x = block(x)   at position `pos - 1`, with ITS OWN small MLA cache of the head's earlier positions
//!   logits = head( shared_head_norm(x) )
//! A second draft token chains: `(draft_1, shared_head_norm(x))` at the next position (llama.cpp b13683 `models/deepseek2.cpp`; before A68 the row before the norm was used).
//!
//! WHY THE OUTPUT IS IDENTICAL: the drafts are only proposals for the speculative loop of `run()` (`spec.rs`): the trunk verifies them with ONE batched pass
//! (`Model::ds2_spec_rows`, rows bit-identical to the token-by-token path) and the sampler still draws one token per row. A bad head costs speed, never text.
//!
//! THE HEAD'S CACHE is the head's own (`Cache`): a window of consecutive rows, one per position the head has seen. Row `p` depends on the token at `p + 1` and on
//! the trunk's hidden state at `p`, which the head only sees when it is called, so rows are produced one per call; a gap (a step that did not draft) restarts the
//! window (the attention then sees fewer positions: worse drafts, same output). Rows are valid only while the committed text still starts with the text they were
//! computed from (`Cache::seq`): the longest common prefix cuts the window after a rollback or another request.
//!
//! NOT COVERED: DeepSeek-V4.1 (`deepseek41`: hyper-connection streams, its own session state; only `heads_in_gguf` reads its header), more than one nextn block (the first is used),
//! the expert-load panel (it shows the head's MoE layer as one more layer), any real file.

use super::*;
use crate::native::mla;
use rayon::prelude::*;
#[cfg(test)]
use std::cell::Cell;
use std::sync::Mutex;

/// Longest draft the head proposes (the chained step is the less certain one: see the REPORT).
pub(crate) const MAX_DRAFT: usize = 2;
/// Most rows the head keeps (f16, `rank + rope` values each); the oldest half is dropped beyond it.
const MAX_ROWS: usize = 4096;

// ---------------------------------------------------------------- switches and test plants

#[cfg(test)]
thread_local! {
    static FORCE: Cell<Option<bool>> = const { Cell::new(None) };
    /// test only: a fake draft source (the full token sequence the plain greedy run produced), see `oracle_draft`
    static ORACLE: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) };
    static ORACLE_CALL: Cell<usize> = const { Cell::new(0) };
}

/// Is the head used? OFF by default since 2026-12-27: on the one real file measured (Qwen3.5 0.8B, two cores) the text was identical but 9 of 10 cases came out 3 to 14% slower.
/// `BURITI_MTP=1` (or `on`, `true`) turns it on; `BURITI_NO_MTP=1` always wins (read once per process, environment only, never the web); with it off the file's head is not even loaded.
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if let Some(v) = FORCE.with(|c| c.get()) {
        return v;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let (on, never) = (std::env::var("BURITI_MTP").ok(), std::env::var("BURITI_NO_MTP").ok());
        // the tests of the head itself need it loaded; the default of the program is checked by `the_head_is_off_unless_asked_for`
        (cfg!(test) && on.is_none() && never.is_none()) || wanted(on.as_deref(), never.as_deref())
    })
}

/// The rule behind `enabled`, without the environment.
fn wanted(on: Option<&str>, never: Option<&str>) -> bool {
    matches!(on.map(str::trim), Some("1") | Some("on") | Some("true")) && never.map(str::trim) != Some("1")
}

#[cfg(test)]
#[test]
fn the_head_is_off_unless_asked_for() {
    assert!(!wanted(None, None) && !wanted(Some("0"), None) && !wanted(Some(""), None));
    assert!(wanted(Some("1"), None) && wanted(Some(" on "), Some("0")));
    assert!(!wanted(Some("1"), Some("1")), "BURITI_NO_MTP wins");
}

/// DIAGNOSTIC (environment only, read once per process): `BURITI_MTP_HIDDEN_FIRST=1` concatenates `(hnorm(h), enorm(embed))` instead of `(enorm(embed), hnorm(h))`. The DeepSeek-V3 paper
/// writes the hidden state first, vLLM, SGLang and llama.cpp b13683 (read in A68) concatenate the embedding first; the acceptance rate on a real file was never measured
/// (a wrong order costs speed, never text).
fn hidden_first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURITI_MTP_HIDDEN_FIRST").ok().as_deref().map(str::trim) == Some("1"))
}

#[cfg(test)]
pub(crate) fn test_force(v: Option<bool>) {
    FORCE.with(|c| c.set(v));
}

#[cfg(test)]
pub(crate) fn test_oracle(seq: Option<Vec<u32>>) {
    ORACLE.with(|o| *o.borrow_mut() = seq);
    ORACLE_CALL.with(|c| c.set(0));
}

/// Planted defects (`BURITI_PLANT_A56_MTP=<n>`, test builds only, read once per process; every one is caught by a test of `mtp_tests.rs`):
/// 1 `enorm` and `hnorm` swapped, 2 the concat is `(h, e)` not `(e, h)`, 3 the embedding is of the token BEFORE `next`, 4 (harness) a draft is accepted without
/// verification, 5 the head attends the TRUNK's last-layer cache instead of its own, 6 the hidden rows of the verifying batch are shifted by one position,
/// 7 the nextn block is counted as an ordinary trunk layer (loader), 8 the head ignores its own `shared_head_head`, 9 the query is rotated one position too far
/// (off by one), 10 the head's rows survive a change of the committed text.
#[cfg(test)]
pub(crate) fn plant(id: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A56_MTP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_id: u32) -> bool {
    false
}

// ---------------------------------------------------------------- what the header says (pure)

/// What the header of a GGUF says about multi-token-prediction heads (no tensor data is read).
#[allow(dead_code)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MtpInfo {
    pub arch: String,
    pub block_count: usize,
    /// `nextn_predict_layers`: how many of the trailing blocks are MTP heads (0 = none)
    pub layers: usize,
    /// every one of them has `nextn.eh_proj`, `nextn.enorm` and `nextn.hnorm`
    pub complete: bool,
    /// the own engine can use it as a draft source (`deepseek2` and the Qwen3.5 family, and complete)
    pub usable: bool,
}

/// The MTP heads a model file carries, from the header alone (for the status line and the Help text). `Err` for a header that contradicts itself.
#[allow(dead_code)]
pub(crate) fn heads_in_gguf(g: &Gguf) -> Result<MtpInfo, String> {
    let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_string();
    if arch.is_empty() || arch.len() > 64 {
        return Err("the file has no architecture name".into());
    }
    let key = |k: &str| format!("{arch}.{k}");
    let block_count = g.u64(&key("block_count")).unwrap_or(0) as usize;
    let layers = g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize;
    if layers == 0 {
        return Ok(MtpInfo { arch, block_count, layers: 0, complete: false, usable: false });
    }
    if block_count == 0 || layers >= block_count || layers > 16 {
        return Err(format!("inconsistent hyperparameters in the model (nextn_predict_layers {layers} of {block_count} blocks)"));
    }
    let first = block_count - layers;
    let complete = (first..block_count).all(|l| ["eh_proj", "enorm", "hnorm"].iter().all(|n| g.tensors.contains_key(&format!("blk.{l}.nextn.{n}.weight"))));
    let usable = complete && matches!(arch.as_str(), "deepseek2" | "qwen35" | "qwen35moe" | "qwen3next");
    Ok(MtpInfo { arch, block_count, layers, complete, usable })
}

/// `heads_in_gguf` for a file on disk (reads the header only).
#[allow(dead_code)]
pub(crate) fn heads_in_file(path: &std::path::Path) -> Result<MtpInfo, String> {
    heads_in_gguf(&Gguf::open_header(path)?)
}

// ---------------------------------------------------------------- the loaded head

/// The head's attention cache: a window of consecutive rows.
#[derive(Default)]
struct Cache {
    /// the committed text the rows were computed from (the last call's)
    seq: Vec<u32>,
    /// position of row 0
    lo: usize,
    /// rows present
    len: usize,
    /// `len * cache_dim` f16 values
    rows: Vec<u16>,
}

pub(crate) struct Head {
    layer: DsLayer,
    eh: Tensor,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    sh_norm: Option<Vec<f32>>,
    embd: Option<Tensor>,
    head: Option<Tensor>,
    state: Mutex<Cache>,
}

/// Reads the first nextn block of the file (`blk.<n_layer>`); `Ok(None)` when the file has none (or the head is off, the default). Every shape is checked: a malformed
/// file is an error, never a panic. `load_layer(i, dense)` is the loader's own block reader.
pub(super) fn load_head(g: &Gguf, arch: &str, n_layer: usize, n_embd: usize, n_vocab: usize, moe_ok: bool, load_layer: &dyn Fn(usize, bool) -> Result<DsLayer, String>) -> Result<Option<Head>, String> {
    let n_next = g.u64(&format!("{arch}.nextn_predict_layers")).unwrap_or(0) as usize;
    if n_next == 0 || !enabled() {
        return Ok(None);
    }
    let li = n_layer;
    let name = |x: &str| format!("blk.{li}.nextn.{x}.weight");
    if !g.tensors.contains_key(&name("eh_proj")) {
        return Ok(None); // a conversion without the head tensors: the block is skipped, as before
    }
    let err = |what: &str| format!("unexpected shape of the multi-token-prediction tensor {what} (block {li})");
    let eh = load_tensor(g, &name("eh_proj"))?;
    if eh.cols != 2 * n_embd || eh.rows != n_embd {
        return Err(err("eh_proj"));
    }
    let enorm = load_vec(g, &name("enorm"))?;
    let hnorm = load_vec(g, &name("hnorm"))?;
    if enorm.len() != n_embd || hnorm.len() != n_embd {
        return Err(err("enorm/hnorm"));
    }
    let sh_norm = if g.tensors.contains_key(&name("shared_head_norm")) {
        let v = load_vec(g, &name("shared_head_norm"))?;
        if v.len() != n_embd {
            return Err(err("shared_head_norm"));
        }
        Some(v)
    } else {
        None
    };
    let optional = |what: &str| -> Result<Option<Tensor>, String> {
        if !g.tensors.contains_key(&name(what)) {
            return Ok(None);
        }
        let t = load_tensor(g, &name(what))?;
        if t.cols != n_embd || t.rows < n_vocab {
            return Err(err(what));
        }
        Ok(Some(t))
    };
    let embd = optional("embed_tokens")?;
    let head = optional("shared_head_head")?;
    let dense = !g.tensors.contains_key(&format!("blk.{li}.ffn_gate_inp.weight"));
    if !dense && !moe_ok {
        return Err(err("ffn (the file has no expert hyperparameters)"));
    }
    let layer = load_layer(li, dense)?;
    Ok(Some(Head { layer, eh, enorm, hnorm, sh_norm, embd, head, state: Mutex::new(Cache::default()) }))
}

// ---------------------------------------------------------------- hidden rows of a verifying batch

thread_local! {
    /// Set only for the duration of `Model::ds2_spec_rows`; the rows are appended by `forward_batch_ds2` (through `sink_rows`).
    static SINK: std::cell::RefCell<Option<Vec<f32>>> = const { std::cell::RefCell::new(None) };
}

/// Called by `forward_batch_ds2` after the last layer with the `n` rows of `x` (not normalised): appends their final-normed rows when a sink is set. The same
/// function and the same inputs as the logits row, so the rows are bit-identical to the `s.xn` of the token-by-token path. A no-op without a sink.
pub(crate) fn sink_rows(x: &[f32], n: usize, n_embd: usize, w: &[f32], eps: f32) {
    SINK.with(|c| {
        let mut b = c.borrow_mut();
        let Some(v) = b.as_mut() else { return };
        let at = v.len();
        v.resize(at + n * n_embd, 0.0);
        for i in 0..n {
            // planted defect 6: every row is the NEXT position's (the last one repeats)
            let src_i = if plant(6) { (i + 1).min(n - 1) } else { i };
            rmsnorm(&mut v[at + i * n_embd..at + (i + 1) * n_embd], &x[src_i * n_embd..(src_i + 1) * n_embd], w, eps);
        }
    });
}

struct SinkGuard(Option<Vec<f32>>);

impl Drop for SinkGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        SINK.with(|c| *c.borrow_mut() = prev);
    }
}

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

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

impl Model {
    /// Is the model's own MTP head loaded and switched on (the speculative loop may draft with it, `spec_supported()` is true)?
    pub(crate) fn ds_mtp_on(&self) -> bool {
        self.ds2.as_ref().is_some_and(|d| d.mtp.is_some()) && enabled()
    }

    /// What the header of the loaded file says about its MTP heads (the status line, the Help text).
    #[allow(dead_code)]
    pub(crate) fn mtp_info(&self) -> Option<MtpInfo> {
        heads_in_gguf(&self.gguf).ok()
    }

    /// How many MTP heads the loader read (0 or 1; the status line and the tests).
    #[allow(dead_code)]
    pub(crate) fn mtp_heads(&self) -> usize {
        self.ds2.as_ref().map_or(0, |d| usize::from(d.mtp.is_some()))
    }

    /// The batch pass of the verifying step: like `forward_batch` without logits, plus the normalised final row of EVERY token appended to `out` (the same
    /// bits the token-by-token path leaves in `s.xn`).
    pub(crate) fn ds2_spec_rows(&self, d: &Ds2, s: &mut Session, tokens: &[u32], start: usize, out: &mut Vec<f32>) -> Result<(), String> {
        if tokens.is_empty() {
            return Ok(());
        }
        let prev = SINK.with(|c| c.borrow_mut().replace(Vec::with_capacity(tokens.len() * self.cfg.n_embd)));
        let _guard = SinkGuard(prev);
        self.forward_batch_ds2(d, s, tokens, start, false);
        let rows = SINK.with(|c| c.borrow_mut().take()).unwrap_or_default();
        out.extend_from_slice(&rows);
        Ok(())
    }

    /// Up to `max` draft tokens after `committed` (the text so far INCLUDING the token just sampled, which is not yet forwarded); `sess` is the trunk's session
    /// (read only: its `xn` is the hidden state the logits came from). Empty when the head has nothing to say. Never panics, never waits for a busy head.
    pub(crate) fn ds_mtp_draft(&self, sess: &Session, committed: &[u32], max: usize) -> Vec<u32> {
        #[cfg(test)]
        if let Some(d) = oracle_draft(committed, max) {
            return d;
        }
        self.ds_mtp_run(sess, committed, max).map(|r| r.0).unwrap_or_default()
    }

    /// `ds_mtp_draft` that also returns the logits of the FIRST step (the tests compare them with the f64 reference).
    pub(crate) fn ds_mtp_run(&self, sess: &Session, committed: &[u32], max: usize) -> Option<(Vec<u32>, Vec<f32>)> {
        let d = self.ds2.as_ref()?;
        let hd = d.mtp.as_ref()?;
        let n = committed.len();
        let max = max.min(MAX_DRAFT);
        // `committed` = the trunk's committed tokens + the token just sampled; the trunk has forwarded exactly the first `n - 1`
        if max == 0 || n < 2 || sess.tokens.len() + 1 != n || committed.iter().any(|&t| t as usize >= self.cfg.n_vocab) || n - 1 + max > sess.ctx() {
            return None;
        }
        let mut c = match hd.state.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        let cd = d.dims.cache_dim();
        let p = n - 2; // the position of the head's row: the hidden state of `p` and the token at `p + 1`
        // rows stay valid while the committed text starts with the text they were computed from: row `q` used the tokens `0..=q + 1`
        let keep_hi = if plant(10) { usize::MAX } else { lcp(&c.seq, committed).saturating_sub(1) };
        let end = (c.lo + c.len).min(keep_hi).min(p);
        if c.len == 0 || end <= c.lo {
            c.lo = p;
            c.len = 0;
        } else {
            c.len = end - c.lo;
        }
        if c.lo + c.len != p {
            c.lo = p; // a gap: the window restarts at this position
            c.len = 0;
        }
        let keep = c.len * cd;
        c.rows.truncate(keep);
        if c.len >= MAX_ROWS {
            let cut = c.len / 2;
            let _ = c.rows.drain(..cut * cd);
            c.lo += cut;
            c.len -= cut;
        }
        c.seq.clear();
        c.seq.extend_from_slice(committed);

        let first_row = c.len; // index of the row of position `p`
        let mut tok = if plant(3) { committed[n - 2] } else { committed[n - 1] };
        let mut h = sess.xn.clone();
        let mut out: Vec<u32> = Vec::with_capacity(max);
        let mut first_logits = Vec::new();
        for k in 0..max {
            let pp = p + k;
            let (logits, hn) = self.mtp_step(d, hd, &mut c, sess, tok, &h, pp);
            let next = argmax(&logits[..self.cfg.n_vocab.min(logits.len())]);
            if k == 0 {
                first_logits = logits;
            }
            if self.tok.eos.contains(&next) || next as usize >= self.cfg.n_vocab {
                break; // an end token is never proposed
            }
            out.push(next);
            tok = next;
            h = hn;
        }
        // the rows of the chained (speculative) steps are not kept: they depend on tokens nobody has committed
        let keep = (first_row + 1) * cd;
        c.rows.truncate(keep);
        c.len = first_row + 1;
        Some((out, first_logits))
    }

    /// One head step: the token `tok` (the one AFTER the position the hidden state `h` belongs to) at position `pos`; appends the head's cache row and returns
    /// `(logits, hidden row after the head's norm)`.
    #[allow(clippy::too_many_arguments)]
    fn mtp_step(&self, d: &Ds2, hd: &Head, c: &mut Cache, sess: &Session, tok: u32, h: &[f32], pos: usize) -> (Vec<f32>, Vec<f32>) {
        let cfg = &self.cfg;
        let (ne, eps) = (cfg.n_embd, cfg.eps);
        let mm = &self.gguf.mmap[..];
        let dm = &d.dims;
        let (nh, qh, cd) = (dm.n_head, dm.q_head(), dm.cache_dim());

        // x = eh_proj . [enorm(embed(tok)) | hnorm(h)]
        let emb_t = hd.embd.as_ref().unwrap_or(&self.embd);
        let mut e = vec![0.0f32; ne];
        dequant_row(emb_t.dtype, emb_t.row(mm, tok as usize), &mut e);
        let (w_e, w_h) = if plant(1) { (&hd.hnorm, &hd.enorm) } else { (&hd.enorm, &hd.hnorm) };
        let (mut en, mut hn) = (vec![0.0f32; ne], vec![0.0f32; ne]);
        rmsnorm(&mut en, &e, w_e, eps);
        rmsnorm(&mut hn, h, w_h, eps);
        let mut cat = Vec::with_capacity(2 * ne);
        if plant(2) || hidden_first() {
            cat.extend_from_slice(&hn);
            cat.extend_from_slice(&en);
        } else {
            cat.extend_from_slice(&en);
            cat.extend_from_slice(&hn);
        }
        let mut x = vec![0.0f32; ne];
        self.matmat(&hd.eh, &cat, 1, ne, &mut x);

        // the block (the same arithmetic as one layer of `forward_batch_ds2` for one token, over the head's own cache)
        let l = &hd.layer;
        let mut xn = vec![0.0f32; ne];
        rmsnorm(&mut xn, &x, &l.attn_norm, eps);
        let mut q = vec![0.0f32; nh * qh];
        match &l.q {
            QProj::Plain(w) => self.matmat(w, &xn, 1, w.rows, &mut q),
            QProj::Lora { a, norm, b } => {
                let ql = a.rows;
                let mut qa = vec![0.0f32; ql];
                self.matmat(a, &xn, 1, ql, &mut qa);
                let mut qn = vec![0.0f32; ql];
                rmsnorm(&mut qn, &qa, norm, eps);
                self.matmat(b, &qn, 1, b.rows, &mut q);
            }
        }
        let mut kv = vec![0.0f32; cd];
        self.matmat(&l.wkv_a, &xn, 1, cd, &mut kv);
        let half = dm.qk_rope / 2;
        let (cos, sin) = d.yarn.cos_sin(pos);
        let cs: Vec<(f32, f32)> = (0..half).map(|j| (sin[j], cos[j])).collect();
        // planted defect 9: the QUERY is rotated one position too far (the key keeps its own position), so every relative offset is off by one
        let cs_q: Vec<(f32, f32)> = if plant(9) {
            let (c1, s1) = d.yarn.cos_sin(pos + 1);
            (0..half).map(|j| (s1[j], c1[j])).collect()
        } else {
            cs.clone()
        };
        let at = c.len; // the row of this call
        c.rows.resize((at + 1) * cd, 0);
        mla::cache_row(dm, &kv, &l.kv_norm, eps, |pe| rope_cs(pe, &cs, true), rmsnorm, &mut c.rows[at * cd..(at + 1) * cd]);
        c.len = at + 1;
        for hh in 0..nh {
            rope_cs(&mut q[hh * qh + dm.qk_nope..(hh + 1) * qh], &cs_q, true);
        }
        m4::scale_q(&mut q, d.temp, pos);
        let mut att = vec![0.0f32; dm.out_dim()];
        // planted defect 5: the head reads the trunk's last-layer cache instead of its own
        let cache = if plant(5) { mla::cache_to_f32(&sess.k[d.layers.len() - 1], at + 1, cd) } else { mla::cache_to_f32(&c.rows, at + 1, cd) };
        mla::attend(dm, &l.up, &q, &cache, at, 1, &mut att);
        let mut tmp = vec![0.0f32; ne];
        self.matmat(&l.wo, &att, 1, ne, &mut tmp);
        for (a, b) in x.iter_mut().zip(&tmp) {
            *a += b;
        }
        rmsnorm(&mut xn, &x, &l.ffn_norm, eps);
        match &l.ffn {
            DsFfn::Dense { gate: wg, up: wu, down: wd } => {
                let nf = wg.rows;
                let (mut gate, mut up) = (vec![0.0f32; nf], vec![0.0f32; nf]);
                self.matmat(wg, &xn, 1, nf, &mut gate);
                self.matmat(wu, &xn, 1, nf, &mut up);
                gate.par_chunks_mut(2048).zip(up.par_chunks(2048)).for_each(|(gc, uc)| silu_mul(gc, uc));
                self.matmat(wd, &gate, 1, ne, &mut tmp);
            }
            DsFfn::Moe { moe, sh_gate, sh_up, sh_down, bias } => self.moe_batch_ds2(d, moe, bias, [sh_gate, sh_up, sh_down], &xn, 1, &mut tmp, d.layers.len()),
        }
        for (a, b) in x.iter_mut().zip(&tmp) {
            *a += b;
        }

        // the shared head
        let shn = hd.sh_norm.as_ref().unwrap_or(&self.out_norm);
        let mut xo = vec![0.0f32; ne];
        rmsnorm(&mut xo, &x, shn, eps);
        let head_t = if plant(8) { &self.output } else { hd.head.as_ref().unwrap_or(&self.output) };
        let mut logits = vec![0.0f32; cfg.n_vocab];
        self.matvec(head_t, &xo, &mut logits, &mut ActCache::default());
        // the next chained step reads the row AFTER the norm (llama.cpp b13683, `h_nextn`); A68 changed it from the row before
        (logits, xo)
    }
}

// ---------------------------------------------------------------- test-only fake draft source

/// A source that proposes what the plain greedy run produced, corrupted on a schedule (call 0 right, call 1 wrong at the second token, call 2 wrong at the
/// first), so the real loop, the verifying batch and the rollback see accepted AND rejected drafts. `None` when no oracle is set.
#[cfg(test)]
fn oracle_draft(committed: &[u32], max: usize) -> Option<Vec<u32>> {
    ORACLE.with(|o| {
        let o = o.borrow();
        let exp = o.as_ref()?;
        let n = committed.len();
        if max == 0 || exp.len() <= n {
            return Some(Vec::new());
        }
        let call = ORACLE_CALL.with(|c| {
            let v = c.get();
            c.set(v + 1);
            v
        });
        let mut d: Vec<u32> = exp[n..(n + max.min(MAX_DRAFT)).min(exp.len())].to_vec();
        match call % 3 {
            1 if d.len() > 1 => d[1] = (d[1] + 1) % 256,
            2 => d[0] = (d[0] + 1) % 256,
            _ => {}
        }
        Some(d)
    })
}
