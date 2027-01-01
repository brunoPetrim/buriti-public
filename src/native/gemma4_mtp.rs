//! Gemma 4 MTP drafter (`general.architecture = "gemma4-assistant"`; a20 draft, see the decision draft of the round).
//!
//! WHAT IT IS (llama.cpp `src/models/gemma4-assistant.cpp` and `common/speculative.cpp`, master of 2026-12; the Hugging Face card of
//! `google/gemma-4-E2B-it-assistant`): a SEPARATE small checkpoint (4 layers, width 256 for E2B/E4B, 98 MB at Q8_0, most of it the tied
//! 262144-row token matrix that is also its output head). It has NO K/V projections and NO cache of its own: its attention reads the
//! CHAT model's KV cache (the last sliding layer's cache for its sliding layers, the last layer's for its global layers).
//!
//! ONE DRAFT STEP (token `x` with target-width embedding, hidden state `h` of the chat model's width, position `pos0`):
//!   x   = target.token_embd[x] * sqrt(n_embd_target)            (the CHAT model's table and scale, not its own)
//!   cur = nextn.pre_projection . concat(x, h)                    (2 * n_target -> n_assistant; x first, h second)
//!   per layer: cur += post_attn_norm(wo . attend(rope(q_norm(wq . attn_norm(cur))))), attention over the chat model's cache;
//!              cur += post_ffn_norm(down . (gelu(gate . ffn_norm(cur)) * (up . ffn_norm(cur)))); cur *= layer_output_scale
//!   hn  = output_norm(cur); logits = token_embd . hn (tied, NO soft cap); h_next = nextn.post_projection . hn
//! The attention scale is 1.0 and the query is the only thing projected: keys and values come from the chat model's cache as they
//! are stored (already normed and rotated). RoPE of the query: the sliding layers use `rope.freq_base_swa`, the global layers
//! `rope.freq_base` divided by `rope_freqs.weight` (the drafter's own tensor), NeoX pairs, like the chat model.
//!
//! THE DRAFT LOOP (llama.cpp `common_speculative_impl_draft_mtp`, memory shared with the target): the chat model has just sampled
//! `id_last` at position `pos0` (its KV holds the positions `0..pos0`, `id_last` is NOT forwarded yet). Step 1 takes
//! `(id_last, h)` where `h` is the POST-FINAL-NORM hidden state (the row the logits were computed from) of the position `pos0 - 1`.
//! Step k >= 2 takes `(draft_{k-1}, h_next of step k-1)`. EVERY step uses the SAME position `pos0` (the Hugging Face card: "the
//! assistant predicts all tokens from the same position ID"), and every step attends the positions `< pos0` of the chat model's
//! cache only (the sliding layers: the last `window` of them). The drafter keeps NO state between calls, so a rejected draft needs no
//! rollback of anything, and it never writes the chat model's cache (it receives `&Session`).
//!
//! WHY THE OUTPUT STAYS IDENTICAL: the drafts are only proposals for `run()`'s speculative loop (`spec.rs`): the chat model verifies
//! them with ONE batched pass whose rows are bit-identical to the token-by-token path, and the sampler still draws one token per row.
//!
//! ENGINE HOOKS added for it, both inert when unused (the numbers of every existing path are untouched):
//! * `sink_rows`: when `Model::forward_spec_rows` runs (thread-local sink set), `forward_piece_g4` appends the final normalized row of
//!   EVERY token of the batch (the `result_norm` row llama.cpp calls `h_nextn`). Without the sink it is a no-op, so the logits and the
//!   KV bytes of the plain paths are the same bits (tested: `hidden_rows_*`).
//! * `Session::kv_view` / `Session::last_hidden`: read-only views (the hidden state of the row the logits came from stays in `s.xn`).
//!
//! NOT DONE (see the report): the masked-embedding head of the Hugging Face model (2048 centroids, top 32: it computes the logits of ~4096
//! tokens instead of 262144) because the llama.cpp converter drops those tensors, so a GGUF has only the full head; llama.cpp's `p_min`
//! early stop; more than one request at a time sharing a step (the drafter is stateless, so concurrent requests are safe, just not batched).

use super::*;
use crate::native::vmath::attend_group;
use std::cell::RefCell;
use std::path::Path;

pub(crate) const ARCH: &str = "gemma4-assistant";

/// Planted bugs (`BURITI_PLANT_A20_MTP=<n>`, test builds only; every one is caught by a test of `gemma4_mtp_tests.rs`):
/// 1 a wrong draft token is accepted (the harness turns on the plant of `spec.rs`), 2 the query is rotated at `pos0 + 1`, 3 the hidden rows are taken before the
/// final norm, 4 the window of the sliding layers is ignored, 5 the ring offset of the sliding cache is ignored, 6 the key at `pos0` (a stale row) is read too,
/// 7 step k rotates at `pos0 + k - 1`, 8 every step feeds the FIRST step's input hidden state instead of the previous `h_next`, 9 the token embedding is not scaled,
/// 10 the concat order is `(h, x)`, 11 `layer_output_scale` is not applied, 12 a sliding layer reads another layer's cache, 13 the keys of the rejected tail
/// (`pos0 + 1 .. pos0 + 3`) are read, 14 the consistency check `ts.tokens.len() == committed.len() - 1` is skipped.
#[cfg(test)]
pub(super) fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A20_MTP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant() -> u32 {
    0
}

// ---------------------------------------------------------------- hidden rows of a batched pass

thread_local! {
    /// Set only for the duration of `Model::forward_spec_rows`; the rows are appended by `forward_piece_g4`.
    static SINK: RefCell<Option<Vec<f32>>> = const { RefCell::new(None) };
}

/// Called by `forward_piece_g4` after the last layer with the `n` rows of `x` (not normalized): appends their final-normed rows when a
/// sink is set. Same function (`rmsnorm`) and same inputs as the logits row, so the last row equals `s.xn` bit for bit.
pub(super) fn sink_rows(x: &[f32], n: usize, n_embd: usize, w: &[f32], eps: f32) {
    SINK.with(|c| {
        let mut b = c.borrow_mut();
        let Some(v) = b.as_mut() else { return };
        let at = v.len();
        v.resize(at + n * n_embd, 0.0);
        for i in 0..n {
            let src = &x[i * n_embd..(i + 1) * n_embd];
            let dst = &mut v[at + i * n_embd..at + (i + 1) * n_embd];
            if plant() == 3 {
                dst.copy_from_slice(src); // planted: the hidden state before the final norm
            } else {
                rmsnorm(dst, src, w, eps);
            }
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

impl Model {
    /// Is this the Gemma 4 text model (the only chat model an MTP drafter can serve)?
    pub(crate) fn is_g4(&self) -> bool {
        self.g4.is_some()
    }

    /// The hidden rows the speculative pass needs: like `forward_hidden` (the normalized final state of every token of the batch, appended
    /// to `out`, same pass, same KV) but also for Gemma 4, which `forward_hidden` refuses (embeddings are not offered for it).
    pub(crate) fn forward_spec_rows(&self, s: &mut Session, tokens: &[u32], start: usize, out: &mut Vec<f32>) -> Result<(), String> {
        let Some(g) = &self.g4 else {
            // DeepSeek-V2 family with a multi-token-prediction head (A56 DS-5): its own batch pass with a row sink
            if let Some(d) = &self.ds2 {
                return self.ds2_spec_rows(d, s, tokens, start, out);
            }
            if let Some(q) = &self.q35 {
                self.q35_spec_rows(q, s, tokens, start, out); // A68: logs the state updates, see `spec_rewind`
                return Ok(());
            }
            if let Some(o) = &self.oss {
                let before = s.all_hidden.replace(Vec::with_capacity(tokens.len() * self.cfg.n_embd));
                self.forward_batch_oss(o, s, tokens, start, false);
                if let Some(rows) = std::mem::replace(&mut s.all_hidden, before) {
                    out.extend_from_slice(&rows);
                }
                return Ok(());
            }
            return self.forward_hidden(s, tokens, start, out);
        };
        if tokens.is_empty() {
            return Ok(());
        }
        let prev = SINK.with(|c| c.borrow_mut().replace(Vec::with_capacity(tokens.len() * self.cfg.n_embd)));
        let _guard = SinkGuard(prev);
        self.forward_batch_g4(g, s, tokens, start, false);
        let rows = SINK.with(|c| c.borrow_mut().take()).unwrap_or_default();
        out.extend_from_slice(&rows);
        Ok(())
    }
}

/// Read-only view of a session's KV cache (f16 rows) and of the first position its sliding layers still hold.
pub(crate) struct KvView<'a> {
    k: &'a [Vec<u16>],
    v: &'a [Vec<u16>],
    base: usize,
}

impl Session {
    /// Read-only view of the cache for a second model.
    pub(crate) fn mtp_kv_view(&self) -> KvView<'_> {
        KvView { k: &self.k, v: &self.v, base: self.g4_base }
    }

    /// The final normalized hidden state of the row the current `logits` were computed from (`forward*` with logits, `logits_from_hidden`).
    pub(crate) fn last_hidden(&self) -> &[f32] {
        &self.xn
    }
}

// ---------------------------------------------------------------- the drafter

struct MLayer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    wq: Tensor,
    wo: Tensor,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    out_scale: f32,
    swa: bool,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    /// the chat-model layer whose cache this layer reads
    src: usize,
    /// test only: another cache-owning layer of the same kind (planted bug 12)
    alt: usize,
}

/// A loaded `gemma4-assistant` file.
pub(crate) struct Mtp {
    gguf: Gguf,
    n_embd: usize,
    /// width of the chat model (the backbone)
    nb: usize,
    eps: f32,
    /// the tied token matrix: input of nothing (the chat model's table is used for the input) and the output head
    embd: Tensor,
    out_norm: Vec<f32>,
    pre: Tensor,
    post: Tensor,
    layers: Vec<MLayer>,
    window: usize,
    inv_swa: Vec<f32>,
    inv_full: Vec<f32>,
}

fn per_layer(g: &Gguf, key: &str, n: usize) -> Result<Vec<usize>, String> {
    let bad = || format!("inconsistent hyperparameters in the assistant model ({key})");
    match g.meta.get(key) {
        Some(Value::A(a)) => {
            if a.len() < n {
                return Err(bad());
            }
            a.iter().take(n).map(|v| v.as_u64().map(|x| x as usize).ok_or_else(bad)).collect()
        }
        Some(v) => v.as_u64().map(|x| vec![x as usize; n]).ok_or_else(bad),
        None => Err(format!("missing metadata: {key}")),
    }
}

/// Index of the largest logit (the LAST one on a tie; a NaN never wins), like `draft.rs`.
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

/// The `k` largest logits with their probabilities among those `k` (what llama.cpp's draft sampler, `top_k = 10`, prints).
pub(crate) fn top_probs(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut ids: Vec<u32> = (0..logits.len() as u32).filter(|&i| !logits[i as usize].is_nan()).collect();
    ids.sort_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(b.cmp(&a)));
    #[cfg(test)]
    let k = if std::env::var("BURITI_PLANT_A27_MTPDUMP").is_ok_and(|v| v == "1") { ids.len() } else { k };
    ids.truncate(k);
    let Some(&first) = ids.first() else { return Vec::new() };
    let max = logits[first as usize];
    let sum: f32 = ids.iter().map(|&i| (logits[i as usize] - max).exp()).sum();
    ids.iter().map(|&i| (i, (logits[i as usize] - max).exp() / sum)).collect()
}

/// `out = W x` over the rows of `t` (all of `out`), parallel by rows; the same arithmetic as `Model::matvec` for a tensor that is not repacked.
fn mv(mm: &[u8], t: &Tensor, x: &[f32], out: &mut [f32]) {
    debug_assert_eq!(x.len(), t.cols);
    debug_assert!(out.len() <= t.rows);
    let mut ac = ActCache::default();
    let act = ac.get(t.dtype, x);
    out.par_chunks_mut(16).enumerate().for_each(|(ci, chunk)| {
        for (j, o) in chunk.iter_mut().enumerate() {
            let row = t.row(mm, ci * 16 + j);
            *o = match act {
                Some(a) => dot_row_q(t.dtype, row, a),
                None => dot_row(t.dtype, row, x),
            };
        }
    });
}

#[cfg(test)]
thread_local! {
    /// Tests: replaces the token the drafter chose (after the real computation ran): `(committed, step index, real token) -> token`.
    static ORACLE: RefCell<Option<std::rc::Rc<dyn Fn(&[u32], usize, u32) -> u32>>> = const { RefCell::new(None) };
}

#[cfg(test)]
thread_local! {
    /// Tests: when set, `propose` records `(logits, h_next)` of every step it ran.
    static TRACE: RefCell<Option<Vec<(Vec<f32>, Vec<f32>)>>> = const { RefCell::new(None) };
}

#[cfg(test)]
pub(super) fn test_trace(on: bool) -> Vec<(Vec<f32>, Vec<f32>)> {
    TRACE.with(|c| std::mem::replace(&mut *c.borrow_mut(), if on { Some(Vec::new()) } else { None })).unwrap_or_default()
}

#[cfg(test)]
pub(super) fn test_oracle(f: Option<std::rc::Rc<dyn Fn(&[u32], usize, u32) -> u32>>) {
    ORACLE.with(|c| *c.borrow_mut() = f);
}

impl Mtp {
    /// Does the file at `path` have the architecture `gemma4-assistant`? (reads the header only)
    pub(crate) fn is_file(path: &Path) -> bool {
        let Ok(g) = Gguf::open_header(path) else { return false };
        g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some(ARCH)
    }

    /// Loads the assistant of `target` (a Gemma 4 text model). Errors are plain English text.
    pub(crate) fn load(path: &Path, target: &Model) -> Result<Mtp, String> {
        let g4 = target.g4.as_ref().ok_or_else(|| "a Gemma 4 assistant model needs a Gemma 4 chat model on the own engine".to_string())?;
        let g = Gguf::open_weights(path)?;
        Self::from_gguf(g, target, g4.cache_geometry(), g4.window_len())
    }

    pub(crate) fn from_gguf(g: Gguf, target: &Model, geo: Vec<(bool, usize, usize, usize)>, target_window: usize) -> Result<Mtp, String> {
        let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if arch != ARCH {
            return Err(format!("the file is not a Gemma 4 assistant model (architecture {arch:?})"));
        }
        let key = |k: &str| format!("{ARCH}.{k}");
        let bad = |what: &str| format!("inconsistent hyperparameters in the assistant model ({what})");
        let n_layer = g.u64(&key("block_count"))? as usize;
        let n_embd = g.u64(&key("embedding_length"))? as usize;
        let nb = g.u64(&key("embedding_length_out"))? as usize;
        if n_layer == 0 || n_layer > 32 || n_embd == 0 || n_embd % 2 != 0 {
            return Err(bad("block_count / embedding_length"));
        }
        if nb != target.cfg.n_embd {
            return Err(format!("this assistant model was made for a chat model of width {nb}; the loaded one has width {}", target.cfg.n_embd));
        }
        if nb == n_embd {
            return Err(bad("embedding_length_out must be the chat model's width, not the assistant's"));
        }
        if let Ok(nn) = g.u64(&key("nextn_predict_layers")) {
            if nn as usize != n_layer {
                return Err(bad("nextn_predict_layers"));
            }
        }
        let heads = per_layer(&g, &key("attention.head_count"), n_layer)?;
        let n_ffs = per_layer(&g, &key("feed_forward_length"), n_layer)?;
        let hd_full = g.u64(&key("attention.key_length"))? as usize;
        let hd_swa = g.u64(&key("attention.key_length_swa")).map(|x| x as usize).unwrap_or(hd_full);
        let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
        let theta_full = g.f64(&key("rope.freq_base")).unwrap_or(1_000_000.0) as f32;
        let theta_swa = g.f64(&key("rope.freq_base_swa")).unwrap_or(10_000.0) as f32;
        let window = g.u64(&key("attention.sliding_window"))? as usize;
        if window == 0 {
            return Err(bad("attention.sliding_window"));
        }
        let swa_flags: Vec<bool> = match g.meta.get(&key("attention.sliding_window_pattern")).and_then(Value::as_arr) {
            Some(a) if a.len() >= n_layer => a.iter().take(n_layer).map(|v| v.as_bool().unwrap_or_else(|| v.as_u64().unwrap_or(0) != 0)).collect(),
            _ => return Err(bad("attention.sliding_window_pattern")),
        };
        for hd in [hd_full, hd_swa] {
            if hd == 0 || hd % 2 != 0 || hd > crate::native::vmath::MAX_HEAD_DIM {
                return Err(format!("assistant model: head dimension {hd} is not supported"));
            }
        }
        if geo.len() < 2 {
            return Err("the chat model has too few layers for this assistant model".into());
        }
        if window > target_window {
            return Err(format!("the assistant model's window ({window}) is larger than the chat model's ({target_window}): the chat model's cache does not keep that many positions"));
        }

        let t = |name: &str| load_tensor(&g, name);
        let v = |name: &str| load_vec(&g, name);
        let embd = t("token_embd.weight")?;
        if embd.cols != n_embd || embd.rows < target.cfg.n_vocab {
            return Err(format!("the assistant model's token matrix ({} rows of {}) does not fit the chat model's vocabulary ({} tokens, width {n_embd})", embd.rows, embd.cols, target.cfg.n_vocab));
        }
        let out_norm = v("output_norm.weight")?;
        if out_norm.len() != n_embd {
            return Err("unexpected shape of output_norm in the assistant model".into());
        }
        // the converter names: `nextn.pre_projection` is per block (block 0), `nextn.post_projection` is global (llama.cpp llama-arch.cpp)
        let find = |names: &[String]| -> Result<Tensor, String> {
            for n in names {
                if g.tensors.contains_key(n.as_str()) {
                    return t(n);
                }
            }
            Err(format!("missing tensor: {}", names[0]))
        };
        let pre = find(&["blk.0.nextn.pre_projection.weight".to_string(), "nextn.pre_projection.weight".to_string()])?;
        let post = find(&["nextn.post_projection.weight".to_string(), "blk.0.nextn.post_projection.weight".to_string()])?;
        if pre.cols != 2 * nb || pre.rows != n_embd || post.cols != n_embd || post.rows != nb {
            return Err("unexpected shape of the projections of the assistant model".into());
        }

        let mut layers: Vec<MLayer> = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let p = |x: &str| format!("blk.{i}.{x}");
            let err = || format!("unexpected tensor shapes in layer {i} of the assistant model");
            let swa = swa_flags[i];
            let hd = if swa { hd_swa } else { hd_full };
            // llama.cpp (llama-model.cpp, share callback): the sliding layers read the cache of the chat model's second-to-last layer, the others of its last
            let want = if swa { geo.len() - 2 } else { geo.len() - 1 };
            let (t_swa, t_kv, t_hd, t_owner) = geo[want];
            if t_swa != swa || t_hd != hd {
                return Err(format!("assistant layer {i} ({}, head {hd}) does not match the chat model's layer {want} ({}, head {t_hd}), whose cache it reads", if swa { "sliding" } else { "global" }, if t_swa { "sliding" } else { "global" }));
            }
            let n_head = heads[i];
            if n_head == 0 || t_kv == 0 || n_head % t_kv != 0 || n_head > 4096 {
                return Err(bad("head counts"));
            }
            let alt = (0..geo.len()).find(|&j| j != t_owner && geo[j].0 == swa && geo[j].3 == j && geo[j].1 == t_kv && geo[j].2 == hd).unwrap_or(t_owner);
            let l = MLayer {
                attn_norm: v(&p("attn_norm.weight"))?,
                q_norm: v(&p("attn_q_norm.weight"))?,
                post_attn_norm: v(&p("post_attention_norm.weight"))?,
                ffn_norm: v(&p("ffn_norm.weight"))?,
                post_ffn_norm: v(&p("post_ffw_norm.weight"))?,
                wq: t(&p("attn_q.weight"))?,
                wo: t(&p("attn_output.weight"))?,
                w_gate: t(&p("ffn_gate.weight"))?,
                w_up: t(&p("ffn_up.weight"))?,
                w_down: t(&p("ffn_down.weight"))?,
                out_scale: {
                    let s = v(&p("layer_output_scale.weight"))?;
                    if s.len() != 1 {
                        return Err(err());
                    }
                    s[0]
                },
                swa,
                n_head,
                n_kv: t_kv,
                hd,
                src: t_owner,
                alt,
            };
            let (q_dim, nf) = (n_head * hd, n_ffs[i]);
            let ok = l.wq.cols == n_embd && l.wq.rows == q_dim
                && l.wo.cols == q_dim && l.wo.rows == n_embd
                && l.w_gate.cols == n_embd && l.w_gate.rows == nf && l.w_up.cols == n_embd && l.w_up.rows == nf
                && l.w_down.cols == nf && l.w_down.rows == n_embd
                && l.q_norm.len() == hd
                && l.attn_norm.len() == n_embd && l.post_attn_norm.len() == n_embd && l.ffn_norm.len() == n_embd && l.post_ffn_norm.len() == n_embd;
            if !ok {
                return Err(err());
            }
            layers.push(l);
        }

        let inv = |theta: f32, hd: usize| -> Vec<f32> { (0..hd / 2).map(|j| theta.powf(-(2.0 * j as f32) / hd as f32)).collect() };
        let inv_swa = inv(theta_swa, hd_swa);
        let mut inv_full = inv(theta_full, hd_full);
        if g.tensors.contains_key("rope_freqs.weight") {
            let f = v("rope_freqs.weight")?;
            if f.len() != hd_full / 2 {
                return Err(format!("rope_freqs.weight has {} values; expected {}", f.len(), hd_full / 2));
            }
            inv_full.iter_mut().zip(&f).for_each(|(a, b)| *a /= b);
        }
        Ok(Mtp { gguf: g, n_embd, nb, eps, embd, out_norm, pre, post, layers, window, inv_swa, inv_full })
    }

    /// One draft step: `(logits over the chat model's vocabulary, h_next)`, or `None` when the cache cannot be read (the positions it needs are gone).
    /// `step` is 0 for the first step of a draft (only a planted bug looks at it: the real position is always `pos0`).
    pub(crate) fn step(&self, target: &Model, ts: &Session, tok: u32, h: &[f32], pos0: usize, step: usize) -> Option<(Vec<f32>, Vec<f32>)> {
        let (nb, ne) = (self.nb, self.n_embd);
        let mm = &self.gguf.mmap[..];
        let tmm = &target.gguf.mmap[..];
        if h.len() != nb || tok as usize >= target.cfg.n_vocab || pos0 == 0 {
            return None;
        }
        let view = ts.mtp_kv_view();
        let mut xh = vec![0.0f32; 2 * nb];
        {
            let (xa, ha) = if plant() == 10 { (&mut xh[nb..], 0) } else { (&mut xh[..nb], nb) };
            dequant_row(target.embd.dtype, target.embd.row(tmm, tok as usize), xa);
            if plant() != 9 {
                xa.iter_mut().for_each(|v| *v *= target.cfg.embed_scale);
            }
            xh[ha..ha + nb].copy_from_slice(h);
        }
        let mut cur = vec![0.0f32; ne];
        mv(mm, &self.pre, &xh, &mut cur);

        let pos_q = match plant() {
            2 => pos0 + 1,
            7 => pos0 + step,
            _ => pos0,
        };
        let table = |inv: &[f32]| -> Vec<(f32, f32)> { inv.iter().map(|&f| rope_sin_cos(pos_q as f32 * f)).collect() };
        let (cs_swa, cs_full) = (table(&self.inv_swa), table(&self.inv_full));

        let mut xn = vec![0.0f32; ne];
        let mut tmp = vec![0.0f32; ne];
        for l in &self.layers {
            let (hd, n_head, n_kv) = (l.hd, l.n_head, l.n_kv);
            let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
            let group = n_head / n_kv;
            rmsnorm(&mut xn, &cur, &l.attn_norm, self.eps);
            let mut q = vec![0.0f32; q_dim];
            mv(mm, &l.wq, &xn, &mut q);
            let cs = if l.swa { &cs_swa } else { &cs_full };
            for h in q.chunks_mut(hd) {
                rmsnorm_inplace(h, &l.q_norm, self.eps);
                rope_cs(h, cs, false);
            }
            // the keys it may read: the positions `t0 .. pos0` of the chat model's cache (`pos0` itself is not written yet; rows past it are stale)
            let t0 = if l.swa && plant() != 4 { (pos0 + 1).saturating_sub(self.window) } else { 0 };
            let extra = match plant() {
                6 => 1,
                13 => 3,
                _ => 0,
            };
            let count = pos0 - t0 + extra;
            if count == 0 {
                return None;
            }
            let src = if plant() == 12 && l.swa { l.alt } else { l.src };
            let base = if l.swa { view.base } else { 0 };
            if t0 < base {
                return None; // the sliding buffer no longer holds the first position of the window
            }
            let r0 = if plant() == 5 { t0 } else { t0 - base };
            if (r0 + count) * kv_dim > view.k[src].len() || (r0 + count) * kv_dim > view.v[src].len() {
                return None;
            }
            let (kc, vc) = (&view.k[src][r0 * kv_dim..], &view.v[src][r0 * kv_dim..]);
            let mut att = vec![0.0f32; q_dim];
            let mut sc = vec![0.0f32; group * count];
            for gi in 0..n_kv {
                let qg = &q[gi * group * hd..(gi + 1) * group * hd];
                attend_group(qg, kc, vc, count - 1, gi, group, hd, kv_dim, 1.0, &mut sc, &mut att[gi * group * hd..(gi + 1) * group * hd]);
            }
            mv(mm, &l.wo, &att, &mut tmp);
            let mut o = vec![0.0f32; ne];
            rmsnorm(&mut o, &tmp, &l.post_attn_norm, self.eps);
            cur.iter_mut().zip(&o).for_each(|(a, b)| *a += b);

            rmsnorm(&mut xn, &cur, &l.ffn_norm, self.eps);
            let nf = l.w_gate.rows;
            let (mut gate, mut up) = (vec![0.0f32; nf], vec![0.0f32; nf]);
            mv(mm, &l.w_gate, &xn, &mut gate);
            mv(mm, &l.w_up, &xn, &mut up);
            gelu_mul(&mut gate, &up);
            mv(mm, &l.w_down, &gate, &mut tmp);
            rmsnorm(&mut o, &tmp, &l.post_ffn_norm, self.eps);
            cur.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            if plant() != 11 && l.out_scale != 1.0 {
                cur.iter_mut().for_each(|v| *v *= l.out_scale);
            }
        }
        rmsnorm(&mut xn, &cur, &self.out_norm, self.eps);
        let mut logits = vec![0.0f32; target.cfg.n_vocab];
        mv(mm, &self.embd, &xn, &mut logits);
        let mut h_next = vec![0.0f32; nb];
        mv(mm, &self.post, &xn, &mut h_next);
        Some((logits, h_next))
    }

    /// Up to `max` tokens the assistant expects after `committed` (greedy), given the chat model's session `ts` (read only). `committed` is the
    /// whole text including the token just sampled, whose KV is NOT in `ts` yet (`ts.tokens.len() == committed.len() - 1`); the hidden state
    /// of the row the sampled token's logits came from is in `ts` (`last_hidden`). Empty when it has nothing to say. Never writes `ts`.
    pub(crate) fn propose(&self, target: &Model, ts: &Session, committed: &[u32], max: usize) -> Vec<u32> {
        let n = committed.len();
        let vocab = target.cfg.n_vocab;
        if max == 0 || n < 2 || target.g4.is_none() || (ts.tokens.len() != n - 1 && plant() != 14) || ts.last_hidden().len() != self.nb || committed.iter().any(|&t| t as usize >= vocab) {
            return Vec::new();
        }
        let pos0 = n - 1;
        // diagnostics only (environment, never the web), to compare with llama.cpp's `draft candidate` debug lines: the draft length
        // (`BURITI_MTP_DRAFT_MAX`) and the three best tokens of every step (`BURITI_MTP_DUMP=1`)
        let max = std::env::var("BURITI_MTP_DRAFT_MAX").ok().and_then(|v| v.parse::<usize>().ok()).map_or(max, |m| m.min(max));
        let dump = std::env::var_os("BURITI_MTP_DUMP").is_some_and(|v| v != "0");
        let mut h = ts.last_hidden().to_vec();
        let mut tok = committed[n - 1];
        let mut out: Vec<u32> = Vec::with_capacity(max);
        for i in 0..max {
            let Some((logits, h_next)) = self.step(target, ts, tok, &h, pos0, i) else { break };
            let real = argmax(&logits);
            if dump {
                let top: Vec<String> = top_probs(&logits, 10).iter().take(3).map(|&(id, p)| format!("{id} ({p:.3}) {:?}", String::from_utf8_lossy(&target.tok.token_bytes(id)))).collect();
                eprintln!("[mtp] pos0={pos0} step={i} fed={tok} draft candidates: {}", top.join(" | "));
            }
            #[cfg(test)]
            TRACE.with(|c| {
                if let Some(t) = c.borrow_mut().as_mut() {
                    t.push((logits.clone(), h_next.clone()));
                }
            });
            #[cfg(test)]
            let real = ORACLE.with(|c| c.borrow().as_ref().map(|f| f(committed, i, real))).unwrap_or(real);
            if real as usize >= vocab || target.tok.eos.contains(&real) {
                break;
            }
            out.push(real);
            tok = real;
            h = if plant() == 8 { h } else { h_next };
        }
        out
    }
}
