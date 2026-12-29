//! Speculative decoding of the Qwen3.5 family (A68): the way back of the recurrent state, and the multi-token-prediction (MTP) block of the
//! file as a source of drafts. Child module of `qwen35.rs`.
//!
//! **The way back.** The pass that verifies a draft of `k` tokens moves the convolution and delta-rule states `k + 1` positions on. When only
//! some of the draft is right the state must be the one after the accepted tokens, bit for bit. `RecSlot::begin_undo` copies the state before
//! the pass and the pass logs what entered every state update; `Model::spec_rewind` swaps the copy back and applies the logged updates of the
//! accepted tokens with the same kernel (`gdn_head`). No matrix is multiplied again. The KV rows of the full-attention layers need nothing: rows
//! past `Session::tokens` are rewritten before they are read. Liquid LFM2/LFM3 share the code (their state is only a convolution).
//!
//! **The block** (published files read by their header in 12/2026: `unsloth/Qwen3.5-*-MTP-GGUF`, `ornith-ai/Ornith-1.5-9B-GGUF`,
//! `unsloth/Qwen3.8-27B-GGUF`): `block_count` counts it, `nextn_predict_layers = 1`, and `blk.<trunk>` is an ordinary full-attention Qwen3.5 layer
//! plus `nextn.eh_proj` (`2 * n_embd -> n_embd`), `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`; `nextn.embed_tokens` and
//! `nextn.shared_head_head` are optional and fall back to the matrices of the trunk. One step, as llama.cpp b13683 (`models/qwen35.cpp`):
//!   x = eh_proj . [ enorm(embed(t[j+1])) | hnorm(h[j]) ]     h[j] = the trunk's hidden row of position j AFTER the output norm
//!   x = layer(x)                                             with the block's own KV cache
//!   h' = shared_head_norm(x);  logits = head . h'            h' is the hidden row of the next chained step
//!
//! **Its cache.** Row `j` pairs `t[j+1]` with `h[j]`, so the hidden rows of the trunk are noted as they are computed (`State::note`: the last
//! `WINDOW` prompt positions, every plain pass, the accepted rows of every verifying pass) and run through the block in one batch when a draft is
//! asked for. llama.cpp runs the block over the whole prompt; here a long new stretch of prompt starts the cache again at its last `WINDOW`
//! positions, which bounds the extra prefill work. The rotary position is the index inside the cache: attention only depends on differences.
//! The state lives in the `Session`, so another conversation or slot never sees it, and `State::begin` cuts it to the text both share.
//!
//! The drafts are proposals: `run()` verifies every one (`spec.rs`), so a wrong block costs time and never changes the text.
//! NOT covered: more than one block (the first is used), the GPU, image input, any real file (never run by the author of this module).

use super::*;
use rayon::prelude::*;

/// Hidden rows of the trunk kept from the end of a prompt, and the size of the block's first batch.
const WINDOW: usize = 256;
/// Rows the block computes in one batch.
const CHUNK: usize = 64;

/// Planted defects (`BURITI_PLANT_A68_MTP=<n>`, test builds only, read once per process). In this file: 1 the state is not put back, 2 the convolution
/// state misses the accepted tokens, 3 one token too many is applied, 4 no accepted token is applied, 5 the block keeps its rows of another
/// conversation, 6 the concat is `(h, e)`, 7 the next step gets the hidden row before the norm, 8 the token of the row itself instead of the next one,
/// 11 the draft is longer than the sliding buffer allows, 12 the rows of rejected tokens are noted too, 13 the block's own final norm is ignored.
/// In `spec.rs`: 9 the time budget never stops the drafting, 10 the report forgets the block's drafts.
#[cfg(test)]
pub(crate) fn plant(id: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A68_MTP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_id: u32) -> bool {
    false
}

/// `BURITI_NO_SPEC_STATE=1` (environment only): no speculative decoding for models with recurrent state, as before A68.
pub(crate) fn state_spec_enabled() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    !*OFF.get_or_init(|| std::env::var("BURITI_NO_SPEC_STATE").is_ok_and(|v| v.trim() == "1"))
}

// ---------------------------------------------------------------- the block

pub(crate) struct Head {
    /// a one-layer `Q35`: the block runs through the same `forward_layers` as the trunk
    q: Q35,
    eh: Tensor,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    norm: Option<Vec<f32>>,
    embd: Option<Tensor>,
    out: Option<Tensor>,
}

/// The block while the file is being loaded (its layer is repacked together with those of the trunk).
pub(super) struct Loading {
    layer: Q35Layer,
    eh: Tensor,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    norm: Option<Vec<f32>>,
    embd: Option<Tensor>,
    out: Option<Tensor>,
}

impl Loading {
    pub(super) fn layer_mut(&mut self) -> &mut Q35Layer {
        &mut self.layer
    }

    pub(super) fn finish(self, geometry: &dyn Fn(Vec<Q35Layer>) -> Q35) -> Head {
        Head { q: geometry(vec![self.layer]), eh: self.eh, enorm: self.enorm, hnorm: self.hnorm, norm: self.norm, embd: self.embd, out: self.out }
    }
}

/// Reads the first MTP block (`blk.<n_layer>`), or `None` when the file has none or the head is off (the default, see `mtp::enabled`). A block that cannot be used is reported in the log
/// and left out: the trunk does not need it, and such files loaded before this module existed.
pub(super) fn load_head(g: &Gguf, n_next: usize, n_layer: usize, n_embd: usize, n_vocab: usize, load_layer: &dyn Fn(usize, bool) -> Result<Q35Layer, String>) -> Option<Loading> {
    if n_next == 0 || !g.tensors.contains_key(&format!("blk.{n_layer}.nextn.eh_proj.weight")) {
        return None;
    }
    if !crate::native::model::ds2::mtp::enabled() {
        eprintln!("[native] multi-token prediction: the block of the file is switched off");
        return None;
    }
    match read_head(g, n_layer, n_embd, n_vocab, load_layer) {
        Ok(h) => {
            eprintln!("[native] multi-token prediction: the file has a block for it; it proposes tokens on the CPU when speculative decoding is on");
            Some(h)
        }
        Err(e) => {
            eprintln!("[native] multi-token prediction: the block of the file is not used: {e}");
            None
        }
    }
}

fn read_head(g: &Gguf, li: usize, n_embd: usize, n_vocab: usize, load_layer: &dyn Fn(usize, bool) -> Result<Q35Layer, String>) -> Result<Loading, String> {
    let name = |x: &str| format!("blk.{li}.nextn.{x}.weight");
    let err = |what: &str| format!("unexpected shape of the multi-token-prediction tensor {what} (block {li})");
    let eh = load_tensor(g, &name("eh_proj"))?;
    if eh.cols != 2 * n_embd || eh.rows != n_embd {
        return Err(err("eh_proj"));
    }
    let norm_vec = |what: &str| -> Result<Vec<f32>, String> {
        let v = load_vec(g, &name(what))?;
        if v.len() == n_embd { Ok(v) } else { Err(err(what)) }
    };
    let enorm = norm_vec("enorm")?;
    let hnorm = norm_vec("hnorm")?;
    let norm = if g.tensors.contains_key(&name("shared_head_norm")) { Some(norm_vec("shared_head_norm")?) } else { None };
    let matrix = |what: &str| -> Result<Option<Tensor>, String> {
        if !g.tensors.contains_key(&name(what)) {
            return Ok(None);
        }
        let t = load_tensor(g, &name(what))?;
        if t.cols == n_embd && t.rows >= n_vocab { Ok(Some(t)) } else { Err(err(what)) }
    };
    let embd = matrix("embed_tokens")?;
    let out = matrix("shared_head_head")?;
    Ok(Loading { layer: load_layer(li, false)?, eh, enorm, hnorm, norm, embd, out })
}

// ---------------------------------------------------------------- the block's side of a session

pub(crate) struct State {
    /// width of a hidden row
    ne: usize,
    /// the text the rows were computed from
    seq: Vec<u32>,
    /// text position of row 0 of the cache
    base: usize,
    /// rows of the cache computed from committed text
    rows: usize,
    /// hidden rows of the trunk for the positions `base + rows ..`, not yet run through the block
    pend: Vec<f32>,
    k: Vec<Vec<u16>>,
    v: Vec<Vec<u16>>,
    /// never used by a full-attention layer; `forward_layers` wants one
    rec: RecSlot,
}

impl State {
    fn new(ne: usize) -> State {
        let cur = Rec { st: vec![Vec::new()], conv: vec![Vec::new()], aux: Vec::new(), len: 0 };
        let rec = RecSlot { cur, ckpt: None, ring: Vec::new(), stride: 1, max_slots: 0, spare: None, undo: None };
        State { ne, seq: Vec::new(), base: 0, rows: 0, pend: Vec::new(), k: vec![Vec::new()], v: vec![Vec::new()], rec }
    }

    /// The next position of the trunk this state expects.
    fn next(&self) -> usize {
        self.base + self.rows + self.pend.len() / self.ne
    }

    /// Forgets the positions from `n` on.
    fn cut(&mut self, n: usize) {
        let done = self.base + self.rows;
        if n >= done {
            self.pend.truncate((n - done) * self.ne);
            return;
        }
        self.pend.clear();
        self.rows = n.saturating_sub(self.base);
        if self.rows == 0 {
            self.base = n;
        }
    }

    /// A request starts: `common` tokens of `prompt` stay computed in the session.
    fn begin(&mut self, prompt: &[u32], common: usize) {
        let l = self.seq.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(common);
        if !plant(5) {
            // row `j` used the token `j + 1`; a pending hidden row only the tokens up to `j`
            let rows_ok = l.saturating_sub(1);
            self.cut(if self.base + self.rows > rows_ok { rows_ok } else { l });
        }
        self.seq.clear();
        self.seq.extend_from_slice(prompt);
    }

    /// The trunk computed the positions `start ..`: `rows` holds their hidden rows (after the output norm).
    fn note(&mut self, start: usize, rows: &[f32]) {
        if start < self.next() {
            self.cut(start);
        }
        if start != self.next() {
            // positions nobody showed to the block: its cache starts again here
            self.pend.clear();
            self.rows = 0;
            self.base = start;
        }
        self.pend.extend_from_slice(rows);
        let have = self.pend.len() / self.ne;
        if have > 2 * WINDOW {
            // a long stretch without a draft: only its end is worth reading
            self.base += self.rows + have - WINDOW;
            self.rows = 0;
            self.pend.drain(..(have - WINDOW) * self.ne);
        }
    }

    /// Runs `n` inputs through the block, writing the cache rows `at .. at + n`.
    fn layer(&mut self, m: &Model, hd: &Head, x: &mut [f32], at: usize, n: usize) {
        let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
        let need = at + n;
        if self.k[0].len() < need * kv_dim {
            let rows = need + need / 2 + 64;
            self.k[0].resize(rows * kv_dim, 0);
            self.v[0].resize(rows * kv_dim, 0);
        }
        let ctx = self.k[0].len() / kv_dim;
        let mut g4_base = 0usize;
        m.forward_layers(&hd.q, &mut LayerCx { ctx, g4_base: &mut g4_base, k: &mut self.k, v: &mut self.v, rec: &mut self.rec }, x, at, n);
    }

    /// Up to `max` tokens after `committed` (whose last token is sampled but not yet computed by the trunk), and the logits of the first step.
    fn run(&mut self, m: &Model, hd: &Head, committed: &[u32], max: usize) -> Option<(Vec<u32>, Vec<f32>)> {
        let (n, ne, nv) = (committed.len(), self.ne, m.cfg.n_vocab);
        let have = self.pend.len() / ne;
        if max == 0 || n < 2 || have == 0 || self.next() + 1 != n || committed.iter().any(|&t| t as usize >= nv) {
            return None;
        }
        let pend = std::mem::take(&mut self.pend);
        let mut last = Vec::new();
        for hs in pend.chunks(CHUNK * ne) {
            let c = hs.len() / ne;
            let j = self.base + self.rows;
            let toks = if plant(8) { &committed[j..j + c] } else { &committed[j + 1..j + 1 + c] };
            let mut x = m.head_input(hd, toks, hs);
            let at = self.rows;
            self.layer(m, hd, &mut x, at, c);
            self.rows += c;
            last = x[(c - 1) * ne..].to_vec();
        }
        self.seq.clear();
        self.seq.extend_from_slice(committed);

        let mut out: Vec<u32> = Vec::with_capacity(max);
        let mut first = Vec::new();
        let mut h = vec![0.0f32; ne];
        for step in 0..max {
            let w = if plant(13) { &m.out_norm } else { hd.norm.as_ref().unwrap_or(&m.out_norm) };
            rmsnorm(&mut h, &last, w, m.cfg.eps);
            let mut logits = vec![0.0f32; nv];
            m.mm35(hd.out.as_ref().unwrap_or(&m.output), &h, 1, &mut logits, &mut ActCache::default());
            let next = logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
            if step == 0 {
                first = logits;
            }
            if m.tok.eos.contains(&next) {
                break; // an end token is never proposed
            }
            out.push(next);
            if step + 1 < max {
                let mut x = m.head_input(hd, &[next], if plant(7) { &last } else { &h });
                // rows past `self.rows` belong to guesses: the next catch-up writes over them
                let at = self.rows + step;
                self.layer(m, hd, &mut x, at, 1);
                last = x;
            }
        }
        Some((out, first))
    }
}

impl Model {
    /// `eh_proj . [enorm(embed(tok)) | hnorm(h)]` for every token of `toks` and its hidden row.
    fn head_input(&self, hd: &Head, toks: &[u32], hs: &[f32]) -> Vec<f32> {
        let (ne, eps, n) = (self.cfg.n_embd, self.cfg.eps, toks.len());
        let mm = &self.gguf.mmap[..];
        let et = hd.embd.as_ref().unwrap_or(&self.embd);
        let mut e = vec![0.0f32; ne];
        let mut cat = vec![0.0f32; n * 2 * ne];
        for (i, row) in cat.chunks_mut(2 * ne).enumerate() {
            dequant_row(et.dtype, et.row(mm, toks[i] as usize), &mut e);
            // the table of the trunk may hold rotated rows (`hadamard.rs`); a table of the head itself never does (llama.cpp `graph_mtp`)
            if let Some(h) = self.q35.as_ref().and_then(|q| q.had.as_ref()).filter(|_| hd.embd.is_none()) {
                h.embed(&mut e);
            }
            let (a, b) = row.split_at_mut(ne);
            let (de, dh) = if plant(6) { (b, a) } else { (a, b) };
            rmsnorm(de, &e, &hd.enorm, eps);
            rmsnorm(dh, &hs[i * ne..(i + 1) * ne], &hd.hnorm, eps);
        }
        let mut x = vec![0.0f32; n * ne];
        self.matmat(&hd.eh, &cat, n, ne, &mut x);
        x
    }

    /// Does this model carry its own MTP block (Qwen3.5 family) and is it switched on?
    pub(crate) fn q35_head_on(&self) -> bool {
        self.q35.as_ref().is_some_and(|q| q.mtp.is_some()) && crate::native::model::ds2::mtp::enabled()
    }

    /// A request starts (see `State::begin`); creates the state of the session on first use.
    pub(crate) fn q35_head_begin(&self, s: &mut Session, prompt: &[u32], common: usize) {
        s.mtp.get_or_insert_with(|| Box::new(State::new(self.cfg.n_embd))).begin(prompt, common);
    }

    /// First prompt position whose hidden row the block wants.
    pub(crate) fn q35_head_from(prompt_len: usize) -> usize {
        prompt_len.saturating_sub(WINDOW)
    }

    /// The hidden rows of the positions `start ..` (after the output norm) were computed by the trunk.
    pub(crate) fn q35_head_note(&self, s: &mut Session, start: usize, rows: &[f32]) {
        if let Some(st) = s.mtp.as_mut() {
            st.note(start, rows);
        }
    }

    /// `q35_head_note` for a pass of one token that left its hidden row in the session.
    pub(crate) fn q35_head_note_last(&self, s: &mut Session, pos: usize) {
        if let Some(st) = s.mtp.as_mut() {
            st.note(pos, &s.xn);
        }
    }

    /// Up to `max` proposals of the block after `committed`; the logits of the first step are for the tests.
    pub(crate) fn q35_head_run(&self, s: &mut Session, committed: &[u32], max: usize) -> Option<(Vec<u32>, Vec<f32>)> {
        let hd = self.q35.as_ref()?.mtp.as_ref()?;
        s.mtp.as_mut()?.run(self, hd, committed, max)
    }

    /// The request ended with these tokens computed: the next one compares its prompt with them.
    pub(crate) fn q35_head_finish(&self, s: &mut Session) {
        if let Some(st) = s.mtp.as_mut() {
            st.seq.clear();
            st.seq.extend_from_slice(&s.tokens);
        }
    }

    // ------------------------------------------------------------ verifying pass and way back

    /// The pass that verifies a draft: like `forward_batch` without logits, appending the hidden row of every token (after the output norm, the bits the
    /// token-by-token path leaves in `Session::xn`) and logging the state updates for `spec_rewind`.
    pub(in crate::native::model) fn q35_spec_rows(&self, q: &Q35, s: &mut Session, tokens: &[u32], start: usize, out: &mut Vec<f32>) {
        if tokens.is_empty() {
            return;
        }
        s.rec.as_mut().expect("a Qwen3.5 session carries its recurrent state").begin_undo(q.layers.len());
        let before = s.all_hidden.replace(Vec::with_capacity(tokens.len() * self.cfg.n_embd));
        self.forward_batch_q35(q, s, tokens, start, false);
        if let Some(rows) = std::mem::replace(&mut s.all_hidden, before) {
            out.extend_from_slice(&rows);
        }
        if let Some(u) = s.rec.as_mut().and_then(|r| r.undo.as_mut()) {
            u.open = false;
        }
    }

    /// Longest batch a verifying pass may have in this session: with a sliding buffer (LFM) a longer one would be cut in pieces, and a piece may drop rows
    /// that are needed again after a rejected draft.
    pub(crate) fn spec_batch_cap(&self, s: &Session) -> usize {
        match &self.q35 {
            Some(q) if q.ring_on(s.ctx) && !plant(11) => q.chunk.max(1),
            _ => usize::MAX,
        }
    }

    /// After a verifying pass: the recurrent state goes back to the one after the first `to` tokens of the session. Nothing to do for the other models.
    pub(crate) fn spec_rewind(&self, s: &mut Session, to: usize) {
        let Some(q) = &self.q35 else { return };
        let r = s.rec.as_mut().expect("a Qwen3.5 session carries its recurrent state");
        if r.cur.len == to {
            r.undo = None;
            return;
        }
        let u = r.undo.take().expect("the state can only go back over the last speculative pass");
        assert!(u.start <= to && to <= r.cur.len, "the state is at {} and cannot go back to {to} from a pass that started at {}", r.cur.len, u.start);
        if plant(1) {
            r.cur.len = to;
            return;
        }
        let full = r.cur.len - u.start;
        std::mem::swap(&mut r.cur, r.spare.as_mut().expect("the copy taken before the pass"));
        r.cur.len = to;
        let n = match to - u.start {
            _ if plant(4) => 0,
            n if plant(3) => (n + 1).min(full),
            n => n,
        };
        let (sd, h_k, h_v, k) = (q.s, q.h_k, q.h_v, q.conv_k - 1);
        for (li, l) in q.layers.iter().enumerate() {
            let ul = &u.layers[li];
            match &l.mixer {
                Mixer::Attn(_) => {}
                Mixer::Conv(_) => {
                    if !plant(2) {
                        push_conv(&mut r.cur.conv[li], &ul.conv_in, n, q.n_embd, k);
                    }
                }
                Mixer::Lin(_) => {
                    if !plant(2) {
                        push_conv(&mut r.cur.conv[li], &ul.conv_in, n, q.conv_dim, k);
                    }
                    if n == 0 {
                        continue;
                    }
                    let (cd, key_dim) = (q.conv_dim, q.key_dim);
                    // the same call as the delta rule of `forward_layers`, over the logged rows
                    r.cur.st[li].par_chunks_mut(sd * sd).enumerate().for_each(|(h, st)| {
                        let kh = if q.interleave { h / (h_v / h_k) } else { h % h_k };
                        let (g1, b1): (Vec<f32>, Vec<f32>) = (0..n).map(|t| (ul.g[t * h_v + h], ul.b[t * h_v + h])).unzip();
                        let mut o = vec![0.0f32; n * sd];
                        gdn_head(sd, n, st, &ul.qkv[h_off(0, kh, sd)..], cd, &ul.qkv[h_off(key_dim, kh, sd)..], cd, &ul.qkv[h_off(2 * key_dim, h, sd)..], cd, &g1, &b1, &mut o);
                    });
                }
            }
        }
    }
}

/// How many rows of a verifying batch describe committed text: the sampled token and the accepted ones.
pub(crate) fn committed_rows(accepted: usize, batch: usize) -> usize {
    if plant(12) { batch } else { accepted + 1 }
}

#[cfg(test)]
impl Session {
    /// Tests: `(base, rows, pending rows)` of the block's cache.
    pub(crate) fn mtp_shape(&self) -> Option<(usize, usize, usize)> {
        self.mtp.as_ref().map(|s| (s.base, s.rows, s.pend.len() / s.ne))
    }
}
