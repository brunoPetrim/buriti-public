//! Pipeline stages (round a22, ROADMAP item 76): run ONLY the layers `[lo, hi)` of a plain dense model, as the base of a model split
//! between machines (the cut is BETWEEN layers; tensor splitting is not a goal).
//!
//! * The first stage (`lo == 0`) takes token ids, owns the embedding, and returns the hidden vectors after its last layer.
//! * A middle stage takes hidden vectors and returns hidden vectors.
//! * The last stage (`hi == n_layer`) takes hidden vectors, owns the output norm and the output head, and returns the logits of the
//!   last token of the batch (or nothing when the caller does not need them, e.g. a prefill chunk that is not the last).
//! * A stage that owns every layer (`lo == 0 && hi == n_layer`) is the whole model and takes tokens and returns logits.
//!
//! The arithmetic is NOT a second implementation: a stage runs the very loop of `Model::forward_batch_core` (the batch path of the
//! engine, the one of the prefill and of `forward_batch`), restricted to its layers, so the numbers are the ones of the whole model
//! by construction. Hidden vectors travel as f32 (never rounded), so two stages in one process, or through [`encode_hidden`] /
//! [`decode_hidden`], give BIT-IDENTICAL logits and KV bytes (principle 1 of CLAUDE.md; proved by `stage_tests.rs`).
//!
//! Memory: a layer outside the range is an empty placeholder (`placeholder_layer`): the loader never looks its tensors up, never reads
//! its norms, never repacks it, so its pages of the mapped file are never touched (a file that lacks those tensors loads fine, and one
//! whose tensors are poisoned gives the same numbers). The session of a stage allocates a KV cache ONLY for its own layers
//! (`Model::has_kv` is false for a placeholder).

// the API is for the stage service (item 77, next wave): nothing in the program calls it yet
#![allow(dead_code)]

use super::*;

/// Architectures that can run as a stage: the plain dense ones the batch path above handles without side state. Qwen2, Qwen3 and
/// Llama (and the Llama-like files) are proved by the tests; anything with experts, recurrent state, sliding windows, per-layer
/// inputs or its own forward pass is refused (Gemma, Phi-3, StarCoder2, MoE, Qwen3.5, gpt-oss, DeepSeek, GLM, Laguna...).
pub(crate) fn check_arch(arch: &str) -> Result<(), String> {
    if matches!(arch, "llama" | "qwen2" | "qwen3") {
        Ok(())
    } else {
        Err(format!("a pipeline stage can only run llama, qwen2 and qwen3 models; architecture '{arch}' is not supported (run the whole model instead)"))
    }
}

/// The layers `[lo, hi)` of a model with `n_layer` layers, and what that implies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub lo: usize,
    pub hi: usize,
    /// owns layer 0: takes token ids (and holds the embedding)
    pub first: bool,
    /// owns the last layer: returns logits (and holds the output norm and head)
    pub last: bool,
}

impl Span {
    pub fn new(lo: usize, hi: usize, n_layer: usize) -> Result<Span, String> {
        if lo >= hi || hi > n_layer {
            return Err(format!("invalid layer range [{lo}, {hi}) for a model with {n_layer} layers"));
        }
        Ok(Span { lo, hi, first: lo == 0, last: hi == n_layer })
    }

    /// Does the stage run layer `i`?
    pub fn owns(&self, i: usize) -> bool {
        #[cfg(test)]
        {
            // planted bug: the range includes one layer too many (the boundary off by one)
            if a22_plant("STAGE") == 1 {
                return i >= self.lo && i <= self.hi;
            }
        }
        i >= self.lo && i < self.hi
    }
}

/// Test switch of the loader (planted bug 8: load every layer even outside the range). Always false in the program.
pub(crate) fn skip_disabled() -> bool {
    #[cfg(test)]
    let on = a22_plant("STAGE") == 8;
    #[cfg(not(test))]
    let on = false;
    on
}

/// A tensor with no rows: stands for the embedding or the head that a stage does not hold. Nothing is read through it.
pub(super) fn empty_tensor() -> Tensor {
    Tensor { dtype: Dtype::F32, rows: 0, cols: 0, off: 0, row_bytes: 0, rep: None }
}

/// The layer of a model that a stage does not own: no weights, no norms. The loop of the forward pass and the KV allocation skip it.
pub(super) fn placeholder_layer() -> Layer {
    Layer {
        q_norm: Vec::new(),
        k_norm: Vec::new(),
        norm_after_rope: false,
        post_attn_norm: Vec::new(),
        post_ffn_norm: Vec::new(),
        swa: false,
        local: false,
        nope: false,
        norm_groups: 1,
        attn_norm: Vec::new(),
        wq: empty_tensor(),
        bq: Vec::new(),
        wk: empty_tensor(),
        bk: Vec::new(),
        wv: empty_tensor(),
        bv: Vec::new(),
        wo: empty_tensor(),
        bo: Vec::new(),
        sinks: Vec::new(),
        ffn_norm: Vec::new(),
        w_gate: empty_tensor(),
        w_up: empty_tensor(),
        w_down: empty_tensor(),
        moe: None,
        muse: None,
        spark: None,
        xb: None,
    }
}

/// Is layer `i` a real layer (not a placeholder)? A model that is not a stage has no placeholder, and models whose `layers` list is
/// empty (they keep their layers elsewhere) have nothing to skip.
pub(super) fn owns_layer(layers: &[Layer], i: usize) -> bool {
    layers.get(i).is_none_or(|l| l.wq.rows > 0)
}

/// `owns_layer` for the KV allocation (planted bug 3: every layer keeps a KV cache).
pub(super) fn kv_owned(layers: &[Layer], i: usize) -> bool {
    #[cfg(test)]
    {
        if a22_plant("STAGE") == 3 {
            return true;
        }
    }
    owns_layer(layers, i)
}

/// Planted bugs of the a22 tests: the value of `BURITI_PLANT_A22_<name>` (0 = off). Test builds only.
#[cfg(test)]
pub(crate) fn a22_plant(name: &str) -> u32 {
    std::env::var(format!("BURITI_PLANT_A22_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Input and output of the stage call in progress, carried by the session (`Session::stage_io`) so the batch loop needs no new
/// parameter. Set by [`Stage::forward`] before the call and taken back after it.
pub struct StageIo {
    /// `n * n_embd` hidden vectors from the previous stage (empty for the first stage)
    pub(crate) input: Vec<f32>,
    /// `n * n_embd` hidden vectors after the last layer of the stage (filled by every stage that is not the last)
    pub(crate) output: Vec<f32>,
    pub(crate) first: bool,
    pub(crate) last: bool,
    /// the layers to run, `[lo, hi)`. A `Stage` has placeholders for the others and gives the full range; a model divided between GPU and CPU
    /// (`gpu_split.rs`) keeps every layer loaded and gives the range of its CPU half
    pub(crate) lo: usize,
    pub(crate) hi: usize,
}

impl StageIo {
    /// Is layer `i` outside the range of this call?
    pub(super) fn skips(&self, i: usize) -> bool {
        i < self.lo || i >= self.hi
    }
}

/// What a stage takes.
#[derive(Clone, Copy, Debug)]
pub enum StageIn<'a> {
    /// token ids (first stage only)
    Tokens(&'a [u32]),
    /// `n_tokens * n_embd` f32 values, token after token (every stage except the first)
    Hidden(&'a [f32]),
}

/// What a stage returns.
#[derive(Clone, Debug, PartialEq)]
pub enum StageOut {
    /// `n_tokens * n_embd` f32 values after the last layer of the stage (a stage that is not the last)
    Hidden(Vec<f32>),
    /// the `n_vocab` logits of the LAST token of the batch (the last stage with `want_logits`)
    Logits(Vec<f32>),
    /// the last stage without `want_logits`: the KV cache was written, nothing is returned
    Done,
}

/// One pipeline stage: a model loaded with only the layers `[lo, hi)`.
pub struct Stage {
    model: Model,
    span: Span,
}

impl Stage {
    /// Loads the layers `[lo, hi)` of the GGUF file (or model folder) at `path`; `repack` as for `Model::load_with`.
    pub fn load(path: &Path, lo: usize, hi: usize, repack: bool) -> Result<Stage, String> {
        let g = if path.is_dir() { crate::hfmodel::open_dir(path)? } else { Gguf::open_weights(path)? };
        Self::from_gguf(g, lo, hi, repack)
    }

    pub fn from_gguf(g: Gguf, lo: usize, hi: usize, repack: bool) -> Result<Stage, String> {
        let model = Model::from_gguf_stage(g, repack, Some((lo, hi)))?;
        let span = Span::new(lo, hi, model.cfg.n_layer)?;
        if model.cfg.n_expert > 0 || model.mrope.is_some() || model.cfg.window > 0 || model.cfg.gelu {
            return Err("a pipeline stage cannot run this model (experts, 3D positions or sliding windows)".into());
        }
        Ok(Stage { model, span })
    }

    pub fn span(&self) -> Span {
        self.span
    }

    /// The loaded model (the first stage needs its tokenizer: `stage.model().tok`). Calling `forward*` on it directly is NOT valid
    /// for a stage that does not own every layer; use [`Stage::forward`].
    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn n_layer(&self) -> usize {
        self.model.cfg.n_layer
    }

    pub fn n_embd(&self) -> usize {
        self.model.cfg.n_embd
    }

    pub fn n_vocab(&self) -> usize {
        self.model.cfg.n_vocab
    }

    /// A session with a KV cache ONLY for the layers of this stage (f16 or, when `q8` and the model supports it, 8-bit blocks).
    /// `ctx` must be the same on every stage of a pipeline (it chooses the RoPE factor set of long-context models and the size of the
    /// attention buffers).
    pub fn new_session(&self, ctx: usize, q8: bool) -> Session {
        self.model.new_session_kv(ctx, q8)
    }

    /// Runs the stage over a batch that starts at position `start` of the sequence (positions `start..start + n`; prefill in chunks
    /// and a decode step of one token are the same call). The KV of the positions before `start` must already be in `s` (by earlier
    /// calls with the same session); calling with a `start` that leaves a gap or overwrites is the caller's responsibility, exactly as
    /// with `forward_batch`. `s.tokens` is not touched. Errors (nothing is written to the KV cache when it returns one) say what is
    /// wrong with the input.
    pub fn forward(&self, s: &mut Session, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, String> {
        let c = &self.model.cfg;
        let n_embd = c.n_embd;
        let zeros: Vec<u32>;
        let (tokens, n, hidden_in): (&[u32], usize, Vec<f32>) = match input {
            StageIn::Tokens(t) if self.span.first => {
                if let Some(bad) = t.iter().find(|&&id| id as usize >= c.n_vocab) {
                    return Err(format!("token id {bad} is outside the vocabulary of {} tokens", c.n_vocab));
                }
                (t, t.len(), Vec::new())
            }
            StageIn::Hidden(h) if !self.span.first => {
                if h.is_empty() || h.len() % n_embd != 0 {
                    return Err(format!("hidden input of {} values is not a whole number of vectors of {n_embd}", h.len()));
                }
                if h.iter().any(|v| !v.is_finite()) {
                    return Err("hidden input has a value that is not finite".into());
                }
                zeros = vec![0u32; h.len() / n_embd];
                (&zeros[..], h.len() / n_embd, h.to_vec())
            }
            StageIn::Tokens(_) => return Err(format!("this stage starts at layer {} and takes hidden vectors, not token ids", self.span.lo)),
            StageIn::Hidden(_) => return Err("the first stage takes token ids, not hidden vectors".into()),
        };
        if n == 0 {
            return Err("empty batch".into());
        }
        if start + n > s.ctx {
            return Err(format!("positions {start}..{} do not fit in a context of {}", start + n, s.ctx));
        }
        // a session made by another stage (a different layer range) would have no KV for some layers of this one
        for li in self.span.lo..self.span.hi {
            if s.k[li].is_empty() && s.kq[li].is_empty() && s.k4[li].is_empty() {
                return Err(format!("the session has no KV cache for layer {li}: it was not created by this stage"));
            }
        }
        #[cfg(test)]
        let start = if a22_plant("STAGE") == 2 && !self.span.first { start + 1 } else { start }; // planted bug: wrong position at the later stages
        let want = want_logits && self.span.last;
        s.stage_io = Some(StageIo { input: hidden_in, output: Vec::new(), first: self.span.first, last: self.span.last, lo: 0, hi: usize::MAX });
        self.model.forward_batch_core(s, tokens, &[], start, want, None);
        let io = s.stage_io.take().ok_or("internal error: the stage state was lost")?;
        if !self.span.last {
            #[cfg(test)]
            let mut io = io;
            #[cfg(test)]
            {
                // planted bug: the final norm applied on the output of a stage that is not the last
                if a22_plant("STAGE") == 4 {
                    let ones = vec![1.0f32; n_embd];
                    io.output.chunks_mut(n_embd).for_each(|r| rmsnorm_inplace(r, &ones, c.eps));
                }
            }
            if io.output.len() != n * n_embd {
                return Err("internal error: the stage produced a hidden batch of the wrong size".into());
            }
            return Ok(StageOut::Hidden(io.output));
        }
        Ok(if want { StageOut::Logits(s.logits.clone()) } else { StageOut::Done })
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Wire format of a hidden batch (the future network transport). Pure functions: no model, no I/O.
// ---------------------------------------------------------------------------------------------------------------------

/// 4 magic bytes, `n_tokens` u32, `width` u32, checksum u64 (FNV-1a over the first 12 header bytes and the payload); all little endian.
pub const WIRE_MAGIC: [u8; 4] = *b"BHV1";
pub const WIRE_HEADER: usize = 20;

fn fnv1a(parts: &[&[u8]]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for p in parts {
        for &b in *p {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

/// Encodes `n_tokens` hidden vectors of `width` f32 values (`data.len() == n_tokens * width`) as bytes: the f32 bits exactly as they
/// are (NaN payloads, -0.0 and subnormals included), so a decode gives the same bits back.
pub fn encode_hidden(n_tokens: usize, width: usize, data: &[f32]) -> Result<Vec<u8>, String> {
    if n_tokens == 0 || width == 0 || n_tokens > u32::MAX as usize || width > u32::MAX as usize {
        return Err("a hidden batch needs at least one token and one value per token".into());
    }
    if n_tokens.checked_mul(width) != Some(data.len()) {
        return Err(format!("{} values do not make {n_tokens} vectors of {width}", data.len()));
    }
    let mut out = Vec::with_capacity(WIRE_HEADER + data.len() * 4);
    out.extend_from_slice(&WIRE_MAGIC);
    out.extend_from_slice(&(n_tokens as u32).to_le_bytes());
    out.extend_from_slice(&(width as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 8]);
    for v in data {
        #[cfg(test)]
        let v = &if a22_plant("STAGE") == 5 { f32::from_bits(v.to_bits() & 0xFFFF_0000) } else { *v }; // planted bug: the low half of every value is lost
        out.extend_from_slice(&v.to_le_bytes());
    }
    let sum = fnv1a(&[&out[..12], &out[WIRE_HEADER..]]);
    out[12..20].copy_from_slice(&sum.to_le_bytes());
    Ok(out)
}

/// Decodes a hidden batch: `(n_tokens, values)`. Refuses a buffer that is too short or too long for its header, a wrong magic, a
/// `width` other than `expect_width`, zero tokens, more than `max_tokens` tokens and a checksum that does not match. The length is
/// checked (with overflow-safe arithmetic) BEFORE anything is allocated, so a hostile header cannot ask for a huge buffer.
pub fn decode_hidden(buf: &[u8], expect_width: usize, max_tokens: usize) -> Result<(usize, Vec<f32>), String> {
    if buf.len() < WIRE_HEADER {
        return Err(format!("hidden batch too short: {} bytes, the header alone is {WIRE_HEADER}", buf.len()));
    }
    if buf[..4] != WIRE_MAGIC {
        return Err("hidden batch has the wrong magic bytes".into());
    }
    let n = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let w = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    if n == 0 || w == 0 {
        return Err("hidden batch with zero tokens or zero width".into());
    }
    if w != expect_width {
        return Err(format!("hidden batch is {w} wide, this stage expects {expect_width}"));
    }
    if n > max_tokens {
        return Err(format!("hidden batch of {n} tokens is over the limit of {max_tokens}"));
    }
    let payload = n.checked_mul(w).and_then(|v| v.checked_mul(4)).ok_or("hidden batch size overflows")?;
    let total = payload.checked_add(WIRE_HEADER).ok_or("hidden batch size overflows")?;
    #[cfg(test)]
    let lenient = a22_plant("STAGE") == 7; // planted bug: bytes after the payload are accepted
    #[cfg(not(test))]
    let lenient = false;
    if buf.len() < total || (buf.len() > total && !lenient) {
        return Err(format!("hidden batch is {} bytes, its header says {total}", buf.len()));
    }
    let want = u64::from_le_bytes(buf[12..20].try_into().unwrap());
    #[cfg(test)]
    let skip_sum = a22_plant("STAGE") == 6; // planted bug: the checksum is not verified
    #[cfg(not(test))]
    let skip_sum = false;
    if !skip_sum && fnv1a(&[&buf[..12], &buf[WIRE_HEADER..total]]) != want {
        return Err("hidden batch checksum mismatch (corrupted in transit)".into());
    }
    let data = buf[WIRE_HEADER..total].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok((n, data))
}
