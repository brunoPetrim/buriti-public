//! DeepSeek-V4.1-Flash inside `Model` (ROADMAP item 51). A child module of `model.rs` (private `Model`, `Session`, `Tensor`), like
//! `laguna/lag.rs`: `Model::forward*` come here when `ds41` is `Some`. The weights and the forward pass are `dsv41/mod.rs`; its state
//! (`dsv41::Session`: window rings, compressed rows, Engram history) lives in `Session::ds41`, and the plain `k` / `v` caches stay empty.
//!
//! EXPERIMENTAL: only synthetic files have been through this code.

use std::sync::atomic::AtomicBool;

use super::{load_tensor, Config, Model, Session};
use crate::native::{
    dsv41::{Dsv41, Want},
    gguf::Gguf,
    tokenizer::Tokenizer,
};

pub(super) fn load(g: Gguf) -> Result<Model, String> {
    // A34: refuse before binding when the free memory cannot hold the weights (`dsv41/memplan.rs`)
    crate::native::dsv41::memplan::check_file(&g)?;
    let w = Dsv41::bind(&g)?;
    let tok = Tokenizer::from_gguf(&g)?;
    let c = &w.cfg;
    let embd = load_tensor(&g, "token_embd.weight")?;
    let output = load_tensor(&g, "output.weight")?;
    let n_ctx_train = g.u64("deepseek41.context_length").unwrap_or(4096) as usize;
    let cfg = Config {
        n_layer: c.layers,
        n_embd: c.e,
        n_ff: c.ff,
        n_head: c.heads,
        n_kv: 1,
        head_dim: c.head_dim,
        eps: c.rms_eps,
        n_ctx_train,
        n_vocab: w.vocab,
        rope_norm: false,
        embed_scale: 1.0,
        gelu: false,
        window: 0,
        n_rot: c.rope_dim,
        rope_mscale: 1.0,
        n_expert: c.experts,
        n_expert_used: c.used,
        moe_norm: c.weights_norm,
        att_scale: 0.0,
        residual_scale: 1.0,
        logit_scale: 0.0,
        att_softcap: 0.0,
        final_softcap: 0.0,
    };
    Ok(Model {
        cfg,
        tok,
        gguf: g,
        layers: Vec::new(),
        embd,
        output,
        out_norm: Vec::new(),
        inv_freq: Vec::new(),
        inv_freq_local: Vec::new(),
        inv_freq_long: Vec::new(),
        n_ctx_orig: n_ctx_train,
        attn_temp: None,
        sc2: None,
        q35: None,
        q4x: None,
        mrope: None,
        lora: None,
        lag: None,
        g4: None,
        oss: None,
        ds2: None,
        glm: None,
        bl3: None,
        ink: None,
        ds41: Some(w),
        nh: None,
        nc: None,
        qk: None,
        kv_q8: AtomicBool::new(false),
        kv_q4: AtomicBool::new(false),
    })
}

impl Model {
    pub(crate) fn is_ds41(&self) -> bool {
        self.ds41.is_some()
    }

    /// One token at `pos`.
    pub(super) fn forward_ds41(&self, w: &Dsv41, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        self.forward_batch_ds41(w, s, &[token], pos, want_logits)
    }

    /// Processes `tokens` at positions `start..`. A `start` behind the state (the same prompt again, a retried batch) rewinds it first.
    pub(super) fn forward_batch_ds41(&self, w: &Dsv41, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        assert!(start + tokens.len() <= s.ctx, "context overflow");
        let st = s.ds41.as_mut().expect("a deepseek41 session carries its state");
        // position 0 is always a fresh start (`resume(_, 0)` empties the state)
        if st.pos() != start {
            let kept = st.resume(start);
            assert_eq!(kept, start, "the DeepSeek-V4.1 state cannot be rewound to position {start}");
        }
        let want = if want_logits { Want::Last } else { Want::None };
        // the engine has already checked the token ids against the vocabulary (the only error of `forward`)
        let mut out = w.forward(&self.gguf.mmap[..], st, tokens, want).expect("DeepSeek-V4.1 forward");
        if let Some(l) = out.pop() {
            s.logits.copy_from_slice(&l);
        }
    }
}
