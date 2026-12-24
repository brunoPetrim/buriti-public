//! Synthetic mixture-of-experts models for the GPU tests (mB). A tiny `qwen3moe` GGUF written to a temporary file: the CPU engine runs
//! it (`Model::forward`, the reference of the GPU parity tests) and so does the GPU path (`gpu::moe`). The architecture name is
//! `qwen3moe` because its tokenizer and chat template need only the vocabulary of `lora_tests::bpe_vocab`; the OLMoE and Granite
//! features are switched on in the loaded model instead (`Model.cfg.moe_norm`, `residual_scale`, `att_scale`, `logit_scale`,
//! `embed_scale` are plain public fields, and a full-width Q/K norm is a tensor shape the loader accepts for every architecture).

use super::lora_tests::{bpe_vocab, vocab_size, write_gguf, Tn};
use super::new_arch_tests::{lcg, W};
pub(crate) use super::golden_tests::Gt;
use super::golden_tests::encode_gt;

/// A fresh temporary path for a model file.
pub(crate) fn tmp_path(tag: &str) -> std::path::PathBuf {
    super::new_arch_tests::tmp_path(tag)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QkNorm {
    /// no Q/K norm tensors
    Off,
    /// one weight per head dimension (Qwen3-MoE)
    PerHead,
    /// one weight per element of the whole projection (OLMoE)
    Full,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct MoeSpec {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    /// experts, experts used per token, width of one expert
    pub ne: usize,
    pub nu: usize,
    pub n_ff: usize,
    /// type of the attention matrices, of gate and up experts, of the down experts
    pub attn: Gt,
    pub gate_up: Gt,
    pub down: Gt,
    pub qk: QkNorm,
    pub seed: u64,
}

impl MoeSpec {
    pub(crate) fn small(attn: Gt, gate_up: Gt, down: Gt, qk: QkNorm) -> MoeSpec {
        MoeSpec { n_layer: 2, n_embd: 64, n_head: 4, n_kv: 2, hd: 16, ne: 8, nu: 3, n_ff: 96, attn, gate_up, down, qk, seed: 0x5eed_0001 }
    }
}

/// A hook of the tests that need to change the weights the model is written with (the merged-adapter reference of D507): it sees the
/// name, the dims and the float values of every matrix before they are encoded.
pub(crate) type Tweak<'a> = &'a mut dyn FnMut(&str, &[usize], &mut Vec<f32>);

fn mat(s: &mut u64, tw: Tweak, name: &str, dims: &[usize], ty: Gt, scale: f32) -> Tn {
    let n: usize = dims.iter().product();
    let cols = dims[0];
    let mut vals: Vec<f32> = (0..n).map(|_| lcg(s) * scale).collect();
    tw(name, dims, &mut vals);
    Tn { name: name.to_string(), dims: dims.to_vec(), ty: ty.id(), data: encode_gt(ty, &vals, cols) }
}

fn norm(s: &mut u64, name: &str, n: usize) -> Tn {
    let vals: Vec<f32> = (0..n).map(|_| 1.0 + lcg(s) * 0.3).collect();
    Tn { name: name.to_string(), dims: vec![n], ty: Gt::F32.id(), data: encode_gt(Gt::F32, &vals, n) }
}

/// Writes the model of `sp` to `path`.
pub(crate) fn write_moe(sp: &MoeSpec, path: &std::path::Path) {
    write_moe_with(sp, path, &mut |_, _, _| {})
}

/// `write_moe` with a hook on the float values of the matrices (see `Tweak`).
pub(crate) fn write_moe_with(sp: &MoeSpec, path: &std::path::Path, tw: Tweak) {
    let arch = "qwen3moe";
    let mut h = W::default();
    h.str("general.architecture", arch);
    let k = |s: &str| format!("{arch}.{s}");
    h.u32(&k("block_count"), sp.n_layer as u32);
    h.u32(&k("context_length"), 512);
    h.u32(&k("embedding_length"), sp.n_embd as u32);
    h.u32(&k("feed_forward_length"), (sp.n_ff * sp.nu) as u32);
    h.u32(&k("expert_feed_forward_length"), sp.n_ff as u32);
    h.u32(&k("attention.head_count"), sp.n_head as u32);
    h.u32(&k("attention.head_count_kv"), sp.n_kv as u32);
    h.u32(&k("attention.key_length"), sp.hd as u32);
    h.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
    h.f32(&k("rope.freq_base"), 10000.0);
    h.u32(&k("expert_count"), sp.ne as u32);
    h.u32(&k("expert_used_count"), sp.nu as u32);
    bpe_vocab(&mut h, arch);
    let (e, qd, kvd) = (sp.n_embd, sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let mut s = sp.seed;
    let w = |cols: usize| 1.7 / (cols as f32).sqrt() * 1.5;
    // the router scores need a spread (std about 2) so the chosen experts are well separated
    let router = 2.0 * 3f32.sqrt() / (e as f32).sqrt();
    let mut ts = vec![mat(&mut s, &mut *tw, "token_embd.weight", &[e, vocab_size(arch)], Gt::F32, w(e))];
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        ts.push(norm(&mut s, &p("attn_norm.weight"), e));
        ts.push(mat(&mut s, &mut *tw, &p("attn_q.weight"), &[e, qd], sp.attn, w(e)));
        ts.push(mat(&mut s, &mut *tw, &p("attn_k.weight"), &[e, kvd], sp.attn, w(e)));
        ts.push(mat(&mut s, &mut *tw, &p("attn_v.weight"), &[e, kvd], sp.attn, w(e)));
        ts.push(mat(&mut s, &mut *tw, &p("attn_output.weight"), &[qd, e], sp.attn, w(qd)));
        match sp.qk {
            QkNorm::Off => {}
            QkNorm::PerHead => {
                ts.push(norm(&mut s, &p("attn_q_norm.weight"), sp.hd));
                ts.push(norm(&mut s, &p("attn_k_norm.weight"), sp.hd));
            }
            QkNorm::Full => {
                ts.push(norm(&mut s, &p("attn_q_norm.weight"), qd));
                ts.push(norm(&mut s, &p("attn_k_norm.weight"), kvd));
            }
        }
        ts.push(norm(&mut s, &p("ffn_norm.weight"), e));
        ts.push(mat(&mut s, &mut *tw, &p("ffn_gate_inp.weight"), &[e, sp.ne], Gt::F32, router));
        ts.push(mat(&mut s, &mut *tw, &p("ffn_gate_exps.weight"), &[e, sp.n_ff, sp.ne], sp.gate_up, w(e)));
        ts.push(mat(&mut s, &mut *tw, &p("ffn_up_exps.weight"), &[e, sp.n_ff, sp.ne], sp.gate_up, w(e)));
        ts.push(mat(&mut s, &mut *tw, &p("ffn_down_exps.weight"), &[sp.n_ff, e, sp.ne], sp.down, w(sp.n_ff)));
    }
    ts.push(norm(&mut s, "output_norm.weight", e));
    write_gguf(&h, &ts, path);
}
