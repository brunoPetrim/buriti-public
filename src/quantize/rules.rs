//! Which tensors get quantized and to which format: the mix rules of `llama-quantize` (llama.cpp tag b13526,
//! src/llama-quant.cpp, MIT licence, (c) 2023-2026 The ggml authors; see THIRD-PARTY-NOTICES.txt), reduced to the
//! file types this module offers (see `QType`) and to the rules that do not depend on an
//! architecture this project cannot run. The counters (`i_attention_wv`, `i_ffn_down`) advance in the same order as
//! ggml's: tensors sorted by (layer, name), and only for tensors that are allowed to be quantized.

use super::{iq_plant::a38_iqq_plant, plant, QType};
use crate::errcode::coded;
use crate::native::gguf::Dtype;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Cat {
    TokenEmbd,
    AttnQ,
    AttnV,
    AttnK,
    AttnQkv,
    AttnKvB,
    AttnOutput,
    AttnGate,
    FfnUp,
    FfnGate,
    FfnDown,
    FfnLatent,
    Output,
    Other,
}

pub fn category(name: &str) -> Cat {
    if name == "output.weight" {
        return Cat::Output;
    }
    if name == "token_embd.weight" || name == "per_layer_token_embd.weight" {
        return Cat::TokenEmbd;
    }
    if name.contains("attn_qkv.weight") || name.contains("attn_qkv_gate.weight") {
        return Cat::AttnQkv;
    }
    if name.contains("attn_kv_b.weight") {
        return Cat::AttnKvB;
    }
    if name.contains("attn_v.weight") {
        return Cat::AttnV;
    }
    if name.contains("attn_k.weight") {
        return Cat::AttnK;
    }
    if name.contains("attn_q.weight") {
        return Cat::AttnQ;
    }
    if name.contains("attn_output.weight") {
        return Cat::AttnOutput;
    }
    if name.contains("ffn_up") {
        return Cat::FfnUp;
    }
    if name.contains("ffn_gate") {
        return Cat::FfnGate;
    }
    if name.contains("ffn_latent") {
        return Cat::FfnLatent;
    }
    if name.contains("attn_gate.weight") {
        return Cat::AttnGate;
    }
    if name.contains("ffn_down") {
        return Cat::FfnDown;
    }
    Cat::Other
}

fn is_attn_v(c: Cat) -> bool {
    matches!(c, Cat::AttnV | Cat::AttnQkv | Cat::AttnKvB)
}

/// Layer number of `blk.N.` (ggml sorts and counts by it), or -1.
pub fn layer_of(name: &str) -> i64 {
    if let Some(rest) = name.strip_prefix("blk.") {
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() && rest[digits.len()..].starts_with('.') {
            return digits.parse().unwrap_or(-1);
        }
    }
    -1
}

/// ggml's `tensor_allows_quantization` without the rules of architectures this project does not run.
pub fn allows_quantization(name: &str, n_dims: usize) -> bool {
    if n_dims < 2 {
        return false;
    }
    if !name.ends_with("weight") {
        return false;
    }
    const NOT_CONTAINING: &[&str] = &[
        "_norm.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_tid2eid.weight",
        "engram_gate.weight",
        "altup",
        "laurel",
        "per_layer_model_proj",
        "ssm_conv1d",
        "shortconv.conv.weight",
        "conv2d_spatial.weight",
        "conv_dw",
        "indexer.k_proj.weight",
        "indexer.q_proj.weight",
        "time_mix_first.weight",
        "time_mix_w0.weight",
        "time_mix_w1.weight",
        "time_mix_w2.weight",
        "time_mix_v0.weight",
        "time_mix_v1.weight",
        "time_mix_v2.weight",
        "time_mix_a0.weight",
        "time_mix_a1.weight",
        "time_mix_a2.weight",
        "time_mix_g1.weight",
        "time_mix_g2.weight",
        "time_mix_decay_w1.weight",
        "time_mix_decay_w2.weight",
        "time_mix_lerp_fused.weight",
        "attn_rel_b.weight",
        ".position_embd",
        "sam.pos_embd",
        "sam.neck.",
        "sam.net_",
        ".rel_pos",
        ".patch_embd",
        ".patch_merger",
        "a.rvq.codebook",
        "mm.a.code_embd",
    ];
    if NOT_CONTAINING.iter().any(|p| name.contains(p)) {
        return false;
    }
    if name.starts_with("a.conv1d.") || name.starts_with("a.gen.wav.quant.") {
        return false;
    }
    // the positional embeddings and token types of BERT-like models (LLM_TN names)
    name != "position_embd.weight" && name != "token_types.weight"
}

/// What the rules need to know about the model.
pub struct Hparams {
    pub arch: String,
    pub n_layer: usize,
    pub n_expert: u32,
    pub is_70b: bool,
    /// `n_head / n_head_kv` of the first layer (0 when unknown): llama.cpp's `hparams.n_gqa()`
    pub n_gqa: u32,
}

/// The state ggml keeps while it walks the tensors.
pub struct State {
    pub n_attention_wv: usize,
    pub i_attention_wv: usize,
    pub i_ffn_down: usize,
    pub has_tied_embeddings: bool,
    /// an importance matrix was given (`qs.has_imatrix`): it changes the early `ffn_down` layers of IQ4_NL, Q4_0 and Q5_0, and the
    /// `attn_v` and `ffn_down` formats of IQ3_XXS
    pub has_imatrix: bool,
    /// counters of the `ffn_gate` and `ffn_up` tensors (only IQ3_XS looks at them)
    pub i_ffn_gate: usize,
    pub i_ffn_up: usize,
}

/// `tensor_requires_imatrix` of llama.cpp: the formats that `llama-quantize` makes only with an importance matrix (the embedding table
/// and the output matrix are exempt). IQ3_S, IQ4_NL and the K formats are not on the list.
pub fn requires_imatrix(d: Dtype, name: &str) -> bool {
    if name == "token_embd.weight" || name == "per_layer_token_embd.weight" || name == "output.weight" {
        return false;
    }
    match d {
        Dtype::IQ3XXS | Dtype::IQ2XXS | Dtype::IQ2XS | Dtype::IQ1M | Dtype::IQ1S => true,
        Dtype::IQ2S => !a38_iqq_plant(24),
        _ => false,
    }
}

/// The layer of a tensor for the rules that look at it (`layer_info` of llama.cpp): the number in the name when the model has experts,
/// the running counter otherwise.
fn layer_info(hp: &Hparams, name: &str, counter: usize) -> Result<usize, String> {
    if hp.n_expert > 1 {
        let l = layer_of(name);
        if l < 0 || l as usize >= hp.n_layer {
            return Err(coded("err_quant_layer", &[name], format!("Could not determine the layer of tensor {name}.")));
        }
        Ok(l as usize)
    } else {
        Ok(counter)
    }
}

fn use_more_bits(i: usize, n: usize) -> bool {
    i < n / 8 || i >= 7 * n / 8 || (i - n / 8) % 3 == 2
}

/// `llama_tensor_get_type_impl` (tag b13526) for the file types of `QType`; `ne0` is the row length of the tensor.
pub fn select(q: QType, name: &str, ne0: u64, cat: Cat, hp: &Hparams, st: &mut State) -> Result<Dtype, String> {
    use QType::*;
    let mut new = q.default_type();
    if cat == Cat::Output || (st.has_tied_embeddings && cat == Cat::TokenEmbd) {
        let blck = new.block().0 as u64;
        if hp.arch == "falcon" || ne0 % blck != 0 {
            new = Dtype::Q8_0;
        } else if matches!(q, IQ2XXS | IQ2XS | IQ3XXS | IQ1S | IQ2S | IQ2M | IQ1M) {
            new = Dtype::Q5K;
        } else if new != Dtype::Q8_0 {
            new = Dtype::Q6K;
        }
    } else if cat == Cat::TokenEmbd {
        match q {
            IQ2XXS | IQ2XS | IQ1S | IQ1M => new = Dtype::Q2K,
            IQ2S | IQ2M if !a38_iqq_plant(22) => new = Dtype::IQ3S,
            IQ3XXS => new = Dtype::IQ3S,
            _ => {} // no change for the other file types
        }
    } else if matches!(q, IQ2XXS | IQ2XS | IQ1S | IQ2S | IQ2M | IQ1M) {
        // the 1 and 2 bit mixes: a few tensors get more bits, the rest keeps the format of the file type
        let iq3_for_s = matches!(q, IQ2S | IQ2M);
        if is_attn_v(cat) {
            new = if hp.n_gqa >= 4 || hp.n_expert >= 4 {
                Dtype::Q4K
            } else if iq3_for_s {
                Dtype::IQ3S
            } else {
                Dtype::Q2K
            };
            st.i_attention_wv += 1;
        } else if hp.n_expert == 8 && cat == Cat::AttnK {
            new = Dtype::Q4K;
        } else if cat == Cat::FfnDown {
            if st.i_ffn_down < hp.n_layer / 8 {
                new = if iq3_for_s { Dtype::IQ3S } else { Dtype::Q2K };
            }
            st.i_ffn_down += 1;
        } else if cat == Cat::AttnOutput {
            if hp.n_expert == 8 {
                new = Dtype::Q5K;
            } else if matches!(q, IQ1S | IQ1M) && !a38_iqq_plant(23) {
                new = Dtype::IQ2XXS;
            } else if iq3_for_s {
                new = Dtype::IQ3S;
            }
        }
    } else if is_attn_v(cat) {
        let wv_limit = if plant(4) { 3 } else { 2 }; // planted 4: Q3_K_M gives Q5_K to one attn_v tensor too many
        match q {
            Q2K => new = if hp.n_gqa >= 4 { Dtype::Q4K } else { Dtype::Q3K },
            IQ3XXS => new = if hp.n_gqa >= 4 { Dtype::Q4K } else if !st.has_imatrix { Dtype::IQ3S } else { Dtype::IQ3XXS },
            IQ3XS | IQ3S if hp.n_gqa >= 4 => new = Dtype::Q4K,
            IQ3M => new = Dtype::Q4K,
            Q3KM => new = if st.i_attention_wv < wv_limit { Dtype::Q5K } else { Dtype::Q4K },
            Q3KL => new = Dtype::Q5K,
            IQ4NL if hp.n_gqa >= 4 => new = Dtype::Q5K,
            Q4KM | Q5KM if use_more_bits(st.i_attention_wv, st.n_attention_wv) => new = Dtype::Q6K,
            Q4KS if st.i_attention_wv < 4 => new = Dtype::Q5K,
            _ => {}
        }
        if hp.is_70b && matches!(new, Dtype::Q3K | Dtype::Q4K) {
            new = Dtype::Q5K;
        }
        if hp.n_expert == 8 {
            new = Dtype::Q8_0;
        }
        st.i_attention_wv += 1;
    } else if cat == Cat::AttnK {
        if hp.n_expert == 8 {
            new = Dtype::Q8_0;
        } else if q == IQ3XS {
            new = Dtype::IQ3XXS;
        } else if q == IQ3XXS {
            new = Dtype::IQ2S;
        }
    } else if cat == Cat::AttnQ {
        if q == IQ3XS {
            new = Dtype::IQ3XXS;
        } else if q == IQ3XXS {
            new = Dtype::IQ2S;
        }
    } else if cat == Cat::FfnDown {
        let i_layer = layer_info(hp, name, st.i_ffn_down)?;
        let n_layer = hp.n_layer;
        let falcon = hp.arch == "falcon";
        match q {
            Q2K => new = Dtype::Q3K,
            IQ3XXS if !st.has_imatrix => new = if i_layer < n_layer / 8 + a38_iqq_plant(21) as usize { Dtype::Q4K } else { Dtype::Q3K },
            IQ3M if i_layer < n_layer / 8 || (hp.n_expert == 8 && use_more_bits(i_layer, n_layer)) => new = Dtype::Q4K,
            Q3KM => {
                new = if i_layer < n_layer / 16 {
                    Dtype::Q5K
                } else if !falcon || use_more_bits(i_layer, n_layer) {
                    Dtype::Q4K
                } else {
                    Dtype::Q3K
                }
            }
            Q3KL => new = if falcon { Dtype::Q4K } else { Dtype::Q5K },
            Q4KM => {
                if falcon {
                    new = if i_layer < n_layer / 16 {
                        Dtype::Q6K
                    } else if use_more_bits(i_layer, n_layer) {
                        Dtype::Q5K
                    } else {
                        Dtype::Q4K
                    };
                } else if use_more_bits(i_layer, n_layer) {
                    new = Dtype::Q6K;
                }
            }
            IQ4NL if i_layer < n_layer / 8 && (!st.has_imatrix || plant(6)) => new = Dtype::Q5K,
            Q5KM if use_more_bits(i_layer, n_layer) => new = Dtype::Q6K,
            Q4KS if !falcon && i_layer < n_layer / 8 => new = Dtype::Q5K,
            // safeguard against the instability of the first ffn_down layers with Q4_0/Q5_0 even when an imatrix is used
            Q4_0 | Q5_0 if st.has_imatrix && !plant(5) && i_layer < n_layer / 8 => new = if q == Q4_0 { Dtype::Q4_1 } else { Dtype::Q5_1 },
            _ => {}
        }
        st.i_ffn_down += 1;
    } else if cat == Cat::AttnOutput {
        if hp.arch != "falcon" {
            if hp.n_expert == 8 {
                if matches!(q, Q2K | Q3KS | Q3KM | IQ4NL | Q4KS | Q4KM | IQ3XS | IQ3XXS | IQ3S | IQ3M) {
                    new = Dtype::Q5K;
                }
            } else {
                match q {
                    Q2K => new = Dtype::Q3K,
                    IQ3XXS => new = Dtype::IQ3S,
                    Q3KM => new = Dtype::Q4K,
                    Q3KL => new = Dtype::Q5K,
                    IQ3M => new = Dtype::Q4K,
                    _ => {}
                }
            }
        } else if q == Q3KL {
            new = Dtype::Q4K;
        }
    } else if cat == Cat::FfnGate {
        // only IQ3_XS looks at the layer of these tensors (llama.cpp reads it for every file type and fails on a name without
        // 'blk.N.'; here the other file types are left alone, as before)
        if q == IQ3XS {
            let i_layer = layer_info(hp, name, st.i_ffn_gate)?;
            if i_layer >= hp.n_layer / 8 && i_layer < 7 * hp.n_layer / 8 {
                new = Dtype::IQ3XXS;
            }
        }
        st.i_ffn_gate += 1;
    } else if cat == Cat::FfnUp {
        if q == IQ3XS {
            let counter = if a38_iqq_plant(25) { st.i_ffn_gate } else { st.i_ffn_up };
            let i_layer = layer_info(hp, name, counter)?;
            if i_layer >= hp.n_layer / 8 && i_layer < 7 * hp.n_layer / 8 {
                new = Dtype::IQ3XXS;
            }
        }
        st.i_ffn_up += 1;
    }
    Ok(new)
}

/// `tensor_type_fallback`: the format actually used when the row length does not fit the block size.
/// Returns the format and whether it is a fallback.
pub fn fallback(target: Dtype, ne0: u64) -> (Dtype, bool) {
    let blck = target.block().0 as u64;
    if ne0 % blck == 0 {
        return (target, false);
    }
    let r = match target {
        Dtype::Q2K | Dtype::Q3K => Dtype::Q4_0,
        Dtype::Q4K => Dtype::Q5_0,
        Dtype::Q5K => Dtype::Q5_1,
        Dtype::Q6K => Dtype::Q8_0,
        // the lattice formats and IQ4_XS have blocks of 256: the block-32 substitute is IQ4_NL (`fallback_type_for`)
        Dtype::IQ1S | Dtype::IQ1M | Dtype::IQ2XXS | Dtype::IQ2XS | Dtype::IQ2S | Dtype::IQ3XXS | Dtype::IQ3S | Dtype::IQ4XS => Dtype::IQ4NL,
        other => other, // a 32-block type has no smaller block to fall back to
    };
    if ne0 % (r.block().0 as u64) != 0 {
        return (Dtype::F16, true);
    }
    (r, true)
}
