//! Transformer decoder em CPU: Qwen2 (RoPE NeoX, viés em Q/K/V) e Llama 3.x (RoPE de pares adjacentes, sem viés), ambos com GQA + RMSNorm + SwiGLU.
//! Prefill em lote e geração um token por vez; KV cache em f16. Pesos ficam mapeados em memória (mmap).

use std::path::Path;

use rayon::prelude::*;

// StarCoder2 (LayerNorm com viés, MLP sem porta): passagem direta e carregador num arquivo à parte, como submódulo
// para enxergar os itens privados deste (Tensor, Session, matvec/matmat...).
#[path = "prefix_kv.rs"]
mod prefix_kv; // on-disk prefix cache access (D272)
// Pipeline stages (a22, item 76): run only the layers [lo, hi) of a dense model; own file, same child-module pattern.
#[path = "stage.rs"]
pub(crate) mod stage;
// A model divided between GPU and CPU (a68): the CPU half, [G, n) of a whole model; own file, same child-module pattern.
#[path = "gpu_split.rs"]
pub(crate) mod gpu_split;
#[cfg(test)]
#[path = "gpu_split_tests.rs"]
mod gpu_split_tests;
#[cfg(test)]
#[path = "expert_split_tests.rs"]
mod expert_split_tests;
// The experts of a mixture that live on the card (a72): own file, same child-module pattern.
#[path = "expert_card.rs"]
pub(crate) mod expert_card;
#[cfg(test)]
#[path = "stage_tests.rs"]
pub(crate) mod stage_tests;
// Loader smoke test over the synthetic mini models of tools/gguf-synth.js (a24, item 11).
#[cfg(test)]
#[path = "synth_tests.rs"]
mod synth_tests;
#[path = "starcoder2.rs"]
pub(crate) mod starcoder2;

// Qwen3.5 (Gated DeltaNet + full attention, recurrent state per session): own file, same pattern as StarCoder2 (D167).
#[path = "qwen35.rs"]
pub(crate) mod qwen35;
// Qwen3.8-Flash-Next (arch `qwen4exp`): hyper-connections, n-gram embedding and QSA on top of the Qwen3.5 Gated DeltaNet; own file, same pattern.
#[path = "qwen4exp/q4x.rs"]
pub(crate) mod q4x;

// mistral3 (Ministral 3, Devstral Small 2): YaRN without the Qwen3 magnitude factor and the Llama 4 attention temperature; own file.
#[path = "mistral3.rs"]
pub(crate) mod mistral3;
#[cfg(test)]
#[path = "mistral3_tests.rs"]
mod mistral3_tests;

// Encoder-only models (XLM-RoBERTa bge-m3 and its reranker, EmbeddingGemma): bidirectional attention, own file tree.
#[path = "encoder/mod.rs"]
pub(crate) mod encoder;

// Dedicated translation models (T5 encoder-decoder, MADLAD-400; ROADMAP 94): own file tree.
#[path = "seq2seq/mod.rs"]
pub(crate) mod seq2seq;

// gpt-oss (D171): forward pass, loader pieces and tests in their own file, same pattern as StarCoder2 and Qwen3.5.
#[path = "gptoss/oss.rs"]
pub(crate) mod oss;

// DeepSeek-V2 family (`deepseek2`: MLA attention, shared experts, dense first layer): forward pass and loader in their own file.
#[path = "deepseek2/ds2.rs"]
pub(crate) mod ds2;

// GLM-5.3 (`glm-dsa`: MLA + DSA indexer + sigmoid MoE): loader and forward in their own file (agent gl2).
#[path = "glm/glm_dsa.rs"]
pub(crate) mod glm_dsa;
// GLM-5.3-Flash (`glm5-next`: hyper-connections, KDA + nope MLA with a k-pool indexer, sigmoid MoE): loader, forward and session state in their own file (agent gl3).
#[path = "glm/glm_next.rs"]
pub(crate) mod glm_next;
// Ling-3.0-tiny (`bailingmoe3`, experimental: KDA + MLA + sigmoid MoE with expert groups): loader, forward and session state in their own file.
#[path = "bailing3/mod.rs"]
pub(crate) mod bailing3;
// Inkling 2 (`inkling2`, `inkling2_loop` with loop.count 1; experimental): loader, forward and session state in their own file tree (round a46, stage 1).
#[path = "inkling2/mod.rs"]
pub(crate) mod inkling2;
/// DeepSeek-V2 (MLA) against a naive f64 reference on a synthetic model.
#[cfg(test)]
#[path = "deepseek2/ds2_tests.rs"]
pub(crate) mod ds2_tests;

// Laguna (Poolside): sigmoid-routed MoE with a shared expert, a softplus attention gate and two RoPE settings; own file, same pattern.
#[path = "dsv41/wire.rs"]
mod ds41;
#[path = "laguna/lag.rs"]
pub(crate) mod lag;
// NVIDIA Nemotron-H (`nemotron_h`, `nemotron_h_moe`, experimental): Mamba-2 + attention + MoE hybrid; loader, forward and session state in their own file.
#[path = "nemotron_h/nh.rs"]
pub(crate) mod nh;

// Mistral 5 Nano (`nemochonk`, experimental, a66): gated delta products + attention with an indexer + latent MoE over three residual streams.
#[path = "nemochonk/nc.rs"]
pub(crate) mod nc;

// Gemma 4 text (`gemma4`: E2B, E4B, 12B; D243 draft): per-layer geometry, K==V, KV sharing, per-layer embeddings; own file, same pattern.
#[path = "gemma4.rs"]
pub(crate) mod gemma4;
// Gemma 4 MTP drafter (`gemma4-assistant`, a20): a second small model that reads the chat model's cache; own file.
#[path = "gemma4_mtp.rs"]
pub(crate) mod gemma4_mtp;
#[cfg(test)]
#[path = "gemma4_tests.rs"]
pub(crate) mod gemma4_tests;

/// Gemma 2 contra uma referência ingênua em f64 e os formatos de chat novos (modelos sintéticos, D94), num arquivo à parte.
#[cfg(test)]
#[path = "new_arch_tests.rs"]
mod new_arch_tests;
// Aion 1.0 Instruct (a74, experimental): the Qwen3 layer with sliding and full layers, and its tests
#[path = "aion.rs"]
pub(crate) mod aion;
/// Quark 150M (a76, experimental): value residual, convolution blended with sliding attention, ReLU squared, depth-scaled residuals; its tests are `quark_tests.rs`.
#[path = "quark.rs"]
pub(crate) mod quark;
#[cfg(test)]
#[path = "aion_tests.rs"]
mod aion_tests;
// Spark-X2.5 (a76, experimental): the gate of the attention heads, the exact GELU, one rotary plan per kind of layer and the pre-tokenizer, and its tests
#[path = "spark25.rs"]
pub(crate) mod spark25;
#[cfg(test)]
#[path = "spark25_tests.rs"]
mod spark25_tests;
// K2-Horizon 3.7B (a76, experimental): the plain dense layer with a group RMS norm, its refusals, its pre-tokenizer, and its tests
#[path = "k2h.rs"]
pub(crate) mod k2h;
#[cfg(test)]
#[path = "k2h_tests.rs"]
mod k2h_tests;
// HRM-Text (DFM Mimir, a76, experimental): the low/high cycle schedule over a gated layer, in the causal mode of llama.cpp, and its tests
#[path = "hrm.rs"]
pub(crate) mod hrm;
#[cfg(test)]
#[path = "hrm_tests.rs"]
mod hrm_tests;
// Mellum 2.1 (a71, experimental): layer kinds, refusals and chat history of the architecture, and its tests
#[path = "mellum.rs"]
pub(crate) mod mellum;
#[cfg(test)]
#[path = "a71_moe_kit.rs"]
mod a71_moe_kit;
#[cfg(test)]
#[path = "mellum_tests.rs"]
mod mellum_tests;
// Maple preview 20B-A1B (a76, experimental): layer kinds, refusals and the clamped SwiGLU of the experts, and its tests
#[path = "maple.rs"]
pub(crate) mod maple;
#[cfg(test)]
#[path = "maple_tests.rs"]
mod maple_tests;
// Hunyuan dense (Hy-MT3 1.8B, a70): the plan of the architecture and its tests
#[path = "hunyuan.rs"]
pub(crate) mod hunyuan;
#[cfg(test)]
#[path = "hunyuan_tests.rs"]
mod hunyuan_tests;
// Nanbeige4.3 (A28): the looped layer list against an f64 reference, and its prompt
#[cfg(test)]
const NANBEIGE_PHYS: usize = 2;
#[cfg(test)]
#[path = "nanbeige_tests.rs"]
mod nanbeige_tests;

/// Gemma 3 attention scale (27B rule and the `gemma3.attention.scale` key) against an f64 reference (round a24).
#[cfg(test)]
#[path = "gemma3_scale_tests.rs"]
mod gemma3_scale_tests;

/// Round a74: the first Gemma (CodeGemma), the biases of Granite Code and the older linear RoPE key of DeepSeek-Coder against an f64 reference.
#[cfg(test)]
#[path = "a74_code3_model_tests.rs"]
mod a74_code3_model_tests;

/// Muse Glimmer (ROADMAP item 128) on a synthetic model against an f64 reference.
#[cfg(test)]
#[path = "muse_tests.rs"]
mod muse_tests;

/// GLM-OCR text model against a naive f64 reference on a synthetic model.
#[cfg(test)]
#[path = "glm_text_tests.rs"]
mod glm_text_tests;

/// LoRA adapters (D127): tests on synthetic models and adapters.
#[cfg(test)]
#[path = "lora_tests.rs"]
pub(crate) mod lora_tests;

/// No-change guard of the GGUF load path (MLX/HF project): recorded hashes on tiny synthetic models.
#[cfg(test)]
#[path = "spec_tests.rs"]
mod spec_tests;
#[cfg(test)]
#[path = "forced_tests.rs"]
mod forced_tests; // A70: the text a grammar forces
#[cfg(test)]
#[path = "think_limit_tests.rs"]
mod think_limit_tests; // A64: the limit of the thinking
// Continuous batching, model side (`forward_multi`: one decode token for each of several sessions in one pass); see `batch.rs`.
#[path = "multi.rs"]
pub(crate) mod multi;
#[cfg(test)]
#[path = "multi_tests.rs"]
mod multi_tests;
#[cfg(test)]
#[path = "attn_block_tests.rs"]
mod attn_block_tests;
#[cfg(test)]
#[path = "a77_dec_model_tests.rs"]
mod a77_dec_model_tests; // a77: the decode candidates of `forward` against the old routes, bit for bit
#[cfg(test)]
#[path = "batch_spike_tests.rs"]
mod batch_spike_tests;
#[cfg(test)]
#[path = "golden_tests.rs"]
pub(crate) mod golden_tests;
#[cfg(test)]
#[path = "loadmem_tests.rs"]
mod loadmem_tests;
/// Synthetic MoE models for the GPU tests (mB).
#[cfg(test)]
#[path = "gpu_moe_kit.rs"]
pub(crate) mod gpu_moe_kit;
/// PEFT adapters and the LoRA of the experts and the router of MoE models (D507).
#[cfg(test)]
#[path = "lora_peft_tests.rs"]
mod lora_peft_tests;
#[cfg(test)]
#[path = "mxfp4_tests.rs"]
pub(crate) mod mxfp4_tests;
/// NVFP4 weights (`nvfp4.rs`, ggml 40): hand-worked blocks, the kernels of 1, 4 and 8 activations, the GGUF reading, planted defects.
#[cfg(test)]
#[path = "nvfp4_tests.rs"]
mod nvfp4_tests;
/// Q1_0, Q2_0 and PTQ1_0 weights (`lowbit.rs`): hand-computed blocks, the kernels of 1, 4 and 8 activations, a tiny model.
#[cfg(test)]
#[path = "lowbit_tests.rs"]
mod lowbit_tests;
/// TQ1_0 and TQ2_0 weights (`lowbit.rs`, ggml 34 and 35): hand-computed blocks, the kernels of 1, 4 and 8 activations, a tiny model.
#[cfg(test)]
#[path = "lowbit_tq_tests.rs"]
mod lowbit_tq_tests;
/// Prefetch hint, bounded expert cache and lazy repack of the routed experts of a MoE (ROADMAP item 49), all off by default.
#[path = "moe_stream.rs"]
pub(crate) mod moe_stream;
/// Pin and stream (ROADMAP-PERFORMANCE P12, a56): a fixed set of layers stays, the others are read ahead from the file and given back; off by default.
#[path = "layer_stream.rs"]
pub(crate) mod layer_stream;
/// Cache blocking of the batched multiplication (P23, a55): the shapes of the tiles, off with `BURITI_NO_MM_BLOCK=1`.
#[path = "mmblock.rs"]
pub(crate) mod mmblock;
#[cfg(test)]
#[path = "mmblock_tests.rs"]
mod mmblock_tests;
/// Prompt reading through Apple's Accelerate library, off by default (`BURITI_ACCELERATE=1`, macOS only, a65).
#[path = "blas.rs"]
pub(crate) mod blas;
/// macOS on Apple Silicon: the way a loaded model reads its prompts, chosen by a short trial at the load (a72).
#[path = "macauto.rs"]
pub(crate) mod macauto;

use super::{
    gguf::{Dtype, Gguf, Value},
    kernels::{dot_row_q, dot_row_q_x4, dot_row_q_x8, Act, ActCache},
    lora::{self, LoraSet},
    repack::{Kind32, Repacked},
    repack_ik::IkKind,
    repack_iq::IqKind,
    f16::store_f16,
    kvq4::{self, KvKind, Q4Blk},
    kvq8::{self, quantize_row, KvView, Q8Blk, BLOCK_BYTES},
    vmath::{attend_group, gelu_mul, silu_mul},
    quant::{dequant_row, dot_f32, dot_row, f16_to_f32},
    tokenizer::Tokenizer,
};

pub struct Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub n_ctx_train: usize,
    pub n_vocab: usize,
    /// RoPE de pares adjacentes (Llama) em vez de pares (i, i + hd/2) (Qwen2/NeoX)
    pub rope_norm: bool,
    /// Gemma: multiplica o embedding por sqrt(n_embd)
    pub embed_scale: f32,
    /// GeGLU (Gemma) em vez de SwiGLU
    pub gelu: bool,
    /// janela deslizante das camadas locais (Gemma 3); 0 = atenção completa em todas
    pub window: usize,
    /// dimensões de cada cabeça que recebem RoPE (RoPE parcial no Phi-4-mini; = head_dim nos demais)
    pub n_rot: usize,
    /// fator que multiplica cos e sen do RoPE (`attn_factor` do longrope; 1 nos demais)
    pub rope_mscale: f32,
    /// mistura de especialistas (MoE): quantos há e quantos cada token usa (0 = FFN densa)
    pub n_expert: usize,
    pub n_expert_used: usize,
    /// MoE: renormaliza os pesos dos especialistas escolhidos para somarem 1 (Granite-MoE; o OLMoE não)
    pub moe_norm: bool,
    /// escala das pontuações de atenção no lugar de 1/√head_dim (Granite); 0 = a padrão
    pub att_scale: f32,
    /// fator que multiplica a saída da atenção e da FFN antes da soma residual (Granite; 1 nos demais)
    pub residual_scale: f32,
    /// os logits são divididos por este valor (Granite); 0 = sem
    pub logit_scale: f32,
    /// Gemma 2: soft capping das pontuações de atenção, `cap · tanh(s / cap)`; 0 = sem
    pub att_softcap: f32,
    /// Gemma 2: o mesmo nos logits finais; 0 = sem
    pub final_softcap: f32,
}

/// Especialistas de uma camada MoE. Cada um é uma fatia (por linhas) dos tensores 3D do arquivo.
struct Moe {
    /// roteador: `n_expert` linhas de `n_embd` valores em f32
    gate_inp: Vec<f32>,
    experts: Vec<Expert>,
    /// gpt-oss (D171): router bias and the per-expert biases; `None` for every other MoE model
    oss: Option<MoeOss>,
}

/// The extra tensors of a gpt-oss MoE layer: `router_b` has `n_expert` values, `gate_b`/`up_b` have `n_expert * n_ff` and
/// `down_b` has `n_expert * n_embd` (expert `e` owns the floats `e * dim ..`).
struct MoeOss {
    router_b: Vec<f32>,
    gate_b: Vec<f32>,
    up_b: Vec<f32>,
    down_b: Vec<f32>,
}

#[derive(Clone)]
struct Expert {
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

/// O reempacotamento copia os pesos para a memória própria do processo; um arquivo que ocupa mais da metade da RAM fica
/// no mmap (o sistema descarta e relê as páginas conforme precisa), mais lento mas sem estourar a memória (D90).
fn too_big_to_copy(file_bytes: usize) -> bool {
    // measurements only (test builds): run a small file the way a file larger than half of the RAM runs
    #[cfg(test)]
    if std::env::var_os("BURITI_TEST_AS_TOO_BIG").is_some() {
        return true;
    }
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let total = sys.total_memory();
    total > 0 && file_bytes as u64 > total / 2
}

/// Escolhe os `k` especialistas de um token a partir das pontuações do roteador: softmax sobre TODOS, os `k` maiores
/// (empate: o de menor índice), renormalizados se `norm` (como o `build_moe_ffn` do llama.cpp). Devolve em ordem de
/// índice: é a ordem da soma, igual no caminho de um token e no lote.
pub(crate) fn moe_select(logits: &[f32], k: usize, norm: bool) -> Vec<(usize, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<(usize, f32)> = logits.iter().map(|&x| (x - max).exp()).enumerate().collect();
    let sum: f32 = p.iter().map(|&(_, v)| v).sum();
    p.iter_mut().for_each(|e| e.1 /= sum);
    p.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    p.truncate(k);
    if norm {
        let s: f32 = p.iter().map(|&(_, v)| v).sum();
        p.iter_mut().for_each(|e| e.1 /= s);
    }
    p.sort_by_key(|e| e.0);
    p
}

/// Pontuações do roteador para um token (produto em f32, sem quantizar a entrada).
pub(crate) fn moe_logits(gate_inp: &[f32], h: &[f32]) -> Vec<f32> {
    gate_inp.chunks_exact(h.len()).map(|row| dot_f32(row, h)).collect()
}

/// Planted bugs of the round a19 tests: the value of `BURITI_PLANT_A19_<name>` (0 = off). Test builds only.
#[cfg(test)]
pub(crate) fn a19_plant(name: &str) -> u32 {
    std::env::var(format!("BURITI_PLANT_A19_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Planted bugs of the round a20 tests: the value of `BURITI_PLANT_A20_<name>` (0 = off). Test builds only.
#[cfg(test)]
pub(crate) fn a20_plant(name: &str) -> u32 {
    std::env::var(format!("BURITI_PLANT_A20_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Planted bugs of the round a24 tests: the value of `BURITI_PLANT_A24_<name>` (0 = off). Test builds only.
#[cfg(test)]
pub(crate) fn a24_plant(name: &str) -> u32 {
    std::env::var(format!("BURITI_PLANT_A24_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Planted bugs of the a26 round (`BURITI_PLANT_A26_<NAME>=<n>`).
#[cfg(test)]
pub(crate) fn a26_plant(name: &str) -> u32 {
    std::env::var(format!("BURITI_PLANT_A26_{name}")).ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Planted bugs of the Nanbeige tests (`BURITI_PLANT_A28_NANBEIGE`): 1 no norm between the passes, 2 the norm also after the last pass,
/// 3 a later pass reuses the KV slot of the first, 4 `num_loops` ignored by the loader, 5 NeoX RoPE pairing, 6 the batch path alone skips the norm.
#[cfg(test)]
pub(crate) fn a28_plant() -> u32 {
    std::env::var("BURITI_PLANT_A28_NANBEIGE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[cfg(test)]
fn a28_loop_norm(on: bool, li: usize, n_phys: usize, total: usize, batch: bool) -> bool {
    let nb = a28_plant();
    let end_of_pass = (li + 1) % n_phys == 0;
    on && nb != 1 && !(batch && nb == 6) && end_of_pass && (li + 1 < total || nb == 2)
}

pub(crate) fn a28_plant_loader() -> u32 {
    #[cfg(test)]
    {
        a28_plant()
    }
    #[cfg(not(test))]
    {
        0
    }
}

/// `BURITI_PLANT_A28_PHIWIN`: the Phi-3 sliding window read one key too wide (1), one too narrow (2) or ignored, as llama.cpp does (3).
#[cfg(test)]
fn a28_phi_window(window: usize) -> usize {
    let phiwin: u32 = std::env::var("BURITI_PLANT_A28_PHIWIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if phiwin == 1 {
        window + 1
    } else if phiwin == 2 {
        window.saturating_sub(1)
    } else if phiwin == 3 {
        0
    } else {
        window
    }
}

/// Planted bugs of the last-layer skip (`BURITI_PLANT_A28_LASTSKIP=<n>`, list in `lastskip_tests.rs`).
#[cfg(test)]
fn a28_lastskip_plant() -> u32 {
    std::env::var("BURITI_PLANT_A28_LASTSKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[cfg(test)]
thread_local! {
    /// Rows the last-layer skip left out in this thread's last `forward_batch` (tests prove that the skip really happens).
    pub(crate) static LAST_SKIPPED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `BURITI_NO_LAST_SKIP=1` (diagnostic, environment only, read once): run the last layer of a prefill batch for every row,
/// as before. Same output either way; it exists to measure the gain.
fn last_skip_off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("BURITI_NO_LAST_SKIP").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// First row of the last layer whose output is read: after its K and V are stored, the rest of that layer only feeds the
/// logits of the LAST token, and only when the batch asks for them (llama.cpp does the same with `ggml_get_rows`).
fn last_layer_from(n: usize, want_logits: bool) -> usize {
    let from = if want_logits { n - 1 } else { n };
    #[cfg(test)]
    let from = if a28_lastskip_plant() == 1 { n } else { from }; // planted: the last token is skipped too
    from
}

/// GSCALE=4: the attention kernels forget the scale of the file from layer 30 on (only a deep test can see it).
#[cfg(test)]
fn a26_deep_scale(li: usize, scale: f32, hd: usize) -> f32 {
    if a26_plant("GSCALE") == 4 && li >= 30 { 1.0 / (hd as f32).sqrt() } else { scale }
}

/// Ponteiro mutável que pode atravessar threads: o `matmat` o usa para que cada tarefa escreva só nas
/// suas colunas do destino (intervalos disjuntos). Ver o comentário de segurança no uso.
struct SyncPtr(*mut f32);
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}
impl SyncPtr {
    #[inline(always)]
    fn ptr(&self) -> *mut f32 {
        self.0
    }
}

/// Matriz [rows x cols]: `rows` = saídas, `cols` = entradas (cada linha é contígua e quantizada por blocos).
#[derive(Clone)]
pub struct Tensor {
    dtype: Dtype,
    rows: usize,
    cols: usize,
    off: usize,
    row_bytes: usize,
    /// Q4_K, Q5_K ou Q6_K reempacotado em grupos de 8 linhas (`repack.rs`): quando existe, TODAS as multiplicações
    /// deste tensor (um token ou lote) passam por ele, nunca pelo layout original do mmap (a ordem de
    /// soma em float difere entre os dois e o prefill tem de dar o mesmo resultado que a geração).
    /// Só tensores Q4_K/Q6_K das camadas com linhas múltiplas de 8 e colunas múltiplas de 256; o embedding e
    /// a saída (lidos linha a linha / possivelmente compartilhados) e os outros formatos ficam sem.
    rep: Option<std::sync::Arc<Repacked>>,
}

impl Tensor {
    /// `rows x cols` weights stored plainly from byte `off` of the buffer given to `matmat_mm` (8-bit copies made at load time, a70).
    pub(crate) fn plain(dtype: Dtype, rows: usize, cols: usize, off: usize) -> Tensor {
        let (be, bb) = dtype.block();
        Tensor { dtype, rows, cols, off, row_bytes: cols / be * bb, rep: None }
    }

    /// Fatia de `count` linhas a partir da linha `start` (as linhas são contíguas): Q/K/V e gate/up
    /// fundidos (Phi-3) viram tensores independentes sem copiar nada.
    fn slice_rows(&self, start: usize, count: usize) -> Tensor {
        debug_assert!(self.rep.is_none(), "slice before repacking");
        Tensor { dtype: self.dtype, rows: count, cols: self.cols, off: self.off + start * self.row_bytes, row_bytes: self.row_bytes, rep: None }
    }

    /// Reempacota este tensor (se for Q4_K ou Q6_K elegível); devolve os bytes do mmap que ficaram sem uso.
    /// `BURITI_NO_REPACK_Q6=1` deixa os Q6_K no layout original (diagnóstico).
    fn try_repack(&mut self, mm: &[u8]) -> usize {
        // the lazy repack of the streamed experts (moe_stream.rs) keeps the IQ tensors in the plain layout
        self.try_repack_with(mm, false)
    }

    /// `try_repack`; `iq_ok` = the memory rule of the IQ layout (`repack_iq::rule_allows`) said yes for this model.
    fn try_repack_with(&mut self, mm: &[u8], iq_ok: bool) -> usize {
        if self.rep.is_some() {
            return 0;
        }
        let n = self.rows * self.row_bytes;
        self.rep = match self.dtype {
            // ARM64: `new` is x86-only (None there), `new_arm` is ARM64-only (None on x86): bit-identical to the NEON kernels of neon.rs
            Dtype::Q4K => Repacked::new(&mm[self.off..self.off + n], self.rows, self.cols).or_else(|| Repacked::new_arm(super::repack::ArmKind::Q4K, &mm[self.off..self.off + n], self.rows, self.cols)),
            // Q5_K (D84): chave de diagnostico BURITI_NO_REPACK_Q5K
            Dtype::Q5K if super::repack::q5k_enabled() => Repacked::new_q5(&mm[self.off..self.off + n], self.rows, self.cols).or_else(|| Repacked::new_arm(super::repack::ArmKind::Q5K, &mm[self.off..self.off + n], self.rows, self.cols)),
            Dtype::Q6K if super::repack::q6_enabled() => Repacked::new_q6(&mm[self.off..self.off + n], self.rows, self.cols).or_else(|| Repacked::new_arm(super::repack::ArmKind::Q6K, &mm[self.off..self.off + n], self.rows, self.cols)),
            // formatos de bloco de 32 (D81); cada um tem a sua chave de diagnóstico BURITI_NO_REPACK_<formato>
            Dtype::Q8_0 if super::repack::enabled32(Kind32::Q8_0) => Repacked::new32(Kind32::Q8_0, &mm[self.off..self.off + n], self.rows, self.cols).or_else(|| Repacked::new_arm(super::repack::ArmKind::Q8_0, &mm[self.off..self.off + n], self.rows, self.cols)),
            Dtype::Q5_0 if super::repack::enabled32(Kind32::Q5_0) => Repacked::new32(Kind32::Q5_0, &mm[self.off..self.off + n], self.rows, self.cols).or_else(|| Repacked::new_arm(super::repack::ArmKind::Q5_0, &mm[self.off..self.off + n], self.rows, self.cols)),
            Dtype::Q4_0 if super::repack::enabled32(Kind32::Q4_0) => Repacked::new32(Kind32::Q4_0, &mm[self.off..self.off + n], self.rows, self.cols).or_else(|| Repacked::new_arm(super::repack::ArmKind::Q4_0, &mm[self.off..self.off + n], self.rows, self.cols)),
            // Q4_1 (round a59, ROADMAP 102): ARM64 only (None on x86); the same bits as the plain NEON kernel; switch BURITI_NO_REPACK_Q4_1
            Dtype::Q4_1 if super::repack::q4_1_enabled() => Repacked::new_arm(super::repack::ArmKind::Q4_1, &mm[self.off..self.off + n], self.rows, self.cols),
            // Q2_K / Q3_K (k10): bit-identical to the original kernels; switches BURITI_NO_REPACK_Q2K / _Q3K
            Dtype::Q2K if super::repack_ik::enabled_ik(IkKind::Q2K) => Repacked::new_ik(IkKind::Q2K, &mm[self.off..self.off + n], self.rows, self.cols),
            Dtype::Q3K if super::repack_ik::enabled_ik(IkKind::Q3K) => Repacked::new_ik(IkKind::Q3K, &mm[self.off..self.off + n], self.rows, self.cols),
            // IQ4_NL (k10): the Q4_0 layout with the table kernel; switch BURITI_NO_REPACK_IQ4NL
            Dtype::IQ4NL if super::repack::enabled32(Kind32::Iq4Nl) => Repacked::new32(Kind32::Iq4Nl, &mm[self.off..self.off + n], self.rows, self.cols),
            // the other IQ formats (round a38): adaptive, bit-identical to the plain kernels; the memory rule, the switch BURITI_NO_REPACK_IQ and the
            // self-test with its fall back are in repack_iq.rs
            d if iq_ok => match IqKind::of(d) {
                Some(k) if super::repack_iq::enabled_iq(k) => Repacked::new_iq(k, &mm[self.off..self.off + n], self.rows, self.cols),
                _ => None,
            },
            _ => None,
        }
        .map(std::sync::Arc::new);
        if self.rep.is_some() { n } else { 0 }
    }

    /// `try_repack`, then at once releases the original pages of a mapped file (P26): releasing them only after the last layer kept
    /// the file and the copy resident together. Returns `(source bytes repacked, bytes released)`. An in-memory GGUF is left to
    /// the caller.
    fn repack_release(&mut self, g: &Gguf) -> (usize, usize) {
        // the loaders of the other architectures keep the IQ tensors in the plain layout
        self.repack_release_iq(g, false)
    }

    /// `repack_release` with the verdict of the memory rule of the IQ layout (`iq_ok`, see `iq_repack_decision`).
    fn repack_release_iq(&mut self, g: &Gguf, iq_ok: bool) -> (usize, usize) {
        // an MLX 4-bit folder lives in memory and keeps its original bytes, so the copy is made only while the free RAM allows it
        if self.dtype == Dtype::Q4_1 && !g.mmap.is_map() && !super::repack::q4_1_copy_fits(self.rows * self.row_bytes) {
            return (0, 0);
        }
        let b = self.try_repack_with(&g.mmap, iq_ok);
        let mut freed = 0;
        if b > 0 {
            crate::native::loadmem::event('R', self.off);
            if g.mmap.is_map() && !crate::native::loadmem::plant(1) {
                freed = release_pages(&g.mmap, self.off, b);
                crate::native::loadmem::event('F', self.off);
            }
        }
        (b, freed)
    }

    #[inline]
    fn row<'a>(&self, mm: &'a [u8], r: usize) -> &'a [u8] {
        let s = self.off + r * self.row_bytes;
        &mm[s..s + self.row_bytes]
    }
}

struct Layer {
    /// normalização RMS por cabeça em Q e K (Qwen3, Gemma 3); vazio = sem
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// Hunyuan dense: `q_norm` and `k_norm` are applied AFTER the RoPE (`hunyuan.rs`); false for every other model
    norm_after_rope: bool,
    /// normas extras depois da atenção e da FFN, antes da soma residual (Gemma 3); vazio = sem
    post_attn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    /// a atenção desta camada usa janela deslizante
    swa: bool,
    /// camada local do Gemma 3: RoPE com theta local
    local: bool,
    /// SmolLM3: this layer has no RoPE (llama.cpp: no_rope_layer_step = 4, so layers 3, 7, 11, ...)
    nope: bool,
    /// K2-Horizon (`k2h.rs`): the norms of this layer are taken over this many contiguous slices; 1 (the ordinary RMS norm) for every other model
    norm_groups: usize,
    attn_norm: Vec<f32>,
    wq: Tensor,
    bq: Vec<f32>,
    wk: Tensor,
    bk: Vec<f32>,
    wv: Tensor,
    bv: Vec<f32>,
    wo: Tensor,
    /// gpt-oss: bias of the attention output projection (empty = none)
    bo: Vec<f32>,
    /// gpt-oss: one learned attention-sink logit per query head (empty = none)
    sinks: Vec<f32>,
    ffn_norm: Vec<f32>,
    w_gate: Tensor,
    w_up: Tensor,
    w_down: Tensor,
    /// camada MoE: `w_gate`/`w_up`/`w_down` ficam vazios e a FFN é a dos especialistas
    moe: Option<Moe>,
    /// Muse Glimmer (ROADMAP item 128): the attention output gate and the epsilon of the norms after attention and FFN
    muse: Option<MuseLayer>,
    /// Spark-X2.5 (a76): the gate of the attention heads and the rotary frequencies of this layer (`spark25.rs`); `None` for every other model
    spark: Option<spark25::Extra>,
    /// a74: Granite Code (arch `llama`): the biases of the attention output and of the feed-forward matrices; `None` for every other model
    xb: Option<LinBias>,
}

/// The optional biases of the `llama` graph of llama.cpp b13683 (`src/models/llama.cpp`: `wo_b`, `ffn_gate_b`, `ffn_up_b`, `ffn_down_b`), which the
/// Granite Code base models carry (a74). Each vector is empty when the file has no such tensor. They are added in f32 right after the matrix product
/// (and the LoRA term), in the three CPU paths in the same order; the GPU and the LoRA trainer refuse such a model.
struct LinBias {
    o: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

/// Adds `b` to every row of `rows` (rows of `b.len()` values); an empty `b` does nothing.
#[inline]
fn add_bias_rows(rows: &mut [f32], b: &[f32]) {
    if b.is_empty() {
        return;
    }
    for r in rows.chunks_mut(b.len()) {
        for (a, v) in r.iter_mut().zip(b) {
            *a += v;
        }
    }
}

/// RMS norm of every head (or of the whole vector, by the length of `w`); an empty `w` does nothing.
fn norm_heads(x: &mut [f32], w: &[f32], eps: f32) {
    if !w.is_empty() {
        x.chunks_mut(w.len()).for_each(|h| rmsnorm_inplace(h, w, eps));
    }
}

/// Muse Glimmer (llama.cpp `src/models/muse-glimmer.cpp`, MIT): the attention output is multiplied by `sigmoid(gate . x)` (x = the
/// normed attention input) before `attn_output`; the embedding goes through a norm without weights.
struct MuseLayer {
    gate: Tensor,
    post_eps: f32,
}

/// `x[i] *= sigmoid(gate[i])`
fn sigmoid_mul(x: &mut [f32], gate: &[f32]) {
    x.iter_mut().zip(gate).for_each(|(a, g)| *a *= 1.0 / (1.0 + (-*g).exp()));
}

/// The norm without weights of the Muse Glimmer embedding.
fn unit_rms(v: &mut [f32], eps: f32) {
    let inv = 1.0 / (dot_f32(v, v) / v.len() as f32 + eps).sqrt();
    v.iter_mut().for_each(|x| *x *= inv);
}

pub struct Model {
    pub cfg: Config,
    pub tok: Tokenizer,
    gguf: Gguf,
    layers: Vec<Layer>,
    embd: Tensor,
    output: Tensor,
    out_norm: Vec<f32>,
    inv_freq: Vec<f32>,
    /// frequências do RoPE das camadas locais (igual a `inv_freq` fora do Gemma 3)
    inv_freq_local: Vec<f32>,
    /// frequências do longrope para contexto acima de `n_ctx_orig` (vazio se o modelo não tem)
    inv_freq_long: Vec<f32>,
    n_ctx_orig: usize,
    /// mistral3: `(attention.temperature_scale, floor)`, Q is scaled after RoPE by `ln(floor(pos / floor) + 1) * scale + 1`; `None` = no scaling
    attn_temp: Option<mistral3::AttnTemp>,
    /// pesos e extras do StarCoder2 (nesse caso `layers` fica vazio e `forward*` desviam para `starcoder2.rs`)
    sc2: Option<starcoder2::Sc2>,
    /// Qwen3.5 (Gated DeltaNet): weights and layout (then `layers` is empty and `forward*` go to `qwen35.rs`)
    q35: Option<qwen35::Q35>,
    /// Qwen3.8-Flash-Next: layers, n-gram embedding and QSA settings; `Some` switches `forward*` to `qwen4exp/q4x.rs` (then `layers` is empty)
    q4x: Option<q4x::Q4x>,
    /// Qwen3-VL: 3D rotary positions and DeepStack (D105)
    mrope: Option<Mrope>,
    /// LoRA adapters (D127), added to the output of the layer matrices; `None` = the path is untouched
    lora: Option<std::sync::Arc<LoraSet>>,
    /// Laguna: layers, RoPE settings and router; `Some` switches `forward*` to `laguna/lag.rs` (then `layers` is empty)
    lag: Option<lag::Lag>,
    /// Gemma 4 text: layers, per-layer geometry, RoPE tables and the per-layer embeddings; `Some` switches `forward*` to `gemma4.rs` (then `layers` is empty)
    g4: Option<gemma4::G4>,
    /// gpt-oss (D171): YaRN RoPE parameters; `Some` switches `forward*` to `gptoss/oss.rs`
    oss: Option<oss::Oss>,
    /// DeepSeek-V2 (MLA): weights, YaRN and the attention shape; `Some` switches `forward*` to `deepseek2/ds2.rs`
    ds2: Option<ds2::Ds2>,
    /// GLM-5.3 (`glm-dsa`): weights and shape; `Some` switches `forward*` to `glm/glm_dsa.rs`
    glm: Option<glm_dsa::GlmDsa>,
    /// Ling-3.0-tiny (`bailingmoe3`): weights and shape; `Some` switches `forward*` to `bailing3/mod.rs` (then `layers` is empty)
    bl3: Option<bailing3::Bl3>,
    /// Inkling 2 (`inkling2`): weights and shape; `Some` switches `forward*` to `inkling2/mod.rs` (then `layers` is empty)
    ink: Option<inkling2::Ink>,
    /// DeepSeek-V4.1 (experimental): bound weights; `Some` switches `forward*` to `dsv41/wire.rs` (then `layers` is empty)
    ds41: Option<super::dsv41::Dsv41>,
    /// Nemotron-H (experimental): weights and layer kinds; `Some` switches `forward*` to `nemotron_h/nh.rs` (then `layers` is empty)
    nh: Option<nh::Nh>,
    /// Mistral 5 Nano (experimental): `Some` switches `forward*` to `nemochonk/nc.rs` (then `layers` is empty)
    nc: Option<nc::Nc>,
    /// Quark (experimental): weights and layer kinds; `Some` switches `forward*` to `quark.rs` (then `layers` is empty)
    qk: Option<quark::Quark>,
    /// `kv_type = "q8_0"` was asked for (set once after loading, read by `new_session`): see `kvq8.rs` and `set_kv_type`
    kv_q8: std::sync::atomic::AtomicBool,
    /// the same for `kv_type = "q4_0"` (`kvq4.rs`); at most one of the two is set
    kv_q4: std::sync::atomic::AtomicBool,
}

/// Qwen3-VL text model (llama.cpp b12606, `src/models/qwen3vl.cpp` and the interleaved M-RoPE of `ggml`, MIT).
struct Mrope {
    /// how many rotary pairs follow the temporal, row and column position (`rope.dimension_sections`)
    sections: [usize; 3],
    /// Qwen3-VL turns the pairs in an interleaved pattern (imrope); GLM-OCR uses plain sections (t, then h, then w)
    interleaved: bool,
    /// the first layers that receive DeepStack image features after their output
    n_deepstack: usize,
}

/// One image in the token sequence: the `nx * ny` positions from `start` hold image vectors, in row-major order of the
/// token grid. Images are listed in sequence order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageSpan {
    pub start: usize,
    pub nx: usize,
    pub ny: usize,
}

/// `[temporal, row, column]` position of the token at sequence index `i` (llama.cpp `mtmd_image_tokens_get_decoder_pos`):
/// text uses one counter for all three; every vector of an image has the temporal position where the image starts, plus
/// its row and column; the image then advances the counter by `max(nx, ny)` only.
pub fn mrope_position(spans: &[ImageSpan], i: usize) -> [usize; 3] {
    // positions saved so far: an image occupies nx*ny sequence slots but only max(nx, ny) positions
    let mut saved = 0;
    for s in spans {
        let n = s.nx * s.ny;
        if i < s.start {
            break;
        }
        if i < s.start + n {
            let p0 = s.start - saved;
            let k = i - s.start;
            return [p0, p0 + k / s.nx, p0 + k % s.nx];
        }
        saved += n - s.nx.max(s.ny);
    }
    [i - saved; 3]
}

/// Which position turns rotary pair `j` in the interleaved M-RoPE: 0 temporal, 1 row, 2 column, 3 the unused 4th one
/// (always 0 for this model). Same choice as `ggml_mrope_cache_init` with `is_imrope`.
fn mrope_axis(j: usize, s: [usize; 3], interleaved: bool) -> usize {
    if !interleaved {
        // plain M-RoPE (`ggml_mrope_cache_init` without `is_imrope`): the pairs are cut into the temporal, row and column sections
        // in this order; whatever is left over uses the 4th (always 0) position
        return if j < s[0] { 0 } else if j < s[0] + s[1] { 1 } else if j < s[0] + s[1] + s[2] { 2 } else { 3 };
    }
    if j % 3 == 1 && j < 3 * s[1] {
        1
    } else if j % 3 == 2 && j < 3 * s[2] {
        2
    } else if j % 3 == 0 && j < 3 * s[0] {
        0
    } else {
        3
    }
}

/// `(sin, cos)` of every rotary pair of a token at `[t, h, w]`.
fn mrope_cs(out: &mut [(f32, f32)], pos: [usize; 3], inv_freq: &[f32], sections: [usize; 3], interleaved: bool, mscale: f32) {
    for (j, o) in out.iter_mut().enumerate() {
        let axis = mrope_axis(j, sections, interleaved);
        let p = if axis < 3 { pos[axis] } else { 0 };
        let (sin, cos) = rope_sin_cos(p as f32 * inv_freq[j]);
        *o = (sin * mscale, cos * mscale);
    }
}

/// Estado de uma conversa: KV cache + buffers de trabalho.
pub struct Session {
    pub tokens: Vec<u32>, // tokens cujo KV já está calculado (posições 0..len)
    /// chave (hash) das imagens cujos vetores estão no KV cache; 0 = nenhuma/desconhecida (D58: os ids de imagem são todos iguais,
    /// então o reaproveitamento de prefixo só vale além da 1ª posição de imagem se a chave coincidir)
    pub img_key: u64,
    /// quem escreveu o KV cache desta sessão (0 = ninguém ainda, 1 = CPU, 2 = GPU, D76): se o processador mudar, o cache não vale
    pub cache_owner: u8,
    /// adapter set (`Model::lora_key`) the KV cache was computed under; a cache from another set is never reused (D127)
    pub lora_key: u64,
    /// the adapters the request that holds this session asked for (a70): `None` = those of the settings (`Model::lora`),
    /// `Some(None)` = no adapter. Set by `set_adapters`, back to `None` when the request ends (`with_slot`).
    adapters: Option<Option<std::sync::Arc<LoraSet>>>,
    /// the experts on the card for the request that holds this session (a72): only `forward` uses it, `None` otherwise and by default
    pub(crate) expert_card: Option<std::sync::Arc<expert_card::Card>>,
    /// images in the current sequence, for the 3D positions of Qwen3-VL (empty for text and for other models). Whoever
    /// feeds image vectors sets it for the whole sequence before the first of them.
    pub spans: Vec<ImageSpan>,
    /// recurrent state of a Qwen3.5 session (D167); `None` for every other model. It cannot be cut like the KV cache: see `qwen35.rs`.
    pub(crate) rec: Option<qwen35::RecSlot>,
    /// QSA indexer cache of Qwen3.8-Flash-Next: per layer `raw key | pooled key` per position as f16 (empty for every other layer and model)
    ix: Vec<Vec<u16>>,
    /// Gemma 4 sliding buffer (`gemma4.rs`; also the LFM2/LFM3 one of `qwen35.rs`, A24): the first position held in row 0 of the sliding layers, and their window (0 = no buffer in this session)
    pub(crate) g4_base: usize,
    pub(crate) g4_window: usize,
    ctx: usize,
    k: Vec<Vec<u16>>, // KV cache em f16 (metade da memória); empty per layer when `q8` or `q4`
    v: Vec<Vec<u16>>,
    /// 8-bit KV cache (`kv_type = "q8_0"`, `kvq8.rs`): used instead of `k`/`v` when `q8`; empty per layer otherwise
    kq: Vec<Vec<Q8Blk>>,
    vq: Vec<Vec<Q8Blk>>,
    q8: bool,
    /// 4-bit KV cache (`kv_type = "q4_0"`, `kvq4.rs`): used when `q4`, empty per layer otherwise; `rot`: K and V are rotated before they are stored
    k4: Vec<Vec<Q4Blk>>,
    v4: Vec<Vec<Q4Blk>>,
    q4: bool,
    rot: bool,
    /// state of a DeepSeek-V4.1 session (`dsv41/mod.rs`); `None` for every other model
    pub(crate) ds41: Option<Box<super::dsv41::Session>>,
    /// indexer keys of the `glm-dsa` full layers (f32, `ctx * key_length` per full layer, empty elsewhere)
    gidx: Vec<Vec<f32>>,
    /// pipeline stage input/output of the call in progress (`stage.rs`); `None` for every ordinary session and between calls
    pub(crate) stage_io: Option<stage::StageIo>,
    /// intermediate hidden states asked for by the call in progress (`hidden_tap.rs`, FLUX.2 text encoder); `None` for everything else
    pub(crate) tap: Option<super::hidden_tap::HiddenTap>,
    /// (A40, Clef) when `Some`, the Qwen3.5 batch loop appends the final normed hidden row of EVERY position it computes (`Model::q35_hidden_all`, the decision head reads them); `None` for everything else
    pub(crate) all_hidden: Option<Vec<f32>>,
    /// (A68) the multi-token-prediction block of a Qwen3.5 file: its own cache and the hidden rows it still has to read (`qwen35_mtp.rs`); `None` until a request drafts with it
    pub(crate) mtp: Option<Box<qwen35::mtp::State>>,
    x: Vec<f32>,
    xn: Vec<f32>,
    tmp: Vec<f32>,
    q: Vec<f32>,
    kk: Vec<f32>,
    vv: Vec<f32>,
    att: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    scores: Vec<f32>,
    pub logits: Vec<f32>,
    /// the rows of the conversation left behind (`chat_stash.rs`), in memory only
    pub(crate) stash: Option<Box<super::chat_stash::Stash>>,
    /// its place among the sessions that run at the same time (`prefix_share.rs`); `None` with one request at a time
    pub(crate) seat: Option<super::prefix_share::Seat>,
    /// the KV cache was given back to the system (`drop_kv`): `with_slot` makes a new one before the next request
    pub(crate) hollow: bool,
}

impl Session {
    /// The adapters of the request that starts on this session (a70; see the field). The cache is compared later, in `run`.
    pub(crate) fn set_adapters(&mut self, a: Option<Option<std::sync::Arc<LoraSet>>>) {
        self.adapters = a;
    }

    pub fn ctx(&self) -> usize {
        self.ctx
    }

    /// Does this session keep the KV cache as 8-bit blocks?
    pub fn kv_is_q8(&self) -> bool {
        self.q8
    }

    /// How this session keeps its KV cache.
    pub fn kv_kind(&self) -> KvKind {
        if self.q4 {
            KvKind::Q4 { rot: self.rot }
        } else if self.q8 {
            KvKind::Q8
        } else {
            KvKind::F16
        }
    }

    /// Bytes the KV cache of this session occupies (both K and V, every layer that keeps one).
    pub fn kv_bytes(&self) -> usize {
        self.k.iter().chain(&self.v).map(|l| l.len() * 2).sum::<usize>() + self.kq.iter().chain(&self.vq).map(|l| l.len() * BLOCK_BYTES).sum::<usize>() + self.k4.iter().chain(&self.v4).map(|l| l.len() * kvq4::BLOCK_BYTES).sum::<usize>() + self.ds41.as_ref().map_or(0, |d| d.bytes())
    }

    /// The K/V rows of layer `li` as the attention reads them.
    #[inline]
    fn kv_view(&self, li: usize) -> KvView<'_> {
        if self.q8 {
            KvView::Q8 { k: &self.kq[li], v: &self.vq[li] }
        } else if self.q4 {
            KvView::Q4 { k: &self.k4[li], v: &self.v4[li], rot: self.rot }
        } else {
            KvView::F16 { k: &self.k[li], v: &self.v[li] }
        }
    }

    /// The 8-bit cache of the layer (tests), K and V.
    #[cfg(test)]
    pub(crate) fn kv_q8(&self) -> (&[Vec<Q8Blk>], &[Vec<Q8Blk>]) {
        (&self.kq, &self.vq)
    }

    /// The 4-bit cache of the layer (tests), K and V.
    #[cfg(test)]
    pub(crate) fn kv_q4(&self) -> (&[Vec<Q4Blk>], &[Vec<Q4Blk>]) {
        (&self.k4, &self.v4)
    }

    /// O KV cache da CPU (K e V por camada), para os testes compararem byte a byte (D76).
    #[cfg(test)]
    pub(crate) fn kv(&self) -> (&[Vec<u16>], &[Vec<u16>]) {
        (&self.k, &self.v)
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Model, String> {
        Self::load_with(path, super::repack::enabled())
    }

    /// `repack`: reempacota os tensores Q4_K elegíveis das camadas (só faz efeito com AVX2/FMA/F16C).
    /// `load` decide por `repack::enabled()` (uma vez por processo); os testes escolhem à mão.
    pub fn load_with(path: &Path, repack: bool) -> Result<Model, String> {
        // P26: with BURITI_DIAG=1 the peak memory of the load is logged
        let meter = std::env::var_os("BURITI_DIAG").map(|_| crate::native::loadmem::LoadMeter::start());
        // a model folder (Hugging Face / MLX) becomes a GGUF held in memory; a file is mapped as always
        let g = if path.is_dir() { crate::hfmodel::open_dir(path)? } else { Gguf::open_weights(path)? };
        let model = Self::from_gguf(g, repack);
        if let Some(p) = meter.and_then(|m| m.finish()) {
            eprintln!("[native] {}", p.line());
        }
        model
    }

    /// The model of an already opened GGUF (a mapped file or the in-memory one of a model folder).
    pub fn from_gguf(g: Gguf, repack: bool) -> Result<Model, String> {
        Self::from_gguf_stage(g, repack, None)
    }

    /// `from_gguf` that can load only the layers `[lo, hi)` of a plain dense model (pipeline stage, `stage.rs`): the other layers
    /// become empty placeholders (no tensor is looked up, no norm is read, nothing is repacked, so their weights are never
    /// touched), the embedding is loaded only by the first stage and the output head and its norm only by the last.
    /// `None` = the whole model, exactly as before.
    pub(crate) fn from_gguf_stage(g: Gguf, repack: bool, range: Option<(usize, usize)>) -> Result<Model, String> {
        Self::from_gguf_parts(g, repack, range, 0)
    }

    /// `from_gguf_stage` that repacks only the layers from `repack_from` on (0 = all): the layers before it compute on the GPU
    /// (`gpu_split.rs`), so a second copy of their weights would only take memory. Every layer stays loaded and usable.
    fn from_gguf_parts(g: Gguf, repack: bool, range: Option<(usize, usize)>, repack_from: usize) -> Result<Model, String> {
        // com ativação em float (diagnóstico) não há kernel reempacotado
        let repack = repack && std::env::var_os("BURITI_FLOAT_ACT").is_none();
        // HRM-Text (a76): float activations by default for this architecture alone (`hrm.rs`), and a repacked tensor has only 8-bit kernels
        let repack = hrm::repack_allowed(&g, repack);
        let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("?").to_string();
        super::hadamard::check_arch(&g, &arch)?;
        let by_size = (arch.ends_with("moe") || (arch == "gemma4" && g.u64("gemma4.expert_count").is_ok_and(|n| n > 0)) || arch == "gpt-oss" || arch == "deepseek2" || arch == "mistral4" || arch == "laguna" || arch == mellum::ARCH || arch == maple::ARCH || arch == "glm5-next" || arch == "bailingmoe3" || arch == "muse-glimmer" || arch == "inkling2" || arch == "inkling2_loop") && too_big_to_copy(g.mmap.len());
        if repack && by_size {
            eprintln!("[native] not repacking the weights: the model file is larger than half of the RAM. The model runs from the file, more slowly.");
        }
        let repack = repack && !by_size;
        if range.is_some() {
            stage::check_arch(&arch)?;
        }
        if arch == "deepseek41" {
            return ds41::load(g);
        }
        if arch == "laguna" {
            return lag::load(g, repack);
        }
        // MiniCPM5 15B-A2.5B (a71, experimental): the Laguna forward pass with a sigmoid gate per element, its own loader
        if arch == "minicpm5_moe" {
            return lag::mc5::load(g, repack);
        }
        if arch == "gemma4" {
            return gemma4::load(g, repack);
        }
        if arch == "starcoder2" {
            return starcoder2::load(g, repack);
        }
        // Cloudflare Clef (A40): a Qwen3.5 backbone plus the tensors of the decision head, which `clef::ClefHead` reads from the same file
        if arch == "qwen35" || arch == "qwen35moe" || arch == "qwen3next" || arch == "clef" {
            return qwen35::load(g, repack, &arch);
        }
        // Liquid LFM2 (round a21, never run on a real file): the Qwen3.5 recurrent path with a gated short convolution
        if arch == "lfm2" || arch == "lfm2moe" || arch == "lfm3" {
            return qwen35::load_lfm2(g, repack, &arch);
        }
        if arch == "deepseek2" {
            return ds2::load(g, repack);
        }
        // Mistral Small 4 (a54, experimental, never run on real weights): the DeepSeek-V2 loader with fused experts and the optional attention temperature
        if arch == "mistral4" {
            return ds2::load_arch(g, repack, "mistral4");
        }
        if arch == "bailingmoe3" {
            return bailing3::load(g, repack);
        }
        // Inkling 2 (a46, stage 1: no loop yet; `inkling2_loop` with loop.count > 1 is refused by the loader)
        if arch == "inkling2" || arch == "inkling2_loop" {
            return inkling2::load(g, repack, &arch);
        }
        if arch == "nemotron_h" || arch == "nemotron_h_moe" {
            return nh::load(g, repack, &arch);
        }
        // Quark 150M (a76, experimental, never run on real weights): its own loader and forward pass (`quark.rs`)
        if arch == quark::ARCH {
            return quark::load(g, repack);
        }
        if arch == "nemochonk" {
            return nc::load(g, repack);
        }
        if arch == "qwen4exp" {
            return q4x::load(g, repack);
        }
        if arch == "glm-dsa" {
            return glm_dsa::load(g, repack);
        }
        if arch == "glm5-next" {
            return glm_next::load(g, repack);
        }
        // Qwen2: RoPE "NeoX" (pares i, i+hd/2), com viés em Q/K/V. Llama 3.x: RoPE de pares adjacentes
        // (os pesos Q/K do GGUF já vêm permutados para isso), sem viés, com fatores de frequência.
        // Qwen3: como o Qwen2 (RoPE NeoX), mas sem viés, com normalização RMS por cabeça em Q e K e
        // `head_dim` explícito no arquivo (pode diferir de n_embd / n_head).
        let rope_norm = match arch.as_str() {
            "qwen2" | "qwen3" | "qwen3vl" | "gemma2" | "gemma3" | "phi3" => false,
            // the first Gemma (CodeGemma 2B, a74): NeoX pairs like Gemma 2 and 3 (llama.cpp b13683 `llama_model_rope_type`)
            "gemma" => false,
            // Aion 1.0 (a74, experimental): the Qwen3 layer, NeoX pairs, YaRN on the full layers only (`aion.rs`)
            aion::ARCH => false,
            // Spark-X2.5 (a76, experimental): NeoX pairs, a partial rotation whose size and base depend on the kind of layer (`spark25.rs`)
            spark25::ARCH => false,
            // K2-Horizon 3.7B (a76, experimental): the plain dense layer, NeoX pairs (llama.cpp b13683 `llama_model_rope_type`), a group RMS norm (`k2h.rs`)
            k2h::ARCH => false,
            // HRM-Text (a76, experimental): NeoX pairs (llama.cpp b13683 `llama_model_rope_type`); planted 10: adjacent pairs
            hrm::ARCH => hrm::plant(10),
            // GLM-OCR (D-draft): M-RoPE with NeoX pairing (`LLAMA_ROPE_TYPE_MROPE`: `rotate_pairs` with offset n_dims/2)
            "glm4" => false,
            "llama" => true,
            // MoE: OLMoE e Qwen3-MoE usam o RoPE "NeoX" e o Granite-MoE o de pares adjacentes (conferido no llama.cpp b12606)
            "olmoe" | "qwen3moe" => false,
            // Mellum 2.1 (a71, experimental): NeoX pairs, YaRN on the full layers only (`mellum.rs`)
            mellum::ARCH => false,
            // Maple preview (a76, experimental): NeoX pairs on the first `rope.dimension_count` dimensions, in the sliding layers only (`maple.rs`)
            maple::ARCH => false,
            // gpt-oss (D171): NeoX pairs with YaRN
            "gpt-oss" => false,
            "granitemoe" | "granite" => true,
            // SmolLM3: the Llama graph, adjacent-pair RoPE (llama.cpp LLAMA_ROPE_TYPE_NORM), no RoPE on every 4th layer (D262)
            "smollm3" => true,
            // Nanbeige4.3 (A28): a Llama graph whose layer list runs `num_loops` times (llama.cpp `src/models/nanbeige.cpp`, LLAMA_ROPE_TYPE_NORM)
            "nanbeige" => a28_plant_loader() != 5,
            // mistral3 (Ministral 3, Devstral Small 2): the Llama graph, adjacent-pair RoPE (llama.cpp LLAMA_ROPE_TYPE_NORM)
            "mistral3" => true,
            // Muse Glimmer: adjacent-pair RoPE (the converter permutes Q and K for it), only in the sliding layers
            "muse-glimmer" => true,
            // Hunyuan dense (Hy-MT3): NeoX pairs, with the Q/K norm after the rotation
            hunyuan::ARCH => hunyuan::plant(2),
            _ => {
                return Err(crate::errcode::coded(
                    "err_arch",
                    &[&arch],
                    format!("Architecture '{arch}' is not supported by the own engine yet (only qwen2/qwen3/qwen3vl/qwen35/qwen35moe/qwen3next/qwen4exp, llama / Llama 3.x, gemma2/gemma3/gemma4, phi3, starcoder2, olmoe, granite, granitemoe, smollm3, nanbeige, hunyuan-dense, qwen3moe, gpt-oss, mistral3, deepseek2, laguna, glm-dsa, glm5-next, and bailingmoe3, muse-glimmer, mellum, aion, minicpm5_moe and deepseek41 (experimental)). Use the llama.cpp engine."),
                ))
            }
        };
        let key = |k: &str| format!("{arch}.{k}");
        let n_layer = g.u64(&key("block_count"))? as usize;
        // GLM-OCR: the last `nextn_predict_layers` blocks are the multi-token-prediction head, not part of the forward pass (llama.cpp skips them)
        let n_layer = if arch == "glm4" { n_layer.saturating_sub(g.u64(&key("nextn_predict_layers")).unwrap_or(0) as usize) } else { n_layer };
        // HRM-Text (a76): `block_count` counts the KV cache slots; the file holds `2 * layers_per_stack` weight layers (`hrm.rs`)
        let hrm_plan = if arch == hrm::ARCH { Some(hrm::plan(&g, n_layer)?) } else { None };
        let n_layer = hrm_plan.as_ref().map_or(n_layer, |p| p.weight_layers());
        let span = match range {
            Some((lo, hi)) => Some(stage::Span::new(lo, hi, n_layer)?),
            None => None,
        };
        let n_embd = g.u64(&key("embedding_length"))? as usize;
        let mut n_ff = g.u64(&key("feed_forward_length"))? as usize;
        let n_head = g.u64(&key("attention.head_count"))? as usize;
        let n_kv = g.u64(&key("attention.head_count_kv"))? as usize;
        let n_ctx_train = g.u64(&key("context_length")).unwrap_or(4096) as usize;
        let eps = g.f64(&key("attention.layer_norm_rms_epsilon")).unwrap_or(1e-6) as f32;
        let theta = g.f64(&key("rope.freq_base")).unwrap_or(10000.0) as f32;
        // Muse Glimmer: only the sliding layers rotate, so their base (`freq_base_swa`, when the file has it) is the only one used
        let is_muse = arch == "muse-glimmer";
        let theta = if is_muse { g.f64(&key("rope.freq_base_swa")).map_or(theta, |v| v as f32) } else { theta };
        // Maple preview (a76): the Qwen3-MoE layer; only the sliding layers rotate, with their own base when the file names one (`maple.rs`)
        let maple_plan = if arch == maple::ARCH { Some(maple::plan(&g, n_layer)?) } else { None };
        let theta = maple_plan.as_ref().map_or(theta, |pl| pl.rope_base(theta));
        if n_head == 0 || n_kv == 0 || n_head % n_kv != 0 {
            return Err("inconsistent hyperparameters in the model".into());
        }
        // head_dim: o valor explícito do arquivo (Qwen3, Gemma) ou n_embd / n_head
        let head_dim = match g.u64(&key("attention.key_length")) {
            Ok(k) => k as usize,
            Err(_) => {
                if n_embd % n_head != 0 {
                    return Err("inconsistent hyperparameters in the model (n_embd not divisible by n_head)".into());
                }
                n_embd / n_head
            }
        };
        if head_dim == 0 || head_dim % 2 != 0 {
            return Err("odd head_dim is not supported".into());
        }
        if let Ok(x) = g.u64(&key("attention.value_length")) {
            if x as usize != head_dim {
                return Err(format!("{arch}.attention.value_length = {x} differs from head_dim = {head_dim}: not supported by the own engine"));
            }
        }
        // RoPE parcial (Phi-4-mini): só as primeiras `n_rot` dimensões de cada cabeça giram; o resto passa direto
        let n_rot = match g.u64(&key("rope.dimension_count")) {
            Ok(x) => x as usize,
            Err(_) => head_dim,
        };
        let theta = if arch == hunyuan::ARCH { hunyuan::theta(theta, g.f64(&key("rope.scaling.alpha")), n_rot) } else { theta };
        if n_rot == 0 || n_rot % 2 != 0 || n_rot > head_dim {
            return Err(format!("{arch}.rope.dimension_count = {n_rot} is invalid for head_dim = {head_dim}"));
        }

        let tok = Tokenizer::from_gguf(&g)?;
        let n_vocab = tok.vocab_size();

        // Gemma 3: embedding x sqrt(n_embd), GeGLU, 2 normas extras por camada, janela deslizante nas camadas
        // locais (5 locais para 1 global) com theta de RoPE próprio.
        let gemma = arch == "gemma3";
        let window = if gemma { g.u64(&key("attention.sliding_window")).unwrap_or(0) as usize } else { 0 };
        let swa_pattern = if gemma { g.u64(&key("attention.sliding_window_pattern")).unwrap_or(6) as usize } else { 0 };
        // Gemma 2 (regras do llama.cpp b12606, `src/models/gemma2.cpp`): janela de 4096 em camadas alternadas (a 0, a 2, ...),
        // sem theta próprio; soft capping na atenção (50) e nos logits (30); no 27B (46 camadas) a escala da atenção é
        // 1/√(n_embd/n_head) em vez de 1/√head_dim.
        let gemma2 = arch == "gemma2";
        let (window, swa_pattern) = if gemma2 {
            (g.u64(&key("attention.sliding_window")).unwrap_or(4096) as usize, g.u64(&key("attention.sliding_window_pattern")).unwrap_or(2) as usize)
        } else {
            (window, swa_pattern)
        };
        let att_softcap = if gemma2 { g.f64(&key("attn_logit_softcapping")).unwrap_or(50.0) as f32 } else { 0.0 };
        let final_softcap = if gemma2 { g.f64(&key("final_logit_softcapping")).unwrap_or(30.0) as f32 } else { 0.0 };
        // Granite-MoE: escalas do próprio arquivo (embedding, atenção, residual, logits)
        let granite_moe = arch == "granitemoe";
        // Granite 4.2 (dense) reads the same scale keys (embedding, attention, residual, logits) and has no experts
        let granite = granite_moe || arch == "granite";
        // The first Gemma (a74; llama.cpp b13683 `src/models/gemma.cpp`): the embedding times sqrt(n_embd) and the GELU feed-forward of the later
        // ones, and nothing else of them: no sliding window, no soft capping, no norms after the attention and the feed-forward, no Q/K norms,
        // the attention scale 1/sqrt(head_dim), the head tied to the embedding. Planted 14: no embedding scale. Planted 15: SiLU.
        let gemma1 = arch == "gemma";
        let embed_scale = if gemma || gemma2 || (gemma1 && !super::tokenizer::a74_code3_plant(14)) {
            (n_embd as f32).sqrt()
        } else if granite {
            g.f64(&key("embedding_scale")).unwrap_or(1.0) as f32
        } else {
            1.0
        };
        // HRM-Text (a76): `embedding_scale` of the file, when it is not zero
        let embed_scale = hrm_plan.as_ref().map_or(embed_scale, |p| p.embed_scale(embed_scale));
        let att_scale = if granite {
            g.f64(&key("attention.scale")).unwrap_or(0.0) as f32
        } else if gemma2 && n_layer == 46 {
            1.0 / ((n_embd / n_head) as f32).sqrt()
        } else if gemma {
            gemma3_att_scale(g.f64(&key("attention.scale")), n_layer, n_embd, n_head)
        } else {
            0.0
        };
        let residual_scale = if granite { g.f64(&key("residual_scale")).unwrap_or(1.0) as f32 } else { 1.0 };
        let logit_scale = if granite { g.f64(&key("logit_scale")).unwrap_or(0.0) as f32 } else { 0.0 };
        // Muse Glimmer: `logit_scale` MULTIPLIES the logits (output_multiplier; ours divides, so it is inverted), then `cap * tanh(x / cap)`
        let (logit_scale, final_softcap) = if is_muse {
            let m = g.f64(&key("logit_scale")).unwrap_or(1.0) as f32;
            if !(m.is_finite() && m > 0.0) {
                return Err("inconsistent hyperparameters in the model (logit_scale)".into());
            }
            #[cfg(test)]
            let m = if crate::native::muse::plant(6) { 1.0 / m } else { m };
            (1.0 / m, g.f64(&key("final_logit_softcapping")).unwrap_or(0.0) as f32)
        } else {
            (logit_scale, final_softcap)
        };
        // Muse Glimmer: one bool per layer, `true` = sliding window and RoPE; the other layers see the whole cache without RoPE
        let muse_sliding: Vec<bool> = if is_muse {
            let list = g.meta.get(&key("attention.sliding_window_pattern")).and_then(Value::as_arr).map(|a| a.iter().filter_map(Value::as_bool).collect::<Vec<_>>());
            let window = g.u64(&key("attention.sliding_window")).unwrap_or(0);
            match list {
                Some(l) if l.len() == n_layer && window > 0 => l,
                _ => return Err("inconsistent hyperparameters in the model (attention.sliding_window / sliding_window_pattern)".into()),
            }
        } else {
            Vec::new()
        };
        // Mellum 2.1 (a71): the Qwen3-MoE layer with sliding and full layers; the layer kinds and the refusals are in `mellum.rs`
        let mellum_plan = if arch == mellum::ARCH { Some(mellum::plan(&g, n_layer)?) } else { None };
        let qwen_moe = arch == "qwen3moe" || mellum_plan.is_some() || maple_plan.is_some();
        // Aion 1.0 (a74): the dense Qwen3 layer with the same two kinds of layer; the kinds and the refusals are in `aion.rs`
        let aion_plan = if arch == aion::ARCH { Some(aion::plan(&g, n_layer)?) } else { None };
        // Spark-X2.5 (a76): a dense layer with a gate per attention head and two kinds of layer; the kinds, the rotary plans and the refusals are in `spark25.rs`
        let spark_plan = if arch == spark25::ARCH { Some(spark25::plan(&g, n_layer, head_dim)?) } else { None };
        // K2-Horizon (a76): the number of groups of every norm (1 for every other architecture); the refusals are in `k2h.rs`
        let k2_groups = if arch == k2h::ARCH { k2h::plan(&g, n_embd, n_layer)? } else { 1 };
        // gpt-oss (D171): MoE with biases, sinks and YaRN; its forward pass lives in `gptoss/oss.rs`
        let is_oss = arch == "gpt-oss";
        let moe_arch = granite_moe || qwen_moe || is_oss || arch == "olmoe";
        let (n_expert, n_expert_used) = if moe_arch { (g.u64(&key("expert_count"))? as usize, g.u64(&key("expert_used_count"))? as usize) } else { (0, 0) };
        if moe_arch && (n_expert == 0 || n_expert_used == 0 || n_expert_used > n_expert) {
            return Err("inconsistent hyperparameters in the model (experts)".into());
        }
        // Qwen3-MoE: cada especialista tem `expert_feed_forward_length` (ou, sem a chave, n_ff / usados, como o llama.cpp);
        // nos outros MoE o `feed_forward_length` já é o do especialista
        if qwen_moe {
            n_ff = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(n_ff / n_expert_used);
        }
        if is_oss {
            n_ff = g.u64(&key("expert_feed_forward_length")).map(|x| x as usize).unwrap_or(n_ff);
        }

        // Qwen3-VL: the sections of the 3D rotary embedding and the DeepStack layer count, checked against head_dim
        let mrope = if arch == "qwen3vl" || arch == "glm4" {
            let bad = || "inconsistent hyperparameters in the model (rope.dimension_sections / n_deepstack_layers)".to_string();
            let list: Vec<usize> = g
                .meta
                .get(&key("rope.dimension_sections"))
                .and_then(Value::as_arr)
                .ok_or_else(bad)?
                .iter()
                .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(bad))
                .collect::<Result<_, _>>()?;
            // three sections used (the 4th must be 0) that add up to the number of rotary pairs
            if list.len() < 3 || list.iter().any(|&x| x > 4096) || list[3..].iter().any(|&x| x != 0) || list[..3].iter().sum::<usize>() != n_rot / 2 {
                return Err(bad());
            }
            let n_deepstack = g.u64(&key("n_deepstack_layers")).unwrap_or(0) as usize;
            if n_deepstack > n_layer {
                return Err(bad());
            }
            Some(Mrope { sections: [list[0], list[1], list[2]], interleaved: arch == "qwen3vl", n_deepstack })
        } else {
            None
        };

        let t = |name: &str| load_tensor(&g, name);
        let v = |name: &str| load_vec(&g, name);
        // HRM-Text (a76): the norms have no weights; a vector of ones gives the same bits (`x * inv * 1.0`), and `hrm::plan` refused a file with norm tensors
        let v = |name: &str| if hrm_plan.is_some() && name.ends_with("_norm.weight") { Ok(vec![1.0f32; n_embd]) } else { v(name) };
        // vieses de Q/K/V: o Qwen2 tem, o Llama não (vetor vazio = sem viés)
        let vopt = |name: &str| if g.tensors.contains_key(name) { load_vec(&g, name) } else { Ok(Vec::new()) };

        // pipeline stage: the embedding only for the first stage (and for the last one when the head is tied to it), the head only for the last
        let (need_embd, need_head) = match span {
            Some(sp) => (sp.first || (sp.last && !g.tensors.contains_key("output.weight")), sp.last),
            None => (true, true),
        };
        let embd = if need_embd { t("token_embd.weight")? } else { stage::empty_tensor() };
        let output = if !need_head {
            stage::empty_tensor()
        } else {
            match t("output.weight") {
                Ok(o) => o,
                Err(_) => t("token_embd.weight")?, // embeddings compartilhados
            }
        };
        if (need_embd && (embd.cols != n_embd || embd.rows < n_vocab)) || (need_head && output.cols != n_embd) {
            return Err("unexpected shape of token_embd/output".into());
        }

        // Phi-3: janela deslizante em TODAS as camadas (`sliding_window`, 2047 no mini-4k). O RoPE com
        // `longrope` (Phi-3.5, Phi-4-mini) ainda não é suportado: recusa em vez de rodar errado.
        let phi3 = arch == "phi3";
        let window = if phi3 || is_oss || is_muse || mellum_plan.is_some() { g.u64(&key("attention.sliding_window")).unwrap_or(0) as usize } else { window };
        let window = aion_plan.as_ref().map_or(window, |pl| pl.window());
        let window = spark_plan.as_ref().map_or(window, |pl| pl.window());
        let window = maple_plan.as_ref().map_or(window, |pl| pl.window());
        // Phi-3 keeps the window of its config, as Transformers does; llama.cpp b12606 turns it off (PR 13676). Only Phi-3 mini 4k
        // (2047) is affected (D430).
        #[cfg(test)]
        let window = if phi3 { a28_phi_window(window) } else { window };

        let q_dim = n_head * head_dim;
        let kv_dim = n_kv * head_dim;
        // Nanbeige4.3 (A28): `block_count` weight sets, run `num_loops` times; `Config::n_layer` counts the logical layers (each has its own KV slot)
        let n_loops = if arch == "nanbeige" { g.u64(&key("num_loops")).unwrap_or(1) as usize } else { 1 };
        if n_loops == 0 || n_loops > 64 || n_layer.saturating_mul(n_loops) > 1024 {
            return Err("inconsistent hyperparameters in the model (num_loops)".into());
        }
        let n_loops = if a28_plant_loader() == 4 { 1 } else { n_loops };
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            if span.is_some_and(|sp| !sp.owns(i)) && !stage::skip_disabled() {
                layers.push(stage::placeholder_layer());
                continue;
            }
            let p = |s: &str| format!("blk.{i}.{s}");
            // Q, K e V podem vir fundidos num só tensor (Phi-3): linhas [Q | K | V]; gate e up também
            // (`ffn_up` com 2·n_ff linhas: [gate | up]). As linhas são contíguas, então são "fatias".
            let (wq, wk, wv) = match t(&p("attn_qkv.weight")) {
                Ok(qkv) if qkv.rows == q_dim + 2 * kv_dim => (qkv.slice_rows(0, q_dim), qkv.slice_rows(q_dim, kv_dim), qkv.slice_rows(q_dim + kv_dim, kv_dim)),
                Ok(_) => return Err(format!("attn_qkv has an unexpected shape in layer {i}")),
                Err(_) => (t(&p("attn_q.weight"))?, t(&p("attn_k.weight"))?, t(&p("attn_v.weight"))?),
            };
            let (w_gate, w_up, w_down, moe) = if moe_arch {
                let gate_inp = v(&p("ffn_gate_inp.weight"))?;
                // gpt-oss: router bias and one bias vector per expert tensor (F32, `[dim, n_expert]`)
                let moe_oss = if is_oss {
                    let mo = MoeOss { router_b: v(&p("ffn_gate_inp.bias"))?, gate_b: v(&p("ffn_gate_exps.bias"))?, up_b: v(&p("ffn_up_exps.bias"))?, down_b: v(&p("ffn_down_exps.bias"))? };
                    if mo.router_b.len() != n_expert || mo.gate_b.len() != n_expert * n_ff || mo.up_b.len() != n_expert * n_ff || mo.down_b.len() != n_expert * n_embd {
                        return Err(format!("unexpected size of the router or expert biases in layer {i}"));
                    }
                    Some(mo)
                } else {
                    None
                };
                let (gate, up, down) = (t(&p("ffn_gate_exps.weight"))?, t(&p("ffn_up_exps.weight"))?, t(&p("ffn_down_exps.weight"))?);
                if gate_inp.len() != n_expert * n_embd
                    || gate.cols != n_embd || gate.rows != n_expert * n_ff
                    || up.cols != n_embd || up.rows != n_expert * n_ff
                    || down.cols != n_ff || down.rows != n_expert * n_embd
                {
                    return Err(format!("unexpected expert shapes in layer {i}"));
                }
                let experts = (0..n_expert)
                    .map(|e| Expert { gate: gate.slice_rows(e * n_ff, n_ff), up: up.slice_rows(e * n_ff, n_ff), down: down.slice_rows(e * n_embd, n_embd) })
                    .collect();
                (gate.slice_rows(0, 0), up.slice_rows(0, 0), down.slice_rows(0, 0), Some(Moe { gate_inp, experts, oss: moe_oss }))
            } else if g.tensors.contains_key(&p("ffn_gate.weight")) {
                (t(&p("ffn_gate.weight"))?, t(&p("ffn_up.weight"))?, t(&p("ffn_down.weight"))?, None)
            } else {
                let gu = t(&p("ffn_up.weight"))?;
                if gu.rows != 2 * n_ff {
                    return Err(format!("ffn_up has an unexpected shape in layer {i}"));
                }
                (gu.slice_rows(0, n_ff), gu.slice_rows(n_ff, n_ff), t(&p("ffn_down.weight"))?, None)
            };
            let muse_layer = if is_muse {
                Some(MuseLayer { gate: t(&p("attn_gate.weight"))?, post_eps: 1e-8 })
            } else {
                None
            };
            // a74: the optional biases of the `llama` graph (Granite Code). Only this architecture, and never with experts: every other model
            // loads as before. Planted 10..13: one of the four is dropped (o, gate, up, down).
            let xb = if arch == "llama" && !moe_arch {
                let b = LinBias {
                    o: if super::tokenizer::a74_code3_plant(10) { Vec::new() } else { vopt(&p("attn_output.bias"))? },
                    gate: if super::tokenizer::a74_code3_plant(11) { Vec::new() } else { vopt(&p("ffn_gate.bias"))? },
                    up: if super::tokenizer::a74_code3_plant(12) { Vec::new() } else { vopt(&p("ffn_up.bias"))? },
                    down: if super::tokenizer::a74_code3_plant(13) { Vec::new() } else { vopt(&p("ffn_down.bias"))? },
                };
                let ok = (b.o.is_empty() || b.o.len() == n_embd) && (b.gate.is_empty() || b.gate.len() == n_ff) && (b.up.is_empty() || b.up.len() == n_ff) && (b.down.is_empty() || b.down.len() == n_embd);
                if !ok {
                    return Err(format!("unexpected bias shapes in layer {i}"));
                }
                if b.o.is_empty() && b.gate.is_empty() && b.up.is_empty() && b.down.is_empty() {
                    None
                } else {
                    Some(b)
                }
            } else {
                None
            };
            // HRM-Text (a76): the same attention gate as Muse Glimmer, read from `attn_gate.weight` of the weight layer
            let muse_layer = match &hrm_plan {
                Some(_) => hrm::gate(t(&p("attn_gate.weight"))?, n_embd, q_dim, i, eps)?,
                None => muse_layer,
            };
            let mut l = Layer {
                // gpt-oss: `post_attention_norm` is the norm BEFORE the MoE (our `ffn_norm`), not Gemma's norm after the attention
                post_attn_norm: if is_oss { Vec::new() } else { vopt(&p("post_attention_norm.weight"))? },
                post_ffn_norm: vopt(&p("post_ffw_norm.weight"))?,
                // janela deslizante: em todas as camadas (Phi-3) ou nas "locais" do Gemma 3; só o Gemma 3 também
                // usa outro theta de RoPE nessas camadas (`local`)
                swa: window > 0 && (phi3 || (is_oss && crate::native::gptoss::attn::layer_is_sliding(i)) || (swa_pattern > 0 && i % swa_pattern < swa_pattern - 1)),
                local: gemma && window > 0 && swa_pattern > 0 && i % swa_pattern < swa_pattern - 1,
                nope: arch == "smollm3" && (i + 1) % 4 == 0,
                norm_groups: k2_groups,
                attn_norm: v(&p("attn_norm.weight"))?,
                wq,
                q_norm: vopt(&p("attn_q_norm.weight"))?,
                k_norm: vopt(&p("attn_k_norm.weight"))?,
                norm_after_rope: arch == hunyuan::ARCH && !hunyuan::plant(1),
                bq: vopt(&p("attn_q.bias"))?,
                wk,
                bk: vopt(&p("attn_k.bias"))?,
                wv,
                bv: vopt(&p("attn_v.bias"))?,
                wo: t(&p("attn_output.weight"))?,
                bo: vopt(&p("attn_output.bias"))?,
                sinks: vopt(&p("attn_sinks.weight"))?,
                ffn_norm: if is_oss { v(&p("post_attention_norm.weight"))? } else { v(&p("ffn_norm.weight"))? },
                w_gate,
                w_up,
                w_down,
                moe,
                muse: muse_layer,
                spark: None,
                xb,
            };
            if let Some(pl) = &mellum_plan {
                (l.swa, l.local) = pl.kind(i);
            }
            if let Some(pl) = &aion_plan {
                (l.swa, l.local) = pl.kind(i);
            }
            if let Some(pl) = &spark_plan {
                l.swa = pl.sliding(i);
                let extra = pl.layer(&g, &l, i, n_embd, n_head)?;
                l.spark = Some(extra);
            }
            if let Some(pl) = &maple_plan {
                (l.swa, l.nope) = pl.kind(i);
            }
            if is_muse {
                let sliding = muse_sliding[i];
                l.swa = sliding;
                l.nope = !sliding;
                #[cfg(test)]
                {
                    if crate::native::muse::plant(4) {
                        l.nope = false;
                    }
                    if crate::native::muse::plant(5) {
                        l.swa = false;
                    }
                }
                let gate_ok = l.muse.as_ref().is_some_and(|m| m.gate.cols == n_embd && m.gate.rows == q_dim);
                if !gate_ok || l.post_attn_norm.len() != n_embd || l.post_ffn_norm.len() != n_embd {
                    return Err(format!("unexpected tensor shapes in layer {i}"));
                }
            }
            let ok = l.wq.cols == n_embd && l.wq.rows == q_dim
                && l.wk.rows == kv_dim && l.wv.rows == kv_dim
                // PARSE-04: the input width of wk, wv and w_up too (a wrong one tripped a kernel assert, which aborts the process)
                && (l.wk.cols == n_embd || crate::fsafe::a39_plant(32))
                && (l.wv.cols == n_embd || crate::fsafe::a39_plant(32))
                && l.wo.cols == q_dim && l.wo.rows == n_embd
                && (l.moe.is_some() || (l.w_gate.cols == n_embd && l.w_gate.rows == n_ff
                    && (l.w_up.cols == n_embd || crate::fsafe::a39_plant(32))
                    && l.w_up.rows == n_ff && l.w_down.cols == n_ff && l.w_down.rows == n_embd))
                && l.attn_norm.len() == n_embd && l.ffn_norm.len() == n_embd
                && (l.bq.is_empty() || l.bq.len() == q_dim)
                && (l.bk.is_empty() || l.bk.len() == kv_dim)
                && (l.bv.is_empty() || l.bv.len() == kv_dim)
                && (l.bo.is_empty() || l.bo.len() == n_embd)
                && (l.sinks.is_empty() || l.sinks.len() == n_head)
                && (!is_oss || (!l.sinks.is_empty() && !l.bo.is_empty()))
                && (l.q_norm.is_empty() || l.q_norm.len() == head_dim || l.q_norm.len() == q_dim)
                && (l.k_norm.is_empty() || l.k_norm.len() == head_dim || l.k_norm.len() == kv_dim)
                && (l.post_attn_norm.is_empty() || l.post_attn_norm.len() == n_embd)
                && (l.post_ffn_norm.is_empty() || l.post_ffn_norm.len() == n_embd);
            if !ok {
                return Err(format!("unexpected tensor shapes in layer {i}"));
            }
            layers.push(l);
        }
        let out_norm = if need_head { v("output_norm.weight")? } else { Vec::new() };
        // Reempacotamento Q4_K (E5/D48), uma vez, aqui: pesos das camadas, nunca o embedding/saída.
        let (mut n_rep, mut rep_src, mut rep_dst) = (0usize, 0usize, 0usize);
        let mut by_dtype = vec![0usize; Dtype::COUNT];
        // only the tensors of an in-memory GGUF wait here; a mapped file releases each one as it is repacked (P26)
        let mut released: Vec<(usize, usize)> = Vec::new();
        let mut freed = 0usize;
        // The IQ formats are repacked only when the free RAM holds the model, the growth of the copy and a margin (`repack_iq::rule_allows`); the
        // log says how much memory that costs, the fit plan counts it too (`fit::iq_extra_mb`). `BURITI_NO_REPACK_IQ=1` keeps them plain.
        let iq_ok = repack && iq_repack_decision(&layers[repack_from.min(layers.len())..], &g);
        // layer streaming (P12, off by default): the streamed layers are read from the mapping with the plain kernels, so they are not repacked
        let ls_flags = layer_stream::prepare(&layers, &g, repack);
        if repack {
            let t0 = std::time::Instant::now();
            for (li, l) in layers.iter_mut().enumerate() {
                if li < repack_from {
                    continue; // computed on the GPU
                }
                if ls_flags.as_ref().is_some_and(|f| f.get(li).copied().unwrap_or(false)) {
                    continue;
                }
                let experts = l.moe.iter_mut().flat_map(|m| m.experts.iter_mut().flat_map(|e| [&mut e.gate, &mut e.up, &mut e.down]));
                for t in [&mut l.wq, &mut l.wk, &mut l.wv, &mut l.wo, &mut l.w_gate, &mut l.w_up, &mut l.w_down].into_iter().chain(l.muse.iter_mut().map(|m| &mut m.gate)).filter(|t| t.rows > 0).chain(experts) {
                    let (b, f) = t.repack_release_iq(&g, iq_ok);
                    if b > 0 {
                        n_rep += 1;
                        by_dtype[t.dtype as usize] += 1;
                        rep_src += b;
                        rep_dst += t.rep.as_ref().map_or(0, |r| r.size_bytes());
                        freed += f;
                        if !g.mmap.is_map() {
                            released.push((t.off, b));
                        }
                    }
                }
            }
            // As páginas originais desses tensores não serão mais lidas: tira do conjunto de trabalho (só Windows;
            // continuam mapeadas e legíveis, apenas saem da RAM do processo até alguém tocá-las de novo).
            // Item 35: an in-memory GGUF (MLX / HF folder, `Backing::Owned`) drops them too (Windows, Linux, macOS).
            freed += released.iter().map(|&(o, n)| super::repack::release_pages_os(&g.mmap, o, n, true)).sum::<usize>();
            if n_rep > 0 && std::env::var_os("BURITI_DIAG").is_some() {
                eprintln!("[native] mmap pages released from the working set: {:.1} MB", freed as f64 / 1e6);
                let kinds: Vec<String> = by_dtype.iter().enumerate().filter(|(_, n)| **n > 0).map(|(i, n)| format!("{n} {}", Dtype::NAMES[i])).collect();
                eprintln!("[native] repacked {n_rep} tensors ({}): {:.1} MB -> {:.1} MB in {:.2} s", kinds.join(", "), rep_src as f64 / 1e6, rep_dst as f64 / 1e6, t0.elapsed().as_secs_f64());
            }
        }
        layer_stream::warm_pinned(&layers, &g);

        let half = n_rot / 2;
        let base: Vec<f32> = (0..half).map(|i| theta.powf(-(2.0 * i as f32) / n_rot as f32)).collect();
        // Llama 3.1/3.2: `rope_freqs.weight` guarda um fator por frequência (a escala para contextos
        // longos); a frequência efetiva é theta^(-2i/n) / fator. Sem o tensor, fator 1.
        let factors = if g.tensors.contains_key("rope_freqs.weight") { v("rope_freqs.weight")? } else { vec![1.0; half] };
        if factors.len() != half {
            return Err(format!("rope_freqs.weight has {} values; expected {half}", factors.len()));
        }
        // Phi-3.5 / Phi-4-mini ("longrope"): dois conjuntos de fatores, `short` (contexto configurado até o
        // original) e `long` (acima dele), escolhidos como no llama.cpp pelo contexto configurado.
        let rope_factors = |name: &str| -> Result<Option<Vec<f32>>, String> {
            if !g.tensors.contains_key(name) {
                return Ok(None);
            }
            let f = load_vec(&g, name)?;
            if f.len() != half {
                return Err(format!("{name} has {} values; expected {half}", f.len()));
            }
            Ok(Some(f))
        };
        let (short, long) = (rope_factors("rope_factors_short.weight")?, rope_factors("rope_factors_long.weight")?);
        let mut inv_freq: Vec<f32> = match &short {
            Some(s) => (0..half).map(|i| base[i] / s[i]).collect(),
            None => (0..half).map(|i| base[i] / factors[i]).collect(),
        };
        let inv_freq_long: Vec<f32> = match &long {
            Some(l) => (0..half).map(|i| base[i] / l[i]).collect(),
            None => Vec::new(),
        };
        let n_ctx_orig = g.u64(&key("rope.scaling.original_context_length")).unwrap_or(n_ctx_train as u64) as usize;
        // fator de escala da rotação (cos e sen multiplicados): `attn_factor` do arquivo, 1 se ausente
        let mut rope_mscale = g.f64(&key("rope.scaling.attn_factor")).unwrap_or(1.0) as f32;
        // escala linear do RoPE das camadas globais (Gemma 3 de 4B para cima)
        if g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) == Some("linear") {
            if let Some(f) = g.f64(&key("rope.scaling.factor")) {
                inv_freq.iter_mut().for_each(|x| *x /= f as f32);
            }
        }
        // a74: the OLDER name of the same linear factor, `<arch>.rope.scale_linear` (DeepSeek-Coder 1.3B, conversions of 2023: 4.0). llama.cpp b13683
        // reads it when `rope.scaling.factor` is missing (`llama-model.cpp`), and a file that names no scaling type is linear there. Only for the
        // `llama` architecture and only when the file has neither of the newer keys, so no file that loaded before changes. Planted 16: ignored.
        if arch == "llama" && !g.meta.contains_key(&key("rope.scaling.type")) && g.f64(&key("rope.scaling.factor")).is_none() && !super::tokenizer::a74_code3_plant(16) {
            if let Some(f) = g.f64(&key("rope.scale_linear")).filter(|f| f.is_finite() && *f > 0.0) {
                inv_freq.iter_mut().for_each(|x| *x /= f as f32);
            }
        }
        // YaRN of a dense model (Qwen3 R1-0528-8B: factor 4 over 32768): applied at every position, like llama.cpp does for the file
        let mut attn_temp = None;
        if arch == "mistral3" {
            let r = mistral3::load_rope(&g, &key, n_rot, theta, n_ctx_orig)?;
            inv_freq = r.inv_freq;
            rope_mscale = r.mscale;
            attn_temp = r.temp;
        } else if !is_oss && g.meta.get(&key("rope.scaling.type")).and_then(Value::as_str) == Some("yarn") {
            let factor = g.f64(&key("rope.scaling.factor")).ok_or("rope.scaling.type is yarn but rope.scaling.factor is missing")? as f32;
            if factor > 1.0 && factor.is_finite() {
                let (f, ms) = crate::native::gptoss::yarn::Yarn::dense_pair_freqs(n_rot, theta, n_ctx_orig, factor, rope_mscale);
                inv_freq = f;
                rope_mscale = ms;
            }
        }
        let inv_freq_local: Vec<f32> = if gemma {
            let theta_local = g.f64(&key("rope.freq_base_swa")).unwrap_or(10000.0) as f32;
            (0..half).map(|i| theta_local.powf(-(2.0 * i as f32) / n_rot as f32)).collect()
        } else if let Some(pl) = &mellum_plan {
            // the sliding layers rotate without YaRN
            pl.local_freqs(n_rot, theta)
        } else if let Some(pl) = &aion_plan {
            // the sliding layers rotate without YaRN, with their own base
            pl.local_freqs(n_rot, theta)
        } else {
            inv_freq.clone()
        };

        // HRM-Text (a76): `Config::n_layer` counts the cache slots (one per layer of every pass); `layers` holds each weight layer once
        let (n_layer, n_loops) = hrm_plan.as_ref().map_or((n_layer, n_loops), |p| (p.slots(), 1));
        let oss = if is_oss { Some(oss::Oss::from_gguf(&g, &key, n_rot, theta, n_ctx_train)?) } else { None };
        Ok(Model {
            cfg: Config { n_layer: n_layer * n_loops, n_embd, n_ff, n_head, n_kv, head_dim, eps, n_ctx_train, n_vocab, rope_norm, embed_scale, gelu: gemma || gemma2 || (gemma1 && !super::tokenizer::a74_code3_plant(15)), window, n_rot, rope_mscale, n_expert, n_expert_used, moe_norm: granite_moe || qwen_moe, att_scale, residual_scale, logit_scale, att_softcap, final_softcap },
            lag: None,
            g4: None,
            tok,
            gguf: g,
            layers,
            embd,
            output,
            out_norm,
            inv_freq,
            inv_freq_local,
            inv_freq_long,
            n_ctx_orig,
            attn_temp,
            sc2: None,
            q35: None,
            q4x: None,
            mrope,
            lora: None,
            oss,
            ds2: None,
            glm: None,
            bl3: None,
            ink: None,
            ds41: None,
            nh: None,
            nc: None,
            qk: None,
            kv_q8: std::sync::atomic::AtomicBool::new(false),
            kv_q4: std::sync::atomic::AtomicBool::new(false),
        })
    }

    /// The adapters that the forward passes of `s` apply: those its request chose, otherwise those of the settings.
    pub(crate) fn lora_of(&self, s: &Session) -> Option<std::sync::Arc<LoraSet>> {
        match &s.adapters {
            Some(chosen) => chosen.clone(),
            None => self.lora.clone(),
        }
    }

    /// The key of `lora_of` (0 = no adapter): what every cache of `s` is compared with.
    pub fn lora_key_of(&self, s: &Session) -> u64 {
        match &s.adapters {
            Some(chosen) => chosen.as_ref().map_or(0, |l| l.key),
            None => self.lora_key(),
        }
    }

    /// The adapter `path` of the settings, already in memory.
    pub(crate) fn lora_loaded(&self, path: &std::path::Path) -> Option<lora::Shared> {
        self.lora.as_ref()?.find(path)
    }

    /// Adds the LoRA branches of `(layer, kind)` to `out` (D127). Without adapters this is one branch on `None`.
    #[inline]
    fn lora_add(&self, set: Option<&LoraSet>, layer: usize, kind: lora::Kind, xs: &[f32], n: usize, out: &mut [f32]) {
        if let Some(ls) = set {
            ls.apply(layer, kind, xs, n, out);
        }
    }

    /// Adds the LoRA branch of expert `e` (`which`: 0 gate, 1 up, 2 down) of MoE layer `layer` to `out` (D507). `layer` is
    /// `usize::MAX` for the models that have no adapters (Qwen3.5 and the like), which makes this a no-op.
    #[inline]
    fn lora_expert(&self, set: Option<&LoraSet>, layer: usize, e: usize, which: usize, xs: &[f32], n: usize, out: &mut [f32]) {
        if let Some(ls) = set {
            ls.apply_expert(layer, e, which, xs, n, out);
        }
    }

    /// Adds the LoRA branch of the router of MoE layer `layer` to the scores `out` of the experts (one token).
    #[inline]
    fn lora_router(&self, set: Option<&LoraSet>, layer: usize, h: &[f32], out: &mut [f32]) {
        if let Some(ls) = set {
            ls.apply_router(layer, h, 1, out);
        }
    }

    /// Identifies the adapter set of the settings (0 = none); a session whose KV cache was computed under another key must not reuse it.
    pub fn lora_key(&self) -> u64 {
        self.lora.as_ref().map_or(0, |l| l.key)
    }

    /// Memory the loaded adapters take (f32 matrices), 0 = none.
    pub fn lora_memory_bytes(&self) -> u64 {
        self.lora.as_ref().map_or(0, |l| l.memory_bytes())
    }

    /// Loads the adapters `(path, user scale)` in order and applies them from now on (D127). Entries with scale 0 are not
    /// loaded (identical to having none). An adapter that does not fit this model is skipped and returned with the reason
    /// (a coded error); the others are used. Refuses everything (all returned) for architectures and kinds of model the
    /// own engine does not adapt: not qwen2/qwen3/llama, MoE, Qwen3-VL, StarCoder2. Call it before the first session.
    pub fn attach_lora(&mut self, entries: &[(std::path::PathBuf, f32)]) -> Vec<(std::path::PathBuf, String)> {
        let mut skipped = Vec::new();
        self.lora = None;
        let mut loaded = Vec::new();
        for (path, scale) in entries.iter().filter(|(_, s)| *s > 0.0) {
            match self.read_adapter(path) {
                Ok(a) => loaded.push((a, *scale)),
                Err(e) => skipped.push((path.clone(), e)),
            }
        }
        if !loaded.is_empty() {
            self.lora = Some(std::sync::Arc::new(LoraSet::new(loaded)));
        }
        skipped
    }

    /// Reads one adapter for this model, at scale 1 (the scale belongs to the set). The refusals of `attach_lora`.
    pub(crate) fn read_adapter(&self, path: &std::path::Path) -> Result<lora::Shared, String> {
        let arch = self.gguf.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("?").to_string();
        let refused = self.sc2.is_some() || self.q35.is_some() || self.q4x.is_some() || (self.cfg.n_expert > 0 && !matches!(arch.as_str(), "qwen3moe" | "olmoe")) || self.mrope.is_some() || !lora::OWN_ARCHS.contains(&arch.as_str());
        if refused {
            return Err(crate::errcode::coded("err_lora_base_arch", &[&arch], format!("The own engine does not apply adapters to the architecture \"{arch}\" yet (supported: qwen2, qwen3, qwen3moe, olmoe, llama, gemma3, phi3, granite, smollm3). Use the llama.cpp engine.")));
        }
        lora::load(path, &self.gguf, 1.0).map(lora::Shared::new)
    }

    /// Does a session of `ctx` positions reach the positions where the attention temperature (mistral3) is not 1.0?
    pub(crate) fn attn_temp_applies(&self, ctx: usize) -> bool {
        self.attn_temp.is_some_and(|(_, floor)| ctx > floor)
    }

    /// Does this model take images with 3D positions and DeepStack (Qwen3-VL)?
    pub fn is_mrope(&self) -> bool {
        self.mrope.is_some()
    }

    /// Values an image vector must carry: `n_embd`, plus one `n_embd` part per DeepStack layer.
    pub fn image_input_dim(&self) -> usize {
        self.cfg.n_embd * (1 + self.mrope.as_ref().map_or(0, |m| m.n_deepstack))
    }

    /// The rotation magnitude of the layers with `local` RoPE: Gemma 3 uses the same one everywhere, Mellum's sliding layers have no YaRN (1).
    fn local_mscale(&self) -> f32 {
        if self.cfg.gelu || mellum::plant(2) || aion::plant(2) {
            self.cfg.rope_mscale
        } else {
            1.0
        }
    }

    /// Frequências do RoPE das camadas globais: com `longrope`, o conjunto `long` quando o contexto
    /// configurado passa do original de treino, senão o `short` (como o llama.cpp).
    fn inv_global(&self, ctx: usize) -> &[f32] {
        if !self.inv_freq_long.is_empty() && ctx > self.n_ctx_orig {
            &self.inv_freq_long
        } else {
            &self.inv_freq
        }
    }

    /// Looped layer list (Nanbeige4.3, A28): `cfg.n_layer` counts the logical layers and `layers` holds each weight set once.
    /// Returns (weight sets, passes over them, apply the output norm between two passes). (len, 1, false) for every other model.
    fn loop_plan(&self) -> (usize, usize, bool) {
        let n_phys = self.layers.len();
        let loops = if n_phys == 0 { 1 } else { (self.cfg.n_layer / n_phys).max(1) };
        let norm = loops > 1 && !self.gguf.meta.get("nanbeige.skip_loop_final_norm").and_then(Value::as_bool).unwrap_or(false);
        // HRM-Text (a76): the slots are walked stack by stack (`lps` layers per pass); the norm at the end of a pass is `hrm::Run::end_slot`
        if let Some(p) = hrm::plan_of(&self.gguf) {
            return (p.lps, p.passes(), false);
        }
        (n_phys, loops, norm)
    }

    /// Muse Glimmer (every layer carries the gate). Planted bug 1: the embedding norm is forgotten.
    pub(crate) fn is_muse(&self) -> bool {
        // HRM-Text (a76) has the gate of Muse Glimmer and not its embedding norm
        self.layers.first().is_some_and(|l| l.muse.is_some()) && !crate::native::muse::plant(1) && !hrm::runs(self)
    }

    /// Does layer `i` keep a KV cache? (every layer, except the Gated DeltaNet layers of Qwen3.5)
    fn has_kv(&self, i: usize) -> bool {
        // a pipeline stage keeps no KV for the layers it does not own (their `Layer` is an empty placeholder, `stage.rs`)
        // DeepSeek-V4.1 keeps its own state (`Session::ds41`): no plain KV cache
        if self.ds41.is_some() || !stage::kv_owned(&self.layers, i) {
            return false;
        }
        self.q35.as_ref().is_none_or(|q| q.has_kv(i)) && self.q4x.as_ref().is_none_or(|q| q.has_kv(i)) && self.glm.as_ref().is_none_or(|d| d.has_kv(i)) && self.bl3.as_ref().is_none_or(|b| b.has_kv(i)) && self.nh.as_ref().is_none_or(|n| n.has_kv(i)) && self.nc.as_ref().is_none_or(|n| n.has_kv(i))
    }

    /// Can this model keep its KV cache as 8-bit blocks? Needs `head_dim` a multiple of 32 and the plain attention of
    /// `forward*` here or in StarCoder2 (Qwen3.5 and gpt-oss keep the f16 cache).
    pub fn supports_kv_q8(&self) -> bool {
        kvq8::eligible(self.cfg.head_dim, self.q35.is_some() || self.q4x.is_some() || self.oss.is_some() || self.ds2.is_some() || self.lag.is_some() || self.glm.is_some() || self.bl3.is_some() || self.ink.is_some() || self.g4.is_some() || self.ds41.is_some() || self.qk.is_some() || self.nh.is_some() || self.nc.is_some())
    }

    /// Chooses the KV cache type of the sessions created from now on: `"q8_0"` = 8-bit blocks, `"q4_0"` = 4-bit blocks, anything
    /// else = f16 (default). Returns whether a block cache is in effect (a model that does not support them stays on f16).
    pub fn set_kv_type(&self, kv_type: &str) -> bool {
        let kind = if self.supports_kv_q8() { KvKind::parse(kv_type) } else { KvKind::F16 };
        self.kv_q8.store(kind == KvKind::Q8, std::sync::atomic::Ordering::Relaxed);
        self.kv_q4.store(matches!(kind, KvKind::Q4 { .. }), std::sync::atomic::Ordering::Relaxed);
        kind != KvKind::F16
    }

    /// The KV cache type of the sessions `new_session` makes.
    pub fn kv_kind(&self) -> KvKind {
        if self.kv_q4.load(std::sync::atomic::Ordering::Relaxed) {
            KvKind::Q4 { rot: kvq4::rotation_on() && kvq4::can_rotate(self.cfg.head_dim) }
        } else if self.kv_q8.load(std::sync::atomic::Ordering::Relaxed) {
            KvKind::Q8
        } else {
            KvKind::F16
        }
    }

    pub fn new_session(&self, ctx: usize) -> Session {
        self.new_session_kind(ctx, self.kv_kind())
    }

    /// `new_session` with the cache type given (`q8`: 8-bit blocks; ignored, f16, when the model does not support it).
    pub fn new_session_kv(&self, ctx: usize, q8: bool) -> Session {
        self.new_session_kind(ctx, if q8 { KvKind::Q8 } else { KvKind::F16 })
    }

    /// `new_session` with the cache type given (f16 when the model does not support the blocks; the 4-bit cache is rotated only when
    /// the head size allows it).
    pub fn new_session_kind(&self, ctx: usize, kind: KvKind) -> Session {
        let kind = if self.supports_kv_q8() { kind } else { KvKind::F16 };
        let (q8, q4) = (kind == KvKind::Q8, matches!(kind, KvKind::Q4 { .. }));
        let rot = kind == (KvKind::Q4 { rot: true }) && kvq4::can_rotate(self.cfg.head_dim);
        let blocks = q8 || q4;
        let c = &self.cfg;
        let kv_dim = c.n_kv * c.head_dim;
        // DeepSeek-V2 (MLA): one K row of `rank + rope` values per position and layer holds the whole cache (`v` stays empty)
        let mla_dim = self.ds2.as_ref().map_or(0, |d| d.dims.cache_dim()) + self.glm.as_ref().map_or(0, |d| d.dims.cache_dim()) + self.bl3.as_ref().map_or(0, |b| b.dims.cache_dim());
        let f16_len = |i: usize| if let Some(ik) = &self.ink { ik.kv_len(i, ctx) } else if let Some(g4) = &self.g4 { if blocks { 0 } else { g4.kv_len(i, ctx) } } else if mla_dim > 0 { if self.has_kv(i) { ctx * mla_dim } else { 0 } } else if let Some(q) = self.q35.as_ref() { if !blocks && self.has_kv(i) { q.kv_rows(i, ctx) * kv_dim } else { 0 } } else if !blocks && self.has_kv(i) { ctx * kv_dim } else { 0 };
        let q8_len = |i: usize| if q8 && self.has_kv(i) { ctx * kv_dim / kvq8::QB } else { 0 };
        let q4_len = |i: usize| if q4 && self.has_kv(i) { ctx * kv_dim / kvq8::QB } else { 0 };
        Session {
            stash: None,
            seat: None,
            hollow: false,
            tokens: Vec::new(),
            img_key: 0,
            cache_owner: 0,
            lora_key: self.lora_key(),
            adapters: None,
            expert_card: None,
            spans: Vec::new(),
            rec: self.q35.as_ref().map(|q| qwen35::new_rec(q, ctx)).or_else(|| self.q4x.as_ref().map(|q| q4x::new_rec(q, c.n_embd, ctx))).or_else(|| self.glm.as_ref().and_then(|d| d.next.as_ref()).map(|nx| glm_next::new_rec(nx, ctx))).or_else(|| self.bl3.as_ref().map(|b| bailing3::new_rec(b, ctx))).or_else(|| self.ink.as_ref().map(|k| inkling2::new_rec(k, ctx))).or_else(|| self.nh.as_ref().map(|n| nh::new_rec(n, ctx))).or_else(|| self.qk.as_ref().map(|q| quark::new_rec(q, ctx))).or_else(|| self.nc.as_ref().map(|n| nc::new_rec(n, ctx))),
            ix: (0..c.n_layer).map(|i| vec![0u16; self.q4x.as_ref().map_or(0, |q| q.ix_len(i, ctx))]).collect(),
            g4_base: 0,
            g4_window: self.g4.as_ref().map_or_else(|| self.q35.as_ref().map_or(0, |q| q.ring_window(ctx)), |g| g.ring_window(ctx)),
            ctx,
            // Qwen3.5: only the full-attention layers keep a KV cache
            // Inkling 2 with a loop: one cache per layer VISIT (`n_slots`), not per physical layer
            k: (0..self.ink.as_ref().map_or(c.n_layer, |k| k.n_slots())).map(|i| vec![0u16; f16_len(i)]).collect(),
            v: (0..self.ink.as_ref().map_or(c.n_layer, |k| k.n_slots())).map(|i| vec![0u16; if mla_dim > 0 { 0 } else { f16_len(i) }]).collect(),
            stage_io: None,
            tap: None,
            all_hidden: None,
            mtp: None,
            ds41: self.ds41.as_ref().map(|d| Box::new(d.session())),
            gidx: (0..c.n_layer).map(|i| vec![0f32; self.nc.as_ref().map_or(0, |n| n.gidx_len(i, ctx)) + self.glm.as_ref().map_or(0, |d| match &d.next { Some(nx) => glm_next::gidx_len(nx, d, i, ctx), None if d.layers[i].idx.is_some() => ctx * d.idx_dim, None => 0 })]).collect(),
            kq: (0..c.n_layer).map(|i| vec![Q8Blk::ZERO; q8_len(i)]).collect(),
            vq: (0..c.n_layer).map(|i| vec![Q8Blk::ZERO; q8_len(i)]).collect(),
            q8,
            k4: (0..c.n_layer).map(|i| vec![Q4Blk::ZERO; q4_len(i)]).collect(),
            v4: (0..c.n_layer).map(|i| vec![Q4Blk::ZERO; q4_len(i)]).collect(),
            q4,
            rot,
            x: vec![0.0; c.n_embd],
            xn: vec![0.0; c.n_embd],
            tmp: vec![0.0; c.n_embd],
            q: vec![0.0; c.n_head * c.head_dim],
            kk: vec![0.0; kv_dim],
            vv: vec![0.0; kv_dim],
            att: vec![0.0; c.n_head * c.head_dim],
            gate: vec![0.0; c.n_ff],
            up: vec![0.0; c.n_ff],
            scores: vec![0.0; (c.n_head / c.n_kv) * ctx],
            logits: vec![0.0; c.n_vocab],
        }
    }

    /// out = W · x, paralelizado por linhas (rodar dentro de `pool.install`).
    /// `ac` guarda a entrada quantizada: multiplicações seguidas sobre o mesmo `x` a reaproveitam
    /// (o chamador dá `ac.clear()` quando `x` muda).
    fn matvec(&self, t: &Tensor, x: &[f32], out: &mut [f32], ac: &mut ActCache) {
        // importance-matrix hook (src/imatrix/collect.rs): one relaxed load when no collector is installed; never changes x outside a planted test
        let pert = crate::imatrix::collect::hook(&self.gguf.mmap[..], t.off, t.cols, x, 1);
        let x = pert.as_deref().unwrap_or(x);
        // diagnostic (D167): llama.cpp rounds the activation of a BF16 product to bf16
        let xr;
        let x = if matches!(t.dtype, Dtype::BF16) && super::quant::bf16_act() {
            xr = super::quant::round_bf16(x);
            &xr[..]
        } else {
            x
        };
        debug_assert_eq!(x.len(), t.cols);
        debug_assert!(out.len() <= t.rows);
        let mm = &self.gguf.mmap[..];
        let ta = std::time::Instant::now();
        // HRM-Text (a76): this model multiplies with float activations (`hrm::float_act` reads the metadata of THIS model, not a process switch)
        let act = if hrm::float_act(&self.gguf) { None } else { ac.get(t.dtype, x) }; // entrada quantizada em int8
        PH_NS[0].fetch_add(ta.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let t0 = std::time::Instant::now();
        if let Some(rp) = &t.rep {
            // Q4_K reempacotado: grupos de 8 linhas, uma ativação (mesmas contas do x4/x8 do matmat)
            let a = act.expect("a repacked tensor needs an int8 activation");
            assert_eq!(out.len(), t.rows);
            // a37: rows per task (BURITI_DECODE_ROWS, default 16 = two groups) and, with BURITI_SPIN_POOL_US, a pool whose threads spin between
            // the many small jobs of one token instead of sleeping (rayon's workers do); both off = the rayon loop as before. Every group of 8
            // rows is computed by the same call, so the bytes of `out` cannot depend on either.
            let rows_per_task = super::armperf::decode_rows();
            let groups_per_task = rows_per_task / 8;
            // a69 (BURITI_ARM_PLAIN_DECODE, off): the original rows of a mapped file, same bits
            let plain = super::armperf::switches().plain_decode && self.gguf.mmap.is_map() && rp.plain_decode();
            let work = |ci: usize, chunk: &mut [f32]| {
                for (gi, o8) in chunk.chunks_exact_mut(8).enumerate() {
                    if plain {
                        let r0 = (ci * groups_per_task + gi) * 8;
                        for (j, o) in o8.iter_mut().enumerate() {
                            *o = super::kernels::plain_decode_row(t.dtype, t.row(mm, r0 + j), a);
                        }
                        continue;
                    }
                    let mut r = [[0f32; 8]; 1];
                    rp.gemm::<1>(ci * groups_per_task + gi, [a], &mut r);
                    o8.copy_from_slice(&r[0]);
                }
            };
            if !super::armperf::spin_chunks_mut(out, rows_per_task, &work) {
                out.par_chunks_mut(rows_per_task).enumerate().for_each(|(ci, chunk)| work(ci, chunk));
            }
            let i = t.dtype as usize;
            let ns = t0.elapsed().as_nanos() as u64;
            MV_NS[i].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
            MV_BYTES[i].fetch_add(rp.size_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
            self.note_head(t, ns, rp.size_bytes() as u64);
            return;
        }
        out.par_chunks_mut(16).enumerate().for_each(|(ci, chunk)| {
            for (j, o) in chunk.iter_mut().enumerate() {
                let row = t.row(mm, ci * 16 + j);
                *o = match act {
                    Some(a) => dot_row_q(t.dtype, row, a),
                    None => dot_row(t.dtype, row, x),
                };
            }
        });
        #[cfg(test)]
        {
            // planted bug of thread_tests: the decode result depends on a thread count that does not divide the rows
            if a19_plant("THREADS") == 3 && rayon::current_num_threads() == 3 {
                out[0] += 1e-3;
            }
        }
        let i = t.dtype as usize;
        let ns = t0.elapsed().as_nanos() as u64;
        MV_NS[i].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        MV_BYTES[i].fetch_add((t.rows * t.row_bytes) as u64, std::sync::atomic::Ordering::Relaxed);
        self.note_head(t, ns, (t.rows * t.row_bytes) as u64);
    }

    /// a77 (diagnosis, `BURITI_DIAG=1`): the one-token product of the OUTPUT HEAD (the logits) is counted a second time in its own
    /// counters, so the report can show it apart from the other tensors of the same format. `MV_NS` and `MV_BYTES` still hold it too
    /// (every sum that existed keeps its meaning). One pointer comparison per product when `t` is not the head.
    #[inline]
    fn note_head(&self, t: &Tensor, ns: u64, bytes: u64) {
        if std::ptr::eq(t, &self.output) {
            HEAD_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
            HEAD_BYTES.fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// out[i] = W · xs[i] para `n` vetores de uma vez (`xs`: n×cols, `out`: n×rows_out, token a token).
    /// Cada linha de pesos é lida uma vez e usada para os `n` vetores: o prefill deixa de ser
    /// limitado pela banda da RAM.
    fn matmat(&self, t: &Tensor, xs: &[f32], n: usize, rows_out: usize, out: &mut [f32]) {
        // a72: on a Mac the loaded model may carry its own choice between the kernels and Apple's library (`macauto.rs`); `None` everywhere else
        // HRM-Text (a76): float activations, the same row product as `matvec` without a quantized activation (`hrm::matmat_float`)
        if hrm::float_act(&self.gguf) {
            return hrm::matmat_float(&self.gguf.mmap[..], t, xs, n, rows_out, out);
        }
        matmat_mm_lib(&self.gguf.mmap[..], t, xs, n, rows_out, out, None, self.gguf.mac_read.library_for(n))
    }

    /// Processa `tokens` (posições `start..start+n`) de uma vez — usado no prefill. Escreve o KV
    /// dessas posições; com `want_logits`, deixa em `s.logits` as probabilidades do que vem depois
    /// do ÚLTIMO token. Equivale a chamar `forward` token a token (há teste comparando).
    pub fn forward_batch(&self, s: &mut Session, tokens: &[u32], start: usize, want_logits: bool) {
        self.forward_batch_embd(s, tokens, &[], start, want_logits)
    }

    /// Como `forward_batch`, com **embeddings prontos** no lugar do embedding de alguns tokens (visão, D50/M4):
    /// `embds` = (índice dentro de `tokens`, vetor de `n_embd` valores). O vetor entra DEPOIS da escala do embedding
    /// (o Gemma multiplica só o embedding de token por √n_embd; o llama.cpp também não escala a entrada por embedding
    /// [Suposto]) e o token naquele índice (o marcador `<image>`) só ocupa o lugar na sequência. Posição, RoPE,
    /// KV e atenção são os de qualquer token. Sem `embds`, é exatamente `forward_batch`.
    ///
    /// Qwen3-VL (D105): an image vector has [`Model::image_input_dim`] values; the parts after the first `n_embd` are added
    /// to the output of the first layers (DeepStack), and `s.spans` gives the 3D positions.
    pub fn forward_batch_embd(&self, s: &mut Session, tokens: &[u32], embds: &[(usize, &[f32])], start: usize, want_logits: bool) {
        self.forward_batch_core(s, tokens, embds, start, want_logits, None)
    }

    /// Estados finais (depois da última camada e da norma de saída, o "result_norm" do llama.cpp) de TODOS os `tokens`
    /// do lote, anexados a `out` (n × n_embd). Para embeddings (`/v1/embeddings`): não calcula a matriz do vocabulário.
    /// A passagem é a mesma de `forward_batch` (mesmas contas, mesmo KV). StarCoder2 não é suportado.
    pub fn forward_hidden(&self, s: &mut Session, tokens: &[u32], start: usize, out: &mut Vec<f32>) -> Result<(), String> {
        if self.sc2.is_some() {
            return Err("embeddings are not supported for StarCoder2 in the own engine".into());
        }
        if self.q35.is_some() {
            return Err("embeddings are not supported for Qwen3.5 in the own engine".into());
        }
        if self.q4x.is_some() {
            return Err("embeddings are not supported for Qwen3.8-Flash-Next in the own engine".into());
        }
        if self.oss.is_some() {
            return Err("embeddings are not supported for gpt-oss in the own engine".into());
        }
        if self.glm.is_some() {
            return Err("embeddings are not supported for glm-dsa in the own engine".into());
        }
        if self.ds2.is_some() {
            return Err("embeddings are not supported for DeepSeek-V2 in the own engine".into());
        }
        if self.bl3.is_some() {
            return Err("embeddings are not supported for Ling (bailingmoe3) in the own engine".into());
        }
        if self.ink.is_some() {
            return Err("embeddings are not supported for Inkling 2 in the own engine".into());
        }
        if self.ds41.is_some() {
            return Err("embeddings are not supported for DeepSeek-V4.1 in the own engine".into());
        }
        if self.nh.is_some() {
            return Err("embeddings are not supported for Nemotron-H in the own engine".into());
        }
        if self.nc.is_some() {
            return Err("embeddings are not supported for Mistral 5 Nano in the own engine".into());
        }
        if self.qk.is_some() {
            return Err("embeddings are not supported for Quark in the own engine".into());
        }
        if let Some(l) = &self.lag {
            return Err(format!("embeddings are not supported for {} in the own engine", l.family()));
        }
        if self.g4.is_some() {
            return Err("embeddings are not supported for Gemma 4 in the own engine".into());
        }
        self.forward_batch_core(s, tokens, &[], start, false, Some(out));
        Ok(())
    }

    /// Metadados do GGUF (só leitura): o módulo de embeddings lê `<arq>.pooling_type` e `tokenizer.ggml.add_eos_token`.
    pub fn gguf_meta(&self) -> &std::collections::HashMap<String, Value> {
        &self.gguf.meta
    }

    /// Importance matrix (src/imatrix/): why this model cannot be calibrated here, or `Ok`. Only the models whose forward pass is the plain
    /// layer loop of `forward_batch_core` are covered; every family with its own forward code is refused.
    pub(crate) fn imatrix_support(&self) -> Result<(), &'static str> {
        if self.sc2.is_some() {
            return Err("StarCoder2");
        }
        if self.q35.is_some() {
            return Err("Qwen3.5 and Liquid LFM");
        }
        if self.q4x.is_some() {
            return Err("Qwen3.8-Flash-Next");
        }
        if self.oss.is_some() {
            return Err("gpt-oss");
        }
        if self.glm.is_some() {
            return Err("glm-dsa");
        }
        if self.ds2.is_some() {
            return Err("DeepSeek-V2");
        }
        if self.bl3.is_some() {
            return Err("Ling (bailingmoe3)");
        }
        if self.ink.is_some() {
            return Err("Inkling 2");
        }
        if self.ds41.is_some() {
            return Err("DeepSeek-V4.1");
        }
        if self.nh.is_some() {
            return Err("Nemotron-H");
        }
        if self.nc.is_some() {
            return Err("Mistral 5 Nano");
        }
        if self.qk.is_some() {
            return Err("Quark");
        }
        if let Some(l) = &self.lag {
            return Err(l.family());
        }
        if self.g4.is_some() {
            return Err("Gemma 4");
        }
        Ok(())
    }

    /// The mapped file and the tensor table, for the collector of src/imatrix/collect.rs.
    pub(crate) fn imatrix_source(&self) -> (&[u8], &std::collections::HashMap<String, super::gguf::TensorInfo>) {
        (&self.gguf.mmap[..], &self.gguf.tensors)
    }

    /// Records the input of the output matrix: `hidden` holds `n` final normed states (what `forward_hidden` returns), which is what
    /// the output matrix multiplies for the logits. The batch path computes the logits of the last token only, so the collector gets the
    /// other rows from here (llama.cpp asks for the logits of every position when it makes an importance matrix).
    pub(crate) fn imatrix_record_output(&self, hidden: &[f32], n: usize) {
        let _ = crate::imatrix::collect::hook(&self.gguf.mmap[..], self.output.off, self.output.cols, hidden, n);
    }

    fn forward_batch_core(&self, s: &mut Session, tokens: &[u32], embds: &[(usize, &[f32])], start: usize, want_logits: bool, hidden: Option<&mut Vec<f32>>) {
        let n = tokens.len();
        if n == 0 {
            return;
        }
        if let Some(sc) = &self.sc2 {
            assert!(embds.is_empty(), "embedding input is not supported in StarCoder2");
            return self.forward_batch_sc2(sc, s, tokens, start, want_logits);
        }
        if let Some(q) = &self.q35 {
            assert!(embds.is_empty(), "embedding input is not supported for Qwen3.5");
            return self.forward_batch_q35(q, s, tokens, start, want_logits);
        }
        if let Some(q) = &self.q4x {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Qwen3.8-Flash-Next");
            return self.forward_batch_q4x(q, s, tokens, start, want_logits);
        }
        if let Some(o) = &self.oss {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for gpt-oss");
            return self.forward_batch_oss(o, s, tokens, start, want_logits);
        }
        if let Some(d) = &self.glm {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for glm-dsa");
            return self.forward_batch_glm(d, s, tokens, start, want_logits);
        }
        if let Some(b) = &self.bl3 {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Ling (bailingmoe3)");
            return self.forward_batch_bl3(b, s, tokens, start, want_logits);
        }
        if let Some(k) = &self.ink {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Inkling 2");
            return self.forward_batch_ink(k, s, tokens, start, want_logits);
        }
        if let Some(d) = &self.ds41 {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for DeepSeek-V4.1");
            return self.forward_batch_ds41(d, s, tokens, start, want_logits);
        }
        if let Some(n) = &self.nh {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Nemotron-H");
            return self.forward_batch_nh(n, s, tokens, start, want_logits);
        }
        if let Some(n) = &self.nc {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Mistral 5 Nano");
            return self.forward_batch_nc(n, s, tokens, start, want_logits);
        }
        if let Some(q) = &self.qk {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Quark");
            return self.forward_batch_qk(q, s, tokens, start, want_logits);
        }
        if let Some(d) = &self.ds2 {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for DeepSeek-V2");
            return self.forward_batch_ds2(d, s, tokens, start, want_logits);
        }
        if let Some(l) = &self.lag {
            assert!(embds.is_empty() && hidden.is_none(), "embedding input and hidden states are not supported for Laguna");
            return self.forward_batch_lag(l, s, tokens, start, want_logits);
        }
        if let Some(g) = &self.g4 {
            assert!(hidden.is_none(), "hidden states are not supported for Gemma 4 text");
            // image vectors (a20 G4VIS) or ready embeddings (audio, A20-G4AUD): the Gemma 4 mmproj towers; without them this is the plain batch
            return self.forward_batch_g4_embd(g, s, tokens, embds, start, want_logits);
        }
        let full = self.image_input_dim();
        assert!(embds.iter().all(|(i, v)| *i < n && (v.len() == self.cfg.n_embd || v.len() == full)), "image embedding with an invalid index or size");
        let c = &self.cfg;
        let (hd, n_head, n_kv, n_embd) = (c.head_dim, c.n_head, c.n_kv, c.n_embd);
        let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
        let group = n_head / n_kv;
        let mm = &self.gguf.mmap[..];
        assert!(start + n <= s.ctx && tokens.iter().all(|&t| (t as usize) < c.n_vocab));

        // pipeline stage (`stage.rs`): a stage that is not the first starts from the hidden vectors of the stage before it
        let stage_io = s.stage_io.take();
        let mut tap = s.tap.take();
        let mut x = vec![0.0f32; n * n_embd];
        if let Some(st) = stage_io.as_ref().filter(|st| !st.first) {
            assert_eq!(st.input.len(), n * n_embd, "stage input of the wrong size");
            x.copy_from_slice(&st.input);
        } else {
            for (i, &tok) in tokens.iter().enumerate() {
                dequant_row(self.embd.dtype, self.embd.row(mm, tok as usize), &mut x[i * n_embd..(i + 1) * n_embd]);
            }
            if c.embed_scale != 1.0 {
                x.iter_mut().for_each(|v| *v *= c.embed_scale); // Gemma: embedding · sqrt(n_embd)
            }
            for (i, v) in embds {
                x[i * n_embd..(i + 1) * n_embd].copy_from_slice(&v[..n_embd]);
            }
            if self.is_muse() {
                x.chunks_mut(n_embd).for_each(|v| unit_rms(v, c.eps));
            }
        }
        let mut xn = vec![0.0f32; n * n_embd];
        let mut q = vec![0.0f32; n * q_dim];
        let mut kk = vec![0.0f32; n * kv_dim];
        let mut vv = vec![0.0f32; n * kv_dim];
        let mut att = vec![0.0f32; n * q_dim];
        let mut tmp = vec![0.0f32; n * n_embd];
        let mut gate = vec![0.0f32; n * c.n_ff];
        let mut up = vec![0.0f32; n * c.n_ff];
        let scale = if c.att_scale > 0.0 { c.att_scale } else { 1.0 / (hd as f32).sqrt() };
        let rs = c.residual_scale;
        let ctx = s.ctx;
        // seno e cosseno de cada posição do lote, calculados uma vez (iguais para todas as cabeças e camadas)
        let half = c.n_rot / 2; // RoPE parcial: só n_rot dimensões giram
        let m = c.rope_mscale;
        let inv_g = self.inv_global(ctx);
        let has_local = self.layers.iter().any(|l| l.local);
        let ml = self.local_mscale();
        let mut cs = vec![(0f32, 0f32); n * half];
        let mut cs_local = vec![(0f32, 0f32); if has_local { n * half } else { 0 }]; // camadas locais (Gemma 3)
        let spark_cs = spark25::Tables::batch(&self.layers, start, n); // Spark-X2.5 (a76): each kind of layer rotates another number of pairs; `None` for every other model
        for i in 0..n {
            if let Some(mr) = &self.mrope {
                mrope_cs(&mut cs[i * half..(i + 1) * half], mrope_position(&s.spans, start + i), inv_g, mr.sections, mr.interleaved, m);
                continue;
            }
            for j in 0..half {
                let (s1, c1) = rope_sin_cos((start + i) as f32 * inv_g[j]);
                cs[i * half + j] = (s1 * m, c1 * m);
                if has_local {
                    let (s2, c2) = rope_sin_cos((start + i) as f32 * self.inv_freq_local[j]);
                    cs_local[i * half + j] = (s2 * ml, c2 * ml);
                }
            }
        }

        let set = self.lora_of(s);
        let (n_phys, loops, loop_norm) = self.loop_plan();
        let mut hrm_run = hrm::Run::begin(self, &mut x); // HRM-Text (a76): zH, zL and the input of the first pass; `None` for every other model
        // Nothing but the logits reads the last layer's output here: no hidden states, no tap, not a middle pipeline stage
        let skip_ok = !last_skip_off() && hidden.is_none() && tap.is_none() && stage_io.as_ref().map_or(true, |st| st.last);
        #[cfg(test)]
        let skip_ok = skip_ok || (a28_lastskip_plant() == 5 && tap.is_none()); // planted: skip even when the hidden rows are wanted
        #[cfg(test)]
        LAST_SKIPPED.with(|c| c.set(0));

        for li in 0..n_phys * loops {
            let l = &self.layers[li % n_phys];
            let l = hrm_run.as_ref().map_or(l, |r| r.layer(self, li)); // HRM-Text (a76): the low or the high stack
            super::vmath::set_attn_layer(li); // diagnosis only (BURITI_DIAG_NEON_LAYERS): which layer the attention calls belong to
            // planted bug 3 of the Nanbeige tests: a later pass writes into (and reads) the KV slot of the first one
            #[cfg(test)]
            let kli = if a28_plant() == 3 { li % n_phys } else { li };
            #[cfg(not(test))]
            let kli = li;
            let kli = hrm::kv_slot(hrm_run.as_ref(), kli); // HRM-Text (a76): its own slot (a planted bug shares it)
            #[cfg(test)]
            let scale = a26_deep_scale(li, scale, hd);
            let is_last = li + 1 == n_phys * loops;
            #[cfg(test)]
            let is_last = is_last || (a28_lastskip_plant() == 2 && li + 2 == n_phys * loops); // planted: skip one layer too early
            let out_from = if skip_ok && is_last { last_layer_from(n, want_logits) } else { 0 };
            let rows = n - out_from; // rows of this layer whose output is computed
            #[cfg(test)]
            if out_from > 0 {
                LAST_SKIPPED.with(|c| c.set(out_from));
            }
            // pipeline stage: a layer this stage does not own is an empty placeholder; nothing of it is read
            if !stage::owns_layer(&self.layers, li) || stage_io.as_ref().is_some_and(|st| st.skips(li)) {
                continue;
            }
            self.ls_begin(li % n_phys); // layer streaming (P12): read the next layers ahead, give the finished ones back
            // hidden-state hook (`hidden_tap.rs`): copy the vectors after `li` layers, stop when nothing later is wanted
            if tap.as_mut().is_some_and(|t| t.record(li, &x)) {
                break;
            }
            // ---- atenção
            for i in 0..n {
                k2h::norm(l.norm_groups, &mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.attn_norm, c.eps);
            }
            let q_in = out_from;
            #[cfg(test)]
            let q_in = if a28_lastskip_plant() == 3 { 0 } else { q_in }; // planted: the query of the first row instead of the wanted one
            if rows > 0 {
                self.matmat(&l.wq, &xn[q_in * n_embd..(q_in + rows) * n_embd], rows, q_dim, &mut q[out_from * q_dim..]);
            }
            self.matmat(&l.wk, &xn, n, kv_dim, &mut kk);
            self.matmat(&l.wv, &xn, n, kv_dim, &mut vv);
            if rows > 0 {
                self.lora_add(set.as_deref(), li, lora::Q, &xn[out_from * n_embd..], rows, &mut q[out_from * q_dim..]);
            }
            self.lora_add(set.as_deref(), li, lora::K, &xn, n, &mut kk);
            self.lora_add(set.as_deref(), li, lora::V, &xn, n, &mut vv);
            for i in 0..n {
                let pos = start + i;
                let (qi, ki, vi) = (&mut q[i * q_dim..(i + 1) * q_dim], &mut kk[i * kv_dim..(i + 1) * kv_dim], &mut vv[i * kv_dim..(i + 1) * kv_dim]);
                for (a, b) in qi.iter_mut().zip(&l.bq) {
                    *a += b;
                }
                for (a, b) in ki.iter_mut().zip(&l.bk) {
                    *a += b;
                }
                for (a, b) in vi.iter_mut().zip(&l.bv) {
                    *a += b;
                }
                // Qwen3/Gemma 3: RMSNorm por cabeça em Q e K, antes do RoPE (mesma conta do caminho de um token)
                // um vetor de norma do tamanho de uma cabeça vale por cabeça; do tamanho de Q/K inteiro (OLMoE), de uma vez
                let late = l.norm_after_rope && !hunyuan::plant(3);
                if !l.q_norm.is_empty() && !late {
                    qi.chunks_mut(l.q_norm.len()).for_each(|h| rmsnorm_inplace(h, &l.q_norm, c.eps));
                }
                if !l.k_norm.is_empty() && !late {
                    ki.chunks_mut(l.k_norm.len()).for_each(|h| rmsnorm_inplace(h, &l.k_norm, c.eps));
                }
                let table = if l.local { &cs_local } else { &cs };
                let cs_i = &table[i * half..(i + 1) * half];
                let cs_i = match (&spark_cs, &l.spark) {
                    (Some(t), Some(sp)) => t.row(sp, i),
                    _ => cs_i,
                };
                for h in 0..(if l.nope { 0 } else { n_head }) {
                    rope_cs(&mut qi[h * hd..(h + 1) * hd], cs_i, c.rope_norm);
                }
                for h in 0..(if l.nope { 0 } else { n_kv }) {
                    rope_cs(&mut ki[h * hd..(h + 1) * hd], cs_i, c.rope_norm);
                }
                if late {
                    norm_heads(qi, &l.q_norm, c.eps);
                    norm_heads(ki, &l.k_norm, c.eps);
                }
                if !mistral3::planted(3) {
                    mistral3::scale_q(qi, self.attn_temp, pos);
                }
                if s.q8 {
                    quantize_row(ki, &mut s.kq[kli][pos * kv_dim / kvq8::QB..(pos + 1) * kv_dim / kvq8::QB]);
                    quantize_row(vi, &mut s.vq[kli][pos * kv_dim / kvq8::QB..(pos + 1) * kv_dim / kvq8::QB]);
                } else if s.q4 {
                    kvq4::store(ki, vi, &mut s.k4[kli], &mut s.v4[kli], pos, hd, s.rot);
                } else {
                    store_f16(ki, &mut s.k[kli][pos * kv_dim..(pos + 1) * kv_dim]);
                    store_f16(vi, &mut s.v[kli][pos * kv_dim..(pos + 1) * kv_dim]);
                }
            }
            // máscara causal: o token i só enxerga as posições 0..=start+i, então escrever o KV
            // do lote inteiro antes não muda nada
            let kvv = s.kv_view(kli);
            let t_att = std::time::Instant::now();
            // uma tarefa por (token, cabeça de KV): atende as `group` cabeças de consulta que a
            // compartilham, lendo cada K e V uma vez só
            let att_from = out_from;
            #[cfg(test)]
            let att_from = if a28_lastskip_plant() == 4 { 0 } else { att_from }; // planted: the rows of the attention shift
            // P21 (x86 AVX2, f16 cache): several query tokens per call share the converted K and V rows; same bits
            // (`vmath::attend_block`). Every other case keeps one task per (token, KV head) below.
            let block = match &kvv {
                KvView::F16 { k, v } if super::vmath::block_supported(hd) => {
                    let per = super::vmath::attn_block_tokens(att[out_from * q_dim..].len() / q_dim, n_kv, rayon::current_num_threads(), start + n);
                    (per > 1).then_some((per, *k, *v))
                }
                _ => None,
            };
            if let Some((per, k, v)) = block {
                #[cfg(test)]
                super::vmath::ATTN_BLOCK_LAYERS.with(|c| c.set(c.get() + 1));
                // task `b * n_kv + g` = the output rows of the tokens of block `b` for the KV head `g`
                let n_rows = att[out_from * q_dim..].len() / q_dim;
                let mut tasks: Vec<Vec<&mut [f32]>> = (0..n_rows.div_ceil(per) * n_kv).map(|_| Vec::with_capacity(per)).collect();
                for (idx, chunk) in att[out_from * q_dim..].chunks_mut(group * hd).enumerate() {
                    tasks[idx / n_kv / per * n_kv + idx % n_kv].push(chunk);
                }
                tasks.into_par_iter().enumerate().for_each_init(Vec::new, |sc, (t, mut outs)| {
                    let (first, g) = (att_from + t / n_kv * per, t % n_kv);
                    let spans: Vec<(usize, usize)> = (first..first + outs.len())
                        .map(|i| {
                            // the same window and last key as the one-token task below
                            let pos = start + i;
                            let t0 = if l.swa { (pos + 1).saturating_sub(c.window) } else { 0 };
                            #[cfg(test)]
                            let t0 = if super::vmath::a30_plant() == 7 { 0 } else { t0 };
                            let last = tap.as_ref().map_or(pos, |t| t.last_key(pos));
                            (t0.min(last), last)
                        })
                        .collect();
                    let qg = &q[first * q_dim + g * group * hd..];
                    super::vmath::attend_block(qg, q_dim, &mut outs, &spans, k, v, g, group, hd, kv_dim, scale, c.att_softcap, sc);
                    #[cfg(test)]
                    {
                        // the planted bugs of thread_tests (BURITI_PLANT_A19_THREADS), as in the one-token task below
                        let (p, nt) = (a19_plant("THREADS"), rayon::current_num_threads());
                        if t == 0 && att_from == 0 && ((p == 1 && nt > 1) || (p == 2 && nt == 3)) {
                            outs[0][0] += 1e-3;
                        }
                    }
                });
            } else {
            att[out_from * q_dim..].par_chunks_mut(group * hd).enumerate().for_each_init(
                || vec![0.0f32; group * ctx],
                |sc, (idx, out)| {
                    let idx = idx + att_from * n_kv;
                    let (i, g) = (idx / n_kv, idx % n_kv);
                    let qg = &q[i * q_dim + g * group * hd..i * q_dim + (g + 1) * group * hd];
                    // camada local (Gemma 3): só as últimas `window` posições; passa o cache a partir do
                    // início da janela e a posição relativa
                    let pos = start + i;
                    let t0 = if l.swa { (pos + 1).saturating_sub(c.window) } else { 0 };
                    let last = tap.as_ref().map_or(pos, |t| t.last_key(pos));
                    let t0 = t0.min(last);
                    kvv.attend(qg, t0, last - t0, g, group, hd, kv_dim, scale, c.att_softcap, sc, out);
                    #[cfg(test)]
                    {
                        // planted bugs of thread_tests (BURITI_PLANT_A19_THREADS): a result that depends on the thread count
                        let (p, nt) = (a19_plant("THREADS"), rayon::current_num_threads());
                        if idx == 0 && ((p == 1 && nt > 1) || (p == 2 && nt == 3)) {
                            out[0] += 1e-3;
                        }
                    }
                },
            );
            }
            #[cfg(test)]
            super::noise_probe::disturb(&mut att[out_from * q_dim..], hd, li, start + out_from);
            PH_NS[1].fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if rows == 0 {
                continue; // the last layer of a batch that wants no logits: K and V are stored, nothing else is read
            }
            // rows `out_from..n` of this layer (all of them, except in the last layer of a prefill)
            let (xo, no) = (out_from * n_embd, out_from * c.n_ff);
            let mut post_eps = c.eps;
            if let Some(sp) = &l.spark {
                // Spark-X2.5 (a76): one sigmoid gate per head, read from the normed attention input; `q` is free after the attention
                spark25::gate_rows(self, sp, &xn[xo..], rows, &mut q, &mut att[out_from * q_dim..]);
            }
            if let Some(m) = &l.muse {
                // the gate reads the normed attention input (`xn`, still unchanged); `q` is free after the attention
                self.matmat(&m.gate, &xn, n, q_dim, &mut q);
                if !muse_skip_gate() {
                    sigmoid_mul(&mut att, &q);
                }
                post_eps = muse_post_eps(m, c.eps);
            }
            self.matmat(&l.wo, &att[out_from * q_dim..], rows, n_embd, &mut tmp[xo..]);
            self.lora_add(set.as_deref(), li, lora::O, &att[out_from * q_dim..], rows, &mut tmp[xo..]);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut tmp[xo..], &b.o); // a74 (Granite Code)
            }
            if !l.post_attn_norm.is_empty() {
                // Gemma 3: norma depois da atenção, antes da soma residual
                for t in tmp[xo..].chunks_mut(n_embd) {
                    rmsnorm_inplace(t, &l.post_attn_norm, post_eps);
                }
            }
            for (a, d) in x[xo..].iter_mut().zip(&tmp[xo..]) {
                *a += rs * d;
            }

            // ---- feed-forward (SwiGLU, ou GeGLU no Gemma; MoE: os especialistas de cada token)
            for i in out_from..n {
                k2h::norm(l.norm_groups, &mut xn[i * n_embd..(i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &l.ffn_norm, c.eps);
            }
            if let Some(moe) = &l.moe {
                self.moe_batch_l(set.as_deref(), li, moe, &xn[xo..], rows, &mut tmp[xo..]);
                for (a, d) in x[xo..].iter_mut().zip(&tmp[xo..]) {
                    *a += rs * d;
                }
                continue;
            }
            self.matmat(&l.w_gate, &xn[xo..], rows, c.n_ff, &mut gate[no..]);
            self.matmat(&l.w_up, &xn[xo..], rows, c.n_ff, &mut up[no..]);
            self.lora_add(set.as_deref(), li, lora::GATE, &xn[xo..], rows, &mut gate[no..]);
            self.lora_add(set.as_deref(), li, lora::UP, &xn[xo..], rows, &mut up[no..]);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut gate[no..], &b.gate);
                add_bias_rows(&mut up[no..], &b.up);
            }
            let t_silu = std::time::Instant::now();
            if l.spark.is_some() {
                gate[no..].par_chunks_mut(2048).zip(up[no..].par_chunks(2048)).for_each(|(gc, uc)| spark25::gelu_erf_mul(gc, uc)); // Spark-X2.5 (a76): the exact GELU
            } else if c.gelu {
                gate[no..].par_chunks_mut(2048).zip(up[no..].par_chunks(2048)).for_each(|(gc, uc)| gelu_mul(gc, uc));
            } else {
                gate[no..].par_chunks_mut(2048).zip(up[no..].par_chunks(2048)).for_each(|(gc, uc)| silu_mul(gc, uc));
            }
            PH_NS[2].fetch_add(t_silu.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            self.matmat(&l.w_down, &gate[no..], rows, n_embd, &mut tmp[xo..]);
            self.lora_add(set.as_deref(), li, lora::DOWN, &gate[no..], rows, &mut tmp[xo..]);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut tmp[xo..], &b.down);
            }
            if !l.post_ffn_norm.is_empty() {
                for t in tmp[xo..].chunks_mut(n_embd) {
                    rmsnorm_inplace(t, &l.post_ffn_norm, post_eps);
                }
            }
            for (a, d) in x[xo..].iter_mut().zip(&tmp[xo..]) {
                *a += rs * d;
            }

            // DeepStack (Qwen3-VL): the image positions get one more part of their vector after each of the first layers
            if self.mrope.as_ref().is_some_and(|m| li < m.n_deepstack) {
                for (i, v) in embds.iter().filter(|(_, v)| v.len() == full) {
                    let part = &v[(li + 1) * n_embd..(li + 2) * n_embd];
                    x[i * n_embd..(i + 1) * n_embd].iter_mut().zip(part).for_each(|(a, b)| *a += b);
                }
            }
            // HRM-Text (a76): the end of a low or a high pass (`hrm.rs`)
            if let Some(r) = hrm_run.as_mut() {
                r.end_slot(self, li, &mut x);
            }
            // Nanbeige4.3: the output norm on the residual stream between two passes (the last pass gets it from the normal final norm)
            #[cfg(test)]
            let between = a28_loop_norm(loop_norm, li, n_phys, n_phys * loops, true);
            #[cfg(not(test))]
            let between = loop_norm && (li + 1) % n_phys == 0 && li + 1 < n_phys * loops;
            if between {
                for row in x.chunks_mut(n_embd) {
                    rmsnorm_inplace(row, &self.out_norm, c.eps);
                }
            }
        }

        // the hidden-state hook may want the vectors after the last layer (before the output norm)
        if let Some(t) = tap.as_mut() {
            t.record(c.n_layer, &x);
        }
        s.tap = tap;

        // pipeline stage: a stage that is not the last hands its hidden vectors (f32, no norm, no head) to the next one
        if let Some(mut st) = stage_io {
            if !st.last {
                st.output = x;
                s.stage_io = Some(st);
                return;
            }
            s.stage_io = Some(st);
        }
        if let Some(h) = hidden {
            let base = h.len();
            h.resize(base + n * n_embd, 0.0);
            for i in 0..n {
                k2h::norm(self.out_groups(), &mut h[base + i * n_embd..base + (i + 1) * n_embd], &x[i * n_embd..(i + 1) * n_embd], &self.out_norm, c.eps);
            }
        }
        if want_logits {
            // só o último token precisa dos logits (a matriz do vocabulário é a maior de todas)
            k2h::norm(self.out_groups(), &mut s.xn, &x[(n - 1) * n_embd..], &self.out_norm, c.eps);
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ActCache::default());
            self.scale_logits(&mut s.logits);
        }
    }

    fn scale_logits(&self, logits: &mut [f32]) {
        if self.cfg.logit_scale > 0.0 {
            let k = 1.0 / self.cfg.logit_scale;
            logits.iter_mut().for_each(|v| *v *= k);
        }
        // Gemma 2: soft capping dos logits finais
        let cap = self.cfg.final_softcap;
        if cap != 0.0 {
            let inv = 1.0 / cap;
            logits.iter_mut().for_each(|v| *v = cap * (*v * inv).tanh());
        }
    }

    /// FFN de uma camada MoE para um token: `out` = soma ponderada dos especialistas escolhidos (ordem de índice).
    fn moe_token(&self, moe: &Moe, h: &[f32], out: &mut [f32]) {
        self.moe_token_l(None, usize::MAX, moe, h, out)
    }

    /// `moe_token` of layer `li`: the adapters of `li` are applied (D507); `usize::MAX` applies none.
    fn moe_token_l(&self, set: Option<&LoraSet>, li: usize, moe: &Moe, h: &[f32], out: &mut [f32]) {
        let c = &self.cfg;
        let (mut gate, mut up, mut down) = (vec![0.0f32; c.n_ff], vec![0.0f32; c.n_ff], vec![0.0f32; c.n_embd]);
        let mut ac_h = ActCache::default(); // a entrada é a mesma para o gate e o up de todos os especialistas
        out.fill(0.0);
        let mut scores = moe_logits(&moe.gate_inp, h);
        self.lora_router(set, li, h, &mut scores);
        let picks = moe_select(&scores, c.n_expert_used, c.moe_norm);
        let maple_clamp = maple::layer_clamp(&self.gguf, li); // one token; 0 = no clamp (every architecture but Maple)
        if super::expert_load::enabled() && li != usize::MAX {
            // DS-6: only reads the decision; the result below does not depend on it
            super::expert_load::record_token(li, c.n_expert, &picks);
            #[cfg(test)]
            {
                if super::expert_load::plant() == 3 {
                    out[0] += 1e-3;
                }
            }
        }
        self.moe_hint(&moe.experts, picks.iter().map(|p| p.0));
        self.moe_predict(li, h, &picks.iter().map(|p| p.0).collect::<Vec<_>>());
        for (e, w) in picks {
            let x = self.moe_expert(&moe.experts[e]);
            self.matvec(&x.gate, h, &mut gate, &mut ac_h);
            self.matvec(&x.up, h, &mut up, &mut ac_h);
            self.lora_expert(set, li, e, 0, h, 1, &mut gate);
            self.lora_expert(set, li, e, 1, h, 1, &mut up);
            maple::clamp_gate_up(maple_clamp, &mut gate, &mut up);
            silu_mul(&mut gate, &up);
            self.matvec(&x.down, &gate, &mut down, &mut ActCache::default());
            if lora::a44_plant() != 9 {
                self.lora_expert(set, li, e, 2, &gate, 1, &mut down);
            }
            for (o, d) in out.iter_mut().zip(&down) {
                *o += w * d;
            }
        }
        #[cfg(test)]
        {
            // planted bug of thread_tests (BURITI_PLANT_A20_THREADS=4): the decode MoE result depends on a pool of exactly 7 threads
            if a20_plant("THREADS") == 4 && rayon::current_num_threads() == 7 {
                out[0] += 1e-2;
            }
        }
    }

    /// Como `moe_token` para `n` tokens: agrupa por especialista (um `matmat` por grupo). Os especialistas são percorridos
    /// em ordem de índice, então cada token soma na mesma ordem do caminho de um token (resultado idêntico).
    fn moe_batch(&self, moe: &Moe, xn: &[f32], n: usize, out: &mut [f32]) {
        self.moe_batch_l(None, usize::MAX, moe, xn, n, out)
    }

    /// `moe_batch` of layer `li` (see `moe_token_l`): the same sums in the same order as `n` calls of `moe_token_l`.
    fn moe_batch_l(&self, set: Option<&LoraSet>, li: usize, moe: &Moe, xn: &[f32], n: usize, out: &mut [f32]) {
        let c = &self.cfg;
        let n_embd = c.n_embd;
        let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        let maple_clamp = maple::layer_clamp(&self.gguf, li); // a batch; the same value as the one-token path
        for i in 0..n {
            let h = &xn[i * n_embd..(i + 1) * n_embd];
            let mut scores = moe_logits(&moe.gate_inp, h);
            if lora::a44_plant() != 8 {
                self.lora_router(set, li, h, &mut scores);
            }
            for (e, w) in moe_select(&scores, c.n_expert_used, c.moe_norm) {
                users[e].push((i, w));
            }
        }
        if super::expert_load::enabled() && li != usize::MAX {
            super::expert_load::record_batch(li, n, c.n_expert, &users); // DS-6: read only
        }
        self.moe_hint_users(&moe.experts, &users);
        out.fill(0.0);
        for (e, list) in users.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            let m = list.len();
            let x = self.moe_expert(&moe.experts[e]);
            let h: Vec<f32> = list.iter().flat_map(|&(i, _)| xn[i * n_embd..(i + 1) * n_embd].iter().copied()).collect();
            let (mut gate, mut up, mut down) = (vec![0.0f32; m * c.n_ff], vec![0.0f32; m * c.n_ff], vec![0.0f32; m * n_embd]);
            self.matmat(&x.gate, &h, m, c.n_ff, &mut gate);
            self.matmat(&x.up, &h, m, c.n_ff, &mut up);
            self.lora_expert(set, li, e, 0, &h, m, &mut gate);
            self.lora_expert(set, li, e, 1, &h, m, &mut up);
            maple::clamp_gate_up_rows(maple_clamp, &mut gate, &mut up);
            gate.par_chunks_mut(c.n_ff).zip(up.par_chunks(c.n_ff)).for_each(|(g, u)| silu_mul(g, u));
            self.matmat(&x.down, &gate, m, n_embd, &mut down);
            self.lora_expert(set, li, e, 2, &gate, m, &mut down);
            for (j, &(i, w)) in list.iter().enumerate() {
                for (o, d) in out[i * n_embd..(i + 1) * n_embd].iter_mut().zip(&down[j * n_embd..(j + 1) * n_embd]) {
                    *o += w * d;
                }
            }
        }
        #[cfg(test)]
        {
            // planted bug of thread_tests (BURITI_PLANT_A20_THREADS=3): the batch MoE result depends on a pool of exactly 3 threads
            if a20_plant("THREADS") == 3 && rayon::current_num_threads() == 3 {
                out[0] += 1e-2;
            }
        }
    }

    /// Processa UM token na posição `pos` (escreve o KV dessa posição). Com `want_logits`,
    /// deixa as probabilidades do próximo token em `s.logits`.
    pub fn forward(&self, s: &mut Session, token: u32, pos: usize, want_logits: bool) {
        if let Some(sc) = &self.sc2 {
            return self.forward_sc2(sc, s, token, pos, want_logits);
        }
        if let Some(q) = &self.q35 {
            return self.forward_q35(q, s, token, pos, want_logits);
        }
        if let Some(q) = &self.q4x {
            return self.forward_q4x(q, s, token, pos, want_logits);
        }
        if let Some(o) = &self.oss {
            return self.forward_oss(o, s, token, pos, want_logits);
        }
        if let Some(d) = &self.glm {
            return self.forward_glm(d, s, token, pos, want_logits);
        }
        if let Some(b) = &self.bl3 {
            return self.forward_bl3(b, s, token, pos, want_logits);
        }
        if let Some(k) = &self.ink {
            return self.forward_ink(k, s, token, pos, want_logits);
        }
        if let Some(n) = &self.nh {
            return self.forward_nh(n, s, token, pos, want_logits);
        }
        if let Some(n) = &self.nc {
            return self.forward_batch_nc(n, s, &[token], pos, want_logits);
        }
        if let Some(q) = &self.qk {
            return self.forward_qk(q, s, token, pos, want_logits);
        }
        if let Some(d) = &self.ds41 {
            return self.forward_ds41(d, s, token, pos, want_logits);
        }
        if let Some(d) = &self.ds2 {
            return self.forward_ds2(d, s, token, pos, want_logits);
        }
        if let Some(l) = &self.lag {
            return self.forward_lag(l, s, token, pos, want_logits);
        }
        if let Some(g) = &self.g4 {
            return self.forward_g4(g, s, token, pos, want_logits);
        }
        let c = &self.cfg;
        let (hd, n_head, n_kv) = (c.head_dim, c.n_head, c.n_kv);
        let kv_dim = n_kv * hd;
        let group = n_head / n_kv;
        let mm = &self.gguf.mmap[..];
        assert!(pos < s.ctx && (token as usize) < c.n_vocab);
        let ctx_cfg = s.ctx; // contexto configurado: escolhe os fatores do longrope
        let set = self.lora_of(s);
        let mut ac = ActCache::default();

        // model divided between GPU and CPU (`gpu_split.rs`): the hidden vector of the layers before `lo` instead of the embedding
        let stage_io = s.stage_io.take();
        if let Some(st) = stage_io.as_ref().filter(|st| !st.first) {
            s.x.copy_from_slice(&st.input);
        } else {
            dequant_row(self.embd.dtype, self.embd.row(mm, token as usize), &mut s.x);
            if c.embed_scale != 1.0 {
                s.x.iter_mut().for_each(|v| *v *= c.embed_scale); // Gemma: embedding · sqrt(n_embd)
            }
            if self.is_muse() {
                unit_rms(&mut s.x, c.eps);
            }
        }
        // Qwen3-VL: 3D positions (after an image the position is behind the sequence index)
        let mrope = self.mrope.as_ref().map(|mr| {
            let mut cs = vec![(0f32, 0f32); c.n_rot / 2];
            mrope_cs(&mut cs, mrope_position(&s.spans, pos), self.inv_global(ctx_cfg), mr.sections, mr.interleaved, c.rope_mscale);
            cs
        });

        // a77: the (sin, cos) pairs of this position, once per rotary plan instead of once per head of every layer (same bits, see
        // `a77_dec::RopeOnce`); `BURITI_ROPE_PER_HEAD=1` is the old route. The extra clocks only run with `BURITI_DIAG`.
        let rope_per_head = super::a77_dec::switches().rope_per_head;
        let mut rope_once = super::a77_dec::RopeOnce::new();
        let a77_diag = super::a77_dec::diag_on();

        let (n_phys, loops, loop_norm) = self.loop_plan();
        let mut hrm_run = hrm::Run::begin(self, &mut s.x); // HRM-Text (a76): zH, zL and the input of the first pass; `None` for every other model
        for li in 0..n_phys * loops {
            if stage_io.as_ref().is_some_and(|st| st.skips(li)) {
                continue;
            }
            let l = &self.layers[li % n_phys];
            let l = hrm_run.as_ref().map_or(l, |r| r.layer(self, li)); // HRM-Text (a76): the low or the high stack
            super::vmath::set_attn_layer(li); // diagnosis only (BURITI_DIAG_NEON_LAYERS): which layer the attention calls belong to
            self.ls_begin(li % n_phys); // layer streaming (P12)
            #[cfg(test)]
            let kli = if a28_plant() == 3 { li % n_phys } else { li };
            #[cfg(not(test))]
            let kli = li;
            let kli = hrm::kv_slot(hrm_run.as_ref(), kli); // HRM-Text (a76): its own slot (a planted bug shares it)
            // ---- atenção
            k2h::norm(l.norm_groups, &mut s.xn, &s.x, &l.attn_norm, c.eps);
            ac.clear();
            self.matvec(&l.wq, &s.xn, &mut s.q, &mut ac);
            self.matvec(&l.wk, &s.xn, &mut s.kk, &mut ac);
            self.matvec(&l.wv, &s.xn, &mut s.vv, &mut ac);
            self.lora_add(set.as_deref(), li, lora::Q, &s.xn, 1, &mut s.q);
            self.lora_add(set.as_deref(), li, lora::K, &s.xn, 1, &mut s.kk);
            self.lora_add(set.as_deref(), li, lora::V, &s.xn, 1, &mut s.vv);
            for (a, b) in s.q.iter_mut().zip(&l.bq) {
                *a += b;
            }
            for (a, b) in s.kk.iter_mut().zip(&l.bk) {
                *a += b;
            }
            for (a, b) in s.vv.iter_mut().zip(&l.bv) {
                *a += b;
            }
            if !l.q_norm.is_empty() && !l.norm_after_rope {
                s.q.chunks_mut(l.q_norm.len()).for_each(|h| rmsnorm_inplace(h, &l.q_norm, c.eps));
            }
            if !l.k_norm.is_empty() && !l.norm_after_rope {
                s.kk.chunks_mut(l.k_norm.len()).for_each(|h| rmsnorm_inplace(h, &l.k_norm, c.eps));
            }
            let (inv, ms) = if l.local { (&self.inv_freq_local[..], self.local_mscale()) } else { (self.inv_global(ctx_cfg), c.rope_mscale) };
            let (inv, ms) = match &l.spark {
                Some(sp) => (sp.inv(), 1.0), // Spark-X2.5 (a76): the pairs and the base of this kind of layer
                None => (inv, ms),
            };
            let t_rope = a77_diag.then(std::time::Instant::now);
            // a77: the pairs of this layer's plan, computed once per token (`None` = the old route: `rope` computes them per head)
            let table: Option<&[(f32, f32)]> = match &mrope {
                Some(cs) => Some(&cs[..]),
                None if rope_per_head || l.nope => None,
                None => {
                    // planted 2: the local plan reads the global frequencies
                    let (inv_t, ms_t) = if l.local && l.spark.is_none() && super::a77_dec::a77_plant(2) { (self.inv_global(ctx_cfg), c.rope_mscale) } else { (inv, ms) };
                    Some(rope_once.get(pos, inv_t, ms_t))
                }
            };
            for h in 0..(if l.nope { 0 } else { n_head }) {
                let v = &mut s.q[h * hd..(h + 1) * hd];
                match table {
                    Some(cs) => rope_cs(v, cs, c.rope_norm),
                    None => rope(v, pos, inv, c.rope_norm, ms),
                }
            }
            mistral3::scale_q(&mut s.q, self.attn_temp, pos);
            for h in 0..(if l.nope { 0 } else { n_kv }) {
                let v = &mut s.kk[h * hd..(h + 1) * hd];
                match table {
                    Some(cs) => rope_cs(v, cs, c.rope_norm),
                    None => rope(v, pos, inv, c.rope_norm, ms),
                }
            }
            if let Some(t) = t_rope {
                PH_NS[6].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if l.norm_after_rope {
                norm_heads(&mut s.q, &l.q_norm, c.eps);
                norm_heads(&mut s.kk, &l.k_norm, c.eps);
            }
            if s.q8 {
                quantize_row(&s.kk, &mut s.kq[kli][pos * kv_dim / kvq8::QB..(pos + 1) * kv_dim / kvq8::QB]);
                quantize_row(&s.vv, &mut s.vq[kli][pos * kv_dim / kvq8::QB..(pos + 1) * kv_dim / kvq8::QB]);
            } else if s.q4 {
                kvq4::store(&mut s.kk, &mut s.vv, &mut s.k4[kli], &mut s.v4[kli], pos, hd, s.rot);
            } else {
                store_f16(&s.kk, &mut s.k[kli][pos * kv_dim..(pos + 1) * kv_dim]);
                store_f16(&s.vv, &mut s.v[kli][pos * kv_dim..(pos + 1) * kv_dim]);
            }

            let scale = if c.att_scale > 0.0 { c.att_scale } else { 1.0 / (hd as f32).sqrt() };
            #[cfg(test)]
            let scale = a26_deep_scale(li, scale, hd);
            let t_att = std::time::Instant::now();
            // camada local (Gemma 3): só as últimas `window` posições (cache a partir do início da janela)
            let t0 = if l.swa { (pos + 1).saturating_sub(c.window) } else { 0 };
            // a77: with enough cache positions the KV heads of the layer are parallel tasks (`a77_dec::DECODE_PAR_MIN_WORK`). Each head
            // is still one call of the same kernel with its own scores and its own slice of `att`, so no bit depends on who runs it;
            // `BURITI_ATTN_DECODE_SERIAL=1` keeps the loop below at every length.
            let np = pos - t0 + 1;
            let heads_par = n_kv > 1 && n_kv * group == n_head && super::a77_dec::decode_heads_parallel(np, n_head * hd, rayon::current_num_threads());
            if heads_par {
                #[cfg(test)]
                super::a77_dec::PAR_LAYERS.with(|c| c.set(c.get() + 1));
                let kvv = if s.q8 { KvView::Q8 { k: &s.kq[kli], v: &s.vq[kli] } } else if s.q4 { KvView::Q4 { k: &s.k4[kli], v: &s.v4[kli], rot: s.rot } } else { KvView::F16 { k: &s.k[kli], v: &s.v[kli] } };
                let (qv, cap) = (&s.q[..], c.att_softcap);
                s.att[..n_kv * group * hd].par_chunks_mut(group * hd).enumerate().for_each(|(idx, out)| {
                    // planted 3: the slice of head g + 1 receives the attention of head g
                    let g = if super::a77_dec::a77_plant(3) { (idx + n_kv - 1) % n_kv } else { idx };
                    let (a, b) = (g * group * hd, (g + 1) * group * hd);
                    super::a77_dec::with_scores(group * np, |sc| kvv.attend(&qv[a..b], t0, pos - t0, g, group, hd, kv_dim, scale, cap, sc, out));
                });
            } else {
                for g in 0..n_kv {
                    // as mesmas contas do lote (`attend_group`): o resultado é idêntico
                    let (a, b) = (g * group * hd, (g + 1) * group * hd);
                    let kvv = if s.q8 { KvView::Q8 { k: &s.kq[kli], v: &s.vq[kli] } } else if s.q4 { KvView::Q4 { k: &s.k4[kli], v: &s.v4[kli], rot: s.rot } } else { KvView::F16 { k: &s.k[kli], v: &s.v[kli] } };
                    kvv.attend(&s.q[a..b], t0, pos - t0, g, group, hd, kv_dim, scale, c.att_softcap, &mut s.scores, &mut s.att[a..b]);
                }
            }
            PH_NS[1].fetch_add(t_att.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let mut post_eps = c.eps;
            if let Some(sp) = &l.spark {
                spark25::gate_one(self, sp, &s.xn, &mut s.q, &mut s.att, &mut ac); // Spark-X2.5 (a76): as in the prompt pass
            }
            if let Some(m) = &l.muse {
                ac.clear();
                self.matvec(&m.gate, &s.xn, &mut s.q, &mut ac);
                if !muse_skip_gate() {
                    sigmoid_mul(&mut s.att, &s.q);
                }
                post_eps = muse_post_eps(m, c.eps);
            }
            ac.clear();
            self.matvec(&l.wo, &s.att, &mut s.tmp, &mut ac);
            self.lora_add(set.as_deref(), li, lora::O, &s.att, 1, &mut s.tmp);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut s.tmp, &b.o); // a74 (Granite Code): the same order as the batch path
            }
            if !l.post_attn_norm.is_empty() {
                rmsnorm_inplace(&mut s.tmp, &l.post_attn_norm, post_eps); // Gemma 3
            }
            for (x, d) in s.x.iter_mut().zip(&s.tmp) {
                *x += c.residual_scale * d;
            }

            // ---- feed-forward (SwiGLU, ou GeGLU no Gemma; MoE: os especialistas do token)
            k2h::norm(l.norm_groups, &mut s.xn, &s.x, &l.ffn_norm, c.eps);
            if let Some(moe) = &l.moe {
                match (&s.expert_card, &set) {
                    (Some(card), None) => self.moe_token_card(card, li, moe, &s.xn, &mut s.tmp), // a72
                    _ => self.moe_token_l(set.as_deref(), li, moe, &s.xn, &mut s.tmp),
                }
                for (x, d) in s.x.iter_mut().zip(&s.tmp) {
                    *x += c.residual_scale * d;
                }
                continue;
            }
            ac.clear();
            self.matvec(&l.w_gate, &s.xn, &mut s.gate, &mut ac);
            self.matvec(&l.w_up, &s.xn, &mut s.up, &mut ac);
            self.lora_add(set.as_deref(), li, lora::GATE, &s.xn, 1, &mut s.gate);
            self.lora_add(set.as_deref(), li, lora::UP, &s.xn, 1, &mut s.up);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut s.gate, &b.gate);
                add_bias_rows(&mut s.up, &b.up);
            }
            let t_silu = std::time::Instant::now();
            if l.spark.is_some() {
                spark25::gelu_erf_mul(&mut s.gate, &s.up); // Spark-X2.5 (a76): the exact GELU
            } else if c.gelu {
                gelu_mul(&mut s.gate, &s.up); // gelu(g) * u
            } else {
                silu_mul(&mut s.gate, &s.up); // silu(g) * u
            }
            PH_NS[2].fetch_add(t_silu.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            ac.clear();
            self.matvec(&l.w_down, &s.gate, &mut s.tmp, &mut ac);
            self.lora_add(set.as_deref(), li, lora::DOWN, &s.gate, 1, &mut s.tmp);
            if let Some(b) = &l.xb {
                add_bias_rows(&mut s.tmp, &b.down);
            }
            if !l.post_ffn_norm.is_empty() {
                rmsnorm_inplace(&mut s.tmp, &l.post_ffn_norm, post_eps);
            }
            for (x, d) in s.x.iter_mut().zip(&s.tmp) {
                *x += c.residual_scale * d;
            }
            // HRM-Text (a76): the end of a low or a high pass (`hrm.rs`)
            if let Some(r) = hrm_run.as_mut() {
                r.end_slot(self, li, &mut s.x);
            }
            #[cfg(test)]
            let between = a28_loop_norm(loop_norm, li, n_phys, n_phys * loops, false);
            #[cfg(not(test))]
            let between = loop_norm && (li + 1) % n_phys == 0 && li + 1 < n_phys * loops;
            if between {
                rmsnorm_inplace(&mut s.x, &self.out_norm, c.eps); // Nanbeige4.3: between two passes
            }
        }

        if want_logits {
            k2h::norm(self.out_groups(), &mut s.xn, &s.x, &self.out_norm, c.eps);
            // só as linhas do vocabulário (o tensor pode ter mais)
            ac.clear();
            self.matvec(&self.output, &s.xn, &mut s.logits, &mut ac);
            self.scale_logits(&mut s.logits);
        }
    }
}

/// Diagnóstico das fases fora das multiplicações (só na passada de um token): 0 = quantização da
/// ativação, 1 = atenção, 2 = SwiGLU (silu), 3 = amostragem (preenchido em mod.rs).
/// 6 = RoPE of the one-token pass (a77; only counted with `BURITI_DIAG`, the clock does not run otherwise).
pub static PH_NS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnosis (a77): time and weight bytes of the one-token products of the output head alone (`Model::note_head`); also inside `MV_NS`/`MV_BYTES`.
pub static HEAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static HEAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Diagnóstico por tipo de quantização (índice = `Dtype as usize`): ns e bytes de pesos lidos.
pub static MV_NS: [std::sync::atomic::AtomicU64; Dtype::COUNT] = [const { std::sync::atomic::AtomicU64::new(0) }; Dtype::COUNT];
pub static MV_BYTES: [std::sync::atomic::AtomicU64; Dtype::COUNT] = [const { std::sync::atomic::AtomicU64::new(0) }; Dtype::COUNT];

/// RMSNorm no próprio vetor (normas por cabeça de Q/K). A mesma conta de `rmsnorm`.
/// Planted bug 2 (tests only): the attention gate is not applied.
fn muse_skip_gate() -> bool {
    crate::native::muse::plant(2)
}

/// The epsilon of the Muse Glimmer norms after attention and FFN. Planted bug 3 (tests only): the ordinary epsilon.
fn muse_post_eps(m: &MuseLayer, eps: f32) -> f32 {
    if crate::native::muse::plant(3) {
        eps
    } else {
        m.post_eps
    }
}

/// Attention scale of a Gemma 3 file (0 = the default 1/sqrt(head_dim)). llama.cpp b12606 and master
/// (`src/models/gemma3.cpp`, `load_arch_hparams`; read on 2026-12-19): the 27B
/// (62 layers) scales by 1/sqrt(n_embd / n_head) = 1/sqrt(query_pre_attn_scalar), every other size by 1/sqrt(head_dim); the
/// GGUF has no key for it. The own key `gemma3.attention.scale` (written by the folder route when `query_pre_attn_scalar`
/// differs from head_dim, see `hfmodel/arch.rs`) wins when present, so a folder of any size can carry the scalar.
pub(crate) fn gemma3_att_scale(key: Option<f64>, n_layer: usize, n_embd: usize, n_head: usize) -> f32 {
    // planted bugs of the a24 tests (BURITI_PLANT_A24_GSCALE=1 no scale at all, 2 the key is ignored, 3 the 62-layer rule is missing)
    #[cfg(test)]
    let (plant, key) = (a24_plant("GSCALE"), if a24_plant("GSCALE") == 2 { None } else { key });
    #[cfg(not(test))]
    let plant = 0;
    // BURITI_PLANT_A26_GSCALE=1 no square root, 2 no division by the heads, 3 the 48-layer 12B takes the 27B rule too
    #[cfg(test)]
    let a26 = a26_plant("GSCALE");
    #[cfg(not(test))]
    let a26 = 0;
    if plant == 1 {
        return 0.0;
    }
    if let Some(k) = key.filter(|k| k.is_finite() && *k > 0.0) {
        return k as f32;
    }
    if (n_layer == 62 || (a26 == 3 && n_layer == 48)) && plant != 3 && n_head > 0 {
        let q = (n_embd / if a26 == 2 { 1 } else { n_head }) as f32;
        return 1.0 / if a26 == 1 { q } else { q.sqrt() };
    }
    0.0
}

fn rmsnorm_inplace(v: &mut [f32], w: &[f32], eps: f32) {
    let ss = dot_f32(v, v) / v.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for (x, wv) in v.iter_mut().zip(w) {
        *x = *x * inv * wv;
    }
}

pub(crate) fn rmsnorm(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    let ss = dot_f32(x, x) / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for ((o, xv), wv) in out.iter_mut().zip(x).zip(w) {
        *o = xv * inv * wv;
    }
}

/// Rotaciona o par de índice `i`: com `norm` (Llama) os elementos adjacentes (2i, 2i+1); sem (Qwen2/NeoX),
/// os elementos (i, i + hd/2).
#[inline(always)]
fn rot_pair(v: &mut [f32], i: usize, half: usize, sin: f32, cos: f32, norm: bool) {
    let (ia, ib) = if norm { (2 * i, 2 * i + 1) } else { (i, i + half) };
    let (a, b) = (v[ia], v[ib]);
    v[ia] = a * cos - b * sin;
    v[ib] = a * sin + b * cos;
}

/// Mesmo que `rope`, com os pares (seno, cosseno) já calculados para a posição.
fn rope_cs(v: &mut [f32], cs: &[(f32, f32)], norm: bool) {
    let half = cs.len(); // n_rot / 2: só as primeiras n_rot dimensões giram (RoPE parcial)
    for i in 0..half {
        let (sin, cos) = cs[i];
        rot_pair(v, i, half, sin, cos, norm);
    }
}

/// DIAGNOSTIC (D176), off by default: with the environment variable `BURITI_ROPE_F64=1` the sine and cosine of the RoPE angle are computed in f64 and
/// rounded to f32, instead of the f32 `sin_cos` of the platform's libm. The f32 functions of glibc, MinGW and Apple's libm can differ in the last bit
/// (measured: the RoPE table of the tiny golden model differs between Windows and Linux, D174), and the int8 rounding of the activations can turn that
/// last bit into a larger difference of the logits. Only a switch for experiments (never settable from the web); the default path is unchanged.
/// Covers the RoPE of `model.rs` (Llama, Qwen2, Qwen3, Mistral, Gemma, Phi, M-RoPE); Qwen3.5, StarCoder2 and the vision tower keep the f32 call.
pub(crate) fn rope_sin_cos(x: f32) -> (f32, f32) {
    static F64: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *F64.get_or_init(|| std::env::var("BURITI_ROPE_F64").map_or(false, |v| v == "1")) {
        sin_cos_via_f64(x)
    } else {
        x.sin_cos()
    }
}

/// The f64 route of `rope_sin_cos`, separate so that a test can call it without the environment.
pub(crate) fn sin_cos_via_f64(x: f32) -> (f32, f32) {
    let (s, c) = (x as f64).sin_cos();
    (s as f32, c as f32)
}

/// RoPE: rotaciona cada par pelo ângulo `pos * inv_freq[i]`.
pub(crate) fn rope(v: &mut [f32], pos: usize, inv_freq: &[f32], norm: bool, mscale: f32) {
    let half = inv_freq.len();
    for i in 0..half {
        let (sin, cos) = rope_sin_cos(pos as f32 * inv_freq[i]);
        let (sin, cos) = (sin * mscale, cos * mscale);
        rot_pair(v, i, half, sin, cos, norm);
    }
}

pub(crate) fn load_tensor(g: &Gguf, name: &str) -> Result<Tensor, String> {
    let info = g.tensors.get(name).ok_or_else(|| format!("missing tensor: {name}"))?;
    let dtype = Gguf::dtype_of(info).ok_or_else(|| crate::errcode::coded("err_quant", &[name, &info.ggml_type.to_string()], format!("tensor {name}: quantization type {} is not supported by the own engine yet", info.ggml_type)))?;
    let cols = info.dims[0];
    // dimensões absurdas (arquivo malformado) saturam e caem nas checagens abaixo, sem estouro
    let rows: usize = info.dims[1..].iter().fold(1, |n, &d| n.saturating_mul(d));
    let (be, bb) = dtype.block();
    if cols % be != 0 {
        return Err(format!("tensor {name}: {cols} columns is not a multiple of the block size {be}"));
    }
    let row_bytes = (cols / be).saturating_mul(bb);
    let end = rows.checked_mul(row_bytes).and_then(|n| n.checked_add(info.offset));
    if end.is_none_or(|e| e > g.mmap.len()) {
        return Err(format!("tensor {name} goes past the end of the file"));
    }
    Ok(Tensor { dtype, rows, cols, off: info.offset, row_bytes, rep: None })
}

/// Dispensa do conjunto de trabalho do processo as páginas inteiras de `mm[off..off+n]` (Windows:
/// `VirtualUnlock` em páginas não travadas as remove do conjunto de trabalho; o erro NOT_LOCKED é o
/// esperado). É só um conselho: o conteúdo continua acessível (relido do arquivo se preciso). Devolve os
/// bytes dispensados (0 fora do Windows ou se falhar).
fn release_pages(mm: &[u8], off: usize, n: usize) -> usize {
    // file mappings only (callers check `is_map`); the OS variants (Windows, Linux, macOS) live in `repack.rs` (item 35)
    super::repack::release_pages_os(mm, off, n, false)
}

/// Vetor f32 (normas e vieses) — F32 ou F16.
fn load_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = load_tensor(g, name)?;
    let n = t.cols * t.rows;
    // o tipo é conferido ANTES de fatiar: num formato de blocos, `n * bytes_do_bloco` passaria do arquivo (pânico)
    if !matches!(t.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16) {
        return Err(format!("tensor {name}: expected F32/F16/BF16"));
    }
    let bytes = &g.mmap[t.off..t.off + n * t.dtype.block().1];
    match t.dtype {
        Dtype::F32 => Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()),
        Dtype::F16 => Ok(bytes.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        Dtype::BF16 => Ok(bytes.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()),
        _ => Err(format!("tensor {name}: expected F32/F16/BF16")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Referência em f64 do roteador: softmax sobre todos, os k maiores, renormalizados ou não.
    fn reference(logits: &[f32], k: usize, norm: bool) -> Vec<(usize, f64)> {
        let sum: f64 = logits.iter().map(|&x| (x as f64).exp()).sum();
        let mut p: Vec<(usize, f64)> = logits.iter().enumerate().map(|(i, &x)| (i, (x as f64).exp() / sum)).collect();
        p.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        p.truncate(k);
        let s: f64 = p.iter().map(|e| e.1).sum();
        if norm {
            p.iter_mut().for_each(|e| e.1 /= s);
        }
        p.sort_by_key(|e| e.0);
        p
    }

    #[test]
    fn moe_router_picks_the_top_experts_in_index_order() {
        let logits = [0.3f32, 2.0, -1.0, 2.0, 0.9, -3.0, 1.5, 0.0];
        for norm in [false, true] {
            for k in [1usize, 2, 4, 8] {
                let got = moe_select(&logits, k, norm);
                let want = reference(&logits, k, norm);
                assert_eq!(got.iter().map(|e| e.0).collect::<Vec<_>>(), want.iter().map(|e| e.0).collect::<Vec<_>>(), "k={k} norm={norm}");
                for (g, w) in got.iter().zip(&want) {
                    assert!((g.1 as f64 - w.1).abs() < 1e-6, "k={k} norm={norm}: {g:?} {w:?}");
                }
                let total: f32 = got.iter().map(|e| e.1).sum();
                assert!(if norm || k == 8 { (total - 1.0).abs() < 1e-5 } else { total < 1.0 }, "soma {total} com k={k} norm={norm}");
            }
        }
        // empate: o de menor índice (1 antes de 3)
        assert_eq!(moe_select(&logits, 1, false)[0].0, 1);
        assert_eq!(moe_logits(&[1.0, 0.0, 0.0, 2.0], &[3.0, 5.0]), vec![3.0, 10.0]);
    }

    /// O prefill em lote deve dar o mesmo resultado que processar token a token.
    /// Usa o modelo indicado em BURITI_TEST_MODEL (ou o Qwen 0,5B de buriti-data); pula se não existir.
    #[test]
    fn batch_equals_sequential() {
        let Some(path) = test_model_path() else { return };
        // nos dois caminhos: com os tensores Q4_K reempacotados (se a CPU permite) e no layout original
        for repack in [true, false] {
            let m = Model::load_with(Path::new(&path), repack).expect("carregar modelo");
            eprintln!("repack = {repack}: {} tensores reempacotados", n_repacked(&m));
            batch_vs_sequential(&m);
        }
    }

    /// Entrada por embedding (visão, D50/M4): trocar o embedding de alguns tokens pelo MESMO vetor que o token daria tem de
    /// ser idêntico (logits e bytes do KV), inclusive com o lote cortado em pontos diferentes; e com um vetor de OUTRO
    /// token o resultado tem de mudar (teste com dentes).
    #[test]
    fn embd_override_equals_token_path() {
        let Some(path) = test_model_path() else { return };
        let m = Model::load(Path::new(&path)).expect("carregar modelo");
        if m.sc2.is_some() {
            return;
        }
        let n_embd = m.cfg.n_embd;
        let row = |tok: u32| -> Vec<f32> {
            let mut v = vec![0f32; n_embd];
            dequant_row(m.embd.dtype, m.embd.row(&m.gguf.mmap[..], tok as usize), &mut v);
            v.iter_mut().for_each(|x| *x *= m.cfg.embed_scale);
            v
        };
        let toks: Vec<u32> = (0..45u32).map(|i| (i * 37 + 11) % 2000 + 5).collect();
        let pos: Vec<usize> = (5..21).chain([30, 44]).collect();
        let same: Vec<Vec<f32>> = pos.iter().map(|&i| row(toks[i])).collect();
        let other: Vec<Vec<f32>> = pos.iter().map(|&i| row(toks[i] + 1)).collect();
        let mk = |v: &Vec<Vec<f32>>, lo: usize, hi: usize| -> Vec<(usize, Vec<f32>)> { pos.iter().zip(v).filter(|(&i, _)| i >= lo && i < hi).map(|(&i, e)| (i - lo, e.clone())).collect() };
        let run = |v: &Vec<Vec<f32>>, cuts: &[usize]| -> Session {
            let mut s = m.new_session(128);
            let mut lo = 0;
            for &hi in cuts {
                let e = mk(v, lo, hi);
                let refs: Vec<(usize, &[f32])> = e.iter().map(|(i, x)| (*i, x.as_slice())).collect();
                m.forward_batch_embd(&mut s, &toks[lo..hi], &refs, lo, hi == toks.len());
                lo = hi;
            }
            s
        };
        let mut plain = m.new_session(128);
        m.forward_batch(&mut plain, &toks, 0, true);
        for cuts in [vec![45usize], vec![13, 45], vec![7, 20, 33, 45]] {
            let s = run(&same, &cuts);
            assert_eq!(s.logits, plain.logits, "logits diferem com cortes {cuts:?}");
            assert_eq!(s.k, plain.k, "KV (K) difere com cortes {cuts:?}");
            assert_eq!(s.v, plain.v, "KV (V) difere com cortes {cuts:?}");
        }
        let d = run(&other, &[45]);
        let maxd = d.logits.iter().zip(&plain.logits).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        assert!(maxd > 1e-3, "embeddings de outro token não mudaram os logits (diferença máx {maxd})");
    }

    /// `forward_hidden` (embeddings, D77): o estado da linha i é exatamente o `xn` que `forward_batch` deixa depois de
    /// processar os tokens 0..=i (igualdade estrita, com o lote cortado em pontos diferentes), e o último estado
    /// reproduz os logits contra uma referência em f64 (as linhas do vocabulário desquantizadas), dentro do ruído da ativação int8.
    #[test]
    fn hidden_states_equal_the_logit_path_and_reproduce_logits() {
        let Some(path) = test_model_path() else { return };
        let m = Model::load(Path::new(&path)).expect("carregar modelo");
        let n_embd = m.cfg.n_embd;
        let toks: Vec<u32> = (0..45u32).map(|i| (i * 37 + 11) % 2000 + 5).collect();
        let mut s = m.new_session(128);
        let mut h = Vec::new();
        for (lo, hi) in [(0usize, 13usize), (13, 40), (40, 45)] {
            m.forward_hidden(&mut s, &toks[lo..hi], lo, &mut h).unwrap();
        }
        assert_eq!(h.len(), toks.len() * n_embd);
        for i in [0usize, 1, 12, 13, 39, 44] {
            let mut r = m.new_session(128);
            m.forward_batch(&mut r, &toks[..=i], 0, true);
            assert_eq!(&h[i * n_embd..(i + 1) * n_embd], &r.xn[..], "estado do token {i} difere do caminho dos logits");
        }
        // referência em f64: logit(v) = saída[v] · estado_final
        let mut r = m.new_session(128);
        m.forward_batch(&mut r, &toks, 0, true);
        let last = &h[(toks.len() - 1) * n_embd..];
        let mut row = vec![0f32; n_embd];
        let (mut best, mut best_v) = (f64::MIN, 0usize);
        for v in 0..m.cfg.n_vocab {
            dequant_row(m.output.dtype, m.output.row(&m.gguf.mmap[..], v), &mut row);
            let l: f64 = row.iter().zip(last).map(|(a, b)| *a as f64 * *b as f64).sum();
            if l > best {
                (best, best_v) = (l, v);
            }
            if v % 5000 == 0 {
                assert!((l - r.logits[v] as f64).abs() < 0.5, "logit {v}: referência {l} vs motor {}", r.logits[v]);
            }
        }
        let top = r.logits.iter().cloned().fold(f32::MIN, f32::max);
        assert!((r.logits[best_v] - top).abs() < 0.5, "o melhor token da referência ({best_v}) não está entre os melhores do motor");
    }

    fn test_model_path() -> Option<String> {
        let path = std::env::var("BURITI_TEST_MODEL").unwrap_or_else(|_| {
            format!("{}/buriti-data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf", env!("CARGO_MANIFEST_DIR"))
        });
        if !std::path::Path::new(&path).exists() {
            eprintln!("modelo de teste ausente, pulando: {path}");
            return None;
        }
        Some(path)
    }

    fn n_repacked(m: &Model) -> usize {
        m.layers.iter().map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().filter(|t| t.rep.is_some()).count()).sum()
    }

    fn n_repacked_q6(m: &Model) -> usize {
        m.layers.iter().map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().filter(|t| t.dtype == Dtype::Q6K && t.rep.is_some()).count()).sum()
    }

    /// Modelos para os testes de Q6_K: `BURITI_TEST_MODELS` (separados por `;`), senão `BURITI_TEST_MODEL`,
    /// senão os Qwen 0,5B e 1,5B de buriti-data. Só os que existem.
    fn test_model_paths() -> Vec<String> {
        let list: Vec<String> = match (std::env::var("BURITI_TEST_MODELS"), std::env::var("BURITI_TEST_MODEL")) {
            (Ok(v), _) => v.split(';').map(str::to_string).collect(),
            (_, Ok(v)) => vec![v],
            _ => ["qwen2.5-0.5b-instruct-q4_k_m.gguf", "qwen2.5-1.5b-instruct-q4_k_m.gguf"].iter().map(|f| format!("{}/buriti-data/models/{f}", env!("CARGO_MANIFEST_DIR"))).collect(),
        };
        list.into_iter().filter(|p| std::path::Path::new(p).exists()).collect()
    }

    /// Com o Q6_K reempacotado (ligado por padrão), o prefill em lote continua igual ao token a token
    /// (KV cache idêntico byte a byte, logits e argmax coerentes), em modelos que TÊM tensores Q6_K de
    /// camada; e o caminho todo reempacotado fica perto do original. Com `BURITI_NO_REPACK_Q6` ligado o
    /// teste não prova nada sobre o Q6_K e avisa.
    #[test]
    fn batch_equals_sequential_with_q6_repacked() {
        let paths = test_model_paths();
        if paths.is_empty() {
            eprintln!("nenhum modelo de teste, pulando");
            return;
        }
        let can_repack = super::super::repack::Repacked::new(&[0u8; 144 * 8], 8, 256).is_some();
        let mut with_q6 = 0;
        for path in paths {
            let m = Model::load_with(Path::new(&path), true).expect("carregar modelo");
            let (n6, n) = (n_repacked_q6(&m), n_repacked(&m));
            eprintln!("{path}: {n} tensores reempacotados, {n6} deles Q6_K");
            if can_repack && super::super::repack::q6_enabled() {
                with_q6 += (n6 > 0) as usize;
            }
            batch_vs_sequential(&m);
            // contra o layout original (só a ordem de soma em float muda; mesma folga do teste do Q4_K)
            let off = Model::load_with(Path::new(&path), false).unwrap();
            let toks: Vec<u32> = (0..40u32).map(|i| 500 + (i * 53) % 7000).collect();
            let (mut a, mut b) = (m.new_session(128), off.new_session(128));
            m.forward_batch(&mut a, &toks, 0, true);
            off.forward_batch(&mut b, &toks, 0, true);
            let lsm = |v: &[f32]| { let mx = v.iter().cloned().fold(f32::MIN, f32::max); let z: f32 = v.iter().map(|x| (x - mx).exp()).sum(); v.iter().map(|x| x - mx - z.ln()).collect::<Vec<f32>>() };
            let (la, lb) = (lsm(&a.logits), lsm(&b.logits));
            let mut idx: Vec<usize> = (0..lb.len()).collect();
            idx.sort_by(|&i, &j| lb[j].total_cmp(&lb[i]));
            let top: f32 = idx[..10].iter().map(|&i| (la[i] - lb[i]).abs()).fold(0.0, f32::max);
            eprintln!("{path}: logprob dos 10 mais prováveis, repacked contra original: {top:.4}");
            assert_eq!(idx[0], a.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0, "argmax difere");
            // limite 0,5: mesma razão do teste `repacked_close_to_plain` (D72)
            assert!(top < 0.5, "caminho reempacotado (com Q6_K) longe do original: {top}");
        }
        if can_repack && super::super::repack::q6_enabled() {
            assert!(with_q6 > 0, "nenhum dos modelos de teste tem tensor Q6_K de camada reempacotado: o teste não cobriu o Q6_K");
        }
    }

    /// Com Q8_0/Q5_0/Q4_0 reempacotados (D81, ligados por padrão), o prefill em lote continua igual ao token a token
    /// (KV cache idêntico byte a byte) e o caminho todo fica perto do original. Modelos: os de `test_model_paths`, o SmolVLM
    /// Q8_0 de buriti-data e os de `BURITI_TEST_MODELS32` (`;`). Informa quantos tensores de cada formato foram cobertos.
    #[test]
    fn batch_equals_sequential_with_b32_repacked() {
        let mut paths = test_model_paths();
        paths.push(format!("{}/buriti-data/models/smolvlm-500m-instruct-q8_0.gguf", env!("CARGO_MANIFEST_DIR")));
        if let Ok(extra) = std::env::var("BURITI_TEST_MODELS32") {
            paths.extend(extra.split(';').map(str::to_string));
        }
        paths.dedup();
        let can_repack = super::super::repack::Repacked::new(&[0u8; 144 * 8], 8, 256).is_some();
        let mut covered = [0usize; 3];
        for path in paths.into_iter().filter(|p| Path::new(p).exists()) {
            let m = Model::load_with(Path::new(&path), true).expect("carregar modelo");
            let count = |dt: Dtype| -> usize { m.layers.iter().map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().filter(|t| t.dtype == dt && t.rep.is_some()).count()).sum() };
            let (n8, n5, n4) = (count(Dtype::Q8_0), count(Dtype::Q5_0), count(Dtype::Q4_0));
            eprintln!("{path}: reempacotados {n8} Q8_0, {n5} Q5_0, {n4} Q4_0");
            for (i, n) in [n8, n5, n4].iter().enumerate() {
                covered[i] += n;
            }
            batch_vs_sequential(&m);
            let off = Model::load_with(Path::new(&path), false).unwrap();
            let toks: Vec<u32> = (0..40u32).map(|i| 500 + (i * 53) % 7000).collect();
            let (mut a, mut b) = (m.new_session(128), off.new_session(128));
            m.forward_batch(&mut a, &toks, 0, true);
            off.forward_batch(&mut b, &toks, 0, true);
            let lsm = |v: &[f32]| { let mx = v.iter().cloned().fold(f32::MIN, f32::max); let z: f32 = v.iter().map(|x| (x - mx).exp()).sum(); v.iter().map(|x| x - mx - z.ln()).collect::<Vec<f32>>() };
            let (la, lb) = (lsm(&a.logits), lsm(&b.logits));
            let mut idx: Vec<usize> = (0..lb.len()).collect();
            idx.sort_by(|&i, &j| lb[j].total_cmp(&lb[i]));
            let top: f32 = idx[..10].iter().map(|&i| (la[i] - lb[i]).abs()).fold(0.0, f32::max);
            eprintln!("{path}: logprob dos 10 mais prováveis, repacked contra original: {top:.4}");
            // o argmax pode trocar num empate (texto sem sentido, vários candidatos a poucos centésimos): exige que o escolhido
            // esteja a menos de 0,15 de logprob do melhor do caminho original
            let am = a.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0;
            eprintln!("{path}: argmax original {} (logprob {:.3}) contra repacked {am} (logprob {:.3} no original)", idx[0], lb[idx[0]], lb[am]);
            assert!(lb[idx[0]] - lb[am] < 0.15, "argmax difere sem ser empate");
            assert!(top < 0.5, "caminho reempacotado (com Q8_0/Q5_0/Q4_0) longe do original: {top}");
        }
        eprintln!("tensores cobertos: Q8_0 {}, Q5_0 {}, Q4_0 {}", covered[0], covered[1], covered[2]);
        if can_repack {
            use super::super::repack::{enabled32, Kind32};
            // sem o arquivo do modelo (o CI do GitHub não tem os modelos: buriti-data fica fora do repositório) não há o que cobrir
            let qwen05 = format!("{}/buriti-data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf", env!("CARGO_MANIFEST_DIR"));
            let default_list = std::env::var("BURITI_TEST_MODELS").is_err() && std::env::var("BURITI_TEST_MODEL").is_err();
            if enabled32(Kind32::Q5_0) && default_list && Path::new(&qwen05).exists() {
                assert!(covered[1] > 0, "nenhum modelo de teste com Q5_0 de camada reempacotado");
            }
            if enabled32(Kind32::Q8_0) && Path::new(&format!("{}/buriti-data/models/smolvlm-500m-instruct-q8_0.gguf", env!("CARGO_MANIFEST_DIR"))).exists() {
                assert!(covered[0] > 0, "nenhum modelo de teste com Q8_0 de camada reempacotado");
            }
        }
    }

    /// Com o Q5_K reempacotado (D84, ligado por padrao), o prefill em lote continua igual ao token a token (KV cache
    /// identico byte a byte) e o caminho todo fica perto do original, em modelos que TEM tensores Q5_K de camada
    /// (Phi-3.5 mini Q4_K_M, incluindo as fatias do qkv e do gate_up fundidos). Modelos: os de `test_model_paths` e o Phi-3.5
    /// de `BURITI_TEST_PHI` (padrão: buriti-data/models, se existir). Com `BURITI_NO_REPACK_Q5K` ligado o teste nao prova nada sobre o Q5_K.
    #[test]
    fn batch_equals_sequential_with_q5k_repacked() {
        let mut paths = test_model_paths();
        let phi = std::env::var("BURITI_TEST_PHI").unwrap_or_else(|_| format!("{}/buriti-data/models/Phi-3.5-mini-instruct-Q4_K_M.gguf", env!("CARGO_MANIFEST_DIR")));
        if std::env::var("BURITI_TEST_MODELS").is_err() && Path::new(&phi).exists() {
            paths.push(phi);
        }
        let can_repack = super::super::repack::Repacked::new(&[0u8; 144 * 8], 8, 256).is_some();
        let mut covered = 0usize;
        for path in paths {
            let m = Model::load_with(Path::new(&path), true).expect("carregar modelo");
            let n5: usize = m.layers.iter().map(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().filter(|t| t.dtype == Dtype::Q5K && t.rep.is_some()).count()).sum();
            eprintln!("{path}: {} tensores reempacotados, {n5} deles Q5_K", n_repacked(&m));
            covered += n5;
            batch_vs_sequential(&m);
            let off = Model::load_with(Path::new(&path), false).unwrap();
            let toks: Vec<u32> = (0..40u32).map(|i| 500 + (i * 53) % 7000).collect();
            let (mut a, mut b) = (m.new_session(128), off.new_session(128));
            m.forward_batch(&mut a, &toks, 0, true);
            off.forward_batch(&mut b, &toks, 0, true);
            let lsm = |v: &[f32]| { let mx = v.iter().cloned().fold(f32::MIN, f32::max); let z: f32 = v.iter().map(|x| (x - mx).exp()).sum(); v.iter().map(|x| x - mx - z.ln()).collect::<Vec<f32>>() };
            let (la, lb) = (lsm(&a.logits), lsm(&b.logits));
            let mut idx: Vec<usize> = (0..lb.len()).collect();
            idx.sort_by(|&i, &j| lb[j].total_cmp(&lb[i]));
            let top: f32 = idx[..10].iter().map(|&i| (la[i] - lb[i]).abs()).fold(0.0, f32::max);
            let am = a.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0;
            eprintln!("{path}: logprob dos 10 mais provaveis, repacked contra original: {top:.4}; argmax original {} (logprob {:.3}) contra repacked {am} (logprob {:.3} no original)", idx[0], lb[idx[0]], lb[am]);
            assert!(lb[idx[0]] - lb[am] < 0.15, "argmax difere sem ser empate");
            assert!(top < 0.5, "caminho reempacotado (com Q5_K) longe do original: {top}");
        }
        eprintln!("tensores Q5_K cobertos: {covered}");
        if can_repack && super::super::repack::q5k_enabled() && Path::new(&std::env::var("BURITI_TEST_PHI").unwrap_or_else(|_| format!("{}/buriti-data/models/Phi-3.5-mini-instruct-Q4_K_M.gguf", env!("CARGO_MANIFEST_DIR")))).exists() && std::env::var("BURITI_TEST_MODELS").is_err() {
            assert!(covered > 0, "nenhum modelo de teste com Q5_K de camada reempacotado: o teste nao cobriu o Q5_K");
        }
    }

    /// Diagnóstico (passo 1 do D52): bytes por tipo nos tensores das CAMADAS (`blk.*`), separando os que
    /// já são reempacotados (Q4_K elegível) dos elegíveis para um layout intercalado ainda não feito
    /// (linhas % 8 == 0 e colunas % tamanho do bloco == 0). Só lê o cabeçalho do GGUF:
    /// `BURITI_TEST_MODELS=a.gguf;b.gguf cargo test list_layer_bytes_by_dtype -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn list_layer_bytes_by_dtype() {
        for path in test_model_paths() {
            let g = Gguf::open(Path::new(&path)).expect("abrir GGUF");
            let mut per: Vec<(u64, u64, u64)> = vec![(0, 0, 0); Dtype::COUNT]; // (total, elegível, inelegível)
            for (name, info) in &g.tensors {
                if !name.starts_with("blk.") || info.dims.len() != 2 {
                    continue;
                }
                let Some(dt) = Gguf::dtype_of(info) else { continue };
                let (be, bb) = dt.block();
                let (cols, rows) = (info.dims[0], info.dims[1]);
                let bytes = (rows * cols / be * bb) as u64;
                per[dt as usize].0 += bytes;
                if rows % 8 == 0 && cols % (if be == 256 { 256 } else { 32 }) == 0 {
                    per[dt as usize].1 += bytes;
                } else {
                    per[dt as usize].2 += bytes;
                }
            }
            let total: u64 = per.iter().map(|p| p.0).sum();
            println!("{path}: tensores de camada, {:.1} MB no total", total as f64 / 1e6);
            for (i, p) in per.iter().enumerate().filter(|(_, p)| p.0 > 0) {
                println!("  {:5} total {:8.1} MB ({:4.1}%), elegível (linhas%8, colunas%256) {:8.1} MB, inelegível {:6.1} MB", Dtype::NAMES[i], p.0 as f64 / 1e6, 100.0 * p.0 as f64 / total as f64, p.1 as f64 / 1e6, p.2 as f64 / 1e6);
            }
        }
    }

    fn batch_vs_sequential(m: &Model) {
        let toks: Vec<u32> = (0..45u32).map(|i| 1000 + (i * 37) % 5000).collect();

        let mut a = m.new_session(256);
        for (i, &t) in toks.iter().enumerate() {
            m.forward(&mut a, t, i, i == toks.len() - 1);
        }

        let mut b = m.new_session(256);
        let mut i = 0;
        for chunk in [16usize, 16, 13] {
            m.forward_batch(&mut b, &toks[i..i + chunk], i, i + chunk == toks.len());
            i += chunk;
        }

        let (mut maxd, mut maxv) = (0f32, 0f32);
        for (x, y) in a.logits.iter().zip(&b.logits) {
            maxd = maxd.max((x - y).abs());
            maxv = maxv.max(x.abs());
        }
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0;
        eprintln!("logits: diferença máxima {maxd:.5} (maior valor {maxv:.2})");
        assert_eq!(argmax(&a.logits), argmax(&b.logits), "token mais provável difere");
        assert!(maxd < 0.05 * maxv.max(1.0), "logits divergem demais: {maxd}");

        // o KV cache também precisa coincidir (afeta as próximas respostas)
        let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
        for li in 0..m.cfg.n_layer {
            for (x, y) in a.k[li][..toks.len() * kv_dim].iter().zip(&b.k[li]) {
                assert_eq!(x, y, "K difere na camada {li}");
            }
            for (x, y) in a.v[li][..toks.len() * kv_dim].iter().zip(&b.v[li]) {
                assert_eq!(x, y, "V difere na camada {li}");
            }
        }
    }

    /// O caminho reempacotado dá quase o mesmo que o original (só muda a ordem de soma em float) e
    /// de fato reempacota tensores (se a CPU tiver AVX2).
    #[test]
    fn repacked_close_to_plain() {
        let Some(path) = test_model_path() else { return };
        let (on, off) = (Model::load_with(Path::new(&path), true).unwrap(), Model::load_with(Path::new(&path), false).unwrap());
        assert_eq!(n_repacked(&off), 0);
        if super::super::repack::Repacked::new(&[0u8; 144 * 8], 8, 256).is_some() {
            assert!(n_repacked(&on) > 0, "nada foi reempacotado");
            // o embedding e a saída nunca são reempacotados
            assert!(on.embd.rep.is_none() && on.output.rep.is_none());
        }
        let toks: Vec<u32> = (0..40u32).map(|i| 500 + (i * 53) % 7000).collect();
        let (mut a, mut b) = (on.new_session(128), off.new_session(128));
        on.forward_batch(&mut a, &toks, 0, true);
        off.forward_batch(&mut b, &toks, 0, true);
        let maxv = b.logits.iter().fold(0f32, |m, v| m.max(v.abs()));
        let maxd = a.logits.iter().zip(&b.logits).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0;
        eprintln!("repack contra original: logits dif. máx. {maxd:.5} (maior valor {maxv:.2}), argmax {} / {}", argmax(&a.logits), argmax(&b.logits));
        assert_eq!(argmax(&a.logits), argmax(&b.logits));
        // A diferença de ordem de soma em float (~3e-7 por produto) muda o arredondamento de algumas ativações
        // int8 nas 24 camadas, e isso se acumula: compara-se a logprob dos 10 tokens mais prováveis (o que importa
        // na amostragem), não o logit bruto de todo o vocabulário. Referência medida (texto real, Qwen 0,5B): contra a
        // ativação em float, o caminho original erra até 0,16 e o reempacotado até 0,11 na logprob do top-8: mesmo ruído.
        let lsm = |v: &[f32]| { let mx = v.iter().cloned().fold(f32::MIN, f32::max); let z: f32 = v.iter().map(|x| (x - mx).exp()).sum(); v.iter().map(|x| x - mx - z.ln()).collect::<Vec<f32>>() };
        let (la, lb) = (lsm(&a.logits), lsm(&b.logits));
        let mut idx: Vec<usize> = (0..lb.len()).collect();
        idx.sort_by(|&i, &j| lb[j].total_cmp(&lb[i]));
        let top: f32 = idx[..10].iter().map(|&i| (la[i] - lb[i]).abs()).fold(0.0, f32::max);
        eprintln!("logprob dos 10 mais prováveis: diferença máxima {top:.4}");
        // Limite 0,5 (era 0,35, D72): esta medida (máximo sobre 10 tokens, 40 tokens de texto sem sentido) varia de uma compilação para outra
        // em dois binários cujo código de CPU é o mesmo (0,28 e 0,37; só diferem em código não relacionado), de forma determinística por binário; um defeito real (escala ou linha trocada) dá
        // diferenças de vários pontos, e o `argmax` igual continua exigido.
        assert!(top < 0.5, "caminho reempacotado longe do original: {top}");
    }

    /// Lista metadados e tensores de um GGUF (para investigar arquiteturas novas):
    /// `BURITI_TEST_MODEL=... cargo test dump_gguf -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dump_gguf() {
        let path = std::env::var("BURITI_TEST_MODEL").expect("defina BURITI_TEST_MODEL");
        let g = Gguf::open(Path::new(&path)).expect("abrir GGUF");
        let mut keys: Vec<_> = g.meta.keys().cloned().collect();
        keys.sort();
        for k in keys {
            let v = &g.meta[&k];
            match v {
                Value::A(a) if a.len() > 6 => println!("META {k} = [{} itens]", a.len()),
                _ => println!("META {k} = {v:?}"),
            }
        }
        let mut names: Vec<_> = g.tensors.keys().filter(|n| !n.starts_with("blk.") || n.starts_with("blk.0.")).cloned().collect();
        names.sort();
        for n in names {
            let t = &g.tensors[&n];
            println!("TENSOR {n} tipo={} dims={:?}", t.ggml_type, t.dims);
        }
    }

    /// Imprime os ids de token de uma lista de textos (JSON em BURITI_TEST_FILE) e o prompt de chat
    /// montado, para comparar com o `/tokenize` e o `/apply-template` do llama.cpp:
    /// `BURITI_TEST_MODEL=... BURITI_TEST_FILE=... cargo test dump_tokens -- --ignored --nocapture`
    /// Diagnóstico do vocabulário: `BURITI_TEST_MODEL=... BURITI_TEST_FILE=lista.json cargo test dump_vocab -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dump_vocab() {
        let path = std::env::var("BURITI_TEST_MODEL").expect("defina BURITI_TEST_MODEL");
        let file = std::env::var("BURITI_TEST_FILE").expect("defina BURITI_TEST_FILE");
        let g = Gguf::open(Path::new(&path)).expect("abrir GGUF");
        let tok = Tokenizer::from_gguf(&g).expect("carregar o tokenizador");
        let items: Vec<String> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        for s in items {
            println!("VOCAB {}", tok.debug_lookup(&s));
        }
    }

    #[test]
    #[ignore]
    fn dump_tokens() {
        let path = std::env::var("BURITI_TEST_MODEL").expect("defina BURITI_TEST_MODEL");
        let file = std::env::var("BURITI_TEST_FILE").expect("defina BURITI_TEST_FILE");
        // só o tokenizador: assim dá para validar a tokenização antes de o motor suportar a arquitetura
        let g = Gguf::open(Path::new(&path)).expect("abrir GGUF");
        let tok = Tokenizer::from_gguf(&g).expect("carregar o tokenizador");
        let texts: Vec<String> = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        for (i, t) in texts.iter().enumerate() {
            let ids = tok.encode_plain(t);
            println!("TOK {i} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
        let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
        let convs = [
            vec![msg("user", "Hello! What is 12345 + 678?")],
            vec![msg("system", "  You are a pirate.  "), msg("user", "Say hi"), msg("assistant", "Arr, hi!"), msg("user", "Again, please.")],
            // resposta antiga com raciocínio (Qwen3 o remove do histórico)
            vec![msg("user", "What is 2+2?"), msg("assistant", "<think>\nThe user asks a sum.\n</think>\n\n4."), msg("user", "And 3+3?")],
        ];
        // BURITI_TEST_THINKING=0: the prompt of Qwen3.5 with thinking off (D173); compare with `/apply-template` + `chat_template_kwargs`
        let thinking = std::env::var("BURITI_TEST_THINKING").map_or(true, |v| v != "0");
        for (i, c) in convs.iter().enumerate() {
            let ids = tok.chat_prompt_think(c, None, thinking);
            println!("CHAT {i} {}", serde_json::to_string(&tok.render_all(&ids)).unwrap());
            println!("CHATIDS {i} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        }
    }

    /// Imprime o top-20 de logprobs do próximo token para um texto (sem template de chat), para
    /// comparar com o llama.cpp: `BURITI_TEST_MODEL=... BURITI_TEST_TEXT=... cargo test dump_logits -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dump_logits() {
        let path = std::env::var("BURITI_TEST_MODEL").expect("defina BURITI_TEST_MODEL");
        let text = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "The capital of France is".into());
        let mut m = Model::load(Path::new(&path)).expect("carregar modelo");
        // BURITI_TEST_LORA (+ BURITI_TEST_LORA_SCALE): applies an adapter (D127), to compare with llama-server --lora
        if let Ok(p) = std::env::var("BURITI_TEST_LORA") {
            let scale: f32 = std::env::var("BURITI_TEST_LORA_SCALE").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
            let skipped = m.attach_lora(&[(std::path::PathBuf::from(p), scale)]);
            assert!(skipped.is_empty(), "adapter refused: {skipped:?}");
        }
        let mut ids = m.tok.encode_plain(&text);
        if let Some(b) = m.tok.bos() {
            ids.insert(0, b); // Llama 3 espera o BOS no início
        }
        // BURITI_TEST_CTX: contexto configurado (escolhe o conjunto de fatores do longrope: acima do original, o `long`)
        let cfg_ctx = std::env::var("BURITI_TEST_CTX").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let mut s = m.new_session((ids.len() + 16).max(512).max(cfg_ctx));
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
        let mut idx: Vec<usize> = (0..s.logits.len()).collect();
        idx.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
        println!("IDS {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        for &t in idx.iter().take(20) {
            println!("TOP {t} {:.5}", s.logits[t] - lse);
        }
    }

    /// Diagnostic of the Gemma 4 12B defect (0.8.4, D260): the normed hidden state of the LAST position, the vector that the output matrix multiplies, to compare
    /// with llama-server started with the embeddings switch and no pooling. Prints "HID" and the values, and the same top-10 as `dump_logits`.
    /// `BURITI_TEST_MODEL=... BURITI_TEST_TEXT=... cargo test dump_hidden -- --ignored --nocapture`. Only for the architectures whose forward pass leaves the vector in `xn`.
    #[test]
    #[ignore]
    fn dump_hidden() {
        let path = std::env::var("BURITI_TEST_MODEL").expect("defina BURITI_TEST_MODEL");
        let text = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "The capital of France is".into());
        let m = Model::load(Path::new(&path)).expect("carregar modelo");
        let mut ids = m.tok.encode_plain(&text);
        if let Some(b) = m.tok.bos() {
            ids.insert(0, b);
        }
        let mut s = m.new_session((ids.len() + 16).max(512));
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        let n = m.cfg.n_embd;
        println!("IDS {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        println!("HID {}", s.xn[..n].iter().map(|v| format!("{v:.6}")).collect::<Vec<_>>().join(","));
    }

    /// End-to-end speed and time per weight format (own engine only): prefill of ~256 tokens in batches of 32, then 24
    /// generation steps. The model is loaded with the IQ4_NL / Q2_K / Q3_K repacking ON and OFF, alternating (ON, OFF, ON, OFF,
    /// ...) inside this one process, `BURITI_TEST_ROUNDS` times each (default 3); the best of each configuration is printed.
    /// `BURITI_TEST_MODEL=... cargo test --bin buriti bench_model_formats -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_model_formats() {
        let paths = std::env::var("BURITI_TEST_MODELS").or_else(|_| std::env::var("BURITI_TEST_MODEL")).expect("set BURITI_TEST_MODEL (or BURITI_TEST_MODELS, separated by `;`)");
        for path in paths.split(';').filter(|p| !p.is_empty()) {
            println!("=== {path}");
            bench_model_formats_one(path);
        }
    }

    fn bench_model_formats_one(path: &str) {
        use std::sync::atomic::Ordering::Relaxed;
        let rounds: usize = std::env::var("BURITI_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let n_gen = 24usize;
        type Run = (f64, f64, Vec<(usize, f64, f64)>, usize);
        let mut best: [Option<Run>; 2] = [None, None];
        for round in 0..rounds {
            // alternate which configuration goes first, so that an order effect cancels
            let order = if round % 2 == 0 { [true, false] } else { [false, true] };
            for on in order {
                let ci = if on { 0 } else { 1 };
                super::super::repack::TEST_NEW_REPACK_OFF.store(!on, Relaxed);
                super::super::repack::TEST_IQ4NL_ON.store(on, Relaxed);
                let m = Model::load(Path::new(path)).expect("load model");
                let text = "The capital of France is Paris. It is known for the Eiffel Tower, the Louvre and its many cafes. ".repeat(24);
                let mut ids = m.tok.encode_plain(&text);
                if let Some(b) = m.tok.bos() {
                    ids.insert(0, b);
                }
                ids.truncate(256);
                let mut s = m.new_session(ids.len() + n_gen + 16);
                for c in MV_NS.iter() {
                    c.store(0, Relaxed);
                }
                let t0 = std::time::Instant::now();
                let mut i = 0;
                while i < ids.len() {
                    let end = (i + 32).min(ids.len());
                    m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
                    i = end;
                }
                let pre = t0.elapsed().as_secs_f64();
                let pre_ns: Vec<f64> = MV_NS.iter().map(|c| c.swap(0, Relaxed) as f64 / 1e9).collect();
                let t1 = std::time::Instant::now();
                for k in 0..n_gen {
                    m.forward(&mut s, 1000 + k as u32, ids.len() + k, true);
                }
                let gen = t1.elapsed().as_secs_f64();
                let gen_ns: Vec<f64> = MV_NS.iter().map(|c| c.swap(0, Relaxed) as f64 / 1e9).collect();
                let per: Vec<(usize, f64, f64)> = (0..Dtype::COUNT).filter(|&d| pre_ns[d] > 0.0 || gen_ns[d] > 0.0).map(|d| (d, pre_ns[d], gen_ns[d])).collect();
                println!("round {round} repack {}: prefill {:.1} tok/s ({pre:.2}s), generation {:.2} tok/s ({gen:.2}s)", if on { "ON " } else { "OFF" }, ids.len() as f64 / pre, n_gen as f64 / gen);
                if best[ci].as_ref().map_or(true, |b| pre + gen < b.0 + b.1) {
                    best[ci] = Some((pre, gen, per, ids.len()));
                }
            }
        }
        super::super::repack::TEST_NEW_REPACK_OFF.store(false, Relaxed);
        super::super::repack::TEST_IQ4NL_ON.store(false, Relaxed);
        for (ci, name) in ["ON", "OFF"].into_iter().enumerate() {
            let (pre, gen, per, n) = best[ci].take().unwrap();
            println!("BEST {name}: prefill {:.1} tok/s, generation {:.2} tok/s ({n} prompt tokens)", n as f64 / pre, n_gen as f64 / gen);
            for (d, p, g) in per {
                println!("  {name} {:8} prefill {:.3}s ({:.0}% of {pre:.2}s)  generation {:.3}s ({:.0}% of {gen:.2}s)", Dtype::NAMES[d], p, 100.0 * p / pre, g, 100.0 * g / gen);
            }
        }
    }

    /// Logits with the IQ4_NL / Q2_K / Q3_K repacking ON and OFF on a real file (own engine only): (1) with it ON, the batched
    /// prefill (batches of 32) must equal the token-by-token pass bit for bit (CLAUDE.md principle 1: this FAILS the test);
    /// (2) ON against OFF: Q2_K and Q3_K are expected to be bit-identical to the original kernels (a path matching `BURITI_TEST_EXPECT_IDENTICAL`
    /// makes a difference fail the test); IQ4_NL changes the float summation order (like Q4_0 did in D81), so for it only the size
    /// of the difference and the top-1 token are reported. `BURITI_TEST_MODELS=a.gguf;b.gguf` (or `BURITI_TEST_MODEL`).
    #[test]
    #[ignore]
    fn repack_model_logits_check() {
        use std::sync::atomic::Ordering::Relaxed;
        let paths = std::env::var("BURITI_TEST_MODELS").or_else(|_| std::env::var("BURITI_TEST_MODEL")).expect("set BURITI_TEST_MODEL (or BURITI_TEST_MODELS, separated by `;`)");
        let expect = std::env::var("BURITI_TEST_EXPECT_IDENTICAL").unwrap_or_default();
        for path in paths.split(';').filter(|p| !p.is_empty()) {
            // models whose path contains one of the `;`-separated substrings of BURITI_TEST_EXPECT_IDENTICAL must show no difference
            let expect_identical = expect.split(';').any(|s| !s.is_empty() && path.contains(s));
            let run = |off: bool, seq: bool| -> Vec<f32> {
                super::super::repack::TEST_NEW_REPACK_OFF.store(off, Relaxed);
                super::super::repack::TEST_IQ4NL_ON.store(!off, Relaxed);
                let m = Model::load(Path::new(path)).expect("load model");
                let text = "The capital of France is Paris. It is known for the Eiffel Tower, the Louvre and its many cafes. ".repeat(8);
                let mut ids = m.tok.encode_plain(&text);
                if let Some(b) = m.tok.bos() {
                    ids.insert(0, b);
                }
                ids.truncate(96);
                let mut s = m.new_session(ids.len() + 16);
                if seq {
                    for (i, &t) in ids.iter().enumerate() {
                        m.forward(&mut s, t, i, i + 1 == ids.len());
                    }
                } else {
                    let mut i = 0;
                    while i < ids.len() {
                        let end = (i + 32).min(ids.len());
                        m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
                        i = end;
                    }
                }
                s.logits.clone()
            };
            let on_batch = run(false, false);
            let on_seq = run(false, true);
            let off_batch = run(true, false);
            super::super::repack::TEST_NEW_REPACK_OFF.store(false, Relaxed);
        super::super::repack::TEST_IQ4NL_ON.store(false, Relaxed);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let top = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
            let ndiff = on_batch.iter().zip(&off_batch).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let maxdiff = on_batch.iter().zip(&off_batch).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            println!(
                "{path}: ON batched == ON token-by-token: {}; ON vs OFF: {ndiff} of {} logits differ, max |diff| {maxdiff:e}, top-1 {} (ON {}, OFF {})",
                bits(&on_batch) == bits(&on_seq),
                on_batch.len(),
                if top(&on_batch) == top(&off_batch) { "same" } else { "DIFFERENT" },
                top(&on_batch),
                top(&off_batch)
            );
            assert_eq!(bits(&on_batch), bits(&on_seq), "{path}: batched prefill differs from token by token with the repacking ON");
            if expect_identical {
                assert_eq!(ndiff, 0, "{path}: Q2_K/Q3_K repacking must not change any logit");
            }
        }
    }

    /// How the IQ4_NL / Q2_K / Q3_K repacking changes the distance to the FLOAT file of the same model (own engine only):
    /// `BURITI_TEST_REF=<float.gguf> BURITI_TEST_MODEL=<quantized.gguf> cargo test --bin buriti repack_error_vs_reference -- --ignored --nocapture`.
    /// The same token ids go through the float model and through the quantized model loaded with the repacking OFF and ON, one
    /// position at a time; per configuration the mean KL(float || quantized) over all positions, the agreement of the best token with
    /// the float model and the largest |difference of logprob| among the float model's 5 best tokens; and the same between OFF and ON.
    /// If the repacking only reorders float sums, OFF and ON must be equally far from the float model (ratio near 1).
    #[test]
    #[ignore]
    fn repack_error_vs_reference() {
        use std::sync::atomic::Ordering::Relaxed;
        let rp = std::env::var("BURITI_TEST_REF").expect("set BURITI_TEST_REF (the float file)");
        let qp = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL (the quantized file)");
        let repack = super::super::repack::TEST_NEW_REPACK_OFF.load(Relaxed);
        assert!(!repack);
        let load = |off: bool, path: &str| {
            super::super::repack::TEST_NEW_REPACK_OFF.store(off, Relaxed);
            super::super::repack::TEST_IQ4NL_ON.store(!off, Relaxed);
            Model::load(Path::new(path)).expect("load model")
        };
        let rm = load(true, &rp);
        let qoff = load(true, &qp);
        let qon = load(false, &qp);
        super::super::repack::TEST_NEW_REPACK_OFF.store(false, Relaxed);
        super::super::repack::TEST_IQ4NL_ON.store(false, Relaxed);
        let texts: [(&str, &str); 3] = [
            ("en", "The capital of France is Paris. It is known for the Eiffel Tower, the Louvre and its many cafes. Millions of people visit the city every year to walk along the river Seine and to taste fresh bread."),
            ("pt", "Bom dia! A capital do Brasil e Brasilia, uma cidade planejada que foi inaugurada em 1960. O projeto urbanistico foi de Lucio Costa e os edificios foram desenhados por Oscar Niemeyer."),
            ("code", "def fibonacci(n):\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n\nprint([fibonacci(i) for i in range(10)])"),
        ];
        let logp = |logits: &[f32]| -> Vec<f64> {
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
            logits.iter().map(|&l| l as f64 - lse).collect()
        };
        let kl = |p: &[f64], q: &[f64]| -> f64 { p.iter().zip(q).map(|(a, b)| a.exp() * (a - b)).sum() };
        let argmax = |v: &[f64]| (0..v.len()).max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        // [off vs float, on vs float, off vs on]: (sum of KL, max KL, positions with the same best token, sum of d5, max d5)
        let mut acc = [(0f64, 0f64, 0usize, 0f64, 0f64); 3];
        let mut n = 0usize;
        for (_name, text) in texts {
            let mut ids = rm.tok.encode_plain(text);
            if let Some(b) = rm.tok.bos() {
                ids.insert(0, b);
            }
            let mut sessions = [rm.new_session(ids.len() + 16), qoff.new_session(ids.len() + 16), qon.new_session(ids.len() + 16)];
            for i in 0..ids.len() {
                rm.forward_batch(&mut sessions[0], &ids[i..i + 1], i, true);
                qoff.forward_batch(&mut sessions[1], &ids[i..i + 1], i, true);
                qon.forward_batch(&mut sessions[2], &ids[i..i + 1], i, true);
                let (lr, lo, ln) = (logp(&sessions[0].logits), logp(&sessions[1].logits), logp(&sessions[2].logits));
                for (k, (a, b)) in [(&lr, &lo), (&lr, &ln), (&lo, &ln)].into_iter().enumerate() {
                    let d = kl(a, b);
                    let mut idx: Vec<usize> = (0..a.len()).collect();
                    idx.sort_by(|&x, &y| a[y].total_cmp(&a[x]));
                    let d5 = idx.iter().take(5).map(|&t| (a[t] - b[t]).abs()).fold(0f64, f64::max);
                    acc[k].0 += d;
                    acc[k].1 = acc[k].1.max(d);
                    acc[k].2 += (argmax(a) == argmax(b)) as usize;
                    acc[k].3 += d5;
                    acc[k].4 = acc[k].4.max(d5);
                }
                n += 1;
            }
        }
        for (k, name) in ["OFF vs float", "ON  vs float", "OFF vs ON   "].into_iter().enumerate() {
            let a = acc[k];
            println!("REPACKERR {name}: n={n} kl_mean={:.6} kl_max={:.6} top1_agree={}/{n} d5_mean={:.5} d5_max={:.5}", a.0 / n as f64, a.1, a.2, a.3 / n as f64, a.4);
        }
        println!("REPACKERR ratio of mean KL to the float model, ON / OFF = {:.3}", acc[1].0 / acc[0].0);
    }

    /// How far a quantized file is from the float file of the SAME model, on THIS machine (own engine only, no third-party binary):
    /// the same token ids go through both models one position at a time (teacher forced), and at every position the whole next-token
    /// distribution of the quantized model is compared with the float one: KL(float || quantized), whether the best token is the same,
    /// and the largest |difference of logprob| among the float model's 5 best tokens. Run it on x86-64 and on ARM64 with the SAME two
    /// files: if the numbers are alike, the NEON kernels are as accurate as the AVX2 ones; if one platform is clearly worse, that kernel
    /// is the suspect (a different SUMMATION ORDER alone does not make a model worse than the quantization already does).
    /// `BURITI_TEST_REF=<float.gguf> BURITI_TEST_MODEL=<quantized.gguf> cargo test quant_error_vs_reference -- --ignored --nocapture`
    #[test]
    #[ignore]
    #[allow(unused_mut)]
    fn quant_error_vs_reference() {
        let rp = std::env::var("BURITI_TEST_REF").expect("set BURITI_TEST_REF (the float file)");
        let qp = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL (the quantized file)");
        let mut rm = Model::load(Path::new(&rp)).expect("load the float model");
        let mut qm = Model::load(Path::new(&qp)).expect("load the quantized model");
        let texts: [(&str, &str); 3] = [
            ("en", "The capital of France is Paris. It is known for the Eiffel Tower, the Louvre and its many cafes. Millions of people visit the city every year to walk along the river Seine and to taste fresh bread."),
            ("pt", "Bom dia! A capital do Brasil e Brasilia, uma cidade planejada que foi inaugurada em 1960. O projeto urbanistico foi de Lucio Costa e os edificios foram desenhados por Oscar Niemeyer."),
            ("code", "def fibonacci(n):\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n\nprint([fibonacci(i) for i in range(10)])"),
        ];
        let logp = |logits: &[f32]| -> Vec<f64> {
            let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln();
            logits.iter().map(|&l| l as f64 - lse).collect()
        };
        let (mut all_n, mut all_kl, mut all_klmax, mut all_same, mut all_d5, mut all_d5max) = (0usize, 0f64, 0f64, 0usize, 0f64, 0f64);
        for (name, text) in texts {
            let mut ids = rm.tok.encode_plain(text);
            let qids = qm.tok.encode_plain(text);
            assert_eq!(ids, qids, "the two files must tokenize alike (same model, same tokenizer)");
            if let Some(b) = rm.tok.bos() {
                ids.insert(0, b);
            }
            let mut rs = rm.new_session(ids.len() + 16);
            let mut qs = qm.new_session(ids.len() + 16);
            let (mut n, mut kl_sum, mut kl_max, mut same, mut d5_sum, mut d5_max) = (0usize, 0f64, 0f64, 0usize, 0f64, 0f64);
            for i in 0..ids.len() {
                rm.forward_batch(&mut rs, &ids[i..i + 1], i, true);
                qm.forward_batch(&mut qs, &ids[i..i + 1], i, true);
                let (lr, lq) = (logp(&rs.logits), logp(&qs.logits));
                let kl: f64 = lr.iter().zip(&lq).map(|(a, b)| a.exp() * (a - b)).sum();
                let mut idx: Vec<usize> = (0..lr.len()).collect();
                idx.sort_by(|&a, &b| lr[b].total_cmp(&lr[a]));
                let qtop = (0..lq.len()).max_by(|&a, &b| lq[a].total_cmp(&lq[b])).unwrap();
                let d5 = idx.iter().take(5).map(|&t| (lr[t] - lq[t]).abs()).fold(0f64, f64::max);
                let agree = qtop == idx[0];
                println!("QE {name} {i} kl={kl:.6} top1={} d5={d5:.5}", if agree { "same" } else { "DIFF" });
                n += 1;
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                same += agree as usize;
                d5_sum += d5;
                d5_max = d5_max.max(d5);
            }
            println!("QESUM {name} n={n} kl_mean={:.6} kl_max={kl_max:.6} top1_agree={same}/{n} d5_mean={:.5} d5_max={d5_max:.5}", kl_sum / n as f64, d5_sum / n as f64);
            all_n += n;
            all_kl += kl_sum;
            all_klmax = all_klmax.max(kl_max);
            all_same += same;
            all_d5 += d5_sum;
            all_d5max = all_d5max.max(d5_max);
        }
        println!("QEALL n={all_n} kl_mean={:.6} kl_max={all_klmax:.6} top1_agree={all_same}/{all_n} d5_mean={:.5} d5_max={all_d5max:.5}", all_kl / all_n as f64, all_d5 / all_n as f64);
    }

    /// D176: the f64 route of the RoPE sine and cosine stays within 1 ulp of the platform's f32 route over the angles a real model uses
    /// (positions 0..4096 times the 64 frequencies of a theta 500000 head), sin^2 + cos^2 stays 1, and the check has teeth (a swapped pair is refused).
    #[test]
    fn rope_sin_cos_f64_route_is_within_one_ulp_and_the_default_is_the_f32_call() {
        let ulp_apart = |a: f32, b: f32| -> u32 { (a.to_bits() as i64 - b.to_bits() as i64).unsigned_abs().min(u32::MAX as u64) as u32 };
        // true when the pair is acceptable for the angle x
        let acceptable = |f: &dyn Fn(f32) -> (f32, f32), x: f32| -> bool {
            let (s, c) = f(x);
            let (rs, rc) = x.sin_cos();
            // near a zero crossing one ulp of the f32 result is tiny: compare in absolute terms there
            let close = |a: f32, b: f32| ulp_apart(a, b) <= 1 || (a - b).abs() < 2e-7;
            close(s, rs) && close(c, rc) && ((s as f64).powi(2) + (c as f64).powi(2) - 1.0).abs() < 4e-7
        };
        let inv: Vec<f32> = (0..64).map(|j| 500000f32.powf(-(j as f32) / 64.0)).collect();
        let mut n = 0usize;
        for p in (0..4096usize).step_by(7) {
            for &f in &inv {
                let x = p as f32 * f;
                assert!(acceptable(&|v| sin_cos_via_f64(v), x), "angle {x}");
                n += 1;
            }
        }
        assert!(n > 20000);
        // teeth: a swapped sine and cosine, and a rounding to f16-like precision, must both be refused by the same check
        let swapped = |v: f32| {
            let (s, c) = sin_cos_via_f64(v);
            (c, s)
        };
        assert!((1..200).any(|p| !acceptable(&swapped, p as f32 * 0.37)), "the check must refuse a swapped pair");
        let coarse = |v: f32| {
            let (s, c) = sin_cos_via_f64(v);
            (((s * 1000.0).round() / 1000.0), ((c * 1000.0).round() / 1000.0))
        };
        assert!((1..200).any(|p| !acceptable(&coarse, p as f32 * 0.37)), "the check must refuse a coarse pair");
        // the default (no environment variable) is exactly the platform's f32 call
        if std::env::var("BURITI_ROPE_F64").is_err() {
            for p in 0..300 {
                let x = p as f32 * 0.0137;
                assert_eq!(rope_sin_cos(x), x.sin_cos());
            }
        }
    }

    /// Custo fixo de uma região paralela do rayon (acordar as threads): `cargo test forkjoin -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_forkjoin() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let mut out = vec![0f32; 896];
        pool.install(|| {
            for round in 0..3 {
                let t0 = std::time::Instant::now();
                let n = 5000;
                for _ in 0..n {
                    out.par_chunks_mut(16).enumerate().for_each(|(i, c)| c[0] = i as f32);
                }
                println!("rodada {round}: {:.1} µs por região paralela (trabalho desprezível)", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
            }
            // mesma coisa, mas com 3 regiões encadeadas por join (q/k/v)
            let (mut a, mut b, mut c) = (vec![0f32; 896], vec![0f32; 128], vec![0f32; 128]);
            let t0 = std::time::Instant::now();
            let n = 5000;
            for _ in 0..n {
                rayon::join(
                    || a.par_chunks_mut(16).enumerate().for_each(|(i, c)| c[0] = i as f32),
                    || rayon::join(
                        || b.par_chunks_mut(16).enumerate().for_each(|(i, c)| c[0] = i as f32),
                        || c.par_chunks_mut(16).enumerate().for_each(|(i, c)| c[0] = i as f32),
                    ),
                );
            }
            println!("3 regiões com join: {:.1} µs por grupo", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        });
    }
}

/// The IQ tensors of the layers that the loader would repack: (how many, bytes of the plain layout, bytes of the repacked layout).
fn iq_totals(layers: &[Layer]) -> (usize, u64, u64) {
    let (mut n, mut src, mut dst) = (0usize, 0u64, 0u64);
    for l in layers {
        let experts = l.moe.iter().flat_map(|m| m.experts.iter().flat_map(|e| [&e.gate, &e.up, &e.down]));
        for t in [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].into_iter().chain(l.muse.iter().map(|m| &m.gate)).filter(|t| t.rows > 0).chain(experts) {
            if let Some((s, d)) = super::repack_iq::sizes(t.dtype, t.rows, t.cols) {
                n += 1;
                src += s as u64;
                dst += d as u64;
            }
        }
    }
    (n, src, dst)
}

/// Decides, once per load, whether the IQ tensors of the model are repacked, and says so in the log (the extra memory included).
fn iq_repack_decision(layers: &[Layer], g: &Gguf) -> bool {
    let (n, src, dst) = iq_totals(layers);
    if n == 0 {
        return false;
    }
    if !super::repack_iq::can_run() {
        return false;
    }
    let extra = super::repack_iq::extra_bytes(src, dst, g.mmap.is_map());
    let (free, total) = super::repack_iq::ram_now();
    let model = g.mmap.len() as u64;
    let ok = super::repack_iq::rule_allows(free, total, model, extra);
    let mb = |b: u64| b as f64 / 1_048_576.0;
    if ok {
        eprintln!("[native] IQ repack: {n} tensors, {:.1} MB -> {:.1} MB (+{:.1} MB of memory); free {:.0} MB, model {:.0} MB, margin {:.0} MB", mb(src), mb(dst), mb(extra), mb(free), mb(model), mb(super::repack_iq::margin_bytes(total)));
    } else {
        eprintln!("[native] IQ repack skipped (plain layout, no extra memory): it needs {:.0} MB free for the model, +{:.1} MB and the margin of {:.0} MB, {:.0} MB are free", mb(model), mb(extra), mb(super::repack_iq::margin_bytes(total)), mb(free));
    }
    ok
}

/// `out = W · xs` for `n` vectors over the mapped weights `mm` (the body of `Model::matmat`, free so that the encoder models can use it).
pub(crate) fn matmat_mm(mm: &[u8], t: &Tensor, xs: &[f32], n: usize, rows_out: usize, out: &mut [f32]) {
    matmat_mm_tiled(mm, t, xs, n, rows_out, out, None)
}

/// `matmat_mm` with the tile shapes given (`Some`, the tests of `mmblock_tests.rs`) or chosen (`None`: the old shapes, or the cache-sized ones of `mmblock`).
/// The result is bit for bit the same for every shape: a tile only changes which task computes an output and in which order the outputs are made.
pub(crate) fn matmat_mm_tiled(mm: &[u8], t: &Tensor, xs: &[f32], n: usize, rows_out: usize, out: &mut [f32], force: Option<mmblock::Tiling>) {
    matmat_mm_lib(mm, t, xs, n, rows_out, out, force, None)
}

/// `matmat_mm_tiled` with the choice of a loaded model about Apple's library (`lib`, see `macauto::Slot::library_for`): `None` = the
/// process decides (`BURITI_ACCELERATE`), `Some(false)` = the kernels of the engine, `Some(true)` = the library.
#[allow(clippy::too_many_arguments)]
pub(crate) fn matmat_mm_lib(mm: &[u8], t: &Tensor, xs: &[f32], n: usize, rows_out: usize, out: &mut [f32], force: Option<mmblock::Tiling>, lib: Option<bool>) {
    // importance-matrix hook (src/imatrix/collect.rs): one relaxed load when no collector is installed; never changes xs outside a planted test
    let pert = crate::imatrix::collect::hook(mm, t.off, t.cols, xs, n);
    let xs = pert.as_deref().unwrap_or(xs);
    let xr;
    let xs = if matches!(t.dtype, Dtype::BF16) && super::quant::bf16_act() {
        xr = super::quant::round_bf16(xs);
        &xr[..]
    } else {
        xs
    };
    let cols = t.cols;
    debug_assert_eq!(xs.len(), n * cols);
    debug_assert_eq!(out.len(), n * rows_out);
    debug_assert!(rows_out <= t.rows);
    let t0 = std::time::Instant::now();
    if force.is_none() && blas::use_for_way(rows_out, cols, n, lib) {
        blas::matmat(t.dtype, &|r| t.row(mm, r), rows_out, cols, xs, n, out);
        let di = t.dtype as usize;
        MV_NS[di].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        MV_BYTES[di].fetch_add((rows_out * t.row_bytes) as u64, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    let acts: Vec<Option<Act>> = (0..n).into_par_iter().map(|i| Act::new(t.dtype, &xs[i * cols..(i + 1) * cols])).collect();
    PH_NS[4].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let quantized = acts.iter().all(Option::is_some);
    // Tile shapes (P23): the old ones (~8 KB of weights per task, all the tokens at once) unless `mmblock` sizes them to the cache.
    let wide = super::quant_ik_wide::width(t.dtype);
    let tiling = match force {
        Some(f) => f,
        None => {
            let (mm_bytes, mm_rows) = matmat_blocking();
            let old = mmblock::old_tiling(mm_bytes, mm_rows, t.row_bytes);
            let act_bytes = acts.first().and_then(|a| a.as_ref()).map_or(cols, |a| a.q.len() + 4 * a.d.len() + 2 * a.bsums.len() + 4 * a.bp.len());
            mmblock::choose(old, &mmblock::Params { rows_out, row_bytes: t.row_bytes, act_bytes, n, threads: rayon::current_num_threads(), tok_unit: if wide > 8 { wide } else { 8 } })
        }
    };
    if let Some(rp) = &t.rep {
        assert!(quantized && rows_out == t.rows, "a repacked tensor needs an int8 activation and all the rows");
        // Tarefas por conjunto de grupos de 8 linhas (~8 KB de pesos por tarefa, como no caminho antigo),
        // lote de 8, 4 e 1 ativações: o mesmo resultado, bit a bit, para cada ativação em qualquer variante.
        // With cache blocking the task owns more groups and walks the tokens in blocks (outer), the groups of the task inside a block.
        let gpt = tiling.groups_per_task.max(1);
        let tb = if tiling.tok_block == 0 { n.max(1) } else { tiling.tok_block };
        let ngroups = rows_out / 8;
        let optr = SyncPtr(out.as_mut_ptr());
        (0..ngroups.div_ceil(gpt)).into_par_iter().for_each(|ci| {
            let a = |i: usize| acts[i].as_ref().unwrap();
            let g_end = if mmblock::plant() == 3 && gpt > 1 && ci * gpt + gpt >= ngroups { ngroups.saturating_sub(1) } else { (ci * gpt + gpt).min(ngroups) };
            let mut base = 0;
            while base < n {
                let mut end = (base + tb).min(n);
                if mmblock::plant() == 2 && end == n && base > 0 {
                    end -= 1; // planted: the last token block loses a token
                }
                for g in ci * gpt..g_end {
                    // SAFETY: `out` tem n·rows_out elementos, exclusivo desta chamada; cada tarefa só escreve
                    // nas colunas 8g..8g+8 dos seus grupos (disjuntos entre tarefas).
                    let put = |tok: usize, r: &[f32; 8]| {
                        let tok = if mmblock::plant() == 6 && base > 0 && tok + 1 < end && tok % 2 == 0 { tok + 1 } else { tok }; // planted: two tokens swapped
                        unsafe { std::ptr::copy_nonoverlapping(r.as_ptr(), optr.ptr().add(tok * rows_out + g * 8), 8) }
                    };
                    let mut i = base;
                    // IQ layout: each block is decoded once for 32 tokens (the same bits as four passes of 8)
                    if rp.is_iq() && wide > 8 {
                        while i + 32 <= end {
                            let mut r = [[0f32; 8]; 32];
                            rp.gemm_wide(g, std::array::from_fn(|k| a(i + k)), &mut r);
                            for k in 0..32 {
                                put(i + k, &r[k]);
                            }
                            i += 32;
                        }
                    }
                    while i + 8 <= end {
                        let mut r = [[0f32; 8]; 8];
                        rp.gemm::<8>(g, std::array::from_fn(|k| a(i + k)), &mut r);
                        for k in 0..8 {
                            put(i + k, &r[k]);
                        }
                        i += 8;
                    }
                    while i + 4 <= end {
                        let mut r = [[0f32; 8]; 4];
                        rp.gemm::<4>(g, std::array::from_fn(|k| a(i + k)), &mut r);
                        for k in 0..4 {
                            put(i + k, &r[k]);
                        }
                        i += 4;
                    }
                    while i < end {
                        let mut r = [[0f32; 8]; 1];
                        rp.gemm::<1>(g, [a(i)], &mut r);
                        put(i, &r[0]);
                        i += 1;
                    }
                }
                base = end.max(base + 1);
            }
        });
        let di = t.dtype as usize;
        MV_NS[di].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        MV_BYTES[di].fetch_add(rp.size_bytes() as u64, std::sync::atomic::Ordering::Relaxed);
        return;
    }
    // Blocagem para o cache L1: um punhado de linhas de pesos (~8 KB) fica quente enquanto
    // percorremos os tokens de 8 em 8; as ativações do grupo (8 × cols bytes) também cabem.
    // (P23: `rpc` and the token blocks come from `tiling`; with the blocking off they are the old values.)
    let rpc = tiling.rows_per_task.max(1);
    let tb = if tiling.tok_block == 0 { n.max(1) } else { tiling.tok_block };
    let ntasks = rows_out.div_ceil(rpc);
    // Cada tarefa é dona de um conjunto de LINHAS (de pesos) e escreve direto no destino na ordem
    // [token][linha]: sem buffer intermediário nem transposição.
    let optr = SyncPtr(out.as_mut_ptr());
    (0..ntasks).into_par_iter().for_each(|ci| {
        let r0 = ci * rpc;
        let mut nr = rpc.min(rows_out - r0);
        if mmblock::plant() == 1 && rpc > 1 && r0 + nr == rows_out && nr > 1 {
            nr -= 1; // planted: the last tile of rows loses a row
        }
        let row_of = |j: usize| t.row(mm, r0 + j);
        // SAFETY: `out` tem n·rows_out elementos e é exclusivo desta chamada; esta tarefa só
        // escreve nas colunas r0..r0+nr de cada token, e as tarefas têm intervalos de linhas disjuntos.
        let put = |tok: usize, j: usize, v: f32| unsafe { *optr.ptr().add(tok * rows_out + r0 + j) = v };
        if !quantized {
            for j in 0..nr {
                for i in 0..n {
                    put(i, j, dot_row(t.dtype, row_of(j), &xs[i * cols..(i + 1) * cols]));
                }
            }
            return;
        }
        let a = |i: usize| acts[i].as_ref().unwrap();
        // token blocks (P23): one block is the whole call unless `mmblock` sized it to the cache; the weight tile of the task stays in the L2 between blocks
        let mut base = 0;
        while base < n {
            let mut end = (base + tb).min(n);
            if mmblock::plant() == 2 && end == n && base > 0 {
                end -= 1; // planted: the last token block loses a token
            }
            let mut i = base;
            // IQ formats on AVX2 (A32): each weight block is decoded once for 16 tokens instead of 8; bit-identical to the passes of 8 below
            if wide > 8 {
                let mut gv: Vec<&Act> = Vec::with_capacity(wide);
                while i + wide <= end {
                    gv.clear();
                    gv.extend((i..i + wide).map(|k| a(k)));
                    super::quant_ik_wide::pass(t.dtype, &gv, nr, &row_of, |k, j, v| put(i + k, j, v));
                    i += wide;
                }
            }
            while i + 8 <= end {
                // 8 tokens por passada (formatos K: os pesos são desempacotados uma vez para os 8)
                let g = [a(i), a(i + 1), a(i + 2), a(i + 3), a(i + 4), a(i + 5), a(i + 6), a(i + 7)];
                for j in 0..nr {
                    let r = dot_row_q_x8(t.dtype, row_of(j), g);
                    for k in 0..8 {
                        put(i + k, j, r[k]);
                    }
                }
                i += 8;
            }
            while i + 4 <= end {
                // 4 tokens por passada: os pesos são desempacotados uma vez só
                let g = [a(i), a(i + 1), a(i + 2), a(i + 3)];
                for j in 0..nr {
                    let r = dot_row_q_x4(t.dtype, row_of(j), g);
                    for k in 0..4 {
                        put(i + k, j, r[k]);
                    }
                }
                i += 4;
            }
            while i < end {
                for j in 0..nr {
                    put(i, j, dot_row_q(t.dtype, row_of(j), a(i)));
                }
                i += 1;
            }
            base = end.max(base + 1);
        }
    });
    let di = t.dtype as usize;
    MV_NS[di].fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    MV_BYTES[di].fetch_add((t.rows * t.row_bytes) as u64, std::sync::atomic::Ordering::Relaxed);
}

/// (bytes de pesos por tarefa, máximo de linhas por tarefa) do `matmat`. Padrão 8192 e 16; `BURITI_MM_BYTES` e
/// `BURITI_MM_ROWS` existem só para experimentos de desempenho (não mudam o resultado numérico).
fn matmat_blocking() -> (usize, usize) {
    static V: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        let get = |k: &str, d: usize| std::env::var(k).ok().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n >= 1).unwrap_or(d);
        (get("BURITI_MM_BYTES", 8192), get("BURITI_MM_ROWS", 16))
    })
}

// ------------------------------------------------------------------ read-only view for the GPU loader (task G8)

/// A weight matrix as the GPU loader sees it: the format, the shape and the bytes in the GGUF layout, straight from the mapped file.
pub(crate) struct TensorView<'a> {
    pub dtype: Dtype,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    /// Offset of the first row in the file: two views with the same offset share the same weights (tied embedding and output).
    pub off: usize,
    pub bytes: &'a [u8],
}

pub(crate) struct LayerView<'a> {
    pub attn_norm: &'a [f32],
    pub wq: TensorView<'a>,
    pub bq: &'a [f32],
    pub wk: TensorView<'a>,
    pub bk: &'a [f32],
    pub wv: TensorView<'a>,
    pub bv: &'a [f32],
    pub wo: TensorView<'a>,
    pub ffn_norm: &'a [f32],
    pub w_gate: TensorView<'a>,
    pub w_up: TensorView<'a>,
    pub w_down: TensorView<'a>,
    /// per-head RMS norms on Q and K (Qwen3, Gemma 3), post-attention and post-FFN norms (Gemma 3): empty = absent
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub post_attn_norm: &'a [f32],
    pub post_ffn_norm: &'a [f32],
    pub swa: bool,
    pub local: bool,
    /// StarCoder2: LayerNorm biases, the output and FFN biases (empty = absent)
    pub attn_norm_b: &'a [f32],
    pub ffn_norm_b: &'a [f32],
    pub bo: &'a [f32],
    pub b_up: &'a [f32],
    pub b_down: &'a [f32],
    /// mixture-of-experts layer (`w_gate`/`w_up`/`w_down` are then empty views): the router and the experts of the layer
    pub moe: Option<MoeView<'a>>,
}

/// The router and the expert tensors of one MoE layer for the GPU loader: the expert matrices are the 3D tensors of the file seen as
/// one matrix of `n_expert * rows` rows (expert `e` owns rows `e * rows ..`), straight from the mapped file.
pub(crate) struct MoeView<'a> {
    /// `n_expert` rows of `n_embd` floats
    pub router: &'a [f32],
    pub gate: TensorView<'a>,
    pub up: TensorView<'a>,
    pub down: TensorView<'a>,
}

pub(crate) struct GpuView<'a> {
    pub cfg: &'a Config,
    pub layers: Vec<LayerView<'a>>,
    pub embd: TensorView<'a>,
    pub output: TensorView<'a>,
    pub out_norm: &'a [f32],
    /// StarCoder2: the output LayerNorm bias (empty = RMSNorm model)
    pub out_norm_b: &'a [f32],
    /// StarCoder2: the FFN has no gate (plain GELU MLP); `w_gate` then repeats `w_up` and must not be uploaded
    pub plain_mlp: bool,
}

impl Moe {
    /// The experts of a layer as three matrices (all experts stacked). The loader slices each 3D tensor of the file into contiguous
    /// per-expert tensors; this puts the slices back together and checks that they really are contiguous.
    fn view<'a>(&'a self, mm: &'a [u8]) -> Result<MoeView<'a>, String> {
        let stack = |pick: fn(&Expert) -> &Tensor, what: &str| -> Result<TensorView<'a>, String> {
            let t0 = pick(&self.experts[0]);
            for (e, x) in self.experts.iter().enumerate() {
                let t = pick(x);
                if t.dtype != t0.dtype || t.rows != t0.rows || t.cols != t0.cols || t.off != t0.off + e * t0.rows * t0.row_bytes {
                    return Err(format!("the {what} experts are not one contiguous tensor"));
                }
            }
            let rows = t0.rows * self.experts.len();
            Ok(TensorView { dtype: t0.dtype, rows, cols: t0.cols, row_bytes: t0.row_bytes, off: t0.off, bytes: &mm[t0.off..t0.off + rows * t0.row_bytes] })
        };
        Ok(MoeView { router: &self.gate_inp, gate: stack(|x| &x.gate, "gate")?, up: stack(|x| &x.up, "up")?, down: stack(|x| &x.down, "down")? })
    }
}

impl Tensor {
    fn view<'a>(&self, mm: &'a [u8]) -> TensorView<'a> {
        TensorView { dtype: self.dtype, rows: self.rows, cols: self.cols, row_bytes: self.row_bytes, off: self.off, bytes: &mm[self.off..self.off + self.rows * self.row_bytes] }
    }
}

impl Model {
    /// The weights and norms for the GPU path. StarCoder2 (its own forward) is not covered yet (task G11).
    pub(crate) fn gpu_view(&self) -> Result<GpuView<'_>, String> {
        if hrm::runs(self) {
            return Err("HRM-Text (DFM Mimir) models run on the CPU only".into());
        }
        // first: Muse Glimmer also has layers without RoPE, which the next check would report as SmolLM3
        if self.layers.iter().any(|l| l.muse.is_some()) {
            return Err("Muse Glimmer models run on the CPU only".into());
        }
        // Maple preview: full layers without rotation and a clamped SwiGLU in the experts, neither of which the GPU pass computes
        if self.gguf.meta.get("general.architecture").and_then(Value::as_str) == Some(maple::ARCH) {
            return Err("Maple models run on the CPU only".into());
        }
        if self.layers.iter().any(|l| l.nope) {
            return Err("SmolLM3 (layers without RoPE) runs on the CPU only".into());
        }
        if self.layers.iter().any(|l| l.norm_after_rope) {
            return Err("Hunyuan (Hy-MT3) models run on the CPU only".into());
        }
        // K2-Horizon: the norms are taken over groups, which the GPU pass does not compute
        if self.layers.iter().any(|l| l.norm_groups > 1) {
            return Err("K2-Horizon models (group RMS norm) run on the CPU only".into());
        }
        // the GPU pass has one rotation magnitude for both kinds of layer
        if self.gguf.meta.get("general.architecture").and_then(Value::as_str) == Some(mellum::ARCH) {
            return Err("Mellum models run on the CPU only".into());
        }
        if self.gguf.meta.get("general.architecture").and_then(Value::as_str) == Some(aion::ARCH) {
            return Err("Aion models run on the CPU only".into());
        }
        // Spark-X2.5 (a76): the gate of the heads, the exact GELU and the two rotary plans do not exist in the shaders
        if self.layers.iter().any(|l| l.spark.is_some()) {
            return Err("Spark-X2.5 models run on the CPU only".into());
        }
        if self.loop_plan().1 > 1 {
            return Err("Nanbeige (looped layers) runs on the CPU only".into());
        }
        if self.q35.is_some() {
            return Err("Qwen3.5 (recurrent state) runs on the CPU only".into());
        }
        if self.q4x.is_some() {
            return Err("Qwen3.8-Flash-Next runs on the CPU only".into());
        }
        // gpt-oss (biases, sinks, YaRN, its own forward) stays on the CPU; the other MoE models run on the GPU (mB)
        if self.cfg.n_expert > 0 && self.oss.is_some() {
            return Err(crate::errcode::coded("err_gpu_oss", &[], "gpt-oss models run on the CPU only"));
        }
        if self.glm.is_some() {
            return Err("glm-dsa (MLA) runs on the CPU only".into());
        }
        if self.ds2.is_some() {
            return Err("DeepSeek-V2 models (MLA attention) run on the CPU only".into());
        }
        if let Some(l) = &self.lag {
            return Err(format!("{} models run on the CPU only", l.family()));
        }
        if self.bl3.is_some() {
            return Err("Ling (bailingmoe3) models run on the CPU only".into());
        }
        if self.ink.is_some() {
            return Err("Inkling 2 models run on the CPU only".into());
        }
        if self.ds41.is_some() {
            return Err("DeepSeek-V4.1 models run on the CPU only".into());
        }
        if self.nh.is_some() {
            return Err("Nemotron-H (Mamba-2 state) models run on the CPU only".into());
        }
        if self.nc.is_some() {
            return Err("Mistral 5 Nano (gated delta products) runs on the CPU only".into());
        }
        if self.qk.is_some() {
            return Err("Quark models run on the CPU only".into());
        }
        if self.g4.is_some() {
            return Err("Gemma 4 models run on the CPU only".into());
        }
        // Qwen3-VL (3D positions, DeepStack) does not exist in the shaders
        if self.mrope.is_some() {
            return Err(crate::errcode::coded("err_gpu_vl", &[], "Qwen3-VL models run on the CPU only"));
        }
        // Gemma 3 27B (attention scale 1/sqrt(n_embd / n_head)): the dense GPU shaders always use 1/sqrt(head_dim)
        if self.cfg.gelu && self.cfg.att_scale > 0.0 && self.g4.is_none() {
            return Err("Gemma 3 models with their own attention scale (27B) run on the CPU only".into());
        }
        // dense Granite (attention and residual scales): the shaders apply them only through the MoE runtime (`gpu::moe`), which a dense model does not
        // have, so the GPU would compute something else without saying so (found by reading in a68; `a68_gpu_view_refuses_dense_granite`)
        if self.cfg.n_expert == 0 && (self.cfg.att_scale > 0.0 || self.cfg.residual_scale != 1.0) && !gpu_split::plant(11) {
            return Err("Granite models without experts run on the CPU only".into());
        }
        // a74: Granite Code (biases on the attention output and the feed-forward matrices of a `llama` file): the dense shaders have no such terms
        if self.layers.iter().any(|l| l.xb.is_some()) {
            return Err("models with output and feed-forward biases (Granite Code) run on the CPU only".into());
        }
        // Gemma 2 (soft capping) não existe nos shaders: recusa em vez de calcular errado
        if self.cfg.att_softcap != 0.0 || self.cfg.final_softcap != 0.0 {
            return Err(crate::errcode::coded("err_gpu_gemma2", &[], "Gemma 2 models run on the CPU only"));
        }
        let mm = &self.gguf.mmap[..];
        if let Some(sc) = &self.sc2 {
            let layers = sc
                .layers
                .iter()
                .map(|l| LayerView {
                    attn_norm: &l.attn_norm,
                    wq: l.wq.view(mm),
                    bq: &l.bq,
                    wk: l.wk.view(mm),
                    bk: &l.bk,
                    wv: l.wv.view(mm),
                    bv: &l.bv,
                    wo: l.wo.view(mm),
                    ffn_norm: &l.ffn_norm,
                    w_gate: l.w_up.view(mm),
                    w_up: l.w_up.view(mm),
                    w_down: l.w_down.view(mm),
                    q_norm: &[],
                    k_norm: &[],
                    post_attn_norm: &[],
                    post_ffn_norm: &[],
                    swa: false,
                    local: false,
                    attn_norm_b: &l.attn_norm_b,
                    ffn_norm_b: &l.ffn_norm_b,
                    bo: &l.bo,
                    b_up: &l.b_up,
                    b_down: &l.b_down,
                    moe: None,
                })
                .collect();
            return Ok(GpuView { cfg: &self.cfg, layers, embd: self.embd.view(mm), output: self.output.view(mm), out_norm: &self.out_norm, out_norm_b: &sc.out_norm_b, plain_mlp: true });
        }
        let moes: Vec<Option<MoeView>> = self.layers.iter().map(|l| l.moe.as_ref().map(|m| m.view(mm)).transpose()).collect::<Result<_, _>>()?;
        let layers = self
            .layers
            .iter()
            .zip(moes)
            .map(|(l, moe)| LayerView {
                attn_norm: &l.attn_norm,
                wq: l.wq.view(mm),
                bq: &l.bq,
                wk: l.wk.view(mm),
                bk: &l.bk,
                wv: l.wv.view(mm),
                bv: &l.bv,
                wo: l.wo.view(mm),
                ffn_norm: &l.ffn_norm,
                w_gate: l.w_gate.view(mm),
                w_up: l.w_up.view(mm),
                w_down: l.w_down.view(mm),
                q_norm: &l.q_norm,
                k_norm: &l.k_norm,
                post_attn_norm: &l.post_attn_norm,
                post_ffn_norm: &l.post_ffn_norm,
                swa: l.swa,
                local: l.local,
                attn_norm_b: &[],
                ffn_norm_b: &[],
                bo: &[],
                b_up: &[],
                b_down: &[],
                moe,
            })
            .collect();
        Ok(GpuView { cfg: &self.cfg, layers, embd: self.embd.view(mm), output: self.output.view(mm), out_norm: &self.out_norm, out_norm_b: &[], plain_mlp: false })
    }

    /// The RoPE frequencies the forward pass uses for a session of `ctx` positions (the longrope long set above the original context).
    pub(crate) fn rope_freqs(&self, ctx: usize, local: bool) -> &[f32] {
        if local {
            &self.inv_freq_local
        } else {
            self.inv_global(ctx)
        }
    }
}

/// Container tests of the MLX/HF project (task T1): the in-memory `Backing::Owned` behaves like the mapped file for every
/// reader of `Gguf`, a damaged buffer is an error and never a panic, and a folder path never panics the loader.
#[cfg(test)]
mod owned_backing_tests {
    use super::golden_tests::{write_model, Gt};
    use super::lora_tests::base_weights;
    use super::new_arch_tests::tmp_path;
    use super::*;
    use crate::native::quant::dequant_row;

    const TYPES: [(Gt, &str, bool); 5] = [(Gt::F32, "llama", false), (Gt::BF16, "qwen2", false), (Gt::Q8_0, "qwen2", true), (Gt::Q4_1, "llama", true), (Gt::Q5_0, "llama", false)];

    fn mapped_and_owned(ty: Gt, arch: &str, qe: bool) -> (Gguf, Gguf) {
        let path = tmp_path("owned-container");
        write_model(&base_weights(arch, 7), ty, qe, arch, &path);
        let g = Gguf::open(&path).unwrap();
        let owned = Gguf::from_parts(g.meta.clone(), g.tensors.clone(), std::fs::read(&path).unwrap());
        (g, owned)
    }

    #[test]
    fn every_tensor_reads_the_same_from_a_mapped_file_and_from_memory() {
        for (ty, arch, qe) in TYPES {
            let (g, o) = mapped_and_owned(ty, arch, qe);
            assert!(g.mmap.is_map() && !o.mmap.is_map());
            assert_eq!(g.mmap.len(), o.mmap.len());
            assert!(g.mmap[..] == o.mmap[..], "{ty:?}: the bytes differ");
            let mut keys: Vec<_> = g.meta.keys().collect();
            keys.sort();
            let mut okeys: Vec<_> = o.meta.keys().collect();
            okeys.sort();
            assert_eq!(keys, okeys);
            for k in keys {
                assert_eq!(format!("{:?}", g.meta[k]), format!("{:?}", o.meta[k]), "meta {k}");
            }
            let mut n_rows = 0;
            for (name, info) in &g.tensors {
                let dt = Gguf::dtype_of(info).unwrap_or_else(|| panic!("{name}: dtype"));
                let (be, bb) = dt.block();
                let cols = info.dims[0];
                let rows: usize = info.dims[1..].iter().product();
                let rb = cols / be * bb;
                for r in 0..rows {
                    let (mut a, mut b) = (vec![0f32; cols], vec![0f32; cols]);
                    dequant_row(dt, &g.mmap[info.offset + r * rb..info.offset + (r + 1) * rb], &mut a);
                    dequant_row(dt, &o.mmap[info.offset + r * rb..info.offset + (r + 1) * rb], &mut b);
                    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "{ty:?} {name} row {r}");
                    n_rows += 1;
                }
            }
            assert!(n_rows > 20, "the test read nothing");
        }
    }

    #[test]
    fn a_truncated_in_memory_gguf_is_an_error_not_a_panic() {
        let (_g, o) = mapped_and_owned(Gt::Q8_0, "llama", false);
        let full = o.mmap.len();
        let last_end = o.tensors.values().map(|t| t.offset).max().unwrap();
        let mut refused = 0;
        // cut the buffer at points inside and at the end of the tensor data, with the tables untouched
        for cut in [full - 1, full - 7, full - 100, (full + last_end) / 2, last_end + 1, last_end, last_end / 2, 4096.min(full - 1), 0] {
            let data = o.mmap[..cut].to_vec();
            let t = Gguf::from_parts(o.meta.clone(), o.tensors.clone(), data);
            match Model::from_gguf(t, true) {
                Err(e) => {
                    refused += 1;
                    assert!(!e.is_empty());
                }
                Ok(_) => panic!("a model with its last tensor cut at {cut} of {full} bytes was accepted"),
            }
        }
        assert_eq!(refused, 9);
    }

    #[test]
    fn a_folder_path_never_panics_the_loader() {
        // an empty folder, a folder with garbage safetensors, a missing path: errors (the folder reader is T3's; until it
        // exists the error is `err_not_implemented`, afterwards `err_mlx_*` / `err_st_*`)
        let d = crate::hfmodel::testkit::tmp_dir("model-dir");
        let code = |r: Result<Model, String>| crate::errcode::code_of(&r.err().expect("must fail")).unwrap_or_default();
        assert!(code(Model::load_with(&d.path, false)).starts_with("err_"));
        std::fs::write(d.path.join("config.json"), b"{}").unwrap();
        std::fs::write(d.path.join("model.safetensors"), [0xffu8; 40]).unwrap();
        assert!(code(Model::load_with(&d.path, true)).starts_with("err_"));
        assert!(Model::load_with(&d.path.join("missing"), false).is_err());
    }
}

// ---------------------------------------------------------------- speculative decoding support (D-draft: prompt lookup)

impl Model {
    /// Can the generation loop verify a draft of several tokens in ONE batched pass and take the rest back? By cutting `s.tokens` (the plain
    /// transformer path, gpt-oss, DeepSeek-V2 with its own head) or by `spec_rewind` too (the Qwen3.5 family and Liquid LFM, A68). StarCoder2 stays out:
    /// its batch pass gave other tokens than the token-by-token one on a real file in CI (D200) and nobody found out why.
    pub(crate) fn spec_supported(&self) -> bool {
        if self.q35.is_some() {
            return qwen35::mtp::state_spec_enabled();
        }
        self.oss.is_some() || self.cut_supported()
    }

    /// Can the state of a session go back to ANY earlier position by cutting `s.tokens`? What a draft MODEL needs (`draft.rs`: it follows the chat model
    /// over many passes, `spec_rewind` only goes back over the last one).
    pub(crate) fn cut_supported(&self) -> bool {
        self.sc2.is_none() && self.q35.is_none() && self.q4x.is_none() && self.oss.is_none() && (self.ds2.is_none() || self.ds_mtp_on()) && self.lag.is_none() && self.glm.is_none() && self.bl3.is_none() && self.ink.is_none() && self.g4.is_none() && self.qk.is_none() && self.ds41.is_none() && self.nh.is_none() && self.nc.is_none()
    }

    /// The logits that follow one row of the normalized hidden states `forward_hidden` returns (the `result_norm` row of a
    /// batch token). The same three steps the last-token logits of `forward_batch_core` and of `forward` do (output matrix
    /// by ONE activation, then the scale/softcap), so the numbers are bit-identical to the token-by-token path.
    pub(crate) fn logits_from_hidden(&self, s: &mut Session, row: &[f32]) {
        s.xn.copy_from_slice(row);
        // a75: a model with ROTATED weights (Ternary Bonsai 2, `hadamard.rs`) needs the transform of the input of its output matrix here
        // too, as the last-token logits of its own forward pass do. Without it every token taken from a verified draft (speculative
        // decoding) came from a nearly flat distribution: a stray token in the middle of a sentence, which llama.cpp does not write.
        // For every other model this is the plain product, the same bits as before.
        self.output_logits(s);
        self.scale_logits(&mut s.logits);
    }
}
