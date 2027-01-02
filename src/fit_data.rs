//! Attention-cache layout of the catalog models that may not be downloaded yet (D132). The memory check (`fit.rs`) reads the layout from
//! the GGUF header once a file is installed; this table is only for the models still on the server. Each row says where it comes from.
//! Rows marked `header` were read with the Gguf reader from the files in the test folder (data only); rows marked `config` come from the
//! public `config.json` of the model's repository, read on 2026-12-02. A catalog entry without a row has an unknown layout and the check
//! answers "unknown" for it until the file is downloaded (nothing is guessed).

use crate::fit::Arch;

pub struct Row {
    pub id: &'static str,
    /// GGUF architecture name
    pub arch: &'static str,
    pub layers: u32,
    pub kv_heads: u32,
    pub head_dim: u32,
    /// layers that use a sliding window (Gemma 2 and 3, gpt-oss)
    pub local_layers: u32,
    pub window: u32,
    pub ctx_train: u32,
    pub moe: bool,
    /// hybrid models (Qwen3.5): layers that keep a KV cache (0 = all) and the recurrent state bytes of one sequence
    pub kv_layers: u32,
    pub state_bytes: u64,
    /// encoder-only models of the own engine: f32 elements of the working buffers per input token (no KV cache); 0 = a decoder
    pub act_per_token: u64,
    /// Gemma 4 (D248): K+V elements per token of the layers that keep a cache, for the sliding and for the global ones (the two kinds have different head
    /// dimensions and the layers that share another layer's cache are left out, so the usual one-dimension arithmetic does not fit); 0 = not used
    pub kv_full_el: u64,
    pub kv_local_el: u64,
    /// `header` or `config`
    pub src: &'static str,
}

const fn r(id: &'static str, arch: &'static str, layers: u32, kv_heads: u32, head_dim: u32, ctx_train: u32, src: &'static str) -> Row {
    Row { id, arch, layers, kv_heads, head_dim, local_layers: 0, window: 0, ctx_train, moe: false, kv_layers: 0, state_bytes: 0, act_per_token: 0, kv_full_el: 0, kv_local_el: 0, src }
}
const fn gemma4(row: Row, kv_full_el: u64, kv_local_el: u64, window: u32) -> Row {
    Row { kv_full_el, kv_local_el, window, ..row }
}
const fn swa(row: Row, local_layers: u32, window: u32) -> Row {
    Row { local_layers, window, ..row }
}
const fn hybrid(row: Row, kv_layers: u32, state_bytes: u64) -> Row {
    Row { kv_layers, state_bytes, ..row }
}
/// LFM3-1.7B (A24, header numbers): the 11 attention layers (4 kv heads of 128) are 6 global and 5 sliding (window 256, kept as a buffer of window + chunk rows by the
/// own engine); the 13 convolution layers keep 638,976 bytes of state. K+V elements per token: global 6 x 4 x 256, sliding 5 x 4 x 256.
const fn lfm3_ring(row: Row) -> Row {
    Row { kv_layers: 11, state_bytes: 638_976, ..gemma4(row, 6 * 4 * 256, 5 * 4 * 256, 256) }
}
const fn encoder(row: Row, act_per_token: u64) -> Row {
    Row { act_per_token, ..row }
}
const fn moe(row: Row) -> Row {
    Row { moe: true, ..row }
}

pub const ROWS: &[Row] = &[
    // a64: MADLAD-400 (t5): the decoder self-attention cache; read from the header of the Q4_K_M file (512 = the context the file states)
    r("madlad400-3b-mt", "t5", 32, 16, 128, 512, "header"),
    // D240: rows of the models added in this round (mi1, gl1, la1); the MLA rows use the compressed cache of the own engine
    r("ministral-3-3b", "mistral3", 26, 8, 128, 262144, "config"),
    r("ministral-3-8b", "mistral3", 34, 8, 128, 262144, "config"),
    r("ministral-3-14b", "mistral3", 40, 8, 128, 262144, "config"),
    moe(r("deepseek-v2-lite-chat", "deepseek2", 27, 1, 288, 163840, "header")),
    moe(r("deepseek-coder-v2-lite", "deepseek2", 27, 1, 288, 163840, "header")),
    // DeepSeek-V4.1-Flash (header of the unsloth IQ1_S file, 2026-12-19): 2560 f16 units of compressed rows per token, 40 window rings of 128 rows of 512 f32
    moe(hybrid(gemma4(r("deepseek-v4.1-flash-iq1s", "deepseek41", 40, 1, 512, 1048576, "header"), 2560, 0, 0), 0, 10_485_760)),
    moe(r("laguna-xs-2.1", "laguna", 40, 8, 128, 262144, "header")),
    moe(r("laguna-xs-2.1-iq1s", "laguna", 40, 8, 128, 262144, "header")),
    // D239: the large models of 2026-12-12 (read from the GGUF headers by agent ms1)
    hybrid(r("qwen3.8-27b", "qwen35", 64, 4, 256, 262144, "config"), 16, 156_893_184),
    hybrid(r("qwen3.8-27b-q2", "qwen35", 64, 4, 256, 262144, "config"), 16, 156_893_184),
    r("devstral-small-2-24b", "mistral3", 40, 8, 128, 393216, "header"),
    r("devstral-small-2-24b-q3", "mistral3", 40, 8, 128, 393216, "header"),
    hybrid(moe(r("qwen3-coder-next", "qwen3next", 48, 2, 256, 262144, "header")), 12, 79_036_416),
    hybrid(moe(r("qwen3-coder-next-iq1s", "qwen3next", 48, 2, 256, 262144, "header")), 12, 79_036_416),
    hybrid(moe(r("qwen4-35b-a3b", "qwen4exp", 40, 2, 256, 1048576, "header")), 10, 65_863_680),
    hybrid(moe(r("qwen4-35b-a3b-iq2", "qwen4exp", 40, 2, 256, 1048576, "header")), 10, 65_863_680),
    hybrid(moe(r("qwen4-35b-a3b-iq1s", "qwen4exp", 40, 2, 256, 1048576, "header")), 10, 65_863_680),
    // read from the GGUF headers (the files of the test folder; the Q4_0 / Q8_0 files have the same layout as the catalog's Q4_K_M)
    r("qwen2.5-0.5b", "qwen2", 24, 2, 64, 32768, "header"),
    r("qwen2.5-1.5b", "qwen2", 28, 2, 128, 32768, "header"),
    r("qwen2.5-coder-0.5b", "qwen2", 24, 2, 64, 32768, "config"),
    r("qwen2.5-coder-1.5b", "qwen2", 28, 2, 128, 32768, "header"),
    r("qwen2.5-coder-1.5b-base", "qwen2", 28, 2, 128, 32768, "header"),
    r("qwen2.5-7b", "qwen2", 28, 4, 128, 32768, "header"),
    // the layout of Qwen 2.5 14B (the base of this distill); without a row the memory check cannot say whether it fits (round a68)
    r("deepseek-r1-distill-qwen-14b", "qwen2", 48, 8, 128, 131072, "config"),
    r("qwen2.5-coder-7b", "qwen2", 28, 4, 128, 32768, "header"),
    r("qwen3-0.6b", "qwen3", 28, 8, 128, 40960, "header"),
    // hybrid: 6 of 24 layers keep a KV cache (2 heads of 256); 18 Gated DeltaNet layers keep 18 * (16*128*128 + 6144*3) f32 of state (read from the GGUF header)
    hybrid(r("qwen3.5-0.8b", "qwen35", 24, 2, 256, 262144, "header"), 6, 20_201_472),
    // same layout as the 0.8B (24 layers, 6 with KV, 16 value heads): the same 20,201,472 bytes of state; hidden 2048
    hybrid(r("qwen3.5-2b", "qwen35", 24, 2, 256, 262144, "header"), 6, 20_201_472),
    // a74: TranslatePsy-AfriSLM 2B, a full fine-tune of Qwen 3.5 2B (architecture and context from the Hugging Face API; layers and heads are the ones of its
    // base, NOT read from its own header)
    hybrid(r("afrislm-2b", "qwen35", 24, 2, 256, 262144, "config"), 6, 20_201_472),
    // read from the real headers on 2026-12-15 (the five models validated against llama.cpp on 2026-12-14, D248): 8 of the 32 layers of the Qwen3.5 4B and 9B keep a
    // cache (4 KV heads of 256), the other 24 a recurrent state
    hybrid(r("qwen3.5-4b", "qwen35", 32, 4, 256, 262144, "header"), 8, 52_690_944),
    // OCC 4B: a fine-tune of Qwen 3.5 4B, the same layout
    hybrid(r("occ-4b", "qwen35", 32, 4, 256, 262144, "header"), 8, 52_690_944),
    hybrid(r("qwen3.5-9b", "qwen35", 32, 4, 256, 262144, "header"), 8, 52_690_944),
    // A40 (D491): Clef decision models (arch "clef" in the GGUF). Clef-Flash is a Qwen3.5 9B: the header of Clef-Flash-Q4_K_M.gguf (2026-12-22) says 32 layers, 4 KV heads of 256,
    // 8 attention layers (full_attention_interval 4) and the same recurrent state as the Qwen3.5 9B (ssm: conv 4, state 128, groups 16, time-step rank 32). The decision head is
    // about 0.2 GB of weights and has no KV cache (one prefill, no generation). The Q8_0 row has the same layout (config, the Q8_0 header was not read).
    hybrid(r("clef-flash", "clef", 32, 4, 256, 262144, "header"), 8, 52_690_944),
    hybrid(r("clef-flash-q8", "clef", 32, 4, 256, 262144, "config"), 8, 52_690_944),
    // Clef 27B is a Qwen3.8 27B (64 layers, 4 KV heads of 256, 16 attention layers): the layout of the qwen3.8-27b rows (the Clef GGUF header was not read)
    hybrid(r("clef-27b", "clef", 64, 4, 256, 262144, "config"), 16, 156_893_184),
    // Clef 2 (config.json of the Hugging Face repository, read 2026-12-22): 40 layers, 30 linear and 10 full attention, 2 KV heads of 256, 256 experts (8 per token); the recurrent
    // state is the one of the Qwen4-35B-A3B rows (same layer shapes, the Clef 2 GGUF header was not read, so this number is carried over, not read)
    hybrid(moe(r("clef-2-57b", "clef", 40, 2, 256, 1048576, "config")), 10, 65_863_680),
    r("jan-v3.5-4b", "qwen3", 36, 8, 128, 262144, "header"),
    r("minicpm5-1b", "llama", 24, 2, 128, 131072, "header"),
    r("minicpm5-2b", "llama", 42, 2, 128, 131072, "header"),
    r("qwen3-1.7b", "qwen3", 28, 8, 128, 40960, "header"),
    r("qwen3-4b", "qwen3", 36, 8, 128, 40960, "header"),
    r("qwen3-8b", "qwen3", 36, 8, 128, 40960, "header"),
    // Qwen3-Reranker 4B: Qwen3-4B layout from the public config.json (36 layers, 32 heads, 8 kv heads, head_dim 128, 40960 positions; read 2026-12-17)
    r("qwen3-reranker-4b", "qwen3", 36, 8, 128, 40960, "config"),
    // A21: Qwen3-Reranker 8B (36 layers, 32 heads, 8 kv heads, head_dim 128, 40960 positions: public config.json read 2026-12-18) and Qwen-SEA-LION v5 9B
    // (32 layers, 8 of them full attention with 4 kv heads of 256, 262144 positions: its public config.json read 2026-12-18; the recurrent state is the one of the Qwen3.5 9B rows)
    r("qwen3-reranker-8b", "qwen3", 36, 8, 128, 40960, "config"),
    hybrid(r("qwen-sea-lion-v5-9b", "qwen35", 32, 4, 256, 262144, "config"), 8, 52_690_944),
    r("qwen3-embedding-0.6b", "qwen3", 28, 8, 128, 32768, "header"),
    moe(r("qwen3-30b-moe", "qwen3moe", 48, 4, 128, 40960, "header")),
    r("llama3.2-1b", "llama", 16, 8, 64, 131072, "header"),
    r("llama3.2-3b", "llama", 28, 8, 128, 131072, "header"),
    r("llama3.1-8b", "llama", 32, 8, 128, 131072, "header"),
    r("mistral-7b-v0.3", "llama", 32, 8, 128, 32768, "header"),
    moe(r("olmoe-1b-7b", "olmoe", 16, 16, 128, 4096, "header")),
    moe(r("granite-3.1-3b-moe", "granitemoe", 32, 8, 64, 131072, "header")),
    r("granite-4.2-3b", "granite", 40, 8, 64, 131072, "header"),
    r("granite-4.2-8b", "granite", 40, 8, 128, 131072, "header"),
    r("smollm3-3b", "smollm3", 36, 4, 128, 65536, "header"),
    // a74, llama.cpp only (header of the maker's Q4_K_M): 36 layers, 8 KV heads; 12 full layers with heads of 256 and 24 sliding layers (window 1025) with
    // heads of 64. K+V elements per token: 12 x 8 x 512 and 24 x 8 x 128
    // A28: 22 weight sets run twice, so 44 layers keep a KV cache (header: block_count 22, num_loops 2, 8 kv heads of 128)
    r("nanbeige4.3-3b", "nanbeige", 44, 8, 128, 524288, "header"),
    // A21 (Liquid LFM2.5 and LFM3, header numbers read from the real Q4_K_M files): the gated short-convolution layers keep a state and no KV cache. LFM2.5-1.2B: 16 layers,
    // 6 of them attention (8 kv heads of 64), 10 conv layers x 2048 channels x (3 - 1) taps x 4 bytes = 163,840 bytes. LFM3-1.7B: 24 layers, 11 attention (4 kv heads of 128;
    // 5 of them sliding with a window of 256, but the own engine keeps the full cache for them, so no window here), 13 conv layers x 2048 x (7 - 1) x 4 = 638,976 bytes
    hybrid(r("lfm2.5-1.2b", "lfm2", 16, 8, 64, 128000, "header"), 6, 163_840),
    lfm3_ring(r("lfm3-1.7b", "lfm3", 24, 4, 128, 262144, "header")),
    hybrid(r("lfm2.5-1.2b-q8", "lfm2", 16, 8, 64, 128000, "header"), 6, 163_840),
    lfm3_ring(r("lfm3-1.7b-q8", "lfm3", 24, 4, 128, 262144, "header")),
    // A35 (LFM2-MoE, numbers of the Hub config.json, not of a downloaded header): hidden 2048, 32 heads so head dim 64, 8 kv heads; the conv layers keep 2048 x (3 - 1) taps x 4 bytes = 16,384
    // bytes each. 8B-A1B: 24 layers, 6 attention, 18 conv = 294,912. 24B-A2B: 40 layers, 10 attention, 30 conv = 491,520. No sliding window; the experts are weights only (moe)
    moe(hybrid(r("lfm2-8b-a1b", "lfm2moe", 24, 8, 64, 128000, "config"), 6, 294_912)),
    moe(hybrid(r("lfm2.5-8b-a1b", "lfm2moe", 24, 8, 64, 128000, "config"), 6, 294_912)),
    moe(hybrid(r("lfm2.5-24b-a2b", "lfm2moe", 40, 8, 64, 131072, "config"), 10, 491_520)),
    // A28: Ling-3.0-tiny, numbers of the header of the Q4_K_M file: 6 MLA layers keep latent 512 + rope 64 values per token (K only), 18 KDA layers keep
    // 16 heads x 128 x 128 plus three convolution histories of 3 x 2048 values, f32 (20,201,472 bytes)
    moe(gemma4(hybrid(r("ling-3.0-tiny", "bailingmoe3", 24, 1, 128, 131072, "header"), 6, 20_201_472), 6 * (512 + 64), 0, 0)),
    // A28: Muse Glimmer 1.5 30B (model card: 52 layers, 2 kv heads of 128, 1M context); the sliding window of 3 layers in 4 is not counted (the safe side)
    r("muse-glimmer-1.5-30b", "muse-glimmer", 52, 2, 128, 1048576, "config"),
    r("muse-glimmer-1.5-30b-iq3s", "muse-glimmer", 52, 2, 128, 1048576, "header"),
    r("muse-glimmer-1.5-30b-iq2xs", "muse-glimmer", 52, 2, 128, 1048576, "header"),
    // a70: Ternary Bonsai 2 (GGUF headers: the Qwen3.5 2B and 9B layouts, unchanged)
    hybrid(r("ternary-bonsai-2-2b", "qwen35", 24, 2, 256, 262144, "header"), 6, 20_201_472),
    hybrid(r("ternary-bonsai-2-9b", "qwen35", 32, 4, 256, 262144, "header"), 8, 52_690_944),
    // 0.9.3: Ternary Bonsai 8B (GGUF header: qwen3, 36 blocks, 8 kv heads of 128, context 65536)
    r("ternary-bonsai", "qwen3", 36, 8, 128, 65536, "header"),
    // A34: Nemotron 3.5 Lightning 30B-A3B (config.json of the BF16 repository, 2026-12-21): 52 layers = 23 Mamba-2 + 23 MoE + 6 attention (2 kv heads of 128, the only ones with a cache);
    // per Mamba layer the SSM state is d_inner 4096 x d_state 128 and the convolution history 6144 channels x 3, f32: 23 x 2,170,880 = 49,930,240 bytes. Both quantizations share the row.
    moe(hybrid(r("nemotron-3.5-lightning-q4-0", "nemotron_h_moe", 52, 2, 128, 262144, "config"), 6, 49_930_240)),
    moe(hybrid(r("nemotron-3.5-lightning-ud-q4-k-m", "nemotron_h_moe", 52, 2, 128, 262144, "config"), 6, 49_930_240)),
    // A64: Nemotron Labs Cascade 3, the same layers and state (GGUF header: 6 blocks with 2 kv heads), context 1048576
    moe(hybrid(r("nemotron-labs-cascade-3", "nemotron_h_moe", 52, 2, 128, 1048576, "header"), 6, 49_930_240)),
    moe(hybrid(r("nemotron-labs-cascade-3-q4-0", "nemotron_h_moe", 52, 2, 128, 1048576, "header"), 6, 49_930_240)),
    // A66: Mistral 5 Nano (GGUF header): 40 layers, 8 with attention (one KV head of 256 plus an indexer key of 128 f32 = 256 more f16 units, so 384 per side), 32 delta products
    moe(hybrid(r("mistral-5-nano-iq2xxs", "nemochonk", 40, 1, 384, 1048576, "header"), 8, 31_653_888)),
    moe(hybrid(r("mistral-5-nano-iq3s", "nemochonk", 40, 1, 384, 1048576, "header"), 8, 31_653_888)),
    hybrid(r("ornith-1.5-9b", "qwen35", 32, 4, 256, 262144, "header"), 8, 52_690_944),
    moe(r("gigachat3.1-10b", "deepseek2", 26, 1, 288, 262144, "header")),
    swa(r("sea-lion-v4-4b", "gemma3", 34, 4, 256, 131072, "header"), 29, 1024),
    r("phi-3.1-mini", "phi3", 32, 32, 96, 4096, "header"),
    r("phi-3.5-mini", "phi3", 32, 32, 96, 131072, "header"),
    r("phi-4-mini", "phi3", 32, 8, 128, 131072, "header"),
    // a74 (header of the published Q4_K_M, read by range requests): 28 layers, 8 KV heads of 128; 21 layers slide (window 2048), but the own engine keeps the
    // whole cache for them, as for Mellum, so no window here
    r("aion-1.0-2.3b", "aion", 28, 8, 128, 32768, "header"),
    // a76 (headers of the published Q4_K_M files, read by range requests): 28 layers with 2 KV heads of 256 and 36 layers with 4; three layers in four slide
    // (window 512), but the own engine keeps the whole cache for them, as for Aion and Mellum, so no window here
    r("spark-x2.5-1.7b", "spark2_5", 28, 2, 256, 1048576, "header"),
    r("spark-x2.5-4b", "spark2_5", 36, 4, 256, 1048576, "header"),
    // a76: K2-Horizon 3.7B, from the header of K2-Horizon-4B-Q4_K_M.gguf (36 layers, 32 query heads on 8 KV heads of 128, context 524288)
    r("k2-horizon-3.7b", "k2-horizon", 36, 8, 128, 524288, "header"),
    // HRM-Text (a76): `layers` is the number of KV cache slots (`block_count`: one per layer of every pass), not of weight layers
    r("dfm-mimir-v1.8-1b", "hrm_text", 128, 12, 128, 4096, "header"),
    r("dfm-mimir-v1.8-mini", "hrm_text", 48, 8, 128, 4096, "header"),
    // a76: Maple preview 20B-A1B (header of the TQ1_0 file with the Q4_K head): 24 layers, 16 query heads on 4 KV heads of 128, 256 experts of which 8 work on a
    // token; 18 layers slide (window 512), but the own engine keeps the whole cache for them, so no window here
    moe(r("maple-preview-20b-a1b", "maple", 24, 4, 128, 131072, "header")),
    // a76: Quark 150M (header): 16 layers; the own engine keeps rows of 12 KV heads of 64 for the whole context in every layer (4 of them use 4 heads); the 12
    // sliding layers keep 3 x 768 f32 of convolution state each (110,592 bytes)
    hybrid(r("quark-150m", "quark", 16, 12, 64, 1048576, "header"), 16, 110_592),
    r("phi-4", "phi3", 40, 10, 128, 16384, "header"),
    r("starcoder2-3b", "starcoder2", 30, 2, 128, 16384, "header"),
    r("starcoder2-15b-instruct", "starcoder2", 40, 4, 128, 16384, "header"),
    // a76: the three base code models (D558), read from the headers of the local Q4_K_M files: DeepSeek Coder 1.3B (24 layers, 16 KV heads of 128),
    // Granite 3B Code Base 2K (32 layers, 32 KV heads of 80, context 2048) and CodeGemma 2B (the first Gemma: 18 layers, 8 query heads on 1 KV head of
    // 256, no sliding window)
    r("deepseek-coder-1.3b-base", "llama", 24, 16, 128, 16384, "header"),
    r("granite-3b-code-base", "llama", 32, 32, 80, 2048, "header"),
    r("codegemma-2b", "gemma", 18, 1, 256, 8192, "header"),
    swa(r("gemma3-1b", "gemma3", 26, 1, 256, 32768, "header"), 22, 512),
    // a71: every 6th of the 18 layers is global
    swa(r("gemma3-270m", "gemma3", 18, 1, 256, 32768, "header"), 15, 512),
    // Mistral Small 4 (a71): multi-head latent attention, one compressed row of 256 + 64 (the rotary part) f16 per layer and token, as fit.rs reads it from the header
    moe(r("mellum2.1-12b-a2.5b", "mellum", 28, 4, 128, 131072, "header")),
    // a71 (GGUF header): 42 layers = 21 Mamba-2 + 17 feed-forward + 4 attention (8 kv heads of 128); per Mamba layer 7680 x 128 of state and (7680 + 2 x 8 x 128) x 3 of
    // convolution history, f32: 21 x 4,048,896 bytes
    hybrid(r("nemotron-3-nano-4b", "nemotron_h", 42, 8, 128, 1048576, "header"), 4, 85_026_816),
    gemma4(r("sea-lion-v5-e2b", "gemma4", 35, 1, 512, 131072, "header"), 3072, 6144, 512),
    moe(r("minicpm5-15b-a2.5b", "minicpm5_moe", 28, 2, 128, 524288, "header")),
    moe(gemma4(r("mistral-small-4-119b-iq1m", "mistral4", 36, 1, 320, 1048576, "header"), 36 * (256 + 64), 0, 0)),
    swa(r("gemma3-4b", "gemma3", 34, 4, 256, 131072, "header"), 29, 1024),
    // from the public config.json of the model's repository (read 2026-12-02)
    swa(r("gemma2-2b", "gemma2", 26, 4, 256, 8192, "config"), 13, 4096),
    swa(r("gemma2-9b", "gemma2", 42, 8, 256, 8192, "config"), 21, 4096),
    r("mistral-nemo-12b", "llama", 40, 8, 128, 131072, "config"),
    r("mistral-small-24b", "llama", 40, 8, 128, 32768, "config"),
    r("starcoder2-7b", "starcoder2", 32, 4, 128, 16384, "config"),
    swa(moe(r("gpt-oss-20b", "gpt-oss", 24, 8, 64, 131072, "config")), 12, 128),
    // read from the GGUF headers of the Q8_0 files on 2026-12-06 (same layout as the other quantizations); `act` is 7 x 1024 + 4096 for the
    // BERT-style encoder (d = 1024, n_ff = 4096) and 4 x 768 + 2 x 3 x 256 + 2 x 1 x 256 + 2 x 1152 for the Gemma encoder (see fit.rs)
    encoder(r("bge-m3", "bert", 24, 16, 64, 8192, "header"), 11_264),
    encoder(r("bge-reranker-v2-m3", "bert", 24, 16, 64, 8192, "header"), 11_264),
    // A24: the BERT WordPiece embedders, from the public config.json of each model (read 2026-12-18; `act` = 7 x d + n_ff as for bge-m3):
    // bge-small and MiniLM d = 384, n_ff = 1536, 12 heads of 32; mxbai-large d = 1024, n_ff = 4096, 16 heads of 64; trained for 512 tokens
    encoder(r("bge-small-en-v1.5", "bert", 12, 12, 32, 512, "config"), 4_224),
    encoder(r("all-minilm-l6-v2", "bert", 6, 12, 32, 512, "config"), 4_224),
    encoder(r("mxbai-embed-large-v1", "bert", 24, 16, 64, 512, "config"), 11_264),
    encoder(swa(r("embeddinggemma-300m", "gemma-embedding", 24, 1, 256, 2048, "header"), 20, 512), 7_424),
    // a76: EmbeddingGemma 2 (header of the ggml-org Q8_0 file): 20 sliding layers (2 kv heads of 256, window 1024) and 4 full ones (1 kv head of 512); `act` is
    // 4 x 512 + 2 x 4 x 512 + 2 x 512 + 2 x 2048 + 2 x 512 + 768 (see fit.rs). The header says 262144 tokens; the own engine stops at the 8192 of the card.
    encoder(gemma4(r("embeddinggemma-2", "gemma-embedding2", 24, 2, 256, 262144, "header"), 4 * 1024, 20 * 1024, 1024), 13_056),
    // TranslateGemma 4B is documented as Gemma 3 4B; the layout is the one read from the Gemma 3 4B header
    swa(r("translategemma-4b", "gemma3", 34, 4, 256, 131072, "config"), 29, 1024),
    r("qwen3vl-2b", "qwen3vl", 28, 8, 128, 262144, "config"),
    // a70: read from the GGUF headers on 2026-12-28 (Hy-MT3: the header says 262144 of context, its card 8192)
    r("qwen3vl-4b", "qwen3vl", 36, 8, 128, 262144, "header"),
    r("qwen3-4b-2507", "qwen3", 36, 8, 128, 262144, "header"),
    r("hy-mt3-1.8b", "hunyuan-dense", 32, 4, 128, 262144, "header"),
    r("smolvlm-500m", "llama", 32, 5, 64, 8192, "config"),
    r("voxtral-mini-3b", "llama", 30, 8, 128, 131072, "config"),
    r("granite-docling-258m", "llama", 30, 3, 64, 8192, "header"),
    // Gemma 4 (D248; layers, heads and patterns from the study `docs/specs/gemma4-study.md` section 1, the E2B one also from the real header): K+V elements per
    // token = kv heads x (key + value length) per cache-owning layer; E2B 3 global x 1 x 1024 and 12 sliding x 1 x 512, E4B 4 x 2 x 1024 and 20 x 2 x 512,
    // 12B 8 x 1 x 1024 and 40 x 8 x 512 (K == V layers still count both, as llama.cpp stores them)
    gemma4(r("gemma4-e2b", "gemma4", 35, 1, 512, 131072, "header"), 3072, 6144, 512),
    gemma4(r("gemma4-e2b-qat", "gemma4", 35, 1, 512, 131072, "header"), 3072, 6144, 512),
    gemma4(r("gemma4-e4b", "gemma4", 42, 2, 512, 131072, "config"), 8192, 20480, 512),
    gemma4(r("gemma4-12b", "gemma4", 48, 1, 512, 262144, "config"), 8192, 163840, 1024),
    // A24: NVIDIA Nemotron 3.5 Bolt (card: architecture Gemma-4-E2B and Gemma-4-E4B, 64K context): the numbers of the Gemma 4 rows above, NOT read from the Bolt headers
    gemma4(r("nemotron-bolt-e2b", "gemma4", 35, 1, 512, 65536, "config"), 3072, 6144, 512),
    gemma4(r("nemotron-bolt-e4b", "gemma4", 42, 2, 512, 65536, "config"), 8192, 20480, 512),
    // A20 draft, 26B-A4B (read from the public config.json of google/gemma-4-26B-A4B-it on 2026-12-17): 30 layers, 25 sliding (8 KV heads of 256) and 5 global
    // (2 KV heads of 512), window 1024: 5 x 2 x 1024 = 10240 and 25 x 8 x 512 = 102400 elements per token (the study counts 225,280 bytes per token)
    moe(gemma4(r("gemma4-26b-a4b", "gemma4", 30, 2, 512, 262144, "config"), 10240, 102400, 1024)),
    // 17 blocks in the file, the last one is the multi-token-prediction head that nothing runs: 16 layers
    r("glm-ocr", "glm4", 16, 8, 128, 131072, "header"),
];

pub fn row_for(id: &str) -> Option<Arch> {
    let r = ROWS.iter().find(|r| r.id == id)?;
    let mut a = Arch::dense(r.arch, r.layers, r.kv_heads, r.head_dim, r.ctx_train);
    if r.kv_full_el > 0 || r.kv_local_el > 0 {
        // Gemma 4: the elements per token are given for each kind of layer
        a.kv_full = r.kv_full_el;
        a.kv_local = r.kv_local_el;
        a.window = r.window;
        a.state_bytes = r.state_bytes; // hybrid rows with a sliding buffer (LFM3, A24); 0 for Gemma 4
        a.act_per_token = r.act_per_token; // an encoder with two kinds of layer (EmbeddingGemma 2, a76); 0 for every other row of this kind
        return Some(if r.moe { a.moe() } else { a });
    }
    if r.kv_layers > 0 {
        a.kv_full = r.kv_layers as u64 * r.kv_heads as u64 * r.head_dim as u64 * 2;
        a.state_bytes = r.state_bytes;
    }
    if r.local_layers > 0 {
        a = a.with_swa(r.local_layers, r.window);
    }
    a.act_per_token = r.act_per_token;
    Some(if r.moe { a.moe() } else { a })
}

/// The Safetensors tab (D206) offers the same models as GGUF catalog entries, with other ids (`qwen3-0.6b-bf16`): the attention layout
/// is the one of that GGUF row. Without this a catalog model that is not downloaded had NO layout and its verdict was always
/// "unknown" (m25, ROADMAP item 13: the cause of the "unknown in the first call", before anything was installed).
pub fn row_for_st(id: &str) -> Option<Arch> {
    let gguf = match id {
        "qwen3-0.6b-bf16" => "qwen3-0.6b",
        "gemma-3-1b-it-bf16" => "gemma3-1b",
        "qwen2.5-0.5b-instruct-bf16" => "qwen2.5-0.5b",
        "llama-3.2-1b-instruct-bf16" => "llama3.2-1b",
        _ => return None,
    };
    row_for(gguf)
}

/// The MLX tab's catalog (`catalog_mlx`) is the same family of models: an entry that is not downloaded has no header to read, so the
/// attention layout is the one of the GGUF row of the same model (the quantization does not change the layers or the KV heads). Two
/// models have no GGUF catalog entry and carry their own numbers, read from their published `config.json`.
pub fn row_for_mlx(id: &str) -> Option<Arch> {
    let gguf = match id {
        "qwen3-4b-instruct-2507-4bit-dwq" => return Some(Arch::dense("qwen3", 36, 8, 128, 262144)),
        "qwen3-4b-instruct-2507-8bit" => return Some(Arch::dense("qwen3", 36, 8, 128, 262144)),
        "qwen2.5-coder-0.5b-instruct-4bit" => return Some(Arch::dense("qwen2", 24, 2, 64, 32768)),
        "qwen3-4b-thinking-2507-4bit" => return Some(Arch::dense("qwen3", 36, 8, 128, 262144)),
        "qwen3-1.7b-4bit-dwq" => return row_for("qwen3-1.7b"),
        "qwen3-8b-4bit-dwq" => return row_for("qwen3-8b"),
        "gemma-3-1b-it-4bit-dwq" => return row_for("gemma3-1b"),
        "qwen3-0.6b-4bit" | "qwen3-0.6b-8bit" => "qwen3-0.6b",
        "qwen3-1.7b-4bit" | "qwen3-1.7b-8bit" => "qwen3-1.7b",
        "qwen3-4b-4bit" => "qwen3-4b",
        "qwen3-8b-4bit" => "qwen3-8b",
        "qwen2.5-0.5b-instruct-4bit" => "qwen2.5-0.5b",
        "qwen2.5-1.5b-instruct-4bit" => "qwen2.5-1.5b",
        "qwen2.5-7b-instruct-4bit" => "qwen2.5-7b",
        "qwen2.5-coder-1.5b-instruct-4bit" => "qwen2.5-coder-1.5b",
        "qwen2.5-coder-7b-instruct-4bit" => "qwen2.5-coder-7b",
        "qwen2.5-coder-3b-instruct-4bit" => return Some(Arch::dense("qwen2", 36, 2, 128, 32768)),
        "qwen2.5-coder-14b-instruct-4bit" => return Some(Arch::dense("qwen2", 48, 8, 128, 32768)),
        "qwen2.5-coder-32b-instruct-4bit" => return Some(Arch::dense("qwen2", 64, 8, 128, 32768)),
        // Qwen3-Coder-30B-A3B (MoE): 48 layers, 4 KV heads of 128, trained context 262144 (config.json of the MLX repo); the weights come from the file size
        "qwen3-coder-30b-a3b-instruct-4bit" => return Some(Arch::dense("qwen3moe", 48, 4, 128, 262144)),
        "llama-3.2-1b-instruct-4bit" => "llama3.2-1b",
        "llama-3.2-3b-instruct-4bit" => "llama3.2-3b",
        "meta-llama-3.1-8b-instruct-4bit" => "llama3.1-8b",
        "mistral-7b-instruct-v0.3-4bit" => "mistral-7b-v0.3",
        "gemma-3-1b-it-4bit" | "gemma-3-1b-it-8bit" | "gemma-3-1b-it-qat-4bit" => "gemma3-1b",
        "gemma-3-4b-it-qat-4bit" => "gemma3-4b",
        "gemma-3-270m-it-4bit" => "gemma3-270m",
        "phi-3.5-mini-instruct-4bit" => "phi-3.5-mini",
        "phi-4-mini-instruct-4bit" => "phi-4-mini",
        "smollm3-3b-4bit" => "smollm3-3b",
        "minicpm5-2b-mlx-4bit" => "minicpm5-2b",
        "qwen3.5-0.8b-4bit" => "qwen3.5-0.8b",
        "qwen3.5-4b-4bit" => "qwen3.5-4b",
        "qwen3.5-9b-4bit" => "qwen3.5-9b",
        "ministral-3-3b-instruct-2512-4bit" => "ministral-3-3b",
        // no row of its own in the table: the numbers of its config.json (36 layers, 8 KV heads, head 128)
        "deepseek-r1-0528-qwen3-8b-4bit" => return Some(Arch::dense("qwen3", 36, 8, 128, 131072)),
        // no GGUF catalog entry: Qwen3-4B-Instruct-2507 (36 layers, 8 KV heads, head 128, 262144 trained context) and Qwen3-14B (40, 8, 128, 40960)
        "qwen3-4b-instruct-2507-4bit" => return Some(Arch::dense("qwen3", 36, 8, 128, 262144)),
        "qwen3-14b-4bit" => return Some(Arch::dense("qwen3", 40, 8, 128, 40960)),
        _ => return None,
    };
    row_for(gguf)
}
