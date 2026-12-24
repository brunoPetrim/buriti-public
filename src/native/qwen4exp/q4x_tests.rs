//! Tests of the Qwen3.8-Flash-Next (`qwen4exp`) path on tiny synthetic models (F32 weights): a naive f64 reference written
//! independently of the engine code (the whole history recomputed for every token, no incremental state, the n-gram hash
//! from the full token list), planted defects in every new piece, strict batch == sequential (logits, KV bytes, indexer
//! bytes, state bytes), the state reuse rules (checkpoint and ring, the n-gram window and its convolution history included),
//! the loader (split and merged tensors, refusals) and the chat template. The checks against llama.cpp on the real files
//! are in `tools/compare-logits.ps1` / `tools/compare-tokens.ps1` (the lead runs them; see the decision draft).

use super::*;
use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

/// The planted defects are global: the tests that run the engine take turns. The SAME lock as the Qwen3.5 tests: this engine runs the Gated DeltaNet code
/// of `qwen35`, and a Qwen3.5 test that forces its generic variant (`GDN_GENERIC`) would otherwise change the arithmetic of a strict-equality test here.
use crate::native::model::qwen35::tests::LOCK;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0 // [-1, 1)
}

#[derive(Clone)]
struct Spec {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_rot: usize,
    theta: f32,
    s: usize,
    h_k: usize,
    h_v: usize,
    conv_k: usize,
    interval: usize,
    ne: usize,
    nu: usize,
    fe: usize,
    fsh: usize,
    hc: usize,
    hc_lr: usize,
    idx_heads: usize,
    idx_dim: usize,
    top_k: usize,
    kpool: usize,
    ratios: Vec<usize>,
    n_gram: usize,
    per_gram: usize,
    ple_kern: usize,
    ple_layer: usize,
    ple_hd: usize,
    mult: Vec<u64>,
    offs: Vec<u64>,
    vocab: Vec<u64>,
    eos: u32,
    /// the file also holds the multi-token-prediction layer after the trunk (`block_count` = trunk + 1, `nextn_predict_layers` = 1, the tensors `blk.<n>.*`)
    mtp: bool,
}

const EPS: f32 = 1e-6;
/// Special tokens of the synthetic vocabulary: 256 byte tokens, 3 merges, then these seven (all control tokens, like the real Qwen4 file).
const SPECIALS: [&str; 7] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"];
const EOS_PLE: u32 = 259;
const REAL_MULT: [u64; 3] = [23703573157769, 20109073645365, 8052911324071];

/// 8 layers: L L L A L L L A (the two attention layers are QSA), the n-gram layer is layer 1, 3 hyper-connection streams, 6 experts of
/// which 2 are used. `top_k = 2048`: with the short test contexts the selection keeps every cell (dense).
fn small(top_k: usize) -> Spec {
    let vocab: Vec<u64> = vec![11, 13, 17, 19];
    let mut offs = vec![0u64];
    for v in &vocab[..3] {
        offs.push(offs.last().unwrap() + v);
    }
    Spec { n_layer: 8, n_embd: 32, n_head: 4, n_kv: 2, hd: 16, n_rot: 8, theta: 10000.0, s: 8, h_k: 2, h_v: 4, conv_k: 4, interval: 4, ne: 6, nu: 2, fe: 12, fsh: 10, hc: 3, hc_lr: 6, idx_heads: 2, idx_dim: 16, top_k, kpool: 4, ratios: vec![0, 0, 0, 4, 0, 0, 0, 4], n_gram: 3, per_gram: 2, ple_kern: 4, ple_layer: 1, ple_hd: 8, mult: REAL_MULT.to_vec(), offs, vocab, eos: EOS_PLE, mtp: false }
}

/// Another shape: 4 stream, 2-gram embedding on layer 2, one attention layer of 7 (an odd interval), equal head counts.
fn other() -> Spec {
    let vocab: Vec<u64> = vec![23, 29];
    Spec { n_layer: 7, n_embd: 24, n_head: 3, n_kv: 3, hd: 8, n_rot: 8, theta: 10000.0, s: 8, h_k: 1, h_v: 3, conv_k: 3, interval: 7, ne: 4, nu: 3, fe: 8, fsh: 16, hc: 4, hc_lr: 5, idx_heads: 3, idx_dim: 8, top_k: 2048, kpool: 4, ratios: vec![0, 0, 0, 0, 0, 0, 4], n_gram: 2, per_gram: 2, ple_kern: 3, ple_layer: 2, ple_hd: 12, mult: vec![REAL_MULT[0], REAL_MULT[1]], offs: vec![0, 23], vocab, eos: EOS_PLE, mtp: false }
}

fn is_lin(sp: &Spec, i: usize) -> bool {
    (i + 1) % sp.interval != 0
}

struct T {
    name: String,
    dims: Vec<usize>, // GGUF: dims[0] = columns
    data: Vec<f32>,
}

fn byte_chars() -> Vec<char> {
    let mut out = Vec::new();
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out.push(if printable { char::from_u32(b).unwrap() } else { n += 1; char::from_u32(255 + n).unwrap() });
    }
    out
}

fn vocab() -> (Vec<String>, Vec<String>) {
    let bc = byte_chars();
    let mut tokens: Vec<String> = bc.iter().map(|c| c.to_string()).collect();
    let sp = bc[b' ' as usize];
    tokens.extend(["th".to_string(), "the".to_string(), format!("{sp}the")]);
    let merges = vec!["t h".to_string(), "th e".to_string(), format!("{sp} the")];
    tokens.extend(SPECIALS.map(String::from));
    (tokens, merges)
}

/// Which pairs of tensors the file stores merged (the llama.cpp converter writes both forms).
const M_HC: u32 = 1;
const M_QKV: u32 = 2;
const M_BA: u32 = 4;
const M_GU: u32 = 8;

fn make_weights(sp: &Spec, seed: u64) -> Vec<T> {
    let mut s = seed;
    let (q_dim, kv_dim) = (sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let (key_dim, value_dim) = (sp.s * sp.h_k, sp.s * sp.h_v);
    let conv_dim = 2 * key_dim + value_dim;
    let hc_dim = sp.hc * sp.n_embd;
    let nv = vocab().0.len();
    let mut out: Vec<T> = Vec::new();
    let mat = |name: String, rows: usize, cols: usize, out: &mut Vec<T>, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt();
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k * 1.7).collect() });
    };
    let vecf = |name: String, n: usize, base: f32, amp: f32, out: &mut Vec<T>, s: &mut u64| {
        out.push(T { name, dims: vec![n], data: (0..n).map(|_| base + lcg(s) * amp).collect() });
    };
    out.push(T { name: "token_embd.weight".into(), dims: vec![sp.n_embd, nv], data: (0..nv * sp.n_embd).map(|_| lcg(&mut s)).collect() });
    // a separate output matrix (not tied)
    mat("output.weight".into(), nv, sp.n_embd, &mut out, &mut s);
    vecf("output_hc_norm.weight".into(), hc_dim, 1.0, 0.3, &mut out, &mut s);
    mat("output_hc_down.weight".into(), sp.hc_lr, hc_dim, &mut out, &mut s);
    mat("output_hc_up.weight".into(), hc_dim, sp.hc_lr, &mut out, &mut s);
    let rows: u64 = sp.vocab.iter().sum();
    out.push(T { name: "per_layer_token_embd.weight".into(), dims: vec![sp.ple_hd, rows as usize], data: (0..rows as usize * sp.ple_hd).map(|_| lcg(&mut s)).collect() });
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        for pre in ["hc_attn", "hc_ffn"] {
            vecf(p(&format!("{pre}_norm.weight")), hc_dim, 1.0, 0.3, &mut out, &mut s);
            mat(p(&format!("{pre}_down.weight")), sp.hc_lr, hc_dim, &mut out, &mut s);
            mat(p(&format!("{pre}_up.weight")), hc_dim, sp.hc_lr, &mut out, &mut s);
            mat(p(&format!("{pre}_inject.weight")), sp.hc, hc_dim, &mut out, &mut s);
        }
        if is_lin(sp, i) {
            mat(p("attn_qkv.weight"), conv_dim, sp.n_embd, &mut out, &mut s);
            mat(p("attn_gate.weight"), value_dim, sp.n_embd, &mut out, &mut s);
            mat(p("ssm_beta.weight"), sp.h_v, sp.n_embd, &mut out, &mut s);
            mat(p("ssm_alpha.weight"), sp.h_v, sp.n_embd, &mut out, &mut s);
            out.push(T { name: p("ssm_conv1d.weight"), dims: vec![sp.conv_k, conv_dim], data: (0..conv_dim * sp.conv_k).map(|_| lcg(&mut s) * 0.7).collect() });
            vecf(p("ssm_dt.bias"), sp.h_v, 0.0, 1.0, &mut out, &mut s);
            // -exp(A_log): negative, between about -0.4 and -2.7
            out.push(T { name: p("ssm_a"), dims: vec![sp.h_v], data: (0..sp.h_v).map(|_| -lcg(&mut s).exp()).collect() });
            vecf(p("ssm_norm.weight"), sp.s, 1.0, 0.3, &mut out, &mut s);
            mat(p("ssm_out.weight"), sp.n_embd, value_dim, &mut out, &mut s);
        } else {
            mat(p("attn_q.weight"), 2 * q_dim, sp.n_embd, &mut out, &mut s);
            mat(p("attn_k.weight"), kv_dim, sp.n_embd, &mut out, &mut s);
            mat(p("attn_v.weight"), kv_dim, sp.n_embd, &mut out, &mut s);
            mat(p("attn_output.weight"), sp.n_embd, q_dim, &mut out, &mut s);
            vecf(p("attn_q_norm.weight"), sp.hd, 1.0, 0.3, &mut out, &mut s);
            vecf(p("attn_k_norm.weight"), sp.hd, 1.0, 0.3, &mut out, &mut s);
            if sp.ratios[i] > 0 {
                mat(p("indexer.q_proj.weight"), sp.idx_heads * sp.idx_dim, sp.n_embd, &mut out, &mut s);
                mat(p("indexer.k_proj.weight"), sp.idx_dim, sp.n_embd, &mut out, &mut s);
                vecf(p("indexer.q_norm.weight"), sp.idx_dim, 1.0, 0.3, &mut out, &mut s);
                vecf(p("indexer.k_norm.weight"), sp.idx_dim, 1.0, 0.3, &mut out, &mut s);
            }
        }
        if i == sp.ple_layer {
            mat(p("ple_key.weight"), hc_dim, sp.n_embd, &mut out, &mut s);
            mat(p("ple_value.weight"), sp.n_embd, sp.n_embd, &mut out, &mut s);
            for nm in ["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"] {
                vecf(p(nm), hc_dim, 1.0, 0.3, &mut out, &mut s);
            }
            out.push(T { name: p("ple_conv1d.weight"), dims: vec![sp.ple_kern, hc_dim], data: (0..hc_dim * sp.ple_kern).map(|_| lcg(&mut s) * 0.7).collect() });
        }
        mat(p("ffn_gate_inp.weight"), sp.ne, sp.n_embd, &mut out, &mut s);
        let k = 1.5 / (sp.n_embd as f32).sqrt();
        for nm in ["ffn_gate_exps.weight", "ffn_up_exps.weight"] {
            out.push(T { name: p(nm), dims: vec![sp.n_embd, sp.fe, sp.ne], data: (0..sp.ne * sp.fe * sp.n_embd).map(|_| lcg(&mut s) * k * 1.7).collect() });
        }
        let kd = 1.5 / (sp.fe as f32).sqrt();
        out.push(T { name: p("ffn_down_exps.weight"), dims: vec![sp.fe, sp.n_embd, sp.ne], data: (0..sp.ne * sp.n_embd * sp.fe).map(|_| lcg(&mut s) * kd * 1.7).collect() });
        mat(p("ffn_gate_shexp.weight"), sp.fsh, sp.n_embd, &mut out, &mut s);
        mat(p("ffn_up_shexp.weight"), sp.fsh, sp.n_embd, &mut out, &mut s);
        mat(p("ffn_down_shexp.weight"), sp.n_embd, sp.fsh, &mut out, &mut s);
        out.push(T { name: p("ffn_gate_inp_shexp.weight"), dims: vec![sp.n_embd], data: (0..sp.n_embd).map(|_| lcg(&mut s) * 0.5).collect() });
    }
    if sp.mtp {
        // the layer after the trunk (the real files name 30 tensors, see qwen4-35b-a3b-tensors.txt); the trunk loader must never read them, so
        // their shapes are odd on purpose. Generated LAST: the trunk weights of a file with and without them are the same numbers.
        for nm in MTP_NAMES {
            out.push(T { name: format!("blk.{}.{nm}", sp.n_layer), dims: vec![3, 5], data: (0..15).map(|_| lcg(&mut s)).collect() });
        }
    }
    out
}

/// The tensor names of the multi-token-prediction layer in the unsloth files of Qwen4-35B-A3B (`blk.40.*`).
const MTP_NAMES: [&str; 30] = [
    "attn_k.weight", "attn_k_norm.weight", "attn_output.weight", "attn_q.weight", "attn_q_norm.weight", "attn_v.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight",
    "ffn_gate_exps.weight", "ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight", "ffn_up_exps.weight", "ffn_up_shexp.weight",
    "hc_attn_down_inject.weight", "hc_attn_norm.weight", "hc_attn_up.weight", "hc_ffn_down_inject.weight", "hc_ffn_norm.weight", "hc_ffn_up.weight",
    "indexer.k_norm.weight", "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.q_proj.weight", "nextn.eh_proj.weight", "nextn.enorm.weight",
    "nextn.hc_head_down.weight", "nextn.hc_head_norm.weight", "nextn.hc_head_up.weight", "nextn.hnorm.weight",
];

/// The tensors as the file stores them: the pairs selected by `merge` joined row by row under the merged name.
fn merged_view(sp: &Spec, w: &[T], merge: u32) -> Vec<T> {
    let find = |name: &str| w.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}"));
    let join = |name: &str, parts: &[&str], src: &mut Vec<String>| {
        let ts: Vec<&T> = parts.iter().map(|p| find(p)).collect();
        let rows: usize = ts.iter().map(|t| t.dims[1]).sum();
        src.extend(parts.iter().map(|s| s.to_string()));
        T { name: name.to_string(), dims: vec![ts[0].dims[0], rows], data: ts.iter().flat_map(|t| t.data.iter().copied()).collect() }
    };
    let mut hidden: Vec<String> = Vec::new();
    let mut extra: Vec<T> = Vec::new();
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        if merge & M_HC != 0 {
            for pre in ["hc_attn", "hc_ffn"] {
                let (d, j) = (p(&format!("{pre}_down.weight")), p(&format!("{pre}_inject.weight")));
                extra.push(join(&p(&format!("{pre}_down_inject.weight")), &[d.as_str(), j.as_str()], &mut hidden));
            }
        }
        if is_lin(sp, i) {
            if merge & M_QKV != 0 {
                let (a, b) = (p("attn_qkv.weight"), p("attn_gate.weight"));
                extra.push(join(&p("attn_qkv_gate.weight"), &[a.as_str(), b.as_str()], &mut hidden));
            }
            if merge & M_BA != 0 {
                let (a, b) = (p("ssm_beta.weight"), p("ssm_alpha.weight"));
                extra.push(join(&p("ssm_beta_alpha.weight"), &[a.as_str(), b.as_str()], &mut hidden));
            }
        }
        if merge & M_GU != 0 {
            let (g, u) = (find(&p("ffn_gate_exps.weight")), find(&p("ffn_up_exps.weight")));
            let per = sp.fe * sp.n_embd;
            let mut data = Vec::with_capacity(2 * per * sp.ne);
            for e in 0..sp.ne {
                data.extend(&g.data[e * per..(e + 1) * per]);
                data.extend(&u.data[e * per..(e + 1) * per]);
            }
            hidden.push(p("ffn_gate_exps.weight"));
            hidden.push(p("ffn_up_exps.weight"));
            extra.push(T { name: p("ffn_gate_up_exps.weight"), dims: vec![sp.n_embd, 2 * sp.fe, sp.ne], data });
        }
    }
    let mut out: Vec<T> = w.iter().filter(|t| !hidden.contains(&t.name)).map(|t| T { name: t.name.clone(), dims: t.dims.clone(), data: t.data.clone() }).collect();
    out.extend(extra);
    out
}

enum Kv {
    Str(String),
    U32(u32),
    F32(f32),
    I32s(Vec<i32>),
    U64s(Vec<u64>),
    Strs(Vec<String>),
    /// the split keys of a shard (`split.no`, `split.count`: u16 in the real files)
    U16(u16),
    /// `split.tensors.count` (i32 in the real files)
    I32(i32),
}

struct W(Vec<u8>);
impl W {
    fn u32(&mut self, v: u32) {
        self.0.extend(v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend(v.to_le_bytes());
    }
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend(s.as_bytes());
    }
}

const TEMPLATE: &str = "{%- if enable_thinking is undefined or enable_thinking is true %}Reasoning effort is set to xhigh.{%- endif %}{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content|trim }}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}";

fn meta_for(sp: &Spec) -> Vec<(String, Kv)> {
    meta_for_template(sp, TEMPLATE)
}

fn meta_for_template(sp: &Spec, template: &str) -> Vec<(String, Kv)> {
    let (tokens, merges) = vocab();
    let mut types = vec![1i32; tokens.len()];
    for t in types.iter_mut().skip(tokens.len() - SPECIALS.len()) {
        *t = 3;
    }
    let a = "qwen4exp";
    let k = |x: &str| format!("{a}.{x}");
    let u = |x: &str, v: usize| (k(x), Kv::U32(v as u32));
    let half = (sp.n_rot / 2) as i32;
    let sec = vec![half / 2, half - half / 2 - (half - half / 2) / 2, (half - half / 2) / 2, 0];
    let mut meta = vec![
        ("general.architecture".into(), Kv::Str(a.into())),
        u("block_count", sp.n_layer + sp.mtp as usize),
        u("context_length", 4096),
        u("embedding_length", sp.n_embd),
        u("attention.head_count", sp.n_head),
        u("attention.head_count_kv", sp.n_kv),
        u("attention.key_length", sp.hd),
        u("attention.value_length", sp.hd),
        (k("attention.layer_norm_rms_epsilon"), Kv::F32(EPS)),
        u("rope.dimension_count", sp.n_rot),
        (k("rope.dimension_sections"), Kv::I32s(sec)),
        (k("rope.freq_base"), Kv::F32(sp.theta)),
        u("expert_count", sp.ne),
        u("expert_used_count", sp.nu),
        u("expert_feed_forward_length", sp.fe),
        u("expert_shared_feed_forward_length", sp.fsh),
        u("ssm.conv_kernel", sp.conv_k),
        u("ssm.state_size", sp.s),
        u("ssm.group_count", sp.h_k),
        u("ssm.time_step_rank", sp.h_v),
        u("ssm.inner_size", sp.s * sp.h_v),
        u("full_attention_interval", sp.interval),
        u("hyper_connection.count", sp.hc),
        u("hyper_connection.low_rank", sp.hc_lr),
        u("attention.indexer.head_count", sp.idx_heads),
        u("attention.indexer.key_length", sp.idx_dim),
        u("attention.indexer.top_k", sp.top_k),
        (k("attention.compress_ratios"), Kv::I32s(sp.ratios.iter().map(|&r| r as i32).chain(sp.mtp.then_some(4)).collect())),
        u("embedding_length_per_layer_input", sp.ple_hd),
        (k("ple.layers"), Kv::I32s(vec![sp.ple_layer as i32])),
        u("ple.ngram_size", sp.n_gram),
        u("ple.heads_per_ngram", sp.per_gram),
        u("ple.conv_kernel", sp.ple_kern),
        u("ple.eos_token_id", sp.eos as usize),
        (k("ple.layer_multipliers"), Kv::U64s(sp.mult.clone())),
        (k("ple.head_offsets"), Kv::U64s(sp.offs.clone())),
        (k("ple.head_vocab_sizes"), Kv::U64s(sp.vocab.clone())),
        ("tokenizer.ggml.model".into(), Kv::Str("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Kv::Str("qwen35".into())),
        ("tokenizer.ggml.tokens".into(), Kv::Strs(tokens.clone())),
        ("tokenizer.ggml.merges".into(), Kv::Strs(merges)),
        ("tokenizer.ggml.token_type".into(), Kv::I32s(types)),
        ("tokenizer.ggml.eos_token_id".into(), Kv::U32((tokens.len() - SPECIALS.len() + 2) as u32)),
        ("tokenizer.chat_template".into(), Kv::Str(template.into())),
    ];
    if sp.mtp {
        meta.push((k("nextn_predict_layers"), Kv::U32(1)));
    }
    meta
}

fn write_gguf(meta: &[(String, Kv)], w: &[T], path: &std::path::Path) {
    let mut body = W(Vec::new());
    for (key, v) in meta {
        body.str(key);
        match v {
            Kv::Str(s) => {
                body.u32(8);
                body.str(s);
            }
            Kv::U32(x) => {
                body.u32(4);
                body.u32(*x);
            }
            Kv::U16(x) => {
                body.u32(2);
                body.0.extend(x.to_le_bytes());
            }
            Kv::I32(x) => {
                body.u32(5);
                body.0.extend(x.to_le_bytes());
            }
            Kv::F32(x) => {
                body.u32(6);
                body.0.extend(x.to_le_bytes());
            }
            Kv::I32s(a) => {
                body.u32(9);
                body.u32(5);
                body.u64(a.len() as u64);
                for x in a {
                    body.u32(*x as u32);
                }
            }
            Kv::U64s(a) => {
                body.u32(9);
                body.u32(10);
                body.u64(a.len() as u64);
                for x in a {
                    body.u64(*x);
                }
            }
            Kv::Strs(a) => {
                body.u32(9);
                body.u32(8);
                body.u64(a.len() as u64);
                for s in a {
                    body.str(s);
                }
            }
        }
    }
    let mut h = W(Vec::new());
    h.0.extend(b"GGUF");
    h.u32(3);
    h.u64(w.len() as u64);
    h.u64(meta.len() as u64);
    h.0.extend(&body.0);
    let mut off = 0u64;
    for t in w {
        h.str(&t.name);
        h.u32(t.dims.len() as u32);
        for d in &t.dims {
            h.u64(*d as u64);
        }
        h.u32(0); // F32
        h.u64(off);
        off += (t.data.len() as u64 * 4).div_ceil(32) * 32;
    }
    while h.0.len() % 32 != 0 {
        h.0.push(0);
    }
    for t in w {
        for v in &t.data {
            h.0.extend(v.to_le_bytes());
        }
        while h.0.len() % 32 != 0 {
            h.0.push(0);
        }
    }
    std::fs::write(path, &h.0).unwrap();
}

fn tmp_path(tag: &str) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    std::env::temp_dir().join(format!("buriti-q4x-{}-{}-{tag}.gguf", std::process::id(), N.fetch_add(1, Relaxed)))
}

fn load_model_merged(sp: &Spec, seed: u64, tag: &str, merge: u32) -> (Model, Wts, std::path::PathBuf) {
    let w = make_weights(sp, seed);
    let path = tmp_path(tag);
    write_gguf(&meta_for(sp), &merged_view(sp, &w, merge), &path);
    let m = Model::load_with(&path, false).expect("load the synthetic GGUF");
    (m, Wts(w.into_iter().map(|t| (t.name, t.data)).collect()), path)
}

fn load_model(sp: &Spec, seed: u64, tag: &str) -> (Model, Wts, std::path::PathBuf) {
    load_model_merged(sp, seed, tag, 0)
}

// ------------------------------------------------------------------ naive f64 reference

struct Wts(HashMap<String, Vec<f32>>);
impl Wts {
    fn get(&self, name: &str) -> &[f32] {
        self.0.get(name).unwrap_or_else(|| panic!("{name}"))
    }
}

fn lin(x: &[f64], w: &[f32], rows: usize) -> Vec<f64> {
    let cols = x.len();
    assert_eq!(w.len(), rows * cols);
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum::<f64>()).collect()
}

fn rms_ref(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().enumerate().map(|(i, a)| a / (ms + EPS as f64).sqrt() * w[i] as f64).collect()
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn silu_ref(x: f64) -> f64 {
    x * sig(x)
}
fn round_f16(v: f64) -> f64 {
    crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v as f32)) as f64
}

/// NeoX rotation of the first `n_rot` dimensions at position `pos`.
fn rope_ref(v: &mut [f64], pos: usize, n_rot: usize, theta: f32) {
    let half = n_rot / 2;
    for i in 0..half {
        let ang = pos as f64 * (theta as f64).powf(-(2.0 * i as f64) / n_rot as f64);
        let (s, c) = ang.sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}

/// One hyper-connection module on the `hc` streams `x`: the block input and the inject values.
fn hc_mix_ref(sp: &Spec, w: &Wts, pre: &str, x: &[Vec<f64>], inject: Option<&str>) -> (Vec<f64>, Vec<f64>) {
    let (hc, ne) = (sp.hc, sp.n_embd);
    let norm = w.get(&format!("{pre}_norm.weight"));
    let xn: Vec<Vec<f64>> = (0..hc).map(|s| rms_ref(&x[s], &norm[s * ne..(s + 1) * ne])).collect();
    let flat: Vec<f64> = xn.concat();
    let lo: Vec<f64> = lin(&flat, w.get(&format!("{pre}_down.weight")), sp.hc_lr).iter().map(|v| silu_ref(v / hc as f64)).collect();
    let gate = lin(&lo, w.get(&format!("{pre}_up.weight")), hc * ne);
    let mixed: Vec<f64> = (0..ne).map(|d| (0..hc).map(|s| xn[s][d] * sig(gate[s * ne + d])).sum::<f64>() / hc as f64).collect();
    let inj = match inject {
        Some(name) => lin(&flat, w.get(name), hc).iter().map(|v| v / hc as f64).collect(),
        None => Vec::new(),
    };
    (mixed, inj)
}

fn combine_ref(x: &mut [Vec<f64>], out: &[f64], inject: &[f64]) {
    for (s, xs) in x.iter_mut().enumerate() {
        let wgt = 2.0 * sig(inject[s]);
        for (a, b) in xs.iter_mut().zip(out) {
            *a += b * wgt;
        }
    }
}

struct RefStats {
    /// (token, layer) pairs where the QSA selection really dropped cells
    sparse_picks: usize,
    /// the smallest gap between the last block kept and the first dropped one, relative to the score scale (a fragile selection is a bad test)
    min_margin: f64,
}

/// Logits of the last token, in f64 (K, V and the indexer keys go through f16 as the engine's caches do).
fn ref_logits(sp: &Spec, w: &Wts, tokens: &[u32]) -> (Vec<f64>, RefStats) {
    let (hd, n_head, n_kv, s, hc, ne) = (sp.hd, sp.n_head, sp.n_kv, sp.s, sp.hc, sp.n_embd);
    let group = n_head / n_kv;
    let (key_dim, value_dim) = (s * sp.h_k, s * sp.h_v);
    let conv_dim = 2 * key_dim + value_dim;
    let nt = tokens.len();
    let nvocab = w.get("output.weight").len() / ne;
    let mut stats = RefStats { sparse_picks: 0, min_margin: f64::INFINITY };
    // per-layer histories
    let mut qkv_hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut mstate: Vec<Vec<f64>> = (0..sp.n_layer).map(|_| vec![0.0; sp.h_v * s * s]).collect();
    let mut k_hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut v_hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut raw_hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut ple_hist: Vec<Vec<f64>> = Vec::new();
    let mut last_logits = Vec::new();
    for t in 0..nt {
        let emb_row = &w.get("token_embd.weight")[tokens[t] as usize * ne..(tokens[t] as usize + 1) * ne];
        let mut x: Vec<Vec<f64>> = (0..hc).map(|_| emb_row.iter().map(|&v| v as f64).collect()).collect();
        // the n-gram vector of this token, from the whole token list
        let ple_emb: Vec<f64> = {
            let mut ctx = vec![tokens[t] as u64];
            let mut cut = false;
            for sft in 1..sp.n_gram {
                let p = if t >= sft { Some(tokens[t - sft]) } else { None };
                if p.is_none() || p == Some(sp.eos) {
                    cut = true;
                }
                ctx.push(if cut { sp.eos as u64 } else { p.unwrap() as u64 });
            }
            let table = w.get("per_layer_token_embd.weight");
            let mut e = Vec::new();
            for n in 2..=sp.n_gram {
                let mut mixed = ctx[0].wrapping_mul(sp.mult[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(sp.mult[j]);
                }
                for g in 0..sp.per_gram {
                    let h = (n - 2) * sp.per_gram + g;
                    let row = (mixed % sp.vocab[h] + sp.offs[h]) as usize;
                    e.extend(table[row * sp.ple_hd..(row + 1) * sp.ple_hd].iter().map(|&v| v as f64));
                }
            }
            e
        };
        for li in 0..sp.n_layer {
            let p = |x: &str| format!("blk.{li}.{x}");
            if li == sp.ple_layer {
                let key = lin(&ple_emb, w.get(&p("ple_key.weight")), hc * ne);
                let value = lin(&ple_emb, w.get(&p("ple_value.weight")), ne);
                let nk = w.get(&p("ple_norm_key.weight"));
                let nq = w.get(&p("ple_norm_query.weight"));
                let nc = w.get(&p("ple_norm_conv.weight"));
                let mut gated: Vec<f64> = Vec::new();
                for st in 0..hc {
                    let kn = rms_ref(&key[st * ne..(st + 1) * ne], &nk[st * ne..(st + 1) * ne]);
                    let qn = rms_ref(&x[st], &nq[st * ne..(st + 1) * ne]);
                    let a = kn.iter().zip(&qn).map(|(a, b)| a * b).sum::<f64>() / (ne as f64).sqrt();
                    let gate = sig(a.signum() * if a == 0.0 { 0.0 } else { a.abs().max(1e-6).sqrt() });
                    gated.extend(value.iter().map(|v| v * gate));
                }
                let mut normalized = Vec::new();
                for st in 0..hc {
                    normalized.extend(rms_ref(&gated[st * ne..(st + 1) * ne], &nc[st * ne..(st + 1) * ne]));
                }
                ple_hist.push(normalized);
                let cw = w.get(&p("ple_conv1d.weight"));
                let kern = sp.ple_kern;
                for st in 0..hc {
                    for d in 0..ne {
                        let c = st * ne + d;
                        let mut acc = 0.0;
                        for k in 0..kern {
                            let lag = (kern - 1 - k) * sp.n_gram;
                            if t >= lag {
                                acc += cw[c * kern + k] as f64 * ple_hist[t - lag][c];
                            }
                        }
                        x[st][d] += gated[c] + silu_ref(acc);
                    }
                }
            }
            // ---- the mixer
            let (mixed, inj) = hc_mix_ref(sp, w, &p("hc_attn"), &x, Some(p("hc_attn_inject.weight").as_str()));
            let block: Vec<f64> = if is_lin(sp, li) {
                let qkv = lin(&mixed, w.get(&p("attn_qkv.weight")), conv_dim);
                let z = lin(&mixed, w.get(&p("attn_gate.weight")), value_dim);
                let braw = lin(&mixed, w.get(&p("ssm_beta.weight")), sp.h_v);
                let araw = lin(&mixed, w.get(&p("ssm_alpha.weight")), sp.h_v);
                qkv_hist[li].push(qkv);
                let cw = w.get(&p("ssm_conv1d.weight"));
                let ck = sp.conv_k;
                let mut cv = vec![0.0f64; conv_dim];
                for ch in 0..conv_dim {
                    let mut acc = 0.0;
                    for tap in 0..ck {
                        let lag = ck - 1 - tap;
                        if t >= lag {
                            acc += cw[ch * ck + tap] as f64 * qkv_hist[li][t - lag][ch];
                        }
                    }
                    cv[ch] = silu_ref(acc);
                }
                // L2 norm of q and k per head
                let l2 = |v: &[f64]| {
                    let n = (v.iter().map(|a| a * a).sum::<f64>() + EPS as f64).sqrt();
                    v.iter().map(|a| a / n).collect::<Vec<f64>>()
                };
                let dt = w.get(&p("ssm_dt.bias"));
                let aa = w.get(&p("ssm_a"));
                let nw = w.get(&p("ssm_norm.weight"));
                let mut core = vec![0.0f64; value_dim];
                for h in 0..sp.h_v {
                    let kh = h % sp.h_k;
                    let qh = l2(&cv[kh * s..(kh + 1) * s]);
                    let kvec = l2(&cv[key_dim + kh * s..key_dim + (kh + 1) * s]);
                    let vh = &cv[2 * key_dim + h * s..2 * key_dim + (h + 1) * s];
                    let a = araw[h] + dt[h] as f64;
                    let sp_ = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
                    let g = sp_ * aa[h] as f64;
                    let beta = sig(braw[h]);
                    let m = &mut mstate[li][h * s * s..(h + 1) * s * s];
                    for e in m.iter_mut() {
                        *e *= g.exp();
                    }
                    let mut out = vec![0.0f64; s];
                    for j in 0..s {
                        let dot: f64 = (0..s).map(|i| m[j * s + i] * kvec[i]).sum();
                        let d = (vh[j] - dot) * beta;
                        for i in 0..s {
                            m[j * s + i] += d * kvec[i];
                        }
                        out[j] = (0..s).map(|i| m[j * s + i] * qh[i]).sum::<f64>() / (s as f64).sqrt();
                    }
                    let nrm = rms_ref(&out, nw);
                    for j in 0..s {
                        core[h * s + j] = nrm[j] * sig(z[h * s + j]);
                    }
                }
                lin(&core, w.get(&p("ssm_out.weight")), ne)
            } else {
                let qf = lin(&mixed, w.get(&p("attn_q.weight")), 2 * n_head * hd);
                let kf = lin(&mixed, w.get(&p("attn_k.weight")), n_kv * hd);
                let vf = lin(&mixed, w.get(&p("attn_v.weight")), n_kv * hd);
                let (qn, kn) = (w.get(&p("attn_q_norm.weight")), w.get(&p("attn_k_norm.weight")));
                let mut qs: Vec<Vec<f64>> = Vec::new();
                for h in 0..n_head {
                    let mut q = rms_ref(&qf[h * 2 * hd..h * 2 * hd + hd], qn);
                    rope_ref(&mut q, t, sp.n_rot, sp.theta);
                    qs.push(q);
                }
                let mut kk = Vec::new();
                for h in 0..n_kv {
                    let mut k = rms_ref(&kf[h * hd..(h + 1) * hd], kn);
                    rope_ref(&mut k, t, sp.n_rot, sp.theta);
                    kk.extend(k.iter().map(|&v| round_f16(v)));
                }
                k_hist[li].push(kk);
                v_hist[li].push(vf.iter().map(|&v| round_f16(v)).collect());
                // which positions this query reads
                let mut positions: Vec<usize> = (0..=t).collect();
                if sp.ratios[li] > 0 {
                    let (idim, nih, kp) = (sp.idx_dim, sp.idx_heads, sp.kpool);
                    let kraw = lin(&mixed, w.get(&p("indexer.k_proj.weight")), idim);
                    raw_hist[li].push(kraw.iter().map(|&v| round_f16(v)).collect());
                    let nv = (t + 1) / kp;
                    let n_top = sp.top_k / kp;
                    if nv > n_top {
                        let qi = lin(&mixed, w.get(&p("indexer.q_proj.weight")), nih * idim);
                        let qnw = w.get(&p("indexer.q_norm.weight"));
                        let knw = w.get(&p("indexer.k_norm.weight"));
                        let qh: Vec<Vec<f64>> = (0..nih)
                            .map(|h| {
                                let mut q = rms_ref(&qi[h * idim..(h + 1) * idim], qnw);
                                rope_ref(&mut q, t, sp.n_rot, sp.theta);
                                q
                            })
                            .collect();
                        let mut scores = Vec::new();
                        for b in 0..nv {
                            let mut mean = vec![0.0f64; idim];
                            for k in 0..kp {
                                for (m, r) in mean.iter_mut().zip(&raw_hist[li][b * kp + k]) {
                                    *m += r / kp as f64;
                                }
                            }
                            let mut pk = rms_ref(&mean, knw);
                            rope_ref(&mut pk, b * kp, sp.n_rot, sp.theta);
                            let pk: Vec<f64> = pk.iter().map(|&v| round_f16(v)).collect();
                            let sc: f64 = qh.iter().map(|q| q.iter().zip(&pk).map(|(a, b)| a * b).sum::<f64>().max(0.0) / (idim as f64).sqrt()).sum();
                            scores.push((b, sc));
                        }
                        scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                        let scale = scores[0].1.abs().max(1e-9);
                        // a tie at exactly 0 (every head rectified to zero) is decided by the lower block index in both engines: not fragile
                        if scores[n_top - 1].1 > 0.0 {
                            stats.min_margin = stats.min_margin.min((scores[n_top - 1].1 - scores[n_top].1) / scale);
                        }
                        let mut keep: Vec<usize> = scores[..n_top].iter().map(|e| e.0).collect();
                        keep.sort_unstable();
                        positions = keep.iter().flat_map(|&b| (0..kp).map(move |k| b * kp + k)).collect();
                        positions.extend(((t + 1) / kp * kp)..=t);
                        stats.sparse_picks += 1;
                    }
                }
                let mut att = vec![0.0f64; n_head * hd];
                for h in 0..n_head {
                    let g = h / group;
                    let mut sc: Vec<f64> = positions.iter().map(|&p| qs[h].iter().zip(&k_hist[li][p][g * hd..(g + 1) * hd]).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    sc.iter_mut().for_each(|v| *v = (*v - mx).exp());
                    let sum: f64 = sc.iter().sum();
                    for (pi, &p) in positions.iter().enumerate() {
                        for d in 0..hd {
                            att[h * hd + d] += sc[pi] / sum * v_hist[li][p][g * hd + d];
                        }
                    }
                    for d in 0..hd {
                        att[h * hd + d] *= sig(qf[h * 2 * hd + hd + d]);
                    }
                }
                lin(&att, w.get(&p("attn_output.weight")), ne)
            };
            combine_ref(&mut x, &block, &inj);
            // ---- the FFN
            let (mixed, inj) = hc_mix_ref(sp, w, &p("hc_ffn"), &x, Some(p("hc_ffn_inject.weight").as_str()));
            let logits = lin(&mixed, w.get(&p("ffn_gate_inp.weight")), sp.ne);
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
            let sum: f64 = ex.iter().sum();
            let mut order: Vec<usize> = (0..sp.ne).collect();
            order.sort_by(|&a, &b| ex[b].total_cmp(&ex[a]).then(a.cmp(&b)));
            let top: Vec<usize> = order[..sp.nu].to_vec();
            let tsum: f64 = top.iter().map(|&e| ex[e] / sum).sum();
            let (gx, ux, dx) = (w.get(&p("ffn_gate_exps.weight")), w.get(&p("ffn_up_exps.weight")), w.get(&p("ffn_down_exps.weight")));
            let mut ffn = vec![0.0f64; ne];
            for &e in &top {
                let g = lin(&mixed, &gx[e * sp.fe * ne..(e + 1) * sp.fe * ne], sp.fe);
                let u = lin(&mixed, &ux[e * sp.fe * ne..(e + 1) * sp.fe * ne], sp.fe);
                let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu_ref(*g) * u).collect();
                let d = lin(&a, &dx[e * ne * sp.fe..(e + 1) * ne * sp.fe], ne);
                for (o, v) in ffn.iter_mut().zip(&d) {
                    *o += v * (ex[e] / sum / tsum);
                }
            }
            let g = lin(&mixed, w.get(&p("ffn_gate_shexp.weight")), sp.fsh);
            let u = lin(&mixed, w.get(&p("ffn_up_shexp.weight")), sp.fsh);
            let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| silu_ref(*g) * u).collect();
            let sh = lin(&a, w.get(&p("ffn_down_shexp.weight")), ne);
            let sg = sig(w.get(&p("ffn_gate_inp_shexp.weight")).iter().zip(&mixed).map(|(a, b)| *a as f64 * b).sum::<f64>());
            for (o, v) in ffn.iter_mut().zip(&sh) {
                *o += v * sg;
            }
            combine_ref(&mut x, &ffn, &inj);
        }
        if t == nt - 1 {
            let (mixed, _) = hc_mix_ref(sp, w, "output_hc", &x, None);
            last_logits = lin(&mixed, w.get("output.weight"), nvocab);
        }
    }
    (last_logits, stats)
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 250 + 1).collect()
}

/// Largest difference between the engine's logits (token by token AND in batches) and the reference.
fn engine_vs_ref(sp: &Spec, seed: u64, tk: &[u32], plant: u32) -> (f64, f64, f64, RefStats) {
    let (m, w, path) = load_model(sp, seed, "ref");
    let (want, stats) = ref_logits(sp, &w, tk);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    PLANT.store(plant, Relaxed);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    let n = tk.len();
    for chunk in [5usize, 4, n - 9] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == n);
        i += chunk;
    }
    PLANT.store(0, Relaxed);
    let diff = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    let r = (diff(&a.logits), diff(&b.logits), scale, stats);
    drop(m);
    let _ = std::fs::remove_file(&path);
    r
}

fn tol(scale: f64) -> f64 {
    3e-3 * scale.max(1.0)
}

/// A token list with an end-of-text marker one place before the last token (so the n-gram window of the last token is cut).
fn toks_eos(n: usize, seed: u32) -> Vec<u32> {
    let mut t = toks(n, seed);
    t[n - 2] = EOS_PLE;
    t[3] = EOS_PLE;
    t
}

#[test]
fn matches_naive_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // dense QSA (the selection keeps every cell) and the 2-gram shape
    for (sp, seed, n) in [(small(2048), 3u64, 14usize), (other(), 5, 13)] {
        let (a, b, scale, _) = engine_vs_ref(&sp, seed, &toks_eos(n, seed as u32), 0);
        eprintln!("reference: token-by-token diff {a:.2e}, batch diff {b:.2e}, logits scale {scale:.2}");
        assert!(a < tol(scale) && b < tol(scale), "the engine differs from the naive reference ({a:.3e} / {b:.3e}, scale {scale})");
    }
}

/// With `top_k = 8` (two blocks of four) and 40 tokens the QSA layers really drop cells.
#[test]
fn qsa_selection_matches_the_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = small(8);
    let mut seen = 0;
    for seed in [3u64, 9, 12] {
        let (a, b, scale, st) = engine_vs_ref(&sp, seed, &toks_eos(40, seed as u32), 0);
        eprintln!("seed {seed}: diff {a:.2e} / {b:.2e}, scale {scale:.2}, sparse picks {}, min margin {:.2e}", st.sparse_picks, st.min_margin);
        assert!(st.sparse_picks > 20, "the selection must really drop cells in this test");
        assert!(st.min_margin > 1e-4, "seed {seed}: a selection decided by less than 1e-4 of the score scale is too fragile for a test: change the seed");
        assert!(a < tol(scale) && b < tol(scale), "seed {seed}: the engine differs from the reference ({a:.3e} / {b:.3e}, scale {scale})");
        seen += 1;
    }
    assert_eq!(seen, 3);
}

/// The dense shortcut (at most `top_k / kpool` complete blocks) equals the full selection: with `top_k = 2048` and with `top_k = 160`
/// (40 blocks) the same 40-token run keeps every cell, so the logits are the same.
#[test]
fn the_dense_shortcut_equals_a_selection_that_keeps_everything() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let run = |top_k: usize| {
        let sp = small(top_k);
        let (m, _w, path) = load_model(&sp, 4, "dense");
        let tk = toks(40, 4);
        let mut a = m.new_session(64);
        m.forward_batch(&mut a, &tk, 0, true);
        let r = a.logits.clone();
        let _ = std::fs::remove_file(&path);
        r
    };
    let (full, big) = (run(2048), run(160));
    assert_eq!(full.len(), big.len());
    // top_k = 160 means 40 blocks, and a query of rank 39 sees 9 complete blocks: dense again; both are the same code path, so compare the picks too
    assert!(full.iter().zip(&big).all(|(a, b)| a.to_bits() == b.to_bits()));
    // and the selection function itself: nothing dropped up to the budget, ascending cells, the tail always present beyond it
    let score = |b: usize| -> f32 { ((b * 7919) % 13) as f32 };
    assert!(qsa_select(2050, 4, 2048, &score).is_none(), "2051 tokens: 512 complete blocks before the last one, nothing dropped");
    let pick = qsa_select(2051, 4, 2048, &score).expect("513 complete blocks: the selection drops one");
    assert_eq!(pick.len(), 512 * 4);
    assert!(pick.windows(2).all(|w| w[0] < w[1]));
    let pick = qsa_select(2054, 4, 2048, &score).unwrap();
    assert_eq!(pick.len(), 512 * 4 + 3);
    assert_eq!(&pick[pick.len() - 3..], &[2052, 2053, 2054], "the incomplete block of the query is always read");
}

#[test]
fn planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // (id, what, selection test?)
    let cases: [(u32, &str, bool); 13] = [
        (1, "n-gram hash: the multipliers shifted by one", false),
        (2, "shared expert dropped", false),
        (3, "shared expert gate ignored", false),
        (4, "QSA keeps the worst blocks", true),
        (5, "QSA drops the tail of the query's own block", true),
        (6, "hyper-connection scatter weight sigmoid instead of 2*sigmoid", false),
        (7, "hyper-connection: no 1/hc scale", false),
        (8, "Gated DeltaNet output gate silu instead of sigmoid", false),
        (9, "n-gram gate: the sign is dropped", false),
        (10, "n-gram convolution: dilation 1 instead of the n-gram size", false),
        (11, "n-gram window: an end-of-text token does not cut", false),
        (12, "pooled key rotated to the last cell of the block", true),
        (13, "indexer score without the rectifier", true),
    ];
    let mut missed = Vec::new();
    for (id, what, sel) in cases {
        let (sp, n) = if sel { (small(8), 40usize) } else { (small(2048), 14) };
        let tk = toks_eos(n, 3);
        let (a, b, scale, _) = engine_vs_ref(&sp, 3, &tk, id);
        let caught = a > tol(scale) || b > tol(scale);
        eprintln!("defect {id} ({what}): diff {a:.2e} / {b:.2e} (tolerance {:.2e}) -> {}", tol(scale), if caught { "caught" } else { "NOT caught" });
        if !caught {
            missed.push(format!("{id}: {what}"));
        }
    }
    assert!(missed.is_empty(), "defects NOT detected: {missed:?}");
}

// ------------------------------------------------------------------ strict equality

fn strict_batch_check(sp: &Spec, ntok: usize) -> (bool, bool, bool, bool) {
    let (m, _w, path) = load_model(sp, 21, "batch");
    let tk = toks_eos(ntok, 3);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [8usize, 3, ntok - 11] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    let logits_eq = a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits());
    let kv = sp.n_kv * sp.hd;
    let kv_eq = (0..sp.n_layer).all(|l| a.k[l].len() == b.k[l].len() && (a.k[l].is_empty() || (a.k[l][..ntok * kv] == b.k[l][..ntok * kv] && a.v[l][..ntok * kv] == b.v[l][..ntok * kv])));
    let ix_eq = (0..sp.n_layer).all(|l| a.ix[l].len() == b.ix[l].len() && a.ix[l] == b.ix[l]);
    let state_eq = a.rec.as_ref().unwrap().bytes() == b.rec.as_ref().unwrap().bytes();
    drop(m);
    let _ = std::fs::remove_file(&path);
    (logits_eq, kv_eq, ix_eq, state_eq)
}

#[test]
fn batch_equals_sequential_strict() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, n) in [(small(2048), 21usize), (small(8), 30), (other(), 17)] {
        let (l, kv, ix, st) = strict_batch_check(&sp, n);
        assert!(l, "batch logits differ (bit by bit) from token by token");
        assert!(kv, "batch KV bytes differ from token by token");
        assert!(ix, "batch indexer bytes differ from token by token");
        assert!(st, "batch recurrent-state bytes differ from token by token");
    }
}

#[test]
fn batch_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (id, what) in [(14, "different summation order of the hyper-connection streams, batch only"), (15, "the n-gram window is not updated"), (16, "the n-gram convolution history is not updated")] {
        PLANT.store(id, Relaxed);
        let (l, kv, ix, st) = strict_batch_check(&small(2048), 21);
        PLANT.store(0, Relaxed);
        eprintln!("defect {id} ({what}): logits equal={l}, KV equal={kv}, indexer equal={ix}, state equal={st}");
        assert!(!(l && kv && ix && st), "the defect '{what}' was NOT detected by the strict equality");
    }
}

/// The state follows the session: continuing from another position is refused loudly, never computed silently.
#[test]
#[should_panic(expected = "recurrent state is at position")]
fn a_call_that_does_not_continue_from_the_state_panics() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(&small(2048), 5, "gap");
    let mut s = m.new_session(64);
    m.forward(&mut s, 5, 0, false);
    let _ = std::fs::remove_file(&path);
    m.forward(&mut s, 6, 3, false);
}

// ------------------------------------------------------------------ loader

#[test]
fn merged_tensor_layouts_load_and_give_the_same_numbers() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = small(2048);
    let tk = toks_eos(16, 7);
    let run = |merge: u32| {
        let (m, _w, path) = load_model_merged(&sp, 8, "merged", merge);
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, &tk, 0, true);
        let r = s.logits.clone();
        let _ = std::fs::remove_file(&path);
        r
    };
    let plain = run(0);
    assert!(plain.iter().all(|v| v.is_finite()));
    for merge in [M_HC, M_QKV, M_BA, M_GU, M_HC | M_QKV | M_BA | M_GU] {
        let got = run(merge);
        assert!(plain.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "merged layout {merge:#x} gives other numbers than the separate tensors");
    }
}

#[test]
fn rejects_inconsistent_hyperparameters() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = small(2048);
    let w = make_weights(&sp, 3);
    let try_meta = |what: &str, edit: &dyn Fn(&mut Vec<(String, Kv)>)| {
        let mut meta = meta_for(&sp);
        edit(&mut meta);
        let path = tmp_path("bad");
        write_gguf(&meta, &w, &path);
        let r = Model::load_with(&path, false);
        let _ = std::fs::remove_file(&path);
        assert!(r.is_err(), "{what}: the loader accepted it");
    };
    let set = |meta: &mut Vec<(String, Kv)>, k: &str, v: Kv| {
        meta.retain(|(x, _)| x != &format!("qwen4exp.{k}"));
        meta.push((format!("qwen4exp.{k}"), v));
    };
    try_meta("sections that do not add up", &|m| set(m, "rope.dimension_sections", Kv::I32s(vec![1, 1, 1, 0])));
    try_meta("the 4th section used", &|m| set(m, "rope.dimension_sections", Kv::I32s(vec![2, 1, 1, 1])));
    try_meta("one stream", &|m| set(m, "hyper_connection.count", Kv::U32(1)));
    try_meta("a compress ratio that does not divide the budget", &|m| set(m, "attention.indexer.top_k", Kv::U32(10)));
    try_meta("two different compress ratios", &|m| set(m, "attention.compress_ratios", Kv::I32s(vec![0, 0, 0, 4, 0, 0, 0, 8])));
    try_meta("a QSA layer that is a linear layer", &|m| set(m, "attention.compress_ratios", Kv::I32s(vec![0, 0, 4, 4, 0, 0, 0, 4])));
    try_meta("two n-gram layers", &|m| set(m, "ple.layers", Kv::I32s(vec![1, 5])));
    try_meta("n-gram heads that do not add up to the width", &|m| set(m, "embedding_length_per_layer_input", Kv::U32(9)));
    try_meta("a missing multiplier", &|m| set(m, "ple.layer_multipliers", Kv::U64s(vec![REAL_MULT[0], REAL_MULT[1]])));
    try_meta("a head range past the table", &|m| set(m, "ple.head_vocab_sizes", Kv::U64s(vec![11, 13, 17, 1000])));
    try_meta("a routing scale", &|m| set(m, "expert_weights_scale", Kv::F32(2.5)));
    try_meta("more experts used than exist", &|m| set(m, "expert_used_count", Kv::U32(9)));
    // a missing tensor is an error naming it
    let mut cut: Vec<T> = make_weights(&sp, 3);
    cut.retain(|t| t.name != "blk.2.ssm_out.weight");
    let path = tmp_path("cut");
    write_gguf(&meta_for(&sp), &cut, &path);
    let r = Model::load_with(&path, false);
    let _ = std::fs::remove_file(&path);
    assert!(r.err().is_some_and(|e| e.contains("blk.2.ssm_out.weight")), "a missing tensor must be named");
}

// ------------------------------------------------------------------ chat template and tokenizer

#[test]
fn chat_prompt_follows_the_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(&small(2048), 3, "chat");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    const X: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
    // thinking on (the default): the reasoning sentence heads the system block; two leading system messages are merged
    let ids = m.tok.chat_prompt(&[msg("system", "  S \n"), msg("developer", " D "), msg("user", " hello "), msg("assistant", "<think>why</think>\n\nans"), msg("user", "q")]);
    let text = m.tok.render_all(&ids);
    assert_eq!(text, format!("<|im_start|>system\n{X}\n\nS\nD<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\nwhy\n</think>\n\nans<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    assert_eq!(*ids.first().unwrap(), m.tok.lookup_text("<|im_start|>").unwrap(), "the role marker is the special token");
    // no system message: the block is the sentence alone; an old assistant message without reasoning keeps an empty think block
    let text = m.tok.render_all(&m.tok.chat_prompt(&[msg("user", "a"), msg("assistant", "b"), msg("user", "c")]));
    assert_eq!(text, format!("<|im_start|>system\n{X}<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    // thinking off: no sentence, an empty think block closes the prompt
    let text = m.tok.render_all(&m.tok.chat_prompt_think(&[msg("user", "a")], None, false));
    assert_eq!(text, "<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    let text = m.tok.render_all(&m.tok.chat_prompt_think(&[msg("system", "S"), msg("user", "a")], None, false));
    assert!(text.starts_with("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\na"), "{text}");
    // tools are refused rather than guessed
    assert!(m.tok.thinking_switch());
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ state reuse across requests

use crate::native::{reusable_prefix, run, Bytes, Kind, Sampling, Stops};
use tokio::sync::mpsc;

fn greedy() -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
}

fn go(model: &Model, sess: &mut Session, prompt: &[u32], max_new: usize) -> String {
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(model, sess, prompt.to_vec(), max_new, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    crate::native::norm_cached(out)
}

/// `prev` then `next` in the SAME session (with reuse, and optionally a checkpoint ring) against `next` in a fresh session. Returns the
/// tokens reused. Reusing must change nothing: the text, the tokens, the logits, the KV, the indexer and the state bytes (the n-gram
/// window and its convolution history included).
fn check_case(m: &Model, name: &str, prev: &[u32], next: &[u32], ring: Option<(usize, usize)>) -> usize {
    let ctx = 96;
    let mut fresh = m.new_session(ctx);
    let want = go(m, &mut fresh, next, 4);
    let mut reused = m.new_session(ctx);
    if let Some((stride, slots)) = ring {
        reused.rec.as_mut().unwrap().set_ring(stride, slots);
    }
    go(m, &mut reused, prev, 4);
    let kept = reusable_prefix(&mut reused, next, false, None);
    let got = go(m, &mut reused, next, 4);
    assert_eq!(got, want, "{name}: the text sent to the client differs with reuse");
    assert_eq!(reused.tokens, fresh.tokens, "{name}: tokens differ");
    assert_eq!(reused.logits, fresh.logits, "{name}: logits differ with reuse (strict equality)");
    assert_eq!(reused.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "{name}: recurrent state (n-gram window and history included) differs with reuse");
    let kv = m.cfg.n_kv * m.cfg.head_dim;
    let n = reused.tokens.len() * kv;
    for l in 0..m.cfg.n_layer {
        if !reused.k[l].is_empty() {
            assert!(reused.k[l][..n] == fresh.k[l][..n] && reused.v[l][..n] == fresh.v[l][..n], "{name}: KV of layer {l} differs with reuse");
            let row = 2 * 16;
            assert!(reused.ix[l][..reused.tokens.len() * row] == fresh.ix[l][..reused.tokens.len() * row], "{name}: indexer cache of layer {l} differs with reuse");
        }
    }
    kept
}

#[test]
fn reuse_equals_full_prefill() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = small(2048);
    let (m, _w, path) = load_model(&sp, 11, "reuse");
    let a = toks_eos(30, 5);
    let mut append = a.clone();
    append.extend(toks(8, 9));
    let mut middle = a[..12].to_vec();
    middle.extend(toks(10, 17));
    let shorter = a[..9].to_vec();
    let mut disjoint = toks(20, 23);
    disjoint[0] = a[0] % 200 + 3;
    // appending: the checkpoint (30 - 1 tokens) is reused
    assert_eq!(check_case(&m, "append", &a, &append, None), 29);
    // identical prompt: the checkpoint again (the last token is recomputed)
    assert_eq!(check_case(&m, "identical", &a, &a, None), 29);
    // edits before the checkpoint, a shorter prompt and a disjoint one: nothing can be kept (the state cannot be cut)
    assert_eq!(check_case(&m, "edit-middle", &a, &middle, None), 0);
    assert_eq!(check_case(&m, "shorter", &a, &shorter, None), 0);
    assert_eq!(check_case(&m, "disjoint", &a, &disjoint, None), 0);
    // with a ring (a snapshot every 8 positions): an edit at 19 restores the snapshot at 16 and replays 3 tokens
    let mut edit = a[..19].to_vec();
    edit.extend(toks(9, 41));
    assert_eq!(check_case(&m, "ring-edit", &a, &edit, Some((8, 4))), 16);
    drop(m);
    let _ = std::fs::remove_file(&path);
}

/// The planted defects of the state (n-gram window and convolution history) must break `reuse_equals_full_prefill`'s checks.
#[test]
fn planted_state_bugs_are_caught_by_reuse() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = small(2048);
    let (m, _w, path) = load_model(&sp, 11, "reuse-bug");
    let a = toks_eos(30, 5);
    let mut append = a.clone();
    append.extend(toks(8, 9));
    for (id, what) in [(15, "the n-gram window is not updated"), (16, "the n-gram convolution history is not updated")] {
        PLANT.store(id, Relaxed);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case(&m, "append", &a, &append, None)));
        PLANT.store(0, Relaxed);
        eprintln!("defect {id} ({what}): {}", if r.is_err() { "caught" } else { "NOT caught" });
        assert!(r.is_err(), "defect '{what}' was NOT detected by the reuse check");
    }
    // the state of qwen35.rs: a state restored from a snapshot that lost its auxiliary vectors (zeroed but claiming the position) must be caught
    super::super::qwen35::PLANT.store(34, Relaxed);
    let mut edit = a[..19].to_vec();
    edit.extend(toks(9, 41));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case(&m, "ring-edit", &a, &edit, Some((8, 4)))));
    super::super::qwen35::PLANT.store(0, Relaxed);
    assert!(r.is_err(), "a zeroed ring snapshot was NOT detected (the auxiliary state would be wrong)");
    drop(m);
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ the n-gram hash alone

/// The hash against the values written out by hand for a tiny table (no engine involved): a 3-gram of tokens (5, 6, 7), the real
/// multipliers, an end-of-text token that cuts the window, and a missing predecessor.
#[test]
fn n_gram_rows_follow_the_hash() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = small(2048);
    let (m, _w, path) = load_model(&sp, 3, "hash");
    let pg = m.q4x.as_ref().unwrap().ple.as_ref().unwrap();
    let by_hand = |ctx: [u64; 3], n: usize, h: usize| -> usize {
        let mut mixed = ctx[0].wrapping_mul(REAL_MULT[0]);
        for j in 1..n {
            mixed ^= ctx[j].wrapping_mul(REAL_MULT[j]);
        }
        (mixed % sp.vocab[h] + sp.offs[h]) as usize
    };
    let fresh = vec![0.0f32; 3];
    // tokens 5, 6, 7 from the start of a sequence: token 7 sees (7, 6, 5); token 5 sees (5, EOS, EOS); token 6 sees (6, 5, EOS)
    let rows = ple_rows(pg, &[5, 6, 7], &fresh);
    let e = EOS_PLE as u64;
    let want = |ctx: [u64; 3]| -> Vec<usize> { vec![by_hand(ctx, 2, 0), by_hand(ctx, 2, 1), by_hand(ctx, 3, 2), by_hand(ctx, 3, 3)] };
    assert_eq!(&rows[0..4], &want([5, e, e])[..]);
    assert_eq!(&rows[4..8], &want([6, 5, e])[..]);
    assert_eq!(&rows[8..12], &want([7, 6, 5])[..]);
    // the window of an earlier batch: [count = 2, newest, before] makes token 8 see (8, 7, 6)
    let rows = ple_rows(pg, &[8], &[2.0, 7.0, 6.0]);
    assert_eq!(&rows[0..4], &want([8, 7, 6])[..]);
    // an end-of-text before the token cuts everything at or before it: (9, EOS, EOS)
    let rows = ple_rows(pg, &[9], &[2.0, EOS_PLE as f32, 6.0]);
    assert_eq!(&rows[0..4], &want([9, e, e])[..]);
    // the token itself being end-of-text does not cut its own context
    let rows = ple_rows(pg, &[EOS_PLE], &[2.0, 7.0, 6.0]);
    assert_eq!(&rows[0..4], &want([e, 7, 6])[..]);
    // the window after a batch: newest first, with the count
    assert_eq!(ple_window_after(pg, &[1, 2, 3], &fresh), vec![2.0, 3.0, 2.0]);
    assert_eq!(ple_window_after(pg, &[4], &[2.0, 3.0, 2.0]), vec![2.0, 4.0, 3.0]);
    assert_eq!(ple_window_after(pg, &[4], &fresh), vec![1.0, 4.0, 0.0]);
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ the real files (ignored: they need the data of the research folder)

/// Weights of a GGUF file as f32, for the reference: every tensor dequantized row by row.
fn wts_from_gguf(path: &str) -> (Wts, Spec) {
    let g = Gguf::open(std::path::Path::new(path)).expect("open");
    let mut map = HashMap::new();
    for (name, info) in &g.tensors {
        let t = load_tensor(&g, name).expect("tensor");
        let mut data = vec![0.0f32; t.rows * t.cols];
        for r in 0..t.rows {
            dequant_row(t.dtype, t.row(&g.mmap[..], r), &mut data[r * t.cols..(r + 1) * t.cols]);
        }
        let _ = info;
        map.insert(name.clone(), data);
    }
    let u = |k: &str| g.u64(&format!("qwen4exp.{k}")).unwrap() as usize;
    let arr = |k: &str| -> Vec<u64> { g.meta.get(&format!("qwen4exp.{k}")).and_then(Value::as_arr).unwrap().iter().map(|x| x.as_u64().unwrap()).collect() };
    let ratios: Vec<usize> = arr("attention.compress_ratios").into_iter().map(|x| x as usize).collect();
    let sp = Spec {
        n_layer: u("block_count"),
        n_embd: u("embedding_length"),
        n_head: u("attention.head_count"),
        n_kv: u("attention.head_count_kv"),
        hd: u("attention.key_length"),
        n_rot: u("rope.dimension_count"),
        theta: g.f64("qwen4exp.rope.freq_base").unwrap() as f32,
        s: u("ssm.state_size"),
        h_k: u("ssm.group_count"),
        h_v: u("ssm.time_step_rank"),
        conv_k: u("ssm.conv_kernel"),
        interval: u("full_attention_interval"),
        ne: u("expert_count"),
        nu: u("expert_used_count"),
        fe: u("expert_feed_forward_length"),
        fsh: u("expert_shared_feed_forward_length"),
        hc: u("hyper_connection.count"),
        hc_lr: u("hyper_connection.low_rank"),
        idx_heads: u("attention.indexer.head_count"),
        idx_dim: u("attention.indexer.key_length"),
        top_k: u("attention.indexer.top_k"),
        kpool: *ratios.iter().find(|&&r| r > 0).unwrap_or(&4),
        ratios,
        n_gram: u("ple.ngram_size"),
        per_gram: u("ple.heads_per_ngram"),
        ple_kern: u("ple.conv_kernel"),
        ple_layer: arr("ple.layers")[0] as usize,
        ple_hd: u("embedding_length_per_layer_input"),
        mult: arr("ple.layer_multipliers"),
        offs: arr("ple.head_offsets"),
        vocab: arr("ple.head_vocab_sizes"),
        eos: u("ple.eos_token_id") as u32,
        mtp: false,
    };
    (Wts(map), sp)
}

/// The 207 M random-weight model `Lynxpda/micro-qwen4exp` (F16 file): load, finite deterministic logits equal to the f64 reference of the
/// same weights (dequantized from the file), and a greedy run. The text of a random-weight model is gibberish; this proves the loader
/// and the forward pass on the real tensor names and shapes (the 12-layer trunk, 768-wide, 8 experts, QSA with the real 4 x 128 indexer).
/// `BURITI_Q4X_MICRO=<path of micro-qwen4exp-realqsa.gguf>`. Takes the model mutex of the research folder by hand (see the report).
#[test]
#[ignore]
fn micro_model_real_file_check() {
    let path = std::env::var("BURITI_Q4X_MICRO").expect("BURITI_Q4X_MICRO=<micro-qwen4exp-realqsa.gguf>");
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t0 = std::time::Instant::now();
    let m = Model::load_with(std::path::Path::new(&path), false).expect("load the micro model");
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let q = m.q4x.as_ref().expect("qwen4exp");
    assert_eq!(q.layers.len(), 12);
    // a prompt of ids inside the dummy vocabulary (t0..t32767), one end-of-text id (1) in the middle
    let tk: Vec<u32> = vec![5, 17, 1000, 22, 3, 1, 9, 31000, 40, 41, 42, 7, 8, 9, 10, 11, 12, 13];
    let mut s1 = m.new_session(64);
    m.forward_batch(&mut s1, &tk, 0, true);
    let mut s2 = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut s2, t, i, i == tk.len() - 1);
    }
    assert!(s1.logits.iter().all(|v| v.is_finite()), "non-finite logits");
    assert!(s1.logits.iter().zip(&s2.logits).all(|(a, b)| a.to_bits() == b.to_bits()), "batch and token by token differ on the real file");
    let mut s3 = m.new_session(64);
    m.forward_batch(&mut s3, &tk, 0, true);
    assert!(s1.logits.iter().zip(&s3.logits).all(|(a, b)| a.to_bits() == b.to_bits()), "not deterministic");
    let top = |l: &[f32]| -> Vec<(usize, f32)> {
        let mut v: Vec<(usize, f32)> = l.iter().cloned().enumerate().collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v.truncate(5);
        v
    };
    eprintln!("engine top-5 (id, logit): {:?}", top(&s1.logits));
    let (w, sp) = wts_from_gguf(&path);
    let t1 = std::time::Instant::now();
    let (want, st) = ref_logits(&sp, &w, &tk);
    eprintln!("reference computed in {:.1}s (sparse picks {})", t1.elapsed().as_secs_f64(), st.sparse_picks);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let diff = s1.logits.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    let mut ref_top: Vec<(usize, f64)> = want.iter().cloned().enumerate().collect();
    ref_top.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!("reference top-5: {:?}", &ref_top[..5]);
    eprintln!("max |engine - reference| = {diff:.3e}, logits scale {scale:.3}");
    assert!(diff < tol(scale), "the engine differs from the f64 reference of the same weights");
    assert_eq!(top(&s1.logits)[0].0, ref_top[0].0, "the top-1 token differs");
    // a greedy run: the first 12 ids (gibberish: random weights)
    let mut sess = m.new_session(96);
    let mut ids = tk.clone();
    m.forward_batch(&mut sess, &ids, 0, true);
    for _ in 0..12 {
        let next = top(&sess.logits)[0].0 as u32;
        ids.push(next);
        let pos = ids.len() - 1;
        m.forward(&mut sess, next, pos, true);
    }
    eprintln!("greedy ids (random weights, gibberish by design): {:?}", &ids[tk.len()..]);
}

/// The real first shard (10.9 MB: the metadata, the tokenizer and the chat template of Qwen3.8-Flash-Next; no tensors): the tokenizer loads,
/// the chat prompt follows the template, and the ids are printed for the llama.cpp comparison (`/tokenize`, `/apply-template`).
/// `BURITI_Q4X_SHARD=<...-00001-of-00004.gguf>`.
#[test]
#[ignore]
fn real_shard_tokenizer_and_template() {
    let path = std::env::var("BURITI_Q4X_SHARD").expect("BURITI_Q4X_SHARD=<the first shard>");
    let g = Gguf::open_header(std::path::Path::new(&path)).expect("open the shard header");
    let tok = Tokenizer::from_gguf(&g).expect("the tokenizer of the real file");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    for (name, msgs, thinking) in [
        ("user only", vec![msg("user", "Hello, how are you?")], true),
        ("system + user", vec![msg("system", "You are terse."), msg("user", "Hi")], true),
        ("no thinking", vec![msg("user", "Hi")], false),
        ("history", vec![msg("user", "a"), msg("assistant", "<think>r</think>\n\nb"), msg("user", "c")], true),
    ] {
        let ids = tok.chat_prompt_think(&msgs, None, thinking);
        println!("CHAT {name}: {} ids: {:?}", ids.len(), ids);
        println!("CHAT {name} text: {:?}", tok.render_all(&ids));
    }
    for text in ["Hello world", "Qwen3.8 Flash Next: 1234567, naive cafe\u{301}", "def f(x):\n    return x * 2"] {
        println!("TOKENS {text:?}: {:?}", tok.raw_prompt(text));
    }
    assert!(tok.thinking_switch());
}

/// Prints `IDS ...` and `TOP id logprob` (the format of `dump_logits`) for the token ids in `BURITI_Q4X_IDS` (comma separated) on the model of
/// `BURITI_Q4X_MICRO`: the micro model's vocabulary is a dummy one ("t0", "t1", ...), so its prompts are ids, not text. The lead feeds the same
/// ids to llama-server (`/completion` with `"prompt": [ids]`, `n_probs`) and compares the log-probabilities (see LEAD-COMMANDS.txt).
#[test]
#[ignore]
fn micro_model_dump_logits_ids() {
    let path = std::env::var("BURITI_Q4X_MICRO").expect("BURITI_Q4X_MICRO=<micro-qwen4exp-realqsa.gguf>");
    let ids: Vec<u32> = std::env::var("BURITI_Q4X_IDS").expect("BURITI_Q4X_IDS=5,17,1000").split(',').map(|x| x.trim().parse().expect("an id")).collect();
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let m = Model::load_with(std::path::Path::new(&path), false).expect("load");
    let mut s = m.new_session((ids.len() + 16).max(512));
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

// ------------------------------------------------------------------ Qwen4-35B-A3B (qx2, 2026-12-13)
//
// The same architecture as Qwen3.8-Flash-Next with other numbers, an MTP layer INSIDE the trunk file, the n-gram table in a SECOND shard and
// another chat template. What these tests cover: a synthetic model of THIS file layout (the real tensor names and the merged forms the
// unsloth files use) against the naive f64 reference; the table in the second shard (same numbers as one file, mapped, not copied); the MTP layer
// ignored; the real tensor table (912 names and shapes read from the headers of the unsloth UD-IQ1_S files) equal to what the generator writes
// at the real hyperparameters; the chat template of the file, character by character.

const Q4_TEMPLATE: &str = include_str!("qwen4-35b-a3b-chat-template.jinja");
/// `name d0,d1,... TYPE` of every tensor of the real UD-IQ1_S files (both shards), read from their headers over HTTP ranges (data only)
const Q4_TENSORS: &str = include_str!("qwen4-35b-a3b-tensors.txt");
/// The layout of the unsloth files: hyper-connection `down` and `inject` merged, `attn_qkv` and `attn_gate` merged, `ssm_beta` and `ssm_alpha`
/// merged, the routed experts' gate and up separate.
const REAL_FORM: u32 = M_HC | M_QKV | M_BA;

/// The ratios of Qwen4-35B-A3B at a tiny size: 4 streams, grouped keys (h_v = 2 h_k, 2 KV heads), 16 experts of which 2 used (the shared expert as
/// wide as one routed expert), 4 indexer heads, 8 n-gram heads (2 sizes x 4) of 4 values, the n-gram layer on layer 1, the MTP layer present.
fn a3b() -> Spec {
    let vocab: Vec<u64> = vec![11, 13, 17, 19, 23, 29, 31, 37];
    let mut offs = vec![0u64];
    for v in &vocab[..7] {
        offs.push(offs.last().unwrap() + v);
    }
    Spec { n_layer: 8, n_embd: 32, n_head: 4, n_kv: 2, hd: 16, n_rot: 8, theta: 1.0e7, s: 8, h_k: 2, h_v: 4, conv_k: 4, interval: 4, ne: 16, nu: 2, fe: 12, fsh: 12, hc: 4, hc_lr: 8, idx_heads: 4, idx_dim: 16, top_k: 2048, kpool: 4, ratios: vec![0, 0, 0, 4, 0, 0, 0, 4], n_gram: 3, per_gram: 4, ple_kern: 4, ple_layer: 1, ple_hd: 4, mult: REAL_MULT.to_vec(), offs, vocab, eos: EOS_PLE, mtp: true }
}

/// The hyperparameters the real file says (read from its first shard header on 2026-12-13).
fn real_spec() -> Spec {
    let vocab: Vec<u64> = vec![10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339];
    let offs: Vec<u64> = vec![0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747];
    Spec { n_layer: 40, n_embd: 2048, n_head: 16, n_kv: 2, hd: 256, n_rot: 64, theta: 1.0e7, s: 128, h_k: 16, h_v: 32, conv_k: 4, interval: 4, ne: 256, nu: 8, fe: 512, fsh: 512, hc: 4, hc_lr: 256, idx_heads: 4, idx_dim: 128, top_k: 2048, kpool: 4, ratios: (0..40).map(|i| if (i + 1) % 4 == 0 { 4 } else { 0 }).collect(), n_gram: 3, per_gram: 8, ple_kern: 4, ple_layer: 1, ple_hd: 128, mult: REAL_MULT.to_vec(), offs, vocab, eos: 248044, mtp: true }
}

/// Test-only defects of the layout helper (`BURITI_PLANT_Q4SHAPE=1..2` from the built executable): the tests that compare it must fail.
fn shape_plant() -> u32 {
    std::env::var("BURITI_PLANT_Q4SHAPE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Names and GGUF dims of the trunk tensors in the layout of the unsloth files (the MTP layer is not listed), computed from the hyperparameters
/// only: nothing is allocated, so it works at the real size. `nv` is the vocabulary, `table_rows` the rows of the n-gram table.
fn real_layout_dims(sp: &Spec, nv: usize, table_rows: usize) -> Vec<(String, Vec<usize>)> {
    let (q_dim, kv_dim) = (sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let (key_dim, value_dim) = (sp.s * sp.h_k, sp.s * sp.h_v);
    let conv_dim = 2 * key_dim + value_dim;
    let hc_dim = sp.hc * sp.n_embd;
    let mut o: Vec<(String, Vec<usize>)> = Vec::new();
    let mut add = |n: String, d: Vec<usize>| o.push((n, d));
    add("token_embd.weight".into(), vec![sp.n_embd, nv]);
    add("output.weight".into(), vec![sp.n_embd, nv]);
    add("output_hc_norm.weight".into(), vec![hc_dim]);
    add("output_hc_down.weight".into(), vec![hc_dim, sp.hc_lr]);
    add("output_hc_up.weight".into(), vec![sp.hc_lr, hc_dim]);
    add("per_layer_token_embd.weight".into(), vec![sp.ple_hd, table_rows]);
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        for pre in ["hc_attn", "hc_ffn"] {
            add(p(&format!("{pre}_norm.weight")), vec![hc_dim]);
            add(p(&format!("{pre}_down_inject.weight")), vec![hc_dim, sp.hc_lr + if shape_plant() == 1 { 0 } else { sp.hc }]);
            add(p(&format!("{pre}_up.weight")), vec![sp.hc_lr, hc_dim]);
        }
        if is_lin(sp, i) {
            add(p("attn_qkv_gate.weight"), vec![sp.n_embd, conv_dim + value_dim]);
            add(p("ssm_beta_alpha.weight"), vec![sp.n_embd, 2 * sp.h_v]);
            add(p("ssm_conv1d.weight"), vec![sp.conv_k, conv_dim]);
            add(p("ssm_dt.bias"), vec![sp.h_v]);
            add(p("ssm_a"), vec![sp.h_v]);
            add(p("ssm_norm.weight"), vec![sp.s]);
            add(p("ssm_out.weight"), vec![value_dim, sp.n_embd]);
        } else {
            add(p("attn_q.weight"), vec![sp.n_embd, 2 * q_dim]);
            add(p("attn_k.weight"), vec![sp.n_embd, kv_dim]);
            add(p("attn_v.weight"), vec![sp.n_embd, kv_dim]);
            add(p("attn_output.weight"), vec![q_dim, sp.n_embd]);
            add(p("attn_q_norm.weight"), vec![sp.hd]);
            add(p("attn_k_norm.weight"), vec![sp.hd]);
            if sp.ratios[i] > 0 {
                add(p("indexer.q_proj.weight"), vec![sp.n_embd, sp.idx_heads * sp.idx_dim]);
                add(p("indexer.k_proj.weight"), vec![sp.n_embd, sp.idx_dim]);
                add(p("indexer.q_norm.weight"), vec![sp.idx_dim]);
                add(p("indexer.k_norm.weight"), vec![sp.idx_dim]);
            }
        }
        if i == sp.ple_layer {
            add(p("ple_key.weight"), vec![sp.n_embd, if shape_plant() == 2 { sp.n_embd } else { hc_dim }]);
            add(p("ple_value.weight"), vec![sp.n_embd, sp.n_embd]);
            for nm in ["ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"] {
                add(p(nm), vec![hc_dim]);
            }
            add(p("ple_conv1d.weight"), vec![sp.ple_kern, hc_dim]);
        }
        add(p("ffn_gate_inp.weight"), vec![sp.n_embd, sp.ne]);
        add(p("ffn_gate_exps.weight"), vec![sp.n_embd, sp.fe, sp.ne]);
        add(p("ffn_up_exps.weight"), vec![sp.n_embd, sp.fe, sp.ne]);
        add(p("ffn_down_exps.weight"), vec![sp.fe, sp.n_embd, sp.ne]);
        add(p("ffn_gate_shexp.weight"), vec![sp.n_embd, sp.fsh]);
        add(p("ffn_up_shexp.weight"), vec![sp.n_embd, sp.fsh]);
        add(p("ffn_down_shexp.weight"), vec![sp.fsh, sp.n_embd]);
        add(p("ffn_gate_inp_shexp.weight"), vec![sp.n_embd]);
    }
    o.sort();
    o
}

/// The helper agrees with the generator that the loader tests run on (names and dims of the merged view, MTP layer left out).
#[test]
fn the_layout_helper_equals_the_generator_at_the_small_shape() {
    let sp = a3b();
    let w = make_weights(&sp, 1);
    let mut got: Vec<(String, Vec<usize>)> = merged_view(&sp, &w, REAL_FORM).into_iter().filter(|t| !t.name.starts_with(&format!("blk.{}.", sp.n_layer))).map(|t| (t.name, t.dims)).collect();
    got.sort();
    let rows = sp.vocab.iter().sum::<u64>() as usize;
    let want = real_layout_dims(&sp, vocab().0.len(), rows);
    assert_eq!(got.len(), want.len(), "number of trunk tensors");
    for (a, b) in got.iter().zip(&want) {
        assert_eq!(a, b);
    }
    // the MTP layer: exactly the 30 names of the real files
    let mtp: Vec<&str> = w.iter().filter_map(|t| t.name.strip_prefix(&format!("blk.{}.", sp.n_layer))).collect();
    assert_eq!(mtp, MTP_NAMES);
}

/// The real tensor table (read from the headers of the unsloth UD-IQ1_S files) is what the generator writes at the real hyperparameters, so the
/// loader's shape checks (written against that generator) are the checks of the real file (911 tensors in the first shard, the table in the second; 30 of them are the MTP layer).
#[test]
fn the_real_tensor_table_equals_the_layout_at_the_real_hyperparameters() {
    let sp = real_spec();
    let mut real: Vec<(String, Vec<usize>)> = Vec::new();
    let mut mtp: Vec<String> = Vec::new();
    let mut table_rows = 0usize;
    let mut types: std::collections::BTreeSet<&str> = Default::default();
    for line in Q4_TENSORS.lines() {
        let mut it = line.split(' ');
        let (name, dims, ty) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
        let dims: Vec<usize> = dims.split(',').map(|d| d.parse().unwrap()).collect();
        types.insert(ty);
        if let Some(rest) = name.strip_prefix("blk.40.") {
            mtp.push(rest.to_string());
        } else if name == "per_layer_token_embd.weight" {
            table_rows = dims[1];
            real.push((name.to_string(), dims));
        } else {
            real.push((name.to_string(), dims));
        }
    }
    real.sort();
    mtp.sort();
    assert_eq!(real.len() + mtp.len(), 912, "911 tensors in the first shard and the table in the second");
    assert_eq!(mtp, MTP_NAMES.iter().map(|s| s.to_string()).collect::<Vec<_>>());
    let want = real_layout_dims(&sp, 248320, table_rows);
    let first_diff = real.iter().zip(&want).find(|(a, b)| a != b);
    assert!(first_diff.is_none(), "real {:?} vs layout {:?}", first_diff.map(|x| x.0), first_diff.map(|x| x.1));
    assert_eq!(real.len(), want.len());
    // the numbers the loader checks on the metadata
    assert_eq!(sp.ple_hd * (sp.n_gram - 1) * sp.per_gram, sp.n_embd, "the n-gram heads add up to the embedding width");
    assert_eq!(sp.n_embd, sp.n_head * sp.hd / 2, "q_dim is twice the width here, the output matrix maps it back");
    assert_eq!(sp.top_k % sp.kpool, 0);
    let need = (0..sp.vocab.len()).map(|h| sp.offs[h] + sp.vocab[h]).max().unwrap();
    assert!(table_rows as u64 >= need, "the table has {table_rows} rows, the head ranges need {need}");
    assert!(sp.offs.windows(2).zip(&sp.vocab).all(|(o, v)| o[0] + v <= o[1]), "the head ranges do not overlap");
    // the quantization types of this file that the engine must read (the table, the router, the norms, the experts)
    for t in &types {
        assert!(["F32", "F16", "BF16", "Q8_0", "Q4_K", "Q5_K", "IQ4_NL", "IQ1_S", "IQ1_M", "IQ2_XS", "IQ2_XXS"].contains(t), "type {t}");
    }
}

// ----- the file layout: the MTP layer inside the file, the table in a second shard

fn split_dir(tag: &str) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let d = std::env::temp_dir().join(format!("buriti-q4x-split-{}-{}-{tag}", std::process::id(), N.fetch_add(1, Relaxed)));
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Writes the model as the unsloth files are: shard 1 = everything but the table plus the split keys, shard 2 = ONLY the table, with no
/// architecture and no model metadata, `split.no` 1 of 2, the total tensor count in both. Returns the paths.
fn write_two_shards(sp: &Spec, w: &[T], merge: u32, dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let all = merged_view(sp, w, merge);
    let total = all.len() as i32;
    let (table, rest): (Vec<T>, Vec<T>) = all.into_iter().partition(|t| t.name == "per_layer_token_embd.weight");
    assert_eq!(table.len(), 1);
    let split = |no: u16| vec![("split.no".to_string(), Kv::U16(no)), ("split.count".to_string(), Kv::U16(2)), ("split.tensors.count".to_string(), Kv::I32(total))];
    let mut m1 = meta_for(sp);
    m1.extend(split(0));
    let (p1, p2) = (dir.join("q4-00001-of-00002.gguf"), dir.join("q4-00002-of-00002.gguf"));
    write_gguf(&m1, &rest, &p1);
    write_gguf(&split(1), &table, &p2);
    vec![p1, p2]
}

fn load_model_split(sp: &Spec, seed: u64, tag: &str, merge: u32) -> (Model, Wts, Vec<std::path::PathBuf>) {
    let w = make_weights(sp, seed);
    let dir = split_dir(tag);
    let files = write_two_shards(sp, &w, merge, &dir);
    let m = Model::load_with(&files[0], false).expect("load the two-shard GGUF");
    (m, Wts(w.into_iter().map(|t| (t.name, t.data)).collect()), files)
}

fn clean(files: &[std::path::PathBuf]) {
    for f in files {
        let _ = std::fs::remove_file(f);
    }
    if let Some(d) = files.first().and_then(|f| f.parent()) {
        let _ = std::fs::remove_dir(d);
    }
}

/// Engine (token by token and in batches) against the naive reference, on a model loaded through `load`.
fn check_against_reference(sp: &Spec, w: &Wts, m: &Model, tk: &[u32]) -> (f64, f64, f64) {
    let (want, _) = ref_logits(sp, w, tk);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let n = tk.len();
    let mut i = 0;
    for chunk in [5usize, 4, n - 9] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == n);
        i += chunk;
    }
    let diff = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    (diff(&a.logits), diff(&b.logits), scale)
}

/// The synthetic Qwen4-35B-A3B-shaped model, in the file layout of the real one (merged hyper-connection, qkv+gate and beta+alpha tensors, the MTP
/// layer in the file, the table in a second shard) against the f64 reference: the whole new path (the 4-stream hyper-connections, the 3-gram table
/// of 8 heads, the 4-head indexer, the 16-expert router, the shared expert).
#[test]
fn qwen4_shape_in_the_real_file_layout_matches_the_naive_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = a3b();
    let tk = toks_eos(14, 3);
    let (m, w, files) = load_model_split(&sp, 3, "ref", REAL_FORM);
    let (a, b, scale) = check_against_reference(&sp, &w, &m, &tk);
    eprintln!("a3b two-shard: token-by-token diff {a:.2e}, batch diff {b:.2e}, logits scale {scale:.2}");
    assert!(a < tol(scale) && b < tol(scale), "the engine differs from the reference ({a:.3e} / {b:.3e}, scale {scale})");
    assert_eq!(m.cfg.n_layer, sp.n_layer, "the MTP layer is not a trunk layer");
    // the defects of the earlier tests are still caught at this shape (hash multipliers, the shared expert, the DeltaNet gate, the n-gram window cut)
    drop(m);
    clean(&files);
    for id in [1u32, 2, 8, 11] {
        let (m, w, files) = load_model_split(&sp, 3, "refplant", REAL_FORM);
        PLANT.store(id, Relaxed);
        let (a, b, scale) = check_against_reference(&sp, &w, &m, &tk);
        PLANT.store(0, Relaxed);
        drop(m);
        clean(&files);
        assert!(a > tol(scale) || b > tol(scale), "defect {id} was not caught at the Qwen4-35B-A3B shape ({a:.2e} / {b:.2e})");
    }
}

/// Two shards give the numbers of one file, bit for bit; the table is read where the second shard is mapped (not copied: no repacked copy, an offset
/// inside the second shard); a missing second shard is an error that names it.
#[test]
fn the_table_in_a_second_shard_gives_the_same_numbers_and_stays_mapped() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = a3b();
    let tk = toks_eos(16, 7);
    let run = |m: &Model| {
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, &tk, 0, true);
        s.logits.clone()
    };
    let (one, _w, p1) = load_model_merged(&sp, 8, "one", REAL_FORM);
    let (two, _w2, files) = load_model_split(&sp, 8, "two", REAL_FORM);
    let (a, b) = (run(&one), run(&two));
    assert!(a.iter().all(|v| v.is_finite()));
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "two shards give other numbers than one file");
    let t = &two.q4x.as_ref().unwrap().ple.as_ref().unwrap().table;
    assert_eq!(two.gguf.shards.len(), 2);
    let s2 = &two.gguf.shards[1];
    assert_eq!(s2.n_tensors, 1, "the second shard holds only the table");
    assert!(t.off >= s2.base && t.off < s2.base + s2.len, "the table is not read from the second shard");
    assert!(t.rep.is_none(), "the table must stay in the map, never a repacked copy");
    assert_eq!((t.cols, t.rows), (sp.ple_hd, sp.vocab.iter().sum::<u64>() as usize));
    drop(one);
    drop(two);
    let _ = std::fs::remove_file(&p1);
    // the second shard gone: the error says which one
    std::fs::remove_file(&files[1]).unwrap();
    let e = crate::errcode::english(&Model::load_with(&files[0], false).err().expect("a model without its table shard must not load"));
    assert!(e.contains("00002-of-00002") && e.contains("2 of 2"), "{e}");
    clean(&files);
}

/// The MTP layer inside the file is not part of the trunk: the same trunk weights with and without it give the same logits, and the config
/// counts the trunk layers only. Defect 17 (the loader counts it as a layer) must fail the load.
#[test]
fn the_mtp_layer_in_the_file_is_not_a_trunk_layer() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let with = a3b();
    let without = Spec { mtp: false, ..a3b() };
    let tk = toks_eos(12, 5);
    let run = |sp: &Spec, tag: &str| {
        let (m, _w, p) = load_model_merged(sp, 6, tag, REAL_FORM);
        let n_layer = m.cfg.n_layer;
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, &tk, 0, true);
        let r = s.logits.clone();
        drop(m);
        let _ = std::fs::remove_file(&p);
        (r, n_layer)
    };
    let ((a, na), (b, nb)) = (run(&with, "mtp"), run(&without, "nomtp"));
    assert_eq!((na, nb), (8, 8));
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "the MTP tensors changed the trunk numbers");
    // the file really carries them (so the test would see a loader that read them)
    let (m, _w, p) = load_model_merged(&with, 6, "mtp2", REAL_FORM);
    assert!(m.gguf.tensors.contains_key("blk.8.nextn.eh_proj.weight") && m.gguf.tensors.contains_key("blk.8.indexer.q_proj.weight"));
    assert_eq!(m.gguf.u64("qwen4exp.block_count").unwrap(), 9);
    drop(m);
    let _ = std::fs::remove_file(&p);
}

/// The sidecar guard still works with the MTP layer inside the main file: a file whose trunk tensors are missing is refused with a clear message.
#[test]
fn a_file_with_only_the_mtp_layer_is_refused_as_a_sidecar() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let sp = a3b();
    let w: Vec<T> = make_weights(&sp, 3).into_iter().filter(|t| t.name.starts_with("blk.8.") || t.name == "token_embd.weight" || t.name == "output.weight").collect();
    let path = tmp_path("sidecar");
    write_gguf(&meta_for(&sp), &w, &path);
    let r = Model::load_with(&path, false);
    let _ = std::fs::remove_file(&path);
    assert!(r.err().is_some_and(|e| e.contains("multi-token-prediction")));
}

/// The REAL shard headers (first 16 MB of the first file and the first 1 MB of the second, UD-IQ1_S; data only): the two shards assemble into one
/// model with the real sizes, the table is the single tensor of shard 2, the tensor total is 912. `BURITI_Q4_HEADS=<folder with s1.head, s2.head>`.
#[test]
fn the_real_shard_headers_of_qwen4_assemble() {
    let Some(dir) = std::env::var_os("BURITI_Q4_HEADS").map(std::path::PathBuf::from) else { return };
    let sizes = [9_752_076_384usize, 11_520_258_240];
    let mut heads = Vec::new();
    for (i, f) in ["s1.head", "s2.head"].iter().enumerate() {
        let bytes = std::fs::read(dir.join(f)).unwrap();
        let head = crate::native::gguf::parse_header(&bytes).unwrap_or_else(|e| panic!("{f}: {e}"));
        heads.push(crate::native::gguf_split::ShardHead { name: format!("q4-0000{}-of-00002.gguf", i + 1), head, file_len: sizes[i] });
    }
    let lens: Vec<usize> = heads.iter().map(|h| h.file_len).collect();
    let (bases, _) = crate::native::splitmap::layout(&lens).unwrap();
    let (meta, tensors, shards) = crate::native::gguf_split::assemble(&heads, &bases).expect("the real shards assemble");
    assert_eq!(tensors.len(), 912);
    assert_eq!(meta["general.architecture"].as_str(), Some("qwen4exp"));
    assert_eq!(shards.iter().map(|s| s.n_tensors).collect::<Vec<_>>(), [911, 1]);
    let t = &tensors["per_layer_token_embd.weight"];
    assert_eq!(t.dims, vec![128, 160003584]);
    assert!(t.offset >= bases[1], "the table lies in the second shard");
    // and the metadata the loader reads, as the real file says it
    let n = |k: &str| meta[k].as_u64().unwrap();
    assert_eq!((n("qwen4exp.block_count"), n("qwen4exp.nextn_predict_layers"), n("qwen4exp.expert_count"), n("qwen4exp.expert_used_count")), (41, 1, 256, 8));
    assert_eq!((n("qwen4exp.hyper_connection.count"), n("qwen4exp.hyper_connection.low_rank"), n("qwen4exp.embedding_length_per_layer_input")), (4, 256, 128));
    println!("real Qwen4-35B-A3B headers: {} tensors, shards {:?}", tensors.len(), shards.iter().map(|s| (s.n_tensors, s.len)).collect::<Vec<_>>());
}

// ----- the chat template of the file

fn q4_tokenizer(tag: &str) -> Tokenizer {
    let sp = a3b();
    let path = tmp_path(tag);
    write_gguf(&meta_for_template(&sp, Q4_TEMPLATE), &[], &path);
    let g = Gguf::open(&path).expect("open the tokenizer-only GGUF");
    let tok = Tokenizer::from_gguf(&g).expect("the tokenizer with the Qwen4 template");
    drop(g);
    let _ = std::fs::remove_file(&path);
    tok
}

/// The template of the file, case by case (derived from the Jinja text and the official `encoding_qwen4.py`): the effort block always first;
/// system and developer messages separate and untouched; tight think blocks; the tool role; the open think tag. The think tags are ids.
/// `BURITI_PLANT_Q4TPL=1..6` plants a defect in the renderer, each of which must fail this test.
#[test]
fn qwen4_chat_prompt_follows_the_template() {
    let tok = q4_tokenizer("q4chat");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let text = |msgs: &[crate::engine::ChatMsg], thinking: bool| tok.render_all(&tok.chat_prompt_think(msgs, None, thinking));
    const HEAD: &str = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
    assert_eq!(text(&[msg("user", "Hello, how are you?")], true), format!("{HEAD}<|im_start|>user\nHello, how are you?<|im_end|>\n<|im_start|>assistant\n<think>"));
    // system and developer messages are separate blocks after the effort block, with their text as it is (no trim, no merge); the user text is not trimmed either
    assert_eq!(
        text(&[msg("system", "  S \n"), msg("developer", " D "), msg("user", " hello "), msg("assistant", "<think> why \n</think>\n\n ans \n"), msg("user", "q")], true),
        format!("{HEAD}<|im_start|>system\n  S \n<|im_end|>\n<|im_start|>system\n D <|im_end|>\n<|im_start|>user\n hello <|im_end|>\n<|im_start|>assistant\n<think></think><think> why \n</think>\n\n ans<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>")
    );
    // an old assistant message without reasoning keeps an empty, tight think block
    assert_eq!(
        text(&[msg("user", "a"), msg("assistant", "b"), msg("user", "c")], true),
        format!("{HEAD}<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think></think>b<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n<think>")
    );
    // thinking off: the sentence says off and the generation prompt closes the empty think block
    assert_eq!(text(&[msg("user", "a")], false), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think></think>");
    // the tool role is its own turn, with the newline before the end marker
    assert_eq!(text(&[msg("user", "a"), msg("tool", "res")], true), format!("{HEAD}<|im_start|>user\na<|im_end|>\n<|im_start|>tool\nres\n<|im_end|>\n<|im_start|>assistant\n<think>"));
    // the tools block rides in the first system block, after a blank line
    let tools = "# Tools\n\nT";
    assert_eq!(
        text(&[msg(crate::tools::TOOLS_SYSTEM_ROLE, tools), msg("user", "a")], true),
        "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nT<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>"
    );
    // ids: the think tags and the role markers are the special tokens, and a typed `<think>` in the user's text never is one
    let think = tok.lookup_text("<think>").unwrap();
    let end_think = tok.lookup_text("</think>").unwrap();
    let im_start = tok.lookup_text("<|im_start|>").unwrap();
    let ids = tok.chat_prompt(&[msg("user", "a <think> b </think>"), msg("assistant", "r</think>x")]);
    assert_eq!(ids.iter().filter(|&&i| i == think).count(), 2, "the template's own in the assistant turn and the one at the end, none from the typed text");
    assert_eq!(ids.iter().filter(|&&i| i == end_think).count(), 2, "the typed </think> is text; the template's own and the assistant content's one are ids");
    assert_eq!(*ids.last().unwrap(), think);
    assert_eq!(ids[0], im_start);
    assert!(tok.thinking_switch());
}

/// Qwen4 does not use the Qwen3.5-style rendering (the first block with the long sentence, trimmed messages, newlines in think blocks).
#[test]
fn the_older_flash_next_template_keeps_its_own_rendering() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(&small(2048), 3, "chat-old");
    assert!(m.tok.render_all(&m.tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: "a".into() }])).contains("Reasoning effort is set to xhigh. Please think"));
    let _ = std::fs::remove_file(&path);
}

/// The pre-tokenizer `qwen4` (llama.cpp PR 33626: the Qwen3.5 pattern with `ignore_merges`): a whole word that is a token of the vocabulary comes out
/// as that token even when no merge builds it; `qwen35` goes through the merges as before. (`BURITI_PLANT_Q4TPL=7` switches the rule off.)
#[test]
fn the_qwen4_pre_tokenizer_emits_a_whole_word_that_is_a_token_without_merges() {
    let sp = a3b();
    let build = |pre: &str, tag: &str| -> Tokenizer {
        let mut meta = meta_for_template(&sp, Q4_TEMPLATE);
        for (k, v) in meta.iter_mut() {
            match (k.as_str(), v) {
                ("tokenizer.ggml.tokens", Kv::Strs(t)) => t.insert(259, "xyz".into()), // a token no merge builds
                ("tokenizer.ggml.token_type", Kv::I32s(t)) => t.insert(259, 1),
                ("tokenizer.ggml.eos_token_id", Kv::U32(e)) => *e += 1,
                ("tokenizer.ggml.pre", Kv::Str(s)) => *s = pre.into(),
                _ => {}
            }
        }
        let path = tmp_path(tag);
        write_gguf(&meta, &[], &path);
        let g = Gguf::open(&path).expect("open");
        let tok = Tokenizer::from_gguf(&g).expect("tokenizer");
        drop(g);
        let _ = std::fs::remove_file(&path);
        tok
    };
    let (q4, q35) = (build("qwen4", "q4pre"), build("qwen35", "q35pre"));
    let xyz = q4.lookup_text("xyz").unwrap();
    assert!(q4.raw_prompt("xyz").contains(&xyz), "qwen4: the whole word must be the one token");
    assert!(!q35.raw_prompt("xyz").contains(&xyz), "qwen35: no merge builds the token, so it must not appear");
    // everything the merges can build comes out the same in both
    for text in ["the cat", " the the", "x y z, the...", "xyzzy the"] {
        let (a, b) = (q4.raw_prompt(text), q35.raw_prompt(text));
        if !text.contains("xyz") {
            assert_eq!(a, b, "{text:?}");
        }
    }
}

/// Tool calls through the whole path: the request body -> `plan` (the Qwen4 layout) -> the prompt of this tokenizer. The call tags of the tools block
/// and of the assistant message are the special tokens (this file types them as control tokens); a tool result is the `tool` turn.
#[test]
fn qwen4_tools_prompt_writes_the_call_tags_as_ids() {
    let tok = q4_tokenizer("q4tools");
    assert!(matches!(tok.tool_support(), crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::Qwen4Xml { .. })));
    let raw = r#"{"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"}}}}}],"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"Let me check.","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"s\":\"a\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"res"}]}"#;
    let body: serde_json::Value = serde_json::from_str(raw).unwrap();
    let p = crate::tools::plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    let ids = tok.chat_prompt(&p.messages);
    let want = "<|im_start|>system\nReasoning effort is set to high.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"parameters\": {\"type\": \"object\", \"properties\": {\"s\": {\"type\": \"string\"}}}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>Let me check.<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\nres\n<|im_end|>\n<|im_start|>assistant\n<think>";
    assert_eq!(tok.render_all(&ids), want);
    let (open, close) = (tok.lookup_text("<tool_call>").unwrap(), tok.lookup_text("</tool_call>").unwrap());
    assert_eq!(ids.iter().filter(|&&i| i == open).count(), 2, "the example of the tools block and the call of the assistant message");
    assert_eq!(ids.iter().filter(|&&i| i == close).count(), 2);
    // the text of a user message is never searched for the tags
    let ids = tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: "<tool_call>x</tool_call>".into() }]);
    assert!(!ids.contains(&open) && !ids.contains(&close));
}

/// The REAL first shard (or just its first 16 MB, which holds the metadata, the tokenizer and the chat template; no tensor data is read) of
/// Qwen4-35B-A3B: the tokenizer loads, the chat prompts follow the template, and the ids are printed for the llama.cpp comparison (`/tokenize`, `/apply-template`).
/// `BURITI_Q4_SHARD=<...-00001-of-00002.gguf or a truncated copy>`.
#[test]
#[ignore]
fn qwen4_real_header_prompts() {
    let path = std::env::var("BURITI_Q4_SHARD").expect("BURITI_Q4_SHARD=<the first shard or its first 16 MB>");
    let g = Gguf::open_header(std::path::Path::new(&path)).expect("open the header");
    let tok = Tokenizer::from_gguf(&g).expect("the tokenizer of the real file");
    assert_eq!(g.meta.get("tokenizer.ggml.pre").and_then(|v| v.as_str()), Some("qwen4"));
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let tools_raw = r#"{"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[{"role":"system","content":"You are terse."},{"role":"user","content":"Weather in Rome?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"22 C, sunny"}]}"#;
    let body: serde_json::Value = serde_json::from_str(tools_raw).unwrap();
    let plan = crate::tools::plan(&body, tools_raw.as_bytes(), &tok.tool_support()).expect("the tools of the real template");
    for (name, msgs, thinking) in [
        ("user only", vec![msg("user", "Hello, how are you?")], true),
        ("system + user", vec![msg("system", "You are terse."), msg("user", "Hi")], true),
        ("no thinking", vec![msg("user", "Hi")], false),
        ("history", vec![msg("user", "a"), msg("assistant", "<think>r</think>b"), msg("user", "c")], true),
        ("tools", plan.messages.clone(), true),
    ] {
        let ids = tok.chat_prompt_think(&msgs, None, thinking);
        println!("CHAT {name}: {} ids: {:?}", ids.len(), ids);
        println!("CHAT {name} text: {:?}", tok.render_all(&ids));
    }
    for text in ["Hello world", "Qwen4 35B-A3B: 1234567, naive cafe\u{301}", "def f(x):\n    return x * 2", "<think>x</think> <tool_call>"] {
        println!("TOKENS {text:?}: {:?}", tok.raw_prompt(text));
    }
    assert!(tok.thinking_switch());
}
