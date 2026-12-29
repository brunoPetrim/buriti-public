//! Tests of the Qwen3.5 (Gated DeltaNet) path on tiny synthetic models (F32 weights): a naive f64 reference written
//! independently of the engine code (state stored the other way round, convolution over the whole history), planted
//! defects in every new piece, strict batch == sequential (logits, KV bytes, state bytes), the state reuse rules and the
//! chat template. The checks against llama.cpp on the real files are in `compare-logits.ps1`/`compare-tokens.ps1`.

use super::*;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

/// The planted defects are global: the tests that run the engine take turns.
pub(crate) static LOCK: Mutex<()> = Mutex::new(());
thread_local! {
    /// A40 (Clef): while true on this thread, `write_gguf_tpl` names the architecture `clef` (per thread, so the other tests never see it).
    static AS_CLEF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// A70 (rotated weights, `qwen35_had_tests.rs`): more metadata and packed tensors in the file `write_gguf_tpl` writes on this thread.
    static HOOK: std::cell::RefCell<Option<Hook>> = const { std::cell::RefCell::new(None) };
}

struct Hook {
    meta: Box<dyn Fn(&mut W)>,
    /// ggml type and bytes of a tensor that is not written as F32
    pack: Box<dyn Fn(&T) -> Option<(u32, Vec<u8>)>>,
}

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0 // [-1, 1)
}

#[derive(Clone, Copy)]
struct Spec {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_rot: usize,
    n_ff: usize,
    s: usize,
    h_k: usize,
    h_v: usize,
    conv_k: usize,
    interval: usize,
    /// 0 = dense Qwen3.5, 1 = Qwen3.5-MoE (`qwen35moe`), 2 = Qwen3-Next (`qwen3next`: MoE, fused `ssm_ba`, interleaved key heads)
    kind: u8,
    /// routed experts, experts used per token, routed expert width, shared expert width (kinds 1 and 2)
    ne: usize,
    nu: usize,
    fe: usize,
    fsh: usize,
}
/// Layers L A L A; 4 query heads for 2 key heads and 2 value heads per key head (the `h % H_k` broadcast matters).
const SMALL: Spec = Spec { n_layer: 4, n_embd: 64, n_head: 4, n_kv: 2, hd: 16, n_rot: 8, n_ff: 96, s: 8, h_k: 2, h_v: 4, conv_k: 4, interval: 2, kind: 0, ne: 0, nu: 0, fe: 0, fsh: 0 };
/// Layers L L L A L (the last one recurrent again), GQA 6:1, rotation on every dimension, equal head counts.
const OTHER: Spec = Spec { n_layer: 5, n_embd: 48, n_head: 6, n_kv: 1, hd: 8, n_rot: 8, n_ff: 64, s: 16, h_k: 2, h_v: 2, conv_k: 4, interval: 4, kind: 0, ne: 0, nu: 0, fe: 0, fsh: 0 };
/// Qwen3.5-MoE: layers L A L A, 6 experts of which 3 are used, a shared expert of another width, 2 value heads per key head.
const MOE35: Spec = Spec { n_layer: 4, n_embd: 64, n_head: 4, n_kv: 2, hd: 16, n_rot: 8, n_ff: 0, s: 8, h_k: 2, h_v: 4, conv_k: 4, interval: 2, kind: 1, ne: 6, nu: 3, fe: 40, fsh: 24 };
/// Qwen3-Next: layers L L A L L A, 3 value heads per key head (so the interleaved mapping differs from `h % H_k` and the grouped
/// `ssm_ba` layout from the flat one), 8 experts of which 2 are used.
const NEXT: Spec = Spec { n_layer: 6, n_embd: 48, n_head: 4, n_kv: 2, hd: 16, n_rot: 8, n_ff: 80, s: 8, h_k: 2, h_v: 6, conv_k: 4, interval: 3, kind: 2, ne: 8, nu: 2, fe: 32, fsh: 16 };
const THETA: f32 = 10000.0;
const EPS: f32 = 1e-6;

struct T {
    name: String,
    dims: Vec<usize>, // GGUF: dims[0] = columns
    data: Vec<f32>,
}

fn is_lin(sp: Spec, i: usize) -> bool {
    (i + 1) % sp.interval != 0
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

const SPECIALS: [&str; 5] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"];

fn vocab() -> (Vec<String>, Vec<String>) {
    let bc = byte_chars();
    let mut tokens: Vec<String> = bc.iter().map(|c| c.to_string()).collect();
    let sp = bc[b' ' as usize];
    tokens.extend(["th".to_string(), "the".to_string(), format!("{sp}the")]);
    let merges = vec!["t h".to_string(), "th e".to_string(), format!("{sp} the")];
    tokens.extend(SPECIALS.map(String::from));
    (tokens, merges)
}

fn make_weights(sp: Spec, seed: u64) -> Vec<T> {
    let mut s = seed;
    let (q_dim, kv_dim) = (sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let (key_dim, value_dim) = (sp.s * sp.h_k, sp.s * sp.h_v);
    let conv_dim = 2 * key_dim + value_dim;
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
    vecf("output_norm.weight".into(), sp.n_embd, 1.0, 0.3, &mut out, &mut s);
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        vecf(p("attn_norm.weight"), sp.n_embd, 1.0, 0.3, &mut out, &mut s);
        vecf(p("post_attention_norm.weight"), sp.n_embd, 1.0, 0.3, &mut out, &mut s);
        if is_lin(sp, i) {
            mat(p("attn_qkv.weight"), conv_dim, sp.n_embd, &mut out, &mut s);
            mat(p("attn_gate.weight"), value_dim, sp.n_embd, &mut out, &mut s);
            if sp.kind == 2 {
                mat(p("ssm_ba.weight"), 2 * sp.h_v, sp.n_embd, &mut out, &mut s);
            } else {
                mat(p("ssm_beta.weight"), sp.h_v, sp.n_embd, &mut out, &mut s);
                mat(p("ssm_alpha.weight"), sp.h_v, sp.n_embd, &mut out, &mut s);
            }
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
        }
        if sp.kind == 0 {
            mat(p("ffn_gate.weight"), sp.n_ff, sp.n_embd, &mut out, &mut s);
            mat(p("ffn_up.weight"), sp.n_ff, sp.n_embd, &mut out, &mut s);
            mat(p("ffn_down.weight"), sp.n_embd, sp.n_ff, &mut out, &mut s);
        } else {
            mat(p("ffn_gate_inp.weight"), sp.ne, sp.n_embd, &mut out, &mut s);
            // 3D expert tensors: dims [cols, rows, n_expert] = rows * n_expert flat rows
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
    }
    out
}

struct W(Vec<u8>, u64);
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
    fn kv_str(&mut self, k: &str, v: &str) {
        self.1 += 1;
        self.str(k);
        self.u32(8);
        self.str(v);
    }
    fn kv_u32(&mut self, k: &str, v: u32) {
        self.1 += 1;
        self.str(k);
        self.u32(4);
        self.u32(v);
    }
    fn kv_bool(&mut self, k: &str, v: bool) {
        self.1 += 1;
        self.str(k);
        self.u32(7);
        self.0.push(v as u8);
    }
    fn kv_f32(&mut self, k: &str, v: f32) {
        self.1 += 1;
        self.str(k);
        self.u32(6);
        self.0.extend(v.to_le_bytes());
    }
    fn kv_strs(&mut self, k: &str, v: &[String]) {
        self.1 += 1;
        self.str(k);
        self.u32(9);
        self.u32(8);
        self.u64(v.len() as u64);
        for s in v {
            self.str(s);
        }
    }
    fn kv_i32s(&mut self, k: &str, v: &[i32]) {
        self.1 += 1;
        self.str(k);
        self.u32(9);
        self.u32(5);
        self.u64(v.len() as u64);
        for x in v {
            self.u32(*x as u32);
        }
    }
}

const TEMPLATE: &str = "{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content|trim }}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n\n</think>\n\n{%- endif %}";

/// Synthetic Qwen3.5 GGUF (F32 weights). `mutate` edits the metadata count-free keys a test wants to break.
fn write_gguf(sp: Spec, w: &[T], path: &std::path::Path, sections: &[i32]) {
    write_gguf_tpl(sp, w, path, sections, TEMPLATE)
}

/// `write_gguf` with the chat template text of the file chosen by the caller (A34).
fn write_gguf_tpl(sp: Spec, w: &[T], path: &std::path::Path, sections: &[i32], tpl: &str) {
    let (tokens, merges) = vocab();
    let mut types = vec![1i32; tokens.len()];
    for t in types.iter_mut().skip(tokens.len() - SPECIALS.len()) {
        *t = 3;
    }
    let mut body = W(Vec::new(), 0);
    // A40 (Clef): the same tensors and keys under the architecture name `clef` (the Clef backbone is a Qwen3.5)
    let arch = if AS_CLEF.with(|c| c.get()) { "clef" } else { ["qwen35", "qwen35moe", "qwen3next"][sp.kind as usize] };
    body.kv_str("general.architecture", arch);
    body.kv_u32(&format!("{arch}.block_count"), sp.n_layer as u32);
    body.kv_u32(&format!("{arch}.context_length"), 4096);
    body.kv_u32(&format!("{arch}.embedding_length"), sp.n_embd as u32);
    if sp.kind != 1 {
        body.kv_u32(&format!("{arch}.feed_forward_length"), sp.n_ff as u32);
    }
    if sp.kind != 0 {
        body.kv_u32(&format!("{arch}.expert_count"), sp.ne as u32);
        body.kv_u32(&format!("{arch}.expert_used_count"), sp.nu as u32);
        body.kv_u32(&format!("{arch}.expert_feed_forward_length"), sp.fe as u32);
        body.kv_u32(&format!("{arch}.expert_shared_feed_forward_length"), sp.fsh as u32);
    }
    body.kv_u32(&format!("{arch}.attention.head_count"), sp.n_head as u32);
    body.kv_u32(&format!("{arch}.attention.head_count_kv"), sp.n_kv as u32);
    body.kv_u32(&format!("{arch}.attention.key_length"), sp.hd as u32);
    body.kv_u32(&format!("{arch}.attention.value_length"), sp.hd as u32);
    body.kv_u32(&format!("{arch}.rope.dimension_count"), sp.n_rot as u32);
    if sp.kind != 2 {
        body.kv_i32s(&format!("{arch}.rope.dimension_sections"), sections);
    }
    body.kv_f32(&format!("{arch}.rope.freq_base"), THETA);
    body.kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), EPS);
    body.kv_u32(&format!("{arch}.ssm.conv_kernel"), sp.conv_k as u32);
    body.kv_u32(&format!("{arch}.ssm.state_size"), sp.s as u32);
    body.kv_u32(&format!("{arch}.ssm.group_count"), sp.h_k as u32);
    body.kv_u32(&format!("{arch}.ssm.time_step_rank"), sp.h_v as u32);
    body.kv_u32(&format!("{arch}.ssm.inner_size"), (sp.s * sp.h_v) as u32);
    body.kv_u32(&format!("{arch}.full_attention_interval"), sp.interval as u32);
    if w.iter().any(|t| t.name.contains(".nextn.")) {
        body.kv_u32(&format!("{arch}.nextn_predict_layers"), 1); // A68: the caller counts the block in `sp.n_layer`
    }
    body.kv_str("tokenizer.ggml.model", "gpt2");
    body.kv_str("tokenizer.ggml.pre", if sp.kind == 2 { "qwen2" } else { "qwen35" });
    body.kv_strs("tokenizer.ggml.tokens", &tokens);
    body.kv_strs("tokenizer.ggml.merges", &merges);
    body.kv_i32s("tokenizer.ggml.token_type", &types);
    body.kv_u32("tokenizer.ggml.eos_token_id", (tokens.len() - 3) as u32);
    body.kv_str("tokenizer.chat_template", tpl);
    let blobs: Vec<(u32, Vec<u8>)> = HOOK.with(|h| {
        let h = h.borrow();
        if let Some(h) = h.as_ref() {
            (h.meta)(&mut body);
        }
        let plain = |t: &T| (0, t.data.iter().flat_map(|v| v.to_le_bytes()).collect()); // 0 = F32
        w.iter().map(|t| h.as_ref().and_then(|h| (h.pack)(t)).unwrap_or_else(|| plain(t))).collect()
    });
    let mut h = W(Vec::new(), 0);
    h.0.extend(b"GGUF");
    h.u32(3);
    h.u64(w.len() as u64);
    h.u64(body.1);
    h.0.extend(&body.0);
    let mut off = 0u64;
    for (t, (ty, bytes)) in w.iter().zip(&blobs) {
        h.str(&t.name);
        h.u32(t.dims.len() as u32);
        for d in &t.dims {
            h.u64(*d as u64);
        }
        h.u32(*ty);
        h.u64(off);
        off += (bytes.len() as u64).div_ceil(32) * 32;
    }
    while h.0.len() % 32 != 0 {
        h.0.push(0);
    }
    for (_, bytes) in &blobs {
        h.0.extend(bytes);
        while h.0.len() % 32 != 0 {
            h.0.push(0);
        }
    }
    std::fs::write(path, &h.0).unwrap();
}

fn sections_of(sp: Spec) -> Vec<i32> {
    let half = (sp.n_rot / 2) as i32;
    let a = half / 2;
    vec![a, half - a - (half - a) / 2, (half - a) / 2, 0]
}

fn tmp_path(tag: &str) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    std::env::temp_dir().join(format!("buriti-q35-{}-{}-{tag}.gguf", std::process::id(), N.fetch_add(1, Relaxed)))
}

fn load_model(sp: Spec, seed: u64, tag: &str) -> (Model, Vec<T>, std::path::PathBuf) {
    let w = make_weights(sp, seed);
    let path = tmp_path(tag);
    write_gguf(sp, &w, &path, &sections_of(sp));
    let m = Model::load_with(&path, false).expect("load the synthetic GGUF");
    (m, w, path)
}

// ------------------------------------------------------------------ naive f64 reference

fn get<'a>(w: &'a [T], name: &str) -> &'a [f32] {
    &w.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}")).data
}

fn lin(x: &[f64], w: &[f32], rows: usize) -> Vec<f64> {
    let cols = x.len();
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

/// Logits of the last token, in f64 (only K and V go through f16, as the engine's cache does).
fn ref_logits(sp: Spec, w: &[T], tokens: &[u32]) -> Vec<f64> {
    let embd = get(w, "token_embd.weight");
    let xs = tokens.iter().map(|&tk| embd[tk as usize * sp.n_embd..(tk as usize + 1) * sp.n_embd].iter().map(|&v| v as f64).collect()).collect();
    let xn = rms_ref(&ref_hidden(sp, w, xs), get(w, "output_norm.weight"));
    (0..vocab().0.len()).map(|r| (0..sp.n_embd).map(|c| embd[r * sp.n_embd + c] as f64 * xn[c]).sum::<f64>()).collect()
}

/// The residual stream after the layers for the last of the input rows `xs` (positions 0, 1, ...), before the output norm.
fn ref_hidden(sp: Spec, w: &[T], xs: Vec<Vec<f64>>) -> Vec<f64> {
    let (hd, n_head, n_kv, s) = (sp.hd, sp.n_head, sp.n_kv, sp.s);
    let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
    let group = n_head / n_kv;
    let (key_dim, value_dim) = (s * sp.h_k, s * sp.h_v);
    let conv_dim = 2 * key_dim + value_dim;
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut vs: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer]; // conv inputs of every past token
    // state per layer and value head: m[i][j], i = key index, j = value index
    let mut st: Vec<Vec<Vec<f64>>> = vec![vec![vec![0f64; s * s]; sp.h_v]; sp.n_layer];
    let mut last = Vec::new();
    for (pos, x0) in xs.into_iter().enumerate() {
        let mut x = x0;
        for li in 0..sp.n_layer {
            let p = |n: &str| get(w, &format!("blk.{li}.{n}"));
            let xn = rms_ref(&x, p("attn_norm.weight"));
            let mixed: Vec<f64> = if is_lin(sp, li) {
                let qkv = lin(&xn, p("attn_qkv.weight"), conv_dim);
                let z = lin(&xn, p("attn_gate.weight"), value_dim);
                let (braw, araw) = if sp.kind == 2 {
                    // fused: per key head g, 2r values: r betas then r alphas (value heads g*r .. g*r + r)
                    let ba = lin(&xn, p("ssm_ba.weight"), 2 * sp.h_v);
                    let r = sp.h_v / sp.h_k;
                    let mut b = vec![0f64; sp.h_v];
                    let mut a = vec![0f64; sp.h_v];
                    for g in 0..sp.h_k {
                        for j in 0..r {
                            b[g * r + j] = ba[g * 2 * r + j];
                            a[g * r + j] = ba[g * 2 * r + r + j];
                        }
                    }
                    (b, a)
                } else {
                    (lin(&xn, p("ssm_beta.weight"), sp.h_v), lin(&xn, p("ssm_alpha.weight"), sp.h_v))
                };
                hist[li].push(qkv);
                let conv_w = p("ssm_conv1d.weight");
                let ck = sp.conv_k;
                let mut c = vec![0f64; conv_dim];
                for ch in 0..conv_dim {
                    let mut sum = 0f64;
                    for i in 0..ck {
                        // tap i multiplies the input `ck - 1 - i` tokens back
                        let back = ck - 1 - i;
                        if pos >= back {
                            sum += conv_w[ch * ck + i] as f64 * hist[li][pos - back][ch];
                        }
                    }
                    c[ch] = silu_ref(sum);
                }
                let l2 = |v: &[f64]| -> Vec<f64> {
                    let n = v.iter().map(|a| a * a).sum::<f64>() + EPS as f64;
                    v.iter().map(|a| a / n.sqrt()).collect()
                };
                let mut core = vec![0f64; value_dim];
                for h in 0..sp.h_v {
                    // Qwen3.5: the ggml broadcast (h % H_k); Qwen3-Next: q and k repeated "interleaved" (h / r)
                    let kh = if sp.kind == 2 { h / (sp.h_v / sp.h_k) } else { h % sp.h_k };
                    let q = l2(&c[kh * s..(kh + 1) * s]);
                    let k = l2(&c[key_dim + kh * s..key_dim + (kh + 1) * s]);
                    let v = &c[2 * key_dim + h * s..2 * key_dim + (h + 1) * s];
                    let sp_ = {
                        let a = araw[h] + p("ssm_dt.bias")[h] as f64;
                        if a > 20.0 { a } else { (1.0 + a.exp()).ln() }
                    };
                    let g = sp_ * p("ssm_a")[h] as f64;
                    let beta = sig(braw[h]);
                    let m = &mut st[li][h];
                    for a in m.iter_mut() {
                        *a *= g.exp();
                    }
                    let kv_mem: Vec<f64> = (0..s).map(|j| (0..s).map(|i| m[i * s + j] * k[i]).sum()).collect();
                    for j in 0..s {
                        let d = (v[j] - kv_mem[j]) * beta;
                        for i in 0..s {
                            m[i * s + j] += k[i] * d;
                        }
                    }
                    let out: Vec<f64> = (0..s).map(|j| (0..s).map(|i| m[i * s + j] * q[i]).sum::<f64>() / (s as f64).sqrt()).collect();
                    let nrm = rms_ref(&out, p("ssm_norm.weight"));
                    for j in 0..s {
                        core[h * s + j] = nrm[j] * silu_ref(z[h * s + j]);
                    }
                }
                lin(&core, p("ssm_out.weight"), sp.n_embd)
            } else {
                let qf = lin(&xn, p("attn_q.weight"), 2 * q_dim);
                let mut k = lin(&xn, p("attn_k.weight"), kv_dim);
                let v = lin(&xn, p("attn_v.weight"), kv_dim);
                let mut q = vec![0f64; q_dim];
                let mut gate = vec![0f64; q_dim];
                for h in 0..n_head {
                    let qh = rms_ref(&qf[h * 2 * hd..h * 2 * hd + hd], p("attn_q_norm.weight"));
                    q[h * hd..(h + 1) * hd].copy_from_slice(&qh);
                    gate[h * hd..(h + 1) * hd].copy_from_slice(&qf[h * 2 * hd + hd..(h + 1) * 2 * hd]);
                }
                for h in 0..n_kv {
                    let kh = rms_ref(&k[h * hd..(h + 1) * hd], p("attn_k_norm.weight"));
                    k[h * hd..(h + 1) * hd].copy_from_slice(&kh);
                }
                // NeoX rotation of the first n_rot dimensions
                let rot = |vec: &mut [f64], heads: usize| {
                    for h in 0..heads {
                        for i in 0..sp.n_rot / 2 {
                            let ang = pos as f64 * (THETA as f64).powf(-(2.0 * i as f64) / sp.n_rot as f64);
                            let (sn, cs) = ang.sin_cos();
                            let (a, b) = (vec[h * hd + i], vec[h * hd + i + sp.n_rot / 2]);
                            vec[h * hd + i] = a * cs - b * sn;
                            vec[h * hd + i + sp.n_rot / 2] = a * sn + b * cs;
                        }
                    }
                };
                rot(&mut q, n_head);
                rot(&mut k, n_kv);
                ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
                vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
                let mut att = vec![0f64; q_dim];
                for h in 0..n_head {
                    let g = h / group;
                    let sc: Vec<f64> = (0..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() / (hd as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let zsum: f64 = e.iter().sum();
                    for d in 0..hd {
                        att[h * hd + d] = (0..=pos).map(|t| e[t] / zsum * vs[li][t][g * hd + d]).sum::<f64>() * sig(gate[h * hd + d]);
                    }
                }
                lin(&att, p("attn_output.weight"), sp.n_embd)
            };
            for i in 0..sp.n_embd {
                x[i] += mixed[i];
            }
            let xn = rms_ref(&x, p("post_attention_norm.weight"));
            let swiglu = |wg: &[f32], wu: &[f32], wd: &[f32], width: usize| -> Vec<f64> {
                let g = lin(&xn, wg, width);
                let u = lin(&xn, wu, width);
                let hid: Vec<f64> = g.iter().zip(&u).map(|(a, b)| silu_ref(*a) * b).collect();
                lin(&hid, wd, sp.n_embd)
            };
            let down: Vec<f64> = if sp.kind == 0 {
                swiglu(p("ffn_gate.weight"), p("ffn_up.weight"), p("ffn_down.weight"), sp.n_ff)
            } else {
                // softmax over all experts, the top nu (ties: lower index), renormalised, then the sigmoid-gated shared expert
                let logits = lin(&xn, p("ffn_gate_inp.weight"), sp.ne);
                let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                let mut order: Vec<usize> = (0..sp.ne).collect();
                order.sort_by(|&a, &b| e[b].partial_cmp(&e[a]).unwrap().then(a.cmp(&b)));
                let chosen = &order[..sp.nu];
                let wsum: f64 = chosen.iter().map(|&i| e[i] / z).sum();
                let (ge, ue, de) = (p("ffn_gate_exps.weight"), p("ffn_up_exps.weight"), p("ffn_down_exps.weight"));
                let mut acc = vec![0f64; sp.n_embd];
                for &ex in chosen {
                    let o = swiglu(&ge[ex * sp.fe * sp.n_embd..(ex + 1) * sp.fe * sp.n_embd], &ue[ex * sp.fe * sp.n_embd..(ex + 1) * sp.fe * sp.n_embd], &de[ex * sp.n_embd * sp.fe..(ex + 1) * sp.n_embd * sp.fe], sp.fe);
                    for i in 0..sp.n_embd {
                        acc[i] += e[ex] / z / wsum * o[i];
                    }
                }
                let sh = swiglu(p("ffn_gate_shexp.weight"), p("ffn_up_shexp.weight"), p("ffn_down_shexp.weight"), sp.fsh);
                let gate = sig(p("ffn_gate_inp_shexp.weight").iter().zip(&xn).map(|(a, b)| *a as f64 * b).sum::<f64>());
                (0..sp.n_embd).map(|i| acc[i] + sh[i] * gate).collect()
            };
            for i in 0..sp.n_embd {
                x[i] += down[i];
            }
        }
        last = x;
    }
    last
}

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 250 + 1).collect()
}

/// Largest difference between the engine's logits (token by token AND in batches) and the reference.
fn engine_vs_ref(sp: Spec, seed: u64, ntok: usize, plant: u32) -> (f64, f64, f64) {
    let (m, w, path) = load_model(sp, seed, "ref");
    let tk = toks(ntok, seed as u32);
    let want = ref_logits(sp, &w, &tk);
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    PLANT.store(plant, Relaxed);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [5usize, 4, ntok - 9] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    PLANT.store(0, Relaxed);
    let diff = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    let r = (diff(&a.logits), diff(&b.logits), scale);
    drop(m);
    let _ = std::fs::remove_file(&path);
    r
}

fn tol(scale: f64) -> f64 {
    3e-3 * scale.max(1.0)
}

#[test]
fn matches_naive_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, seed) in [(SMALL, 7u64), (OTHER, 9), (MOE35, 13), (NEXT, 17)] {
        let (d1, d2, scale) = engine_vs_ref(sp, seed, 14, 0);
        eprintln!("layers={} h_k={} h_v={}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2})", sp.n_layer, sp.h_k, sp.h_v);
        assert!(d1 < tol(scale), "token by token is far from the reference: {d1} (tol {})", tol(scale));
        assert!(d2 < tol(scale), "batch is far from the reference: {d2}");
    }
}

/// A defect planted in each new operation: the test above must fail (principle 3).
#[test]
fn planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let names = [
        (1, "gate sign (decay above 1)"),
        (2, "beta without sigmoid"),
        (3, "no softplus on alpha"),
        (4, "conv state off by one"),
        (5, "conv taps reversed"),
        (6, "no SiLU after the convolution"),
        (7, "no L2 norm of q and k"),
        (8, "no 1/sqrt(S) on the output"),
        (9, "key head h / (H_v/H_k) instead of h % H_k"),
        (10, "no silu(z) in the gated norm"),
        (11, "no sigmoid output gate on the attention"),
        (12, "output gate taken from the query half"),
        (13, "adjacent-pair RoPE instead of NeoX"),
        (14, "FFN input without the post-attention norm"),
        (15, "no RMS norm on the query"),
        (16, "state is never decayed"),
    ];
    for (id, what) in names {
        let (d1, _d2, scale) = engine_vs_ref(SMALL, 7, 14, id);
        eprintln!("defect {id} ({what}): diff {d1:.3e} (tol {:.1e})", tol(scale));
        assert!(d1 > 3.0 * tol(scale), "the defect '{what}' was NOT detected (diff {d1})");
    }
}

/// Defects planted in the pieces only the MoE and Qwen3-Next variants have (principle 3).
#[test]
fn planted_bugs_are_caught_moe_and_next() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, id, what) in [
        (MOE35, 41, "shared expert not scaled by its sigmoid gate"),
        (NEXT, 41, "shared expert not scaled by its sigmoid gate (Qwen3-Next)"),
        (NEXT, 40, "ssm_ba read as [all beta | all alpha] instead of grouped per key head"),
        (NEXT, 9, "Qwen3-Next key head h % H_k (the Qwen3.5 mapping) instead of h / r"),
        (MOE35, 9, "Qwen3.5-MoE key head h / r (the Next mapping) instead of h % H_k"),
    ] {
        let (d1, _d2, scale) = engine_vs_ref(sp, 17, 14, id);
        eprintln!("defect {id} ({what}): diff {d1:.3e} (tol {:.1e})", tol(scale));
        assert!(d1 > 3.0 * tol(scale), "the defect '{what}' was NOT detected (diff {d1})");
    }
    // routing weights not renormalised (a flag of the shared MoE code): flip it on a loaded model
    for sp in [MOE35, NEXT] {
        let (mut m, w, path) = load_model(sp, 17, "moenorm");
        let tk = toks(14, 17);
        let want = ref_logits(sp, &w, &tk);
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        m.cfg.moe_norm = false;
        let mut a = m.new_session(64);
        for (i, &t) in tk.iter().enumerate() {
            m.forward(&mut a, t, i, i == tk.len() - 1);
        }
        let d = a.logits.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        eprintln!("moe_norm=false: diff {d:.3e} (tol {:.1e})", tol(scale));
        assert!(d > 3.0 * tol(scale), "routing weights without renormalisation were NOT detected");
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// The loader refuses what it cannot run: a scale of the routing weights, a missing shared expert, a wrong expert shape.
#[test]
fn moe_loader_refusals() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = tmp_path("moe-bad");
    let mut w = make_weights(MOE35, 3);
    w.retain(|t| t.name != "blk.1.ffn_gate_inp_shexp.weight");
    write_gguf(MOE35, &w, &path, &sections_of(MOE35));
    assert!(Model::load_with(&path, false).is_err(), "a missing shared-expert gate must be an error");
    let mut w = make_weights(MOE35, 3);
    w.iter_mut().find(|t| t.name == "blk.0.ffn_down_exps.weight").unwrap().dims = vec![MOE35.fe, MOE35.n_embd, MOE35.ne - 1];
    w.iter_mut().find(|t| t.name == "blk.0.ffn_down_exps.weight").unwrap().data.truncate(MOE35.fe * MOE35.n_embd * (MOE35.ne - 1));
    write_gguf(MOE35, &w, &path, &sections_of(MOE35));
    assert!(Model::load_with(&path, false).is_err(), "a wrong expert count must be an error");
    // Qwen3-Next without the fused tensor
    let mut w = make_weights(NEXT, 3);
    w.retain(|t| t.name != "blk.0.ssm_ba.weight");
    write_gguf(NEXT, &w, &path, &sections_of(NEXT));
    assert!(Model::load_with(&path, false).is_err());
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ A39: Qwen3-Next with the fused `ssm_in` projection

/// Qwen3-Next with 3 key heads and 2 value heads per key head (`NEXT` has 2 key heads and 3 per key head): the grouping of v and z per key head
/// differs from the grouping per value head index in both.
const NEXT2: Spec = Spec { n_layer: 4, n_embd: 48, n_head: 4, n_kv: 2, hd: 16, n_rot: 8, n_ff: 80, s: 8, h_k: 3, h_v: 6, conv_k: 4, interval: 2, kind: 2, ne: 8, nu: 2, fe: 32, fsh: 16 };

/// INDEPENDENT reference of the file layout of llama.cpp (`build_qkvz`): replaces `attn_qkv` + `attn_gate` of every recurrent layer by ONE
/// `ssm_in` whose rows, per key head g, are `[q_g (S rows) | k_g (S rows) | v of value heads g*r .. g*r + r (r * S rows) | z of the same (r * S rows)]`.
/// It copies whole rows one by one, from the same logical weights, with no code shared with the engine.
fn fuse_qkvz(sp: Spec, w: &mut Vec<T>) {
    let (key_dim, value_dim) = (sp.s * sp.h_k, sp.s * sp.h_v);
    let conv_dim = 2 * key_dim + value_dim;
    let (e, s, r) = (sp.n_embd, sp.s, sp.h_v / sp.h_k);
    for i in 0..sp.n_layer {
        if !is_lin(sp, i) {
            continue;
        }
        let qn = format!("blk.{i}.attn_qkv.weight");
        let zn = format!("blk.{i}.attn_gate.weight");
        let qkv = get(&w[..], &qn).to_vec();
        let z = get(&w[..], &zn).to_vec();
        let mut data: Vec<f32> = Vec::with_capacity((conv_dim + value_dim) * e);
        for g in 0..sp.h_k {
            for d in 0..s {
                let row = g * s + d; // q row of key head g
                data.extend_from_slice(&qkv[row * e..(row + 1) * e]);
            }
            for d in 0..s {
                let row = key_dim + g * s + d; // k row of key head g
                data.extend_from_slice(&qkv[row * e..(row + 1) * e]);
            }
            for j in 0..r {
                for d in 0..s {
                    let row = 2 * key_dim + (g * r + j) * s + d; // v row of value head g * r + j
                    data.extend_from_slice(&qkv[row * e..(row + 1) * e]);
                }
            }
            for j in 0..r {
                for d in 0..s {
                    let row = (g * r + j) * s + d; // z row of value head g * r + j
                    data.extend_from_slice(&z[row * e..(row + 1) * e]);
                }
            }
        }
        assert_eq!(data.len(), (conv_dim + value_dim) * e);
        w.retain(|t| t.name != zn);
        let t = w.iter_mut().find(|t| t.name == qn).unwrap();
        t.name = format!("blk.{i}.ssm_in.weight");
        t.dims = vec![e, conv_dim + value_dim];
        t.data = data;
    }
}

/// Logits of the last token, token by token and in batches, of the model made from `w` with the defect `plant` on while loading and running.
/// `None` = the file was refused.
fn logits_of(sp: Spec, w: &[T], seed: u64, tag: &str, plant: u32) -> Option<(Vec<f32>, Vec<f32>)> {
    let path = tmp_path(tag);
    write_gguf(sp, w, &path, &sections_of(sp));
    PLANT.store(plant, Relaxed);
    let m = match Model::load_with(&path, false) {
        Ok(m) => m,
        Err(_) => {
            PLANT.store(0, Relaxed);
            let _ = std::fs::remove_file(&path);
            return None;
        }
    };
    let tk = toks(14, seed as u32);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [5usize, 4, 5] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    PLANT.store(0, Relaxed);
    let r = (a.logits.clone(), b.logits.clone());
    drop(m);
    let _ = std::fs::remove_file(&path);
    Some(r)
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The fused `ssm_in` file gives the same logits, bit by bit (token by token and batch), as the split tensors of the same weights, and both
/// are close to the f64 reference. Both specs have more than one value head per key head.
#[test]
fn qkvz_fused_ssm_in_equals_the_split_tensors() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, seed) in [(NEXT, 17u64), (NEXT2, 19)] {
        let w = make_weights(sp, seed);
        let mut f = make_weights(sp, seed);
        fuse_qkvz(sp, &mut f);
        assert!(f.iter().any(|t| t.name == "blk.0.ssm_in.weight"), "the fused builder did not write ssm_in");
        assert!(!f.iter().any(|t| t.name == "blk.0.attn_qkv.weight" || t.name == "blk.0.attn_gate.weight"), "the fused file still has the split names");
        let (s1, b1) = logits_of(sp, &w, seed, "qkvz-split", 0).expect("the split file must load");
        let (s2, b2) = logits_of(sp, &f, seed, "qkvz-fused", 0).expect("the fused ssm_in file must load (qkvz fused path)");
        assert!(same_bits(&s1, &s2), "fused ssm_in: token-by-token logits differ from the split tensors");
        assert!(same_bits(&b1, &b2), "fused ssm_in: batch logits differ from the split tensors");
        let want = ref_logits(sp, &w, &toks(14, seed as u32));
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let d = s2.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        assert!(d < tol(scale), "fused ssm_in is far from the f64 reference: {d}");
    }
}

/// Defects planted in the de-interleaving of the fused projection (principle 3): the logits must leave those of the split tensors.
#[test]
fn qkvz_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, seed) in [(NEXT, 17u64), (NEXT2, 19)] {
        let w = make_weights(sp, seed);
        let mut f = make_weights(sp, seed);
        fuse_qkvz(sp, &mut f);
        let (good, _) = logits_of(sp, &w, seed, "qkvz-split", 0).expect("the split file must load");
        let scale = good.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
        for (id, what) in [(390u32, "q and k swapped inside the key-head group"), (391, "v and z swapped inside the key-head group"), (392, "v and z grouped by value head index instead of by key head")] {
            let (bad, _) = logits_of(sp, &f, seed, "qkvz-plant", id).expect("the fused file must load");
            let d = bad.iter().zip(&good).map(|(a, b)| (*a as f64 - *b as f64).abs()).fold(0f64, f64::max);
            assert!(d > 3.0 * tol(scale), "the defect '{what}' was NOT detected (diff {d}, h_k {}, h_v {})", sp.h_k, sp.h_v);
        }
        // the fused path never taken: the file is refused as before (`missing tensor: blk.0.attn_qkv.weight`)
        assert!(logits_of(sp, &f, seed, "qkvz-plant", 393).is_none(), "with the fused path never taken the ssm_in file must be refused");
    }
}

/// A fused projection with the wrong number of rows (not 2 * key_dim + 2 * value_dim) is an error, never a silent mis-read.
#[test]
fn qkvz_fused_with_wrong_rows_is_refused() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut f = make_weights(NEXT, 3);
    fuse_qkvz(NEXT, &mut f);
    let t = f.iter_mut().find(|t| t.name == "blk.0.ssm_in.weight").unwrap();
    t.dims[1] -= 1;
    let n = t.dims[0] * t.dims[1];
    t.data.truncate(n);
    assert!(logits_of(NEXT, &f, 3, "qkvz-bad", 0).is_none(), "an ssm_in with the wrong number of rows must be refused");
}

/// The merged Qwen3.5 tensors of the current llama.cpp converter (`_SHARED_INPUT_MERGES` in conversion/qwen.py at b13683: `torch.cat([first, second], dim=0)`).
fn merge_shared_inputs(sp: Spec, w: &mut Vec<T>) {
    for i in (0..sp.n_layer).filter(|&i| is_lin(sp, i)) {
        for (first, second, merged) in [("attn_qkv", "attn_gate", "attn_qkv_gate"), ("ssm_beta", "ssm_alpha", "ssm_beta_alpha")] {
            let name = |x: &str| format!("blk.{i}.{x}.weight");
            let tail = get(&w[..], &name(second)).to_vec();
            w.retain(|t| t.name != name(second));
            let t = w.iter_mut().find(|t| t.name == name(first)).unwrap();
            t.name = name(merged);
            t.data.extend_from_slice(&tail);
            t.dims = vec![sp.n_embd, t.data.len() / sp.n_embd];
        }
    }
}

/// A file with the merged tensors gives the logits of the split file bit by bit, the two orders are checked by planted defects, and a wrong
/// number of rows is refused.
#[test]
fn a71_qkvz_merged_qwen35_tensors_equal_the_split_ones() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, seed) in [(SMALL, 23u64), (OTHER, 29), (MOE35, 31)] {
        let w = make_weights(sp, seed);
        let mut f = make_weights(sp, seed);
        merge_shared_inputs(sp, &mut f);
        assert!(f.iter().any(|t| t.name == "blk.0.attn_qkv_gate.weight") && !f.iter().any(|t| t.name == "blk.0.ssm_alpha.weight"), "the builder did not merge");
        let (s1, b1) = logits_of(sp, &w, seed, "merged-split", 0).expect("the split file must load");
        let (s2, b2) = logits_of(sp, &f, seed, "merged-one", 0).expect("the merged file must load");
        assert!(same_bits(&s1, &s2) && same_bits(&b1, &b2), "the merged tensors give other logits");
        for id in [394u32, 395] {
            let (bad, _) = logits_of(sp, &f, seed, "merged-plant", id).expect("the merged file must load");
            assert!(!same_bits(&bad, &s1), "planted {id} was NOT detected");
        }
        let t = f.iter_mut().find(|t| t.name == "blk.0.attn_qkv_gate.weight").unwrap();
        t.dims[1] -= 1;
        let n = t.dims[0] * t.dims[1];
        t.data.truncate(n);
        assert!(logits_of(sp, &f, seed, "merged-bad", 0).is_none(), "a merged tensor with a row missing must be refused");
    }
}

/// Principle 1: the batch prefill is identical to token by token: logits, KV bytes and the state bytes.
fn strict_batch_check(sp: Spec, ntok: usize) -> (bool, bool, bool) {
    let (m, _w, path) = load_model(sp, 21, "batch");
    let tk = toks(ntok, 3);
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
    let state_eq = a.rec.as_ref().unwrap().bytes() == b.rec.as_ref().unwrap().bytes();
    drop(m);
    let _ = std::fs::remove_file(&path);
    (logits_eq, kv_eq, state_eq)
}

#[test]
fn batch_equals_sequential_strict() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, OTHER, MOE35, NEXT] {
        let (l, kv, st) = strict_batch_check(sp, 21);
        assert!(l, "batch logits differ (bit by bit) from token by token");
        assert!(kv, "batch KV bytes differ from token by token");
        assert!(st, "batch recurrent-state bytes differ from token by token");
    }
}

#[test]
fn batch_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (id, what) in [(20, "different summation order in the delta rule, batch only"), (21, "RoPE position off by one, batch only")] {
        PLANT.store(id, Relaxed);
        let (l, kv, st) = strict_batch_check(SMALL, 21);
        PLANT.store(0, Relaxed);
        eprintln!("defect {id} ({what}): logits equal={l}, KV equal={kv}, state equal={st}");
        assert!(!(l && kv && st), "the defect '{what}' was NOT detected by the strict equality");
    }
}

/// The state follows the session: continuing from another position is refused loudly, never computed silently.
#[test]
#[should_panic(expected = "recurrent state is at position")]
fn a_call_that_does_not_continue_from_the_state_panics() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 5, "gap");
    let mut s = m.new_session(64);
    m.forward(&mut s, 5, 0, false);
    let _ = std::fs::remove_file(&path);
    m.forward(&mut s, 6, 3, false);
}

// ------------------------------------------------------------------ loader

#[test]
fn rejects_inconsistent_hyperparameters() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(SMALL, 3);
    // sections that do not add up to the rotary pairs
    let path = tmp_path("bad-sections");
    write_gguf(SMALL, &w, &path, &[1, 1, 1, 0]);
    assert!(Model::load_with(&path, false).is_err());
    // the 4th section used (text-only is the only supported case)
    write_gguf(SMALL, &w, &path, &[1, 1, 1, 1]);
    assert!(Model::load_with(&path, false).is_err());
    // a state size that is not a multiple of 8, and value heads that are not a multiple of the key heads
    let bad = Spec { h_v: 3, h_k: 2, ..SMALL };
    let wb = make_weights(bad, 3);
    write_gguf(bad, &wb, &path, &sections_of(bad));
    assert!(Model::load_with(&path, false).is_err());
    // shapes: a tensor of the wrong size
    let mut w2 = make_weights(SMALL, 3);
    w2.iter_mut().find(|t| t.name == "blk.0.ssm_out.weight").unwrap().dims = vec![8, 8];
    write_gguf(SMALL, &w2, &path, &sections_of(SMALL));
    assert!(Model::load_with(&path, false).is_err());
    // a missing tensor
    let mut w3 = make_weights(SMALL, 3);
    w3.retain(|t| t.name != "blk.0.ssm_a");
    write_gguf(SMALL, &w3, &path, &sections_of(SMALL));
    assert!(Model::load_with(&path, false).is_err());
    let _ = std::fs::remove_file(&path);
}

#[test]
fn memory_plan_numbers() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 3, "mem");
    let q = m.q35.as_ref().unwrap();
    // 2 linear layers: h_v * S * S + conv_dim * (k - 1) floats each
    let conv_dim = 2 * 16 + 32;
    assert_eq!(q.state_bytes(), 2 * (4 * 8 * 8 + conv_dim * 3) * 4);
    let s = m.new_session(64);
    // only the attention layers hold a KV cache
    assert!(s.k[0].is_empty() && s.v[0].is_empty() && !s.k[1].is_empty() && s.k[2].is_empty() && !s.v[3].is_empty());
    assert_eq!(s.rec.as_ref().unwrap().bytes().len(), q.state_bytes());
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ chat template

#[test]
fn chat_prompt_follows_the_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 3, "chat");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let ids = m.tok.chat_prompt(&[msg("system", "  S \n"), msg("user", " hello "), msg("assistant", "<think>x</think>\n\nans"), msg("user", "q")]);
    let text: String = m.tok.render_all(&ids);
    assert_eq!(text, "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\nans<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert_eq!(*ids.first().unwrap(), m.tok.lookup_text("<|im_start|>").unwrap(), "the role marker is the special token");
    // no default system message, tools are refused rather than guessed
    assert!(!text.contains("You are"));
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ state reuse across requests (D167)

use crate::native::{reusable_prefix, run, Bytes, Kind, Sampling, Stops};
use tokio::sync::mpsc;

fn greedy() -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
}

/// What the engine sent, byte for byte (the A44 reuse tests read `cached_tokens` from it).
fn go_raw(model: &Model, sess: &mut Session, prompt: &[u32], max_new: usize) -> String {
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(model, sess, prompt.to_vec(), max_new, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    out
}

/// `go_raw` with `cached_tokens` set to 0: the tests that compare a reused run with a fresh one compare the text, and that number differs by design.
fn go(model: &Model, sess: &mut Session, prompt: &[u32], max_new: usize) -> String {
    crate::native::norm_cached(go_raw(model, sess, prompt, max_new))
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// `prev` then `next` in the SAME session (with reuse) against `next` in a fresh session. Returns the tokens reused.
/// Reusing must change nothing: the text sent, the tokens, the logits, the KV bytes and the state bytes.
fn check_case(m: &Model, name: &str, prev: &[u32], next: &[u32]) -> usize {
    check_case_ctx(m, name, prev, next, 64)
}

fn check_case_ctx(m: &Model, name: &str, prev: &[u32], next: &[u32], ctx: usize) -> usize {
    let mut fresh = m.new_session(ctx);
    let want = go(m, &mut fresh, next, 4);
    let mut reused = m.new_session(ctx);
    go(m, &mut reused, prev, 4);
    // what `run` will keep: ask the same function (it also restores or clears the state; asking twice is harmless)
    let kept = reusable_prefix(&mut reused, next, false, None);
    let got = go(m, &mut reused, next, 4);
    assert_eq!(got, want, "{name}: the text sent to the client differs with reuse");
    assert_eq!(reused.tokens, fresh.tokens, "{name}: tokens differ");
    assert_eq!(reused.logits, fresh.logits, "{name}: logits differ with reuse (strict equality)");
    assert_eq!(reused.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "{name}: recurrent state differs with reuse");
    let kv = m.cfg.n_kv * m.cfg.head_dim;
    let n = reused.tokens.len() * kv;
    let (rk, rv) = reused.kv();
    let (fk, fv) = fresh.kv();
    for l in 0..rk.len() {
        if !rk[l].is_empty() {
            assert!(rk[l][..n] == fk[l][..n] && rv[l][..n] == fv[l][..n], "{name}: KV of layer {l} differs with reuse");
        }
    }
    kept
}

#[test]
fn reuse_equals_full_prefill() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, OTHER, MOE35, NEXT] {
        let (m, _w, path) = load_model(sp, 11, "reuse");
        let a = toks(30, 5);
        let mut append = a.clone();
        append.extend(toks(8, 9));
        let mut middle = a[..12].to_vec();
        middle.extend(toks(10, 17));
        let shorter = a[..9].to_vec();
        let mut disjoint = toks(20, 23);
        disjoint[0] = a[0] % 200 + 3;
        // appending: the checkpoint (30 - 1 tokens) is reused
        assert_eq!(check_case(&m, "append", &a, &append), 29);
        // identical prompt: the checkpoint again (the last token is recomputed)
        assert_eq!(check_case(&m, "identical", &a, &a), 29);
        // edits before the checkpoint, a shorter prompt and a disjoint one: nothing can be kept (the state cannot be cut)
        assert_eq!(check_case(&m, "edit-middle", &a, &middle), 0);
        assert_eq!(check_case(&m, "shorter", &a, &shorter), 0);
        assert_eq!(check_case(&m, "disjoint", &a, &disjoint), 0);
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// The live state is reused when the new prompt continues exactly from everything the session computed (prompt + reply).
#[test]
fn reuse_of_the_live_state_after_a_reply() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "live");
    let a = toks(20, 5);
    let mut s = m.new_session(64);
    go(&m, &mut s, &a, 4);
    assert!(s.tokens.len() > a.len(), "the test needs a reply");
    let mut next = s.tokens.clone();
    next.extend(toks(5, 31));
    let mut fresh = m.new_session(64);
    let want = go(&m, &mut fresh, &next, 3);
    let kept = reusable_prefix(&mut s, &next, false, None);
    assert_eq!(lcp(&s.tokens, &next), s.tokens.len());
    assert_eq!(kept, next.len() - 5, "everything the session computed is reused");
    let got = go(&m, &mut s, &next, 3);
    assert_eq!(got, want);
    assert_eq!(s.logits, fresh.logits);
    assert_eq!(s.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes());
    let _ = std::fs::remove_file(&path);
}

/// The planted defects of the reuse rules must break `reuse_equals_full_prefill`'s checks.
#[test]
fn planted_reuse_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "reuse-bug");
    let a = toks(30, 5);
    let mut disjoint = toks(20, 23);
    disjoint[0] = a[0] % 200 + 3;
    let mut append = a.clone();
    append.extend(toks(8, 9));
    // 31: the old state is kept while the cache starts at 0 (state not reset between conversations)
    PLANT.store(31, Relaxed);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case(&m, "disjoint", &a, &disjoint)));
    PLANT.store(0, Relaxed);
    assert!(r.is_err(), "a state not reset between conversations was NOT detected");
    // 30: the checkpoint is never used: it still gives the right numbers but reuses nothing (the expectation of 29 catches it)
    PLANT.store(30, Relaxed);
    let kept = check_case(&m, "append", &a, &append);
    PLANT.store(0, Relaxed);
    assert_eq!(kept, 0, "with the checkpoint disabled nothing is reused");
    assert_ne!(kept, 29);
    let _ = std::fs::remove_file(&path);
}

/// The diagnostic bf16 rounding of the activation (`BURITI_BF16_ACT`): ties to even, exact values untouched.
#[test]
fn bf16_rounding_is_nearest_even() {
    let r = |v: f32| crate::native::quant::round_bf16(&[v])[0];
    assert_eq!(r(1.0), 1.0);
    assert_eq!(r(1.0 + 1.0 / 128.0), 1.0 + 1.0 / 128.0, "already a bf16 value");
    assert_eq!(r(1.0 + 1.0 / 256.0), 1.0, "tie between 1.0 and 1+2^-7 goes to the even one");
    assert_eq!(r(1.0 + 3.0 / 256.0), 1.0 + 1.0 / 64.0, "tie between 1+2^-7 and 1+2^-6 goes to the even one");
    assert_eq!(r(1.0 + 1.0 / 256.0 + 1.0 / 4096.0), 1.0 + 1.0 / 128.0, "above the tie rounds up");
    assert_eq!(r(-1.0 - 1.0 / 256.0), -1.0);
}

/// D172, real file (ignored: needs `BURITI_TEST_MODEL=<Qwen3.5 GGUF>`): the recurrence token by token against batches of
/// several sizes (logits, KV bytes and state bytes bit-identical) and the reuse rules of `run()` on the real weights.
#[test]
#[ignore]
fn real_file_recurrence_and_reuse() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // several files may be given, separated by ';' (e.g. the layer-sliced files of the big models, one after the other)
    for path in std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL").split(';') {
        real_file_check(path);
    }
}

fn real_file_check(path: &str) {
    println!("=== {path}");
    let m = Model::load(std::path::Path::new(path)).expect("load");
    let text = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets slowly behind the distant mountains. Once upon a time, in a small village near the sea, a baker kneaded dough at dawn and 12345 divided by 5 is 2469.";
    let tk = m.tok.encode_plain(text);
    let n = tk.len();
    assert!(n > 50, "need a longer text, got {n}");
    // sanity: the last logits are finite and the top-1 is a real token (a sliced model gives no sensible text, only finite numbers)
    {
        let mut z = m.new_session(256);
        m.forward_batch(&mut z, &tk, 0, true);
        assert!(z.logits.iter().all(|x| x.is_finite()), "non-finite logits");
        let top = z.logits.iter().cloned().fold(f32::MIN, f32::max);
        println!("real file: {} layers, {n} tokens, logits finite, largest {top:.3}", m.cfg.n_layer);
    }
    // 1. token by token against batches: 7 + 32 + rest, and one single batch of 32 + rest
    let mut a = m.new_session(256);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == n - 1);
    }
    for split in [vec![7usize, 32, n - 39], vec![32, n - 32], vec![1, 1, 2, 3, n - 7]] {
        let mut b = m.new_session(256);
        let mut i = 0;
        for chunk in &split {
            m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == n);
            i += chunk;
        }
        assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "logits differ for split {split:?}");
        assert_eq!(a.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes(), "state differs for split {split:?}");
        let kv = m.cfg.n_kv * m.cfg.head_dim;
        for l in 0..m.cfg.n_layer {
            if !a.k[l].is_empty() {
                assert!(a.k[l][..n * kv] == b.k[l][..n * kv] && a.v[l][..n * kv] == b.v[l][..n * kv], "KV of layer {l} differs for split {split:?}");
            }
        }
        println!("real file: split {split:?} bit-identical to token by token ({n} tokens)");
    }
    // 2. state reuse through run()
    let a_ids = tk[..40].to_vec();
    let mut append = a_ids.clone();
    append.extend_from_slice(&tk[40..60]);
    let mut middle = a_ids[..15].to_vec();
    middle.extend_from_slice(&tk[50..n]);
    let shorter = a_ids[..11].to_vec();
    assert_eq!(check_case_ctx(&m, "append", &a_ids, &append, 256), 39);
    assert_eq!(check_case_ctx(&m, "identical", &a_ids, &a_ids, 256), 39);
    assert_eq!(check_case_ctx(&m, "edit-middle", &a_ids, &middle, 256), 0);
    assert_eq!(check_case_ctx(&m, "shorter", &a_ids, &shorter, 256), 0);
    println!("real file: reuse through run() equals a fresh prefill (text, tokens, logits, KV, state): append 39, identical 39, edit 0, shorter 0");
}

/// Where the time goes in a Qwen3.5 forward (ignored: needs `BURITI_TEST_MODEL=<Qwen3.5 GGUF>` and `BURITI_DIAG=1`):
/// prefill in batches of 32 and single-token generation, per-phase milliseconds of `forward_core`.
///   BURITI_TEST_MODEL=... BURITI_DIAG=1 cargo test --bin buriti bench_phases_real -- --ignored --nocapture
#[test]
#[ignore]
fn bench_phases_real() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let m = Model::load(std::path::Path::new(&path)).expect("load");
    let text = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets slowly behind the distant mountains. Once upon a time, in a small village near the sea, a baker kneaded dough at dawn and 12345 divided by 5 is 2469. ";
    let mut tk = m.tok.encode_plain(&text.repeat(4));
    tk.truncate(256);
    let n = tk.len();
    let reset = || {
        for p in super::PH.iter() {
            p.store(0, Relaxed);
        }
    };
    let show = |what: &str, toks: usize, wall: std::time::Duration| {
        let tot: f64 = wall.as_secs_f64() * 1e3;
        println!("--- {what}: {toks} tokens, wall {tot:.1} ms ({:.2} tok/s)", toks as f64 / wall.as_secs_f64());
        for (i, nm) in super::PH_NAMES.iter().enumerate() {
            let ms = super::PH[i].load(Relaxed) as f64 / 1e6;
            println!("    {nm:<20} {ms:9.1} ms {:5.1}%", 100.0 * ms / tot);
        }
    };
    // logits of the real 2B model: generic vs AVX2 over the same prompt (token by token and in batches)
    {
        let mut res = Vec::new();
        for gg in [true, false] {
            super::GDN_GENERIC.store(gg, Relaxed);
            let mut a = m.new_session(512);
            for (i, &t) in tk.iter().enumerate().take(64) {
                m.forward(&mut a, t, i, i == 63);
            }
            let mut b = m.new_session(512);
            m.forward_batch(&mut b, &tk[..64], 0, true);
            res.push((a.logits.clone(), b.logits.clone(), a.rec.as_ref().unwrap().bytes() == b.rec.as_ref().unwrap().bytes()));
        }
        let top = |l: &[f32]| l.iter().enumerate().fold((0, f32::MIN), |m, (i, &v)| if v > m.1 { (i, v) } else { m }).0;
        let d = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let scale = res[0].0.iter().fold(1f32, |m, v| m.max(v.abs()));
        println!("REAL 2B logits (64 tokens, largest logit {scale:.2}): generic vs AVX2 delta rule: token by token max diff {:.2e}, batch {:.2e}, top1 same {}", d(&res[0].0, &res[1].0), d(&res[0].1, &res[1].1), top(&res[0].0) == top(&res[1].0));
        println!("REAL 2B AVX2: batch logits == token by token (bits): {}, state bytes equal: {} {}", res[1].0.iter().zip(&res[1].1).all(|(x, y)| x.to_bits() == y.to_bits()), res[0].2, res[1].2);
    }
    let rounds: usize = std::env::var("BURITI_BENCH_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    for round in 0..rounds {
        let generic = round % 2 == 0;
        super::GDN_GENERIC.store(generic, Relaxed);
        let lbl = if generic { "generic" } else { "avx2" };
        reset();
        let mut s = m.new_session(512);
        let t0 = std::time::Instant::now();
        let mut i = 0;
        while i < n {
            let c = (n - i).min(32);
            m.forward_batch(&mut s, &tk[i..i + c], i, i + c == n);
            i += c;
        }
        show(&format!("round {round} {lbl} prefill batch 32"), n, t0.elapsed());
        reset();
        let t0 = std::time::Instant::now();
        for j in 0..48 {
            m.forward(&mut s, tk[j], n + j, true);
        }
        show(&format!("round {round} {lbl} generation"), 48, t0.elapsed());
    }
    super::GDN_GENERIC.store(false, Relaxed);
}

// ------------------------------------------------------------------ item 11: AVX2 kernel of the delta rule

fn rand_vec(seed: &mut u64, n: usize, amp: f32) -> Vec<f32> {
    (0..n).map(|_| lcg(seed) * amp).collect()
}

/// Runs `gdn_head` over `n` tokens of random data in chunks of `chunk` tokens; returns (state, out).
fn gdn_run(s: usize, n: usize, chunk: usize, seed: u64, generic: bool) -> (Vec<f32>, Vec<f32>) {
    let mut sd = seed;
    let stride = s + 8; // a stride different from S: the rows are views into a wider buffer, as in the model
    let q = rand_vec(&mut sd, n * stride, 1.0);
    let k = rand_vec(&mut sd, n * stride, 1.0);
    let v = rand_vec(&mut sd, n * stride, 2.0);
    let g: Vec<f32> = rand_vec(&mut sd, n, 0.5).iter().map(|x| -x.abs()).collect();
    let b: Vec<f32> = rand_vec(&mut sd, n, 0.5).iter().map(|x| 0.5 + x).collect();
    let mut m = rand_vec(&mut sd, s * s, 0.7);
    let mut out = vec![0f32; n * s];
    super::GDN_GENERIC.store(generic, Relaxed);
    let mut t = 0;
    while t < n {
        let c = chunk.min(n - t);
        super::gdn_head(s, c, &mut m, &q[t * stride..], stride, &k[t * stride..], stride, &v[t * stride..], stride, &g[t..t + c], &b[t..t + c], &mut out[t * s..(t + c) * s]);
        t += c;
    }
    super::GDN_GENERIC.store(false, Relaxed);
    (m, out)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The AVX2 kernel is bit-identical to the generic function (state after N steps and the output), for 1, 4, 8 and odd
/// chunk sizes, and 1 vs 4 vs 8 vs all tokens at once give the same bytes.
fn avx2_vs_generic_report() -> bool {
    let mut all_eq = true;
    for s in [8usize, 16, 64, 128] {
        let n = 21;
        let (m_ref, o_ref) = gdn_run(s, n, 1, 5 + s as u64, true);
        for chunk in [1usize, 4, 8, 13, n] {
            let (m, o) = gdn_run(s, n, chunk, 5 + s as u64, false);
            let eq = bits(&m) == bits(&m_ref) && bits(&o) == bits(&o_ref);
            all_eq &= eq;
        }
    }
    all_eq
}

#[test]
#[cfg(target_arch = "x86_64")]
fn gdn_avx2_is_bit_identical_to_generic() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !std::is_x86_feature_detected!("avx2") || crate::native::force_generic() {
        eprintln!("skipped: no AVX2 or BURITI_FORCE_GENERIC");
        return;
    }
    assert!(avx2_vs_generic_report(), "the AVX2 delta rule differs from the generic one");
}

/// Principle 3: a defect planted in the AVX2 kernel (the decay skipped on odd rows) must be caught by the test above.
#[test]
#[cfg(target_arch = "x86_64")]
fn gdn_avx2_planted_bug_is_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !std::is_x86_feature_detected!("avx2") || crate::native::force_generic() {
        return;
    }
    for id in [50u32, 8, 16] {
        PLANT.store(id, Relaxed);
        // the generic reference carries the planted defect 8/16 too, so only 50 (AVX2 only) can differ; 8/16 must still agree
        let ok = avx2_vs_generic_report();
        PLANT.store(0, Relaxed);
        if id == 50 {
            assert!(!ok, "the planted AVX2 defect was NOT detected");
        } else {
            assert!(ok, "planted {id} is shared by both paths and must keep them equal");
        }
    }
}

/// Whole synthetic models: logits, KV and state bytes with the AVX2 delta rule equal the generic one bit by bit, token by
/// token and in batches.
#[test]
#[cfg(target_arch = "x86_64")]
fn gdn_avx2_whole_model_equals_generic() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !std::is_x86_feature_detected!("avx2") || crate::native::force_generic() {
        return;
    }
    for sp in [SMALL, OTHER, MOE35, NEXT] {
        let (m, _w, path) = load_model(sp, 23, "gdnavx");
        let tk = toks(21, 5);
        let mut res = Vec::new();
        for generic in [true, false] {
            super::GDN_GENERIC.store(generic, Relaxed);
            let mut a = m.new_session(64);
            for (i, &t) in tk.iter().enumerate() {
                m.forward(&mut a, t, i, i == tk.len() - 1);
            }
            let mut b = m.new_session(64);
            let mut i = 0;
            for chunk in [8usize, 3, 10] {
                m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
                i += chunk;
            }
            res.push((a.logits.clone(), a.rec.as_ref().unwrap().bytes(), b.logits.clone(), b.rec.as_ref().unwrap().bytes()));
        }
        super::GDN_GENERIC.store(false, Relaxed);
        let (g, a) = (&res[0], &res[1]);
        // the AVX2 delta rule is bit-identical to the generic one (same operations, no FMA): the whole model too
        assert_eq!(bits(&g.0), bits(&a.0), "token-by-token logits differ generic vs AVX2");
        assert_eq!(g.1, a.1, "token-by-token state differs generic vs AVX2");
        assert_eq!(bits(&g.2), bits(&a.2), "batch logits differ generic vs AVX2");
        assert_eq!(g.3, a.3, "batch state differs generic vs AVX2");
        assert_eq!(bits(&a.0), bits(&a.2), "AVX2: batch != token by token");
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}


// ------------------------------------------------------------------ checkpoint ring (D198)

/// Like `check_case_ctx`, with a ring (`stride`, `slots`) in the reusing session and none in the fresh one. Returns the tokens kept.
fn check_case_ring(m: &Model, name: &str, prev: &[u32], next: &[u32], ctx: usize, stride: usize, slots: usize) -> usize {
    let mut fresh = m.new_session(ctx);
    fresh.rec.as_mut().unwrap().set_ring(1, 0);
    let want = go(m, &mut fresh, next, 4);
    let mut reused = m.new_session(ctx);
    reused.rec.as_mut().unwrap().set_ring(stride, slots);
    go(m, &mut reused, prev, 4);
    assert!(reused.rec.as_ref().unwrap().ring_lens().len() <= slots, "{name}: more snapshots than the memory rule allows");
    let kept = reusable_prefix(&mut reused, next, false, None);
    let got = go(m, &mut reused, next, 4);
    assert_eq!(got, want, "{name}: the text sent to the client differs with reuse");
    assert_eq!(reused.tokens, fresh.tokens, "{name}: tokens differ");
    assert_eq!(reused.logits, fresh.logits, "{name}: logits differ with reuse (strict equality)");
    assert_eq!(reused.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "{name}: recurrent state differs with reuse");
    let kv = m.cfg.n_kv * m.cfg.head_dim;
    let n = reused.tokens.len() * kv;
    let (rk, rv) = reused.kv();
    let (fk, fv) = fresh.kv();
    for l in 0..rk.len() {
        if !rk[l].is_empty() {
            assert!(rk[l][..n] == fk[l][..n] && rv[l][..n] == fv[l][..n], "{name}: KV of layer {l} differs with reuse");
        }
    }
    kept
}

/// What the ring must keep: the newest snapshot not beyond the shared prefix. Snapshots exist at the multiples of `stride`
/// below the last prompt token (the newest `slots` of them) and at `prev_len - 1` (the last-token checkpoint).
fn expected_kept(prev_len: usize, common: usize, stride: usize, slots: usize) -> usize {
    let marks: Vec<usize> = (1..).map(|i| i * stride).take_while(|&p| p < prev_len - 1).collect();
    let marks = &marks[marks.len().saturating_sub(slots)..];
    let mut best = marks.iter().copied().filter(|&p| p <= common).max().unwrap_or(0);
    if prev_len - 1 <= common {
        best = best.max(prev_len - 1);
    }
    best
}

fn edited(a: &[u32], p: usize, new_len: usize, seed: u32) -> Vec<u32> {
    let mut v = a[..p.min(a.len())].to_vec();
    let mut extra = toks(new_len.saturating_sub(v.len()), seed);
    if let (Some(first), Some(&old)) = (extra.first_mut(), a.get(p)) {
        if *first == old {
            *first = (old + 1) % 200 + 3; // the edit must really change the token at `p`
        }
    }
    v.extend(extra);
    v
}

#[test]
fn ring_plan_follows_the_memory_rule() {
    let mib = 1usize << 20;
    // Qwen3.5 4B: 52,690,944 bytes per state, 256 MiB budget: 5 slots fit, the stride spreads them over the context
    let (stride, slots) = ring_plan(52_690_944, 8192, 256 * mib);
    assert_eq!((stride, slots), (1664, 4));
    assert!(slots * 52_690_944 <= 256 * mib, "the ring may not exceed the budget");
    // a state that does not fit twice in the budget (a 27B class model, 150 MB): no ring, the behaviour of before
    assert_eq!(ring_plan(150 * mib, 8192, 256 * mib), (0, 0));
    // a tiny context has nothing to spread
    assert_eq!(ring_plan(20 * mib, 64, 256 * mib), (0, 0));
    // never more than 32 snapshots, never more than the budget, and the stride is a multiple of 64
    for state in [1usize << 20, 5 << 20, 20 << 20, 52_690_944, 120 << 20] {
        for ctx in [128usize, 512, 4096, 8192, 32768, 131072] {
            let (stride, slots) = ring_plan(state, ctx, 256 * mib);
            if slots == 0 {
                assert_eq!(stride, 0);
                continue;
            }
            assert!(slots <= 32 && slots * state <= 256 * mib, "state {state} ctx {ctx}: {slots} slots");
            assert_eq!(stride % 64, 0);
            assert!(ctx / stride <= slots, "state {state} ctx {ctx}: {} snapshots would be taken for {slots} slots", ctx / stride);
            assert!(stride * slots + stride >= ctx.min(stride * (slots + 1)), "the ring covers the context");
        }
    }
}

#[test]
fn ring_reuse_equals_full_prefill_at_every_edit_position() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "ring");
    let a = toks(90, 5);
    let (stride, slots) = (16usize, 8usize);
    // edits before, on and after the marks (16, 32, 48, 64, 80), at the checkpoint (89) and past it; longer, equal and shorter prompts
    for p in [0usize, 1, 15, 16, 17, 31, 32, 33, 47, 48, 64, 70, 79, 80, 81, 88, 89, 90] {
        for new_len in [p + 1, 70, 100] {
            if new_len < 2 {
                continue;
            }
            let next = edited(&a, p, new_len, 17 + p as u32);
            let common = lcp(&a, &next).min(next.len() - 1);
            let want = expected_kept(a.len(), common, stride, slots);
            let kept = check_case_ring(&m, &format!("edit@{p}/len{new_len}"), &a, &next, 128, stride, slots);
            assert_eq!(kept, want, "edit at {p}, new length {new_len}: kept {kept}, the nearest snapshot is at {want} (common {common})");
        }
    }
    // the ring is the only thing that gives the partial reuse: an edit at 70 keeps 64 with it and nothing without it
    let next = edited(&a, 70, 90, 3);
    assert_eq!(check_case_ring(&m, "with ring", &a, &next, 128, 16, 8), 64);
    assert_eq!(check_case_ring(&m, "without ring", &a, &next, 128, 16, 0), 0);
    drop(m);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn ring_respects_its_slot_limit_and_keeps_the_newest() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "ring-cap");
    let a = toks(90, 5);
    let mut s = m.new_session(128);
    s.rec.as_mut().unwrap().set_ring(16, 8);
    go(&m, &mut s, &a, 2);
    assert_eq!(s.rec.as_ref().unwrap().ring_lens(), vec![16, 32, 48, 64, 80]);
    let mut s = m.new_session(128);
    s.rec.as_mut().unwrap().set_ring(16, 3);
    go(&m, &mut s, &a, 2);
    assert_eq!(s.rec.as_ref().unwrap().ring_lens(), vec![48, 64, 80], "the oldest snapshots are evicted first");
    // a restore drops what lies beyond it: after an edit at 40 only the snapshots up to 32 remain, then the replay adds new ones
    let mut s = m.new_session(128);
    s.rec.as_mut().unwrap().set_ring(16, 8);
    go(&m, &mut s, &a, 2);
    let next = edited(&a, 40, 50, 9);
    let kept = reusable_prefix(&mut s, &next, false, None);
    assert_eq!(kept, 32);
    assert_eq!(s.rec.as_ref().unwrap().ring_lens(), vec![16, 32]);
    drop(m);
    let _ = std::fs::remove_file(&path);
}

/// Restore the nearest snapshot, then replay the rest TOKEN BY TOKEN: equal to a fresh prefill in ONE batch (logits, KV, state).
#[test]
fn ring_restore_then_token_by_token_replay_equals_fresh_batch() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, NEXT] {
        let (m, _w, path) = load_model(sp, 13, "ring-seq");
        let a = toks(70, 5);
        for p in [20usize, 33, 50, 65] {
            let next = edited(&a, p, 66, 40 + p as u32);
            let mut fresh = m.new_session(96);
            fresh.rec.as_mut().unwrap().set_ring(1, 0);
            m.forward_batch(&mut fresh, &next, 0, true);
            let mut s = m.new_session(96);
            s.rec.as_mut().unwrap().set_ring(16, 5);
            go(&m, &mut s, &a, 3);
            let kept = reusable_prefix(&mut s, &next, false, None);
            assert!(kept > 0 && kept <= p, "edit at {p}: kept {kept}");
            for (i, &t) in next.iter().enumerate().skip(kept) {
                m.forward(&mut s, t, i, i == next.len() - 1);
            }
            assert_eq!(bits(&s.logits), bits(&fresh.logits), "edit at {p}: logits differ from the fresh batch prefill");
            assert_eq!(s.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "edit at {p}: state differs");
            let kv = m.cfg.n_kv * m.cfg.head_dim;
            let n = next.len() * kv;
            let (sk, sv) = s.kv();
            let (fk, fv) = fresh.kv();
            for l in 0..sk.len() {
                if !sk[l].is_empty() {
                    assert!(sk[l][..n] == fk[l][..n] && sv[l][..n] == fv[l][..n], "edit at {p}: KV of layer {l} differs");
                }
            }
        }
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// Principle 3: each planted ring defect must break the checks above.
#[test]
fn ring_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "ring-bug");
    let a = toks(90, 5);
    let next = edited(&a, 70, 90, 3);
    // 32: a snapshot beyond the edit is restored (state of tokens that are no longer there)
    // 34: a snapshot that is empty but claims its position
    for (id, what) in [(32u32, "a snapshot beyond the edit is used"), (34, "the snapshot holds a zeroed state")] {
        PLANT.store(id, Relaxed);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case_ring(&m, "bug", &a, &next, 128, 16, 8)));
        PLANT.store(0, Relaxed);
        assert!(r.is_err(), "the defect '{what}' was NOT detected");
    }
    // 33: the ring is ignored: the numbers stay right but nothing is reused, which the expectation of the other test catches
    PLANT.store(33, Relaxed);
    let kept = check_case_ring(&m, "ring off", &a, &next, 128, 16, 8);
    PLANT.store(0, Relaxed);
    assert_ne!(kept, 64, "with the ring ignored the partial reuse must disappear");
    drop(m);
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ KDA (D198): synthetic data only

struct KdaData {
    s: usize,
    n: usize,
    stride: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    g: Vec<f32>,
    b: Vec<f32>,
    m0: Vec<f32>,
}

fn kda_data(s: usize, n: usize, seed: u64) -> KdaData {
    let mut sd = seed;
    let stride = s + 8;
    KdaData {
        s,
        n,
        stride,
        q: rand_vec(&mut sd, n * stride, 1.0),
        k: rand_vec(&mut sd, n * stride, 1.0),
        v: rand_vec(&mut sd, n * stride, 2.0),
        // per-channel log-decay: every channel differs, all <= 0
        g: rand_vec(&mut sd, n * s, 0.8).iter().map(|x| -x.abs()).collect(),
        b: rand_vec(&mut sd, n, 0.5).iter().map(|x| 0.5 + x).collect(),
        m0: rand_vec(&mut sd, s * s, 0.7),
    }
}

/// Runs `kda_head` in chunks of `chunk` tokens; returns (state, out).
fn kda_run(d: &KdaData, chunk: usize, generic: bool) -> (Vec<f32>, Vec<f32>) {
    let (s, stride) = (d.s, d.stride);
    let mut m = d.m0.clone();
    let mut out = vec![0f32; d.n * s];
    super::GDN_GENERIC.store(generic, Relaxed);
    let mut t = 0;
    while t < d.n {
        let c = chunk.min(d.n - t);
        super::kda_head(s, c, &mut m, &d.q[t * stride..], stride, &d.k[t * stride..], stride, &d.v[t * stride..], stride, &d.g[t * s..], s, &d.b[t..t + c], &mut out[t * s..(t + c) * s]);
        t += c;
    }
    super::GDN_GENERIC.store(false, Relaxed);
    (m, out)
}

/// The recurrence written the way the papers write it, in f64, with the state stored key-major `S[i][j]`, independently of the
/// kernel: `S = Diag(exp(g)) S`, `S = S + k * beta * (v - S^T k)^T`, `out = S^T q / sqrt(dk)`.
fn kda_ref(d: &KdaData) -> (Vec<f64>, Vec<f64>) {
    let s = d.s;
    let mut st = vec![0f64; s * s]; // st[i * s + j]
    for j in 0..s {
        for i in 0..s {
            st[i * s + j] = d.m0[j * s + i] as f64;
        }
    }
    let mut out = vec![0f64; d.n * s];
    for t in 0..d.n {
        let at = |a: &Vec<f32>, i: usize| a[t * d.stride + i] as f64;
        for i in 0..s {
            let e = (d.g[t * s + i] as f64).exp();
            for j in 0..s {
                st[i * s + j] *= e;
            }
        }
        let mut u = vec![0f64; s];
        for j in 0..s {
            let pred: f64 = (0..s).map(|i| st[i * s + j] * at(&d.k, i)).sum();
            u[j] = (at(&d.v, j) - pred) * d.b[t] as f64;
        }
        for i in 0..s {
            for j in 0..s {
                st[i * s + j] += at(&d.k, i) * u[j];
            }
        }
        for j in 0..s {
            out[t * s + j] = (0..s).map(|i| st[i * s + j] * at(&d.q, i)).sum::<f64>() / (s as f64).sqrt();
        }
    }
    let mut m = vec![0f64; s * s];
    for j in 0..s {
        for i in 0..s {
            m[j * s + i] = st[i * s + j];
        }
    }
    (m, out)
}

/// Largest relative error of the kernel against the f64 reference over state and output.
fn kda_error(s: usize, n: usize, seed: u64, chunk: usize) -> f64 {
    let d = kda_data(s, n, seed);
    let (m, o) = kda_run(&d, chunk, true);
    let (mr, or) = kda_ref(&d);
    let scale = mr.iter().chain(&or).fold(0f64, |a, x| a.max(x.abs())).max(1e-6);
    m.iter().zip(&mr).chain(o.iter().zip(&or)).fold(0f64, |a, (x, y)| a.max((*x as f64 - y).abs() / scale))
}

#[test]
fn kda_matches_the_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for s in [8usize, 12, 16, 20, 64] {
        for chunk in [1usize, 5, 21] {
            let e = kda_error(s, 21, 70 + s as u64, chunk);
            assert!(e < 1e-4, "S={s} chunk={chunk}: relative error {e}");
        }
    }
}

/// With the same gate on every key channel KDA is the Gated DeltaNet: the existing kernel and this one must agree bit by bit.
#[test]
fn kda_with_a_uniform_gate_is_the_gated_delta_net() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for s in [8usize, 16, 64] {
        let mut d = kda_data(s, 17, 90 + s as u64);
        let gs: Vec<f32> = (0..d.n).map(|t| d.g[t * s]).collect();
        for t in 0..d.n {
            for i in 0..s {
                d.g[t * s + i] = gs[t];
            }
        }
        let (mk, ok) = kda_run(&d, 1, true);
        let mut m = d.m0.clone();
        let mut out = vec![0f32; d.n * s];
        super::GDN_GENERIC.store(true, Relaxed);
        super::gdn_head(s, d.n, &mut m, &d.q, d.stride, &d.k, d.stride, &d.v, d.stride, &gs, &d.b, &mut out);
        super::GDN_GENERIC.store(false, Relaxed);
        assert_eq!(bits(&mk), bits(&m), "S={s}: state differs from gdn_head");
        assert_eq!(bits(&ok), bits(&out), "S={s}: output differs from gdn_head");
    }
}

/// Batch (any split) equals token by token, and the AVX2 kernel equals the generic one, bit by bit.
#[test]
fn kda_splits_and_kernels_agree_bit_by_bit() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for s in [8usize, 12, 16, 64, 128] {
        let d = kda_data(s, 21, 110 + s as u64);
        let (m1, o1) = kda_run(&d, 1, true);
        for chunk in [4usize, 8, 13, 21] {
            let (m, o) = kda_run(&d, chunk, true);
            assert_eq!((bits(&m), bits(&o)), (bits(&m1), bits(&o1)), "S={s}: generic chunk {chunk} != token by token");
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && !crate::native::force_generic() {
                let (m, o) = kda_run(&d, chunk, false);
                assert_eq!((bits(&m), bits(&o)), (bits(&m1), bits(&o1)), "S={s}: AVX2 chunk {chunk} != generic");
            }
        }
    }
}

#[test]
fn kda_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (id, what) in [(60u32, "the gate indexed by the value row instead of the key channel"), (61, "one scalar gate for the whole head")] {
        assert!(kda_error(16, 21, 77, 1) < 1e-4);
        PLANT.store(id, Relaxed);
        let e = kda_error(16, 21, 77, 1);
        PLANT.store(0, Relaxed);
        assert!(e > 1e-3, "the defect '{what}' was NOT detected by the f64 reference (error {e})");
    }
    // the generic kernel with a planted gate also differs from AVX2, which is untouched
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && !crate::native::force_generic() {
        let d = kda_data(16, 9, 5);
        PLANT.store(61, Relaxed);
        let (mg, _) = kda_run(&d, 1, true);
        PLANT.store(0, Relaxed);
        let (ma, _) = kda_run(&d, 1, false);
        assert_ne!(bits(&mg), bits(&ma), "the planted defect must separate the two kernels");
    }
}

// ------------------------------------------------------------------ marks texts for the llama.cpp /tokenize sweep (D198)

/// Writes `BURITI_MARKS_OUT` (default: the temp dir) with one text per contiguous run of combining-mark code points of the
/// llama.cpp table (`ucat.rs`), each surrounded by letters, digits and punctuation, as a JSON list for
/// `tools/compare-tokens.ps1 -TextsFile`. Not a test of the engine: it only builds the input of the lead's comparison.
#[test]
#[ignore]
fn dump_marks_texts() {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for cp in 0u32..0x110000 {
        let Some(c) = char::from_u32(cp) else { continue };
        if crate::native::ucat::category(c) == crate::native::ucat::MARK {
            match runs.last_mut() {
                Some(r) if r.1 + 1 == cp => r.1 = cp,
                _ => runs.push((cp, cp)),
            }
        }
    }
    let mut texts: Vec<String> = Vec::new();
    for (a, b) in &runs {
        let marks: String = (*a..=(*b).min(*a + 31)).filter_map(char::from_u32).collect();
        // letter + marks + letter; digit + marks; punctuation + marks + space; a lone run
        texts.push(format!("ab{marks}cd 7{marks}8 !{marks}? {marks}"));
    }
    // characters above the BMP must be written as surrogate pairs in JSON
    let json = json_surrogates(&texts);
    let out = std::env::var("BURITI_MARKS_OUT").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir().join("buriti-marks-texts.json"));
    std::fs::write(&out, json).unwrap();
    eprintln!("{} texts for {} mark runs written to {}", texts.len(), runs.len(), out.display());
}

fn json_surrogates(texts: &[String]) -> String {
    let mut out = String::from("[");
    for (i, t) in texts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        for u in t.encode_utf16() {
            if (0x20..0x7f).contains(&u) && u != b'"' as u16 && u != b'\\' as u16 {
                out.push(u as u8 as char);
            } else {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
        out.push('"');
    }
    out.push(']');
    out
}

// ------------------------------------------------------------------ ring budget from the machine (D206)

#[test]
fn ring_budget_follows_the_machine() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mib = 1usize << 20;
    let b = |total: u64, avail: Option<u64>, par: usize| super::ring_budget_for(total, avail, par, None);
    // a big machine with a lot free: the ceiling
    assert_eq!(b(65536, Some(50000), 1), 256 * mib);
    // 16 GB, 12 GB free: 20% of the headroom is far above the ceiling
    assert_eq!(b(16384, Some(12288), 1), 256 * mib);
    // 8 GB with 3000 MiB free: headroom min(8192 - 2048 margin, 3000 - 512) = 2488 MiB; 20% = 497 MiB; shared by 4 slots: 124
    assert_eq!(b(8192, Some(3000), 1), 256 * mib); // 20% = 497 MiB, held at the ceiling
    assert_eq!(b(8192, Some(3000), 4), 124 * mib);
    // 4 GB machine, 1500 MiB free: headroom min(4096 - 1638, 988) = 988 MiB -> 197 MiB
    assert_eq!(b(4096, Some(1500), 1), 197 * mib);
    // many slots: the floor of 32 MiB holds while there is headroom
    assert_eq!(b(8192, Some(3000), 64), 32 * mib);
    // almost nothing free: no ring (the behaviour of before the ring)
    assert_eq!(b(8192, Some(700), 1), 0);
    assert_eq!(b(4096, Some(100), 1), 0);
    // no figure for the free RAM: the total minus the margin decides
    assert_eq!(b(8192, None, 1), 256 * mib);
    // the override wins, 0 switches the ring off
    assert_eq!(super::ring_budget_for(8192, Some(700), 1, Some(300)), 300 * mib);
    assert_eq!(super::ring_budget_for(65536, Some(50000), 1, Some(0)), 0);
    // never above the ceiling, never between 0 and the floor, monotone in the free RAM and not increasing with the slots
    let mut prev = 0;
    for avail in (0..40000u64).step_by(250) {
        let v = b(16384, Some(avail), 1);
        assert!(v == 0 || (32 * mib..=256 * mib).contains(&v), "avail {avail}: {v}");
        assert!(v >= prev, "avail {avail}: budget fell from {prev} to {v}");
        prev = v;
        for par in [2usize, 3, 8, 32] {
            assert!(b(16384, Some(avail), par) <= v, "avail {avail} par {par}");
        }
    }
    // the plan still holds the rule of ring_plan with a derived budget: never more than the budget
    let st = 52_690_944usize;
    for budget in [b(8192, Some(3000), 1), b(8192, Some(3000), 4), b(16384, Some(12288), 1)] {
        let (stride, slots) = super::ring_plan(st, 8192, budget);
        assert!(slots * st <= budget && (slots == 0 || stride % 64 == 0), "budget {budget}: {slots} slots");
    }
}

/// Teeth: a budget that ignores the number of slots would let N sessions hold N times the intended memory.
#[test]
fn ring_budget_planted_bug_is_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let good = super::ring_budget_for(8192, Some(3000), 4, None);
    PLANT.store(70, Relaxed);
    let bad = super::ring_budget_for(8192, Some(3000), 4, None);
    PLANT.store(0, Relaxed);
    assert_ne!(good, bad, "the planted defect (slots ignored) was NOT detected");
}

/// Snapshot cost on a real Qwen3.5 file (ignored; needs `BURITI_TEST_MODEL=<Qwen3.5 GGUF>`): the time of one state clone (what
/// `RecSlot::mark` and `checkpoint` do every `stride` tokens), against the time of prefill batches of 32 tokens.
///   BURITI_TEST_MODEL=... cargo test --bin buriti snapshot_cost_real -- --ignored --nocapture
#[test]
#[ignore]
fn snapshot_cost_real() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let m = Model::load(std::path::Path::new(&path)).expect("load");
    let text = "The quick brown fox jumps over the lazy dog near the river bank while the sun sets slowly behind the distant mountains. ";
    let mut tk = m.tok.encode_plain(&text.repeat(8));
    tk.truncate(128);
    let mut s = m.new_session(2048);
    let state = m.q35.as_ref().unwrap().state_bytes();
    // warm the state with a real prefill, timing the batches of 32
    let mut batch_ms = Vec::new();
    let mut pos = 0usize;
    for c in tk.chunks(32) {
        let t = std::time::Instant::now();
        let start = pos;
        pos += c.len();
        m.forward_batch(&mut s, c, start, false);
        batch_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let rec = s.rec.as_mut().unwrap();
    let mut clone_ms = Vec::new();
    for _ in 0..25 {
        let t = std::time::Instant::now();
        rec.checkpoint();
        clone_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    clone_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = clone_ms[clone_ms.len() / 2];
    println!(
        "SNAPSHOT state {:.1} MiB; clone (checkpoint) over 25 rounds: min {:.2} ms, median {:.2} ms, max {:.2} ms; prefill batches of 32 tokens: {:?} ms",
        state as f64 / 1048576.0,
        clone_ms[0],
        mid,
        clone_ms[clone_ms.len() - 1],
        batch_ms.iter().map(|x| (x * 10.0).round() / 10.0).collect::<Vec<_>>()
    );
    println!("SNAPSHOT median clone = {:.1}% of one prefill batch of 32 tokens ({:.1} ms)", 100.0 * mid / batch_ms[batch_ms.len() - 1], batch_ms[batch_ms.len() - 1]);
}

// ------------------------------------------------------------------ KDA mixer layer (D206): synthetic only

use super::kda::{kda_mixer, KdaLayer, KdaState};

fn kda_layer(seed: u64) -> KdaLayer {
    let mut sd = seed;
    let (e, h, s, ck, rank) = (24usize, 3usize, 8usize, 4usize, 6usize);
    let hs = h * s;
    let mut r = |n: usize, a: f32| rand_vec(&mut sd, n, a);
    KdaLayer {
        e,
        h,
        s,
        conv_k: ck,
        rank,
        wq: r(hs * e, 0.4),
        wk: r(hs * e, 0.4),
        wv: r(hs * e, 0.4),
        conv_q: r(hs * ck, 0.7),
        conv_k_w: r(hs * ck, 0.7),
        conv_v: r(hs * ck, 0.7),
        f_a: r(rank * e, 0.4),
        f_b: r(hs * rank, 0.6),
        a_log: r(h, 1.0),
        dt_bias: r(hs, 0.5),
        wbeta: r(h * e, 0.5),
        g_a: r(rank * e, 0.4),
        g_b: r(hs * rank, 0.6),
        o_norm: r(s, 0.3).iter().map(|x| 1.0 + x).collect(),
        wo: r(e * hs, 0.4),
    }
}

/// The layer in f64, written independently: the whole history in one pass (conv over the zero-padded sequence), the state
/// stored key-major, the formulas of the module comment.
fn kda_layer_ref(l: &KdaLayer, x: &[f32], n: usize) -> Vec<f64> {
    let (e, h, s, ck, hs) = (l.e, l.h, l.s, l.conv_k, l.h * l.s);
    let f = |v: &[f32]| v.iter().map(|&a| a as f64).collect::<Vec<f64>>();
    let mat = |w: &[f32], rows: usize, cols: usize, inp: &[f64]| -> Vec<f64> { (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * inp[c]).sum()).collect() };
    let sg = |a: f64| 1.0 / (1.0 + (-a).exp());
    let xs: Vec<Vec<f64>> = (0..n).map(|t| f(&x[t * e..(t + 1) * e])).collect();
    let proj: Vec<Vec<Vec<f64>>> = [&l.wq, &l.wk, &l.wv].iter().map(|w| xs.iter().map(|xt| mat(w, hs, e, xt)).collect()).collect();
    let taps = [&l.conv_q, &l.conv_k_w, &l.conv_v];
    let conv = |which: usize| -> Vec<Vec<f64>> {
        (0..n)
            .map(|t| {
                (0..hs)
                    .map(|c| {
                        let mut a = 0f64;
                        for j in 0..ck {
                            // output t uses inputs t - (ck - 1) + j
                            let idx = t as i64 - (ck as i64 - 1) + j as i64;
                            if idx >= 0 {
                                a += taps[which][c * ck + j] as f64 * proj[which][idx as usize][c];
                            }
                        }
                        a / (1.0 + (-a).exp())
                    })
                    .collect()
            })
            .collect()
    };
    let (qc, kc, vc) = (conv(0), conv(1), conv(2));
    let norm = |v: &[f64]| -> Vec<f64> {
        let inv = 1.0 / (v.iter().map(|a| a * a).sum::<f64>() + 1e-6).sqrt();
        v.iter().map(|a| a * inv).collect()
    };
    let mut st = vec![0f64; h * s * s]; // [head][i key][j value]
    let mut y = vec![0f64; n * e];
    for t in 0..n {
        let fa = mat(&l.f_a, l.rank, e, &xs[t]);
        let gl = mat(&l.f_b, hs, l.rank, &fa);
        let beta: Vec<f64> = mat(&l.wbeta, h, e, &xs[t]).into_iter().map(sg).collect();
        let ga = mat(&l.g_a, l.rank, e, &xs[t]);
        let og = mat(&l.g_b, hs, l.rank, &ga);
        let mut o = vec![0f64; hs];
        for hh in 0..h {
            let q = norm(&qc[t][hh * s..(hh + 1) * s]);
            let k = norm(&kc[t][hh * s..(hh + 1) * s]);
            let v = &vc[t][hh * s..(hh + 1) * s];
            let sh = &mut st[hh * s * s..(hh + 1) * s * s];
            for i in 0..s {
                let c = hh * s + i;
                let z = gl[c] + l.dt_bias[c] as f64;
                let sp = if z > 20.0 { z } else { (1.0 + z.exp()).ln() };
                let decay = (-(l.a_log[hh] as f64).exp() * sp).exp();
                for j in 0..s {
                    sh[i * s + j] *= decay;
                }
            }
            let u: Vec<f64> = (0..s).map(|j| (v[j] - (0..s).map(|i| sh[i * s + j] * k[i]).sum::<f64>()) * beta[hh]).collect();
            for i in 0..s {
                for j in 0..s {
                    sh[i * s + j] += k[i] * u[j];
                }
            }
            let oh: Vec<f64> = (0..s).map(|j| (0..s).map(|i| sh[i * s + j] * q[i]).sum::<f64>() / (s as f64).sqrt()).collect();
            let inv = 1.0 / (oh.iter().map(|a| a * a).sum::<f64>() / s as f64 + 1e-6).sqrt();
            for j in 0..s {
                o[hh * s + j] = oh[j] * inv * l.o_norm[j] as f64 * sg(og[hh * s + j]);
            }
        }
        let yt = mat(&l.wo, e, hs, &o);
        y[t * e..(t + 1) * e].copy_from_slice(&yt);
    }
    y
}

fn kda_layer_run(l: &KdaLayer, x: &[f32], chunks: &[usize], generic: bool) -> (Vec<f32>, KdaState) {
    let mut st = l.new_state();
    let mut out = Vec::new();
    super::GDN_GENERIC.store(generic, Relaxed);
    let mut t = 0;
    for &c in chunks {
        out.extend(kda_mixer(l, &mut st, &x[t * l.e..(t + c) * l.e], c));
        t += c;
    }
    super::GDN_GENERIC.store(false, Relaxed);
    (out, st)
}

fn kda_state_bits(st: &KdaState) -> Vec<u32> {
    st.m.iter().chain(&st.conv[0]).chain(&st.conv[1]).chain(&st.conv[2]).map(|v| v.to_bits()).collect()
}

fn kda_layer_error(seed: u64, n: usize) -> f64 {
    let l = kda_layer(seed);
    let mut sd = seed + 1000;
    let x = rand_vec(&mut sd, n * l.e, 1.0);
    let (y, _) = kda_layer_run(&l, &x, &vec![1; n], true);
    let r = kda_layer_ref(&l, &x, n);
    let scale = r.iter().fold(0f64, |a, v| a.max(v.abs())).max(1e-6);
    y.iter().zip(&r).fold(0f64, |a, (p, q)| a.max((*p as f64 - q).abs() / scale))
}

/// The whole layer equals the independent f64 version (relative to the largest output value), on 3 seeds and 14 tokens
/// (more than the conv width, so the history matters).
#[test]
fn kda_layer_matches_the_f64_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for seed in [3u64, 4, 5] {
        let e = kda_layer_error(seed, 14);
        assert!(e < 2e-4, "seed {seed}: relative error {e}");
    }
}

/// Any split of the tokens, and AVX2 against generic, give the same output and state bytes.
#[test]
fn kda_layer_batch_equals_token_by_token() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let l = kda_layer(8);
    let mut sd = 99u64;
    let n = 13;
    let x = rand_vec(&mut sd, n * l.e, 1.0);
    let (y1, s1) = kda_layer_run(&l, &x, &vec![1; n], true);
    for chunks in [vec![13usize], vec![5, 8], vec![4, 4, 4, 1], vec![2, 11], vec![1, 12]] {
        for generic in [true, false] {
            let (y, s) = kda_layer_run(&l, &x, &chunks, generic);
            assert_eq!(bits(&y), bits(&y1), "chunks {chunks:?} generic={generic}: output differs from token by token");
            assert_eq!(kda_state_bits(&s), kda_state_bits(&s1), "chunks {chunks:?} generic={generic}: state differs");
        }
    }
    // the state a snapshot would copy: its size is what the ring plan has to count per KDA layer
    assert_eq!(l.state_bytes(), s1.m.len() * 4 + s1.conv.iter().map(|c| c.len() * 4).sum::<usize>());
}

#[test]
fn kda_layer_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert!(kda_layer_error(3, 14) < 2e-4);
    // 63: no softplus on the gate: the f64 reference sees it
    PLANT.store(63, Relaxed);
    let e = kda_layer_error(3, 14);
    PLANT.store(0, Relaxed);
    assert!(e > 1e-3, "planted 63 (no softplus) was NOT detected (error {e})");
    // 60 / 61 (the kernel's gate bugs) through the whole layer
    for id in [60u32, 61] {
        PLANT.store(id, Relaxed);
        let e = kda_layer_error(3, 14);
        PLANT.store(0, Relaxed);
        assert!(e > 1e-3, "planted {id} was NOT detected by the layer reference (error {e})");
    }
    // 62: the conv history is lost between calls: batch != token by token
    let l = kda_layer(8);
    let mut sd = 99u64;
    let x = rand_vec(&mut sd, 13 * l.e, 1.0);
    PLANT.store(62, Relaxed);
    let (ya, _) = kda_layer_run(&l, &x, &vec![1; 13], true);
    let (yb, _) = kda_layer_run(&l, &x, &[13], true);
    PLANT.store(0, Relaxed);
    assert_ne!(bits(&ya), bits(&yb), "planted 62 (conv history dropped) was NOT detected by batch == sequential");
}

// ------------------------------------------------------------------ checkpoint ring on a REAL file (n5, D217/D167)
// Ignored: need `BURITI_TEST_MODEL=<a Qwen3.5 GGUF>` (the smallest catalog entry is Qwen3.5 0.8B); they skip when it is not set.
//   BURITI_TEST_MODEL=... cargo test --bin buriti real_file_ring -- --ignored --nocapture --test-threads=1
// `BURITI_Q35_RING_MB=<n>` sets the budget of the default session in `real_file_ring_default_plan`; the other tests give the
// budgets explicitly (`ring_plan` with 40 MiB = a small ring, 256 MiB = the ceiling).

fn real_model() -> Option<Model> {
    let path = std::env::var("BURITI_TEST_MODEL").ok()?;
    let path = path.split(';').next()?.to_string();
    let m = Model::load(std::path::Path::new(&path)).expect("load the real Qwen3.5 file");
    assert!(m.q35.is_some(), "BURITI_TEST_MODEL is not a Qwen3.5 file");
    Some(m)
}

/// `n` tokens of varied English-like text (the same for the same seed).
fn real_tokens(m: &Model, n: usize, seed: u64) -> Vec<u32> {
    const W: [&str; 24] = [
        "river", "village", "baker", "morning", "stone", "lantern", "garden", "winter", "market", "engine", "paper", "ocean",
        "bridge", "story", "silver", "harvest", "window", "mountain", "letter", "forest", "music", "harbor", "season", "clock",
    ];
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut out = Vec::new();
    while out.len() < n {
        let mut text = String::new();
        for _ in 0..40 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            text.push_str(W[(s >> 33) as usize % W.len()]);
            text.push(if (s >> 20) % 9 == 0 { '.' } else { ' ' });
            text.push(' ');
        }
        out.extend(m.tok.encode_plain(&text));
    }
    out.truncate(n);
    out
}

fn assert_same_as_fresh(m: &Model, name: &str, reused: &Session, fresh: &Session) {
    assert_eq!(reused.tokens, fresh.tokens, "{name}: tokens differ");
    assert_eq!(reused.logits, fresh.logits, "{name}: logits differ with reuse (strict equality)");
    assert_eq!(reused.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "{name}: recurrent state differs with reuse");
    let n = reused.tokens.len() * m.cfg.n_kv * m.cfg.head_dim;
    let (rk, rv) = reused.kv();
    let (fk, fv) = fresh.kv();
    for l in 0..rk.len() {
        if !rk[l].is_empty() {
            assert!(rk[l][..n] == fk[l][..n] && rv[l][..n] == fv[l][..n], "{name}: KV of layer {l} differs with reuse");
        }
    }
}

/// Greedy output of a real chat prompt is readable text (the sanity check the synthetic models cannot give).
#[test]
#[ignore]
fn real_file_ring_greedy_is_sane() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = real_model() else { return };
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let ids = m.tok.chat_prompt(&[msg("user", "What is the capital of France? Answer in one short sentence.")]);
    let mut s = m.new_session(1024);
    let t = std::time::Instant::now();
    let out = go(&m, &mut s, &ids, 160);
    println!("greedy (prompt {} tokens, 160 new, {:.1} s): {:?}", ids.len(), t.elapsed().as_secs_f64(), out);
    assert!(out.chars().count() > 20 && !out.contains('\u{FFFD}'), "the reply is not readable text");
    assert!(out.to_lowercase().contains("paris"), "the greedy reply does not mention Paris: {out:?}");
}

/// A long prompt, the last message edited (and others): reuse through the ring is identical to a cold run, and the number of
/// recomputed tokens is the designed one, at a small and at the largest ring budget.
#[test]
#[ignore]
fn real_file_ring_identity_and_recompute() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = real_model() else { return };
    let ctx = 1024;
    let n = 700;
    let state = m.q35.as_ref().unwrap().state_bytes();
    let tk = real_tokens(&m, n, 1);
    println!("real ring: {} layers, state {:.2} MiB per snapshot, prompt {n} tokens, context {ctx}", m.cfg.n_layer, state as f64 / 1048576.0);
    for budget_mib in [40usize, 256] {
        let (stride, slots) = ring_plan(state, ctx, budget_mib << 20);
        assert!(slots >= 2, "budget {budget_mib} MiB gives no ring for this model");
        println!("budget {budget_mib} MiB: stride {stride}, {slots} snapshots, ring memory {:.1} MiB", (slots * state) as f64 / 1048576.0);
        for (label, p) in [("last message (n-6)", n - 6), ("middle (n/2+3)", n / 2 + 3), ("early (70)", 70)] {
            let next = edited(&tk, p, n, 17 + p as u32);
            let common = lcp(&tk, &next).min(next.len() - 1);
            let want = expected_kept(n, common, stride, slots);
            let t = std::time::Instant::now();
            let kept = check_case_ring(&m, label, &tk, &next, ctx, stride, slots);
            assert_eq!(kept, want, "{label}: kept {kept}, designed {want} (common {common})");
            println!("  edit {label}: shared prefix {common}, kept {kept}, recomputed {} of {} (cold: {}); identical to cold (text, tokens, logits, KV, state); {:.0} s", next.len() - kept, next.len(), next.len(), t.elapsed().as_secs_f64());
        }
        // an appended message: the live state or the last-token checkpoint covers the whole old prompt
        let mut app = tk.clone();
        app.extend(real_tokens(&m, 60, 9));
        let want = expected_kept(n, n, stride, slots);
        let kept = check_case_ring(&m, "append", &tk, &app, ctx, stride, slots);
        assert_eq!(kept, want, "append: kept {kept}, designed {want}");
        println!("  append 60 tokens: kept {kept}, recomputed {}", app.len() - kept);
    }
    // control: without the ring the edit near the end recomputes everything
    let next = edited(&tk, n - 6, n, 3);
    let kept = check_case_ring(&m, "no ring", &tk, &next, ctx, 64, 0);
    println!("  control without ring, edit at n-6: kept {kept}, recomputed {}", next.len() - kept);
    assert_eq!(kept, 0);
}

/// A long chat on one session (3 turns, replies generated by the model), then the last user message is edited: the answer
/// after the rollback equals a cold run of the edited conversation, strictly.
#[test]
#[ignore]
fn real_file_ring_chat_rollback() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = real_model() else { return };
    let ctx = 1024;
    let state = m.q35.as_ref().unwrap().state_bytes();
    for budget_mib in [40usize, 256] {
        let (stride, slots) = ring_plan(state, ctx, budget_mib << 20);
        let mut reused = m.new_session(ctx);
        reused.rec.as_mut().unwrap().set_ring(stride, slots);
        let mut prompt: Vec<u32> = Vec::new();
        for turn in 0..3u64 {
            prompt = reused.tokens.clone();
            prompt.extend(real_tokens(&m, 170, 100 + turn));
            let kept = reusable_prefix(&mut reused, &prompt, false, None);
            go(&m, &mut reused, &prompt, 24);
            println!("budget {budget_mib} MiB, turn {turn}: prompt {} tokens, kept {kept}, session now {} tokens, ring at {:?}", prompt.len(), reused.tokens.len(), reused.rec.as_ref().unwrap().ring_lens());
        }
        // edit the last user message: the first 120 of its 170 tokens stay, the rest changes
        let cut = prompt.len() - 50;
        let mut next = prompt[..cut].to_vec();
        next.extend(real_tokens(&m, 60, 777));
        let common = lcp(&reused.tokens, &next).min(next.len() - 1);
        let kept = reusable_prefix(&mut reused, &next, false, None);
        // what the ring may keep: the newest snapshot not beyond `common` (the live prefill marks of all turns, and the
        // last-token checkpoint of the third turn); never more than `common`
        assert!(kept <= common && kept % stride == 0 || kept == prompt.len() - 1, "kept {kept} is neither a mark of the stride {stride} nor the checkpoint");
        let got = go(&m, &mut reused, &next, 24);
        let mut fresh = m.new_session(ctx);
        fresh.rec.as_mut().unwrap().set_ring(1, 0);
        let want = go(&m, &mut fresh, &next, 24);
        assert_eq!(got, want, "the text after the rollback differs from the cold run");
        assert_same_as_fresh(&m, "rollback", &reused, &fresh);
        println!("budget {budget_mib} MiB (stride {stride}, {slots} slots): rollback to {common}; kept {kept}, recomputed {} of {}; identical to cold", next.len() - kept, next.len());
    }
}

/// Planted defects must break the strict identity on the real file (principle 3): a snapshot beyond the edit (32) and a
/// restored snapshot claimed one stride further (35).
#[test]
#[ignore]
fn real_file_ring_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = real_model() else { return };
    let ctx = 1024;
    let n = 400;
    let tk = real_tokens(&m, n, 1);
    let next = edited(&tk, 200, n, 5); // mark 128 / 192 exist below 200 with stride 64
    assert_eq!(check_case_ring(&m, "clean", &tk, &next, ctx, 64, 8), 192);
    for (id, what) in [(32u32, "a snapshot beyond the edit is used"), (35, "the restored snapshot is claimed one stride further")] {
        PLANT.store(id, Relaxed);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case_ring(&m, "bug", &tk, &next, ctx, 64, 8)));
        PLANT.store(0, Relaxed);
        assert!(r.is_err(), "the defect '{what}' was NOT detected on the real file");
        println!("planted {id} ({what}): caught by the strict identity check");
    }
}

/// Cost of a snapshot on the real model (median of 9 clones of the live state), the overhead of the ring on a prefill
/// (interleaved with/without, 3 rounds) and the memory the ring holds. The numbers depend on the load of the machine.
#[test]
#[ignore]
fn real_file_ring_snapshot_cost() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = real_model() else { return };
    let ctx = 1024;
    let n = 640;
    let state = m.q35.as_ref().unwrap().state_bytes();
    let tk = real_tokens(&m, n, 2);
    let mut s = m.new_session(ctx);
    s.rec.as_mut().unwrap().set_ring(64, 10);
    go(&m, &mut s, &tk, 1);
    let ring = s.rec.as_ref().unwrap().ring_lens();
    println!("ring after a {n}-token prompt (stride 64, 10 slots): {ring:?}; memory {:.1} MiB for {} snapshots + 1 checkpoint (state {:.2} MiB each)", (ring.len() * state) as f64 / 1048576.0, ring.len(), state as f64 / 1048576.0);
    let mut ms: Vec<f64> = (0..9)
        .map(|_| {
            let t = std::time::Instant::now();
            s.rec.as_mut().unwrap().checkpoint();
            t.elapsed().as_secs_f64() * 1000.0
        })
        .collect();
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("snapshot (clone of the {:.2} MiB state): median {:.2} ms, min {:.2}, max {:.2} over {} runs", state as f64 / 1048576.0, ms[4], ms[0], ms[8], ms.len());
    let mut with = Vec::new();
    let mut without = Vec::new();
    for round in 0..3 {
        for ring_on in [false, true] {
            let mut z = m.new_session(ctx);
            z.rec.as_mut().unwrap().set_ring(64, if ring_on { 10 } else { 0 });
            let t = std::time::Instant::now();
            go(&m, &mut z, &tk, 1);
            let secs = t.elapsed().as_secs_f64();
            println!("  round {round}, ring {}: prefill {n} tokens + 1 in {secs:.2} s", if ring_on { "on (stride 64)" } else { "off" });
            if ring_on { with.push(secs) } else { without.push(secs) }
        }
    }
    let med = |v: &mut Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    println!("prefill median: ring off {:.2} s, ring on {:.2} s", med(&mut without), med(&mut with));
}

/// The default session (`new_session`) follows `ring_plan` with the budget of the environment (256 MiB when
/// `BURITI_Q35_RING_MB` is not set in tests): the snapshots sit at the multiples of the stride.
#[test]
#[ignore]
fn real_file_ring_default_plan() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(m) = real_model() else { return };
    let ctx = 1024;
    let n = 700;
    let state = m.q35.as_ref().unwrap().state_bytes();
    let mb = std::env::var("BURITI_Q35_RING_MB").ok().and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(256);
    let (stride, slots) = ring_plan(state, ctx, mb << 20);
    let tk = real_tokens(&m, n, 3);
    let mut s = m.new_session(ctx);
    go(&m, &mut s, &tk, 1);
    let got = s.rec.as_ref().unwrap().ring_lens();
    let marks: Vec<usize> = (1..).map(|i| i * stride).take_while(|&p| p < n - 1).collect();
    let want: Vec<usize> = if stride == 0 || slots == 0 { vec![] } else { marks[marks.len().saturating_sub(slots)..].to_vec() };
    println!("default plan with {mb} MiB: stride {stride}, {slots} slots; ring after the prompt: {got:?}");
    assert_eq!(got, want);
}

// ------------------------------------------------------------------ one thread against N threads (A20-THREADS-1)

/// Number of synthetic models `thread_model` builds.
pub(crate) const THREAD_MODELS: usize = 4;

/// The synthetic models of the "one thread equals N threads" test (`thread_tests.rs`): dense Qwen3.5 (two shapes), Qwen3.5-MoE and Qwen3-Next.
/// F32 weights, loaded without repacking; the caller holds `LOCK` (the planted defects of this module are global).
pub(crate) fn thread_model(i: usize) -> (&'static str, Model) {
    let (name, sp) = [("qwen35 small", SMALL), ("qwen35 other", OTHER), ("qwen35moe", MOE35), ("qwen3next", NEXT)][i];
    let (m, _w, path) = load_model(sp, 21, "thr");
    let _ = std::fs::remove_file(&path);
    (name, m)
}

// ------------------------------------------------------------------ NEON recurrence (A21-NEONKERN-1), emulated on x86

/// Runs `gdn_head_generic` (the real one) and returns (state, output) for the data of `neon_gdn::sample`.
fn neon_gdn_generic_run(s: usize, n: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let (q, k, v, g, b, mut m) = super::neon_gdn::sample(s, n, seed);
    let stride = s + 3;
    let mut out = vec![0f32; n * s];
    super::gdn_head_generic(s, n, &mut m, &q, stride, &k, stride, &v, stride, &g, &b, &mut out);
    (m, out)
}

fn neon_gdn_kernel_run(s: usize, n: usize, seed: u64, chunk: usize) -> (Vec<f32>, Vec<f32>) {
    let (q, k, v, g, b, mut m) = super::neon_gdn::sample(s, n, seed);
    let stride = s + 3;
    let mut out = vec![0f32; n * s];
    let mut t = 0;
    while t < n {
        let c = chunk.min(n - t);
        unsafe { super::neon_gdn::gdn_head_neon(s, c, &mut m, &q[t * stride..], stride, &k[t * stride..], stride, &v[t * stride..], stride, &g[t..t + c], &b[t..t + c], &mut out[t * s..(t + c) * s]) };
        t += c;
    }
    (m, out)
}

const NEON_GDN_SHAPES: [(usize, usize); 8] = [(1, 3), (5, 2), (8, 1), (13, 4), (20, 5), (24, 2), (64, 7), (128, 3)];

/// The NEON kernel (emulated) equals the real generic function bit for bit, state and output, for sizes with and without a
/// scalar tail; the plain-Rust reference of its self-test equals the generic function too; a batch equals the tokens one by one.
#[test]
fn neon_gdn_kernel_equals_the_generic_path_bit_for_bit() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (i, (s, n)) in NEON_GDN_SHAPES.iter().enumerate() {
        let seed = 700 + i as u64;
        let (m0, o0) = neon_gdn_generic_run(*s, *n, seed);
        for chunk in [*n, 1, 2] {
            let (m1, o1) = neon_gdn_kernel_run(*s, *n, seed, chunk);
            assert_eq!(bits(&m0), bits(&m1), "S={s} n={n} chunk={chunk}: state differs");
            assert_eq!(bits(&o0), bits(&o1), "S={s} n={n} chunk={chunk}: output differs");
        }
        let (q, k, v, g, b, mut m) = super::neon_gdn::sample(*s, *n, seed);
        let stride = s + 3;
        let mut out = vec![0f32; n * s];
        super::neon_gdn::gdn_head_reference(*s, *n, &mut m, &q, stride, &k, stride, &v, stride, &g, &b, &mut out);
        assert_eq!(bits(&m0), bits(&m), "S={s}: reference state differs from the generic path");
        assert_eq!(bits(&o0), bits(&out), "S={s}: reference output differs from the generic path");
    }
}

/// Teeth: with a defect planted in the GENERIC function (the output scale, planted 8) the kernel/generic comparison must fail.
#[test]
fn neon_gdn_comparison_has_teeth() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    PLANT.store(8, Relaxed);
    let (_, o0) = neon_gdn_generic_run(20, 3, 700);
    PLANT.store(0, Relaxed);
    let (_, o1) = neon_gdn_kernel_run(20, 3, 700, 3);
    assert_ne!(bits(&o0), bits(&o1), "a planted generic defect went unnoticed");
}

// ------------------------------------------------------------------ A34: the Qwen3.8 family template (Qwen3.8-27B, Qwen-SEA-LION v5 9B)

/// The part of the Qwen3.5 / Qwen3.8 template that decides where the reasoning of old assistant turns is kept: only after the last REAL
/// user query (a user turn made only of tool responses is not a query). Qwen-SEA-LION v5 9B's template is adapted from the Qwen3.8-27B one
/// (the card says so) and keeps this rule. The engine reads the rule from this marker text in the file (`think_after_query`).
const QWEN38_STYLE_TEMPLATE: &str = "{%- set ns = namespace(last_query_index=0) %}{%- for message in messages %}{%- if loop.index0 > ns.last_query_index %}{{ message.reasoning_content }}{%- endif %}<|im_start|>{{ message.role }}\n{{ message.content|trim }}<|im_end|>\n{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n<think>\n{%- endif %}";

fn a34_plant() -> u32 {
    std::env::var("BURITI_PLANT_A34_QTPL").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[test]
fn a34_the_qwen38_template_keeps_the_reasoning_only_after_the_last_real_query() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // planted 1: the file carries the plain template (no marker), so the engine drops the reasoning everywhere and the expectation below fails
    let tpl = if a34_plant() == 1 { TEMPLATE } else { QWEN38_STYLE_TEMPLATE };
    let w = make_weights(SMALL, 5);
    let path = tmp_path("a34tpl");
    write_gguf_tpl(SMALL, &w, &path, &sections_of(SMALL), tpl);
    let m = Model::load_with(&path, false).expect("load the synthetic GGUF");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let ids = m.tok.chat_prompt(&[
        msg("user", "q1"),
        msg("assistant", "<think>r1</think>\n\na1"),
        msg("user", "q2"),
        msg("assistant", "<think>r2</think>\n\na2"),
        msg("user", "<tool_response>x</tool_response>"),
    ]);
    let text = m.tok.render_all(&ids);
    let want = "<|im_start|>user\nq1<|im_end|>\n<|im_start|>assistant\n<think>r1</think>\n\na1<|im_end|>\n<|im_start|>user\nq2<|im_end|>\n<|im_start|>assistant\n<think>\nr2\n</think>\n\na2<|im_end|>\n<|im_start|>user\n<tool_response>x</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n";
    assert_eq!(text, want, "after the last real query (the tool loop) the reasoning of an old assistant turn is re-written as a think block; before it the turn is left as it is (the synthetic arch is not a Qwen 3 family arch, so the older-turn drop is a different rule, tested with the real arch)");
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ A40: the Clef backbone (architecture `clef`, hidden rows of every position)

fn clef_model(tag: &str) -> (Model, std::path::PathBuf) {
    AS_CLEF.with(|c| c.set(true));
    let (m, _w, path) = load_model(SMALL, 7, tag);
    AS_CLEF.with(|c| c.set(false));
    (m, path)
}

/// The hidden row the logits of a prefix are made from (what `want_logits` leaves in `s.xn`).
fn prefix_row(m: &Model, ids: &[u32], k: usize) -> Vec<f32> {
    let mut s = m.new_session(ids.len());
    m.forward_batch(&mut s, &ids[..k], 0, true);
    s.xn.clone()
}

/// A `clef` file loads as the Qwen3.5 backbone, and the row of EVERY position given by `q35_hidden_all` is, bit by bit, the row that
/// gives the logits of the prefix that ends there (so it is after the output norm, in the right order, for the pieces of 64 tokens and
/// for the one after them).
#[test]
fn a40_clef_backbone_rows_equal_the_rows_behind_the_logits_of_every_prefix() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, path) = clef_model("clefbb");
    assert_eq!(m.gguf_meta().get("general.architecture").and_then(|v| v.as_str()), Some("clef"));
    let ids = toks(70, 3); // pieces of 64 and 6
    let n = SMALL.n_embd;
    let hid = m.q35_hidden_all(&ids, &std::sync::atomic::AtomicBool::new(false)).expect("hidden rows");
    assert_eq!(hid.len(), ids.len() * n);
    for k in [1usize, 2, 5, 33, 63, 64, 65, 70] {
        let want = prefix_row(&m, &ids, k);
        assert!(same_bits(&hid[(k - 1) * n..k * n], &want), "the hidden row of position {} is not the row behind the logits of the prefix", k - 1);
    }
    drop(m);
    let _ = std::fs::remove_file(&path);
}

/// The same file under the name `qwen35` gives the same rows: the architecture name changes nothing of the arithmetic.
#[test]
fn a40_clef_backbone_equals_the_qwen35_file_of_the_same_weights() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (c, cpath) = clef_model("clefsame_a");
    let (q, _w, qpath) = load_model(SMALL, 7, "clefsame_b");
    let ids = toks(20, 9);
    let off = std::sync::atomic::AtomicBool::new(false);
    let (a, b) = (c.q35_hidden_all(&ids, &off).unwrap(), q.q35_hidden_all(&ids, &off).unwrap());
    assert!(same_bits(&a, &b));
    drop((c, q));
    let _ = std::fs::remove_file(&cpath);
    let _ = std::fs::remove_file(&qpath);
}

/// An empty input, a token outside the vocabulary, a cancelled call and a model that is not Qwen3.5 are refused with a message, never a panic.
#[test]
fn a40_clef_backbone_refusals() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, path) = clef_model("clefref");
    let off = std::sync::atomic::AtomicBool::new(false);
    assert!(m.q35_hidden_all(&[], &off).unwrap_err().contains("no tokens"));
    assert!(m.q35_hidden_all(&[1, 99_999], &off).unwrap_err().contains("outside the vocabulary"));
    let on = std::sync::atomic::AtomicBool::new(true);
    assert_eq!(m.q35_hidden_all(&toks(5, 1), &on).unwrap_err(), "cancelled");
    drop(m);
    let _ = std::fs::remove_file(&path);
}

/// Teeth: the raw residual stream (400), the output norm without its weight (401) and the rows of a piece in reverse order (402) are each caught.
#[test]
fn a40_clef_backbone_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, path) = clef_model("clefplant");
    let ids = toks(70, 3);
    let n = SMALL.n_embd;
    let off = std::sync::atomic::AtomicBool::new(false);
    for plant in [400u32, 401, 402] {
        PLANT.store(plant, Relaxed);
        let hid = m.q35_hidden_all(&ids, &off).unwrap();
        PLANT.store(0, Relaxed);
        let caught = [1usize, 5, 33, 64, 70].iter().any(|&k| !same_bits(&hid[(k - 1) * n..k * n], &prefix_row(&m, &ids, k)));
        assert!(caught, "planted {plant} was not caught");
    }
    drop(m);
    let _ = std::fs::remove_file(&path);
}

#[path = "qwen35_a44_reuse_tests.rs"]
mod qwen35_a44_reuse_tests;

#[path = "qwen35_mtp_tests.rs"]
mod qwen35_mtp_tests;

#[path = "qwen35_had_tests.rs"]
mod qwen35_had_tests;
