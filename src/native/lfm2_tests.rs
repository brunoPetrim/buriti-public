//! Tests of the Liquid LFM2 path (arch `lfm2`: gated short convolutions with their own state plus a few attention layers) on tiny synthetic
//! models (F32 weights): a naive f64 reference written independently of the engine code (the convolution runs over the whole history, no
//! state at all), planted defects in every piece (CLAUDE.md principle 3), batch == token by token INCLUDING the state bytes, the loader
//! refusals, the memory plan, the state reuse rules (the convolution state follows the same checkpoint logic as the Qwen3.5 state) and the
//! chat prompt. NOTHING here was compared with llama.cpp or run on a real LFM2 file (round a21: no compile, no model); see REPORT.md of s28.
//!
//! The planted defects of the convolution have ids 100..=107 of `PLANT` (and, from the test executable, `BURITI_PLANT_A21_LFM2=<id>`).

use super::*;
use std::sync::atomic::Ordering::Relaxed;

fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0 // [-1, 1)
}

#[derive(Clone, Copy)]
struct Spec {
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    n_ff: usize,
    l_cache: usize,
    /// `head_count_kv` of every layer: 0 = convolution layer, else the number of key/value heads of an attention layer
    kv: &'static [i32],
}
/// conv conv ATTN conv ATTN, GQA 4:2, 3 taps
const SMALL: Spec = Spec { n_embd: 64, n_head: 4, n_kv: 2, n_ff: 96, l_cache: 3, kv: &[0, 0, 2, 0, 2] };
/// ATTN conv conv ATTN, MQA 6:1, 4 taps (the first layer attends, as the smaller LFM2 files do not always start with a convolution)
const OTHER: Spec = Spec { n_embd: 48, n_head: 6, n_kv: 1, n_ff: 64, l_cache: 4, kv: &[1, 0, 0, 1] };
const THETA: f32 = 10000.0;
const EPS: f32 = 1e-5;

impl Spec {
    fn hd(&self) -> usize {
        self.n_embd / self.n_head
    }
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

const SPECIALS: [&str; 4] = ["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|endoftext|>"];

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
    let (hd, e) = (sp.hd(), sp.n_embd);
    let (q_dim, kv_dim) = (sp.n_head * hd, sp.n_kv * hd);
    let nv = vocab().0.len();
    let mut out: Vec<T> = Vec::new();
    let mat = |name: String, rows: usize, cols: usize, out: &mut Vec<T>, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt();
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k * 1.7).collect() });
    };
    let vecf = |name: String, n: usize, base: f32, amp: f32, out: &mut Vec<T>, s: &mut u64| {
        out.push(T { name, dims: vec![n], data: (0..n).map(|_| base + lcg(s) * amp).collect() });
    };
    out.push(T { name: "token_embd.weight".into(), dims: vec![e, nv], data: (0..nv * e).map(|_| lcg(&mut s)).collect() });
    vecf("token_embd_norm.weight".into(), e, 1.0, 0.3, &mut out, &mut s);
    for (i, &kvh) in sp.kv.iter().enumerate() {
        let p = |x: &str| format!("blk.{i}.{x}");
        vecf(p("attn_norm.weight"), e, 1.0, 0.3, &mut out, &mut s);
        vecf(p("ffn_norm.weight"), e, 1.0, 0.3, &mut out, &mut s);
        if kvh == 0 {
            mat(p("shortconv.in_proj.weight"), 3 * e, e, &mut out, &mut s);
            out.push(T { name: p("shortconv.conv.weight"), dims: vec![sp.l_cache, e], data: (0..e * sp.l_cache).map(|_| lcg(&mut s) * 0.9).collect() });
            mat(p("shortconv.out_proj.weight"), e, e, &mut out, &mut s);
        } else {
            mat(p("attn_q.weight"), q_dim, e, &mut out, &mut s);
            mat(p("attn_k.weight"), kv_dim, e, &mut out, &mut s);
            mat(p("attn_v.weight"), kv_dim, e, &mut out, &mut s);
            mat(p("attn_output.weight"), e, q_dim, &mut out, &mut s);
            vecf(p("attn_q_norm.weight"), hd, 1.0, 0.3, &mut out, &mut s);
            vecf(p("attn_k_norm.weight"), hd, 1.0, 0.3, &mut out, &mut s);
        }
        mat(p("ffn_gate.weight"), sp.n_ff, e, &mut out, &mut s);
        mat(p("ffn_up.weight"), sp.n_ff, e, &mut out, &mut s);
        mat(p("ffn_down.weight"), e, sp.n_ff, &mut out, &mut s);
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

const TEMPLATE: &str = "{{- bos_token -}}{%- for message in messages %}{{- '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' -}}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' -}}{%- endif %}";

/// What a test may break in the file.
struct Opts {
    kv: Vec<i32>,
    l_cache: u32,
    pre: &'static str,
    /// `general.architecture` (and the prefix of the keys): `lfm2`, or `lfm2moe` in the tests of the MoE variant
    arch: &'static str,
    /// more `u32` keys under the architecture prefix (the MoE ones)
    extra: Vec<(&'static str, u32)>,
}

fn opts_of(sp: Spec) -> Opts {
    Opts { kv: sp.kv.to_vec(), l_cache: sp.l_cache as u32, pre: "lfm2", arch: "lfm2", extra: Vec::new() }
}

/// Synthetic LFM2 GGUF (F32 weights).
fn write_gguf(sp: Spec, w: &[T], path: &std::path::Path, o: &Opts) {
    let (tokens, merges) = vocab();
    let mut types = vec![1i32; tokens.len()];
    for t in types.iter_mut().skip(tokens.len() - SPECIALS.len()) {
        *t = 3;
    }
    let mut body = W(Vec::new(), 0);
    body.kv_str("general.architecture", o.arch);
    body.kv_u32(&format!("{}.block_count", o.arch), sp.kv.len() as u32);
    body.kv_u32(&format!("{}.context_length", o.arch), 4096);
    body.kv_u32(&format!("{}.embedding_length", o.arch), sp.n_embd as u32);
    body.kv_u32(&format!("{}.feed_forward_length", o.arch), sp.n_ff as u32);
    body.kv_u32(&format!("{}.attention.head_count", o.arch), sp.n_head as u32);
    body.kv_i32s(&format!("{}.attention.head_count_kv", o.arch), &o.kv);
    body.kv_f32(&format!("{}.rope.freq_base", o.arch), THETA);
    body.kv_f32(&format!("{}.attention.layer_norm_rms_epsilon", o.arch), EPS);
    body.kv_u32(&format!("{}.shortconv.l_cache", o.arch), o.l_cache);
    for (k, v) in &o.extra {
        body.kv_u32(&format!("{}.{k}", o.arch), *v);
    }
    body.kv_str("tokenizer.ggml.model", "gpt2");
    body.kv_str("tokenizer.ggml.pre", o.pre);
    body.kv_strs("tokenizer.ggml.tokens", &tokens);
    body.kv_strs("tokenizer.ggml.merges", &merges);
    body.kv_i32s("tokenizer.ggml.token_type", &types);
    body.kv_u32("tokenizer.ggml.bos_token_id", (tokens.len() - 4) as u32);
    body.kv_u32("tokenizer.ggml.eos_token_id", (tokens.len() - 2) as u32);
    body.kv_str("tokenizer.chat_template", TEMPLATE);
    let mut h = W(Vec::new(), 0);
    h.0.extend(b"GGUF");
    h.u32(3);
    h.u64(w.len() as u64);
    h.u64(body.1);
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
    std::env::temp_dir().join(format!("buriti-lfm2-{}-{}-{tag}.gguf", std::process::id(), N.fetch_add(1, Relaxed)))
}

fn load_model(sp: Spec, seed: u64, tag: &str) -> (Model, Vec<T>, std::path::PathBuf) {
    let w = make_weights(sp, seed);
    let path = tmp_path(tag);
    write_gguf(sp, &w, &path, &opts_of(sp));
    let m = Model::load_with(&path, false).expect("load the synthetic LFM2 GGUF");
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

fn silu_ref(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn round_f16(v: f64) -> f64 {
    crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v as f32)) as f64
}

/// Logits of the last token, in f64 (only K and V go through f16, as the engine's cache does). The convolution here has NO state: every channel
/// keeps the whole history of `B * x` and each output sums the taps over it (the position before the start counts as 0).
fn ref_logits(sp: Spec, w: &[T], tokens: &[u32]) -> Vec<f64> {
    let (hd, e, n_head, n_kv) = (sp.hd(), sp.n_embd, sp.n_head, sp.n_kv);
    let (q_dim, kv_dim) = (n_head * hd, n_kv * hd);
    let group = n_head / n_kv;
    let nv = vocab().0.len();
    let embd = get(w, "token_embd.weight");
    let n_layer = sp.kv.len();
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut hist: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer]; // B * x of every past token
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = embd[tk as usize * e..(tk as usize + 1) * e].iter().map(|&v| v as f64).collect();
        for li in 0..n_layer {
            let p = |n: &str| get(w, &format!("blk.{li}.{n}"));
            let xn = rms_ref(&x, p("attn_norm.weight"));
            let mixed: Vec<f64> = if sp.kv[li] == 0 {
                let proj = lin(&xn, p("shortconv.in_proj.weight"), 3 * e);
                let (b, c, xv) = (&proj[..e], &proj[e..2 * e], &proj[2 * e..]);
                hist[li].push((0..e).map(|i| b[i] * xv[i]).collect());
                let cw = p("shortconv.conv.weight");
                let lc = sp.l_cache;
                let mut y = vec![0f64; e];
                for ch in 0..e {
                    let mut sum = 0f64;
                    for i in 0..lc {
                        // tap i multiplies the input `lc - 1 - i` tokens back
                        let back = lc - 1 - i;
                        if pos >= back {
                            sum += cw[ch * lc + i] as f64 * hist[li][pos - back][ch];
                        }
                    }
                    y[ch] = c[ch] * sum;
                }
                lin(&y, p("shortconv.out_proj.weight"), e)
            } else {
                let mut q = lin(&xn, p("attn_q.weight"), q_dim);
                let mut k = lin(&xn, p("attn_k.weight"), kv_dim);
                let v = lin(&xn, p("attn_v.weight"), kv_dim);
                for h in 0..n_head {
                    let qh = rms_ref(&q[h * hd..(h + 1) * hd], p("attn_q_norm.weight"));
                    q[h * hd..(h + 1) * hd].copy_from_slice(&qh);
                }
                for h in 0..n_kv {
                    let kh = rms_ref(&k[h * hd..(h + 1) * hd], p("attn_k_norm.weight"));
                    k[h * hd..(h + 1) * hd].copy_from_slice(&kh);
                }
                // NeoX rotation of every dimension
                let rot = |vec: &mut [f64], heads: usize| {
                    for h in 0..heads {
                        for i in 0..hd / 2 {
                            let ang = pos as f64 * (THETA as f64).powf(-(2.0 * i as f64) / hd as f64);
                            let (sn, cs) = ang.sin_cos();
                            let (a, b) = (vec[h * hd + i], vec[h * hd + i + hd / 2]);
                            vec[h * hd + i] = a * cs - b * sn;
                            vec[h * hd + i + hd / 2] = a * sn + b * cs;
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
                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let zsum: f64 = ex.iter().sum();
                    for d in 0..hd {
                        att[h * hd + d] = (0..=pos).map(|t| ex[t] / zsum * vs[li][t][g * hd + d]).sum::<f64>();
                    }
                }
                lin(&att, p("attn_output.weight"), e)
            };
            for i in 0..e {
                x[i] += mixed[i];
            }
            let xn = rms_ref(&x, p("ffn_norm.weight"));
            let down = ffn_ref(sp, w, li, &xn);
            for i in 0..e {
                x[i] += down[i];
            }
        }
        if pos == tokens.len() - 1 {
            let xn = rms_ref(&x, get(w, "token_embd_norm.weight"));
            last = (0..nv).map(|r| (0..e).map(|c| embd[r * e + c] as f64 * xn[c]).sum::<f64>()).collect();
        }
    }
    last
}

/// The feed-forward block of layer `li` in f64: the dense SwiGLU, or (when the layer has a router, LFM2-MoE) the routed experts of `moe_ffn_ref`.
fn ffn_ref(sp: Spec, w: &[T], li: usize, xn: &[f64]) -> Vec<f64> {
    let e = sp.n_embd;
    let p = |n: &str| get(w, &format!("blk.{li}.{n}"));
    if w.iter().any(|t| t.name == format!("blk.{li}.ffn_gate_inp.weight")) {
        return moe_ffn_ref(w, li, xn);
    }
    let g = lin(xn, p("ffn_gate.weight"), sp.n_ff);
    let u = lin(xn, p("ffn_up.weight"), sp.n_ff);
    let hid: Vec<f64> = g.iter().zip(&u).map(|(a, b)| silu_ref(*a) * b).collect();
    lin(&hid, p("ffn_down.weight"), e)
}

/// LFM2-MoE test model: experts used per token, and whether the weights are normalised (the file keys `expert_used_count` and `expert_weights_norm` are written from these).
const MOE_USED: usize = 2;
const MOE_NORM: bool = true;

/// Routed experts in f64, written plainly from the rule (not from the engine): `p = sigmoid(gate_inp . x)`; the experts are the `MOE_USED` largest of `p + bias`;
/// their weights are `p` (without the bias), divided by their sum when `MOE_NORM`; the output is the sum of `weight * down(silu(gate x) * up x)`.
fn moe_ffn_ref(w: &[T], li: usize, xn: &[f64]) -> Vec<f64> {
    let e = xn.len();
    let p = |n: &str| get(w, &format!("blk.{li}.{n}"));
    let ne = p("ffn_gate_inp.weight").len() / e;
    let logits = lin(xn, p("ffn_gate_inp.weight"), ne);
    let probs: Vec<f64> = logits.iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let bias = p("exp_probs_b.bias");
    let mut idx: Vec<usize> = (0..ne).collect();
    idx.sort_by(|&a, &b| (probs[b] + bias[b] as f64).partial_cmp(&(probs[a] + bias[a] as f64)).unwrap().then(a.cmp(&b)));
    idx.truncate(MOE_USED);
    let mut wt: Vec<f64> = idx.iter().map(|&k| probs[k]).collect();
    if MOE_NORM {
        let sum: f64 = wt.iter().sum();
        wt.iter_mut().for_each(|x| *x /= sum);
    }
    let nf = p("ffn_gate_exps.weight").len() / (ne * e);
    let mut out = vec![0f64; e];
    for (&k, &wk) in idx.iter().zip(&wt) {
        let g = lin(xn, &p("ffn_gate_exps.weight")[k * nf * e..(k + 1) * nf * e], nf);
        let u = lin(xn, &p("ffn_up_exps.weight")[k * nf * e..(k + 1) * nf * e], nf);
        let hid: Vec<f64> = g.iter().zip(&u).map(|(a, b)| silu_ref(*a) * b).collect();
        let d = lin(&hid, &p("ffn_down_exps.weight")[k * e * nf..(k + 1) * e * nf], e);
        for i in 0..e {
            out[i] += wk * d[i];
        }
    }
    out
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
fn lfm2_matches_naive_f64_reference() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (sp, seed) in [(SMALL, 7u64), (OTHER, 9)] {
        let (d1, d2, scale) = engine_vs_ref(sp, seed, 14, 0);
        eprintln!("lfm2 layers={} taps={}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2})", sp.kv.len(), sp.l_cache);
        assert!(d1 < tol(scale), "token by token is far from the reference: {d1} (tol {})", tol(scale));
        assert!(d2 < tol(scale), "batch is far from the reference: {d2}");
    }
}

/// A defect planted in each new operation: the test above must fail (principle 3). 13, 14 and 15 are the Qwen3.5 defects that also sit in the
/// attention layers LFM2 shares (adjacent-pair RoPE, no norm before the FFN, no RMS norm on the query).
#[test]
fn lfm2_planted_bugs_are_caught() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let names = [
        (100, "convolution taps reversed"),
        (101, "convolution state off by one"),
        (102, "output gate taken from the B third instead of C"),
        (103, "SiLU after the convolution"),
        (104, "no B gate on the convolution input"),
        (13, "adjacent-pair RoPE instead of NeoX"),
        (14, "FFN input without the ffn_norm"),
        (15, "no RMS norm on the query"),
    ];
    for (sp, seed) in [(SMALL, 7u64), (OTHER, 9)] {
        for (id, what) in names {
            let (d1, _d2, scale) = engine_vs_ref(sp, seed, 14, id);
            eprintln!("lfm2 defect {id} ({what}): diff {d1:.3e} (tol {:.1e})", tol(scale));
            assert!(d1 > 3.0 * tol(scale), "the defect '{what}' was NOT detected (diff {d1})");
        }
    }
    // 107 only exists in a batch: the state is forgotten between two batches, so the token-by-token run is right and the batch is wrong
    let (d1, d2, scale) = engine_vs_ref(SMALL, 7, 14, 107);
    assert!(d1 < tol(scale), "defect 107 must not touch the token-by-token path");
    assert!(d2 > 3.0 * tol(scale), "the state forgotten between batches was NOT detected (diff {d2})");
}

/// Principle 1: the batch prefill is identical to token by token: logits, KV bytes and the state bytes (the convolution state of every layer).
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
    let kv = sp.n_kv * sp.hd();
    let kv_eq = (0..sp.kv.len()).all(|l| a.k[l].len() == b.k[l].len() && (a.k[l].is_empty() || (a.k[l][..ntok * kv] == b.k[l][..ntok * kv] && a.v[l][..ntok * kv] == b.v[l][..ntok * kv])));
    let (sa, sb) = (a.rec.as_ref().unwrap().bytes(), b.rec.as_ref().unwrap().bytes());
    assert!(sa.iter().any(|&x| x != 0), "the state must hold something after the prompt");
    let state_eq = sa == sb;
    drop(m);
    let _ = std::fs::remove_file(&path);
    (logits_eq, kv_eq, state_eq)
}

#[test]
fn lfm2_batch_equals_sequential_strict() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, OTHER] {
        let (l, kv, st) = strict_batch_check(sp, 21);
        assert!(l, "batch logits differ (bit by bit) from token by token");
        assert!(kv, "batch KV bytes differ from token by token");
        assert!(st, "batch convolution-state bytes differ from token by token");
    }
}

#[test]
fn lfm2_batch_planted_bugs_are_caught() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (id, what) in [(107, "the convolution state forgotten at the start of a batch"), (21, "RoPE position off by one, batch only")] {
        PLANT.store(id, Relaxed);
        let (l, kv, st) = strict_batch_check(SMALL, 21);
        PLANT.store(0, Relaxed);
        eprintln!("lfm2 defect {id} ({what}): logits equal={l}, KV equal={kv}, state equal={st}");
        assert!(!(l && kv && st), "the defect '{what}' was NOT detected by the strict equality");
    }
}

// ------------------------------------------------------------------ loader and memory plan

#[test]
fn lfm2_loader_refusals_and_memory_plan() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // the plan: 3 convolution layers of SMALL keep `n_embd * (taps - 1)` floats each; only the attention layers hold a KV cache
    let (m, _w, path) = load_model(SMALL, 3, "mem");
    let q = m.q35.as_ref().unwrap();
    assert!(q.lfm);
    assert_eq!(q.state_bytes(), 3 * 64 * 2 * 4);
    let s = m.new_session(64);
    assert!(s.k[0].is_empty() && s.k[1].is_empty() && !s.k[2].is_empty() && s.k[3].is_empty() && !s.v[4].is_empty());
    assert_eq!(s.rec.as_ref().unwrap().bytes().len(), q.state_bytes());
    assert_eq!(m.cfg.n_kv, 2);
    assert_eq!(m.cfg.n_ff, 96, "the FFN width comes from the tensors");
    drop(m);
    let _ = std::fs::remove_file(&path);

    let p = tmp_path("bad");
    let w = make_weights(SMALL, 3);
    let refuse = |w: &[T], o: &Opts, what: &str| {
        write_gguf(SMALL, w, &p, o);
        assert!(Model::load_with(&p, false).is_err(), "{what} must be an error");
    };
    refuse(&w, &Opts { kv: vec![0, 0, 2, 0, 1], ..opts_of(SMALL) }, "attention layers with different key/value head counts");
    refuse(&w, &Opts { kv: vec![0; 5], ..opts_of(SMALL) }, "a model without any attention layer");
    refuse(&w, &Opts { kv: vec![0, 0, 2, 0], ..opts_of(SMALL) }, "a head_count_kv array shorter than block_count");
    refuse(&w, &Opts { l_cache: 1, ..opts_of(SMALL) }, "a convolution of one tap");
    refuse(&w, &Opts { pre: "llama-bpe", ..opts_of(SMALL) }, "another pre-tokenizer");
    let mut w2 = make_weights(SMALL, 3);
    w2.retain(|t| t.name != "blk.0.shortconv.out_proj.weight");
    refuse(&w2, &opts_of(SMALL), "a missing convolution tensor");
    let mut w3 = make_weights(SMALL, 3);
    {
        let t = w3.iter_mut().find(|t| t.name == "blk.1.shortconv.in_proj.weight").unwrap();
        t.dims = vec![64, 128];
        t.data.truncate(128 * 64);
    }
    refuse(&w3, &opts_of(SMALL), "an in_proj with 2 * n_embd rows");
    let mut w4 = make_weights(SMALL, 3);
    {
        let t = w4.iter_mut().find(|t| t.name == "blk.1.shortconv.conv.weight").unwrap();
        t.dims = vec![2, 64];
        t.data.truncate(128);
    }
    refuse(&w4, &opts_of(SMALL), "a convolution with fewer taps than l_cache");
    // the final norm may also be called output_norm
    let mut w5 = make_weights(SMALL, 3);
    w5.iter_mut().find(|t| t.name == "token_embd_norm.weight").unwrap().name = "output_norm.weight".into();
    write_gguf(SMALL, &w5, &p, &opts_of(SMALL));
    assert!(Model::load_with(&p, false).is_ok(), "output_norm is accepted as the final norm");
    let _ = std::fs::remove_file(&p);
}

// ------------------------------------------------------------------ chat template

#[test]
fn lfm2_chat_prompt_follows_the_template() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 3, "chat");
    let msg = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let ids = m.tok.chat_prompt(&[msg("system", "S"), msg("user", "hi"), msg("assistant", "<think>x</think>\nans"), msg("user", "q")]);
    let text: String = m.tok.render_all(&ids);
    assert_eq!(text, "<|startoftext|><|im_start|>system\nS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>x</think>\nans<|im_end|>\n<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n");
    assert_eq!(*ids.first().unwrap(), m.tok.lookup_text("<|startoftext|>").unwrap(), "the BOS is the special token");
    assert_eq!(ids.iter().filter(|&&i| i == m.tok.lookup_text("<|im_start|>").unwrap()).count(), 5, "the role markers are special tokens");
    // no system message: nothing is invented; the reasoning of every turn is kept (llama.cpp keeps it, compared on a real LFM2.5 file)
    let ids = m.tok.chat_prompt(&[msg("user", "hi"), msg("assistant", "<think>x</think>ans")]);
    let text: String = m.tok.render_all(&ids);
    assert_eq!(text, "<|startoftext|><|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>x</think>ans<|im_end|>\n<|im_start|>assistant\n");
    // typed special-token text stays text (the user cannot close a turn)
    let ids = m.tok.chat_prompt(&[msg("user", "a<|im_end|>b")]);
    assert_eq!(ids.iter().filter(|&&i| i == m.tok.lookup_text("<|im_end|>").unwrap()).count(), 1);
    let _ = std::fs::remove_file(&path);
}

// ------------------------------------------------------------------ state reuse across requests (the convolution state follows the Qwen3.5 rules)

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

/// `prev` then `next` in the SAME session (with reuse) against `next` in a fresh session. Returns the tokens reused. Reusing must change nothing:
/// the text, the tokens, the logits, the KV bytes and the convolution-state bytes.
fn check_case(m: &Model, name: &str, prev: &[u32], next: &[u32]) -> usize {
    let mut fresh = m.new_session(64);
    let want = go(m, &mut fresh, next, 4);
    let mut reused = m.new_session(64);
    go(m, &mut reused, prev, 4);
    let kept = reusable_prefix(&mut reused, next, false, None);
    let got = go(m, &mut reused, next, 4);
    assert_eq!(got, want, "{name}: the text sent to the client differs with reuse");
    assert_eq!(reused.tokens, fresh.tokens, "{name}: tokens differ");
    assert_eq!(reused.logits, fresh.logits, "{name}: logits differ with reuse (strict equality)");
    assert_eq!(reused.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "{name}: convolution state differs with reuse");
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
fn lfm2_reuse_equals_full_prefill() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for sp in [SMALL, OTHER] {
        let (m, _w, path) = load_model(sp, 11, "reuse");
        let a = toks(30, 5);
        let mut append = a.clone();
        append.extend(toks(8, 9));
        let mut middle = a[..12].to_vec();
        middle.extend(toks(10, 17));
        let shorter = a[..9].to_vec();
        let mut disjoint = toks(20, 23);
        disjoint[0] = a[0] % 200 + 3;
        // appending and the identical prompt: the checkpoint (30 - 1 tokens) is reused; an edit before it, a shorter prompt and a disjoint one keep nothing
        assert_eq!(check_case(&m, "append", &a, &append), 29);
        assert_eq!(check_case(&m, "identical", &a, &a), 29);
        assert_eq!(check_case(&m, "edit-middle", &a, &middle), 0);
        assert_eq!(check_case(&m, "shorter", &a, &shorter), 0);
        assert_eq!(check_case(&m, "disjoint", &a, &disjoint), 0);
        drop(m);
        let _ = std::fs::remove_file(&path);
    }
}

/// The planted defects of the reuse rules (31: the old state kept while the cache starts at 0) must break the checks above on this family too.
#[test]
fn lfm2_planted_reuse_bug_is_caught() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "reuse-bug");
    let a = toks(30, 5);
    let mut disjoint = toks(20, 23);
    disjoint[0] = a[0] % 200 + 3;
    PLANT.store(31, Relaxed);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check_case(&m, "disjoint", &a, &disjoint)));
    PLANT.store(0, Relaxed);
    assert!(r.is_err(), "a convolution state not reset between conversations was NOT detected");
    let _ = std::fs::remove_file(&path);
}

/// The ring of checkpoints snapshots the convolution state too: a prompt edited at any position restarts from the newest snapshot and gives the same bytes.
#[test]
fn lfm2_ring_restores_the_convolution_state() {
    let _g = super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _w, path) = load_model(SMALL, 11, "ring");
    let a = toks(60, 5);
    // snapshots at 16, 32 and 48 (below the last prompt token 59); an edit at `p` restarts from the newest one not beyond `p`
    for (edit_at, expect) in [(10usize, 0usize), (25, 16), (41, 32), (58, 48)] {
        let mut b = a.clone();
        b[edit_at] = (b[edit_at] + 7) % 250 + 1;
        let mut fresh = m.new_session(128);
        fresh.rec.as_mut().unwrap().set_ring(1, 0);
        let want = go(&m, &mut fresh, &b, 3);
        let mut s = m.new_session(128);
        s.rec.as_mut().unwrap().set_ring(16, 4);
        go(&m, &mut s, &a, 3);
        let kept = reusable_prefix(&mut s, &b, false, None);
        assert_eq!(kept, expect, "edit at {edit_at}: the ring must give the newest snapshot not beyond the edit");
        let got = go(&m, &mut s, &b, 3);
        assert_eq!(got, want, "edit at {edit_at}: text differs after a restore from the ring");
        assert_eq!(s.logits, fresh.logits, "edit at {edit_at}: logits differ after a restore from the ring");
        assert_eq!(s.rec.as_ref().unwrap().bytes(), fresh.rec.as_ref().unwrap().bytes(), "edit at {edit_at}: state differs after a restore from the ring");
    }
    let _ = std::fs::remove_file(&path);
}

/// Tests of the MoE variant `lfm2moe` (same blocks, routed experts in the layers that have a router).
#[path = "lfm2moe_tests.rs"]
mod lfm2moe_tests;

/// Tests of the Liquid LFM3 variant `lfm3` (sliding-window layers, head gate, sandwich norms, partial RoPE through `rope_freqs.weight`; round a21, s30).
#[path = "lfm3_tests.rs"]
mod lfm3_tests;
