//! D94: Gemma 2 against a naive f64 reference on a synthetic F32 model, strict "batch == token by token" on it, and the
//! chat formats of Gemma 2 and of the two "tekken" Mistrals on synthetic vocabularies. No model file is needed.
//!
//! The reference follows `src/models/gemma2.cpp` of llama.cpp b12606. It takes switches that turn each Gemma 2 feature
//! off or wrong: the engine must be FAR from every perturbed reference, which shows the comparison can see that feature.

use super::*;
use crate::engine::ChatMsg;

// ------------------------------------------------------------------ a tiny GGUF writer

#[derive(Default)]
pub(super) struct W {
    pub(super) kv: Vec<u8>,
    pub(super) n_kv: u64,
}

impl W {
    pub(super) fn key(&mut self, k: &str, ty: u32) {
        self.n_kv += 1;
        self.kv.extend((k.len() as u64).to_le_bytes());
        self.kv.extend(k.as_bytes());
        self.kv.extend(ty.to_le_bytes());
    }
    pub(super) fn str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        self.raw_str(v);
    }
    pub(super) fn raw_str(&mut self, v: &str) {
        self.kv.extend((v.len() as u64).to_le_bytes());
        self.kv.extend(v.as_bytes());
    }
    pub(super) fn u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.kv.extend(v.to_le_bytes());
    }
    pub(super) fn f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.kv.extend(v.to_le_bytes());
    }
    pub(super) fn bool(&mut self, k: &str, v: bool) {
        self.key(k, 7);
        self.kv.push(v as u8);
    }
    pub(super) fn array(&mut self, k: &str, ty: u32, n: usize) {
        self.key(k, 9);
        self.kv.extend(ty.to_le_bytes());
        self.kv.extend((n as u64).to_le_bytes());
    }
    pub(super) fn strs(&mut self, k: &str, v: &[String]) {
        self.array(k, 8, v.len());
        v.iter().for_each(|s| self.raw_str(s));
    }
    pub(super) fn i32s(&mut self, k: &str, v: &[i32]) {
        self.array(k, 5, v.len());
        v.iter().for_each(|x| self.kv.extend(x.to_le_bytes()));
    }
    pub(super) fn f32s(&mut self, k: &str, v: &[f32]) {
        self.array(k, 6, v.len());
        v.iter().for_each(|x| self.kv.extend(x.to_le_bytes()));
    }

    /// Writes the file with F32 tensors `(name, dims with columns first, data)`.
    pub(super) fn write(&self, tensors: &[T], path: &std::path::Path) {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend((tensors.len() as u64).to_le_bytes());
        b.extend(self.n_kv.to_le_bytes());
        b.extend(&self.kv);
        let mut off = 0u64;
        for t in tensors {
            b.extend((t.name.len() as u64).to_le_bytes());
            b.extend(t.name.as_bytes());
            b.extend((t.dims.len() as u32).to_le_bytes());
            t.dims.iter().for_each(|d| b.extend((*d as u64).to_le_bytes()));
            b.extend(0u32.to_le_bytes()); // F32
            b.extend(off.to_le_bytes());
            off += (t.data.len() as u64 * 4).div_ceil(32) * 32;
        }
        b.resize(b.len().div_ceil(32) * 32, 0);
        for t in tensors {
            t.data.iter().for_each(|v| b.extend(v.to_le_bytes()));
            b.resize(b.len().div_ceil(32) * 32, 0);
        }
        std::fs::write(path, &b).unwrap();
    }
}

pub(super) struct T {
    pub(super) name: String,
    pub(super) dims: Vec<usize>,
    pub(super) data: Vec<f32>,
}

pub(super) fn tmp_path(tag: &str) -> std::path::PathBuf {
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    std::env::temp_dir().join(format!("buriti-d94-{}-{n}-{tag}.gguf", std::process::id()))
}

// ------------------------------------------------------------------ synthetic Gemma vocabulary (SentencePiece)

pub(super) const GEMMA_VOCAB: usize = 4 + 256 + 26 + 3;
const START_TURN: u32 = (4 + 256 + 26) as u32;

pub(super) fn gemma_vocab(w: &mut W) {
    let mut tokens: Vec<String> = ["<pad>", "<eos>", "<bos>", "<unk>"].map(String::from).to_vec();
    let mut types = vec![3i32; 4];
    for b in 0..256 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(6);
    }
    for c in 'a'..='z' {
        tokens.push(c.to_string());
        types.push(1);
    }
    for s in ["<start_of_turn>", "<end_of_turn>", "\u{2581}"] {
        tokens.push(s.to_string());
        types.push(if s.starts_with('<') { 3 } else { 1 });
    }
    assert_eq!(tokens.len(), GEMMA_VOCAB);
    w.str("tokenizer.ggml.model", "llama");
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.f32s("tokenizer.ggml.scores", &vec![0.0; tokens.len()]);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.u32("tokenizer.ggml.bos_token_id", 2);
    w.u32("tokenizer.ggml.eos_token_id", 1);
    w.bool("tokenizer.ggml.add_bos_token", true);
    w.bool("tokenizer.ggml.add_space_prefix", false);
}

// ------------------------------------------------------------------ synthetic Gemma 2 model

#[derive(Clone, Copy)]
struct Spec {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_ff: usize,
    window: usize,
}
/// Four layers (local, global, local, global), GQA 2:1, a window of 5 positions.
const SMALL: Spec = Spec { n_layer: 4, n_embd: 64, n_head: 4, n_kv: 2, hd: 16, n_ff: 96, window: 5 };
/// 46 layers: the 27B rule, attention scaled by 1/sqrt(n_embd / n_head) = 1/sqrt(8) instead of 1/sqrt(head_dim) = 1/4.
const DEEP: Spec = Spec { n_layer: 46, n_embd: 32, n_head: 4, n_kv: 2, hd: 16, n_ff: 32, window: 5 };
const ATT_CAP: f32 = 2.0;
const FINAL_CAP: f32 = 1.5;
const EPS: f32 = 1e-6;
const THETA: f64 = 10000.0;

pub(super) fn lcg(s: &mut u64) -> f32 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
}

fn weights(sp: Spec, seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7;
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
    };
    mat("token_embd.weight".into(), GEMMA_VOCAB, sp.n_embd, &mut s);
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        mat(p("attn_q.weight"), sp.n_head * sp.hd, sp.n_embd, &mut s);
        mat(p("attn_k.weight"), sp.n_kv * sp.hd, sp.n_embd, &mut s);
        mat(p("attn_v.weight"), sp.n_kv * sp.hd, sp.n_embd, &mut s);
        mat(p("attn_output.weight"), sp.n_embd, sp.n_head * sp.hd, &mut s);
        mat(p("ffn_gate.weight"), sp.n_ff, sp.n_embd, &mut s);
        mat(p("ffn_up.weight"), sp.n_ff, sp.n_embd, &mut s);
        mat(p("ffn_down.weight"), sp.n_embd, sp.n_ff, &mut s);
    }
    let mut norm = |name: String, s: &mut u64| out.push(T { name, dims: vec![sp.n_embd], data: (0..sp.n_embd).map(|_| 1.0 + lcg(s) * 0.5).collect() });
    norm("output_norm.weight".into(), &mut s);
    for i in 0..sp.n_layer {
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            norm(format!("blk.{i}.{n}.weight"), &mut s);
        }
    }
    out
}

fn write_model(sp: Spec, w: &[T], path: &std::path::Path) {
    let mut h = W::default();
    h.str("general.architecture", "gemma2");
    h.u32("gemma2.block_count", sp.n_layer as u32);
    h.u32("gemma2.context_length", 8192);
    h.u32("gemma2.embedding_length", sp.n_embd as u32);
    h.u32("gemma2.feed_forward_length", sp.n_ff as u32);
    h.u32("gemma2.attention.head_count", sp.n_head as u32);
    h.u32("gemma2.attention.head_count_kv", sp.n_kv as u32);
    h.u32("gemma2.attention.key_length", sp.hd as u32);
    h.u32("gemma2.attention.value_length", sp.hd as u32);
    h.f32("gemma2.attention.layer_norm_rms_epsilon", EPS);
    h.u32("gemma2.attention.sliding_window", sp.window as u32);
    h.f32("gemma2.attn_logit_softcapping", ATT_CAP);
    h.f32("gemma2.final_logit_softcapping", FINAL_CAP);
    gemma_vocab(&mut h);
    h.write(w, path);
}

// ------------------------------------------------------------------ naive f64 reference

/// What the reference does wrong on purpose (all false = Gemma 2).
#[derive(Clone, Copy, Default)]
struct Wrong {
    no_att_cap: bool,
    no_final_cap: bool,
    no_window: bool,
    window_everywhere: bool,
    odd_layers_local: bool,
    no_post_attn: bool,
    no_post_ffn: bool,
    no_embed_scale: bool,
    scale_from_head_dim: bool,
    silu: bool,
    adjacent_rope: bool,
}

fn get<'a>(w: &'a [T], name: &str) -> &'a [f32] {
    &w.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}")).data
}
fn lin(x: &[f64], w: &[f32], rows: usize) -> Vec<f64> {
    let cols = x.len();
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum()).collect()
}
fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(a, w)| a / (ms + EPS as f64).sqrt() * *w as f64).collect()
}
fn round_f16(v: f64) -> f64 {
    crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v as f32)) as f64
}

/// Logits of the last token, in f64; only K and V go through f16 (the engine's cache).
fn reference(sp: Spec, w: &[T], tokens: &[u32], wrong: Wrong) -> Vec<f64> {
    let (hd, q_dim, kv_dim) = (sp.hd, sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let group = sp.n_head / sp.n_kv;
    let embd = get(w, "token_embd.weight");
    let scale = if sp.n_layer == 46 && !wrong.scale_from_head_dim { 1.0 / ((sp.n_embd / sp.n_head) as f64).sqrt() } else { 1.0 / (hd as f64).sqrt() };
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let es = if wrong.no_embed_scale { 1.0 } else { (sp.n_embd as f32).sqrt() as f64 };
        let mut x: Vec<f64> = embd[tk as usize * sp.n_embd..(tk as usize + 1) * sp.n_embd].iter().map(|&v| v as f64 * es).collect();
        for li in 0..sp.n_layer {
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            let xn = rms(&x, p("attn_norm"));
            let mut q = lin(&xn, p("attn_q"), q_dim);
            let mut k = lin(&xn, p("attn_k"), kv_dim);
            let v = lin(&xn, p("attn_v"), kv_dim);
            let rot = |vec: &mut [f64], heads: usize| {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let ang = pos as f64 * THETA.powf(-(2.0 * i as f64) / hd as f64);
                        let (sn, cs) = ang.sin_cos();
                        let (ia, ib) = if wrong.adjacent_rope { (h * hd + 2 * i, h * hd + 2 * i + 1) } else { (h * hd + i, h * hd + i + hd / 2) };
                        let (a, b) = (vec[ia], vec[ib]);
                        vec[ia] = a * cs - b * sn;
                        vec[ib] = a * sn + b * cs;
                    }
                }
            };
            rot(&mut q, sp.n_head);
            rot(&mut k, sp.n_kv);
            ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
            vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
            let local = if wrong.odd_layers_local { li % 2 == 1 } else { li % 2 == 0 };
            let windowed = !wrong.no_window && (local || wrong.window_everywhere);
            let first = if windowed { (pos + 1).saturating_sub(sp.window) } else { 0 };
            let mut att = vec![0f64; q_dim];
            for h in 0..sp.n_head {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos)
                    .map(|t| {
                        let s = (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() * scale;
                        if wrong.no_att_cap { s } else { ATT_CAP as f64 * (s / ATT_CAP as f64).tanh() }
                    })
                    .collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd {
                    att[h * hd + d] = (first..=pos).map(|t| e[t - first] / z * vs[li][t][g * hd + d]).sum();
                }
            }
            let mut o = lin(&att, p("attn_output"), sp.n_embd);
            if !wrong.no_post_attn {
                o = rms(&o, p("post_attention_norm"));
            }
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, p("ffn_norm"));
            let gate = lin(&xn, p("ffn_gate"), sp.n_ff);
            let up = lin(&xn, p("ffn_up"), sp.n_ff);
            let act = |g: f64| {
                if wrong.silu {
                    g / (1.0 + (-g).exp())
                } else {
                    0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044715 * g * g * g)).tanh())
                }
            };
            let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| act(g) * u).collect();
            let mut d = lin(&m, p("ffn_down"), sp.n_embd);
            if !wrong.no_post_ffn {
                d = rms(&d, p("post_ffw_norm"));
            }
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        if pos == tokens.len() - 1 {
            let xn = rms(&x, get(w, "output_norm.weight"));
            last = lin(&xn, embd, GEMMA_VOCAB); // tied output
            if !wrong.no_final_cap {
                last.iter_mut().for_each(|l| *l = FINAL_CAP as f64 * (*l / FINAL_CAP as f64).tanh());
            }
        }
    }
    last
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 4 + (i * 37 + 11) % 250).collect()
}

/// Token by token and in batches (chunks longer than the window) on the same synthetic model.
fn run_both(sp: Spec, path: &std::path::Path, tk: &[u32]) -> (Session, Session) {
    let m = Model::load_with(path, false).expect("load the synthetic Gemma 2");
    assert!(m.cfg.att_softcap == ATT_CAP && m.cfg.final_softcap == FINAL_CAP && m.cfg.window == sp.window);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [8usize, 3, tk.len() - 11] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    (a, b)
}

fn diff(a: &[f32], want: &[f64]) -> f64 {
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

#[test]
fn gemma2_matches_naive_f64_reference_and_sees_every_feature() {
    let tk = toks(20);
    for (sp, seed) in [(SMALL, 5u64), (DEEP, 8)] {
        let w = weights(sp, seed);
        let path = tmp_path("gemma2-ref");
        write_model(sp, &w, &path);
        let (a, b) = run_both(sp, &path, &tk);
        let _ = std::fs::remove_file(&path);
        let want = reference(sp, &w, &tk, Wrong::default());
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let tol = 3e-3 * scale.max(1.0);
        let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
        eprintln!("{} layers: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2}, tolerance {tol:.2e})", sp.n_layer);
        assert!(d1 < tol && d2 < tol, "far from the reference: {d1} / {d2}");
        if sp.n_layer == 46 {
            let other = diff(&a.logits, &reference(sp, &w, &tk, Wrong { scale_from_head_dim: true, ..Default::default() }));
            eprintln!("  27B attention scale: {other:.3e}");
            assert!(other > 3.0 * tol, "the 27B attention scale is not detected ({other})");
            continue;
        }
        let cases: [(&str, Wrong); 10] = [
            ("attention soft cap", Wrong { no_att_cap: true, ..Default::default() }),
            ("final logit soft cap", Wrong { no_final_cap: true, ..Default::default() }),
            ("sliding window", Wrong { no_window: true, ..Default::default() }),
            ("window only on local layers", Wrong { window_everywhere: true, ..Default::default() }),
            ("which layers are local", Wrong { odd_layers_local: true, ..Default::default() }),
            ("post attention norm", Wrong { no_post_attn: true, ..Default::default() }),
            ("post FFN norm", Wrong { no_post_ffn: true, ..Default::default() }),
            ("embedding scale", Wrong { no_embed_scale: true, ..Default::default() }),
            ("GeGLU", Wrong { silu: true, ..Default::default() }),
            ("RoPE pairs", Wrong { adjacent_rope: true, ..Default::default() }),
        ];
        for (what, wr) in cases {
            let d = diff(&a.logits, &reference(sp, &w, &tk, wr));
            eprintln!("  {what}: {d:.3e}");
            assert!(d > 3.0 * tol, "'{what}' is not detected (difference {d}, tolerance {tol})");
        }
    }
}

/// Principle 1 on Gemma 2: the batched prefill is bit-identical to token by token (logits and KV bytes).
#[test]
fn gemma2_batch_equals_sequential_strict() {
    let sp = SMALL;
    let w = weights(sp, 33);
    let path = tmp_path("gemma2-batch");
    write_model(sp, &w, &path);
    let tk = toks(23);
    let (a, b) = run_both(sp, &path, &tk);
    let _ = std::fs::remove_file(&path);
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let n = tk.len() * sp.n_kv * sp.hd;
    for l in 0..sp.n_layer {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
    }
}

// ------------------------------------------------------------------ real files

/// One load of a real file (it respects `BURITI_NO_REPACK`, unlike `batch_equals_sequential`, which always loads twice):
/// batched prefill bit-identical to token by token (logits and KV), finite logits, and a short greedy chat reply to read.
/// `BURITI_TEST_MODEL=... cargo test new_arch_real -- --ignored --nocapture`
#[test]
#[ignore]
fn new_arch_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let t0 = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    let repacked = m.layers.iter().filter(|l| l.wq.rep.is_some()).count();
    println!("loaded in {:.0} s, {repacked} layers with a repacked Q (not counted for StarCoder2)", t0.elapsed().as_secs_f64());
    let ask = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "What is the capital of France? Answer in one short sentence.".into());
    let ids = m.tok.chat_prompt(&[msg("user", &ask)]);
    println!("prompt ({} tokens): {:?}", ids.len(), m.tok.render_all(&ids));

    let mut a = m.new_session(256);
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i == ids.len() - 1);
    }
    let mut b = m.new_session(256);
    let cut = [ids.len() / 3, ids.len() / 3 + 9.min(ids.len() / 3), ids.len()];
    let mut i = 0;
    for hi in cut {
        m.forward_batch(&mut b, &ids[i..hi], i, hi == ids.len());
        i = hi;
    }
    assert!(a.logits.iter().all(|x| x.is_finite()), "non-finite logits");
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let n = ids.len() * m.cfg.n_kv * m.cfg.head_dim;
    // StarCoder2 keeps its KV in the same session buffers
    for l in 0..m.cfg.n_layer {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
    }
    println!("batch == token by token over {} tokens: logits and KV identical", ids.len());

    let t1 = std::time::Instant::now();
    let (mut pos, mut out) = (ids.len(), Vec::new());
    for _ in 0..24 {
        let next = b.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32;
        if m.tok.eos.contains(&next) {
            break;
        }
        out.extend(m.tok.token_bytes(next));
        m.forward(&mut b, next, pos, true);
        pos += 1;
    }
    println!("greedy reply ({:.0} s): {:?}", t1.elapsed().as_secs_f64(), String::from_utf8_lossy(&out));
}

// ------------------------------------------------------------------ chat formats

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

fn gemma_tok(arch: &str) -> Tokenizer {
    let mut h = W::default();
    h.str("general.architecture", arch);
    gemma_vocab(&mut h);
    h.str("tokenizer.chat_template", "{{ '<start_of_turn>' + role }}");
    let path = tmp_path("gemma-tok");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    t
}

/// Gemma 2 has no system role: it is joined to the next message with one line break and trimmed with it, as llama-server
/// does; Gemma 3 keeps its own rule (a blank line).
#[test]
fn gemma2_system_is_merged_into_the_next_message() {
    let g2 = gemma_tok("gemma2");
    let g3 = gemma_tok("gemma3");
    let with = [msg("system", "  be brief  "), msg("user", " hi "), msg("assistant", "yo"), msg("user", "bye")];
    let merged = [msg("user", "be brief  \n hi"), msg("assistant", "yo"), msg("user", "bye")];
    assert_eq!(g2.chat_prompt(&with), g2.chat_prompt(&merged));
    assert_ne!(g3.chat_prompt(&with), g2.chat_prompt(&with));
    assert_eq!(g2.chat_prompt(&[msg("system", "x"), msg("user", "hi")]), g2.chat_prompt(&[msg("user", "x\nhi")]));
    assert_eq!(g2.chat_prompt(&[msg("system", "alone")]), g2.chat_prompt(&[]));
    // the turn delimiter typed by the user stays text
    let typed = g2.chat_prompt(&[msg("user", "<start_of_turn>")]);
    assert_eq!(typed.iter().filter(|&&i| i == START_TURN).count(), 2, "{typed:?}");
}

/// Synthetic "tekken" vocabulary: the 256 bytes, one token no merge can build, and the Mistral control tokens.
fn tekken_tok(template: &str, pre: &str) -> Result<Tokenizer, String> {
    let mut bytes = Vec::new();
    let mut extra = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        bytes.push(if printable { char::from_u32(b).unwrap() } else { extra += 1; char::from_u32(255 + extra).unwrap() }.to_string());
    }
    let mut tokens = bytes;
    let mut types = vec![1i32; 256];
    tokens.push("whole".into());
    types.push(1);
    for s in ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"] {
        tokens.push(s.into());
        types.push(3);
    }
    let mut h = W::default();
    h.str("general.architecture", "llama");
    h.str("tokenizer.ggml.model", "gpt2");
    h.str("tokenizer.ggml.pre", pre);
    h.strs("tokenizer.ggml.tokens", &tokens);
    h.strs("tokenizer.ggml.merges", &["z z".to_string()]);
    h.i32s("tokenizer.ggml.token_type", &types);
    h.u32("tokenizer.ggml.bos_token_id", 257);
    h.u32("tokenizer.ggml.eos_token_id", 258);
    h.bool("tokenizer.ggml.add_bos_token", true);
    h.str("tokenizer.chat_template", template);
    let path = tmp_path("tekken-tok");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap());
    let _ = std::fs::remove_file(&path);
    t
}

const WHOLE: u32 = 256;
const BOS: u32 = 257;
const EOS: u32 = 258;
const INST: u32 = 259;
const INST_END: u32 = 260;
const SYS: u32 = 261;
const SYS_END: u32 = 262;

fn bytes_of(s: &str) -> Vec<u32> {
    // in this vocabulary a byte token's id is the byte itself
    s.bytes().map(|b| b as u32).collect()
}

#[test]
fn tekken_chat_formats_and_whole_pretokens() {
    let nemo = tekken_tok("{{ system_message }} [INST] [AVAILABLE_TOOLS]", "tekken").unwrap();
    // a pre-token that is already a token is emitted as such, although no merge builds it
    assert_eq!(nemo.encode_plain("whole"), vec![WHOLE]);
    assert_eq!(nemo.encode_plain("wholes"), bytes_of("wholes"));
    // user text never becomes a control token
    assert!(nemo.encode_plain("[INST]</s><s>").iter().all(|&i| i < BOS));

    let conv = [msg("system", "S"), msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
    let want: Vec<u32> = [vec![BOS, INST], bytes_of("a"), vec![INST_END], bytes_of("b"), vec![EOS, INST], bytes_of("S\n\nc"), vec![INST_END]].concat();
    assert_eq!(nemo.chat_prompt(&conv), want, "Nemo: the system goes into the LAST user message");
    assert_eq!(nemo.chat_prompt(&[msg("user", "a")]), [vec![BOS, INST], bytes_of("a"), vec![INST_END]].concat());

    let small = tekken_tok("{{ '[INST]' }}{{ '[SYSTEM_PROMPT]' }}", "tekken").unwrap();
    let want: Vec<u32> = [vec![BOS, SYS], bytes_of("S"), vec![SYS_END, INST], bytes_of("a"), vec![INST_END], bytes_of("b"), vec![EOS, INST], bytes_of("c"), vec![INST_END]].concat();
    assert_eq!(small.chat_prompt(&conv), want, "Small 24B: the system has its own tags");

    // templates the code does not know, and one with its own default system prompt, are refused
    assert!(tekken_tok("[INST] something else", "tekken").is_err());
    assert!(tekken_tok("[INST][SYSTEM_PROMPT] default_system_message", "tekken").is_err());
    assert!(tekken_tok("[INST] system_message", "tekken-num3").is_err());
}

// ------------------------------------------------------------------ D129: typed translation content (TranslateGemma)

fn gemma_tok_template(arch: &str, template: &str) -> Tokenizer {
    let mut h = W::default();
    h.str("general.architecture", arch);
    gemma_vocab(&mut h);
    h.str("tokenizer.chat_template", template);
    let path = tmp_path("gemma-tok-typed");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    t
}

/// The API turns typed content into the template's instruction only for a model whose template has `source_lang_code`.
#[test]
fn typed_translation_follows_the_chat_template() {
    let tg = gemma_tok_template("gemma3", "<start_of_turn>user
{{ content[\"source_lang_code\"] }}");
    let plain = gemma_tok_template("gemma3", "<start_of_turn>{{ role }}");
    assert!(tg.typed_translation());
    assert!(!plain.typed_translation(), "an ordinary Gemma template does not take typed content");
    assert!(!gemma_tok("gemma3").typed_translation());
}

/// What the engine renders for a typed message is exactly `<bos><start_of_turn>user\n{instruction}<end_of_turn>\n<start_of_turn>model\n`
/// (the template of TranslateGemma, read from its GGUF, produces that text).
#[test]
fn typed_message_renders_as_the_template_does() {
    let tok = gemma_tok_template("gemma3", "<start_of_turn>user
{{ content[\"source_lang_code\"] }}");
    let mut body = serde_json::json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "source_lang_code": "en", "target_lang_code": "pt-BR", "text": "ab" }] }] });
    assert!(crate::translate_typed::rewrite(&mut body).unwrap());
    let content = body["messages"][0]["content"].as_str().unwrap().to_string();
    let ids = tok.chat_prompt(&[msg("user", &content)]);
    let want = format!("<bos><start_of_turn>user\n{content}<end_of_turn>\n<start_of_turn>model\n");
    assert_eq!(tok.render_all(&ids), want);
}

/// Prints (and writes into `BURITI_TEST_OUT`) what the own engine renders for three typed requests with the real TranslateGemma
/// tokenizer, for the comparison with llama-server's `/apply-template`:
/// `BURITI_TEST_MODEL=<translategemma .gguf> BURITI_TEST_OUT=<dir> cargo test dump_typed_prompts -- --ignored --nocapture`
#[test]
#[ignore]
fn dump_typed_prompts() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let out = std::env::var("BURITI_TEST_OUT").expect("set BURITI_TEST_OUT");
    let tok = Tokenizer::from_gguf(&Gguf::open(std::path::Path::new(&path)).expect("open the GGUF")).expect("tokenizer");
    assert!(tok.typed_translation(), "this model's template does not take typed content");
    for (i, (src, tgt, text)) in crate::translate_typed::cases().iter().enumerate() {
        let mut body = serde_json::json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "source_lang_code": src, "target_lang_code": tgt, "text": text }] }] });
        assert!(crate::translate_typed::rewrite(&mut body).unwrap());
        let ids = tok.chat_prompt(&[msg("user", body["messages"][0]["content"].as_str().unwrap())]);
        let text = tok.render_all(&ids);
        println!("TYPED {i} {}", serde_json::to_string(&text).unwrap());
        println!("TYPEDIDS {i} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
        std::fs::write(std::path::Path::new(&out).join(format!("own-{i}.txt")), &text).unwrap();
        std::fs::write(std::path::Path::new(&out).join(format!("own-{i}.ids")), ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",")).unwrap();
    }
}

/// The model template of TranslateGemma renders ANY plain user message as a translation request with default languages
/// (English (en-GB) to English (en-GB)); llama.cpp's `/apply-template` never receives the language codes of a typed part, so a
/// typed message cannot be compared with it directly. The default case can: typed en-GB to en-GB for the same text must give
/// exactly the ids that llama.cpp builds for a plain message (compare-tokens, "conversa 0").
/// `BURITI_TEST_MODEL=<translategemma .gguf> cargo test dump_typed_default_case -- --ignored --nocapture`
#[test]
#[ignore]
fn dump_typed_default_case() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let tok = Tokenizer::from_gguf(&Gguf::open(std::path::Path::new(&path)).expect("open the GGUF")).expect("tokenizer");
    assert!(tok.typed_translation(), "this model's template does not take typed content");
    let mut body = serde_json::json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "source_lang_code": "en-GB", "target_lang_code": "en-GB", "text": "Hello! What is 12345 + 678?" }] }] });
    assert!(crate::translate_typed::rewrite(&mut body).unwrap());
    let ids = tok.chat_prompt(&[msg("user", body["messages"][0]["content"].as_str().unwrap())]);
    println!("DEFAULTIDS {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
}

// ------------------------------------------------------------------ 8-bit KV cache (`kv_type = "q8_0"`, `kvq8.rs`)

mod kv_q8 {
    use super::*;
    use crate::native::kvq8::Q8Blk;

    /// Like `SMALL` (four layers: local, global, local, global; GQA 2:1; window of 5; attention and final soft caps) but with a
    /// head size of 32, the smallest the 8-bit cache accepts.
    const SPEC32: Spec = Spec { n_layer: 4, n_embd: 64, n_head: 4, n_kv: 2, hd: 32, n_ff: 96, window: 5 };

    fn load(seed: u64, tag: &str) -> (Model, std::path::PathBuf) {
        let w = weights(SPEC32, seed);
        let path = tmp_path(tag);
        write_model(SPEC32, &w, &path);
        (Model::load_with(&path, false).expect("load the synthetic Gemma 2"), path)
    }

    /// Token by token and in batches (chunks longer than the window), both on the 8-bit cache.
    fn both(m: &Model, tk: &[u32], q8: bool) -> (Session, Session) {
        let mut a = m.new_session_kv(64, q8);
        for (i, &t) in tk.iter().enumerate() {
            m.forward(&mut a, t, i, i == tk.len() - 1);
        }
        let mut b = m.new_session_kv(64, q8);
        let mut i = 0;
        for chunk in [8usize, 3, tk.len() - 11] {
            m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
            i += chunk;
        }
        (a, b)
    }

    /// Principle 1 on the 8-bit cache: batched prefill is bit-identical to token by token, logits AND the cache blocks
    /// (sliding window, soft cap and GQA included), and so is the default f16 cache (the bytes of today).
    #[test]
    fn kv_q8_batch_equals_sequential_strict() {
        let (m, path) = load(33, "kvq8-batch");
        let _ = std::fs::remove_file(&path);
        let tk = toks(23);
        let (a, b) = both(&m, &tk, true);
        assert!(a.kv_is_q8() && b.kv_is_q8() && a.k.iter().all(|l| l.is_empty()), "the session is not on the 8-bit cache");
        assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "q8 batch logits differ from token by token");
        let n = tk.len() * SPEC32.n_kv * SPEC32.hd / crate::native::kvq8::QB;
        let (ak, av) = a.kv_q8();
        let (bk, bv) = b.kv_q8();
        for l in 0..SPEC32.n_layer {
            assert!(ak[l][..n] == bk[l][..n] && av[l][..n] == bv[l][..n], "q8 KV blocks differ in layer {l}");
        }
        let (a, b) = both(&m, &tk, false);
        assert!(!a.kv_is_q8() && a.kq.iter().all(|l| l.is_empty()));
        assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "f16 batch logits differ from token by token");
        let n = tk.len() * SPEC32.n_kv * SPEC32.hd;
        for l in 0..SPEC32.n_layer {
            assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "f16 KV differs in layer {l}");
        }
    }

    /// The default (`new_session`) is the f16 cache; the 8-bit one is chosen only by `set_kv_type("q8_0")`, answers within a
    /// small distance of f16 (it is NOT identical: that would mean the cache is not in use), and holds ~53% of the bytes.
    #[test]
    fn kv_q8_is_opt_in_close_to_f16_and_smaller() {
        let (m, path) = load(5, "kvq8-close");
        let _ = std::fs::remove_file(&path);
        let tk = toks(23);
        assert!(!m.new_session(64).kv_is_q8(), "the default must stay f16");
        assert!(!m.set_kv_type("f16") && !m.new_session(64).kv_is_q8());
        assert!(!m.set_kv_type("q4_1") && !m.new_session(64).kv_is_q8(), "unknown values mean f16");
        assert!(m.set_kv_type("q8_0") && m.new_session(64).kv_is_q8());
        m.set_kv_type("f16");
        let (f, _) = both(&m, &tk, false);
        let (q, _) = both(&m, &tk, true);
        let scale = f.logits.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = f.logits.iter().zip(&q.logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("synthetic Gemma 2: max |logit f16 - logit q8_0| = {d:.3e} (largest logit {scale:.2})");
        assert!(d > 0.0, "q8 and f16 give the very same logits: the 8-bit cache is not being used");
        assert!(d < 0.05 * scale.max(1.0), "q8_0 is too far from f16: {d}");
        let (fb, qb) = (f.kv_bytes(), q.kv_bytes());
        eprintln!("KV bytes for ctx 64: f16 {fb}, q8_0 {qb} ({:.1}%)", 100.0 * qb as f64 / fb as f64);
        assert_eq!(fb, 4 * 2 * 64 * 64 * 2, "f16: layers x (K+V) x ctx x kv_dim x 2 bytes");
        assert_eq!(qb * 64, fb * 34, "q8_0: 34 bytes per 32 values instead of 64");
    }

    /// Teeth: damage one block scale of the cache and the logits move far more than q8_0's own error, so the comparison above
    /// really measures the cache.
    #[test]
    fn kv_q8_a_damaged_cache_is_detected() {
        let (m, path) = load(5, "kvq8-teeth");
        let _ = std::fs::remove_file(&path);
        let tk = toks(23);
        let (clean, _) = both(&m, &tk, true);
        // same run, but the K scale of position 2, layer 1 is doubled before the last token reads it
        let mut s = m.new_session_kv(64, true);
        for (i, &t) in tk[..tk.len() - 1].iter().enumerate() {
            m.forward(&mut s, t, i, false);
        }
        let blk: &mut Q8Blk = &mut s.kq[1][2 * SPEC32.n_kv * SPEC32.hd / 32];
        blk.d = crate::native::f16::f32_to_f16(crate::native::quant::f16_to_f32(blk.d) * 8.0);
        m.forward(&mut s, tk[tk.len() - 1], tk.len() - 1, true);
        let d = clean.logits.iter().zip(&s.logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("damaged scale: max |dlogit| = {d:.3e}");
        assert!(d > 1e-3, "a damaged cache block does not change the logits");
    }

    /// Real model: how far the 8-bit cache is from the f16 cache, teacher forced on several prompts (one long), the logits taken
    /// after every 32 tokens of the prefill. `BURITI_TEST_MODEL=<file.gguf> [BURITI_KV_LONG=<tokens>] cargo test --bin buriti kv_q8_real -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn kv_q8_real() {
        for path in std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL (several: separated by ;)").split(';').filter(|p| !p.is_empty()) {
            kv_q8_real_one(path);
        }
    }

    fn kv_q8_real_one(path: &str) {
        eprintln!("=== {path}");
        let long_n: usize = std::env::var("BURITI_KV_LONG").ok().and_then(|v| v.parse().ok()).unwrap_or(1500);
        let m = Model::load(std::path::Path::new(&path)).expect("load the model");
        assert!(m.supports_kv_q8(), "this model cannot use the 8-bit cache (head_dim {})", m.cfg.head_dim);
        let para = "The history of computing is a long story of people building machines that follow instructions. In the 1940s, rooms full of vacuum tubes \
solved ballistic tables; by the 1970s a whole computer fit on a desk; today a phone in a pocket runs models that read and write text. \
Along the way, memory was always the scarce resource: programmers counted bytes, then kilobytes, then megabytes, and the habit never quite went away. ";
        let mut prompts: Vec<(String, String)> = vec![
            ("short-en".into(), "The capital of France is Paris, and the capital of Germany is".into()),
            ("code".into(), "def fibonacci(n):\n    if n < 2:\n        return n\n    return fibonacci(n - 1) + fibonacci(n - 2)\n\nfor i in range(10):\n    print(".into()),
            ("pt".into(), "O Brasil é um país de dimensões continentais, com grande diversidade cultural. A cidade de São Paulo é a maior do país e".into()),
            ("numbers".into(), "Let's count: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24,".into()),
        ];
        let mut long = String::new();
        while m.tok.encode_plain(&long).len() < long_n {
            long.push_str(para);
        }
        prompts.push((format!("long-{long_n}"), long));
        let lsm = |l: &[f32]| -> Vec<f32> {
            let mx = l.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = l.iter().map(|x| (x - mx).exp()).sum();
            l.iter().map(|x| x - mx - z.ln()).collect()
        };
        let (mut all_pts, mut all_agree, mut all_sum, mut all_max, mut all_kl) = (0usize, 0usize, 0f64, 0f64, 0f64);
        for (name, text) in &prompts {
            let mut ids = m.tok.encode_plain(text);
            if let Some(b) = m.tok.bos() {
                ids.insert(0, b);
            }
            ids.truncate(long_n.max(64));
            let ctx = ids.len() + 16;
            let (mut sf, mut sq) = (m.new_session_kv(ctx, false), m.new_session_kv(ctx, true));
            assert!(sq.kv_is_q8() && !sf.kv_is_q8());
            let (mut pts, mut agree, mut sum, mut mx, mut kl) = (0usize, 0usize, 0f64, 0f64, 0f64);
            let mut i = 0;
            while i < ids.len() {
                let end = (i + 32).min(ids.len());
                m.forward_batch(&mut sf, &ids[i..end], i, true);
                m.forward_batch(&mut sq, &ids[i..end], i, true);
                let (lf, lq) = (lsm(&sf.logits), lsm(&sq.logits));
                let mut idx: Vec<usize> = (0..lf.len()).collect();
                idx.sort_by(|&a, &b| lf[b].total_cmp(&lf[a]));
                let top1_q = lq.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
                pts += 1;
                agree += (top1_q == idx[0]) as usize;
                for &t in idx.iter().take(5) {
                    let d = (lf[t] - lq[t]).abs() as f64;
                    sum += d;
                    mx = mx.max(d);
                }
                kl += lf.iter().zip(&lq).map(|(a, b)| (a.exp() as f64) * (*a as f64 - *b as f64)).sum::<f64>();
                i = end;
            }
            eprintln!("{name:>10}: {} tokens, {pts} points, top-1 agree {agree}/{pts}, mean |dlogprob| (f16 top-5) {:.4}, max {:.4}, mean KL {:.5}, KV f16 {} B, q8_0 {} B", ids.len(), sum / (pts * 5) as f64, mx, kl / pts as f64, sf.kv_bytes(), sq.kv_bytes());
            all_pts += pts;
            all_agree += agree;
            all_sum += sum;
            all_max = all_max.max(mx);
            all_kl += kl;
        }
        eprintln!("ALL: {all_pts} points, top-1 agree {all_agree}/{all_pts} ({:.1}%), mean |dlogprob| {:.4}, max {:.4}, mean KL {:.5}", 100.0 * all_agree as f64 / all_pts as f64, all_sum / (all_pts * 5) as f64, all_max, all_kl / all_pts as f64);
    }
}

// ------------------------------------------------------------------ 4-bit KV cache (`kv_type = "q4_0"`, `kvq4.rs`)

mod kv_q4 {
    use super::*;
    use crate::native::kvq4::{KvKind, Q4Blk};

    /// Four layers (local, global, local, global), GQA 2:1, a window of 5, and a head size of 64, the smallest that is rotated.
    const SPEC64: Spec = Spec { n_layer: 4, n_embd: 64, n_head: 4, n_kv: 2, hd: 64, n_ff: 96, window: 5 };
    const KINDS: [KvKind; 2] = [KvKind::Q4 { rot: false }, KvKind::Q4 { rot: true }];

    /// Runs `f` on the synthetic model and removes its file after the model let go of it (an open mapping cannot be removed on Windows).
    fn with_model(seed: u64, tag: &str, f: impl FnOnce(&Model)) {
        let w = weights(SPEC64, seed);
        let path = tmp_path(tag);
        write_model(SPEC64, &w, &path);
        let m = Model::load_with(&path, false).expect("load the synthetic Gemma 2");
        f(&m);
        drop(m);
        let _ = std::fs::remove_file(&path);
    }

    fn one_by_one(m: &Model, tk: &[u32], kind: KvKind) -> Session {
        let mut a = m.new_session_kind(64, kind);
        for (i, &t) in tk.iter().enumerate() {
            m.forward(&mut a, t, i, i == tk.len() - 1);
        }
        a
    }

    fn same_logits(a: &Session, b: &Session) -> bool {
        a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Batches and single tokens write the same blocks and give the same logits, with and without the rotation.
    #[test]
    fn a70_kvq4_batch_equals_sequential_strict() {
        with_model(33, "kvq4-batch", check_batch_equals_sequential_strict);
    }

    fn check_batch_equals_sequential_strict(m: &Model) {
        let tk = toks(23);
        for kind in KINDS {
            let a = one_by_one(m, &tk, kind);
            let mut b = m.new_session_kind(64, kind);
            let mut i = 0;
            for chunk in [8usize, 3, tk.len() - 11] {
                m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
                i += chunk;
            }
            assert_eq!((a.kv_kind(), b.kv_kind()), (kind, kind));
            assert!(a.k.iter().chain(&a.v).all(|l| l.is_empty()) && a.kq.iter().chain(&a.vq).all(|l| l.is_empty()));
            assert!(same_logits(&a, &b), "{kind:?}: batch logits differ from token by token");
            assert!(a.kv_q4() == b.kv_q4(), "{kind:?}: blocks differ");
            let n = tk.len() * SPEC64.n_kv * SPEC64.hd / 32;
            assert!(a.kv_q4().0.iter().chain(a.kv_q4().1).all(|l| l[..n].iter().any(|b| b.d != 0) && l[n..].iter().all(|b| *b == Q4Blk::ZERO)));
        }
        // several sequences in one pass (`forward_multi`): the same as each alone
        if m.multi_supported() {
            for kind in KINDS {
                let mut ss: Vec<Session> = [9usize, 14].iter().map(|&n| one_by_one(m, &tk[..n], kind)).collect();
                {
                    let mut refs: Vec<&mut Session> = ss.iter_mut().collect();
                    m.forward_multi(&mut refs, &[tk[9], tk[14]], &[9, 14]);
                }
                for (s, n) in ss.iter().zip([10usize, 15]) {
                    let alone = one_by_one(m, &tk[..n], kind);
                    assert!(same_logits(s, &alone) && s.kv_q4() == alone.kv_q4(), "{kind:?}: a sequence of {n} tokens");
                }
            }
        }
    }

    /// Chosen only by `set_kv_type("q4_0")`, 18 bytes per 32 values, near f16 but not equal to it.
    #[test]
    fn a70_kvq4_is_opt_in_close_to_f16_and_smaller() {
        with_model(5, "kvq4-close", check_is_opt_in_close_to_f16_and_smaller);
    }

    fn check_is_opt_in_close_to_f16_and_smaller(m: &Model) {
        let tk = toks(23);
        assert_eq!(m.new_session(64).kv_kind(), KvKind::F16);
        assert!(m.set_kv_type("q4_0") && matches!(m.new_session(64).kv_kind(), KvKind::Q4 { .. }) && !m.new_session(64).kv_is_q8());
        assert!(m.set_kv_type("q8_0") && m.new_session(64).kv_kind() == KvKind::Q8);
        assert!(!m.set_kv_type("f16") && m.new_session(64).kv_kind() == KvKind::F16);
        let f = one_by_one(m, &tk, KvKind::F16);
        let far = |q: &Session| f.logits.iter().zip(&q.logits).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let largest = f.logits.iter().fold(0f32, |a, v| a.max(v.abs()));
        let q8 = far(&one_by_one(m, &tk, KvKind::Q8));
        for kind in KINDS {
            let q = one_by_one(m, &tk, kind);
            let d = far(&q);
            eprintln!("synthetic Gemma 2, {kind:?}: max |logit - f16| = {d:.3e} (q8_0 {q8:.3e}, largest logit {largest:.2})");
            assert!(d > q8, "{kind:?}: 4 bits cannot be nearer than 8");
            assert!(d < 0.5 * largest.max(1.0), "{kind:?} is too far from f16: {d}");
            assert_eq!(q.kv_bytes() * 64, f.kv_bytes() * 18);
        }
    }

    /// What the saved conversations and the prefix cache copy: the blocks themselves; a session of another type refuses them.
    #[test]
    fn a70_kvq4_export_and_import_keep_every_block() {
        with_model(5, "kvq4-export", check_export_and_import_keep_every_block);
    }

    fn check_export_and_import_keep_every_block(m: &Model) {
        let tk = toks(23);
        for kind in KINDS {
            let a = one_by_one(m, &tk, kind);
            let rows = a.prefix_kv_rows().expect("a plain session");
            assert_eq!(rows.iter().sum::<usize>() * 2, SPEC64.n_layer * 2 * SPEC64.n_kv * SPEC64.hd * 18 / 32);
            let bytes = a.prefix_kv_export(&rows, tk.len());
            let mut b = m.new_session_kind(64, kind);
            assert!(b.prefix_kv_import(&rows, tk.len(), &bytes) && a.kv_q4() == b.kv_q4(), "{kind:?}: a block changed");
            for other in [KvKind::F16, KvKind::Q8] {
                let mut c = m.new_session_kind(64, other);
                assert!(!c.prefix_kv_import(&rows, tk.len(), &bytes), "{other:?} took the blocks of {kind:?}");
            }
        }
        // rotated or not: the layout is the same, so the identity of the file has to tell them apart
        m.set_kv_type("q4_0");
        let q4 = m.prefix_arch();
        m.set_kv_type("q8_0");
        let q8 = m.prefix_arch();
        m.set_kv_type("f16");
        assert!(q4 != q8 && q4 != m.prefix_arch() && q8 != m.prefix_arch());
    }

    #[derive(Clone, Copy, Default)]
    struct Stat {
        points: usize,
        agree: usize,
        kl: f64,
        worst: f64,
        top5: f64,
    }

    impl Stat {
        fn add(&mut self, f: &[f32], q: &[f32]) {
            let best = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |x| x.0);
            let mut idx: Vec<usize> = (0..f.len()).collect();
            idx.select_nth_unstable_by(4, |&a, &b| f[b].total_cmp(&f[a]));
            let kl = f.iter().zip(q).map(|(a, b)| (a.exp() as f64) * (*a as f64 - *b as f64)).sum::<f64>();
            self.points += 1;
            self.agree += usize::from(best(f) == best(q));
            self.kl += kl;
            self.worst = self.worst.max(kl);
            self.top5 += idx[..5].iter().map(|&t| (f[t] - q[t]).abs() as f64).sum::<f64>() / 5.0;
        }

        fn merge(&mut self, o: &Stat) {
            self.points += o.points;
            self.agree += o.agree;
            self.kl += o.kl;
            self.worst = self.worst.max(o.worst);
            self.top5 += o.top5;
        }

        fn line(&self) -> String {
            let n = self.points.max(1) as f64;
            format!("{:>4} points, top-1 {:>5.1}%, mean KL {:.5}, worst KL {:.4}, mean |dlogprob| of the f16 top-5 {:.4}", self.points, 100.0 * self.agree as f64 / n, self.kl / n, self.worst, self.top5 / n)
        }
    }

    fn log_softmax(l: &[f32]) -> Vec<f32> {
        let mx = l.iter().cloned().fold(f32::MIN, f32::max);
        let z: f64 = l.iter().map(|x| ((x - mx) as f64).exp()).sum();
        l.iter().map(|x| x - mx - z.ln() as f32).collect()
    }

    /// Long natural texts that are in the repository: English prose, Portuguese sentences of the interface, Rust code.
    fn long_texts() -> Vec<(&'static str, String)> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap_or_else(|e| panic!("{p}: {e}"));
        let pt: Vec<String> = read("web/lang/pt.js")
            .lines()
            .filter_map(|l| l.split_once("\":\"").map(|(_, v)| v.trim_end().trim_end_matches(',').trim_end_matches('"').replace("\\n", " ").replace("\\\"", "\"")))
            .filter(|v| v.len() > 80)
            .collect();
        vec![("en", read("README.md")), ("pt", pt.join("\n")), ("code", read("src/native/quant.rs"))]
    }

    /// Real model: q8_0 and q4_0 (rotated and not) against the f16 cache on the same long texts: KL divergence and top-1 agreement
    /// after every 32 tokens and over the last 32 tokens one by one, the memory, and the time of each type (the types take turns inside
    /// one process). `BURITI_TEST_MODEL=<file.gguf>[;<file.gguf>] [BURITI_KV_LONG=4000] <test exe> a70_kvq4_real --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore]
    fn a70_kvq4_real() {
        for path in std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL (several: separated by ;)").split(';').filter(|p| !p.is_empty()) {
            real_one(path);
        }
    }

    fn real_one(path: &str) {
        const STEP: usize = 32;
        const LAST: usize = 32;
        let want: usize = std::env::var("BURITI_KV_LONG").ok().and_then(|v| v.parse().ok()).unwrap_or(4000);
        let m = Model::load(std::path::Path::new(path)).expect("load the model");
        assert!(m.supports_kv_q8(), "this model cannot use a block cache (head_dim {})", m.cfg.head_dim);
        let rotates = crate::native::kvq4::can_rotate(m.cfg.head_dim);
        let mut kinds = vec![("f16", KvKind::F16), ("q8_0", KvKind::Q8), ("q4_0 plain", KvKind::Q4 { rot: false })];
        if rotates {
            kinds.push(("q4_0 rotated", KvKind::Q4 { rot: true }));
        }
        eprintln!("=== {path}\nhead size {}, {} KV heads, {} layers{}", m.cfg.head_dim, m.cfg.n_kv, m.cfg.n_layer, if rotates { "" } else { "; this head size is never rotated" });
        let ranges = [("up to 512", 512usize), ("513 to 2000", 2000), ("above 2000", usize::MAX)];
        let mut total = vec![Stat::default(); kinds.len()];
        for (name, text) in long_texts() {
            let mut ids = m.tok.encode_plain(&text);
            if let Some(b) = m.tok.bos() {
                ids.insert(0, b);
            }
            ids.truncate(want.max(128).min(m.cfg.n_ctx_train));
            let fill = ids.len() - LAST;
            let mut ss: Vec<Session> = kinds.iter().map(|(_, k)| m.new_session_kind(ids.len(), *k)).collect();
            assert!(ss.iter().zip(&kinds).all(|(s, (_, k))| s.kv_kind() == *k));
            let mut stats = vec![[Stat::default(); 3]; kinds.len()];
            let mut secs = vec![[0f64; 2]; kinds.len()];
            // (start, end) of every step: batches over the text, then single tokens
            let steps: Vec<(usize, usize)> = (0..fill).step_by(STEP).map(|i| (i, (i + STEP).min(fill))).chain((fill..ids.len()).map(|i| (i, i + 1))).collect();
            for (n, &(i, end)) in steps.iter().enumerate() {
                let single = i >= fill;
                for o in 0..kinds.len() {
                    let v = (o + n) % kinds.len(); // no type is always first
                    let t = std::time::Instant::now();
                    if single {
                        m.forward(&mut ss[v], ids[i], i, true);
                    } else {
                        m.forward_batch(&mut ss[v], &ids[i..end], i, true);
                    }
                    secs[v][usize::from(single)] += t.elapsed().as_secs_f64();
                }
                let f = log_softmax(&ss[0].logits);
                let r = ranges.iter().position(|(_, hi)| end <= *hi).unwrap_or(2);
                for v in 1..kinds.len() {
                    stats[v][r].add(&f, &log_softmax(&ss[v].logits));
                }
            }
            eprintln!("--- {name}: {} tokens", ids.len());
            for (v, (kind, _)) in kinds.iter().enumerate() {
                let (pre, dec) = (fill as f64 / secs[v][0], LAST as f64 / secs[v][1]);
                eprintln!("{kind:>13}: cache {:.1} MB, prompt {pre:.1} tok/s, one by one at the end {dec:.1} tok/s", ss[v].kv_bytes() as f64 / 1e6);
                for (r, (label, _)) in ranges.iter().enumerate() {
                    if stats[v][r].points > 0 {
                        eprintln!("{:>13}  {label:>12}: {}", "", stats[v][r].line());
                        total[v].merge(&stats[v][r]);
                    }
                }
            }
        }
        eprintln!("--- ALL TEXTS, against f16");
        for (v, (kind, _)) in kinds.iter().enumerate().skip(1) {
            eprintln!("KVQ4 {kind:>13}: {}", total[v].line());
        }
    }
}
