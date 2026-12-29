//! D127: LoRA adapters in the own engine. Everything here runs on tiny synthetic models and adapters written to
//! temporary files: no model download is needed.
//!
//! Base model: a 2-layer "llama" (GQA 2:1) whose projection matrices are Q8_0 (so the int8 kernels of 1, 4 and 8
//! activations and the repacked layout are exercised) or F32 (for the comparison with merged float weights).

use super::new_arch_tests::{lcg, tmp_path, W};
use super::*;

pub(crate) const L: usize = 2;
pub(crate) const E: usize = 64;
pub(crate) const H: usize = 4;
pub(crate) const KVH: usize = 2;
pub(crate) const HD: usize = 16;
pub(crate) const FF: usize = 96;

/// Byte-level BPE vocabulary of the synthetic models: the 256 bytes plus control tokens (ChatML for "qwen2", Llama 3 for "llama").
pub(crate) fn vocab_size(arch: &str) -> usize {
    if arch == "llama" { 260 } else { 259 }
}

pub(super) fn bpe_vocab(w: &mut W, arch: &str) {
    let mut tokens = Vec::new();
    let mut extra = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap() } else { extra += 1; char::from_u32(255 + extra).unwrap() }.to_string());
    }
    let mut types = vec![1i32; 256];
    let ctrl: &[&str] = if arch == "llama" { &["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"] } else { &["<|im_start|>", "<|im_end|>", "<|endoftext|>"] };
    for c in ctrl {
        tokens.push(c.to_string());
        types.push(3);
    }
    assert_eq!(tokens.len(), vocab_size(arch));
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", if arch == "llama" { "llama-bpe" } else { "qwen2" });
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.strs("tokenizer.ggml.merges", &["z z".to_string()]);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.u32("tokenizer.ggml.bos_token_id", 256);
    w.u32("tokenizer.ggml.eos_token_id", if arch == "llama" { 259 } else { 257 });
    w.bool("tokenizer.ggml.add_bos_token", arch == "llama");
}

/// GGML tensor type ids written by these tests.
pub(crate) const F32: u32 = 0;
pub(crate) const F16: u32 = 1;
pub(crate) const Q8_0: u32 = 8;
pub(crate) const BF16: u32 = 30;

/// One tensor of a test file: name, dims (columns first), ggml type, raw bytes.
pub(crate) struct Tn {
    pub name: String,
    pub dims: Vec<usize>,
    pub ty: u32,
    pub data: Vec<u8>,
}

pub(crate) fn f16_bits(v: f32) -> u16 {
    crate::native::f16::f32_to_f16(v)
}

/// Rounds a value to what an F16 / BF16 file stores (so a reference can use exactly the stored numbers).
pub(crate) fn stored(ty: u32, v: f32) -> f32 {
    match ty {
        F16 => crate::native::quant::f16_to_f32(f16_bits(v)),
        BF16 => f32::from_bits(((v.to_bits() + 0x7FFF + ((v.to_bits() >> 16) & 1)) >> 16) << 16),
        _ => v,
    }
}

/// Encodes `vals` (rows of `cols` values) as tensor data of type `ty`.
pub(crate) fn encode(ty: u32, vals: &[f32], cols: usize) -> Vec<u8> {
    let mut b = Vec::new();
    match ty {
        F32 => vals.iter().for_each(|v| b.extend(v.to_le_bytes())),
        F16 => vals.iter().for_each(|v| b.extend(f16_bits(*v).to_le_bytes())),
        BF16 => vals.iter().for_each(|v| b.extend(((stored(BF16, *v).to_bits() >> 16) as u16).to_le_bytes())),
        Q8_0 => {
            assert_eq!(cols % 32, 0);
            for blk in vals.chunks(32) {
                let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d == 0.0 { 0.0 } else { 1.0 / d };
                b.extend(f16_bits(d).to_le_bytes());
                blk.iter().for_each(|v| b.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8));
            }
        }
        // Q4_0: 32 values, one scale taken from the value farthest from 0, `value = (q - 8) * d`
        2 => {
            assert_eq!(cols % 32, 0);
            for blk in vals.chunks(32) {
                let max = blk.iter().fold(0f32, |m, v| if v.abs() > m.abs() { *v } else { m });
                let d = max / -8.0;
                let id = if d == 0.0 { 0.0 } else { 1.0 / d };
                b.extend(f16_bits(d).to_le_bytes());
                let q = |v: f32| (v * id + 8.5).clamp(0.0, 15.0) as u8;
                (0..16).for_each(|j| b.push(q(blk[j]) | (q(blk[16 + j]) << 4)));
            }
        }
        _ => panic!("type {ty}"),
    }
    b
}

pub(crate) fn tensor(name: &str, rows: usize, cols: usize, ty: u32, vals: &[f32]) -> Tn {
    assert_eq!(vals.len(), rows * cols);
    Tn { name: name.to_string(), dims: vec![cols, rows], ty, data: encode(ty, vals, cols) }
}

/// Writes a GGUF v3 file: the metadata already in `w`, then the tensors.
pub(super) fn write_gguf(w: &W, ts: &[Tn], path: &std::path::Path) {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((ts.len() as u64).to_le_bytes());
    b.extend(w.n_kv.to_le_bytes());
    b.extend(&w.kv);
    let mut off = 0u64;
    for t in ts {
        b.extend((t.name.len() as u64).to_le_bytes());
        b.extend(t.name.as_bytes());
        b.extend((t.dims.len() as u32).to_le_bytes());
        t.dims.iter().for_each(|d| b.extend((*d as u64).to_le_bytes()));
        b.extend(t.ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (t.data.len() as u64).div_ceil(32) * 32;
    }
    b.resize(b.len().div_ceil(32) * 32, 0);
    for t in ts {
        b.extend(&t.data);
        b.resize(b.len().div_ceil(32) * 32, 0);
    }
    std::fs::write(path, &b).unwrap();
}

/// Names and shapes (rows, cols) of the seven adapted matrices of layer `i`.
pub(crate) fn targets(i: usize) -> [(String, usize, usize); 7] {
    let p = |x: &str| format!("blk.{i}.{x}.weight");
    [
        (p("attn_q"), H * HD, E),
        (p("attn_k"), KVH * HD, E),
        (p("attn_v"), KVH * HD, E),
        (p("attn_output"), E, H * HD),
        (p("ffn_gate"), FF, E),
        (p("ffn_up"), FF, E),
        (p("ffn_down"), E, FF),
    ]
}

/// Base weights as plain float matrices: `(name, rows, cols, values)`; norms are 1-D (`rows == 1`).
pub(crate) fn base_weights(arch: &str, seed: u64) -> Vec<(String, usize, usize, Vec<f32>)> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7;
        out.push((name, rows, cols, (0..rows * cols).map(|_| lcg(s) * k).collect::<Vec<f32>>()));
    };
    mat("token_embd.weight".into(), vocab_size(arch), E, &mut s);
    for i in 0..L {
        for (n, r, c) in targets(i) {
            mat(n, r, c, &mut s);
        }
    }
    let mut norm = |name: String, s: &mut u64| out.push((name, 1, E, (0..E).map(|_| 1.0 + lcg(s) * 0.3).collect::<Vec<f32>>()));
    norm("output_norm.weight".into(), &mut s);
    for i in 0..L {
        for n in ["attn_norm", "ffn_norm"] {
            norm(format!("blk.{i}.{n}.weight"), &mut s);
        }
    }
    out
}

/// Writes the base model; the seven matrices of each layer have type `mat_ty` (F32 or Q8_0).
pub(crate) fn write_base(weights: &[(String, usize, usize, Vec<f32>)], mat_ty: u32, arch: &str, path: &std::path::Path) {
    write_base_heads(weights, mat_ty, arch, path, (H, KVH));
}

/// The base model with heads twice as wide (32 values, half as many heads: the matrices have the same shapes), the smallest one that
/// can keep an 8-bit KV cache (`kvq8::eligible`).
pub(crate) fn model_hd32(arch: &str) -> Model {
    let files = Files::new("hd32");
    let p = files.path("m.gguf");
    write_base_heads(&base_weights(arch, 7), Q8_0, arch, &p, (H / 2, KVH / 2));
    let m = Model::load_with(&p, false).unwrap();
    assert_eq!(m.cfg.head_dim, 32);
    m
}

fn write_base_heads(weights: &[(String, usize, usize, Vec<f32>)], mat_ty: u32, arch: &str, path: &std::path::Path, heads: (usize, usize)) {
    let mut h = W::default();
    h.str("general.architecture", arch);
    let k = |s: &str| format!("{arch}.{s}");
    h.u32(&k("block_count"), L as u32);
    h.u32(&k("context_length"), 512);
    h.u32(&k("embedding_length"), E as u32);
    h.u32(&k("feed_forward_length"), FF as u32);
    h.u32(&k("attention.head_count"), heads.0 as u32);
    h.u32(&k("attention.head_count_kv"), heads.1 as u32);
    h.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
    h.f32(&k("rope.freq_base"), 10000.0);
    bpe_vocab(&mut h, arch);
    let ts: Vec<Tn> = weights
        .iter()
        .map(|(n, r, c, v)| {
            let proj = n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm");
            let ty = if proj { mat_ty } else { F32 };
            let dims = if *r == 1 && n.contains("norm") { vec![*c] } else { vec![*c, *r] };
            Tn { name: n.clone(), dims, ty, data: encode(ty, v, *c) }
        })
        .collect();
    write_gguf(&h, &ts, path);
}

/// FNV-1a over the bytes of f32 values.
pub(crate) fn fnv(vals: impl IntoIterator<Item = u32>, mut h: u64) -> u64 {
    for v in vals {
        for b in v.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    h
}

pub(crate) fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|x| x.to_bits())
}

/// A fixed prompt long enough for several batches of 8, 4 and 1.
pub(crate) fn prompt() -> Vec<u32> {
    (0..37u32).map(|i| 4 + (i * 7 + 3) % 250).collect()
}

/// Prefill `toks` in one batch call and return (hash of the final logits, hash of the KV bytes).
pub(crate) fn run_hash(m: &Model, toks: &[u32]) -> (u64, u64) {
    let mut s = m.new_session(128);
    m.forward_batch(&mut s, toks, 0, true);
    let (k, v) = s.kv();
    let mut hk = 0xcbf29ce484222325u64;
    for l in 0..k.len() {
        hk = fnv(k[l][..toks.len() * KVH * HD].iter().chain(&v[l][..toks.len() * KVH * HD]).map(|x| *x as u32), hk);
    }
    (fnv(bits(&s.logits), 0xcbf29ce484222325), hk)
}

fn avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !crate::native::force_generic() && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// The result of the engine WITHOUT an adapter, recorded from the code as it was before D127 touched the forward pass
/// (hashes of the final logits and of the KV bytes, Q8_0 base, repack on, x86-64 with AVX2/FMA/F16C). The no-adapter path must
/// stay byte-identical to today's. Not checked on other CPUs: another instruction set may sum in another order.
const GOLDEN_LOGITS: u64 = 0xc63c01103d3396c1;
const GOLDEN_KV: u64 = 0x08fb207e2987bd15;

#[test]
fn no_adapter_results_are_byte_identical_to_before_d127() {
    if !avx2_fma() {
        eprintln!("skipped: the recorded hashes are for the AVX2/FMA kernels");
        return;
    }
    let w = base_weights("llama", 0x1234_5678);
    let path = tmp_path("golden");
    write_base(&w, Q8_0, "llama", &path);
    let m = Model::load_with(&path, true).unwrap();
    let (l, k) = run_hash(&m, &prompt());
    std::fs::remove_file(&path).ok();
    eprintln!("GOLDEN logits={l:#x} kv={k:#x}");
    assert_eq!((l, k), (GOLDEN_LOGITS, GOLDEN_KV), "the no-adapter path changed");
}

// =====================================================================================================================
// Adapters: data, files, merged float reference
// =====================================================================================================================

/// One adapted matrix in float: `a` is `rank x cols` and `b` is `rows x rank`, both already rounded to what `ty` stores.
pub(crate) struct AdMat {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub ty: u32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

pub(crate) struct AdData {
    pub rank: usize,
    pub alpha: f32,
    pub mats: Vec<AdMat>,
}

/// A random adapter over all seven matrices of every layer. `types` are used in turn for the matrices; `b_zero` makes B all zeros.
pub(crate) fn make_adapter(rank: usize, alpha: f32, seed: u64, amp: f32, types: &[u32], b_zero: bool) -> AdData {
    let mut s = seed;
    let mut mats = Vec::new();
    let mut k = 0;
    for i in 0..L {
        for (name, rows, cols) in targets(i) {
            let ty = types[k % types.len()];
            k += 1;
            let a = (0..rank * cols).map(|_| stored(ty, lcg(&mut s) * amp)).collect();
            let b = (0..rows * rank).map(|_| if b_zero { 0.0 } else { stored(ty, lcg(&mut s) * amp) }).collect();
            mats.push(AdMat { name, rows, cols, ty, a, b });
        }
    }
    AdData { rank, alpha, mats }
}

/// The two tensors of every matrix as llama.cpp's converter writes them: A has dims `[in, r]`, B has dims `[r, out]`.
pub(crate) fn tensors_of(d: &AdData) -> Vec<Tn> {
    let mut v = Vec::new();
    for m in &d.mats {
        v.push(Tn { name: format!("{}.lora_a", m.name), dims: vec![m.cols, d.rank], ty: m.ty, data: encode(m.ty, &m.a, m.cols) });
        v.push(Tn { name: format!("{}.lora_b", m.name), dims: vec![d.rank, m.rows], ty: m.ty, data: encode(m.ty, &m.b, d.rank) });
    }
    v
}

/// Header options of an adapter file (the defaults are a valid adapter).
pub(crate) struct Opts {
    pub arch: String,
    pub gtype: Option<String>,
    pub atype: Option<String>,
    pub alpha: Option<f32>,
    pub alora: bool,
}

impl Opts {
    pub fn new(arch: &str, alpha: f32) -> Opts {
        Opts { arch: arch.into(), gtype: Some("adapter".into()), atype: Some("lora".into()), alpha: Some(alpha), alora: false }
    }
}

pub(crate) fn adapter_file(o: &Opts, ts: &[Tn], path: &std::path::Path) {
    let mut h = W::default();
    h.str("general.architecture", &o.arch);
    if let Some(t) = &o.gtype {
        h.str("general.type", t);
    }
    if let Some(t) = &o.atype {
        h.str("adapter.type", t);
    }
    if let Some(a) = o.alpha {
        h.f32("adapter.lora.alpha", a);
    }
    if o.alora {
        h.array("adapter.alora.invocation_tokens", 4, 1);
        h.kv.extend(7u32.to_le_bytes());
    }
    write_gguf(&h, ts, path);
}

/// A valid adapter file for the synthetic base of `arch`.
pub(crate) fn write_adapter(d: &AdData, arch: &str, path: &std::path::Path) {
    adapter_file(&Opts::new(arch, d.alpha), &tensors_of(d), path);
}

type Weights = Vec<(String, usize, usize, Vec<f32>)>;

/// The base weights with `sum(user * alpha / rank * B A)` added (float, f64 accumulation): what merging would give.
pub(crate) fn merged(base: &Weights, ads: &[(&AdData, f32)], alpha_over_rank: bool, only_kinds: Option<&[&str]>) -> Weights {
    let mut out = base.clone();
    for (d, user) in ads {
        let s = if alpha_over_rank { *user as f64 * d.alpha as f64 / d.rank as f64 } else { *user as f64 };
        for m in &d.mats {
            if only_kinds.is_some_and(|k| !k.iter().any(|x| m.name.contains(x))) {
                continue;
            }
            let w = &mut out.iter_mut().find(|t| t.0 == m.name).unwrap().3;
            for o in 0..m.rows {
                for i in 0..m.cols {
                    let acc: f64 = (0..d.rank).map(|r| m.b[o * d.rank + r] as f64 * m.a[r * m.cols + i] as f64).sum();
                    w[o * m.cols + i] += (s * acc) as f32;
                }
            }
        }
    }
    out
}

/// The matrices as Q8_0 stores them (what the base kernels effectively multiply by), for the quantized-base comparison.
fn q8_round(base: &Weights) -> Weights {
    base.iter()
        .map(|(n, r, c, v)| {
            let proj = n.starts_with("blk.") && !n.contains("norm");
            let v2 = if proj {
                v.chunks(32)
                    .flat_map(|blk| {
                        let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
                        let d = stored(F16, amax / 127.0);
                        let id = if amax / 127.0 == 0.0 { 0.0 } else { 1.0 / (amax / 127.0) };
                        blk.iter().map(move |x| (x * id).round().clamp(-127.0, 127.0) * d).collect::<Vec<_>>()
                    })
                    .collect()
            } else {
                v.clone()
            };
            (n.clone(), *r, *c, v2)
        })
        .collect()
}

pub(crate) struct Files {
    pub dir: std::path::PathBuf,
}

impl Files {
    pub fn new(tag: &str) -> Files {
        let dir = tmp_path(tag).with_extension("d");
        std::fs::create_dir_all(&dir).unwrap();
        Files { dir }
    }
    pub fn path(&self, name: &str) -> std::path::PathBuf {
        self.dir.join(name)
    }
}

impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

/// Logits of every position, token by token (`forward` with logits at each step).
fn logits_each(m: &Model, toks: &[u32]) -> Vec<Vec<f32>> {
    let mut s = m.new_session(128);
    toks.iter()
        .enumerate()
        .map(|(i, &t)| {
            m.forward(&mut s, t, i, true);
            s.logits.clone()
        })
        .collect()
}

fn max_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
}

/// "Join into one file" (ROADMAP 137).
#[path = "lora_join_tests.rs"]
mod join_tests;

const ARCHS: [&str; 2] = ["qwen2", "llama"];

fn load_with_adapters(base: &std::path::Path, ads: &[(std::path::PathBuf, f32)], repack: bool) -> Model {
    let mut m = Model::load_with(base, repack).unwrap();
    let skipped = m.attach_lora(ads);
    assert!(skipped.is_empty(), "adapter refused: {skipped:?}");
    m
}

// =====================================================================================================================
// (a) the run-time branch against merged float weights
// =====================================================================================================================

/// Tolerance of the comparison with merged weights, on logits of a size of about 1 to 5: the two ways of adding the same
/// numbers differ only by float rounding (observed values are printed).
const TOL_MERGED: f32 = 5e-3;

#[test]
fn branch_equals_merged_float_weights_and_sees_every_part() {
    for arch in ARCHS {
        let f = Files::new("merge");
        let base = base_weights(arch, 11);
        let ad = make_adapter(4, 8.0, 5, 0.6, &[F16, F32, BF16], false);
        let user = 0.75f32;
        let (pb, pa, pm) = (f.path("base.gguf"), f.path("ad.gguf"), f.path("merged.gguf"));
        write_base(&base, F32, arch, &pb);
        write_adapter(&ad, arch, &pa);
        write_base(&merged(&base, &[(&ad, user)], true, None), F32, arch, &pm);
        let (m_base, m_merged) = (Model::load_with(&pb, false).unwrap(), Model::load_with(&pm, false).unwrap());
        let m_lora = load_with_adapters(&pb, &[(pa.clone(), user)], false);
        let toks = prompt();
        let (lb, lm, ll) = (logits_each(&m_base, &toks), logits_each(&m_merged, &toks), logits_each(&m_lora, &toks));
        let err = max_diff(&ll, &lm);
        let effect = max_diff(&lb, &lm);
        eprintln!("[{arch}] branch vs merged: max |diff| = {err:.2e}; adapter effect (merged vs base) = {effect:.3}");
        assert!(err < TOL_MERGED, "{arch}: run-time branch differs from merged weights by {err}");
        assert!(effect > 50.0 * TOL_MERGED, "{arch}: the adapter has no visible effect ({effect}): the comparison would prove nothing");
        // the same through the batched prefill (what the app uses)
        let mut s = m_lora.new_session(128);
        m_lora.forward_batch(&mut s, &toks, 0, true);
        let mut sm = m_merged.new_session(128);
        m_merged.forward_batch(&mut sm, &toks, 0, true);
        let d: f32 = s.logits.iter().zip(&sm.logits).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(d < TOL_MERGED, "{arch}: batched prefill differs from merged weights by {d}");

        // teeth: references with a part wrong must be FAR from the engine (the comparison can see each part)
        let far = |name: &str, w: &Weights| {
            let p = f.path(&format!("wrong-{}.gguf", name.replace(' ', "-").replace('/', "-")));
            write_base(w, F32, arch, &p);
            let wrong = logits_each(&Model::load_with(&p, false).unwrap(), &toks);
            let dd = max_diff(&ll, &wrong);
            eprintln!("[{arch}] wrong reference '{name}': {dd:.3}");
            assert!(dd > 10.0 * TOL_MERGED, "{arch}: the comparison does not notice '{name}' (diff {dd})");
        };
        far("no alpha/rank", &merged(&base, &[(&ad, user)], false, None));
        far("only attention", &merged(&base, &[(&ad, user)], true, Some(&["attn_"])));
        far("only ffn", &merged(&base, &[(&ad, user)], true, Some(&["ffn_"])));
        far("only q", &merged(&base, &[(&ad, user)], true, Some(&["attn_q"])));
        far("only down", &merged(&base, &[(&ad, user)], true, Some(&["ffn_down"])));
        far("user scale ignored", &merged(&base, &[(&ad, 1.0)], true, None));
    }
}

#[test]
fn two_adapters_add_their_branches_in_order() {
    let arch = "llama";
    let f = Files::new("two");
    let base = base_weights(arch, 21);
    let (a1, a2) = (make_adapter(3, 6.0, 31, 0.5, &[F32], false), make_adapter(5, 5.0, 32, 0.5, &[F16], false));
    let (p1, p2, pb, pm) = (f.path("a1.gguf"), f.path("a2.gguf"), f.path("base.gguf"), f.path("m.gguf"));
    write_adapter(&a1, arch, &p1);
    write_adapter(&a2, arch, &p2);
    write_base(&base, F32, arch, &pb);
    write_base(&merged(&base, &[(&a1, 1.0), (&a2, 0.5)], true, None), F32, arch, &pm);
    let m = load_with_adapters(&pb, &[(p1, 1.0), (p2, 0.5)], false);
    let toks = prompt();
    let err = max_diff(&logits_each(&m, &toks), &logits_each(&Model::load_with(&pm, false).unwrap(), &toks));
    eprintln!("two adapters vs merged: {err:.2e}");
    assert!(err < TOL_MERGED);
    assert!(m.lora_memory_bytes() > 0);
}

/// A quantized base is never dequantized, merged or requantized: the branch is added to the int8 result. Against a float
/// model built from the Q8_0 values plus the merged update, the difference is the int8 rounding of the activations that
/// every Q8_0 matrix multiplication has (so the tolerance is larger); the adapter's effect is far larger than it.
#[test]
fn branch_on_a_q8_base_matches_the_merged_dequantized_weights() {
    let arch = "qwen2";
    let f = Files::new("q8");
    let base = base_weights(arch, 41);
    let ad = make_adapter(4, 4.0, 42, 0.6, &[F32], false);
    let (pq, pa, pm, pd) = (f.path("q8.gguf"), f.path("ad.gguf"), f.path("m.gguf"), f.path("deq.gguf"));
    write_base(&base, Q8_0, arch, &pq);
    write_adapter(&ad, arch, &pa);
    let deq = q8_round(&base);
    write_base(&merged(&deq, &[(&ad, 1.0)], true, None), F32, arch, &pm);
    write_base(&deq, F32, arch, &pd);
    let toks = prompt();
    let m_q = Model::load_with(&pq, false).unwrap();
    let m_l = load_with_adapters(&pq, &[(pa, 1.0)], false);
    let m_ref = Model::load_with(&pm, false).unwrap();
    let (lq, ll, lr) = (logits_each(&m_q, &toks), logits_each(&m_l, &toks), logits_each(&m_ref, &toks));
    let err = max_diff(&ll, &lr);
    let effect = max_diff(&lq, &lr);
    // the same comparison without the adapter: quantized base vs its dequantized float copy
    let noise = max_diff(&lq, &logits_each(&Model::load_with(&pd, false).unwrap(), &toks));
    eprintln!("Q8_0 base: adapter vs merged-dequantized = {err:.3} (int8 noise without adapter = {noise:.3}); adapter effect = {effect:.3}");
    assert!(err < noise * 3.0 + 0.02, "the branch on a quantized base drifts from the merged reference by {err} (noise {noise})");
    assert!(effect > err * 3.0, "the adapter effect ({effect}) must be well above the comparison error ({err})");
}

// =====================================================================================================================
// (b) strict equality: batches of 1, 4, 8 and the whole prompt against token by token, with the KV bytes
// =====================================================================================================================

fn kv_bytes(s: &Session, n: usize) -> Vec<u16> {
    let (k, v) = s.kv();
    let d = KVH * HD;
    k.iter().chain(v.iter()).flat_map(|l| l[..n * d].iter().copied()).collect()
}

/// Prefill `toks` in chunks of the given sizes (the last chunk wants the logits).
fn run_chunked(m: &Model, toks: &[u32], chunks: &[usize]) -> Session {
    let mut s = m.new_session(128);
    let mut i = 0;
    for (k, &c) in chunks.iter().enumerate() {
        let end = (i + c).min(toks.len());
        m.forward_batch(&mut s, &toks[i..end], i, k == chunks.len() - 1 && end == toks.len());
        i = end;
    }
    assert_eq!(i, toks.len());
    s
}

fn run_each(m: &Model, toks: &[u32]) -> Session {
    let mut s = m.new_session(128);
    for (i, &t) in toks.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == toks.len());
    }
    s
}

pub(crate) fn assert_batches_equal_sequential(m: &Model, what: &str) -> Result<(), String> {
    let toks = prompt();
    let seq = run_each(m, &toks);
    let patterns: [&[usize]; 6] = [&[37], &[32, 5], &[8, 8, 8, 8, 5], &[13, 13, 11], &[1, 36], &[4, 4, 4, 4, 4, 4, 4, 4, 4, 1]];
    for p in patterns {
        let b = run_chunked(m, &toks, p);
        if b.logits.iter().map(|x| x.to_bits()).ne(seq.logits.iter().map(|x| x.to_bits())) {
            return Err(format!("{what}: logits differ with chunks {p:?}"));
        }
        if kv_bytes(&b, toks.len()) != kv_bytes(&seq, toks.len()) {
            return Err(format!("{what}: KV bytes differ with chunks {p:?}"));
        }
    }
    Ok(())
}

#[test]
fn batches_equal_token_by_token_with_an_adapter_strictly() {
    for arch in ARCHS {
        let f = Files::new("strict");
        let base = base_weights(arch, 51);
        let ad = make_adapter(6, 12.0, 52, 0.5, &[F16, BF16, F32], false);
        let (pq, pa) = (f.path("q8.gguf"), f.path("ad.gguf"));
        write_base(&base, Q8_0, arch, &pq);
        write_adapter(&ad, arch, &pa);
        for repack in [false, true] {
            let m = load_with_adapters(&pq, &[(pa.clone(), 1.25)], repack);
            assert_batches_equal_sequential(&m, &format!("{arch} repack={repack}")).unwrap();
        }
        // the adapter changes the result (the equality is not an empty one)
        let plain = Model::load_with(&pq, false).unwrap();
        let with = load_with_adapters(&pq, &[(pa.clone(), 1.25)], false);
        assert_ne!(run_hash(&plain, &prompt()).0, run_hash(&with, &prompt()).0);
    }
}

#[test]
fn the_strict_equality_test_has_teeth() {
    let arch = "llama";
    let f = Files::new("teeth");
    let base = base_weights(arch, 61);
    let ad = make_adapter(6, 12.0, 62, 0.5, &[F32], false);
    let (pq, pa) = (f.path("q8.gguf"), f.path("ad.gguf"));
    write_base(&base, Q8_0, arch, &pq);
    write_adapter(&ad, arch, &pa);
    let m = load_with_adapters(&pq, &[(pa, 1.0)], false);
    assert_batches_equal_sequential(&m, "clean").unwrap();
    // bug planted: the batch path adds up A x in another order; the strict comparison has to notice
    super::super::lora::PLANT_BATCH_ORDER.with(|c| c.set(true));
    let planted = assert_batches_equal_sequential(&m, "planted");
    super::super::lora::PLANT_BATCH_ORDER.with(|c| c.set(false));
    assert!(planted.is_err(), "a different summation order in the batch path went unnoticed");
    eprintln!("planted bug caught: {}", planted.unwrap_err());
}

// =====================================================================================================================
// no adapter: untouched; scale 0 = none; a zero B adds nothing
// =====================================================================================================================

#[test]
fn no_adapter_scale_zero_and_zero_b_equal_the_base() {
    for arch in ARCHS {
        let f = Files::new("zero");
        let base = base_weights(arch, 71);
        let (pq, pa, pz) = (f.path("q8.gguf"), f.path("ad.gguf"), f.path("zero.gguf"));
        write_base(&base, Q8_0, arch, &pq);
        write_adapter(&make_adapter(4, 8.0, 72, 0.5, &[F32], false), arch, &pa);
        write_adapter(&make_adapter(4, 8.0, 73, 0.5, &[F32], true), arch, &pz);
        let toks = prompt();
        let plain = Model::load_with(&pq, true).unwrap();
        let want = run_hash(&plain, &toks);
        assert_eq!(plain.lora_key(), 0);
        // scale 0: the adapter is not even loaded
        let mut m0 = Model::load_with(&pq, true).unwrap();
        assert!(m0.attach_lora(&[(pa.clone(), 0.0)]).is_empty());
        assert_eq!((m0.lora_key(), m0.lora_memory_bytes()), (0, 0));
        assert_eq!(run_hash(&m0, &toks), want, "{arch}: scale 0 differs from no adapter");
        // an empty list
        let mut me = Model::load_with(&pq, true).unwrap();
        assert!(me.attach_lora(&[]).is_empty());
        assert_eq!(run_hash(&me, &toks), want);
        // a loaded adapter whose B is zero adds exactly nothing to the logits
        let mz = load_with_adapters(&pq, &[(pz.clone(), 1.0)], true);
        assert_ne!(mz.lora_key(), 0);
        let (a, b) = (logits_each(&plain, &toks), logits_each(&mz, &toks));
        assert!(a.iter().zip(&b).all(|(x, y)| x.iter().zip(y).all(|(p, q)| p == q)), "{arch}: a zero B changed the logits");
        // and a real adapter does change them
        let mr = load_with_adapters(&pq, &[(pa.clone(), 1.0)], true);
        assert_ne!(run_hash(&mr, &toks).0, want.0);
    }
}

// =====================================================================================================================
// (c) the parser: errors, never a panic
// =====================================================================================================================

struct Rig {
    f: Files,
    base: std::path::PathBuf,
    ad: AdData,
}

fn rig(arch: &str) -> Rig {
    let f = Files::new("parse");
    let base = f.path("base.gguf");
    write_base(&base_weights(arch, 81), F32, arch, &base);
    Rig { f, base, ad: make_adapter(4, 8.0, 82, 0.4, &[F16, F32], false) }
}

impl Rig {
    /// Writes the adapter file with `ts` and `o` and loads it against the base the way the engine does.
    fn load(&self, o: &Opts, ts: &[Tn]) -> Result<super::lora::Adapter, String> {
        let p = self.f.path("case.gguf");
        adapter_file(o, ts, &p);
        let g = Gguf::open(&self.base).unwrap();
        super::lora::load(&p, &g, 1.0)
    }
    fn ok_opts(&self) -> Opts {
        Opts::new("llama", self.ad.alpha)
    }
}

fn expect(r: Result<super::lora::Adapter, String>, want: &str, what: &str) {
    match r {
        Ok(_) => panic!("{what}: accepted, expected {want}"),
        Err(e) => assert_eq!(code(&e), want, "{what}: {e}"),
    }
}

#[test]
fn a_valid_adapter_loads_and_is_described() {
    let r = rig("llama");
    let a = r.load(&r.ok_opts(), &tensors_of(&r.ad)).unwrap();
    let i = &a.info;
    assert_eq!((i.arch.as_str(), i.rank_min, i.rank_max, i.tensors, i.layers), ("llama", 4, 4, 14, 2));
    assert_eq!(i.alpha, 8.0);
    assert_eq!(i.targets, ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]);
    let want_mem: usize = r.ad.mats.iter().map(|m| (m.a.len() + m.b.len()) * 4).sum();
    assert_eq!(i.memory_bytes as usize, want_mem);
    assert!(i.warnings.is_empty());
    let m = a.mat(1, super::lora::DOWN).unwrap();
    assert_eq!((m.rank, m.in_dim, m.out_dim), (4, FF, E));
    assert_eq!(m.scale, 8.0 / 4.0, "scale = user * alpha / rank");
    // alpha 0 means "scale = user" (llama.cpp)
    let a0 = r.load(&Opts::new("llama", 0.0), &tensors_of(&r.ad)).unwrap();
    assert_eq!(a0.mat(0, super::lora::Q).unwrap().scale, 1.0);
}

#[test]
fn malformed_adapters_are_errors_never_panics() {
    let r = rig("llama");
    let good = tensors_of(&r.ad);
    let ok = r.ok_opts();
    // header
    expect(r.load(&Opts { gtype: None, ..r.ok_opts() }, &good), "err_lora_not_adapter", "no general.type");
    expect(r.load(&Opts { gtype: Some("model".into()), ..r.ok_opts() }, &good), "err_lora_not_adapter", "general.type = model");
    expect(r.load(&Opts { atype: Some("control_vector".into()), ..r.ok_opts() }, &good), "err_lora_not_lora", "adapter.type");
    expect(r.load(&Opts { atype: None, ..r.ok_opts() }, &good), "err_lora_not_lora", "no adapter.type");
    expect(r.load(&Opts { alora: true, ..r.ok_opts() }, &good), "err_lora_alora", "aLoRA");
    expect(r.load(&Opts { alpha: None, ..r.ok_opts() }, &good), "err_lora_no_alpha", "no alpha");
    expect(r.load(&Opts { alpha: Some(f32::NAN), ..r.ok_opts() }, &good), "err_lora_no_alpha", "NaN alpha");
    expect(r.load(&Opts { alpha: Some(-1.0), ..r.ok_opts() }, &good), "err_lora_no_alpha", "negative alpha");
    expect(r.load(&Opts::new("qwen2", 8.0), &good), "err_lora_arch", "wrong architecture");
    expect(r.load(&ok, &[]), "err_lora_empty", "no tensors");
    // tensor names
    let mut t = tensors_of(&r.ad);
    t[0].name = "blk.0.attn_q.weight.lora_c".into();
    t[1].name = "blk.0.attn_q.weight.lora_d".into();
    expect(r.load(&ok, &t), "err_lora_tensor_name", "unexpected suffix");
    let mut t = tensors_of(&r.ad);
    t.remove(1); // blk.0.attn_q lora_b is gone
    expect(r.load(&ok, &t), "err_lora_unpaired", "missing B");
    let mut t = tensors_of(&r.ad);
    t.remove(0);
    expect(r.load(&ok, &t), "err_lora_unpaired", "missing A");
    // the base has no such tensor
    let mut t = tensors_of(&r.ad);
    t[0].name = "blk.9.attn_q.weight.lora_a".into();
    t[1].name = "blk.9.attn_q.weight.lora_b".into();
    expect(r.load(&ok, &t), "err_lora_missing_tensor", "layer that does not exist");
    let mut t = tensors_of(&r.ad);
    t[0].name = "blk.0.attn_zzz.weight.lora_a".into();
    t[1].name = "blk.0.attn_zzz.weight.lora_b".into();
    expect(r.load(&ok, &t), "err_lora_missing_tensor", "tensor the base lacks");
    // tensors the own engine does not adapt (they exist in the base but are not layer matrices)
    let mut t = tensors_of(&r.ad);
    t[0].name = "token_embd.weight.lora_a".into();
    t[1].name = "token_embd.weight.lora_b".into();
    expect(r.load(&ok, &t), "err_lora_target", "embedding");
    // dtype
    let mut t = tensors_of(&r.ad);
    t[0].ty = Q8_0;
    expect(r.load(&ok, &t), "err_lora_dtype", "Q8_0 adapter tensor");
    let mut t = tensors_of(&r.ad);
    t[1].ty = 12;
    expect(r.load(&ok, &t), "err_lora_dtype", "Q4_K adapter tensor");
    let mut t = tensors_of(&r.ad);
    t[0].ty = 99;
    expect(r.load(&ok, &t), "err_lora_dtype", "unknown type id");
    // shapes
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![4, E]; // A transposed
    expect(r.load(&ok, &t), "err_lora_shape", "A transposed (does not match the base)");
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![E, 3]; // rank of A differs from B
    expect(r.load(&ok, &t), "err_lora_shape", "ranks differ");
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![E, 4, 1]; // three dimensions
    expect(r.load(&ok, &t), "err_lora_shape", "3-D tensor");
    let mut t = tensors_of(&r.ad);
    t[1].dims = vec![4, E + 8]; // out larger than the data and than the base
    let e = r.load(&ok, &t).err().expect("out larger");
    assert!(["err_lora_truncated", "err_lora_shape"].contains(&code(&e).as_str()), "{e}");
    // rank
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![E, 100_000];
    t[1].dims = vec![100_000, E];
    expect(r.load(&ok, &t), "err_lora_rank", "huge rank");
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![E, 0];
    t[1].dims = vec![0, E];
    expect(r.load(&ok, &t), "err_lora_rank", "rank 0");
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![usize::MAX, 4]; // a dimension that overflows every multiplication
    expect(r.load(&ok, &t), "err_lora_truncated", "absurd dimension (refused when the file is opened, before the shapes are compared)");
    let mut t = tensors_of(&r.ad);
    t[0].dims = vec![E, 1 << 40];
    t[1].dims = vec![1 << 40, E];
    expect(r.load(&ok, &t), "err_lora_rank", "absurd rank");
    // values
    let mut t = tensors_of(&r.ad);
    t[1].ty = F32;
    t[1].data = encode(F32, &vec![f32::NAN; E * 4], 4);
    expect(r.load(&ok, &t), "err_lora_nonfinite", "NaN in B");
    let mut t = tensors_of(&r.ad);
    t[0].ty = F32;
    t[0].data = encode(F32, &vec![f32::INFINITY; E * 4], E);
    expect(r.load(&ok, &t), "err_lora_nonfinite", "infinity in A");
}

#[test]
fn truncated_files_are_errors_at_every_cut() {
    let r = rig("llama");
    let full = r.f.path("full.gguf");
    write_adapter(&r.ad, "llama", &full);
    let bytes = std::fs::read(&full).unwrap();
    let g = Gguf::open(&r.base).unwrap();
    let cut = r.f.path("cut.gguf");
    let mut n = 0;
    let mut k = 0;
    while k < bytes.len() - 64 {
        std::fs::write(&cut, &bytes[..k]).unwrap();
        let res = super::lora::load(&cut, &g, 1.0);
        assert!(res.is_err(), "a file cut at {k} of {} bytes was accepted", bytes.len());
        let e = res.err().unwrap();
        assert!(crate::errcode::code_of(&e).is_some(), "cut at {k}: not a coded error: {e}");
        assert!(super::lora::inspect(&cut).is_err(), "inspect accepted a file cut at {k}");
        n += 1;
        k += if k < 600 { 1 } else { 53 };
    }
    eprintln!("{n} cut points, all refused with a coded error");
    // and the whole file is fine
    assert!(super::lora::load(&full, &g, 1.0).is_ok());
}

#[test]
fn random_garbage_never_panics() {
    let r = rig("llama");
    let full = r.f.path("full.gguf");
    write_adapter(&r.ad, "llama", &full);
    let bytes = std::fs::read(&full).unwrap();
    let g = Gguf::open(&r.base).unwrap();
    let p = r.f.path("fuzz.gguf");
    let mut s = 0x9e3779b97f4a7c15u64;
    let mut refused = 0;
    for _ in 0..400 {
        let mut b = bytes.clone();
        for _ in 0..1 + (lcg(&mut s).abs() * 6.0) as usize {
            let i = ((lcg(&mut s) * 0.5 + 0.5) * (b.len() - 1) as f32) as usize;
            b[i] = (lcg(&mut s) * 127.0) as i8 as u8;
        }
        std::fs::write(&p, &b).unwrap();
        // either outcome is fine; reaching the end without a panic is the test
        if super::lora::load(&p, &g, 1.0).is_err() {
            refused += 1;
        }
        let _ = super::lora::inspect(&p);
    }
    eprintln!("400 corrupted copies: {refused} refused, no panic");
    // bytes that are not a GGUF at all
    for junk in [&b""[..], b"GGUF", b"GGUF\x03\0\0\0", b"not a gguf file at all, just text", &[0u8; 64][..]] {
        std::fs::write(&p, junk).unwrap();
        assert!(super::lora::load(&p, &g, 1.0).is_err());
    }
}

#[test]
fn size_limit_and_missing_files_are_coded_errors() {
    let r = rig("llama");
    let g = Gguf::open(&r.base).unwrap();
    let missing = r.f.path("nope.gguf");
    assert_eq!(code(&super::lora::load(&missing, &g, 1.0).err().unwrap()), "err_lora_unreadable");
    assert_eq!(code(&super::lora::inspect(&r.f.dir).err().unwrap()), "err_lora_unreadable", "a folder is not a file");
    let big = r.f.path("big.gguf");
    let f = std::fs::File::create(&big).unwrap();
    f.set_len(super::lora::MAX_FILE_BYTES + 1).unwrap();
    drop(f);
    let e = super::lora::load(&big, &g, 1.0).err().unwrap();
    assert_eq!(code(&e), "err_lora_too_big");
    assert!(crate::errcode::english(&e).contains("512 MB"), "the limit is in the message: {e}");
}

#[test]
fn unsupported_models_are_refused_with_a_coded_error() {
    // the base file of another architecture (only its header is read) and an adapter for it
    let r = rig("llama");
    let ad = make_adapter(4, 8.0, 91, 0.4, &[F32], false);
    // (olmoe and qwen3moe are adapted since D507: lora_peft_tests.rs)
    for arch in ["gemma2", "starcoder2", "qwen3vl"] {
        let p = r.f.path(&format!("base-{arch}.gguf"));
        write_base(&base_weights("llama", 92), F32, arch, &p);
        let a = r.f.path("ad.gguf");
        write_adapter(&ad, arch, &a);
        let g = Gguf::open(&p).unwrap();
        let e = super::lora::load(&a, &g, 1.0).err().unwrap_or_else(|| panic!("{arch} accepted"));
        assert_eq!(code(&e), "err_lora_base_arch", "{arch}: {e}");
        // the llama.cpp engine accepts it (only the architecture and the tensors are compared)
        assert!(super::lora::inspect_against(&a, &g, false).is_ok(), "{arch}: llama.cpp rules");
    }
    // an adapter for another architecture than the model's: refused for both engines
    let a = r.f.path("ad-qwen2.gguf");
    write_adapter(&ad, "qwen2", &a);
    let g = Gguf::open(&r.base).unwrap();
    assert_eq!(code(&super::lora::inspect_against(&a, &g, true).err().unwrap()), "err_lora_arch");
    assert_eq!(code(&super::lora::inspect_against(&a, &g, false).err().unwrap()), "err_lora_arch");
    let mut m = Model::load_with(&r.base, false).unwrap();
    let skipped = m.attach_lora(&[(a.clone(), 1.0)]);
    assert_eq!(skipped.len(), 1);
    assert_eq!(code(&skipped[0].1), "err_lora_arch");
}

#[test]
fn attach_keeps_the_good_adapters_and_reports_the_bad_ones() {
    let r = rig("llama");
    let good = r.f.path("good.gguf");
    write_adapter(&r.ad, "llama", &good);
    let bad = r.f.path("bad.gguf");
    write_adapter(&r.ad, "qwen2", &bad);
    let ghost = r.f.path("ghost.gguf");
    let mut m = Model::load_with(&r.base, false).unwrap();
    let skipped = m.attach_lora(&[(bad.clone(), 1.0), (good.clone(), 1.0), (ghost.clone(), 1.0)]);
    let names: Vec<_> = skipped.iter().map(|(p, e)| (p.file_name().unwrap().to_string_lossy().into_owned(), code(e))).collect();
    assert_eq!(names, [("bad.gguf".to_string(), "err_lora_arch".to_string()), ("ghost.gguf".to_string(), "err_lora_unreadable".to_string())]);
    assert_ne!(m.lora_key(), 0, "the good adapter is in use");
    // attaching again replaces the set (and the key)
    let k1 = m.lora_key();
    assert!(m.attach_lora(&[(good, 0.5)]).is_empty());
    assert_ne!(m.lora_key(), k1);
}

// =====================================================================================================================
// A real model and a real adapter (ignored: needs the files). Not part of the normal run.
//   BURITI_TEST_MODEL=<model.gguf> BURITI_TEST_LORA=<adapter.gguf> cargo test real_adapter -- --ignored --nocapture
// =====================================================================================================================

fn real_files() -> Option<(std::path::PathBuf, std::path::PathBuf)> {
    let m = std::env::var("BURITI_TEST_MODEL").ok()?;
    let a = std::env::var("BURITI_TEST_LORA").ok()?;
    Some((m.into(), a.into()))
}

fn top(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.into_iter().take(k).map(|i| (i, logits[i] - lse)).collect()
}

fn greedy_text(m: &Model, prompt: &[u32], n: usize) -> (String, Vec<u32>) {
    let mut s = m.new_session(prompt.len() + n + 8);
    m.forward_batch(&mut s, prompt, 0, true);
    let mut out = Vec::new();
    let mut pos = prompt.len();
    for _ in 0..n {
        let next = top(&s.logits, 1)[0].0 as u32;
        if m.tok.eos.contains(&next) {
            break;
        }
        out.push(next);
        m.forward(&mut s, next, pos, true);
        pos += 1;
    }
    (m.tok.render_all(&out), out)
}

#[test]
#[ignore]
fn real_adapter_changes_the_output_in_the_expected_way() {
    let Some((mp, ap)) = real_files() else { return eprintln!("BURITI_TEST_MODEL / BURITI_TEST_LORA not set") };
    let base = Model::load(&mp).unwrap();
    let mut lora = Model::load(&mp).unwrap();
    let t0 = std::time::Instant::now();
    assert!(lora.attach_lora(&[(ap.clone(), 1.0)]).is_empty(), "the adapter was refused");
    let info = crate::native::lora::inspect(&ap).unwrap();
    eprintln!("adapter loaded in {:.2}s: rank {}-{}, alpha {}, {} matrices, {} layers, {:.1} MB in memory", t0.elapsed().as_secs_f32(), info.rank_min, info.rank_max, info.alpha, info.tensors, info.layers, lora.lora_memory_bytes() as f64 / 1e6);
    let mut half = Model::load(&mp).unwrap();
    assert!(half.attach_lora(&[(ap.clone(), 0.5)]).is_empty());
    let mut zero = Model::load(&mp).unwrap();
    assert!(zero.attach_lora(&[(ap.clone(), 0.0)]).is_empty());
    assert_eq!(zero.lora_key(), 0, "scale 0 loads nothing");

    // 1. logits: the adapter moves them; scale 0 does not; half the scale moves them about half as far
    let texts = ["The capital of France is", "Once upon a time, in a small village near the sea,", "def fibonacci(n):\n    if n <= 1:\n        return n\n    return"];
    for text in texts {
        let mut ids = base.tok.encode_plain(text);
        if let Some(b) = base.tok.bos() {
            ids.insert(0, b);
        }
        let run = |m: &Model| {
            let mut s = m.new_session(256);
            m.forward_batch(&mut s, &ids, 0, true);
            s.logits.clone()
        };
        let (lb, ll, lh, lz) = (run(&base), run(&lora), run(&half), run(&zero));
        let lp = |l: &[f32]| top(l, l.len().min(50));
        let (tb, tl) = (lp(&lb), lp(&ll));
        let shift = |a: &[f32], b: &[f32]| {
            let (ma, mb) = (a.iter().cloned().fold(f32::NEG_INFINITY, f32::max), b.iter().cloned().fold(f32::NEG_INFINITY, f32::max));
            let (la, lb2) = (ma + a.iter().map(|&x| (x - ma).exp()).sum::<f32>().ln(), mb + b.iter().map(|&x| (x - mb).exp()).sum::<f32>().ln());
            // mean |change of logprob| over the base's top 20 tokens
            let t = top(a, 20);
            t.iter().map(|(i, _)| ((a[*i] - la) - (b[*i] - lb2)).abs()).sum::<f32>() / t.len() as f32
        };
        eprintln!("{text:?}\n  base top3 {:?}\n  lora top3 {:?}\n  mean |dlogprob| base->lora(1.0) = {:.3}, base->lora(0.5) = {:.3}", &tb[..3], &tl[..3], shift(&lb, &ll), shift(&lb, &lh));
        assert!(lz.iter().map(|x| x.to_bits()).eq(lb.iter().map(|x| x.to_bits())), "scale 0 is not identical to the base");
        assert!(shift(&lb, &ll) > 0.02, "the adapter changed nothing visible");
        assert!(shift(&lb, &lh) < shift(&lb, &ll), "half the strength should move the logits less");
        assert!(ll.iter().all(|x| x.is_finite()));
    }
    // 2. text: coherent, different from the base, and the same with scale 0
    let msgs = [crate::engine::ChatMsg { role: "user".into(), content: "Write a short story, in a few sentences, about a lighthouse keeper who finds a message in a bottle.".into() }];
    let prompt = base.tok.chat_prompt(&msgs);
    let (tb, ib) = greedy_text(&base, &prompt, 90);
    let (tl, il) = greedy_text(&lora, &prompt, 90);
    let (tz, iz) = greedy_text(&zero, &prompt, 90);
    eprintln!("--- base ---\n{tb}\n--- adapter (scale 1.0) ---\n{tl}\n--- adapter scale 0 ---\n{tz}\n---");
    assert_eq!(iz, ib, "scale 0 must give the base's text");
    assert_ne!(il, ib, "the adapter must change the text");
    assert!(tl.chars().filter(|c| c.is_alphabetic()).count() > 100 && !tl.contains('\u{fffd}'), "the adapter's text is not coherent text");
    // 3. batched prefill and token by token agree with the adapter on the real model too
    let mut ids = prompt.clone();
    ids.truncate(60);
    let mut a = lora.new_session(128);
    lora.forward_batch(&mut a, &ids, 0, true);
    let mut b = lora.new_session(128);
    for (i, &t) in ids.iter().enumerate() {
        lora.forward(&mut b, t, i, i + 1 == ids.len());
    }
    assert!(a.logits.iter().map(|x| x.to_bits()).eq(b.logits.iter().map(|x| x.to_bits())), "real model: batch != token by token with the adapter");
    assert_eq!(kv_bytes(&a, ids.len()).len(), kv_bytes(&b, ids.len()).len());
    eprintln!("real model: batched prefill is bit-identical to token by token with the adapter ({} tokens)", ids.len());
}

/// Speed and memory of an active adapter: base and adapter alternate, 3 rounds, in one process. Run on a cool machine, nothing else open.
///   BURITI_TEST_MODEL=... BURITI_TEST_LORA=... BURITI_DIAG=1 cargo test bench_lora -- --ignored --nocapture
#[test]
#[ignore]
fn bench_lora() {
    let Some((mp, ap)) = real_files() else { return eprintln!("BURITI_TEST_MODEL / BURITI_TEST_LORA not set") };
    let base = Model::load(&mp).unwrap();
    let mut lora = Model::load(&mp).unwrap();
    assert!(lora.attach_lora(&[(ap, 1.0)]).is_empty());
    eprintln!("adapter memory: {:.1} MB (f32 matrices)", lora.lora_memory_bytes() as f64 / 1e6);
    let prompt: Vec<u32> = (0..192u32).map(|i| 1000 + (i * 37) % 5000).collect();
    let (n_gen, mut rows) = (48usize, Vec::new());
    for round in 0..3 {
        for (name, m) in [("base", &base), ("lora", &lora)] {
            let mut s = m.new_session(prompt.len() + n_gen + 8);
            let t0 = std::time::Instant::now();
            let mut i = 0;
            while i < prompt.len() {
                let end = (i + 32).min(prompt.len());
                m.forward_batch(&mut s, &prompt[i..end], i, end == prompt.len());
                i = end;
            }
            let pre = prompt.len() as f64 / t0.elapsed().as_secs_f64();
            let t1 = std::time::Instant::now();
            let mut pos = prompt.len();
            for _ in 0..n_gen {
                let next = top(&s.logits, 1)[0].0 as u32;
                m.forward(&mut s, next, pos, true);
                pos += 1;
            }
            let gen = n_gen as f64 / t1.elapsed().as_secs_f64();
            eprintln!("round {round} {name}: prefill {pre:.1} tok/s, generation {gen:.2} tok/s");
            rows.push((name, pre, gen));
        }
    }
    let med = |name: &str, f: fn(&(&str, f64, f64)) -> f64| {
        let mut v: Vec<f64> = rows.iter().filter(|r| r.0 == name).map(f).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };
    let (bp, lp, bg, lg) = (med("base", |r| r.1), med("lora", |r| r.1), med("base", |r| r.2), med("lora", |r| r.2));
    eprintln!("MEDIANS prefill base {bp:.1} / lora {lp:.1} tok/s ({:.1}%); generation base {bg:.2} / lora {lg:.2} tok/s ({:.1}%)", lp / bp * 100.0, lg / bg * 100.0);
}
