//! No-change guard for the GGUF path (MLX/HF project, DESIGN 1.4, the D127 method). The hashes below were recorded from the
//! code as it was BEFORE the in-memory GGUF container (`Backing`) and the `Model::from_gguf` split existed. After any
//! refactor of `gguf.rs` / `model.rs` loading, the same tiny models must give the same final logits and the same KV bytes.
//!
//! Tiny synthetic 2-layer models (see `lora_tests`): arch `llama` (adjacent-pair RoPE) and `qwen2` (NeoX RoPE), projections in
//! F32, F16, BF16, Q8_0, Q4_0, Q5_0 and Q4_1 (the format MLX 4-bit maps to; also used for the tied embedding), repack on and off.
//! Not covered here: Q4_K/Q6_K (the tiny width 64 is not a multiple of 256; `repack` tests cover them) and the real
//! models. The hashes are for x86-64 with AVX2/FMA/F16C only (another instruction set may sum in another order); the test
//! skips elsewhere. The recorded numbers must NEVER be edited to make a failing refactor pass: they are the reference.

use super::lora_tests::{base_weights, bpe_vocab, encode, fnv, prompt, run_hash, vocab_size, write_gguf, Tn, BF16, E, F16, F32, FF, H, HD, KVH, L, Q8_0};
use super::new_arch_tests::{tmp_path, W};
use super::*;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Gt {
    F32,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q5_0,
    Q4_1,
    MXFP4,
}

impl Gt {
    pub(crate) fn id(self) -> u32 {
        match self {
            Gt::F32 => F32,
            Gt::F16 => F16,
            Gt::BF16 => BF16,
            Gt::Q8_0 => Q8_0,
            Gt::Q4_0 => Dtype::Q4_0.ggml_id(),
            Gt::Q5_0 => Dtype::Q5_0.ggml_id(),
            Gt::Q4_1 => Dtype::Q4_1.ggml_id(),
            Gt::MXFP4 => Dtype::MXFP4.ggml_id(),
        }
    }
}

/// Q4_1 as the engine lays it out: `d f16 | m f16 | 16 bytes`, low nibble = element j, high nibble = element j + 16; value = d*q + m.
pub(crate) fn encode_q4_1(vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 32, 0);
    let mut b = Vec::new();
    for blk in vals.chunks(32) {
        let (mn, mx) = blk.iter().fold((f32::MAX, f32::MIN), |(a, z), v| (a.min(*v), z.max(*v)));
        let d = (mx - mn) / 15.0;
        let id = if d == 0.0 { 0.0 } else { 1.0 / d };
        b.extend(crate::native::f16::f32_to_f16(d).to_le_bytes());
        b.extend(crate::native::f16::f32_to_f16(mn).to_le_bytes());
        let q = |v: f32| ((v - mn) * id).round().clamp(0.0, 15.0) as u8;
        for j in 0..16 {
            b.push(q(blk[j]) | (q(blk[16 + j]) << 4));
        }
    }
    b
}

pub(crate) fn encode_gt(t: Gt, vals: &[f32], cols: usize) -> Vec<u8> {
    match t {
        Gt::F32 | Gt::F16 | Gt::BF16 | Gt::Q8_0 => encode(t.id(), vals, cols),
        Gt::Q4_1 => encode_q4_1(vals),
        Gt::MXFP4 => super::mxfp4_tests::encode_mxfp4(vals),
        Gt::Q4_0 | Gt::Q5_0 => {
            let d = if matches!(t, Gt::Q4_0) { Dtype::Q4_0 } else { Dtype::Q5_0 };
            let mut out = vec![0u8; vals.len() / 32 * d.block().1];
            crate::quantize::kernels::quantize_row(d, vals, &mut out);
            out
        }
    }
}

/// Like `lora_tests::write_base` for any `Gt`; `quant_embd` quantizes `token_embd.weight` too (tied head, as in an MLX file).
pub(crate) fn write_model(weights: &[(String, usize, usize, Vec<f32>)], ty: Gt, quant_embd: bool, arch: &str, path: &std::path::Path) {
    let mut h = W::default();
    h.str("general.architecture", arch);
    let k = |s: &str| format!("{arch}.{s}");
    h.u32(&k("block_count"), L as u32);
    h.u32(&k("context_length"), 512);
    h.u32(&k("embedding_length"), E as u32);
    h.u32(&k("feed_forward_length"), FF as u32);
    h.u32(&k("attention.head_count"), H as u32);
    h.u32(&k("attention.head_count_kv"), KVH as u32);
    h.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
    h.f32(&k("rope.freq_base"), 10000.0);
    bpe_vocab(&mut h, arch);
    let ts: Vec<Tn> = weights
        .iter()
        .map(|(n, r, c, v)| {
            let proj = n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm");
            let t = if proj || (quant_embd && n == "token_embd.weight") { ty } else { Gt::F32 };
            let dims = if *r == 1 && n.contains("norm") { vec![*c] } else { vec![*c, *r] };
            Tn { name: n.clone(), dims, ty: t.id(), data: encode_gt(t, v, *c) }
        })
        .collect();
    write_gguf(&h, &ts, path);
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

/// `(name, arch, type, quantized embedding, repack)` and the recorded `(logits hash, KV hash)`.
type Case = (&'static str, &'static str, Gt, bool, bool, u64, u64);

const CASES: &[Case] = &[
    // re-recorded in a69 (D529): F32 matrices are added with eight accumulators. Only cases with an F32 matrix changed (here the table of the words, so the
    // logits; the KV cache only of the two f32 models); the two with a quantized table kept their values.
    // the first one is the D127 golden (lora_tests.rs): it must equal GOLDEN_LOGITS / GOLDEN_KV there
    ("llama-q8_0-repack", "llama", Gt::Q8_0, false, true, 0xc63c01103d3396c1, 0x08fb207e2987bd15),
    ("llama-q8_0-norepack", "llama", Gt::Q8_0, false, false, 0x24df6160a40dac66, 0x0303b7d1f8134348),
    ("qwen2-q8_0-repack", "qwen2", Gt::Q8_0, false, true, 0xf249f77d3ee3ab79, 0x2298e2d9c5545ea6),
    ("llama-f32", "llama", Gt::F32, false, false, 0x35a9feaf08571096, 0x630541b89aa99017),
    ("qwen2-f32", "qwen2", Gt::F32, false, false, 0xa7c245c0a3b2f35b, 0xa4d81c252ad7d81b),
    ("llama-f16", "llama", Gt::F16, false, false, 0x280f11b9c19d020d, 0xdc3d0654c4ce77ba),
    ("qwen2-f16", "qwen2", Gt::F16, false, false, 0x53ef0a8de6eb4905, 0xb8e302a3c889131a),
    ("llama-bf16", "llama", Gt::BF16, false, false, 0x45c99d1237d83c07, 0xc49af9f4fcdb61fa),
    ("qwen2-bf16", "qwen2", Gt::BF16, false, false, 0x86d2b8282c0364ab, 0xc0ccac83d3697506),
    ("llama-q4_0-repack", "llama", Gt::Q4_0, false, true, 0x5b948e482d863add, 0x5738a4ec8ba1125d),
    ("llama-q4_0-norepack", "llama", Gt::Q4_0, false, false, 0xbf8f29e0eb80c834, 0x4286aca00c831e46),
    ("llama-q5_0-repack", "llama", Gt::Q5_0, false, true, 0x4afedcaa4e594e27, 0x931426629b23f56c),
    ("llama-q4_1", "llama", Gt::Q4_1, false, true, 0x41fe88537a0f31a7, 0x5df4283f989c140d),
    ("qwen2-q4_1-embd", "qwen2", Gt::Q4_1, true, false, 0x7a547c04f393eb42, 0x5e25701edb21f959),
    ("llama-q4_1-embd", "llama", Gt::Q4_1, true, true, 0x04a5cee0d842d4f9, 0x70dbfb5407dd138c),
];

fn run_case(arch: &str, ty: Gt, quant_embd: bool, repack: bool) -> (u64, u64) {
    let w = base_weights(arch, 0x1234_5678);
    let path = tmp_path("golden2");
    write_model(&w, ty, quant_embd, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    let r = run_hash(&m, &prompt());
    std::fs::remove_file(&path).ok();
    r
}

#[test]
fn golden_hashes_of_the_gguf_path_are_unchanged() {
    if !avx2_fma() {
        eprintln!("skipped: the recorded hashes are for the AVX2/FMA kernels");
        return;
    }
    // D-entry (CI 2026-12-05): the RoPE table comes from the system libm (`sin_cos`), and glibc (Linux) differs from the
    // MinGW one the goldens were recorded with. Where the table hash differs from the recorded one, the cases in
    // LIBM_SENSITIVE (f32 weights: nothing hides the last-bit difference; seen on Linux x86-64, EPYC 9V74) may differ; the
    // other cases stay exact everywhere, and with a table equal to the recorded one nothing is excused.
    // the f64 table of the diagnostic switch differs too: with it this machine imitates another libm
    let libm_differs = rope_table_hash() != RECORDED_ROPE_TABLE || std::env::var("BURITI_ROPE_F64").is_ok_and(|v| v == "1");
    let mut bad = Vec::new();
    for &(name, arch, ty, qe, repack, gl, gk) in CASES {
        let (l, k) = run_case(arch, ty, qe, repack);
        eprintln!("GOLDEN {name} logits={l:#018x} kv={k:#018x}");
        if (l, k) != (gl, gk) {
            if libm_differs && LIBM_SENSITIVE.contains(&name) {
                eprintln!("GOLDEN-NOTE {name}: differs, excused because this platform's sin/cos table differs from the recorded one");
            } else {
                bad.push(name);
            }
        }
    }
    assert!(bad.is_empty(), "the GGUF load/forward path changed (or the hashes are not recorded yet): {bad:?}");
}

/// FNV of the RoPE sin/cos table of the tiny llama model, recorded on Windows (MinGW libm), `golden_stage_hashes` line 2.
const RECORDED_ROPE_TABLE: u64 = 0x313b896c13f77294;
/// `qwen2-f32` since a69: with the eight accumulators its result shows a last-bit difference of the table (Linux x86-64, CI of 0.9.6; the same single case fails on
/// Windows with `BURITI_ROPE_F64=1`, which changes only the table).
const LIBM_SENSITIVE: &[&str] = &["llama-f32", "qwen2-f32"];

fn rope_table_hash() -> u64 {
    let w = base_weights("llama", 0x1234_5678);
    let path = tmp_path("golden-rope");
    write_model(&w, Gt::F32, false, "llama", &path);
    let m = Model::load_with(&path, false).unwrap();
    std::fs::remove_file(&path).ok();
    let (n, half, inv) = (prompt().len(), m.cfg.n_rot / 2, m.inv_global(128));
    let mut cs = Vec::new();
    for i in 0..n {
        for j in 0..half {
            let (s1, c1) = (i as f32 * inv[j]).sin_cos();
            cs.push(s1.to_bits());
            cs.push(c1.to_bits());
        }
    }
    fnv(cs, 0xcbf29ce484222325u64)
}

/// DIAGNOSTIC ONLY, never asserts: prints a hash of every stage of the tiny F32 models (the frequencies and the sin/cos table of
/// RoPE, the embedding rows, the K and V cache of each layer, the logits). Run it on two machines and compare the lines: the first
/// stage that differs is where the two platforms start to disagree (the golden test only says that the end result differs).
/// `cargo test golden_stage_hashes -- --ignored --nocapture`; CI runs it as the `golden_stages` phase of ci.yml.
#[test]
#[ignore = "diagnostic: prints stage hashes for a platform comparison"]
fn golden_stage_hashes() {
    for (name, arch, ty) in [("llama-f32", "llama", Gt::F32), ("qwen2-f32", "qwen2", Gt::F32), ("llama-f16", "llama", Gt::F16)] {
        let w = base_weights(arch, 0x1234_5678);
        let path = tmp_path("golden-stages");
        write_model(&w, ty, false, arch, &path);
        let m = Model::load_with(&path, false).unwrap();
        let toks = prompt();
        let n = toks.len();
        let h0 = 0xcbf29ce484222325u64;
        let line = |what: &str, h: u64| eprintln!("STAGE {name} {what} {h:#018x}");
        line("inv_freq", fnv(m.inv_freq.iter().map(|x| x.to_bits()), h0));
        let half = m.cfg.n_rot / 2;
        let inv = m.inv_global(128);
        let mut cs = Vec::new();
        for i in 0..n {
            for j in 0..half {
                let (s1, c1) = (i as f32 * inv[j]).sin_cos();
                cs.push(s1.to_bits());
                cs.push(c1.to_bits());
            }
        }
        line("sin_cos_table", fnv(cs, h0));
        let mm = &m.gguf.mmap[..];
        let mut emb = Vec::new();
        for &t in &toks {
            let mut row = vec![0f32; m.cfg.n_embd];
            dequant_row(m.embd.dtype, m.embd.row(mm, t as usize), &mut row);
            emb.extend(row.iter().map(|x| x.to_bits()));
        }
        line("embedding_rows", fnv(emb, h0));
        let mut s = m.new_session(128);
        m.forward_batch(&mut s, &toks, 0, true);
        let (k, v) = s.kv();
        for l in 0..k.len() {
            line(&format!("layer{l}.k"), fnv(k[l][..n * KVH * HD].iter().map(|x| *x as u32), h0));
            line(&format!("layer{l}.v"), fnv(v[l][..n * KVH * HD].iter().map(|x| *x as u32), h0));
        }
        line("logits", fnv(s.logits.iter().map(|x| x.to_bits()), h0));
        std::fs::remove_file(&path).ok();
    }
}

/// A GGUF read from a file and the same bytes held in memory (`Backing::Owned` through `Gguf::from_parts`) must give the
/// same model: this proves the container and the `Model::from_gguf` split on every tensor type of the tiny models.
#[test]
fn owned_backing_equals_mapped_file() {
    for &(name, arch, ty, qe, repack, _, _) in CASES {
        let w = base_weights(arch, 0x1234_5678);
        let path = tmp_path("owned");
        write_model(&w, ty, qe, arch, &path);
        let mapped = Model::load_with(&path, repack).unwrap();
        let g = Gguf::open(&path).unwrap();
        assert!(g.mmap.is_map());
        let owned = Gguf::from_parts(g.meta.clone(), g.tensors.clone(), std::fs::read(&path).unwrap());
        std::fs::remove_file(&path).ok();
        assert!(!owned.mmap.is_map());
        let m = Model::from_gguf(owned, repack).unwrap();
        assert_eq!(run_hash(&m, &prompt()), run_hash(&mapped, &prompt()), "{name}");
        assert_eq!(m.cfg.n_vocab, vocab_size(arch));
    }
}
