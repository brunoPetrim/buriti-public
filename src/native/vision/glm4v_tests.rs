//! GLM-OCR tower tests: a tiny synthetic `glm4v` mmproj written here, an independent naive f64 reference, and planted defects
//! that must change the result (tests with teeth). Real-file tests are `#[ignore]` (`BURITI_GLM_MMPROJ`).

use super::{
    glm4v::{self, Bug, GlmMmproj},
    tests::{enc_f32, tmp_file, Builder, Kv, Rng},
};
use crate::native::{gguf::Dtype, quant::dequant_row};

const PATCH: usize = 4;
const N: usize = 32;
const NH: usize = 4;
const D: usize = N / NH;
const FF: usize = 48;
const NL: usize = 2;
const PD: usize = 24;
const HID: usize = 40;

fn tiny(seed: u64) -> Builder {
    let mut r = Rng(seed);
    let kvs = vec![
        ("general.architecture".to_string(), Kv::S("clip")),
        ("clip.has_vision_encoder".into(), Kv::B(true)),
        ("clip.projector_type".into(), Kv::S("glm4v")),
        ("clip.use_silu".into(), Kv::B(true)),
        ("clip.vision.image_size".into(), Kv::U32(16)),
        ("clip.vision.patch_size".into(), Kv::U32(PATCH as u32)),
        ("clip.vision.embedding_length".into(), Kv::U32(N as u32)),
        ("clip.vision.feed_forward_length".into(), Kv::U32(FF as u32)),
        ("clip.vision.block_count".into(), Kv::U32(NL as u32)),
        ("clip.vision.attention.head_count".into(), Kv::U32(NH as u32)),
        ("clip.vision.projection_dim".into(), Kv::U32(PD as u32)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Kv::F32(1e-5)),
        ("clip.vision.image_mean".into(), Kv::Arr3(0.45)),
        ("clip.vision.image_std".into(), Kv::Arr3(0.27)),
    ];
    let mut t: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
    let put = |t: &mut Vec<(String, Vec<usize>, u32, Vec<u8>)>, name: &str, dims: Vec<usize>, v: Vec<f32>| t.push((name.to_string(), dims, 0, enc_f32(&v)));
    let kdim = 3 * PATCH * PATCH;
    put(&mut t, "v.patch_embd.weight", vec![PATCH, PATCH, 3, N], r.vec(N * kdim, 1.0 / (kdim as f32).sqrt()));
    put(&mut t, "v.patch_embd.weight.1", vec![PATCH, PATCH, 3, N], r.vec(N * kdim, 1.0 / (kdim as f32).sqrt()));
    put(&mut t, "v.patch_embd.bias", vec![N], r.vec(N, 0.1));
    let gain = |r: &mut Rng, n: usize| -> Vec<f32> { r.vec(n, 0.2).iter().map(|x| 1.0 + x).collect() };
    for il in 0..NL {
        let nm = |s: &str| format!("v.blk.{il}.{s}");
        put(&mut t, &nm("ln1.weight"), vec![N], gain(&mut r, N));
        put(&mut t, &nm("attn_qkv.weight"), vec![N, 3 * N], r.vec(3 * N * N, 1.0 / (N as f32).sqrt()));
        put(&mut t, &nm("attn_qkv.bias"), vec![3 * N], r.vec(3 * N, 0.1));
        put(&mut t, &nm("attn_q_norm.weight"), vec![D], gain(&mut r, D));
        put(&mut t, &nm("attn_k_norm.weight"), vec![D], gain(&mut r, D));
        put(&mut t, &nm("attn_out.weight"), vec![N, N], r.vec(N * N, 1.0 / (N as f32).sqrt()));
        put(&mut t, &nm("attn_out.bias"), vec![N], r.vec(N, 0.1));
        put(&mut t, &nm("ln2.weight"), vec![N], gain(&mut r, N));
        for (n, rows, cols) in [("ffn_gate", FF, N), ("ffn_up", FF, N), ("ffn_down", N, FF)] {
            put(&mut t, &nm(&format!("{n}.weight")), vec![cols, rows], r.vec(rows * cols, 1.0 / (cols as f32).sqrt()));
            put(&mut t, &nm(&format!("{n}.bias")), vec![rows], r.vec(rows, 0.1));
        }
    }
    put(&mut t, "v.post_ln.weight", vec![N], gain(&mut r, N));
    put(&mut t, "mm.patch_merger.weight", vec![2, 2, N, PD], r.vec(PD * 4 * N, 1.0 / ((4 * N) as f32).sqrt()));
    put(&mut t, "mm.patch_merger.bias", vec![PD], r.vec(PD, 0.1));
    put(&mut t, "mm.model.fc.weight", vec![PD, PD], r.vec(PD * PD, 1.0 / (PD as f32).sqrt()));
    put(&mut t, "mm.post_norm.weight", vec![PD], gain(&mut r, PD));
    put(&mut t, "mm.post_norm.bias", vec![PD], r.vec(PD, 0.2));
    put(&mut t, "mm.up.weight", vec![PD, HID], r.vec(HID * PD, 1.0 / (PD as f32).sqrt()));
    put(&mut t, "mm.gate.weight", vec![PD, HID], r.vec(HID * PD, 1.0 / (PD as f32).sqrt()));
    put(&mut t, "mm.down.weight", vec![HID, PD], r.vec(PD * HID, 1.0 / (HID as f32).sqrt()));
    Builder { kvs, tensors: t }
}

fn load(b: &Builder) -> Result<GlmMmproj, String> {
    let p = tmp_file(&b.build());
    let r = GlmMmproj::open(&p);
    let _ = std::fs::remove_file(&p);
    r
}

fn image(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    (0..w * h * 3).map(|_| ((r.next() * 0.5 + 0.5) * 255.0) as u8).collect()
}

// ---------------------------------------------------------------- naive f64 reference (independent of gemm / rope_table)

fn mat_f64(m: &GlmMmproj, l: &super::mmproj::Linear) -> (Vec<f64>, Vec<f64>, usize, usize) {
    let (rows, cols) = (l.w.rows, l.w.cols);
    let mut w = vec![0f32; rows * cols];
    let (be, bb) = l.w.dtype.block();
    let rb = cols / be * bb;
    for o in 0..rows {
        dequant_row(l.w.dtype, &m.bytes(&l.w)[o * rb..(o + 1) * rb], &mut w[o * cols..(o + 1) * cols]);
    }
    (w.iter().map(|&v| v as f64).collect(), l.b.as_ref().map_or(vec![0.0; rows], |b| b.iter().map(|&v| v as f64).collect()), rows, cols)
}

fn lin_f64(m: &GlmMmproj, l: &super::mmproj::Linear, x: &[f64], n: usize) -> Vec<f64> {
    let (w, b, rows, cols) = mat_f64(m, l);
    let mut out = vec![0f64; n * rows];
    for t in 0..n {
        for o in 0..rows {
            out[t * rows + o] = b[o] + (0..cols).map(|k| w[o * cols + k] * x[t * cols + k]).sum::<f64>();
        }
    }
    out
}

fn rms_f64(x: &[f64], w: &[f32], eps: f64) -> Vec<f64> {
    let g = w.len();
    x.chunks(g)
        .flat_map(|c| {
            let s = 1.0 / (c.iter().map(|v| v * v).sum::<f64>() / g as f64 + eps).sqrt();
            c.iter().zip(w).map(|(v, &w)| v * s * w as f64).collect::<Vec<_>>()
        })
        .collect()
}

fn erf(x: f64) -> f64 {
    // Maclaurin series, fine for the |x| < 4 that the tiny model produces; saturates beyond
    if x.abs() > 5.0 {
        return x.signum();
    }
    let (mut term, mut sum) = (x, x);
    for n in 1..200 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

fn gated_f64(m: &GlmMmproj, g: &super::mmproj::Linear, u: &super::mmproj::Linear, d: &super::mmproj::Linear, x: &[f64], n: usize) -> Vec<f64> {
    let gv = lin_f64(m, g, x, n);
    let uv = lin_f64(m, u, x, n);
    let h: Vec<f64> = gv.iter().zip(&uv).map(|(a, b)| silu(*a) * b).collect();
    lin_f64(m, d, &h, n)
}

/// `n_tokens x proj_dim`, straight from the definition: patches in 2x2 block order, rotary pairs by the formula.
fn reference(m: &GlmMmproj, rgb: &[u8], w: usize, h: usize) -> Vec<f64> {
    let hp = &m.hp;
    let (gw, gh) = (w / PATCH, h / PATCH);
    let mut order = Vec::new();
    for ty in 0..gh / 2 {
        for tx in 0..gw / 2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    order.push((ty * 2 + dy, tx * 2 + dx));
                }
            }
        }
    }
    let np = order.len();
    let k = 3 * PATCH * PATCH;
    let patch: Vec<f64> = m.patch_w.chunks(4).map(|b| f32::from_le_bytes(b.try_into().unwrap()) as f64).collect();
    let mut x = vec![0f64; np * N];
    for (t, &(py, px)) in order.iter().enumerate() {
        for o in 0..N {
            let mut s = m.patch_b[o] as f64;
            for c in 0..3 {
                for ky in 0..PATCH {
                    for kx in 0..PATCH {
                        let v = rgb[((py * PATCH + ky) * w + px * PATCH + kx) * 3 + c] as f64 / 255.0;
                        s += patch[o * k + (c * PATCH + ky) * PATCH + kx] * (v - hp.mean[c] as f64) / hp.std[c] as f64;
                    }
                }
            }
            x[t * N + o] = s;
        }
    }
    let eps = hp.eps as f64;
    for l in &m.layers {
        let qkv = lin_f64(m, &l.qkv, &rms_f64(&x, &l.ln1, eps), np);
        let mut q: Vec<f64> = (0..np).flat_map(|t| qkv[t * 3 * N..t * 3 * N + N].to_vec()).collect();
        let mut kk: Vec<f64> = (0..np).flat_map(|t| qkv[t * 3 * N + N..t * 3 * N + 2 * N].to_vec()).collect();
        let v: Vec<f64> = (0..np).flat_map(|t| qkv[t * 3 * N + 2 * N..t * 3 * N + 3 * N].to_vec()).collect();
        q = rms_f64(&q, &l.q_norm, eps);
        kk = rms_f64(&kk, &l.k_norm, eps);
        for t in 0..np {
            let (y, xx) = order[t];
            for hd in 0..NH {
                for i in 0..D / 2 {
                    let quarter = D / 4;
                    let pos = if i < quarter { y } else { xx } as f64;
                    let ang = pos * 10000f64.powf(-((i % quarter) as f64) / quarter as f64);
                    let (s, c) = ang.sin_cos();
                    for vv in [&mut q, &mut kk] {
                        let (a, b) = (vv[t * N + hd * D + i], vv[t * N + hd * D + i + D / 2]);
                        vv[t * N + hd * D + i] = a * c - b * s;
                        vv[t * N + hd * D + i + D / 2] = a * s + b * c;
                    }
                }
            }
        }
        let mut att = vec![0f64; np * N];
        for hd in 0..NH {
            for t in 0..np {
                let sc: Vec<f64> = (0..np).map(|u| (0..D).map(|i| q[t * N + hd * D + i] * kk[u * N + hd * D + i]).sum::<f64>() / (D as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for i in 0..D {
                    att[t * N + hd * D + i] = (0..np).map(|u| e[u] / z * v[u * N + hd * D + i]).sum();
                }
            }
        }
        let o = lin_f64(m, &l.o, &att, np);
        x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        let f = gated_f64(m, &l.gate, &l.up, &l.down, &rms_f64(&x, &l.ln2, eps), np);
        x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
    }
    let normed = rms_f64(&x, &m.post_ln, eps);
    let nt = np / 4;
    let mw: Vec<f32> = {
        let mut w = vec![0f32; PD * 4 * N];
        for o in 0..PD {
            dequant_row(Dtype::F32, &m.bytes(&m.merger.w)[o * 4 * N * 4..(o + 1) * 4 * N * 4], &mut w[o * 4 * N..(o + 1) * 4 * N]);
        }
        w
    };
    let mut merged = vec![0f64; nt * PD];
    for t in 0..nt {
        for o in 0..PD {
            let mut s = m.merger.b.as_ref().unwrap()[o] as f64;
            for c in 0..N {
                for dy in 0..2 {
                    for dx in 0..2 {
                        // kernel element [out o][channel c][ky = dy][kx = dx]
                        s += mw[((o * N + c) * 2 + dy) * 2 + dx] as f64 * normed[(t * 4 + dy * 2 + dx) * N + c];
                    }
                }
            }
            merged[t * PD + o] = s;
        }
    }
    let cur = lin_f64(m, &m.fc, &merged, nt);
    let ln: Vec<f64> = cur
        .chunks(PD)
        .flat_map(|c| {
            let mean = c.iter().sum::<f64>() / PD as f64;
            let var = c.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / PD as f64;
            c.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * m.post_norm.w[i] as f64 + m.post_norm.b[i] as f64).collect::<Vec<_>>()
        })
        .collect();
    let ge: Vec<f64> = ln.iter().map(|&v| 0.5 * v * (1.0 + erf(v / std::f64::consts::SQRT_2))).collect();
    gated_f64(m, &m.mm_gate, &m.mm_up, &m.mm_down, &ge, nt)
}

fn max_rel(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-6);
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - y).abs())) / scale
}

const TOL: f64 = 5e-4;

#[test]
fn tower_matches_the_float_reference() {
    let m = load(&tiny(7)).unwrap();
    assert_eq!((m.hp.patch, m.factor(), m.out_dim()), (PATCH, 2 * PATCH, PD));
    // 24 x 16 pixels: 6 x 4 patches, 3 x 2 image tokens; and a square one
    for (w, h, seed) in [(24usize, 16usize, 1u64), (16, 16, 2), (8, 32, 3)] {
        let rgb = image(w, h, seed);
        let got = glm4v::encode(&m, &rgb, w, h, None).unwrap();
        assert_eq!(got.len(), (w / 8) * (h / 8) * PD);
        let want = reference(&m, &rgb, w, h);
        let e = max_rel(&got, &want);
        assert!(e < TOL, "{w}x{h}: relative error {e:e}");
    }
}

#[test]
fn planted_defects_change_the_result() {
    let m = load(&tiny(11)).unwrap();
    let (w, h) = (24, 16);
    let rgb = image(w, h, 5);
    let want = reference(&m, &rgb, w, h);
    let clean = max_rel(&glm4v::encode(&m, &rgb, w, h, None).unwrap(), &want);
    assert!(clean < TOL);
    for bug in [Bug::NoQkNorm, Bug::NoRope, Bug::MergerSwapped, Bug::RasterOrder, Bug::TanhGelu] {
        let got = glm4v::encode_with(&m, &rgb, w, h, None, bug).unwrap();
        let e = max_rel(&got, &want);
        assert!(e > 10.0 * clean.max(1e-6), "{bug:?}: the reference test would not notice this defect (error {e:e}, clean error {clean:e})");
    }
}

#[test]
fn deterministic_and_sizes_are_checked() {
    let m = load(&tiny(3)).unwrap();
    let rgb = image(16, 16, 9);
    assert_eq!(glm4v::encode(&m, &rgb, 16, 16, None).unwrap(), glm4v::encode(&m, &rgb, 16, 16, None).unwrap());
    // not a multiple of patch*2, wrong buffer size, cancelled
    assert!(glm4v::encode(&m, &image(12, 16, 1), 12, 16, None).is_err());
    assert!(glm4v::encode(&m, &rgb[..100], 16, 16, None).is_err());
    assert!(glm4v::encode(&m, &rgb, 16, 16, Some(&|| true)).is_err());
    // the advertised size rule: factor 8, between 8 and 4096 tokens, never more than half of the context
    let r = m.fit_rule(2048, 4, None);
    assert_eq!((r.factor, r.min_pixels, r.max_pixels), (8, 8 * 64, 1024 * 64));
    assert_eq!(m.fit_rule(100, 4, None).max_pixels, 50 * 64);
}

#[test]
fn loader_refuses_what_it_does_not_implement() {
    // learned position table, wrong activation, wrong projector, missing tensor
    let mut b = tiny(1);
    b.tensors.push(("v.position_embd.weight".into(), vec![N, 4], 0, enc_f32(&vec![0.0; N * 4])));
    assert!(load(&b).unwrap_err().contains("position"));
    let mut b = tiny(1);
    b.kvs.retain(|(k, _)| k != "clip.use_silu");
    assert!(load(&b).unwrap_err().contains("SiLU"));
    let mut b = tiny(1);
    for (k, v) in b.kvs.iter_mut() {
        if k == "clip.projector_type" {
            *v = Kv::S("idefics3");
        }
    }
    assert!(load(&b).is_err());
    let mut b = tiny(1);
    b.tensors.retain(|(n, ..)| n != "mm.gate.weight");
    assert!(load(&b).unwrap_err().contains("mm.gate.weight"));
    // a merger of the wrong shape is refused
    let mut b = tiny(1);
    for t in b.tensors.iter_mut() {
        if t.0 == "mm.patch_merger.weight" {
            t.1 = vec![3, 3, N, PD];
        }
    }
    assert!(load(&b).is_err());
}

/// Real GLM-OCR encoder: shape, finiteness, determinism. `BURITI_GLM_MMPROJ=...mmproj-GLM-OCR-Q8_0.gguf`.
#[test]
#[ignore]
fn real_glm_encode() {
    let p = std::env::var("BURITI_GLM_MMPROJ").expect("BURITI_GLM_MMPROJ");
    let m = GlmMmproj::open(std::path::Path::new(&p)).unwrap();
    println!("{:?} layers {}", m.hp, m.layers.len());
    let (w, h) = (112usize, 84usize);
    let rgb = image(w, h, 4);
    let t = std::time::Instant::now();
    let a = glm4v::encode(&m, &rgb, w, h, None).unwrap();
    println!("encode {w}x{h}: {} tokens in {:.1?}", a.len() / m.out_dim(), t.elapsed());
    assert_eq!(a.len(), (w / 28) * (h / 28) * m.out_dim());
    assert_eq!(a, glm4v::encode(&m, &rgb, w, h, None).unwrap());
}

/// GLM-OCR end to end on the real files with the PNG/JPEG decoder of this repository and mtmd's preprocessing for this projector
/// (`calc_size_preserved_ratio` with align 28, 8..=BURITI tokens, bicubic Pillow-style resize with black PAD_CEIL, normalisation of the
/// file). `BURITI_GLM_MMPROJ`, `BURITI_GLM_LM`, `BURITI_TEST_IMGFILE`, `BURITI_GLM_Q` (default "Text Recognition:"),
/// `BURITI_TEST_CTX` (context used for the size rule, default 4096), `BURITI_TEST_GREEDY`, `BURITI_GLM_OUT` (folder for `emb.bin`).
/// Prints `IMAGE`, `SIZE`, `TEMPLATE`, `NTOK`, `IDS`, `EMBSTAT`, `TOP`, `GREEDY_IDS`, `GREEDY_TEXT`. Used by `tools/compare-glm-ocr.ps1`.
#[test]
#[ignore]
fn dump_glm_ocr() {
    use crate::{
        engine::ChatMsg,
        image::ChatImage,
        native::{model::Model, tokenizer::IMAGE_MARKER},
    };
    let mm = GlmMmproj::open(std::path::Path::new(&std::env::var("BURITI_GLM_MMPROJ").expect("BURITI_GLM_MMPROJ"))).unwrap();
    let lm = Model::load(std::path::Path::new(&std::env::var("BURITI_GLM_LM").expect("BURITI_GLM_LM"))).unwrap();
    assert_eq!(mm.out_dim(), lm.cfg.n_embd);
    let q = std::env::var("BURITI_GLM_Q").unwrap_or_else(|_| "Text Recognition:".into());
    let ctx: usize = std::env::var("BURITI_TEST_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(4096);
    let file = std::fs::read(std::env::var("BURITI_TEST_IMGFILE").expect("BURITI_TEST_IMGFILE")).unwrap();
    let img = crate::v1_images::decode(&file).unwrap();
    let rule = mm.fit_rule(ctx, 2, std::env::var("BURITI_VISION_MAX_TOKENS").ok().and_then(|v| v.parse().ok()));
    let (tw, th) = rule.fit(img.w, img.h);
    println!("IMAGE {}x{}", img.w, img.h);
    println!("SIZE {tw} {th} tokens {}", (tw / 28) * (th / 28));
    let px = super::lanczos::resize_pad_ceil(&img.data, img.w, img.h, tw, th, super::lanczos::Algo::Bicubic).unwrap();
    let t0 = std::time::Instant::now();
    let emb = glm4v::encode(&mm, &px, tw, th, None).unwrap();
    let norm: f64 = emb.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    println!("EMBSTAT norm {norm:.4} first {:.5} {:.5} {:.5} ({:.1?})", emb[0], emb[1], emb[2], t0.elapsed());
    if let Ok(d) = std::env::var("BURITI_GLM_OUT") {
        std::fs::write(std::path::Path::new(&d).join("emb.bin"), emb.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        std::fs::write(std::path::Path::new(&d).join("tile.rgb"), &px).unwrap();
    }
    let msg = |c: String| ChatMsg { role: "user".into(), content: c };
    println!("TEMPLATE {}", serde_json::to_string(&lm.tok.render_all(&lm.tok.chat_prompt(&[msg(format!("{IMAGE_MARKER}{q}"))]))).unwrap());
    let chat_img = ChatImage { msg: 0, grid: (0, 0), tiles: vec![px], size: Some((tw, th)) };
    let (ids, qp) = super::qwen3vl::build_prompt(&lm.tok, mm.factor(), &[msg(format!("{IMAGE_MARKER}{q}"))], &[chat_img]).unwrap();
    println!("NTOK {}", ids.len());
    println!("NIMG {}", qp.slots.len());
    println!("IDS {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    let n_greedy: usize = std::env::var("BURITI_TEST_GREEDY").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut s = lm.new_session(ids.len() + n_greedy + 16);
    s.spans = qp.spans.clone();
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        let e: Vec<(usize, &[f32])> = qp.slots.iter().enumerate().filter(|(_, &p)| p >= i && p < end).map(|(k, &p)| (p - i, &emb[k * mm.out_dim()..(k + 1) * mm.out_dim()])).collect();
        lm.forward_batch_embd(&mut s, &ids[i..end], &e, i, end == ids.len());
        i = end;
    }
    let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
    let mut idx: Vec<usize> = (0..s.logits.len()).collect();
    idx.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
    for &t in idx.iter().take(20) {
        println!("TOP {t} {:.5}", s.logits[t] - lse);
    }
    let (mut gen, mut text, mut pos) = (Vec::new(), Vec::new(), ids.len());
    for _ in 0..n_greedy {
        let next = s.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
        gen.push(next.to_string());
        if lm.tok.eos.contains(&next) {
            break;
        }
        text.extend(lm.tok.token_bytes(next));
        lm.forward(&mut s, next, pos, true);
        pos += 1;
    }
    println!("GREEDY_IDS {}", gen.join(","));
    println!("GREEDY_TEXT {}", serde_json::to_string(&String::from_utf8_lossy(&text)).unwrap());
}
