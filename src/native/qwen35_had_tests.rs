//! Whole-model tests of rotated weights (`hadamard.rs`; Ternary Bonsai 2, arch `qwen35`) on tiny synthetic files. The weights of a plain model are folded
//! here in f64 with the dense Sylvester matrix, as the header of `hadamard.rs` describes the format (read from llama.cpp b13683), and the engine must give
//! the logits that the independent f64 reference of `qwen35_tests.rs` gives for the PLAIN weights. Child of `qwen35_tests.rs` (its writer and reference).

use super::*;
use crate::native::gguf::Dtype;

/// Layers L A L A; 8 value heads for 2 key heads (repeat 4: the grouped order is not its own inverse); every width a multiple of 128.
const HAD: Spec = Spec { n_layer: 4, n_embd: 128, n_head: 4, n_kv: 2, hd: 32, n_rot: 8, n_ff: 256, s: 16, h_k: 2, h_v: 8, conv_k: 4, interval: 2, kind: 0, ne: 0, nu: 0, fe: 0, fsh: 0 };

/// What the file says about its rotation; the tests that must be refused change one field.
#[derive(Clone)]
struct Meta {
    version: u32,
    tied: bool,
    block: u32,
    transform: &'static str,
    axis: &'static str,
    mode: &'static str,
    signs: Vec<(i32, Vec<i32>)>,
    names: Vec<String>,
    inverse: Vec<String>,
    grouped: bool,
}

fn rotated(t: &T) -> bool {
    let n = &t.name;
    t.dims.len() == 2 && (n == "output.weight" || ["attn_", "ffn_", "ssm_out"].iter().any(|k| n.contains(k)))
}

fn meta(w: &[T], version: u32, block: u32) -> Meta {
    let mut s = 0xB0A5_A170u64;
    let mut sg = |n: i32| (n, (0..n).map(|_| if lcg(&mut s) < 0.0 { -1 } else { 1 }).collect::<Vec<i32>>());
    Meta {
        version,
        tied: version == 2,
        block,
        transform: "normalized-sylvester-walsh-hadamard",
        axis: "input-last-dimension",
        mode: "explicit",
        signs: vec![sg(128), sg(256)],
        names: w.iter().filter(|t| rotated(t)).map(|t| t.name.clone()).collect(),
        inverse: vec!["token_embd.weight".into()],
        grouped: version == 1, // as in the real files: 2B version 2, 9B version 1 with the grouped order
    }
}

/// The plain weights to the weights of the file: every listed row (and every row of the embedding) times D, then H.
fn fold(w: &[T], m: &Meta) -> Vec<T> {
    let block = m.block as usize;
    let at = |r: usize, c: usize| if (r & c).count_ones() % 2 == 0 { 1.0f64 } else { -1.0 };
    w.iter()
        .map(|t| {
            let mut data = t.data.clone();
            if m.names.contains(&t.name) || m.inverse.contains(&t.name) {
                let cols = t.dims[0];
                let sign = m.signs.iter().find(|(n, _)| *n as usize == cols && m.mode == "explicit").map(|(_, v)| v);
                for row in data.chunks_mut(cols) {
                    let mut x: Vec<f64> = row.iter().map(|v| *v as f64).collect();
                    if m.grouped && t.name.contains("ssm_out") {
                        // value head (key k, repeat r) sits at k + h_k * r in the graph and at r + repeats * k in the file
                        let (hd, rep) = (cols / HAD.h_v, HAD.h_v / HAD.h_k);
                        let old = x.clone();
                        for (i, v) in x.iter_mut().enumerate() {
                            let (head, j) = (i / hd, i % hd);
                            let (k, r) = (head / rep, head % rep);
                            *v = old[(k + HAD.h_k * r) * hd + j];
                        }
                    }
                    if let Some(s) = sign {
                        x.iter_mut().zip(s).for_each(|(v, s)| *v *= *s as f64);
                    }
                    for (i, v) in row.iter_mut().enumerate() {
                        let b = i / block * block;
                        *v = ((0..block).map(|c| at(i - b, c) * x[b + c]).sum::<f64>() / (block as f64).sqrt()) as f32;
                    }
                }
            }
            T { name: t.name.clone(), dims: t.dims.clone(), data }
        })
        .collect()
}

/// Q2_0 (64 weights) or PQ2_0 (128) as the quantizer of ggml writes it: the scale is the largest magnitude, the codes are -1, 0, +1 plus one.
fn pack(d: Dtype, vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for blk in vals.chunks(d.block().0) {
        let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
        out.extend(crate::native::f16::f32_to_f16(amax).to_le_bytes());
        for c in blk.chunks(4) {
            out.push(c.iter().enumerate().fold(0u8, |q, (j, v)| q | ((((v / amax).round() as i32 + 1) as u8) << (2 * j))));
        }
    }
    out
}

/// Writes the file (weights already folded) and loads it. `low`: the rotated tensors in this format.
fn load(w: &[T], m: &Meta, low: Option<Dtype>, sp: Spec) -> Result<Model, String> {
    let path = tmp_path("had");
    let (m, inv) = (m.clone(), m.inverse.clone());
    let names = m.names.clone();
    HOOK.with(|h| {
        *h.borrow_mut() = Some(Hook {
            meta: Box::new(move |b: &mut W| {
                b.kv_u32("prism.hadamard.version", m.version);
                b.kv_bool("prism.hadamard.tied_output", m.tied);
                b.kv_u32("prism.hadamard.block_size", m.block);
                b.kv_str("prism.hadamard.transform", m.transform);
                b.kv_str("prism.hadamard.axis", m.axis);
                b.kv_str("prism.hadamard.sign_mode", m.mode);
                if m.mode == "explicit" {
                    b.kv_i32s("prism.hadamard.sign_widths", &m.signs.iter().map(|s| s.0).collect::<Vec<i32>>());
                    b.kv_i32s("prism.hadamard.sign_values", &m.signs.iter().flat_map(|s| s.1.clone()).collect::<Vec<i32>>());
                }
                b.kv_strs("prism.hadamard.weight_names", &m.names);
                b.kv_strs("prism.hadamard.inverse_weight_names", &m.inverse);
                b.kv_bool("prism.hadamard.gdn_v_grouped", m.grouped);
            }),
            pack: Box::new(move |t: &T| low.filter(|_| names.contains(&t.name) || inv.contains(&t.name)).map(|d| (d.ggml_id(), pack(d, &t.data)))),
        })
    });
    write_gguf(sp, w, &path, &sections_of(sp));
    HOOK.with(|h| *h.borrow_mut() = None);
    let r = Model::load_with(&path, false);
    let _ = std::fs::remove_file(&path);
    r
}

/// The logits after `tk`, token by token; the same in batches of 5, 4 and the rest must be the same bits.
fn logits(m: &Model, tk: &[u32], what: &str) -> Vec<f32> {
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == tk.len());
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for n in [5usize, 4, tk.len() - 9] {
        m.forward_batch(&mut b, &tk[i..i + n], i, i + n == tk.len());
        i += n;
    }
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: token by token and in batches");
    a.logits.clone()
}

/// The plain weights of the test; version 1 has an output head of its own.
fn plain(version: u32) -> Vec<T> {
    let mut w = make_weights(HAD, 70);
    if version == 1 {
        let (mut s, nv) = (4242u64, vocab().0.len());
        w.push(T { name: "output.weight".into(), dims: vec![HAD.n_embd, nv], data: (0..nv * HAD.n_embd).map(|_| lcg(&mut s)).collect() });
    }
    w
}

/// The unchanged f64 reference on the plain weights.
fn want(w: &[T], tk: &[u32]) -> Vec<f64> {
    if !w.iter().any(|t| t.name == "output.weight") {
        return ref_logits(HAD, w, tk);
    }
    let (e, n) = (get(w, "token_embd.weight"), HAD.n_embd);
    let xs = tk.iter().map(|&t| e[t as usize * n..(t as usize + 1) * n].iter().map(|v| *v as f64).collect()).collect();
    let xn = rms_ref(&ref_hidden(HAD, w, xs), get(w, "output_norm.weight"));
    lin(&xn, get(w, "output.weight"), vocab().0.len())
}

#[test]
fn a70_had_a_rotated_model_gives_the_logits_of_the_plain_weights() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tk = toks(14, 70);
    // the 2B layout, the 9B layout, two block sizes, and the identity signs
    for (version, block, mode) in [(2u32, 32u32, "explicit"), (2, 128, "explicit"), (1, 128, "explicit"), (1, 16, "explicit"), (2, 64, "identity")] {
        let what = format!("version {version}, block {block}, signs {mode}");
        let w = plain(version);
        let mut mt = meta(&w, version, block);
        mt.mode = mode;
        let m = load(&fold(&w, &mt), &mt, None, HAD).unwrap_or_else(|e| panic!("{what}: {e}"));
        let (got, want) = (logits(&m, &tk, &what), want(&w, &tk));
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let worst = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
        eprintln!("{what}: largest difference {worst:.2e} (largest logit {scale:.2})");
        assert!(worst < tol(scale), "{what}: {worst} (tolerance {})", tol(scale));
    }
}

/// a75: the logits taken from ONE normalized hidden row (`logits_from_hidden`, what speculative decoding uses for every token of a
/// verified draft) are the bits of the logits the forward pass itself gives for that row. On the real Ternary Bonsai 2 the row logits
/// skipped the transform of the rotated output matrix: a nearly flat distribution, and a stray token wherever a draft was tried.
#[test]
fn a75_had_the_logits_of_a_hidden_row_are_the_logits_of_the_forward_pass() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tk = toks(14, 70);
    for (version, block) in [(2u32, 32u32), (1, 128)] {
        let what = format!("version {version}, block {block}");
        let w = plain(version);
        let mt = meta(&w, version, block);
        let m = load(&fold(&w, &mt), &mt, None, HAD).unwrap_or_else(|e| panic!("{what}: {e}"));
        let mut s = m.new_session(64);
        s.all_hidden = Some(Vec::new());
        m.forward_batch(&mut s, &tk, 0, true);
        let ne = m.cfg.n_embd;
        let rows = s.all_hidden.take().expect("the hidden rows of every position");
        assert_eq!(rows.len(), tk.len() * ne, "{what}");
        let direct = s.logits.clone();
        let last = rows[(tk.len() - 1) * ne..].to_vec();
        m.logits_from_hidden(&mut s, &last);
        assert!(direct.iter().zip(&s.logits).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: the row logits differ from the forward pass");
        // and an earlier row gives the logits of the prompt cut there
        let mut c = m.new_session(64);
        m.forward_batch(&mut c, &tk[..9], 0, true);
        m.logits_from_hidden(&mut s, &rows[8 * ne..9 * ne]);
        assert!(c.logits.iter().zip(&s.logits).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: row 8 against the prompt of 9 tokens");
    }
}

/// The ternary formats of the real files: the same rows in Q2_0 or PQ2_0 and as F32 with the dequantized values. Only the int8 activation differs, so
/// the logits are close (not equal: the low-bit path really ran), and the batches are strictly equal to token by token.
#[test]
fn a70_had_ternary_weights_are_close_to_the_same_weights_in_f32() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tk = toks(14, 71);
    for (version, d) in [(2u32, Dtype::Q2_0), (2, Dtype::PQ2_0), (1, Dtype::PQ2_0)] {
        let what = format!("version {version}, {d:?}");
        let w = plain(version);
        let mt = meta(&w, version, 128);
        let f = fold(&w, &mt);
        let deq: Vec<T> = f
            .iter()
            .map(|t| {
                let mut data = t.data.clone();
                if mt.names.contains(&t.name) || mt.inverse.contains(&t.name) {
                    dequant_row(d, &pack(d, &t.data), &mut data);
                }
                T { name: t.name.clone(), dims: t.dims.clone(), data }
            })
            .collect();
        let low = logits(&load(&f, &mt, Some(d), HAD).unwrap(), &tk, &what);
        let flt = logits(&load(&deq, &mt, None, HAD).unwrap(), &tk, &what);
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum::<f64>();
        let cos = dot(&low, &flt) / (dot(&low, &low) * dot(&flt, &flt)).sqrt();
        eprintln!("{what}: cosine {cos:.5}");
        assert!(cos > 0.97, "{what}: cosine {cos}");
        assert!(low.iter().zip(&flt).any(|(x, y)| x.to_bits() != y.to_bits()), "{what}: the low-bit path did not run");
    }
}

/// Everything the engine does not apply is refused at load with one message, never run with wrong weights.
#[test]
fn a70_had_what_is_not_supported_is_refused() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = plain(2);
    let good = meta(&w, 2, 32);
    let f = fold(&w, &good);
    assert!(load(&f, &good, None, HAD).is_ok());
    let cases: [(&str, fn(&mut Meta)); 17] = [
        ("version 3", |m| m.version = 3),
        ("version 1 with a tied output", |m| m.version = 1),
        ("version 2 without one", |m| m.tied = false),
        ("block 48", |m| m.block = 48),
        ("block 0", |m| m.block = 0),
        ("a block that does not divide the widths", |m| m.block = 512),
        ("another transform", |m| m.transform = "dct"),
        ("another axis", |m| m.axis = "output"),
        ("another sign mode", |m| m.mode = "seeded"),
        ("no sign vector for a width", |m| m.signs.truncate(1)),
        ("a width twice", |m| m.signs[1] = m.signs[0].clone()),
        ("a sign that is not one", |m| m.signs[0].1[3] = 2),
        ("too few signs", |m| m.signs[1].1.truncate(200)),
        ("a tensor that is not in the file", |m| m.names[0] = "blk.9.attn_q.weight".into()),
        ("a tensor listed twice", |m| m.names[1] = m.names[0].clone()),
        ("a tensor whose product takes the plain input", |m| m.names[0] = "blk.0.ssm_alpha.weight".into()),
        ("no rotated embedding", |m| m.inverse.clear()),
    ];
    for (what, change) in cases {
        let mut m = good.clone();
        change(&mut m);
        let e = load(&f, &m, None, HAD).err().unwrap_or_else(|| panic!("{what} was accepted"));
        assert!(e.contains("err_hadamard") && e.contains("prism.hadamard"), "{what}: {e}");
    }
    // the same keys in a file of another architecture: its loader does not know the transform
    let w = make_weights(MOE35, 5);
    let mut m = good.clone();
    m.names = vec!["blk.1.attn_q.weight".into()];
    let e = load(&w, &m, None, MOE35).err().expect("a rotated qwen35moe file was accepted");
    assert!(e.contains("err_hadamard") && e.contains("qwen35moe"), "{e}");
}

/// Real files (REPORT.md of a70 has the command): `BURITI_TEST_MODELS="a.gguf;b.gguf;c.gguf"`, the packs of ONE Ternary Bonsai 2 model. They hold the same
/// weights, so the logits must agree to 1e-4 between packs, and the answer must be right. One model in memory at a time.
#[test]
#[ignore]
fn a70_had_real_packs_agree_and_answer() {
    let Ok(list) = std::env::var("BURITI_TEST_MODELS") else {
        eprintln!("set BURITI_TEST_MODELS to the packs of one Ternary Bonsai 2 model, separated by ;");
        return;
    };
    let mut first: Option<Vec<f32>> = None;
    for path in list.split(';').filter(|p| !p.trim().is_empty()) {
        let t0 = std::time::Instant::now();
        let m = Model::load_with(std::path::Path::new(path.trim()), true).unwrap_or_else(|e| panic!("{path}: {e}"));
        let ids = m.tok.encode_plain("The capital of France is Paris. The capital of Italy is Rome. The capital of Japan is");
        let mut s = m.new_session(ids.len() + 16);
        m.forward_batch(&mut s, &ids, 0, true);
        let lg = s.logits.clone();
        let (mut text, mut pos) = (Vec::new(), ids.len());
        for _ in 0..8 {
            let best = s.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            text.extend(m.tok.token_bytes(best));
            m.forward(&mut s, best, pos, true);
            pos += 1;
        }
        let text = String::from_utf8_lossy(&text).into_owned();
        eprintln!("{path}\n  {:.1} s, continuation: {text:?}", t0.elapsed().as_secs_f32());
        assert!(text.contains("Tokyo"), "{path}: {text:?}");
        if let Some(f) = &first {
            let worst = f.iter().zip(&lg).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            eprintln!("  largest logit difference to the first file: {worst:.2e}");
            assert!(worst < 1e-4, "{path}: {worst}");
        } else {
            first = Some(lg);
        }
    }
}
