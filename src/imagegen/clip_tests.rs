//! Text encoder tests: a small synthetic model against a naive f64 implementation of the same graph.
//! Planted bugs (`BURITI_PLANT=clip_no_causal|clip_wrong_act|clip_skip_final_norm|clip_wrong_hidden`)
//! must fail `synthetic_matches_naive_f64`. The real-weights test runs only with `BURITI_TEST_CLIP_ST`
//! (path of the text encoder safetensors) and the machine's model mutex held by the caller.

use super::*;
use crate::imagegen::weights::WTensor;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 33) as u32) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32, off: f32) -> Vec<f32> {
        (0..n).map(|_| off + self.next() * scale).collect()
    }
}

const D: usize = 16;
const H: usize = 2;
const M: usize = 32;
const V: usize = 40;
const P: usize = 10;
const L: usize = 3;

fn synth(f16: bool, rng: &mut Rng) -> Weights {
    synth_ex(f16, rng, 0)
}

/// `proj` > 0 adds a `text_projection.weight` of shape `[proj, D]` (the OpenCLIP-bigG file of SDXL has one).
fn synth_ex(f16: bool, rng: &mut Rng, proj: usize) -> Weights {
    let mut list: Vec<(String, WTensor<'static>)> = Vec::new();
    let mut add = |name: String, shape: &[usize], data: Vec<f32>| {
        let t = if f16 { WTensor::from_f16(shape, &data) } else { WTensor::from_f32(shape, &data) };
        list.push((name, t));
    };
    add("text_model.embeddings.token_embedding.weight".into(), &[V, D], rng.vec(V * D, 1.0, 0.0));
    add("text_model.embeddings.position_embedding.weight".into(), &[P, D], rng.vec(P * D, 0.5, 0.0));
    for i in 0..L {
        let l = format!("text_model.encoder.layers.{i}.");
        for n in ["layer_norm1", "layer_norm2"] {
            add(format!("{l}{n}.weight"), &[D], rng.vec(D, 0.2, 1.0));
            add(format!("{l}{n}.bias"), &[D], rng.vec(D, 0.2, 0.0));
        }
        for n in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            add(format!("{l}self_attn.{n}.weight"), &[D, D], rng.vec(D * D, 0.6, 0.0));
            add(format!("{l}self_attn.{n}.bias"), &[D], rng.vec(D, 0.3, 0.0));
        }
        add(format!("{l}mlp.fc1.weight"), &[M, D], rng.vec(M * D, 0.8, 0.0));
        add(format!("{l}mlp.fc1.bias"), &[M], rng.vec(M, 1.0, 0.0));
        add(format!("{l}mlp.fc2.weight"), &[D, M], rng.vec(D * M, 0.5, 0.0));
        add(format!("{l}mlp.fc2.bias"), &[D], rng.vec(D, 0.3, 0.0));
    }
    add("text_model.final_layer_norm.weight".into(), &[D], rng.vec(D, 0.3, 1.5));
    add("text_model.final_layer_norm.bias".into(), &[D], rng.vec(D, 0.5, 0.0));
    if proj > 0 {
        add("text_projection.weight".into(), &[proj, D], rng.vec(proj * D, 0.7, 0.0));
    }
    Weights::from_tensors(list)
}

fn cfg(act: Act) -> ClipConfig {
    ClipConfig { vocab: V, positions: P, width: D, layers: L, heads: H, mlp: M, act, eps: 1e-5, final_norm: true }
}

// ---- naive f64 reference (own loops, own erf; shares nothing with ops) ----

fn t64(w: &Weights, name: &str) -> Vec<f64> {
    w.get(name).unwrap().to_f32().iter().map(|&v| v as f64).collect()
}

fn erf(x: f64) -> f64 {
    if x.abs() > 5.0 {
        return x.signum();
    }
    // Taylor series: 2/sqrt(pi) * sum (-1)^n x^(2n+1) / (n! (2n+1))
    let mut sum = 0.0;
    let mut term = x; // x^(2n+1)/n! with sign
    for n in 0..200 {
        sum += term / (2 * n + 1) as f64;
        term *= -x * x / (n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

fn act64(x: f64, quick: bool) -> f64 {
    if quick {
        x / (1.0 + (-1.702 * x).exp())
    } else {
        0.5 * x * (1.0 + erf(x / 2f64.sqrt()))
    }
}

fn ln64(x: &[f64], g: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    x.iter().enumerate().map(|(i, v)| (v - mean) / (var + eps).sqrt() * g[i] + b[i]).collect()
}

fn lin64(x: &[f64], w: &[f64], b: &[f64], inn: usize, out: usize) -> Vec<f64> {
    (0..out).map(|o| b[o] + (0..inn).map(|i| x[i] * w[o * inn + i]).sum::<f64>()).collect()
}

fn naive(w: &Weights, ids: &[u32], quick: bool) -> Vec<f64> {
    let rows = naive_rows(w, ids, quick, L);
    let fg = t64(w, "text_model.final_layer_norm.weight");
    let fb = t64(w, "text_model.final_layer_norm.bias");
    rows.iter().flat_map(|r| ln64(r, &fg, &fb, 1e-5)).collect()
}

/// The hidden states after `nl` layers, one row per position, BEFORE the final layer norm.
fn naive_rows(w: &Weights, ids: &[u32], quick: bool, nl: usize) -> Vec<Vec<f64>> {
    let t = ids.len();
    let tok = t64(w, "text_model.embeddings.token_embedding.weight");
    let pos = t64(w, "text_model.embeddings.position_embedding.weight");
    let mut x: Vec<Vec<f64>> = (0..t).map(|i| (0..D).map(|j| tok[ids[i] as usize * D + j] + pos[i * D + j]).collect()).collect();
    let dh = D / H;
    for l in 0..nl {
        let g = |n: &str| t64(w, &format!("text_model.encoder.layers.{l}.{n}"));
        let h: Vec<Vec<f64>> = x.iter().map(|r| ln64(r, &g("layer_norm1.weight"), &g("layer_norm1.bias"), 1e-5)).collect();
        let proj = |n: &str| -> Vec<Vec<f64>> {
            h.iter().map(|r| lin64(r, &g(&format!("self_attn.{n}.weight")), &g(&format!("self_attn.{n}.bias")), D, D)).collect()
        };
        let (q, k, v) = (proj("q_proj"), proj("k_proj"), proj("v_proj"));
        let mut att = vec![vec![0.0f64; D]; t];
        for hd in 0..H {
            for i in 0..t {
                // causal: only keys 0..=i
                let sc: Vec<f64> = (0..=i).map(|j| (0..dh).map(|e| q[i][hd * dh + e] * k[j][hd * dh + e]).sum::<f64>() / (dh as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for e in 0..dh {
                    att[i][hd * dh + e] = (0..=i).map(|j| ex[j] / z * v[j][hd * dh + e]).sum();
                }
            }
        }
        for i in 0..t {
            let o = lin64(&att[i], &g("self_attn.out_proj.weight"), &g("self_attn.out_proj.bias"), D, D);
            for j in 0..D {
                x[i][j] += o[j];
            }
        }
        for i in 0..t {
            let h2 = ln64(&x[i], &g("layer_norm2.weight"), &g("layer_norm2.bias"), 1e-5);
            let mut f = lin64(&h2, &g("mlp.fc1.weight"), &g("mlp.fc1.bias"), D, M);
            for e in f.iter_mut() {
                *e = act64(*e, quick);
            }
            let o = lin64(&f, &g("mlp.fc2.weight"), &g("mlp.fc2.bias"), M, D);
            for j in 0..D {
                x[i][j] += o[j];
            }
        }
    }
    x
}

fn max_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
}

#[test]
fn synthetic_matches_naive_f64() {
    for (f16, quick, tol) in [(false, false, 2e-4), (false, true, 2e-4), (true, false, 3e-4)] {
        let mut rng = Rng(7 + f16 as u64);
        let w = synth(f16, &mut rng);
        let enc = ClipTextEncoder::new(&w, cfg(if quick { Act::QuickGelu } else { Act::Gelu }), "text_model.").unwrap();
        let ids: Vec<u32> = vec![38, 3, 17, 17, 9, 39, 0, 0, 0, 0];
        let out = enc.encode(&ids).unwrap();
        assert_eq!(out.shape, vec![1, P, D]);
        let want = naive(&w, &ids, quick);
        let d = max_diff(&out.data, &want);
        let spread = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
        assert!(d < tol * spread.max(1.0), "f16={f16} quick={quick}: max diff {d} (spread {spread})");
    }
}

#[test]
fn causal_prefix_does_not_see_the_future() {
    // the first k outputs must not change when later tokens change (a missing mask fails this)
    let mut rng = Rng(11);
    let w = synth(false, &mut rng);
    let enc = ClipTextEncoder::new(&w, cfg(Act::Gelu), "text_model.").unwrap();
    let a = enc.encode(&[38, 3, 17, 5, 9, 39]).unwrap();
    let b = enc.encode(&[38, 3, 17, 30, 1, 2]).unwrap();
    assert_eq!(&a.data[..3 * D], &b.data[..3 * D]);
    assert_ne!(&a.data[3 * D..], &b.data[3 * D..]);
    // and a shorter prompt gives the same prefix as a longer one (positions are absolute)
    let c = enc.encode(&[38, 3, 17]).unwrap();
    for (x, y) in c.data.iter().zip(&a.data[..3 * D]) {
        assert!((x - y).abs() < 1e-5);
    }
}

#[test]
fn rejects_bad_input_and_bad_weights() {
    let mut rng = Rng(3);
    let w = synth(false, &mut rng);
    let enc = ClipTextEncoder::new(&w, cfg(Act::Gelu), "text_model.").unwrap();
    assert!(enc.encode(&[]).is_err());
    assert!(enc.encode(&vec![1; P + 1]).is_err());
    assert!(enc.encode(&[V as u32]).is_err());
    // wrong config: shapes do not match
    let mut bad = cfg(Act::Gelu);
    bad.mlp = 64;
    assert!(ClipTextEncoder::new(&w, bad, "text_model.").err().unwrap().contains("fc1"));
    assert!(ClipTextEncoder::new(&w, cfg(Act::Gelu), "nope.").is_err());
    let mut bad = cfg(Act::Gelu);
    bad.layers = L + 1;
    assert!(ClipTextEncoder::new(&w, bad, "text_model.").is_err());
}

#[test]
fn detect_reads_sizes_from_shapes() {
    let mut rng = Rng(5);
    let w = synth(true, &mut rng);
    let c = ClipConfig::detect(&w, "text_model.").unwrap();
    assert_eq!((c.vocab, c.positions, c.width, c.layers, c.mlp), (V, P, D, L, M));
    assert_eq!(c.heads, 1); // head size 64 in real CLIP models; the 16-wide synthetic model gets one head
    assert!(ClipConfig::detect(&w, "other.").is_err());
}

#[test]
fn real_openclip_h_known_stats() {
    // runs only when the caller points at the real file (and holds the model mutex)
    let Ok(path) = std::env::var("BURITI_TEST_CLIP_ST") else {
        eprintln!("skipped: BURITI_TEST_CLIP_ST is not set");
        return;
    };
    let tdir = std::env::var("BURITI_TEST_CLIP_DIR").unwrap_or_else(|_| "sd-turbo-tokenizer".into());
    let tdir = std::path::PathBuf::from(tdir);
    let t0 = std::time::Instant::now();
    let w = Weights::open(std::path::Path::new(&path)).unwrap();
    let c = ClipConfig::detect(&w, "text_model.").unwrap();
    assert_eq!(c, ClipConfig::openclip_h_diffusers());
    let enc = ClipTextEncoder::new(&w, c, "text_model.").unwrap();
    let load = t0.elapsed();
    let tk = super::super::clip_tokenizer::ClipTokenizer::from_files(&tdir.join("vocab.json"), &tdir.join("merges.txt"), 0).unwrap();
    let mut report = String::new();
    for prompt in ["a photo of a cat", "", "an astronaut riding a horse on mars, cinematic, highly detailed"] {
        let ids = tk.encode(prompt);
        let t1 = std::time::Instant::now();
        let out = enc.encode(&ids).unwrap();
        let dt = t1.elapsed();
        assert_eq!(out.shape, vec![1, 77, 1024]);
        assert!(out.data.iter().all(|v| v.is_finite()));
        let n = out.data.len() as f64;
        let mean = out.data.iter().map(|&v| v as f64).sum::<f64>() / n;
        let var = out.data.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let sum: f64 = out.data.iter().map(|&v| v as f64).sum();
        let sumsq: f64 = out.data.iter().map(|&v| (v as f64) * (v as f64)).sum();
        report.push_str(&format!(
            "prompt={prompt:?}\n ids={:?}\n encode_ms={}\n mean={mean:.6} std={:.6} sum={sum:.4} sumsq={sumsq:.4}\n first8_pos0={:?}\n first8_pos1={:?}\n first8_pos76={:?}\n",
            &ids[..ids.iter().position(|&i| i == 49407).unwrap() + 1],
            dt.as_millis(),
            var.sqrt(),
            &out.data[..8],
            &out.data[1024..1032],
            &out.data[76 * 1024..76 * 1024 + 8],
        ));
    }
    report.push_str(&format!("load_ms={}\n", load.as_millis()));
    let dest = std::env::var("BURITI_TEST_CLIP_REPORT").unwrap_or_else(|_| "clip-real-report.txt".into());
    std::fs::write(&dest, &report).unwrap();
    eprintln!("{report}");
}

// ---------------------------------------------------------------------------------------------------------------------
// SDXL conditioning: the penultimate hidden state and the pooled, projected end-token row

const PROJ: usize = 12;

fn flat(rows: &[Vec<f64>]) -> Vec<f64> {
    rows.iter().flatten().copied().collect()
}

#[test]
fn xl_penultimate_state_and_pooled_row_match_the_naive_f64() {
    for (f16, quick, tol) in [(false, false, 3e-4), (false, true, 3e-4), (true, false, 4e-4)] {
        let mut rng = Rng(21 + f16 as u64);
        let w = synth_ex(f16, &mut rng, PROJ);
        let enc = ClipTextEncoder::new(&w, cfg(if quick { Act::QuickGelu } else { Act::Gelu }), "text_model.").unwrap();
        let ids: Vec<u32> = vec![38, 3, 17, 17, 9, 39, 0, 0, 0, 0];
        let eos = 5;
        let (hidden, pooled) = enc.encode_xl(&ids, eos, Some("text_projection.weight")).unwrap();
        assert_eq!(hidden.shape, vec![1, P, D]);
        let rows = naive_rows(&w, &ids, quick, L - 1);
        let want = flat(&rows);
        let spread = want.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let d = max_diff(&hidden.data, &want);
        assert!(d < tol * spread.max(1.0), "f16={f16} quick={quick}: penultimate max diff {d} (spread {spread})");
        // pooled: the last layer, the final norm, the row at the end token, the bias-free projection
        let last = naive_rows(&w, &ids, quick, L);
        let fg = t64(&w, "text_model.final_layer_norm.weight");
        let fb = t64(&w, "text_model.final_layer_norm.bias");
        let row = ln64(&last[eos], &fg, &fb, 1e-5);
        let pw = t64(&w, "text_projection.weight");
        let pooled_want: Vec<f64> = (0..PROJ).map(|o| (0..D).map(|i| row[i] * pw[o * D + i]).sum::<f64>()).collect();
        let pooled = pooled.unwrap();
        assert_eq!(pooled.shape, vec![1, 1, PROJ]);
        let pspread = pooled_want.iter().map(|v| v.abs()).fold(0.0, f64::max);
        let pd = max_diff(&pooled.data, &pooled_want);
        assert!(pd < tol * pspread.max(1.0), "f16={f16} quick={quick}: pooled max diff {pd} (spread {pspread})");
    }
}

/// The two results are tied to `encode` (which the SD models use and which is unchanged): the penultimate state IS what `encode` gives
/// for a model with one layer less and no final norm, and the pooled row IS the end-token row of `encode` through the projection.
#[test]
fn xl_outputs_are_exactly_what_encode_gives_for_the_same_weights() {
    let mut rng = Rng(33);
    let w = synth_ex(false, &mut rng, PROJ);
    let full = cfg(Act::Gelu);
    let enc = ClipTextEncoder::new(&w, full.clone(), "text_model.").unwrap();
    let ids: Vec<u32> = vec![38, 3, 17, 5, 39, 1, 1, 1, 1, 1];
    let (hidden, pooled) = enc.encode_xl(&ids, 4, Some("text_projection.weight")).unwrap();
    let short = ClipConfig { layers: L - 1, final_norm: false, ..full.clone() };
    let one_less = ClipTextEncoder::new(&w, short, "text_model.").unwrap().encode(&ids).unwrap();
    assert_eq!(hidden.data, one_less.data, "the penultimate state must be the output of N-1 layers without the final norm");
    let all = enc.encode(&ids).unwrap();
    let row = Tensor::new(vec![1, 1, D], all.data[4 * D..5 * D].to_vec()).unwrap();
    let want = ops::linear(&row, &w.get("text_projection.weight").unwrap(), None).unwrap();
    assert_eq!(pooled.unwrap().data, want.data);
    // another end-token position gives another pooled row; without a projection there is none
    let (_, other) = enc.encode_xl(&ids, 2, Some("text_projection.weight")).unwrap();
    assert_ne!(other.unwrap().data, want.data);
    let (h2, none) = enc.encode_xl(&ids, 0, None).unwrap();
    assert!(none.is_none());
    assert_eq!(h2.data, hidden.data, "the hidden state does not depend on the pooled request");
}

#[test]
fn xl_encode_refuses_bad_requests() {
    let mut rng = Rng(34);
    let w = synth_ex(false, &mut rng, PROJ);
    let enc = ClipTextEncoder::new(&w, cfg(Act::Gelu), "text_model.").unwrap();
    let ids: Vec<u32> = vec![38, 3, 17];
    assert!(enc.encode_xl(&ids, 3, None).is_err(), "the end token is outside the prompt");
    assert!(enc.encode_xl(&[], 0, None).is_err());
    assert!(enc.encode_xl(&ids, 1, Some("nope.weight")).is_err());
    // a projection with the wrong width
    let mut rng = Rng(35);
    let bad = {
        let w0 = synth(false, &mut rng);
        let mut list: Vec<(String, WTensor<'static>)> = w0.names().into_iter().map(|n| (n.clone(), WTensor::from_f32(&w0.shape(&n).unwrap(), &w0.get(&n).unwrap().to_f32()))).collect();
        list.push(("text_projection.weight".into(), WTensor::from_f32(&[PROJ, D + 1], &vec![0.1; PROJ * (D + 1)])));
        Weights::from_tensors(list)
    };
    let e2 = ClipTextEncoder::new(&bad, cfg(Act::Gelu), "text_model.").unwrap();
    assert!(e2.encode_xl(&ids, 1, Some("text_projection.weight")).err().unwrap().contains("text_projection"));
    // one layer has no penultimate state
    let one = ClipConfig { layers: 1, ..cfg(Act::Gelu) };
    let e1 = ClipTextEncoder::new(&w, one, "text_model.").unwrap();
    assert!(e1.encode_xl(&ids, 1, None).is_err());
}
