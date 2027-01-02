//! HRM-Text (`hrm.rs`, a76; DFM Mimir): a synthetic mini-model held in memory against a naive f64 reference written from the llama.cpp source at
//! b13683 (MIT, `src/models/hrm-text.cpp`: the order of the operations in a layer, which stack a pass runs, what enters a pass, where the
//! weightless norms are, one cache per layer of every pass), the loader's refusals, the Gemma 4 tokenizer under the `gpt2` + `gemma4` names and
//! the prompt of the Jinja of the published v1.8 GGUF, plus one ignored test for a real file.
//!
//! WHAT THIS DOES NOT PROVE. The reference was written by the author of the engine code from the same reading of the same source, so a wrong
//! reading is repeated on both sides: only the real file against llama.cpp decides. And llama.cpp b13683 itself runs the CAUSAL mode
//! ("prefix-LM prefill is not implemented"), not the prefix-LM mode the authors trained: matching it proves the arithmetic, not the intended
//! behaviour of the model. No number of llama.cpp is in this file, nor the real vocabulary, nor a real tensor.
//! Planted bugs: see `hrm.rs` (`BURITI_PLANT_A76_HRM`).

use std::collections::HashMap;

use super::hrm::{self, Plan};
use super::Model;
use crate::engine::ChatMsg;
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::{dequant_row, f16_to_f32};
use crate::quantize::kernels::{quantize_row, row_size};

const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/dfm-mimir-v1.8.jinja");

/// Two layers per stack, two high cycles of three low passes each, as the published files (there 16 or 6 layers per stack): 8 passes, 16 cache
/// slots over 4 weight layers.
const LPS: usize = 2;
const H: usize = 2;
const L: usize = 3;
const PASSES: usize = H * (L + 1);
const SLOTS: usize = LPS * PASSES;
const EMBD: usize = 32;
const FF: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 16; // the Q width (64) is not the hidden size, so the gate (`[n_embd -> q_dim]`) is not square
const EPS: f64 = 1e-6;
const BASE: f64 = 10_000.0;
const SCALE: f32 = 5.656_854; // sqrt(32), as 39.19 = sqrt(1536) in the published file

/// After the 256 one-character tokens: the control tokens (the names of the Gemma 4 vocabulary), a run of two newlines and the only merge.
const SPECIALS: [&str; 6] = ["<bos>", "<eos>", "<|turn>", "<turn|>", "<|think|>", "<|tool_response>"];
const BOS: u32 = 256;
const EOS: u32 = 257;
const TURN: u32 = 258;
const TURN_END: u32 = 259;
const THINK: u32 = 260;
const TOOL_RESPONSE: u32 = 261;
const NL2: u32 = 262;
const SP_A: u32 = 263;
const VOCAB: usize = 264;

/// What changes between the right model and the wrong ones of the sensitivity test.
#[derive(Clone, Copy, Default)]
struct Rules {
    swap_stacks: bool,
    no_zl: bool,
    share_kv: bool,
    no_stack_norm: bool,
    no_gate: bool,
    no_scale: bool,
    zero_init: bool,
    high_first: bool,
    adjacent_rope: bool,
    /// the two stacks run once each, as an ordinary model of four layers would
    no_cycles: bool,
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// A vocabulary in the Gemma 4 style: raw characters (no GPT-2 byte table), the space written as U+2581, bytes without a character as `<0xXX>`.
fn vocab() -> (Vec<String>, Vec<Value>) {
    let mut tokens: Vec<String> = (0..=255u32)
        .map(|b| match b {
            32 => "\u{2581}".to_string(),
            10 => "\n".to_string(),
            33..=126 => char::from_u32(b).unwrap().to_string(),
            _ => format!("<0x{b:02X}>"),
        })
        .collect();
    let mut types: Vec<Value> = (0..256u32).map(|b| Value::U(if b == 32 || b == 10 || (33..=126).contains(&b) { 1 } else { 6 })).collect();
    for t in SPECIALS {
        tokens.push(t.into());
        types.push(Value::U(3));
    }
    tokens.push("\n\n".into());
    types.push(Value::U(1));
    tokens.push("\u{2581}a".into());
    types.push(Value::U(1));
    assert_eq!(tokens.len(), VOCAB);
    (tokens, types)
}

/// Name -> values and GGUF dims (columns first).
type Weights = HashMap<String, (Vec<f32>, Vec<usize>)>;

fn weights(seed: u64) -> Weights {
    let mut rng = Rng(seed);
    let mut w: Weights = HashMap::new();
    let (qd, kd) = (HEADS * HD, KV_HEADS * HD);
    let mut put = |name: String, dims: Vec<usize>, scale: f32| {
        let n = dims.iter().product::<usize>();
        w.insert(name, ((0..n).map(|_| scale * rng.next()).collect(), dims));
    };
    // rows of random values with a spread that keeps every product near 1
    let s = |cols: usize| 1.7 / (cols as f32).sqrt();
    put("token_embd.weight".into(), vec![EMBD, VOCAB], 0.6);
    // untied, as the published files
    put("output.weight".into(), vec![EMBD, VOCAB], s(EMBD));
    // no suffix, one vector; as large as the scaled embedding so that it matters
    put("hrm.z_l_init".into(), vec![EMBD], 2.0);
    // blk.0 and blk.1 are the low stack, blk.2 and blk.3 the high one; no norm tensor anywhere
    for i in 0..2 * LPS {
        let p = |t: &str| format!("blk.{i}.{t}.weight");
        put(p("attn_q"), vec![EMBD, qd], s(EMBD));
        put(p("attn_k"), vec![EMBD, kd], s(EMBD));
        put(p("attn_v"), vec![EMBD, kd], s(EMBD));
        put(p("attn_gate"), vec![EMBD, qd], 2.0 * s(EMBD));
        put(p("attn_output"), vec![qd, EMBD], s(qd));
        put(p("ffn_gate"), vec![EMBD, FF], s(EMBD));
        put(p("ffn_up"), vec![EMBD, FF], s(EMBD));
        put(p("ffn_down"), vec![FF, EMBD], s(FF));
    }
    w
}

/// The file. `quant`: Q4_0 and Q8_0 matrices instead of F32 (for the bit equality of the paths). `extra` replaces or adds `hrm_text.` keys, `drop`
/// removes them.
fn gguf(w: &Weights, quant: bool, extra: &[(&str, Value)], drop: &[&str]) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    let u = |x: usize| Value::U(x as u64);
    let mut kv: Vec<(String, Value)> = vec![
        // the number of cache slots, not of weight layers
        ("block_count".into(), u(SLOTS)),
        ("context_length".into(), u(4096)),
        ("embedding_length".into(), u(EMBD)),
        ("feed_forward_length".into(), u(FF)),
        ("attention.head_count".into(), u(HEADS)),
        ("attention.head_count_kv".into(), u(KV_HEADS)),
        ("attention.key_length".into(), u(HD)),
        ("attention.value_length".into(), u(HD)),
        ("attention.layer_norm_rms_epsilon".into(), Value::F(EPS)),
        ("rope.freq_base".into(), Value::F(BASE)),
        ("rope.dimension_count".into(), u(HD)),
        ("embedding_scale".into(), Value::F(SCALE as f64)),
        ("hrm.layers_per_stack".into(), u(LPS)),
        ("hrm.h_cycles".into(), u(H)),
        ("hrm.l_cycles".into(), u(L)),
        ("hrm.prefix_lm".into(), Value::B(true)),
    ];
    for (k, v) in extra {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    kv.retain(|(n, _)| !drop.contains(&n.as_str()));
    b.set("general.architecture", s("hrm_text"));
    for (k, v) in kv {
        b.set(&format!("hrm_text.{k}"), v);
    }
    let (tokens, types) = vocab();
    // the pair of the published files: in llama.cpp it is the Gemma 4 tokenizer
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s("gemma4"));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("\u{2581} a")]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(TURN_END)));
    b.set("tokenizer.ggml.add_bos_token", Value::B(true));
    b.set("tokenizer.chat_template", s(TEMPLATE));
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    for name in names {
        let (v, dims) = &w[name];
        let dtype = if !quant || dims.len() == 1 {
            Dtype::F32
        } else if name.contains("ffn_gate") || name.contains("ffn_up") {
            Dtype::Q4_0
        } else {
            Dtype::Q8_0
        };
        let bytes: Vec<u8> = if dtype == Dtype::F32 {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        } else {
            let rs = row_size(dtype, dims[0]);
            let mut out = vec![0u8; v.len() / dims[0] * rs];
            v.chunks(dims[0]).zip(out.chunks_mut(rs)).for_each(|(r, o)| quantize_row(dtype, r, o));
            out
        };
        b.add_tensor(name, dims, dtype, &bytes).expect("tensor");
    }
    b.finish()
}

fn load(w: &Weights) -> Model {
    Model::from_gguf(gguf(w, false, &[], &[]), false).unwrap_or_else(|e| panic!("the synthetic hrm_text model: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------- f64 reference

fn mul(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

/// The RMS norm without weights (llama.cpp `build_norm(cur, nullptr, nullptr, LLM_NORM_RMS, ..)`).
fn rms(x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().map(|a| a / (ms + EPS).sqrt()).collect()
}

fn through_f16(v: f64) -> f64 {
    f16_to_f32(f32_to_f16(v as f32)) as f64
}

/// The whole head rotates: NeoX pairs `(i, i + HD / 2)`, or adjacent pairs for the wrong variant.
fn rotate(h: &mut [f64], pos: usize, adjacent: bool) {
    let half = HD / 2;
    for i in 0..half {
        let (sin, cos) = (pos as f64 * BASE.powf(-(2.0 * i as f64) / HD as f64)).sin_cos();
        let (ia, ib) = if adjacent { (2 * i, 2 * i + 1) } else { (i, i + half) };
        let (a, b) = (h[ia], h[ib]);
        h[ia] = a * cos - b * sin;
        h[ib] = a * sin + b * cos;
    }
}

/// Logits of the last token in f64 (only K and V go through f16, the engine's cache).
fn reference(r: &Rules, w: &Weights, tokens: &[u32]) -> Vec<f64> {
    let get = |name: &str| &w.get(name).unwrap_or_else(|| panic!("{name}")).0[..];
    let (qd, kd, group) = (HEADS * HD, KV_HEADS * HD, HEADS / KV_HEADS);
    // one cache per slot: [slot][position]
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); SLOTS];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    // (pass is a high one) for every pass of the schedule
    let schedule: Vec<bool> = if r.no_cycles {
        vec![false, true]
    } else {
        (0..PASSES).map(|p| if r.high_first { p % (L + 1) == 0 } else { p % (L + 1) == L }).collect()
    };
    for (pos, &tk) in tokens.iter().enumerate() {
        let scale = if r.no_scale { 1.0 } else { SCALE as f64 };
        let mut zh: Vec<f64> = get("token_embd.weight")[tk as usize * EMBD..(tk as usize + 1) * EMBD].iter().map(|&v| v as f64 * scale).collect();
        let mut zl: Vec<f64> = if r.zero_init { vec![0.0; EMBD] } else { get("hrm.z_l_init").iter().map(|&v| v as f64).collect() };
        for (pass, &high) in schedule.iter().enumerate() {
            let mut x: Vec<f64> = if r.no_zl { zh.clone() } else { zh.iter().zip(&zl).map(|(a, b)| a + b).collect() };
            for il in 0..LPS {
                let slot = pass * LPS + il;
                let blk = il + if high != r.swap_stacks { LPS } else { 0 };
                let kslot = if r.share_kv { slot % (SLOTS / 2) } else { slot };
                let p = |s: &str| get(&format!("blk.{blk}.{s}.weight"));
                let xn = rms(&x);
                let mut q = mul(p("attn_q"), &xn);
                let mut k = mul(p("attn_k"), &xn);
                let v = mul(p("attn_v"), &xn);
                q.chunks_mut(HD).chain(k.chunks_mut(HD)).for_each(|h| rotate(h, pos, r.adjacent_rope));
                let (k16, v16): (Vec<f64>, Vec<f64>) = (k.iter().map(|&a| through_f16(a)).collect(), v.iter().map(|&a| through_f16(a)).collect());
                if ks[kslot].len() > pos {
                    (ks[kslot][pos], vs[kslot][pos]) = (k16, v16);
                } else {
                    ks[kslot].push(k16);
                    vs[kslot].push(v16);
                }
                let mut att = vec![0f64; qd];
                for h in 0..HEADS {
                    let g = h / group;
                    let sc: Vec<f64> = (0..=pos).map(|t| (0..HD).map(|d| q[h * HD + d] * ks[kslot][t][g * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..HD {
                        att[h * HD + d] = (0..=pos).map(|t| e[t] / z * vs[kslot][t][g * HD + d]).sum();
                    }
                }
                // the gate reads the normed input of the attention and multiplies its output before `attn_output`
                if !r.no_gate {
                    let gate = mul(p("attn_gate"), &xn);
                    att.iter_mut().zip(&gate).for_each(|(a, g)| *a /= 1.0 + (-g).exp());
                }
                let o = mul(p("attn_output"), &att);
                x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
                let xn = rms(&x);
                let (gt, up) = (mul(p("ffn_gate"), &xn), mul(p("ffn_up"), &xn));
                let m: Vec<f64> = gt.iter().zip(&up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
                let d = mul(p("ffn_down"), &m);
                x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
            }
            // every call of a stack ends with the weightless norm
            if !r.no_stack_norm {
                x = rms(&x);
            }
            if high {
                zh = x;
            } else {
                zl = x;
            }
        }
        if pos == tokens.len() - 1 {
            // no output norm of its own: the head reads zH
            last = mul(get("output.weight"), &zh);
        }
    }
    last
}

// ---------------------------------------------------------------------------------------------------------------- runs and checks

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

/// Feeds `tokens` in pieces of the given sizes (the last size repeats); a piece of one token goes through the one-token path.
fn run(m: &Model, tokens: &[u32], sizes: &[usize]) -> super::Session {
    let mut s = m.new_session(64);
    let (mut i, mut k) = (0, 0);
    while i < tokens.len() {
        let end = (i + sizes[k.min(sizes.len() - 1)]).min(tokens.len());
        if end - i == 1 {
            m.forward(&mut s, tokens[i], i, end == tokens.len());
        } else {
            m.forward_batch(&mut s, &tokens[i..end], i, end == tokens.len());
        }
        (i, k) = (end, k + 1);
    }
    s
}

fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "logits length");
    got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn tolerance(want: &[f64]) -> f64 {
    5e-3 * want.iter().fold(1f64, |s, v| s.max(v.abs()))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The engine (one token at a time and in batches) against the reference, on two sets of weights.
#[test]
fn a76_hrm_the_engine_matches_the_f64_reference() {
    for seed in [7u64, 11] {
        let w = weights(seed);
        let m = load(&w);
        let t = toks(20, seed as u32);
        let want = reference(&Rules::default(), &w, &t);
        let tol = tolerance(&want);
        for sizes in [&[1usize][..], &[20], &[9, 5]] {
            let d = worst(&run(&m, &t, sizes).logits, &want);
            assert!(d < tol, "seed {seed}, pieces {sizes:?}: {d} from the reference (tolerance {tol})");
        }
    }
}

/// The comparison proves nothing unless the reference reacts to what is special here: which stack a pass runs, what enters a pass, the cycles,
/// the norm that ends a pass, one cache per pass, the gate, the embedding scale, the learned start of the low state and the RoPE pairing.
#[test]
fn a76_hrm_the_schedule_is_visible_in_the_reference() {
    let (w, t) = (weights(7), toks(20, 7));
    let d = Rules::default();
    let right = reference(&d, &w, &t);
    let tol = tolerance(&right);
    for (what, other) in [
        ("the low and the high stack swapped", Rules { swap_stacks: true, ..d }),
        ("zL not added to the input of a pass", Rules { no_zl: true, ..d }),
        ("the second cycle shares the caches of the first", Rules { share_kv: true, ..d }),
        ("no norm at the end of a pass", Rules { no_stack_norm: true, ..d }),
        ("no gate", Rules { no_gate: true, ..d }),
        ("no embedding scale", Rules { no_scale: true, ..d }),
        ("z_l_init taken as zero", Rules { zero_init: true, ..d }),
        ("the high pass first in every cycle", Rules { high_first: true, ..d }),
        ("adjacent RoPE pairs", Rules { adjacent_rope: true, ..d }),
        ("the two stacks once, without cycles", Rules { no_cycles: true, ..d }),
    ] {
        let diff = reference(&other, &w, &t).iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        eprintln!("hrm {what}: {diff:.3e} (tolerance {tol:.2e})");
        assert!(diff > 3.0 * tol, "{what}: almost the same logits ({diff}, tolerance {tol})");
    }
}

/// Every way to cut the prompt gives the same logits and the same KV bytes in all 16 slots, bit for bit, with quantized weights, repacked or not.
#[test]
fn a76_hrm_batch_equals_sequential_bit_for_bit() {
    let w = weights(21);
    // float activations (the default of this architecture) and the 8-bit ones (the diagnostic switch; here the test key of the file)
    for (repack, int_act) in [(false, false), (true, false), (false, true), (true, true)] {
        let extra: Vec<(&str, Value)> = if int_act { vec![("test.int_act", Value::B(true))] } else { Vec::new() };
        let m = Model::from_gguf(gguf(&w, true, &extra, &[]), repack).expect("the quantized synthetic model");
        assert_eq!(hrm::float_act(&m.gguf), !int_act);
        let t = toks(19, 3);
        let one = run(&m, &t, &[1]);
        assert_eq!(one.k.len(), SLOTS, "one cache per layer of every pass");
        assert!(one.k.iter().all(|k| k[..t.len() * KV_HEADS * HD].iter().any(|&x| x != 0)), "every slot was written");
        for sizes in [&[19usize][..], &[8, 11], &[5, 1, 7], &[1, 18], &[18, 1]] {
            let b = run(&m, &t, sizes);
            assert!(one.k == b.k && one.v == b.v, "pieces {sizes:?} repack {repack} int {int_act}: KV bytes differ");
            assert!(bits(&one.logits) == bits(&b.logits), "pieces {sizes:?} repack {repack} int {int_act}: logits differ");
        }
    }
}

/// The weights as the quantized file of `gguf(w, true, ..)` holds them (each row quantized and read back), for the reference of the float path.
fn as_stored(w: &Weights) -> Weights {
    w.iter()
        .map(|(name, (v, dims))| {
            if dims.len() == 1 {
                return (name.clone(), (v.clone(), dims.clone()));
            }
            let dtype = if name.contains("ffn_gate") || name.contains("ffn_up") { Dtype::Q4_0 } else { Dtype::Q8_0 };
            let rs = row_size(dtype, dims[0]);
            let mut back = vec![0f32; v.len()];
            let mut bytes = vec![0u8; rs];
            for (r, o) in v.chunks(dims[0]).zip(back.chunks_mut(dims[0])) {
                quantize_row(dtype, r, &mut bytes);
                dequant_row(dtype, &bytes, o);
            }
            (name.clone(), (back, dims.clone()))
        })
        .collect()
}

/// Float activations by default and per model (see `hrm.rs`): a quantized HRM-Text file multiplies with float activations, is not repacked, and
/// then computes the exact product of the weights the file holds (the f64 reference over those weights); the same file marked for the 8-bit
/// path is another computation; a file of another architecture is not touched by any of this.
#[test]
fn a76_hrm_float_activations_by_default_and_per_model() {
    let w = weights(21);
    let (gf, gi) = (gguf(&w, true, &[], &[]), gguf(&w, true, &[("test.int_act", Value::B(true))], &[]));
    assert!(hrm::float_act(&gf), "the default of the architecture");
    assert!(!hrm::float_act(&gi), "the switch back, per file in the tests");
    assert!(!hrm::repack_allowed(&gf, true), "a repacked tensor has only 8-bit kernels");
    assert!(hrm::repack_allowed(&gi, true) && !hrm::repack_allowed(&gi, false) && !hrm::repack_allowed(&gf, false));
    // a model that is not HRM-Text (no schedule key): 8-bit activations and repacking as always
    let other = gguf(&w, true, &[], &["hrm.layers_per_stack"]);
    assert!(!hrm::float_act(&other) && hrm::repack_allowed(&other, true));

    let (mf, mi) = (Model::from_gguf(gf, true).expect("float model"), Model::from_gguf(gi, true).expect("8-bit model"));
    let plain = |m: &Model| m.layers.iter().all(|l| [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().all(|t| t.rep.is_none()) && l.muse.as_ref().is_some_and(|g| g.gate.rep.is_none()));
    assert!(plain(&mf), "no tensor of the float model is repacked");
    let t = toks(12, 5);
    let (a, b) = (run(&mf, &t, &[1]), run(&mi, &t, &[1]));
    assert!(bits(&a.logits) != bits(&b.logits), "float and 8-bit activations must be two computations");
    let want = reference(&Rules::default(), &as_stored(&w), &t);
    let (tol, d) = (tolerance(&want), worst(&a.logits, &want));
    assert!(d < tol, "the float path is {d} from the exact product of the stored weights (tolerance {tol})");
    eprintln!("hrm float path {d:.3e}, 8-bit path {:.3e} from the exact product (tolerance {tol:.2e})", worst(&b.logits, &want));
    // batches of the float path against the same reference too
    let d = worst(&run(&mf, &t, &[5, 7]).logits, &want);
    assert!(d < tol, "the batched float path is {d} from the exact product (tolerance {tol})");
}

/// Several conversations at the same time: the shared pass (`multi.rs`) does not take this model, so each token of each conversation goes
/// through `forward`, and the two states of a pass (zH, zL) live only inside that call. Two conversations advanced in turns get the bits they
/// get alone, and so does one whose prompt is read in a batch between the tokens of the other.
#[test]
fn a76_hrm_several_conversations_equal_one_at_a_time() {
    let m = load(&weights(13));
    assert!(!m.multi_supported(), "a looped, gated layer list: not served by the shared pass");
    let (p1, p2) = (toks(11, 4), toks(6, 6));
    let (c1, c2) = ([73u32, 105, 9, 200], [41u32, 7, 88, 150]);
    let alone: Vec<(Vec<Vec<u32>>, Vec<Vec<u16>>, Vec<Vec<u16>>)> = [(&p1, &c1), (&p2, &c2)]
        .iter()
        .map(|(p, c)| {
            let mut s = m.new_session(64);
            m.forward_batch(&mut s, p, 0, true);
            let mut each = vec![bits(&s.logits)];
            for (i, &t) in c.iter().enumerate() {
                m.forward(&mut s, t, p.len() + i, true);
                each.push(bits(&s.logits));
            }
            (each, s.k.clone(), s.v.clone())
        })
        .collect();
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    m.forward_batch(&mut s1, &p1, 0, true);
    assert!(bits(&s1.logits) == alone[0].0[0]);
    // the first tokens of conversation 1 before the prompt of conversation 2 is read
    m.forward(&mut s1, c1[0], p1.len(), true);
    assert!(bits(&s1.logits) == alone[0].0[1]);
    m.forward_batch(&mut s2, &p2, 0, true);
    assert!(bits(&s2.logits) == alone[1].0[0]);
    for i in 0..c1.len() {
        if i > 0 {
            m.forward(&mut s1, c1[i], p1.len() + i, true);
            assert!(bits(&s1.logits) == alone[0].0[i + 1], "conversation 1, token {i}: the logits differ from the ones of the conversation alone");
        }
        m.forward(&mut s2, c2[i], p2.len() + i, true);
        assert!(bits(&s2.logits) == alone[1].0[i + 1], "conversation 2, token {i}: the logits differ from the ones of the conversation alone");
    }
    assert!(s1.k == alone[0].1 && s1.v == alone[0].2 && s2.k == alone[1].1 && s2.v == alone[1].2, "the KV bytes differ");
}

#[test]
fn a76_hrm_the_loader_reads_the_layout() {
    let m = load(&weights(5));
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.window), (SLOTS, EMBD, HEADS, KV_HEADS, HD, FF, 0, 0), "n_layer counts the cache slots");
    assert_eq!(m.layers.len(), 2 * LPS, "each weight layer is loaded once");
    assert_eq!(m.loop_plan(), (LPS, PASSES, false), "the loops walk the slots stack by stack; the norm between passes is the hook's");
    assert!(!c.rope_norm, "llama.cpp: LLAMA_ROPE_TYPE_NEOX for hrm_text");
    assert!((c.embed_scale - SCALE).abs() < 1e-6, "embedding_scale of the file: {}", c.embed_scale);
    assert_eq!(c.rope_mscale, 1.0);
    assert!(hrm::runs(&m) && !m.is_muse(), "the gate of Muse Glimmer without its embedding norm");
    assert!(m.layers.iter().all(|l| l.muse.as_ref().is_some_and(|g| g.gate.rows == HEADS * HD && g.gate.cols == EMBD)), "every weight layer has the gate");
    // weightless norms: vectors of ones
    assert!(m.out_norm.len() == EMBD && m.out_norm.iter().all(|&x| x == 1.0));
    assert!(m.layers.iter().all(|l| l.attn_norm.iter().chain(&l.ffn_norm).all(|&x| x == 1.0) && l.attn_norm.len() == EMBD && l.ffn_norm.len() == EMBD));
    assert!(m.layers.iter().all(|l| l.q_norm.is_empty() && l.k_norm.is_empty() && l.post_attn_norm.is_empty() && l.post_ffn_norm.is_empty() && !l.swa && !l.nope && !l.local));
    assert!(m.gpu_view().is_err_and(|e| e.contains("HRM")), "CPU only");
    let s = m.new_session(8);
    assert_eq!((s.k.len(), s.v.len()), (SLOTS, SLOTS));
    assert!(s.k.iter().chain(&s.v).all(|x| x.len() == 8 * KV_HEADS * HD), "every slot keeps K and V of the whole context");
    // low, low, low, high, twice: blk.0/1 are the low stack and blk.2/3 the high one
    let p = hrm::plan_of(&m.gguf).expect("the plan of a loaded model");
    assert_eq!((0..SLOTS).map(|s| p.weight_of(s)).collect::<Vec<_>>(), vec![0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 0, 1, 0, 1, 2, 3]);
}

/// The arithmetic of the two published layouts (headers read by the survey of the round): 128 slots over 32 weight layers, 48 over 12.
#[test]
fn a76_hrm_the_plan_of_the_published_files() {
    let big = Plan { lps: 16, h_cycles: 2, l_cycles: 3, embed_scale: 39.191_837 };
    assert_eq!((big.passes(), big.slots(), big.weight_layers()), (8, 128, 32));
    // llama.cpp: slot_base = (h * (l_cycles + 1) + l) * lps, blk_base = l == l_cycles ? lps : 0
    for (slot, blk) in [(0, 0), (15, 15), (16, 0), (47, 15), (48, 16), (63, 31), (64, 0), (111, 15), (112, 16), (127, 31)] {
        assert_eq!(big.weight_of(slot), blk, "slot {slot}");
    }
    assert_eq!((0..8).map(|p| big.is_high(p)).collect::<Vec<_>>(), vec![false, false, false, true, false, false, false, true]);
    let mini = Plan { lps: 6, h_cycles: 2, l_cycles: 3, embed_scale: 32.0 };
    assert_eq!((mini.slots(), mini.weight_layers(), mini.weight_of(17), mini.weight_of(18), mini.weight_of(47)), (48, 12, 5, 6, 11));
}

#[test]
fn a76_hrm_variants_that_would_run_wrong_are_refused() {
    let w = weights(5);
    let refused = |g: Gguf, word: &str| {
        let e = Model::from_gguf(g, false).err().unwrap_or_else(|| panic!("{word}: must be refused"));
        assert!(e.contains(word), "{word}: {e}");
    };
    // llama.cpp: lps * h_cycles * (l_cycles + 1) must be block_count
    refused(gguf(&w, false, &[("block_count", Value::U(2 * LPS as u64))], &[]), "block_count");
    refused(gguf(&w, false, &[("hrm.l_cycles", Value::U(2))], &[]), "block_count");
    refused(gguf(&w, false, &[("hrm.h_cycles", Value::U(0))], &[]), "block_count");
    // the three keys have no default in llama.cpp
    refused(gguf(&w, false, &[], &["hrm.layers_per_stack"]), "layers_per_stack");
    refused(gguf(&w, false, &[], &["hrm.l_cycles"]), "l_cycles");
    refused(gguf(&w, false, &[("rope.scaling.type", Value::S("yarn".into()))], &[]), "rope.scaling.type");
    // the learned start of the low state
    let mut no_init = w.clone();
    no_init.remove("hrm.z_l_init");
    refused(gguf(&no_init, false, &[], &[]), "z_l_init");
    let mut short = w.clone();
    short.insert("hrm.z_l_init".into(), (vec![0.5; EMBD / 2], vec![EMBD / 2]));
    refused(gguf(&short, false, &[], &[]), "z_l_init");
    // tensors llama.cpp does not read for this architecture
    for name in ["blk.1.attn_norm.weight", "blk.3.ffn_norm.weight", "output_norm.weight"] {
        let mut extra = w.clone();
        extra.insert(name.into(), (vec![1.5; EMBD], vec![EMBD]));
        refused(gguf(&extra, false, &[], &[]), name);
    }
    let mut no_gate = w.clone();
    no_gate.remove("blk.2.attn_gate.weight");
    refused(gguf(&no_gate, false, &[], &[]), "attn_gate");
    // a file that is not marked as a prefix language model and has no embedding scale still loads (both keys are optional in llama.cpp)
    let m = Model::from_gguf(gguf(&w, false, &[], &["hrm.prefix_lm", "embedding_scale"]), false).expect("the optional keys");
    assert_eq!(m.cfg.embed_scale, 1.0, "no scale without the key");
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// The ids of a text without merges in the test vocabulary: one per character.
fn chars(s: &str) -> Vec<u32> {
    s.bytes().map(u32::from).collect()
}

/// `gpt2` + `gemma4` is the Gemma 4 tokenizer: spaces as U+2581, no word split (the merge crosses a space), a run of newlines that is a token.
#[test]
fn a76_hrm_the_vocabulary_is_read_as_gemma4() {
    let m = load(&weights(5));
    assert_eq!(m.tok.encode_plain("a a"), vec![97, SP_A], "the space joins the next letter through the merge");
    assert_eq!(m.tok.encode_plain("b a\n\nb"), vec![98, SP_A, NL2, 98], "two newlines are one token");
    assert_eq!(m.tok.encode_plain("b\n\n\nb"), vec![98, 10, 10, 10, 98], "three are not a token: one by one");
    assert_eq!(m.tok.encode_plain("x y"), vec![120, 32, 121], "the space alone is the U+2581 token");
    assert_eq!(m.tok.render_all(&[98, SP_A, 32, 121]), "b a y", "and it is written back as a space");
    assert_eq!(m.tok.bos(), Some(BOS));
}

/// Only the pair `gpt2` + `gemma4` under this architecture is read as the Gemma 4 tokenizer.
#[test]
fn a76_hrm_only_the_pair_of_the_files_selects_the_gemma4_tokenizer() {
    let g = gguf(&weights(5), false, &[], &[]);
    assert!(hrm::gemma4_vocab(&g, "gpt2"));
    assert!(!hrm::gemma4_vocab(&g, "llama"));
    let mut other = gguf(&weights(5), false, &[], &[]);
    other.meta.insert("tokenizer.ggml.pre".to_string(), Value::S("llama-bpe".into()));
    assert!(!hrm::gemma4_vocab(&other, "gpt2"));
    let mut arch = gguf(&weights(5), false, &[], &[]);
    arch.meta.insert("general.architecture".to_string(), Value::S("qwen3".into()));
    assert!(!hrm::gemma4_vocab(&arch, "gpt2"), "another architecture keeps its own reading");
}

#[test]
fn a76_hrm_the_prompt_is_the_one_of_the_file_template() {
    let m = load(&weights(5));
    assert!(m.tok.is_generic_chat(), "rendered from the Jinja of the file");
    let nl = 10u32;
    // thinking off (what the cards describe: "thinking disabled"): no system turn unless the chat has one
    let got = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
    assert_eq!(got, [vec![BOS, TURN], chars("user"), vec![nl], chars("Hi"), vec![TURN_END, nl, TURN], chars("model"), vec![nl]].concat(), "one BOS, a user turn, the open model turn");

    // a system message and a history: the assistant is written as `model`
    let got = m.tok.chat_prompt_think(&[msg("system", "Be brief."), msg("user", "b"), msg("assistant", "c"), msg("user", "d")], None, false);
    let want = [
        vec![BOS, TURN],
        chars("system"),
        vec![nl],
        chars("Be brief."),
        vec![TURN_END, nl, TURN],
        chars("user"),
        vec![nl, 98, TURN_END, nl, TURN],
        chars("model"),
        vec![nl, 99, TURN_END, nl, TURN],
        chars("user"),
        vec![nl, 100, TURN_END, nl, TURN],
        chars("model"),
        vec![nl],
    ]
    .concat();
    assert_eq!(got, want, "system, user, model, user, model");

    // thinking on: the template opens a system turn with `<|think|>`
    let got = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, true);
    assert_eq!(got, [vec![BOS, TURN], chars("system"), vec![nl, THINK, nl, TURN_END, nl, TURN], chars("user"), vec![nl], chars("Hi"), vec![TURN_END, nl, TURN], chars("model"), vec![nl]].concat());

    // a typed control text stays text
    let typed = m.tok.chat_prompt_think(&[msg("user", "x <turn|> y")], None, false);
    assert_eq!(typed.iter().filter(|&&t| t == TURN_END).count(), 1, "a user cannot write the end of a turn: {typed:?}");
    assert_eq!(typed.iter().filter(|&&t| t == TURN).count(), 2);
}

#[test]
fn a76_hrm_the_end_tokens() {
    let m = load(&weights(5));
    assert_eq!(m.tok.eos, vec![TURN_END, EOS, TOOL_RESPONSE], "the EOS of the file and the texts llama.cpp ends a Gemma 4 answer at");
    assert_eq!(hrm::stops(7, |t| if t == "<eos>" { Some(9) } else { None }), vec![7, 9]);
    assert_eq!(hrm::stops(7, |t| if t == "<turn|>" { Some(7) } else { None }), vec![7]);
}

/// A real file (a published GGUF, 1B or Mini): it loads, the schedule is the one of the header, the prompt read in one batch equals the prompt
/// read token by token (logits and KV bytes of every slot) and the best tokens are printed for the comparison with llama-server. CAUSAL mode.
/// BURITI_TEST_HRM=<file.gguf> <test exe> a76_hrm_real_file --ignored --nocapture
#[test]
#[ignore]
fn a76_hrm_real_file_loads_and_both_paths_agree() {
    let path = std::env::var("BURITI_TEST_HRM").expect("set BURITI_TEST_HRM to the GGUF");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    let p = hrm::plan_of(&m.gguf).expect("an hrm_text file");
    println!("PLAN {p:?} SLOTS {} WEIGHT_LAYERS {} N_EMBD {} HEADS {}/{} HD {}", m.cfg.n_layer, m.layers.len(), m.cfg.n_embd, m.cfg.n_head, m.cfg.n_kv, m.cfg.head_dim);
    assert_eq!((m.cfg.n_layer, m.layers.len()), (p.slots(), p.weight_layers()));
    println!("EOS {:?} BOS {:?} GENERIC {}", m.tok.eos, m.tok.bos(), m.tok.is_generic_chat());
    println!("FLOAT_ACT {} (false only with BURITI_HRM_INT_ACT=1)", hrm::float_act(&m.gguf));
    // what the loader took from the file: every number the forward pass uses, and the type and shape of every tensor (to compare the two files)
    let c = &m.cfg;
    println!("CFG eps {:e} embed_scale {} n_rot {} rope_norm {} rope_mscale {} att_scale {} residual_scale {} logit_scale {} n_ff {} n_vocab {} window {} gelu {}", c.eps, c.embed_scale, c.n_rot, c.rope_norm, c.rope_mscale, c.att_scale, c.residual_scale, c.logit_scale, c.n_ff, c.n_vocab, c.window, c.gelu);
    println!("FREQ {:?} (of {}) LOOP {:?} OUT_NORM_ONES {}", &m.inv_freq[..3.min(m.inv_freq.len())], m.inv_freq.len(), m.loop_plan(), m.out_norm.iter().all(|&x| x == 1.0));
    let ty = |t: &super::Tensor| format!("{} {}x{}{}", Dtype::NAMES[t.dtype as usize], t.rows, t.cols, if t.rep.is_some() { " repacked" } else { "" });
    println!("TENSOR token_embd {} | output {}", ty(&m.embd), ty(&m.output));
    let init = super::load_vec(&m.gguf, "hrm.z_l_init").expect("hrm.z_l_init");
    let rms = |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
    println!("Z_L_INIT len {} rms {:.5} max {:.4} type {:?}", init.len(), rms(&init), init.iter().fold(0f32, |a, b| a.max(b.abs())), m.gguf.tensors.get("hrm.z_l_init").map(|t| (t.ggml_type, t.dims.clone())));
    for (i, l) in m.layers.iter().enumerate() {
        println!(
            "BLK {i} ({}) q {} | k {} | v {} | gate {} | o {} | ffn_gate {} | ffn_up {} | ffn_down {} | norms ones {} | biases {} | q_norm {} swa {} nope {} local {}",
            if i < p.lps { "low" } else { "high" },
            ty(&l.wq),
            ty(&l.wk),
            ty(&l.wv),
            l.muse.as_ref().map_or("MISSING".to_string(), |g| ty(&g.gate)),
            ty(&l.wo),
            ty(&l.w_gate),
            ty(&l.w_up),
            ty(&l.w_down),
            l.attn_norm.iter().chain(&l.ffn_norm).all(|&x| x == 1.0),
            l.bq.len() + l.bk.len() + l.bv.len() + l.bo.len(),
            l.q_norm.len() + l.k_norm.len(),
            l.swa,
            l.nope,
            l.local
        );
    }
    // every tensor of the file the loader did NOT read would be a silent difference from llama.cpp (which refuses a file with unknown tensors)
    let known = |n: &str| n == "token_embd.weight" || n == "output.weight" || n == "hrm.z_l_init" || (n.starts_with("blk.") && ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_qkv.weight", "attn_gate.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].iter().any(|s| n.ends_with(s)));
    let mut unread: Vec<&String> = m.gguf.tensors.keys().filter(|n| !known(n)).collect();
    unread.sort();
    println!("TENSORS in the file {} | not read by the loader {:?}", m.gguf.tensors.len(), unread);
    let mut keys: Vec<(&String, String)> = m.gguf.meta.iter().filter(|(k, _)| k.starts_with("hrm_text.") || k.starts_with("general.") || (k.starts_with("tokenizer.") && !k.ends_with(".tokens") && !k.ends_with(".merges") && !k.ends_with(".token_type") && !k.ends_with(".scores") && !k.ends_with("chat_template"))).map(|(k, v)| (k, format!("{v:?}"))).collect();
    keys.sort();
    for (k, v) in keys {
        println!("KEY {k} = {}", v.chars().take(120).collect::<String>());
    }
    for thinking in [false, true] {
        let chat = m.tok.chat_prompt_think(&[msg("system", "Be brief."), msg("user", "Hvad er hovedstaden i Danmark?"), msg("assistant", "K\u{f8}benhavn."), msg("user", "Write one sentence about the year 2026 and the number 12345.")], None, thinking);
        println!("CHAT thinking={thinking} {chat:?}");
        println!("TEXT thinking={thinking} {}", m.tok.render_all(&chat));
    }
    let chat = m.tok.chat_prompt_think(&[msg("user", "Hvad er hovedstaden i Danmark?")], None, false);
    let ids = &chat[..chat.len().min(24)];
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == ids.len());
    }
    m.forward_batch(&mut b, ids, 0, true);
    assert!(a.logits.iter().all(|v| v.is_finite()), "logits are finite");
    let mut order: Vec<usize> = (0..a.logits.len()).collect();
    order.sort_by(|&i, &j| a.logits[j].total_cmp(&a.logits[i]));
    println!("TOP {:?}", order[..5].iter().map(|&i| (i, m.tok.render_all(&[i as u32]), a.logits[i])).collect::<Vec<_>>());
    assert!(a.k == b.k && a.v == b.v, "the KV bytes of the two paths differ");
    assert!(bits(&a.logits) == bits(&b.logits), "the logits of the two paths differ");
}
