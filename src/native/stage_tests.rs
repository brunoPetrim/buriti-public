//! Pipeline stages (`stage.rs`, round a22, ROADMAP item 76): a model run as two, three or five stages in ONE process must give the SAME
//! BITS as the whole model, for token by token, one batch and chunked prefill, with the hidden vectors handed over directly and through
//! the byte format of the future network transport. The synthetic models have five layers, head dimension 32 (so the 8-bit KV cache is
//! eligible), Q8_0 projections (the int8 kernels, with and without the repacked layout) and arch llama, qwen2 (biases) and qwen3 (q/k norms).
//!
//! Planted bugs (`BURITI_PLANT_A22_STAGE=n`, read under `cfg(test)`): 1 the range includes one layer too many (boundary off by one: caught by
//! the matrix and the poison test); 2 a wrong position at every stage after the first (the matrix); 3 a stage allocates the KV of every layer
//! (`stage_sessions_keep_kv_only_for_their_layers`, and the matrix); 4 the final norm is applied on the output of a stage that is not the
//! last (the matrix); 5 the hidden vectors lose their low half on the wire (the matrix with `wire` and `wire_round_trip_is_bit_exact`);
//! 6 the checksum is not verified and 7 bytes after the payload are accepted (`wire_refuses_malformed_buffers`); 8 the loader loads the
//! layers outside the range too (the matrix: the pruned files do not have them).
//!
//! Not covered: a real model file (only synthetic ones), two processes or machines, the GPU path (stages are CPU only), speed.

use super::lora_tests::{bpe_vocab, encode, prompt, vocab_size, write_gguf, Tn, F32, Q8_0};
use super::new_arch_tests::{lcg, tmp_path, W};
use super::stage::{decode_hidden, encode_hidden, Span, Stage, StageIn, StageOut, WIRE_HEADER};
use super::*;

pub(crate) const NL: usize = 5;
pub(crate) const SE: usize = 64;
const SH: usize = 4;
const SKV: usize = 2;
const SHD: usize = 32;
const SFF: usize = 96;
pub(crate) const CTX: usize = 64;

type Wt = (String, usize, usize, Vec<f32>);

fn mat(out: &mut Vec<Wt>, s: &mut u64, name: String, rows: usize, cols: usize) {
    let k = 1.5 / (cols as f32).sqrt() * 1.7;
    let v: Vec<f32> = (0..rows * cols).map(|_| lcg(s) * k).collect();
    out.push((name, rows, cols, v));
}

fn vecw(out: &mut Vec<Wt>, s: &mut u64, name: String, len: usize, base: f32, spread: f32) {
    let v: Vec<f32> = (0..len).map(|_| base + lcg(s) * spread).collect();
    out.push((name, 1, len, v));
}

fn weights(arch: &str, seed: u64) -> Vec<Wt> {
    let v = vocab_size(arch);
    let mut s = seed;
    let mut out = Vec::new();
    mat(&mut out, &mut s, "token_embd.weight".into(), v, SE);
    mat(&mut out, &mut s, "output.weight".into(), v, SE);
    vecw(&mut out, &mut s, "output_norm.weight".into(), SE, 1.0, 0.3);
    for i in 0..NL {
        let p = |x: &str| format!("blk.{i}.{x}");
        mat(&mut out, &mut s, p("attn_q.weight"), SH * SHD, SE);
        mat(&mut out, &mut s, p("attn_k.weight"), SKV * SHD, SE);
        mat(&mut out, &mut s, p("attn_v.weight"), SKV * SHD, SE);
        mat(&mut out, &mut s, p("attn_output.weight"), SE, SH * SHD);
        mat(&mut out, &mut s, p("ffn_gate.weight"), SFF, SE);
        mat(&mut out, &mut s, p("ffn_up.weight"), SFF, SE);
        mat(&mut out, &mut s, p("ffn_down.weight"), SE, SFF);
        vecw(&mut out, &mut s, p("attn_norm.weight"), SE, 1.0, 0.3);
        vecw(&mut out, &mut s, p("ffn_norm.weight"), SE, 1.0, 0.3);
        if arch == "qwen3" {
            vecw(&mut out, &mut s, p("attn_q_norm.weight"), SHD, 1.0, 0.3);
            vecw(&mut out, &mut s, p("attn_k_norm.weight"), SHD, 1.0, 0.3);
        }
        if arch == "qwen2" {
            vecw(&mut out, &mut s, p("attn_q.bias"), SH * SHD, 0.0, 0.2);
            vecw(&mut out, &mut s, p("attn_k.bias"), SKV * SHD, 0.0, 0.2);
            vecw(&mut out, &mut s, p("attn_v.bias"), SKV * SHD, 0.0, 0.2);
        }
    }
    out
}

/// Does the stage `[lo, hi)` of a model with `NL` layers own this tensor?
fn owned(name: &str, lo: usize, hi: usize) -> bool {
    if let Some(rest) = name.strip_prefix("blk.") {
        let i: usize = rest.split('.').next().unwrap().parse().unwrap();
        return i >= lo && i < hi;
    }
    match name {
        "token_embd.weight" => lo == 0,
        "output.weight" | "output_norm.weight" => hi == NL,
        _ => true,
    }
}

/// Writes a GGUF with the tensors `keep` selects; the ones `poison` selects are filled with 0xFF (NaN in every format used here).
fn write(path: &std::path::Path, arch: &str, w: &[Wt], keep: &dyn Fn(&str) -> bool, poison: &dyn Fn(&str) -> bool) {
    let mut h = W::default();
    h.str("general.architecture", arch);
    let k = |s: &str| format!("{arch}.{s}");
    h.u32(&k("block_count"), NL as u32);
    h.u32(&k("context_length"), 512);
    h.u32(&k("embedding_length"), SE as u32);
    h.u32(&k("feed_forward_length"), SFF as u32);
    h.u32(&k("attention.head_count"), SH as u32);
    h.u32(&k("attention.head_count_kv"), SKV as u32);
    h.u32(&k("attention.key_length"), SHD as u32);
    h.f32(&k("attention.layer_norm_rms_epsilon"), 1e-6);
    h.f32(&k("rope.freq_base"), 10000.0);
    bpe_vocab(&mut h, arch);
    let ts: Vec<Tn> = w
        .iter()
        .filter(|(n, ..)| keep(n.as_str()))
        .map(|(n, r, c, v)| {
            let proj = n.starts_with("blk.") && n.ends_with(".weight") && !n.contains("norm");
            let ty = if proj || n == "output.weight" { Q8_0 } else { F32 };
            let dims = if *r == 1 { vec![*c] } else { vec![*c, *r] };
            let mut data = encode(ty, v, *c);
            if poison(n.as_str()) {
                data.iter_mut().for_each(|b| *b = 0xFF);
            }
            Tn { name: n.clone(), dims, ty, data }
        })
        .collect();
    write_gguf(&h, &ts, path);
}

pub(crate) struct Fx {
    pub(crate) arch: String,
    pub(crate) full: std::path::PathBuf,
    w: Vec<Wt>,
}

impl Drop for Fx {
    fn drop(&mut self) {
        std::fs::remove_file(&self.full).ok();
    }
}

/// A synthetic whole-model file (5 layers, width 64, vocabulary of `lora_tests`); the file is deleted when the value is dropped.
/// Used by the stage service tests of round a23 (`stage_service_tests.rs`, `pipeline_run_tests.rs`, `split_chat_tests.rs`).
pub(crate) fn fx(arch: &str, seed: u64) -> Fx {
    let w = weights(arch, seed);
    let full = tmp_path("stage-full");
    write(&full, arch, &w, &|_| true, &|_| false);
    Fx { arch: arch.to_string(), full, w }
}

/// The stages of a pipeline cut after the layers in `cuts` (strictly increasing, each in 1..NL); every stage is loaded from a file that
/// holds ONLY its tensors (`poison == false`) or from a file with all of them where the tensors it does not own are filled with NaN bytes.
fn build(fx: &Fx, cuts: &[usize], repack: bool, poison: bool) -> Vec<Stage> {
    let mut bounds = vec![0];
    bounds.extend_from_slice(cuts);
    bounds.push(NL);
    bounds
        .windows(2)
        .map(|b| {
            let (lo, hi) = (b[0], b[1]);
            let p = tmp_path("stage-part");
            if poison {
                write(&p, &fx.arch, &fx.w, &|_| true, &|n| !owned(n, lo, hi));
            } else {
                write(&p, &fx.arch, &fx.w, &|n| owned(n, lo, hi), &|_| false);
            }
            let st = Stage::load(&p, lo, hi, repack).unwrap_or_else(|e| panic!("load stage [{lo}, {hi}) of {}: {e}", fx.arch));
            std::fs::remove_file(&p).ok();
            assert_eq!(st.span(), Span::new(lo, hi, NL).unwrap());
            st
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// One step through every stage; `wire` sends the hidden vectors through `encode_hidden` / `decode_hidden` between stages.
fn step(st: &[Stage], ss: &mut [Session], toks: &[u32], start: usize, want: bool, wire: bool) -> Option<Vec<f32>> {
    let n = toks.len();
    let mut out = st[0].forward(&mut ss[0], StageIn::Tokens(toks), start, want).unwrap();
    for k in 1..st.len() {
        let h = match out {
            StageOut::Hidden(h) => h,
            _ => panic!("stage {} did not return hidden vectors", k - 1),
        };
        let h = if wire {
            let b = encode_hidden(n, SE, &h).unwrap();
            decode_hidden(&b, SE, 4096).unwrap().1
        } else {
            h
        };
        out = st[k].forward(&mut ss[k], StageIn::Hidden(&h), start, want).unwrap();
    }
    match out {
        StageOut::Logits(l) => Some(l),
        StageOut::Done => None,
        StageOut::Hidden(_) => panic!("the last stage returned hidden vectors"),
    }
}

/// The pipeline against the whole model over the same chunks; logits (when asked for) and, for the f16 cache, the KV bytes must be identical.
fn check(m: &Model, st: &[Stage], chunks: &[usize], wire: bool, q8: bool, what: &str) {
    let toks = prompt();
    assert!(chunks.iter().sum::<usize>() <= toks.len());
    let mut ws = m.new_session_kv(CTX, q8);
    let mut ss: Vec<Session> = st.iter().map(|s| s.new_session(CTX, q8)).collect();
    assert!(ss.iter().all(|s| s.kv_is_q8() == ws.kv_is_q8()), "{what}: cache type");
    let mut pos = 0;
    for (ci, &len) in chunks.iter().enumerate() {
        let last = ci + 1 == chunks.len();
        // the logits are asked for on every other chunk and on the last: both outcomes of the last stage are exercised
        let want = ci % 2 == 0 || last;
        let t = &toks[pos..pos + len];
        m.forward_batch(&mut ws, t, pos, want);
        let got = step(st, &mut ss, t, pos, want, wire);
        if want {
            assert_eq!(bits(&ws.logits), bits(&got.unwrap_or_else(|| panic!("{what}: no logits at chunk {ci}"))), "{what}: logits differ at chunk {ci} (position {pos}, {len} tokens)");
        } else {
            assert!(got.is_none(), "{what}: logits returned although not asked for");
        }
        pos += len;
    }
    // memory: the stages together hold exactly the KV of the whole model, each one only its share
    assert_eq!(ss.iter().map(|s| s.kv_bytes()).sum::<usize>(), ws.kv_bytes(), "{what}: KV bytes of the stages do not add up to the whole");
    for (k, s) in ss.iter().enumerate() {
        let sp = st[k].span();
        assert_eq!(s.kv_bytes() * NL, ws.kv_bytes() * (sp.hi - sp.lo), "{what}: stage {k} KV size");
    }
    if !q8 {
        let (wk, wv) = ws.kv();
        for (k, s) in ss.iter().enumerate() {
            let sp = st[k].span();
            let (sk, sv) = s.kv();
            for li in 0..NL {
                if li >= sp.lo && li < sp.hi {
                    assert!(sk[li] == wk[li] && sv[li] == wv[li], "{what}: KV bytes of layer {li} differ (stage {k})");
                } else {
                    assert!(sk[li].is_empty() && sv[li].is_empty(), "{what}: stage {k} allocated the KV of layer {li}, which it does not own");
                }
            }
        }
    }
}

fn chunkings() -> Vec<(&'static str, Vec<usize>)> {
    vec![("token by token", vec![1; 20]), ("one batch", vec![13]), ("chunked prefill then decode", vec![5, 1, 4, 3, 1, 8, 1, 1])]
}

#[test]
fn stages_equal_the_whole_model_bit_for_bit() {
    let cut_sets: [&[usize]; 5] = [&[], &[2], &[1, 3], &[2, 4], &[1, 2, 3, 4]];
    for arch in ["llama", "qwen2", "qwen3"] {
        let f = fx(arch, 0x5eed_0001 + arch.len() as u64);
        for repack in [false, true] {
            let m = Model::load_with(&f.full, repack).unwrap();
            for cuts in cut_sets {
                let st = build(&f, cuts, repack, false);
                assert_eq!(st.len(), cuts.len() + 1);
                for (name, chunks) in chunkings() {
                    for wire in [false, true] {
                        check(&m, &st, &chunks, wire, false, &format!("{arch} repack={repack} cuts={cuts:?} {name} wire={wire}"));
                    }
                }
            }
        }
    }
}

#[test]
fn stages_equal_the_whole_model_with_the_8_bit_kv_cache() {
    let f = fx("llama", 0x5eed_0002);
    let m = Model::load_with(&f.full, true).unwrap();
    assert!(m.supports_kv_q8(), "the synthetic model must be eligible for the 8-bit cache");
    let st = build(&f, &[2], true, false);
    for (name, chunks) in chunkings() {
        check(&m, &st, &chunks, true, true, &format!("q8 kv {name}"));
    }
}

#[test]
fn stages_token_by_token_equal_the_single_token_path_of_the_whole_model() {
    for repack in [false, true] {
        let f = fx("qwen3", 0x5eed_0003);
        let m = Model::load_with(&f.full, repack).unwrap();
        let st = build(&f, &[1, 3], repack, false);
        let toks = prompt();
        let mut ws = m.new_session(CTX);
        let mut ss: Vec<Session> = st.iter().map(|s| s.new_session(CTX, false)).collect();
        for (pos, &t) in toks.iter().take(16).enumerate() {
            m.forward(&mut ws, t, pos, true);
            let got = step(&st, &mut ss, &[t], pos, true, true).unwrap();
            assert_eq!(bits(&ws.logits), bits(&got), "repack={repack}: logits differ at position {pos} against `forward`");
        }
    }
}

#[test]
fn stages_never_touch_the_weights_outside_their_range() {
    // every tensor a stage does not own is NaN bytes in the file; any read of one would change the numbers (or fail the load)
    for arch in ["llama", "qwen3"] {
        let f = fx(arch, 0x5eed_0004);
        for repack in [false, true] {
            let m = Model::load_with(&f.full, repack).unwrap();
            for cuts in [&[2usize][..], &[1, 3][..]] {
                let st = build(&f, cuts, repack, true);
                for (name, chunks) in chunkings() {
                    check(&m, &st, &chunks, false, false, &format!("poisoned {arch} repack={repack} cuts={cuts:?} {name}"));
                }
            }
        }
    }
}

#[test]
fn stage_sessions_keep_kv_only_for_their_layers() {
    let f = fx("llama", 0x5eed_0005);
    let m = Model::load_with(&f.full, false).unwrap();
    let whole = m.new_session(CTX).kv_bytes();
    assert!(whole > 0);
    let st = build(&f, &[2, 4], false, false);
    let sizes: Vec<usize> = st.iter().map(|s| s.new_session(CTX, false).kv_bytes()).collect();
    assert_eq!(sizes, vec![whole * 2 / NL, whole * 2 / NL, whole / NL], "KV bytes per stage");
    assert_eq!(sizes.iter().sum::<usize>(), whole);
    // the loaded model of a middle stage holds neither the embedding nor the head, and the first one no head
    assert_eq!(st[1].model().embd.rows, 0);
    assert_eq!(st[1].model().output.rows, 0);
    assert!(st[1].model().out_norm.is_empty());
    assert!(st[0].model().embd.rows > 0 && st[0].model().output.rows == 0);
    assert!(st[2].model().output.rows > 0 && st[2].model().embd.rows == 0, "the last stage holds the separate head, not the embedding");
    // placeholders: the layers outside the range have no weights at all
    assert!(st[1].model().layers[0].wq.rows == 0 && st[1].model().layers[1].wq.rows == 0 && st[1].model().layers[2].wq.rows > 0);
}

#[test]
fn a_last_stage_with_a_tied_head_loads_the_embedding() {
    // no `output.weight` in the file: the head is the embedding (tied), so the last stage needs it and the first still does
    let arch = "llama";
    let w: Vec<Wt> = weights(arch, 0x5eed_0006).into_iter().filter(|(n, ..)| n.as_str() != "output.weight").collect();
    let full = tmp_path("stage-tied");
    write(&full, arch, &w, &|_| true, &|_| false);
    let m = Model::load_with(&full, false).unwrap();
    let last = tmp_path("stage-tied-last");
    write(&last, arch, &w, &|n| owned(n, 3, NL) || n == "token_embd.weight", &|_| false);
    let first = tmp_path("stage-tied-first");
    write(&first, arch, &w, &|n| owned(n, 0, 3), &|_| false);
    let st = vec![Stage::load(&first, 0, 3, false).unwrap(), Stage::load(&last, 3, NL, false).unwrap()];
    for p in [&full, &last, &first] {
        std::fs::remove_file(p).ok();
    }
    check(&m, &st, &[7, 1, 1], true, false, "tied head");
}

#[test]
fn other_architectures_and_bad_ranges_are_refused_with_a_clear_error() {
    for a in ["llama", "qwen2", "qwen3"] {
        assert!(stage::check_arch(a).is_ok());
    }
    for a in ["gemma3", "gemma4", "qwen3moe", "phi3", "qwen35", "gpt-oss", "starcoder2", "mistral3", "deepseek2", "granitemoe", "?"] {
        let e = stage::check_arch(a).unwrap_err();
        assert!(e.contains("can only run llama, qwen2 and qwen3") && e.contains(a), "{e}");
    }
    // a file of another architecture is refused by the loader before anything else
    let w = weights("llama", 0x5eed_0007);
    let p = tmp_path("stage-phi3");
    write(&p, "phi3", &w, &|_| true, &|_| false);
    let e = Stage::load(&p, 0, 2, false).err().expect("phi3 must be refused");
    std::fs::remove_file(&p).ok();
    assert!(e.contains("can only run"), "{e}");
    // ranges
    let f = fx("llama", 0x5eed_0008);
    for (lo, hi) in [(0, 0), (3, 2), (0, NL + 1), (NL, NL), (2, 2)] {
        let e = Stage::load(&f.full, lo, hi, false).err().unwrap_or_else(|| panic!("[{lo}, {hi}) must be refused"));
        assert!(e.contains("invalid layer range"), "{e}");
    }
    let s = |lo, hi| Span::new(lo, hi, 5).unwrap();
    assert_eq!((s(0, 5).first, s(0, 5).last), (true, true));
    assert_eq!((s(0, 2).first, s(0, 2).last), (true, false));
    assert_eq!((s(2, 4).first, s(2, 4).last), (false, false));
    assert_eq!((s(4, 5).first, s(4, 5).last), (false, true));
    assert!(s(1, 3).owns(1) && s(1, 3).owns(2) && !s(1, 3).owns(0) && !s(1, 3).owns(3));
}

#[test]
fn a_stage_refuses_the_wrong_input_and_a_foreign_session() {
    let f = fx("llama", 0x5eed_0009);
    let st = build(&f, &[2, 4], false, false);
    let mut s0 = st[0].new_session(CTX, false);
    let mut s1 = st[1].new_session(CTX, false);
    let hid = vec![0.5f32; 2 * SE];
    assert!(st[0].forward(&mut s0, StageIn::Hidden(&hid), 0, false).unwrap_err().contains("takes token ids"));
    assert!(st[1].forward(&mut s1, StageIn::Tokens(&[5, 6]), 0, false).unwrap_err().contains("hidden vectors, not token ids"));
    assert!(st[1].forward(&mut s1, StageIn::Hidden(&hid[..SE + 3]), 0, false).unwrap_err().contains("whole number of vectors"));
    assert!(st[1].forward(&mut s1, StageIn::Hidden(&[]), 0, false).is_err());
    let mut nan = hid.clone();
    nan[7] = f32::NAN;
    assert!(st[1].forward(&mut s1, StageIn::Hidden(&nan), 0, false).unwrap_err().contains("not finite"));
    let mut inf = hid.clone();
    inf[SE] = f32::INFINITY;
    assert!(st[1].forward(&mut s1, StageIn::Hidden(&inf), 0, false).is_err());
    assert!(st[0].forward(&mut s0, StageIn::Tokens(&[vocab_size("llama") as u32]), 0, false).unwrap_err().contains("outside the vocabulary"));
    assert!(st[0].forward(&mut s0, StageIn::Tokens(&[]), 0, false).unwrap_err().contains("empty"));
    assert!(st[0].forward(&mut s0, StageIn::Tokens(&[5, 6]), CTX - 1, false).unwrap_err().contains("do not fit"));
    assert!(st[1].forward(&mut s1, StageIn::Hidden(&hid), CTX - 1, false).unwrap_err().contains("do not fit"));
    // the session of the first stage has no KV for the layers of the second
    assert!(st[1].forward(&mut s0, StageIn::Hidden(&hid), 0, false).unwrap_err().contains("not created by this stage"));
    // none of the refused calls wrote anything
    assert!(s0.kv().0.iter().chain(s0.kv().1).all(|l| l.iter().all(|&b| b == 0)));
    assert!(s1.kv().0.iter().chain(s1.kv().1).all(|l| l.iter().all(|&b| b == 0)));
}

// ------------------------------------------------------------------------------------------------------------------- wire format

fn sample(n: usize, w: usize) -> Vec<f32> {
    let mut s = 0x77u64;
    let mut v: Vec<f32> = (0..n * w).map(|_| lcg(&mut s) * 100.0).collect();
    v[0] = f32::from_bits(0x7FC0_1234); // a NaN with a payload
    v[1] = -0.0;
    v[2] = f32::INFINITY;
    v[3] = f32::from_bits(1); // the smallest subnormal
    v[4] = f32::MAX;
    v[5] = f32::from_bits(0xFF80_0001); // a signalling NaN with the sign set
    v
}

#[test]
fn wire_round_trip_is_bit_exact() {
    for (n, w) in [(1, 8), (3, 64), (17, 32)] {
        let v = sample(n, w);
        let b = encode_hidden(n, w, &v).unwrap();
        assert_eq!(b.len(), WIRE_HEADER + n * w * 4);
        assert_eq!(&b[..4], b"BHV1");
        let (n2, v2) = decode_hidden(&b, w, 1024).unwrap();
        assert_eq!(n2, n);
        assert_eq!(bits(&v), bits(&v2), "{n}x{w}");
        // little endian: the first value starts right after the header
        assert_eq!(&b[WIRE_HEADER..WIRE_HEADER + 4], &v[0].to_bits().to_le_bytes());
    }
}

#[test]
fn wire_refuses_malformed_buffers() {
    let (n, w) = (3, 16);
    let v = sample(n, w);
    let good = encode_hidden(n, w, &v).unwrap();
    assert!(decode_hidden(&good, w, 3).is_ok());
    let err = |b: &[u8], width: usize, max: usize| decode_hidden(b, width, max).err().unwrap_or_else(|| panic!("the buffer must be refused"));
    // too short: empty, inside the header, one byte short
    assert!(err(&[], w, 9).contains("too short"));
    assert!(err(&good[..WIRE_HEADER - 1], w, 9).contains("too short"));
    assert!(err(&good[..good.len() - 1], w, 9).contains("header says"));
    assert!(err(&good[..WIRE_HEADER], w, 9).contains("header says"));
    // too long (bytes after the payload)
    let mut longer = good.clone();
    longer.push(0);
    assert!(err(&longer, w, 9).contains("header says"));
    // magic
    let mut m = good.clone();
    m[0] ^= 1;
    assert!(err(&m, w, 9).contains("magic"));
    // a bit flipped in the payload, in the token count, in the width and in the checksum itself
    for at in [WIRE_HEADER + 5, WIRE_HEADER, good.len() - 1, 12, 19] {
        let mut b = good.clone();
        b[at] ^= 0x10;
        assert!(err(&b, w, 9).contains("checksum"), "flip at {at}");
    }
    let mut b = good.clone();
    b[4] ^= 1; // the token count 3 becomes 2: the length no longer fits
    assert!(decode_hidden(&b, w, 9).is_err());
    let mut b = good.clone();
    b[8] ^= 1; // the width 16 becomes 17
    assert!(decode_hidden(&b, w, 9).is_err());
    // the receiver's expectations
    assert!(err(&good, w + 1, 9).contains("expects"));
    assert!(err(&good, w, 2).contains("over the limit"));
    // zero tokens / zero width in the header, and the encoder side
    for (nn, ww) in [(0u32, 16u32), (3, 0)] {
        let mut b = good.clone();
        b[4..8].copy_from_slice(&nn.to_le_bytes());
        b[8..12].copy_from_slice(&ww.to_le_bytes());
        assert!(err(&b, w, 9).contains("zero"));
    }
    assert!(encode_hidden(0, 16, &[]).is_err());
    assert!(encode_hidden(3, 0, &[]).is_err());
    assert!(encode_hidden(3, 16, &v[1..]).is_err());
    // a hostile header (both counts the largest u32) cannot ask for a huge allocation: refused on the 20 bytes
    let mut h = good[..WIRE_HEADER].to_vec();
    h[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
    h[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_hidden(&h, u32::MAX as usize, usize::MAX).is_err());
}
