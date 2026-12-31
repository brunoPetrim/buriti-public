//! Tests of TinyASR: the reader of the model file on files written here, the filterbank against a direct Fourier sum, every
//! unusual operator and the whole encoder of a tiny synthetic pack against the f64 code of `reference.rs`, the two searches on
//! hand-made tables whose answer is known, the text rules, the cutting of a recording, and one ignored test on the real pack.
//!
//! Which test catches which planted defect (`BURITI_PLANT_A74_TASR`): 1 to 4 `file_codes`, 5 `file_a_damaged`, 6 to 9
//! `fbank_matches`, 10 `op_swoosh`, 11 `op_bias_norm`, 12 `op_bypass`, 13 `op_positions`, 14 `op_self_attention`, 15 and 16
//! `op_convolution`, 17 and 18 `op_downsample`, 19, 28 and 29 `model_the_encoder`, 20 `model_decoder`, 21 `search_greedy`,
//! 22 `search_a_language`, 23 and 24 `search_beam`, 25 and 26 `text_pieces`, 27 `pieces_a_long_stretch`, 30 `pieces_silence`.

use std::io::Write;

use super::{
    encoder::{AttnWeights, BiasNorm, Conv, FeedForward, Layer, NonlinAttn, SelfAttn, Sizes},
    fbank::{frames_of, Fbank, BINS},
    reference::{self as naive, kit, layer_tensors, max_abs, max_diff, stored, to_m, Rng, StackCfg, HEADS, JOIN, PD, POS, QD, M},
    search::{block_ids, ModelScorer, Scorer, Token},
    text::Lang,
    tzf::{
        half,
        write::{quantize, Data, Writer},
        Tzf,
    },
    *,
};
use crate::{errcode::code_of, hfmodel::testkit::tmp_dir, native::f16::f32_to_f16};

const GO: &dyn Fn() -> bool = &|| false;
const SIZES: Sizes = Sizes { dim: 16, heads: HEADS, qd: QD, pd: PD, kernel: 7, pos_dim: POS };

/// `got` is the reference within `tol`, relative to its largest value.
fn close(what: &str, want: &M, got: &[f32], tol: f64) {
    let d = max_diff(want, got);
    assert!(d <= tol * (1.0 + max_abs(want)), "{what}: differs from the reference by {d} (its largest value is {})", max_abs(want));
}

fn plus(a: &M, b: &M) -> M {
    a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect()).collect()
}

fn random(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
    Rng(seed).vec(rows * cols, scale, 0.0)
}

fn parsed(w: &Writer) -> Tzf {
    Tzf::parse(&w.bytes()).unwrap()
}

/// The tensors of one layer of 16 channels under the name `l`.
fn layer_file(kernel: usize, seed: u64) -> Writer {
    let mut w = Writer::default();
    layer_tensors(&mut w, &mut Rng(seed), "l", 16, kernel, 20);
    w
}

fn sound(n: usize) -> Vec<f32> {
    let mut r = Rng(77);
    (0..n).map(|i| 0.2 * (i as f32 * 0.21).sin() + 0.1 * (i as f32 * 0.037).cos() * (i as f32 * 0.0009).sin() + 0.02 * r.next()).collect()
}

/// The tiny pack, loaded, and its file for the reference.
fn model() -> (TinyAsr, Tzf) {
    let b = kit(11).bytes();
    (TinyAsr::from_bytes(&b).unwrap(), Tzf::parse(&b).unwrap())
}

fn refused(w: &Writer) -> String {
    TinyAsr::from_bytes(&w.bytes()).err().expect("the pack was loaded")
}

// ------------------------------------------------------------------------------------------------ the file

fn small_file() -> Writer {
    Writer {
        cfg: vec![("a".into(), -5), ("n".into(), 7)],
        text: vec![("lang.0".into(), "en".into())],
        tensors: vec![
            // 2 rows of 5 weights in groups of 4: each row is completed to 8 codes, and the 3 extra ones are not zero here
            ("w4".into(), vec![2, 5], Data::Codes { bits: 4, group: 4, half_scales: true, codes: vec![-7, -3, 0, 5, 7, 1, 2, 3, 4, -6, 2, -1, -5, 6, -2, 7], scales: vec![0.5, 0.25, 2.0, 1.5] }),
            ("w8".into(), vec![3, 2, 2], Data::Codes { bits: 8, group: 4, half_scales: false, codes: vec![-127, 0, 1, 127, 5, -5, 50, -50, 100, 3, -128, 7], scales: vec![0.01, 0.5, 3.0] }),
            // an odd number of 4-bit codes: the last byte is half used
            ("odd".into(), vec![1, 3], Data::Codes { bits: 4, group: 3, half_scales: true, codes: vec![1, -2, 3], scales: vec![4.0] }),
            ("v".into(), vec![3], Data::F32(vec![1.5, -2.25, 1e-3])),
            ("s".into(), vec![], Data::F32(vec![1.25])),
        ],
        pieces: vec!["<blk>".into(), "\u{2581}\u{e9}".into()],
        ..Default::default()
    }
}

#[test]
fn a74_tasr_file_codes_scales_and_padding_read_back_exactly() {
    let mut f = parsed(&small_file());
    assert_eq!(f.get("w4").data, [-3.5, -1.5, 0.0, 2.5, 1.75, 8.0, -12.0, 4.0, -2.0, -7.5]);
    assert_eq!(f.get("w4").dims, [2, 5]);
    let w8: Vec<f32> = [(-127, 0.01f32), (0, 0.01), (1, 0.01), (127, 0.01), (5, 0.5), (-5, 0.5), (50, 0.5), (-50, 0.5), (100, 3.0), (3, 3.0), (-128, 3.0), (7, 3.0)].iter().map(|&(c, s)| c as f32 * s).collect();
    assert_eq!(f.get("w8").data, w8);
    assert_eq!(f.get("odd").data, [4.0, -8.0, 12.0]);
    assert_eq!(f.get("v").data, [1.5, -2.25, 1e-3]);
    assert!(f.get("s").dims.is_empty() && f.get("s").data == [1.25]);
    assert_eq!((f.cfg["a"], f.text["lang.0"].as_str(), f.pieces.len(), f.pieces[1].as_str()), (-5, "en", 2, "\u{2581}\u{e9}"));
    // settings are read inside a range; a negative or missing one is an error
    assert_eq!(f.setting("n", 0, 10), Ok(7));
    assert!(f.setting("n", 8, 10).is_err() && f.setting("a", 0, 10).is_err() && f.setting("none", 0, 10).is_err());
    // tensors are asked for by shape, and each is taken once
    assert!(f.has("w8") && f.has_prefix("w") && !f.has_prefix("x") && !f.has("w"));
    assert!(f.rows("w4", Some(3), 5).is_err());
    assert_eq!(f.rows("w8", Some(3), 4).unwrap().0, 3);
    assert!(f.rows("w8", None, 4).is_err(), "it was taken");
    assert!(f.vec("v", 2).is_err());
    assert_eq!(f.scalar("s"), Ok(1.25));

    // the halves, against the bits and against the project's own conversion the other way
    assert_eq!((half(0x3C00), half(0xC000), half(0x7BFF), half(0x3555)), (1.0, -2.0, 65504.0, 0.333251953125));
    assert_eq!(half(0x0001).to_bits(), 0x3380_0000);
    assert!(half(0x7C00).is_infinite() && half(0x7E00).is_nan() && half(0x8000) == 0.0);
    for h in 0..=u16::MAX {
        if (h >> 10) & 31 != 31 {
            assert_eq!(f32_to_f16(half(h)), h, "half {h:#06x}");
        }
    }
}

#[test]
fn a74_tasr_file_the_exporters_rounding_reads_back_within_half_a_step() {
    let v = random(3, 70, 9, 2.0);
    for (bits, group) in [(4u8, 64usize), (8, 0)] {
        let w = Writer { tensors: vec![("m".into(), vec![3, 70], quantize(&v, 3, bits, group))], ..Default::default() };
        let f = parsed(&w);
        let q = f32::from((1u8 << (bits - 1)) - 1);
        let g = if group == 0 { 70 } else { group };
        for (row, back) in v.chunks(70).zip(f.get("m").data.chunks(70)) {
            for (part, back) in row.chunks(g).zip(back.chunks(g)) {
                let top = part.iter().fold(0f32, |m, x| m.max(x.abs()));
                for (a, b) in part.iter().zip(back) {
                    assert!((a - b).abs() <= 0.505 * top / q + top * 1e-3 + 1e-6, "{bits} bits: {a} came back as {b} (largest of the group {top})");
                }
            }
        }
    }
}

/// A file with no settings and the given raw tensors.
fn raw_file(tensors: &[Vec<u8>]) -> Vec<u8> {
    let mut b = b"TZF3".to_vec();
    b.extend(0u32.to_le_bytes());
    b.extend(0u32.to_le_bytes());
    b.extend((tensors.len() as u32).to_le_bytes());
    tensors.iter().for_each(|t| b.extend(t));
    b.extend(0u32.to_le_bytes());
    b
}

fn raw_tensor(name: &str, kind: u8, dims: &[u32], rest: &[u8]) -> Vec<u8> {
    let mut b = (name.len() as u16).to_le_bytes().to_vec();
    b.extend(name.as_bytes());
    b.push(kind);
    b.push(dims.len() as u8);
    dims.iter().for_each(|d| b.extend(d.to_le_bytes()));
    b.extend(rest);
    b
}

#[test]
fn a74_tasr_file_a_damaged_file_is_an_error_never_a_panic() {
    let good = small_file().bytes();
    assert!(Tzf::parse(&good).is_ok());
    // cut anywhere
    for n in 0..good.len() {
        assert!(Tzf::parse(&good[..n]).is_err(), "the first {n} bytes were accepted");
    }
    // bytes after the end
    let mut more = good.clone();
    more.push(0);
    assert!(Tzf::parse(&more).unwrap_err().contains("after the vocabulary"));
    // another file, and the versions this one does not read, by name
    assert!(Tzf::parse(b"GGUF\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0").unwrap_err().contains("not a TinyASR"));
    for v in [b"TZF1", b"TZF2", b"TZF4", b"TZF5", b"TZF6", b"TZF7"] {
        let mut other = good.clone();
        other[..4].copy_from_slice(v);
        assert!(Tzf::parse(&other).unwrap_err().contains(std::str::from_utf8(v).unwrap()));
    }
    // counts and shapes that the bytes do not hold
    let mut count = b"TZF3".to_vec();
    count.extend(u32::MAX.to_le_bytes());
    assert!(Tzf::parse(&count).is_err());
    assert!(raw_file(&[]).len() == 20 && Tzf::parse(&raw_file(&[])).is_ok(), "the empty file of this helper is well formed");
    let int = |bits: u8, group: u32, scale_type: u8| [&[bits][..], &group.to_le_bytes(), &[scale_type], &[0u8; 64]].concat();
    for (what, t) in [
        ("a dimension of zero", raw_tensor("t", 0, &[0], &[0; 16])),
        ("a shape beyond the machine", raw_tensor("t", 0, &[u32::MAX; 4], &[0; 16])),
        ("a shape beyond the file", raw_tensor("t", 0, &[u32::MAX, 2], &[0; 16])),
        ("an unknown storage", raw_tensor("t", 2, &[1], &[0; 16])),
        ("integers without a row", raw_tensor("t", 1, &[], &int(8, 1, 0))),
        ("5 bits", raw_tensor("t", 1, &[1, 1], &int(5, 1, 0))),
        ("groups of zero", raw_tensor("t", 1, &[1, 1], &int(8, 0, 0))),
        ("an unknown kind of scale", raw_tensor("t", 1, &[1, 1], &int(8, 1, 2))),
        ("integers beyond the file", raw_tensor("t", 1, &[u32::MAX, 3], &int(4, 64, 1))),
    ] {
        assert!(Tzf::parse(&raw_file(&[t])).is_err(), "{what} was accepted");
    }
    let with = |tensors: Vec<(String, Vec<usize>, Data)>| Writer { tensors, ..Default::default() }.bytes();
    assert!(Tzf::parse(&with(vec![("x".into(), vec![1], Data::F32(vec![f32::NAN]))])).unwrap_err().contains("not a number"));
    assert!(Tzf::parse(&with(vec![("x".into(), vec![1, 1], Data::Codes { bits: 8, group: 1, half_scales: false, codes: vec![1], scales: vec![f32::INFINITY] })])).is_err());
    assert!(Tzf::parse(&with(vec![("x".into(), vec![1], Data::F32(vec![1.0])), ("x".into(), vec![1], Data::F32(vec![2.0]))])).unwrap_err().contains("twice"));
    assert!(Tzf::parse(&Writer { cfg: vec![("k".into(), 1), ("k".into(), 2)], ..Default::default() }.bytes()).unwrap_err().contains("twice"));

    // gzip: told by its mark, limited in size, and a damaged one is an error
    let gz = |b: &[u8]| {
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(b).unwrap();
        e.finish().unwrap()
    };
    let packed = gz(&good);
    assert_eq!(tzf::gunzip(packed.clone(), 1 << 20).unwrap(), good);
    assert_eq!(tzf::gunzip(good.clone(), 1 << 20).unwrap(), good, "a plain file passes as it is");
    assert!(tzf::gunzip(packed.clone(), 10).unwrap_err().contains("more than"));
    let mut broken = packed.clone();
    let mid = broken.len() / 2;
    broken[mid] ^= 0x55;
    broken[mid + 1] ^= 0xAA;
    assert!(tzf::gunzip(broken, 1 << 20).is_err());
    let dir = tmp_dir("tinyasr-file");
    std::fs::write(dir.path.join("a.tzf.gz"), &packed).unwrap();
    std::fs::write(dir.path.join("b.tzf"), &good).unwrap();
    assert_eq!(tzf::read_file(&dir.path.join("a.tzf.gz")).unwrap(), good);
    assert_eq!(tzf::read_file(&dir.path.join("b.tzf")).unwrap(), good);
    assert!(tzf::read_file(&dir.path.join("none.tzf")).is_err());
}

fn set(w: &mut Writer, k: &str, v: i32) {
    w.cfg.iter_mut().find(|c| c.0 == k).unwrap().1 = v;
}

#[test]
fn a74_tasr_file_a_pack_of_another_kind_is_refused_by_name() {
    let m = TinyAsr::from_bytes(&kit(1).bytes()).unwrap();
    assert_eq!(m.languages(), ["en", "pt"]);
    assert_eq!((m.enc.dim, m.enc.stacks(), m.dec.context, m.dec.vocab), (24, 3, 2, 10));
    // the same from a folder, as the program opens it
    let dir = tmp_dir("tinyasr-pack");
    let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
    e.write_all(&kit(1).bytes()).unwrap();
    std::fs::write(dir.path.join(FILE), e.finish().unwrap()).unwrap();
    assert_eq!(TinyAsr::load(&dir.path).unwrap().languages(), ["en", "pt"]);
    assert!(TinyAsr::load(&dir.path.join("none")).is_err());

    fn change(edit: &dyn Fn(&mut Writer)) -> String {
        let mut w = kit(1);
        edit(&mut w);
        refused(&w)
    }
    assert!(change(&|w: &mut Writer| w.text.push(("arch".into(), "zapformer".into()))).contains("Zapformer"));
    assert!(change(&|w: &mut Writer| w.cfg.push(("arch".into(), 1))).contains("Zapformer"));
    assert!(change(&|w: &mut Writer| w.tensors.push(stored("joiner.duration_linear.weight", &[5, JOIN], vec![0.1; 5 * JOIN]))).contains("TDT"));
    assert!(change(&|w: &mut Writer| w.tensors.push(stored("decoder.lstm.weight_ih_l0", &[8, 12], vec![0.1; 96]))).contains("LSTM"));
    assert!(change(&|w: &mut Writer| w.tensors.push(stored("lang_dec.weight", &[2, 12], vec![0.1; 24]))).contains("lang_dec"));
    assert!(change(&|w: &mut Writer| w.cfg.push(("dec_conv2_k".into(), 2))).contains("dec_conv2_k"));
    assert!(change(&|w: &mut Writer| w.text.push(("lang.1.units".into(), "char".into()))).contains("words with spaces"));
    assert!(change(&|w: &mut Writer| w.cfg.push(("lang.0.syllables".into(), 1))).contains("words with spaces"));
    assert!(change(&|w: &mut Writer| w.magic = Some(*b"TZF4")).contains("TZF4"));
    // what is missing or does not fit is named
    let name = "encoder.encoders.1.encoder.layers.1.norm.bias";
    assert!(change(&|w: &mut Writer| w.tensors.retain(|t| t.0 != name)).contains(name));
    assert!(change(&|w: &mut Writer| w.tensors.iter_mut().filter(|t| t.0 == "joiner.decoder_proj.bias").for_each(|t| *t = stored("joiner.decoder_proj.bias", &[3], vec![0.0; 3]))).contains("joiner.decoder_proj.bias"));
    assert!(change(&|w: &mut Writer| set(w, "n_langs", 3)).contains("language 2"));
    assert!(change(&|w: &mut Writer| set(w, "cnn_module_kernel.0", 8)).contains("even"));
    assert!(change(&|w: &mut Writer| set(w, "n_stacks", 4)).contains("encoder_dim.3"));
    assert!(change(&|w: &mut Writer| w.pieces.truncate(5)).contains("vocabulary"));
    assert!(change(&|w: &mut Writer| set(w, "lang_size", 4)).contains("vocabulary"));
}

#[test]
fn a74_tasr_file_random_damage_never_panics() {
    let good = kit(3).bytes();
    let mut r = Rng(2026);
    let mut any = |n: usize| (((r.next() + 0.5) * n as f32) as usize).min(n - 1);
    let mut loaded = 0;
    for round in 0..500 {
        let mut b = good.clone();
        // the settings are in the first bytes; the headers of the tensors are everywhere
        let at = if round % 2 == 0 { any(1200.min(b.len())) } else { any(b.len()) };
        b[at] = any(256) as u8;
        if round % 5 == 0 {
            b.truncate(any(good.len()));
        }
        loaded += usize::from(TinyAsr::from_bytes(&b).is_ok());
    }
    assert!(loaded < 500, "no damage was noticed at all");
}

// ------------------------------------------------------------------------------------------------ the filterbank

#[test]
fn a74_tasr_fbank_matches_a_direct_fourier_sum() {
    let mut r = Rng(4);
    let x: Vec<f32> = (0..4000).map(|i| 0.1 + 0.3 * (i as f32 * std::f32::consts::TAU * 440.0 / 16_000.0).sin() + 0.2 * (1.0 + i as f32 * std::f32::consts::TAU * 3100.0 / 16_000.0).sin() + 0.05 * r.next()).collect();
    assert_eq!((frames_of(4000), frames_of(79), frames_of(80), frames_of(239), frames_of(240)), (25, 0, 1, 1, 2));
    let got = Fbank::new().features(&x);
    assert_eq!(got.len(), 25 * BINS);
    // every frame: the first and the last ones read past the ends of the clip
    let want: M = (0..25).map(|i| naive::fbank_frame(&x, i)).collect();
    let d = max_diff(&want, &got);
    assert!(d < 2e-3, "the filterbank differs from the direct sum by {d}");
    // a clip shorter than one window is mirrored more than once
    let short = &x[..100];
    let mut row = vec![0f32; BINS];
    Fbank::new().frame(short, 0, &mut row);
    let d = max_diff(&vec![naive::fbank_frame(short, 0)], &row);
    assert!(d < 2e-3, "a very short clip differs by {d}");
}

#[test]
fn a74_tasr_fbank_silence_is_the_floor_and_a_tone_lands_in_its_filter() {
    let fb = Fbank::new();
    let quiet = fb.features(&vec![0f32; 3200]);
    assert!(quiet.len() == 20 * BINS && quiet.iter().all(|&v| v == f32::EPSILON.ln()));
    assert!(fb.features(&[]).is_empty());
    for hz in [1000.0f32, 3000.0, 6000.0] {
        let x: Vec<f32> = (0..8000).map(|i| 0.5 * (i as f32 * std::f32::consts::TAU * hz / 16_000.0).sin()).collect();
        let f = fb.features(&x);
        let row = &f[20 * BINS..21 * BINS];
        let best = (0..BINS).reduce(|a, b| if row[b] > row[a] { b } else { a }).unwrap();
        let (lo, _, hi) = naive::filter_hz(best);
        // the filter that holds the tone, or the one beside it
        assert!(lo * 0.93 < f64::from(hz) && f64::from(hz) < hi * 1.07, "a tone of {hz} Hz is loudest in the filter from {lo} to {hi} Hz");
    }
}

// ------------------------------------------------------------------------------------------------ the operators

#[test]
fn a74_tasr_op_swoosh_follows_its_formula() {
    let x: Vec<f32> = (0..60).map(|i| -9.0 + 0.37 * i as f32).collect();
    let (mut l, mut r) = (x.clone(), x.clone());
    encoder::swoosh_l(&mut l);
    encoder::swoosh_r(&mut r);
    for ((x, l), r) in x.iter().zip(&l).zip(&r) {
        let (wl, wr) = (naive::swoosh_l(f64::from(*x)), naive::swoosh_r(f64::from(*x)));
        assert!((f64::from(*l) - wl).abs() < 2e-5 && (f64::from(*r) - wr).abs() < 2e-5, "x = {x}: {l} and {r}, the formulas give {wl} and {wr}");
    }
    // the constants: SwooshR is zero at zero, SwooshL is log(1 + e^-4) - 0.035 there; far out both are straight lines
    let mut at = [0f32, 60.0, -60.0];
    encoder::swoosh_r(&mut at);
    assert!(at[0].abs() < 1e-6 && (at[1] - (59.0 - 4.8 - 0.313_261_7)).abs() < 1e-3 && (at[2] - (4.8 - 0.313_261_7)).abs() < 1e-3, "{at:?}");
    let mut at = [0f32, 60.0, -60.0];
    encoder::swoosh_l(&mut at);
    assert!((at[0] - (-0.016_850_07)).abs() < 1e-6 && (at[1] - (56.0 - 4.8 - 0.035)).abs() < 1e-3 && (at[2] - (4.8 - 0.035)).abs() < 1e-3, "{at:?}");
}

#[test]
fn a74_tasr_op_bias_norm_scales_by_the_rms_around_the_bias() {
    let w = layer_file(7, 21);
    let (mut f, r) = (parsed(&w), parsed(&w));
    let norm = BiasNorm::load(&mut f, "l.norm", 16).unwrap();
    let x = random(5, 16, 3, 4.0);
    let mut got = x.clone();
    norm.apply(&mut got);
    close("BiasNorm", &naive::bias_norm(&r, "l.norm", &to_m(&x, 16)), &got, 1e-5);
    assert!(BiasNorm::load(&mut parsed(&w), "l.norm", 12).is_err(), "another width");
}

#[test]
fn a74_tasr_op_bypass_mixes_old_and_new_by_channel() {
    let r = parsed(&layer_file(7, 22));
    let scale = r.get("l.bypass.bypass_scale").data.clone();
    let (old, new) = (random(4, 16, 5, 3.0), random(4, 16, 6, 3.0));
    let mut got = new.clone();
    encoder::bypass(&old, &mut got, &scale);
    let s64: Vec<f64> = scale.iter().map(|&v| f64::from(v)).collect();
    close("bypass", &naive::bypass(&s64, &to_m(&old, 16), &to_m(&new, 16)), &got, 1e-6);
    // the ends: a scale of 0 keeps the old value, 1 takes the new one
    let mut x = vec![5.0f32, 5.0];
    encoder::bypass(&[1.0, 1.0], &mut x, &[0.0, 1.0]);
    assert_eq!(x, [1.0, 5.0]);
}

#[test]
fn a74_tasr_op_positions_and_attention_weights() {
    for dim in [7usize, 8, 48] {
        let t = 12;
        let table = encoder::rel_table(t, dim);
        assert_eq!(table.len(), (2 * t - 1) * dim);
        for (n, row) in table.chunks(dim).enumerate() {
            let rel = n as i64 - (t as i64 - 1);
            let d = max_diff(&vec![naive::pos_encoding(rel, dim)], row);
            assert!(d < 2e-5, "the encoding of position {rel} in {dim} values differs by {d}");
        }
    }
    let w = layer_file(7, 23);
    let (mut f, r) = (parsed(&w), parsed(&w));
    let att = AttnWeights::load(&mut f, "l.self_attn_weights", SIZES).unwrap();
    for t in [1usize, 2, 9] {
        let x = random(t, 16, 5 + t as u64, 2.0);
        let got = att.apply(&x, t, &encoder::rel_table(t, POS));
        let want: M = naive::attn_weights(&r, "l.self_attn_weights", &to_m(&x, 16), HEADS, QD, PD, POS).iter().flatten().cloned().collect();
        close("attention weights", &want, &got, 1e-4);
        assert!(got.chunks(t).all(|row| (row.iter().sum::<f32>() - 1.0).abs() < 1e-4), "every query's weights add up to 1");
    }
}

#[test]
fn a74_tasr_op_self_attention_and_nonlinear_attention() {
    let w = layer_file(7, 24);
    let (mut f, r) = (parsed(&w), parsed(&w));
    let att = AttnWeights::load(&mut f, "l.self_attn_weights", SIZES).unwrap();
    let sa = SelfAttn::load(&mut f, "l.self_attn2", 16, HEADS).unwrap();
    let nl = NonlinAttn::load(&mut f, "l.nonlin_attention", 16).unwrap();
    let t = 9;
    let x = random(t, 16, 7, 2.0);
    let xm = to_m(&x, 16);
    let weights = att.apply(&x, t, &encoder::rel_table(t, POS));
    let want_w = naive::attn_weights(&r, "l.self_attn_weights", &xm, HEADS, QD, PD, POS);
    // the two heads do not weigh alike, or the test of the nonlinear attention would not tell them apart
    assert!(weights[..t * t].iter().zip(&weights[t * t..]).any(|(a, b)| (a - b).abs() > 0.02));
    let mut got = x.clone();
    sa.add_to(&mut got, t, &weights);
    close("self-attention", &plus(&xm, &naive::self_attn(&r, "l.self_attn2", &xm, &want_w)), &got, 1e-4);
    let mut got = x.clone();
    nl.add_to(&mut got, t, &weights, HEADS);
    close("nonlinear attention", &plus(&xm, &naive::nonlin_attn(&r, "l.nonlin_attention", &xm, &want_w[0])), &got, 1e-4);
}

#[test]
fn a74_tasr_op_convolution_module_at_every_length() {
    for kernel in [7usize, 15] {
        let w = layer_file(kernel, 30 + kernel as u64);
        let (mut f, r) = (parsed(&w), parsed(&w));
        let conv = Conv::load(&mut f, "l.conv_module1", 16, kernel).unwrap();
        // shorter than the kernel, as long, longer
        for t in [1usize, 3, kernel - 1, kernel, kernel + 1, 2 * kernel + 3] {
            let x = random(t, 16, (kernel * 100 + t) as u64, 2.0);
            let mut got = x.clone();
            conv.add_to(&mut got, t);
            let xm = to_m(&x, 16);
            close(&format!("convolution module, kernel {kernel}, {t} frames"), &plus(&xm, &naive::conv_module(&r, "l.conv_module1", &xm)), &got, 1e-4);
        }
    }
}

#[test]
fn a74_tasr_op_feed_forward_and_a_whole_layer() {
    let w = layer_file(7, 25);
    let (mut f, r) = (parsed(&w), parsed(&w));
    let t = 11;
    let x = random(t, 16, 8, 2.0);
    let xm = to_m(&x, 16);
    let ff = FeedForward::load(&mut f, "l.feed_forward2", 16).unwrap();
    let mut got = x.clone();
    ff.add_to(&mut got, t);
    close("feed-forward", &plus(&xm, &naive::feed_forward(&r, "l.feed_forward2", &xm)), &got, 1e-5);
    let layer = Layer::load(&mut parsed(&w), "l", SIZES).unwrap();
    let mut got = x.clone();
    layer.forward(&mut got, t, &encoder::rel_table(t, POS));
    let cfg = StackCfg { ds: 1, layers: 1, heads: HEADS, qd: QD, pd: PD };
    close("a whole layer", &naive::layer(&r, "l", &xm, cfg, POS), &got, 1e-3);
}

#[test]
fn a74_tasr_op_downsample_upsample_and_the_stack_bypass() {
    // by hand: pairs with equal weights; the last pair is the last row twice
    let (y, n) = encoder::downsample(&[1.0, 2.0, 3.0], 3, 1, &[0.5, 0.5]);
    assert_eq!((y, n), (vec![1.5, 3.0], 2));
    assert_eq!(encoder::upsample(&[10.0, 20.0, 30.0], 3, 1, 2, 5), [10.0, 10.0, 20.0, 20.0, 30.0]);
    assert_eq!(encoder::upsample(&[1.0, 2.0, 3.0, 4.0], 2, 2, 3, 4), [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 3.0, 4.0]);
    for (t, bias) in [(7usize, vec![0.3f32, -0.8]), (9, vec![0.1, 0.9, -0.4, 0.2]), (8, vec![0.5, 0.2]), (1, vec![0.0, 1.0, 2.0])] {
        let x = random(t, 6, 40 + t as u64, 3.0);
        let mut weights = bias.clone();
        encoder::softmax(&mut weights);
        let (got, n) = encoder::downsample(&x, t, 6, &weights);
        let b64: Vec<f64> = bias.iter().map(|&v| f64::from(v)).collect();
        let want = naive::downsample(&b64, &to_m(&x, 6));
        assert_eq!(n, want.len());
        close("downsampling", &want, &got, 1e-5);
        close("upsampling", &naive::upsample(&want, bias.len(), t), &encoder::upsample(&got, n, 6, bias.len(), t), 1e-5);
    }
}

// ------------------------------------------------------------------------------------------------ the tiny pack

#[test]
fn a74_tasr_model_the_encoder_matches_the_reference() {
    let (m, f) = model();
    let audio = sound(10_560);
    assert_eq!(frames_of(audio.len()), 66);
    let feats = to_m(&m.fbank.features(&audio), BINS);
    let mut phases = Vec::new();
    let (e0, frames) = m.encode(&audio, 0, &mut |p: &str| phases.push(p.to_string()), GO).unwrap().unwrap();
    assert_eq!(phases, ["front end", "embed", "stack 0", "stack 1", "stack 2", "combine"]);
    // 66 feature frames -> 29 after the front -> 15 at the output, as wide as the widest stack
    assert_eq!((frames, e0.len()), (15, 15 * 24));
    close("the encoder, first language", &naive::encoder(&f, &feats, 0), &e0, 2e-3);
    let (e1, _) = m.encode(&audio, 1, &mut |_: &str| {}, GO).unwrap().unwrap();
    close("the encoder, second language", &naive::encoder(&f, &feats, 1), &e1, 2e-3);
    assert!(e0.iter().zip(&e1).any(|(a, b)| (a - b).abs() > 1e-2), "the language changes what the encoder gives");
    // the channels beyond the last stack's 16 come from the wider stack before it, and are not empty
    assert!(e0.chunks(24).all(|r| r[16..].iter().any(|v| v.abs() > 1e-4)));
    // too short for the front: nothing, without an error; and the work stops when asked
    assert!(m.encode(&audio[..2000], 0, &mut |_: &str| {}, GO).unwrap().is_none());
    let e = m.encode(&audio, 0, &mut |_: &str| {}, &|| true).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_whisper_cancelled"));
}

#[test]
fn a74_tasr_model_decoder_and_joiner_match_the_reference() {
    let (m, f) = model();
    let mut seen = Vec::new();
    for ctx in [[0u32, 0], [0, 5], [5, 4], [9, 7], [3, 3]] {
        let want = naive::decoder(&f, &ctx);
        seen.extend(want.iter().copied());
        close("the decoder", &vec![want], &m.dec.output(&ctx), 1e-5);
        // a longer history: only its end counts
        assert_eq!(m.dec.output(&[7, 7, ctx[0], ctx[1]]), m.dec.output(&ctx));
    }
    assert!(seen.iter().any(|v| *v > 0.0) && seen.iter().any(|v| *v == 0.0), "the ReLU cuts some outputs and not all");
    let audio = sound(10_560);
    let (enc, frames) = m.encode(&audio, 1, &mut |_: &str| {}, GO).unwrap().unwrap();
    let rows = to_m(&enc, m.enc.dim);
    let mut sc = ModelScorer::new(&m.dec, &m.joiner, &enc, frames, 1);
    assert_eq!((sc.context(), sc.ids().len()), (2, 10));
    for (frame, ctx) in [(0usize, [0u32, 0]), (3, [5, 4]), (14, [9, 7]), (3, [5, 4])] {
        let all = naive::joiner(&f, &rows[frame], &ctx);
        close("the joiner", &vec![all], &sc.logits(frame, &ctx), 1e-4);
    }
}

#[test]
fn a74_tasr_model_greedy_tokens_are_the_references_best_choices() {
    let (m, f) = model();
    let audio = sound(10_560);
    for lang in 0..2 {
        let ids = &m.joiner.ids[lang];
        let allowed_ids: u32 = if lang == 0 { 7 } else { 10 };
        assert_eq!(*ids, (0..allowed_ids).collect::<Vec<u32>>());
        let (enc, frames) = m.encode(&audio, lang, &mut |_: &str| {}, GO).unwrap().unwrap();
        let toks = m.search(&enc, frames, lang, 1, GO).unwrap();
        assert_eq!(toks, m.tokens(&audio, lang, 1, GO).unwrap());
        assert!(!toks.is_empty(), "the tiny pack writes something (language {lang}, {frames} frames)");
        // every choice of the engine is followed in the reference: it must be its largest logit too (or within a hair of it)
        let rows = to_m(&enc, m.enc.dim);
        let mut ctx = vec![0u32; 2];
        let mut at = 0;
        for i in 0..frames {
            let mut on_frame = 0;
            loop {
                let all = naive::joiner(&f, &rows[i], &ctx);
                let allowed: Vec<f64> = ids.iter().map(|&id| all[id as usize]).collect();
                let top = allowed.iter().copied().fold(f64::MIN, f64::max);
                let total = top + allowed.iter().map(|v| (v - top).exp()).sum::<f64>().ln();
                match toks.get(at).filter(|t| t.frame as usize == i && on_frame < search::MAX_SYMBOLS) {
                    Some(t) => {
                        let k = ids.iter().position(|&id| id == t.id).expect("a token outside the language");
                        assert!(t.id != 0 && allowed[k] > top - 2e-3, "frame {i}: the engine wrote {} where the reference prefers another", t.id);
                        assert!((f64::from(t.logp) - (allowed[k] - total)).abs() < 1e-3, "frame {i}: log-probability {}", t.logp);
                        ctx.push(t.id);
                        at += 1;
                        on_frame += 1;
                    }
                    None => {
                        assert!(on_frame == search::MAX_SYMBOLS || allowed[0] > top - 2e-3, "frame {i}: the engine stopped where the reference goes on");
                        break;
                    }
                }
            }
        }
        assert_eq!(at, toks.len(), "tokens out of order or on frames that do not exist");
        // one token a frame at most: the beam of one and the greedy search are then the same search
        let mut a = ModelScorer::new(&m.dec, &m.joiner, &enc, frames, lang);
        let mut b = ModelScorer::new(&m.dec, &m.joiner, &enc, frames, lang);
        assert_eq!(search::beam(&mut a, frames, 1, GO).unwrap(), search::greedy(&mut b, frames, 1, GO).unwrap());
        // the wider beam writes tokens of the language too
        assert!(m.search(&enc, frames, lang, 4, GO).unwrap().iter().all(|t| ids.contains(&t.id) && t.id != 0));
    }
}

// ------------------------------------------------------------------------------------------------ the searches

/// A joiner that is a table: probabilities by frame and history.
struct Table<F: Fn(usize, &[u32]) -> Vec<f32>> {
    p: F,
    ids: Vec<u32>,
    context: usize,
}

impl<F: Fn(usize, &[u32]) -> Vec<f32>> Scorer for Table<F> {
    fn logits(&mut self, frame: usize, ctx: &[u32]) -> Vec<f32> {
        assert_eq!(ctx.len(), self.context, "the search gives the last tokens of the history, no more and no fewer");
        (self.p)(frame, ctx).iter().map(|v| v.ln()).collect()
    }
    fn ids(&self) -> &[u32] {
        &self.ids
    }
    fn context(&self) -> usize {
        self.context
    }
}

fn same(got: &[Token], want: &[(u32, u32, f32)]) {
    assert_eq!(got.iter().map(|t| (t.id, t.frame)).collect::<Vec<_>>(), want.iter().map(|w| (w.0, w.1)).collect::<Vec<_>>());
    for (t, w) in got.iter().zip(want) {
        assert!((t.logp - w.2.ln()).abs() < 1e-5, "token {} has the log-probability {}, not that of {}", t.id, t.logp, w.2);
    }
}

#[test]
fn a74_tasr_search_greedy_on_a_table() {
    let quiet = vec![0.97, 0.01, 0.01, 0.01];
    let table = |frame: usize, ctx: &[u32]| match (frame, ctx[0], ctx[1]) {
        (0, 0, 0) => vec![0.1, 0.7, 0.1, 0.1],
        (0, 0, 5) => vec![0.2, 0.1, 0.6, 0.1],
        (0, 5, 7) => vec![0.9, 0.05, 0.03, 0.02],
        (2, 5, 7) => vec![0.1, 0.1, 0.1, 0.7],
        (2, _, 9) => vec![0.05, 0.05, 0.1, 0.8],
        (3, 9, 9) => vec![0.3, 0.1, 0.5, 0.1],
        _ => quiet.clone(),
    };
    // frame 0: 5, then 7, then the blank; frame 1: nothing; frame 2: 9 as often as a frame allows; frame 3: 7, then nothing
    let mut sc = Table { p: table, ids: vec![0, 5, 7, 9], context: 2 };
    same(&search::greedy(&mut sc, 4, 3, GO).unwrap(), &[(5, 0, 0.7), (7, 0, 0.6), (9, 2, 0.7), (9, 2, 0.8), (9, 2, 0.8), (7, 3, 0.5)]);
    same(&search::greedy(&mut sc, 1, 3, GO).unwrap(), &[(5, 0, 0.7), (7, 0, 0.6)]);
    assert!(search::greedy(&mut sc, 0, 3, GO).unwrap().is_empty());
    assert_eq!(code_of(&search::greedy(&mut sc, 4, 3, &|| true).unwrap_err()).as_deref(), Some("err_whisper_cancelled"));
}

/// "a" (id 1) is the most likely text, written on frame 0 or on frame 1; "b" (id 2) is the most likely single path.
fn fork(frame: usize, ctx: &[u32]) -> Vec<f32> {
    match (frame, ctx[0]) {
        (0, 0) => vec![0.25, 0.35, 0.40],
        (0, _) => vec![0.98, 0.01, 0.01],
        (1, 1) => vec![0.8, 0.1, 0.1],
        (1, 2) => vec![0.9, 0.05, 0.05],
        _ => vec![0.1, 0.8, 0.1],
    }
}

#[test]
fn a74_tasr_search_beam_finds_what_greedy_misses_and_merges_equal_texts() {
    let sc = || Table { p: fork, ids: vec![0, 1, 2], context: 1 };
    // greedy takes b on frame 0 (0.40) and keeps it: 0.36 in the end
    same(&search::greedy(&mut sc(), 2, 3, GO).unwrap(), &[(2, 0, 0.40)]);
    // the beam adds the two ways of writing a (0.35 x 0.8 and 0.25 x 0.8 = 0.48) and gives the one found first
    for beam in [3, 4, 8] {
        same(&search::beam(&mut sc(), 2, beam, GO).unwrap(), &[(1, 0, 0.35)]);
    }
    // a beam of one is the greedy search that writes one token a frame, here and on a table of chance
    assert_eq!(search::beam(&mut sc(), 2, 1, GO).unwrap(), search::greedy(&mut sc(), 2, 1, GO).unwrap());
    same(&search::beam(&mut sc(), 2, 1, GO).unwrap(), &[(2, 0, 0.40)]);
    let chance = |frame: usize, ctx: &[u32]| -> Vec<f32> {
        let v = Rng(frame as u64 * 1009 + u64::from(ctx[0]) * 37 + u64::from(ctx[1]) * 7 + 1).vec(6, 1.0, 0.6);
        let sum: f32 = v.iter().sum();
        v.iter().map(|x| x / sum).collect()
    };
    let wild = || Table { p: chance, ids: vec![0, 3, 4, 5, 8, 9], context: 2 };
    let one = search::beam(&mut wild(), 40, 1, GO).unwrap();
    assert_eq!(one, search::greedy(&mut wild(), 40, 1, GO).unwrap());
    assert!(one.len() > 5 && one.len() < 40 && one.windows(2).all(|w| w[0].frame < w[1].frame), "{} tokens", one.len());
    assert!(search::beam(&mut wild(), 0, 4, GO).unwrap().is_empty());
    assert_eq!(code_of(&search::beam(&mut wild(), 40, 4, &|| true).unwrap_err()).as_deref(), Some("err_whisper_cancelled"));
}

#[test]
fn a74_tasr_search_a_language_writes_only_its_block() {
    let pieces: Vec<String> = (0..13).map(|i| if i == 2 { "\u{f1}".to_string() } else if i == 11 { "a\u{f1}".to_string() } else { format!("p{i}") }).collect();
    let ids = |k: usize, first_all: bool, own: &[String]| block_ids(k, 3, 4, 3, first_all, own, &pieces);
    // 4 shared ids, 3 languages of 3 ids: every language has the shared ids and the first block, and its own
    assert_eq!(ids(0, true, &[]), (0..7).collect::<Vec<u32>>());
    assert_eq!(ids(1, true, &[]), (0..10).collect::<Vec<u32>>());
    assert_eq!(ids(2, true, &[]), [0, 1, 2, 3, 4, 5, 6, 10, 11, 12]);
    // a file that keeps the first block for the first language
    assert_eq!(ids(0, false, &[]), (0..7).collect::<Vec<u32>>());
    assert_eq!(ids(2, false, &[]), [0, 1, 2, 3, 10, 11, 12]);
    // a letter that the second language owns: pieces with it are for that language alone
    let own = [String::new(), "\u{f1}".to_string(), String::new()];
    assert_eq!(ids(0, true, &own), [0, 1, 3, 4, 5, 6]);
    assert_eq!(ids(1, true, &own), (0..10).collect::<Vec<u32>>());
    assert_eq!(ids(2, true, &own), [0, 1, 3, 4, 5, 6, 10, 12]);
}

// ------------------------------------------------------------------------------------------------ the text

fn toks(ids: &[u32]) -> Vec<Token> {
    ids.iter().enumerate().map(|(i, &id)| Token { id, frame: i as u32, logp: 0.0 }).collect()
}

#[test]
fn a74_tasr_text_pieces_become_words_with_a_capital_and_a_full_stop() {
    let pieces: Vec<String> = ["<blk>", "<sos/eos>", ",", ".", "?", "\u{2581}he", "llo", "\u{2581}wor", "ld", "\u{2581}\u{ab}", "\u{bb}", "ok", "\"", "\u{2581}20", "th", "\u{2581}\u{e9}"].iter().map(|s| s.to_string()).collect();
    let en = Lang { code: "en".into(), full_stop: '.', quotes: None, own: String::new() };
    let write = |ids: &[u32], start: bool, closed: bool| text::piece_text(&pieces, &toks(ids), &en, start, closed);
    let ws = text::words(&pieces, &toks(&[5, 6, 2, 7, 8]));
    assert_eq!(ws.iter().map(|w| w.w.as_str()).collect::<Vec<_>>(), ["hello,", "world"]);
    assert!((ws[0].start, ws[1].start) == (0.0, 3.0 * 0.04) && (ws[0].end - 0.08).abs() < 1e-9 && (ws[1].end - 0.16).abs() < 1e-9);
    // a sentence starts with a capital; a long silence after the piece ends it with a full stop unless the model wrote an end
    assert_eq!(write(&[5, 6, 2, 7, 8], true, true), ("Hello, world.".to_string(), true));
    assert_eq!(write(&[5, 6, 2, 7, 8], true, false), ("Hello, world".to_string(), false));
    assert_eq!(write(&[5, 6, 2, 7, 8], false, false), ("hello, world".to_string(), false));
    assert_eq!(write(&[5, 6, 4], true, true), ("Hello?".to_string(), true));
    assert_eq!(write(&[7, 8, 2], false, true), ("world.".to_string(), true));
    assert_eq!(write(&[7, 8, 3, 5, 6], false, false), ("world. hello".to_string(), false));
    // token 12 is never text; digits take no capital; letters outside ASCII do
    assert_eq!(write(&[5, 12, 6], true, false).0, "Hello");
    assert_eq!(write(&[13, 14], true, false).0, "20th");
    assert_eq!(write(&[15, 11], true, false).0, "\u{c9}ok");
    // quote marks: a pair stays, one alone goes; a language may show them its own way
    assert_eq!(write(&[9, 11, 10], true, false).0, "\u{ab}Ok\u{bb}");
    assert_eq!(write(&[9, 11], true, false).0, "Ok");
    let curly = Lang { quotes: Some(('\u{201c}', '\u{201d}')), full_stop: '!', ..en.clone() };
    assert_eq!(text::piece_text(&pieces, &toks(&[9, 11, 10]), &curly, true, true), ("\u{201c}Ok\u{201d}!".to_string(), true));
    // nothing written: nothing changes
    assert_eq!(write(&[], true, true), (String::new(), true));
    assert_eq!(write(&[12], false, true), (String::new(), false));
    assert!(text::is_end("fim.\u{bb}") && text::is_end("what?") && !text::is_end("so,") && text::trim_trail("so, -") == "so, " && text::cap("\u{ab}oi") == "\u{ab}Oi");
}

#[test]
fn a74_tasr_text_the_languages_come_from_the_file() {
    let file = |text: &[(&str, &str)], cfg: &[(&str, i32)]| parsed(&Writer { text: text.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(), cfg: cfg.iter().map(|(k, v)| (k.to_string(), *v)).collect(), ..Default::default() });
    let f = file(&[("lang.0", "en"), ("lang.1", "pt-BR"), ("lang.1.full_stop", "!"), ("lang.1.quotes", "\u{201c}\u{201d}"), ("lang.0.own", "\u{f1}")], &[]);
    let l = text::langs(&f, 2).unwrap();
    assert_eq!(l[0], Lang { code: "en".into(), full_stop: '.', quotes: None, own: "\u{f1}".into() });
    assert_eq!(l[1], Lang { code: "pt-BR".into(), full_stop: '!', quotes: Some(('\u{201c}', '\u{201d}')), own: String::new() });
    assert!(text::langs(&f, 3).is_err() && text::langs(&file(&[("lang.0", "")], &[]), 1).is_err());
    assert!(text::langs(&file(&[("lang.0", "km")], &[("lang.0.syllables", 1)]), 1).is_err());
    assert!(text::langs(&file(&[("lang.0", "km")], &[("lang.0.syllables", 0)]), 1).is_ok());
    assert!(text::langs(&file(&[("lang.0", "zh"), ("lang.0.ends", "\u{3002}")], &[]), 1).is_err());

    // the code a request gives: the pack's own code in any case, or the first one that starts with it
    let uz = ["en", "uz-Latn", "uz-Cyrl"];
    assert_eq!((place_of(&uz, "EN"), place_of(&uz, " uz_cyrl "), place_of(&uz, "uz"), place_of(&uz, "u"), place_of(&uz, ""), place_of(&uz, "en,uz")), (Some(0), Some(2), Some(1), None, None, None));
    assert!(is_language("pt") && is_language("EN") && !is_language("fr") && !is_language("auto"));
}

// ------------------------------------------------------------------------------------------------ the pieces of a recording

/// 200 Hz for a second, silence, 200 Hz for the last second of 10 s; then `after` samples of silence.
fn tones(after: usize) -> Vec<f32> {
    let mut x: Vec<f32> = (0..160_000usize).map(|i| if (16_000..144_000).contains(&i) { 0.0 } else { 0.18 * (i as f32 * std::f32::consts::TAU * 200.0 / 16_000.0).sin() }).collect();
    x.resize(x.len() + after, 0.0);
    x
}

#[test]
fn a74_tasr_pieces_a_long_stretch_is_cut_at_a_quiet_point() {
    // 50 s of noise with a fifth of a second almost silent at 18 s
    let mut r = Rng(5);
    let x: Vec<f32> = (0..800_000usize).map(|i| r.next() * if (286_400..289_600).contains(&i) { 0.0006 } else { 0.6 }).collect();
    let cuts = split(&x, MAX_PIECE);
    assert!(cuts.len() >= 3 && cuts[0].0 == 0 && cuts[cuts.len() - 1].1 == x.len(), "{cuts:?}");
    assert!(cuts.windows(2).all(|w| w[0].1 == w[1].0) && cuts.iter().all(|c| c.1 > c.0 && c.1 - c.0 <= MAX_PIECE), "{cuts:?}");
    assert!((286_400..=289_600).contains(&cuts[0].1), "the first cut is at {} and the quiet point at 288000", cuts[0].1);
    // nothing to cut
    assert_eq!(split(&x[..MAX_PIECE], MAX_PIECE), [(0, MAX_PIECE)]);
    assert_eq!(split(&x[..1000], MAX_PIECE), [(0, 1000)]);
    assert_eq!(split(&x[..MAX_PIECE + 1], MAX_PIECE).len(), 2);
}

#[test]
fn a74_tasr_pieces_a_recording_is_cut_at_long_silences() {
    let near = |a: usize, b: usize| a.abs_diff(b) <= 1600;
    // 8 s of silence between two sounds: two pieces with a margin; the first ends a sentence, the second is open at the end
    let p = pieces_of(&tones(0), GO).unwrap();
    assert_eq!(p.len(), 2, "{p:?}");
    assert!(p[0].from == 0 && near(p[0].to, 25_600) && near(p[1].from, 134_400) && p[1].to == 160_000, "{p:?}");
    assert_eq!((p[0].closed, p[1].closed), (true, false));
    // 4 s of silence at the end close the second one too
    let p = pieces_of(&tones(64_000), GO).unwrap();
    assert_eq!((p.len(), p[0].closed, p[1].closed), (2, true, true), "{p:?}");
    assert!(near(p[1].to, 169_600), "{p:?}");
    // silence alone, and nothing at all
    assert!(pieces_of(&vec![0.0; 80_000], GO).unwrap().is_empty() && pieces_of(&[], GO).unwrap().is_empty());
    assert_eq!(code_of(&pieces_of(&tones(0), &|| true).unwrap_err()).as_deref(), Some("err_whisper_cancelled"));
}

#[test]
fn a74_tasr_pieces_silence_is_added_after_each_piece() {
    let x = sound(1000);
    let padded = with_tail(&x);
    assert_eq!(padded.len(), 1000 + 12_800, "0.8 s after the piece");
    assert!(padded[..1000] == x[..] && padded[1000..].iter().all(|&v| v == 0.0));
}

#[test]
fn a74_tasr_transcribe_needs_a_language_and_answers_piece_by_piece() {
    let (m, _) = model();
    let ask = |language: Option<&str>, beam: usize| Options { language: language.map(String::from), beam };
    let code = |r: Result<Transcript, String>| r.err().and_then(|e| code_of(&e)).unwrap_or_default();
    let clip = tones(0);
    // the language is asked for, never guessed
    assert_eq!(code(m.transcribe(&clip, &ask(None, 0), GO)), "err_tasr_language_needed");
    assert_eq!(code(m.transcribe(&clip, &ask(Some("auto"), 0), GO)), "err_tasr_language_needed");
    assert_eq!(code(m.transcribe(&clip, &ask(Some(" "), 0), GO)), "err_tasr_language_needed");
    let e = m.transcribe(&clip, &ask(Some("fr"), 0), GO).unwrap_err();
    assert!(code_of(&e).as_deref() == Some("err_tasr_language") && crate::errcode::english(&e).contains("en, pt"), "{e}");
    // two sounds: at most one segment each, inside its piece, and the text is the segments
    for beam in [0, 1, 4, 99] {
        let t = m.transcribe(&clip, &ask(Some("PT"), beam), GO).unwrap();
        assert_eq!(t.language.as_deref(), Some("pt"));
        assert!(t.segments.len() <= 2 && t.segments.iter().all(|s| !s.text.is_empty() && s.start_s < s.end_s && (s.end_s <= 1.7 || s.start_s >= 8.3) && s.end_s <= 10.0), "{t:?}");
        assert_eq!(t.text, t.segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" "));
        assert_eq!(t, m.transcribe(&clip, &ask(Some("pt"), beam), GO).unwrap(), "the same clip twice");
    }
    // nothing to hear
    let t = m.transcribe(&[], &ask(Some("en"), 0), GO).unwrap();
    assert!(t.text.is_empty() && t.segments.is_empty() && t.language.as_deref() == Some("en"));
    assert!(m.transcribe(&vec![0.0; 32_000], &ask(Some("en"), 0), GO).unwrap().text.is_empty());
    // what is refused
    assert_eq!(code(m.transcribe(&vec![0.0; MAX_SAMPLES + 1], &ask(Some("en"), 0), GO)), "err_audio_long");
    assert!(m.transcribe(&[0.1, f32::NAN], &ask(Some("en"), 0), GO).is_err());
    assert_eq!(code(m.transcribe(&clip, &ask(Some("en"), 0), &|| true)), "err_whisper_cancelled");
}

// ------------------------------------------------------------------------------------------------ the real pack

fn step_mark(file: &Option<String>, name: &str) {
    if let Some(p) = file {
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(p).expect("BURITI_TEST_MARKS cannot be written");
        writeln!(f, "{name}").unwrap();
        f.sync_all().unwrap();
    }
}

/// The real pack on a real recording, for the comparison with the library (`tools/ci-tinyasr.js`; nothing here downloads).
/// `BURITI_TEST_TINYASR` = the `.tzf.gz` (or `.tzf`), `BURITI_TEST_WAV` = a 16 kHz mono 16-bit WAV, `BURITI_TEST_LANG` (default
/// `en`), `BURITI_TEST_BEAM` (default 4; 1 = greedy), `BURITI_TEST_MARKS` = a file that gets the name of every phase BEFORE it
/// starts, flushed to the disk, `BURITI_TEST_DUMP` = a file for the encoder output (`TASRENC1`, u32 frames, u32 width, f32 little
/// endian). The whole clip goes through as ONE piece, with nothing added, so that the tokens can be compared; the text of the
/// usual path (cut at silences, 0.8 s added after each piece) is printed too.
#[test]
#[ignore]
fn a74_tasr_real_file() {
    let Ok(model) = std::env::var("BURITI_TEST_TINYASR") else {
        eprintln!("BURITI_TEST_TINYASR is not set: nothing to do");
        return;
    };
    let wav = std::env::var("BURITI_TEST_WAV").expect("BURITI_TEST_WAV is not set");
    let code = std::env::var("BURITI_TEST_LANG").unwrap_or_else(|_| "en".to_string());
    let beam: usize = std::env::var("BURITI_TEST_BEAM").ok().and_then(|v| v.parse().ok()).unwrap_or(search::DEFAULT_BEAM);
    let marks = std::env::var("BURITI_TEST_MARKS").ok();
    let mut times: Vec<(String, f64)> = Vec::new();

    step_mark(&marks, "load");
    let t0 = std::time::Instant::now();
    let m = TinyAsr::from_file(Path::new(&model)).unwrap();
    times.push(("load".to_string(), t0.elapsed().as_secs_f64() * 1000.0));
    let samples = crate::audio::parse_wav(&std::fs::read(&wav).expect("BURITI_TEST_WAV cannot be read")).unwrap();
    let known = m.languages();
    let lang = place_of(&known, &code).unwrap_or_else(|| panic!("the pack has no language {code}: {known:?}"));
    println!("pack: {} languages {known:?}, {} pieces, encoder {} wide in {} stacks; clip: {} samples", known.len(), m.pieces.len(), m.enc.dim, m.enc.stacks(), samples.len());

    let (mut phase, mut since) = ("front end".to_string(), std::time::Instant::now());
    let found = {
        let mut mark = |name: &str| {
            step_mark(&marks, name);
            if name != "front end" {
                times.push((std::mem::replace(&mut phase, name.to_string()), since.elapsed().as_secs_f64() * 1000.0));
            }
            since = std::time::Instant::now();
        };
        m.encode(&samples, lang, &mut mark, GO).unwrap()
    };
    times.push((phase, since.elapsed().as_secs_f64() * 1000.0));
    let (enc, frames) = found.expect("the clip is too short");
    if let Ok(p) = std::env::var("BURITI_TEST_DUMP") {
        let mut b = b"TASRENC1".to_vec();
        b.extend((frames as u32).to_le_bytes());
        b.extend((m.enc.dim as u32).to_le_bytes());
        enc.iter().for_each(|v| b.extend(v.to_le_bytes()));
        std::fs::write(&p, b).expect("BURITI_TEST_DUMP cannot be written");
    }
    step_mark(&marks, "search");
    let t0 = std::time::Instant::now();
    let toks = m.search(&enc, frames, lang, beam, GO).unwrap();
    times.push(("search".to_string(), t0.elapsed().as_secs_f64() * 1000.0));
    let (text, _) = text::piece_text(&m.pieces, &toks, &m.langs[lang], true, false);
    step_mark(&marks, "transcribe");
    let t0 = std::time::Instant::now();
    let whole = m.transcribe(&samples, &Options { language: Some(code.clone()), beam }, GO).unwrap();
    times.push(("transcribe".to_string(), t0.elapsed().as_secs_f64() * 1000.0));
    step_mark(&marks, "done");

    let ms: serde_json::Map<String, serde_json::Value> = times.iter().map(|(k, v)| (k.clone(), serde_json::json!((v * 10.0).round() / 10.0))).collect();
    println!(
        "TINYASR-RESULT {}",
        serde_json::json!({
            "language": known[lang], "beam": beam, "samples": samples.len(), "frames": frames, "width": m.enc.dim,
            "tokens": toks.iter().map(|t| t.id).collect::<Vec<_>>(), "token_frames": toks.iter().map(|t| t.frame).collect::<Vec<_>>(),
            "pieces": toks.iter().map(|t| m.pieces[t.id as usize].as_str()).collect::<Vec<_>>(),
            "text": text, "transcribe_text": whole.text, "segments": whole.segments.len(), "ms": ms,
        })
    );
    assert!(enc.iter().all(|v| v.is_finite()), "the encoder gave a value that is not a number");
}
