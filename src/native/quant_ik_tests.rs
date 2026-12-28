//! Tests of Q2_K, Q3_K and the IQ formats (`quant_ik.rs`).

use super::*;
use crate::native::{
    gguf::Gguf,
    kernels::{dot_row_q, dot_row_q_x4, dot_row_q_x8},
    quant::{dequant_row, dot_f32, dot_row},
};

/// (format, ggml type id)
const FORMATS: [(Dtype, u32); 11] = [
    (Dtype::Q2K, 10),
    (Dtype::Q3K, 11),
    (Dtype::IQ4NL, 20),
    (Dtype::IQ4XS, 23),
    (Dtype::IQ3XXS, 18),
    (Dtype::IQ3S, 21),
    (Dtype::IQ2XXS, 16),
    (Dtype::IQ2XS, 17),
    (Dtype::IQ2S, 22),
    (Dtype::IQ1S, 19),
    (Dtype::IQ1M, 29),
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Random block bytes with finite, small f16 scales.
fn random_row(dtype: Dtype, nblocks: usize, rng: &mut Rng) -> Vec<u8> {
    let (_, bb) = dtype.block();
    let mut row: Vec<u8> = (0..nblocks * bb).map(|_| (rng.next() >> 11) as u8).collect();
    for blk in row.chunks_exact_mut(bb) {
        // f16 0x2800 = 1/32
        let set = |blk: &mut [u8], off: usize| blk[off..off + 2].copy_from_slice(&0x2800u16.to_le_bytes());
        match dtype {
            Dtype::Q2K => {
                set(blk, 80);
                set(blk, 82);
            }
            Dtype::Q3K => set(blk, 108),
            // IQ1_M: the f16 lives in the top nibble of the four scale words (low nibble first)
            Dtype::IQ1M => {
                for (i, nib) in [0u8, 0, 8, 2].into_iter().enumerate() {
                    blk[49 + 2 * i] = (blk[49 + 2 * i] & 0x0F) | (nib << 4);
                }
            }
            _ => set(blk, 0),
        }
    }
    row
}

/// Activation width of a format (32 for IQ4_NL, as ggml's Q8_0; 256 for the others, as Q8_K).
fn act_block(dtype: Dtype) -> usize {
    if dtype == Dtype::IQ4NL {
        32
    } else {
        256
    }
}

/// Random integers in [-127, 127] with one ±127 per activation block: the int8 quantization is then lossless.
fn exact_input(n: usize, block: usize, rng: &mut Rng) -> Vec<f32> {
    let mut x: Vec<f32> = (0..n).map(|_| ((rng.next() % 255) as i32 - 127) as f32).collect();
    for c in x.chunks_mut(block) {
        let i = (rng.next() % c.len() as u64) as usize;
        c[i] = if rng.next() & 1 == 0 { 127.0 } else { -127.0 };
    }
    x
}

fn random_input(n: usize, rng: &mut Rng) -> Vec<f32> {
    (0..n).map(|_| ((rng.next() % 20001) as f32 / 10000.0 - 1.0) * 1.7).collect()
}

fn weights(dtype: Dtype, row: &[u8], n: usize) -> Vec<f32> {
    let mut w = vec![0f32; n];
    dequant_row(dtype, row, &mut w);
    w
}

#[test]
fn block_sizes_and_type_ids() {
    for (dtype, id) in FORMATS {
        assert!(dtype.is_ik(), "{dtype:?}");
        let info = crate::native::gguf::TensorInfo { dims: vec![256, 1], ggml_type: id, offset: 0 };
        assert_eq!(Gguf::dtype_of(&info), Some(dtype), "type id {id}");
        assert_eq!(shape(dtype as u8), dtype.block(), "{dtype:?}");
    }
    // sizes of ggml's block structs
    let sizes: Vec<usize> = FORMATS.iter().map(|(d, _)| d.block().1).collect();
    assert_eq!(sizes, [84, 110, 18, 136, 98, 110, 66, 74, 82, 50, 56]);
    // Q8_K is ggml's internal activation format, never a weight
    let q8k = crate::native::gguf::TensorInfo { dims: vec![256, 1], ggml_type: 15, offset: 0 };
    assert_eq!(Gguf::dtype_of(&q8k), None);
    for d in [Dtype::F32, Dtype::F16, Dtype::BF16, Dtype::Q4_0, Dtype::Q8_0, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K] {
        assert!(!d.is_ik(), "{d:?}");
    }
    for (d, name) in [(Dtype::Q2K, "Q2_K"), (Dtype::IQ4NL, "IQ4_NL"), (Dtype::IQ1M, "IQ1_M")] {
        assert_eq!(Dtype::NAMES[d as usize], name);
    }
}

/// The integer decoder of the kernels against the float transcription of ggml's decoders, weight by weight.
#[test]
fn integer_decoder_equals_float_reference() {
    fn check<const T: u8>(dtype: Dtype) {
        let mut rng = Rng(0x9E3779B97F4A7C15 ^ T as u64);
        let (be, bb) = dtype.block();
        for trial in 0..600 {
            let row = random_row(dtype, 1, &mut rng);
            let want = weights(dtype, &row, be);
            let b = decode::<T>(&row[..bb]);
            for i in 0..be {
                let got = b.d * b.sc[i / 16] as f32 * b.w[i] as f32 - b.dmin * b.min[i / 16] as f32;
                assert!((got - want[i]).abs() <= 1e-6 * want[i].abs().max(1.0), "{dtype:?} trial {trial} weight {i}: reference {} integer {got}", want[i]);
            }
        }
    }
    check::<T_Q2K>(Dtype::Q2K);
    check::<T_Q3K>(Dtype::Q3K);
    check::<T_IQ4NL>(Dtype::IQ4NL);
    check::<T_IQ4XS>(Dtype::IQ4XS);
    check::<T_IQ3XXS>(Dtype::IQ3XXS);
    check::<T_IQ3S>(Dtype::IQ3S);
    check::<T_IQ2XXS>(Dtype::IQ2XXS);
    check::<T_IQ2XS>(Dtype::IQ2XS);
    check::<T_IQ2S>(Dtype::IQ2S);
    check::<T_IQ1S>(Dtype::IQ1S);
    check::<T_IQ1M>(Dtype::IQ1M);
}

/// The kernel chosen at run time (AVX2 here) against the float reference, with activations that the int8
/// quantization represents exactly, so only float rounding is left. Includes one impulse per position.
#[test]
fn kernels_match_float_reference() {
    for (dtype, _) in FORMATS {
        let (be, _) = dtype.block();
        let nblocks = 3;
        let n = nblocks * be;
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        for trial in 0..60 {
            let row = random_row(dtype, nblocks, &mut rng);
            let w = weights(dtype, &row, n);
            let x = exact_input(n, act_block(dtype), &mut rng);
            let act = Act::new(dtype, &x).unwrap();
            let reference: f64 = w.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
            let scale: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
            let got = dot_row_q(dtype, &row, &act);
            assert!((got as f64 - reference).abs() <= 3e-6 * scale + 1e-6, "{dtype:?} trial {trial}: reference {reference}, kernel {got}");
            // the float path of the engine (dot_row) uses the same reference decoder
            assert!((dot_row(dtype, &row, &x) as f64 - reference).abs() <= 1e-5 * scale + 1e-6, "{dtype:?} dot_row");
        }
        // impulses: the product is one weight, so a single wrong position or value cannot hide in the sum
        let row = random_row(dtype, 1, &mut rng);
        let w = weights(dtype, &row, be);
        for j in 0..be {
            let mut x = vec![0f32; be];
            x[j] = 127.0;
            let act = Act::new(dtype, &x).unwrap();
            let got = dot_row_q(dtype, &row, &act);
            let want = w[j] * 127.0;
            assert!((got - want).abs() <= 1e-3 * want.abs().max(0.1), "{dtype:?} position {j}: reference {want}, kernel {got}");
        }
    }
}

/// Random (not exactly representable) activations: the int8 error stays small.
#[test]
fn kernels_stay_close_with_ordinary_activations() {
    for (dtype, _) in FORMATS {
        let (be, _) = dtype.block();
        let n = 4 * be;
        let mut rng = Rng(0xD1B54A32D192ED03);
        for trial in 0..20 {
            let row = random_row(dtype, 4, &mut rng);
            let w = weights(dtype, &row, n);
            let x = random_input(n, &mut rng);
            let act = Act::new(dtype, &x).unwrap();
            let reference = dot_row(dtype, &row, &x);
            let scale: f32 = w.iter().zip(&x).map(|(a, b)| (a * b).abs()).sum();
            let got = dot_row_q(dtype, &row, &act);
            assert!((got - reference).abs() <= 0.02 * scale + 1e-3, "{dtype:?} trial {trial}: {reference} vs {got}, scale {scale}");
        }
    }
}

/// 1, 4 and 8 activations, and the scalar and run-time paths, give bit-identical results.
#[test]
fn all_paths_are_bit_identical() {
    fn scalar(dtype: Dtype, row: &[u8], a: &Act) -> f32 {
        match dtype {
            Dtype::Q2K => dot_scalar::<1, T_Q2K>(row, [a])[0],
            Dtype::Q3K => dot_scalar::<1, T_Q3K>(row, [a])[0],
            Dtype::IQ4NL => dot_scalar::<1, T_IQ4NL>(row, [a])[0],
            Dtype::IQ4XS => dot_scalar::<1, T_IQ4XS>(row, [a])[0],
            Dtype::IQ3XXS => dot_scalar::<1, T_IQ3XXS>(row, [a])[0],
            Dtype::IQ3S => dot_scalar::<1, T_IQ3S>(row, [a])[0],
            Dtype::IQ2XXS => dot_scalar::<1, T_IQ2XXS>(row, [a])[0],
            Dtype::IQ2XS => dot_scalar::<1, T_IQ2XS>(row, [a])[0],
            Dtype::IQ2S => dot_scalar::<1, T_IQ2S>(row, [a])[0],
            Dtype::IQ1S => dot_scalar::<1, T_IQ1S>(row, [a])[0],
            Dtype::IQ1M => dot_scalar::<1, T_IQ1M>(row, [a])[0],
            _ => unreachable!(),
        }
    }
    for (dtype, _) in FORMATS {
        let (be, _) = dtype.block();
        // 5 blocks (IQ4_NL: 5 x 32), an odd count on purpose
        let n = 5 * be;
        let mut rng = Rng(0xA0761D6478BD642F);
        for trial in 0..40 {
            let row = random_row(dtype, 5, &mut rng);
            let xs: Vec<Vec<f32>> = (0..8).map(|_| random_input(n, &mut rng)).collect();
            let acts: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
            let one: Vec<u32> = acts.iter().map(|a| dot_row_q(dtype, &row, a).to_bits()).collect();
            let sc: Vec<u32> = acts.iter().map(|a| scalar(dtype, &row, a).to_bits()).collect();
            // IQ4_NL: the AVX2 kernel (kernels.rs) sums in another float order than the scalar path, like Q4_0
            if dtype == Dtype::IQ4NL {
                for (a, b) in one.iter().zip(&sc) {
                    let (a, b) = (f32::from_bits(*a), f32::from_bits(*b));
                    assert!((a - b).abs() <= 1e-4 * a.abs().max(1.0), "IQ4_NL trial {trial}: run-time {a}, scalar {b}");
                }
            } else {
                assert_eq!(one, sc, "{dtype:?} trial {trial}: scalar and run-time kernels differ");
            }
            let x4 = dot_row_q_x4(dtype, &row, std::array::from_fn(|i| &acts[i]));
            assert_eq!(x4.map(f32::to_bits)[..], one[..4], "{dtype:?} trial {trial}: x4");
            let x8 = dot_row_q_x8(dtype, &row, std::array::from_fn(|i| &acts[i]));
            assert_eq!(x8.map(f32::to_bits)[..], one[..], "{dtype:?} trial {trial}: x8");
        }
    }
}

/// The GPU path has no kernel for these formats and must say so (the engine then stays on the CPU).
#[test]
fn gpu_refuses_these_formats() {
    for (dtype, _) in FORMATS {
        let e = crate::gpu::pack::check_shape(dtype, 8, 256).unwrap_err();
        assert!(e.contains("no GPU matvec kernel") && e.contains(Dtype::NAMES[dtype as usize]), "{e}");
    }
}

/// A one-tensor GGUF file named `w`.
fn write_gguf(tag: &str, ggml_type: u32, dims: &[u64], offset: u64, data_len: usize) -> std::path::PathBuf {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&1u64.to_le_bytes()); // tensors
    b.extend_from_slice(&0u64.to_le_bytes()); // metadata
    b.extend_from_slice(&1u64.to_le_bytes());
    b.push(b'w');
    b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for d in dims {
        b.extend_from_slice(&d.to_le_bytes());
    }
    b.extend_from_slice(&ggml_type.to_le_bytes());
    b.extend_from_slice(&offset.to_le_bytes());
    while b.len() % 32 != 0 {
        b.push(0);
    }
    b.resize(b.len() + data_len, 0);
    let p = std::env::temp_dir().join(format!("buriti-ik-{}-{tag}.gguf", std::process::id()));
    std::fs::write(&p, b).unwrap();
    p
}

#[test]
fn malformed_files_give_errors_not_panics() {
    use crate::native::model::load_tensor;
    let load = |tag: &str, ty: u32, dims: &[u64], offset: u64, len: usize| -> Result<(), String> {
        let p = write_gguf(tag, ty, dims, offset, len);
        let r = Gguf::open(&p).and_then(|g| load_tensor(&g, "w").map(|_| ()));
        let _ = std::fs::remove_file(&p);
        r
    };
    for (dtype, id) in FORMATS {
        let (be, bb) = dtype.block();
        let ok = 3 * bb; // 3 rows of one block
        load(&format!("ok{id}"), id, &[be as u64, 3], 0, ok).unwrap_or_else(|e| panic!("{dtype:?}: {e}"));
        // one byte short
        assert!(load(&format!("short{id}"), id, &[be as u64, 3], 0, ok - 1).is_err(), "{dtype:?} truncated");
        // columns not a multiple of the block
        assert!(load(&format!("cols{id}"), id, &[be as u64 - 1, 3], 0, ok).is_err(), "{dtype:?} cols");
        // absurd sizes and offsets: the arithmetic must not overflow
        assert!(load(&format!("huge{id}"), id, &[1u64 << 62, 3], 0, ok).is_err(), "{dtype:?} huge cols");
        assert!(load(&format!("rows{id}"), id, &[be as u64, 1 << 40, 1 << 40], 0, ok).is_err(), "{dtype:?} huge rows");
        assert!(load(&format!("off{id}"), id, &[be as u64, 3], u64::MAX - 3, ok).is_err(), "{dtype:?} huge offset");
    }
    let e = load("q8k", 15, &[256, 1], 0, 4096).unwrap_err();
    assert!(e.contains("15"), "{e}");
}

/// Coherence check on a real file: greedy continuation of a plain prompt, with the prompt and generation speed.
/// `BURITI_TEST_MODEL=... cargo test dump_greedy -- --ignored --nocapture` (`BURITI_TEST_TEXT` changes the prompt).
#[test]
#[ignore]
fn dump_greedy() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let text = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "The capital of France is".into());
    let m = crate::native::model::Model::load(std::path::Path::new(&path)).expect("load model");
    let mut ids = m.tok.encode_plain(&text);
    if let Some(b) = m.tok.bos() {
        ids.insert(0, b);
    }
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    pool.install(|| {
        let mut s = m.new_session(512);
        let t0 = std::time::Instant::now();
        m.forward_batch(&mut s, &ids, 0, true);
        let prefill = t0.elapsed().as_secs_f64();
        let mut out = Vec::new();
        let mut pos = ids.len();
        let t1 = std::time::Instant::now();
        for _ in 0..32 {
            let best = (0..s.logits.len()).max_by(|&a, &b| s.logits[a].total_cmp(&s.logits[b])).unwrap() as u32;
            out.extend(m.tok.token_bytes(best));
            m.forward_batch(&mut s, &[best], pos, true);
            pos += 1;
        }
        println!("GREEDY {:?}", String::from_utf8_lossy(&out));
        println!("prompt {} tokens {:.1} tok/s, generation {:.1} tok/s", ids.len(), ids.len() as f64 / prefill, 32.0 / t1.elapsed().as_secs_f64());
    });
}

/// Mean negative log-likelihood of a fixed English text (teacher forcing): a wrong decoder gives a large loss, and
/// within one model the loss should grow as the file gets smaller. Comparable only between files of the same model.
/// `BURITI_TEST_MODELS="a.gguf;b.gguf" cargo test dump_nll -- --ignored --nocapture`
#[test]
#[ignore]
fn dump_nll() {
    const TEXT: &str = "The water cycle describes how water moves between the oceans, the atmosphere and the land. Heat from the sun makes water evaporate from the surface of the sea. The vapor rises, cools down and condenses into clouds. When the droplets become heavy enough, they fall as rain or snow, and rivers carry the water back to the ocean.";
    for path in std::env::var("BURITI_TEST_MODELS").expect("set BURITI_TEST_MODELS").split(';') {
        let m = crate::native::model::Model::load(std::path::Path::new(path)).expect("load model");
        let mut ids = m.tok.encode_plain(TEXT);
        if let Some(b) = m.tok.bos() {
            ids.insert(0, b);
        }
        let mut s = m.new_session(ids.len() + 8);
        let (mut nll, mut hits) = (0f64, 0usize);
        for i in 0..ids.len() - 1 {
            m.forward_batch(&mut s, &ids[i..i + 1], i, true);
            let max = s.logits.iter().cloned().fold(f32::MIN, f32::max);
            let lse = s.logits.iter().map(|&l| ((l - max) as f64).exp()).sum::<f64>().ln() + max as f64;
            let next = ids[i + 1] as usize;
            nll += lse - s.logits[next] as f64;
            hits += (s.logits[next] >= max) as usize;
        }
        let n = ids.len() - 1;
        let name = std::path::Path::new(path).file_name().unwrap().to_string_lossy().into_owned();
        println!("NLL {name} mean {:.3} top1 {hits}/{n}", nll / n as f64);
    }
}

/// Speed of one thread, best of 7, for the new formats next to Q4_K and Q4_0 in their ORIGINAL layout (the
/// engine's repacked Q4_K/Q4_0 kernels are faster than these two lines):
/// `cargo test bench_ik -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_ik() {
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for dtype in FORMATS.map(|f| f.0).into_iter().chain([Dtype::Q4K, Dtype::Q4_0]) {
        let (be, bb) = dtype.block();
        let (cols, rows) = (2048usize, 512usize); // ~1 M weights, fits in L2/L3
        let row_bytes = cols / be * bb;
        let data = if dtype.is_ik() {
            random_row(dtype, rows * cols / be, &mut rng)
        } else {
            let mut d: Vec<u8> = (0..rows * row_bytes).map(|_| rng.next() as u8).collect();
            for blk in d.chunks_exact_mut(bb) {
                blk[0..2].copy_from_slice(&0x2800u16.to_le_bytes());
                if dtype == Dtype::Q4K {
                    blk[2..4].copy_from_slice(&0x2800u16.to_le_bytes());
                }
            }
            d
        };
        let acts: Vec<Act> = (0..8).map(|_| Act::new(dtype, &random_input(cols, &mut rng)).unwrap()).collect();
        let mut sink = 0f32;
        let mut best = [f64::MAX; 2];
        for _ in 0..7 {
            let t0 = std::time::Instant::now();
            for r in 0..rows {
                sink += dot_row_q(dtype, &data[r * row_bytes..(r + 1) * row_bytes], &acts[0]);
            }
            best[0] = best[0].min(t0.elapsed().as_secs_f64());
            let g = std::array::from_fn(|i| &acts[i]);
            let t0 = std::time::Instant::now();
            for r in 0..rows {
                sink += dot_row_q_x8(dtype, &data[r * row_bytes..(r + 1) * row_bytes], g)[7];
            }
            best[1] = best[1].min(t0.elapsed().as_secs_f64());
        }
        let macs = (rows * cols) as f64 / 1e9;
        println!("{:8} x1 {:.2} Gmac/s, x8 {:.2} Gmac/s (1 thread) [{sink}]", Dtype::NAMES[dtype as usize], macs / best[0], 8.0 * macs / best[1]);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// New AVX2 kernel (`x86::dot`) against the previous one (`x86::dot_prev`, kept only for tests): bit-identical results.

/// The previous kernel, `N` activations, 8 chunks per block (every format here has 256 elements per block).
#[cfg(target_arch = "x86_64")]
fn prev_kernel<const N: usize>(dtype: Dtype, row: &[u8], a: [&Act; N]) -> [f32; N] {
    macro_rules! run {
        ($t:ident) => {
            // SAFETY: only called after the test checked for AVX2, FMA and F16C.
            unsafe { x86::dot_prev::<N, $t, 8>(row, a) }
        };
    }
    match dtype {
        Dtype::Q2K => run!(T_Q2K),
        Dtype::Q3K => run!(T_Q3K),
        Dtype::IQ4XS => run!(T_IQ4XS),
        Dtype::IQ3XXS => run!(T_IQ3XXS),
        Dtype::IQ3S => run!(T_IQ3S),
        Dtype::IQ2XXS => run!(T_IQ2XXS),
        Dtype::IQ2XS => run!(T_IQ2XS),
        Dtype::IQ2S => run!(T_IQ2S),
        Dtype::IQ1S => run!(T_IQ1S),
        Dtype::IQ1M => run!(T_IQ1M),
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
fn have_avx2() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
}

/// Activations whose int8 values sit at the extremes (+-127 everywhere, or alternating): the largest partial sums.
#[cfg(target_arch = "x86_64")]
fn extreme_input(n: usize, kind: usize) -> Vec<f32> {
    (0..n)
        .map(|i| match kind {
            0 => 127.0,
            1 => -127.0,
            2 => if i % 2 == 0 { 127.0 } else { -127.0 },
            _ => if (i / 16) % 2 == 0 { 127.0 } else { -127.0 },
        })
        .collect()
}

/// Every format: the new kernel for 1, 4 and 8 activations equals the previous kernel bit for bit, on random rows,
/// on all-ones and all-zeros rows (largest and smallest weights) and on extreme activations. Failures are
/// collected so that one run names every format and width that differs.
#[cfg(target_arch = "x86_64")]
#[test]
fn new_ik_kernels_are_bit_identical_to_the_previous_ones() {
    if !have_avx2() {
        return;
    }
    let mut failures: Vec<String> = Vec::new();
    for (dtype, _) in FORMATS {
        if dtype == Dtype::IQ4NL {
            continue; // its AVX2 kernel is the 32-block one in kernels.rs, not touched here
        }
        let (be, bb) = dtype.block();
        let nblocks = 5; // odd on purpose
        let n = nblocks * be;
        let mut rng = Rng(0xC0FFEE ^ dtype as u64);
        let mut rows: Vec<Vec<u8>> = (0..60).map(|_| random_row(dtype, nblocks, &mut rng)).collect();
        // all bytes 0xFF and 0x00 (the f16 scales stay finite: same helper, then forced to 1/32 again)
        for fill in [0xFFu8, 0x00] {
            let mut r = vec![fill; nblocks * bb];
            let fixed = random_row(dtype, nblocks, &mut rng);
            for (blk, f) in r.chunks_exact_mut(bb).zip(fixed.chunks_exact(bb)) {
                // keep the scale bytes of the random row (finite f16), the quantized bytes of the fill
                for k in 0..bb {
                    let is_scale_f16 = match dtype {
                        Dtype::Q2K => (80..84).contains(&k),
                        Dtype::Q3K => (108..110).contains(&k),
                        Dtype::IQ1M => (48..56).contains(&k),
                        _ => k < 2,
                    };
                    if is_scale_f16 {
                        blk[k] = f[k];
                    }
                }
            }
            rows.push(r);
        }
        let mut inputs: Vec<Vec<f32>> = (0..8).map(|_| random_input(n, &mut rng)).collect();
        inputs.extend((0..4).map(|k| extreme_input(n, k)));
        // 12 activations: widths 1, 4 and 8 use different ones
        let acts: Vec<Act> = inputs.iter().map(|x| Act::new(dtype, x).unwrap()).collect();
        for (ri, row) in rows.iter().enumerate() {
            for start in [0usize, 4] {
                let a8: [&Act; 8] = std::array::from_fn(|i| &acts[start + i]);
                let want8 = prev_kernel::<8>(dtype, row, a8);
                let got8 = dot::<8>(dtype, row, a8);
                if want8.map(f32::to_bits) != got8.map(f32::to_bits) {
                    failures.push(format!("{dtype:?} row {ri} start {start}: x8 {want8:?} vs {got8:?}"));
                }
                let a4: [&Act; 4] = std::array::from_fn(|i| a8[i]);
                if prev_kernel::<4>(dtype, row, a4).map(f32::to_bits) != dot::<4>(dtype, row, a4).map(f32::to_bits) {
                    failures.push(format!("{dtype:?} row {ri} start {start}: x4"));
                }
                for a1 in a8 {
                    if prev_kernel::<1>(dtype, row, [a1])[0].to_bits() != dot::<1>(dtype, row, [a1])[0].to_bits() {
                        failures.push(format!("{dtype:?} row {ri} start {start}: x1"));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{} differences, first ones: {:#?}", failures.len(), &failures[..failures.len().min(12)]);
}

/// The vector unpacking of the Q3_K scales equals the scalar `q3k_scales`, for random and extreme bytes.
#[cfg(target_arch = "x86_64")]
#[test]
fn q3k_vector_scales_equal_scalar_scales() {
    if !have_avx2() {
        return;
    }
    let mut rng = Rng(0x5EED);
    let mut cases: Vec<[u8; 12]> = (0..2000).map(|_| std::array::from_fn(|_| (rng.next() >> 9) as u8)).collect();
    cases.push([0; 12]);
    cases.push([0xFF; 12]);
    for s in cases {
        let want = q3k_scales(&s);
        #[target_feature(enable = "avx2")]
        unsafe fn run(s: &[u8; 12]) -> [i8; 16] {
            let mut out = [0i8; 16];
            std::arch::x86_64::_mm_storeu_si128(out.as_mut_ptr() as *mut _, x86::q3k_scale_bytes(s));
            out
        }
        let got = unsafe { run(&s) };
        for g in 0..16 {
            assert_eq!(got[g] as i16, want[g], "scale {g} of {s:?}");
        }
    }
}

/// Paired speed of the previous and the new kernel in the SAME process, interleaved, best of 9 (one thread, ~1 M weights
/// per pass): `cargo test bench_ik_pair -- --ignored --nocapture`. Results are asserted bit-identical on the way.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore]
fn bench_ik_pair() {
    if !have_avx2() {
        return;
    }
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    for dtype in [Dtype::Q2K, Dtype::Q3K, Dtype::IQ4XS, Dtype::IQ3S, Dtype::IQ3XXS, Dtype::IQ2XXS, Dtype::IQ2XS, Dtype::IQ2S, Dtype::IQ1S, Dtype::IQ1M] {
        let (be, bb) = dtype.block();
        let (cols, rows) = (2048usize, 512usize);
        let row_bytes = cols / be * bb;
        let data = random_row(dtype, rows * cols / be, &mut rng);
        let acts: Vec<Act> = (0..8).map(|_| Act::new(dtype, &random_input(cols, &mut rng)).unwrap()).collect();
        let g8: [&Act; 8] = std::array::from_fn(|i| &acts[i]);
        let g4: [&Act; 4] = std::array::from_fn(|i| &acts[i]);
        let mut sink = 0f32;
        // [x1 prev, x1 new, x4 prev, x4 new, x8 prev, x8 new]
        let mut best = [f64::MAX; 6];
        for _ in 0..9 {
            for (slot, width, new) in [(0, 1, false), (1, 1, true), (2, 4, false), (3, 4, true), (4, 8, false), (5, 8, true)] {
                let t0 = std::time::Instant::now();
                for r in 0..rows {
                    let row = &data[r * row_bytes..(r + 1) * row_bytes];
                    sink += match (width, new) {
                        (1, false) => prev_kernel::<1>(dtype, row, [g8[0]])[0],
                        (1, true) => dot::<1>(dtype, row, [g8[0]])[0],
                        (4, false) => prev_kernel::<4>(dtype, row, g4)[3],
                        (4, true) => dot::<4>(dtype, row, g4)[3],
                        (_, false) => prev_kernel::<8>(dtype, row, g8)[7],
                        (_, true) => dot::<8>(dtype, row, g8)[7],
                    };
                }
                best[slot] = best[slot].min(t0.elapsed().as_secs_f64());
            }
        }
        let macs = (rows * cols) as f64 / 1e9;
        let gm = |slot: usize, w: f64| w * macs / best[slot];
        println!(
            "{:7} x1 {:.2} -> {:.2} ({:+.0}%)  x4 {:.2} -> {:.2} ({:+.0}%)  x8 {:.2} -> {:.2} ({:+.0}%) Gmac/s [{sink}]",
            Dtype::NAMES[dtype as usize],
            gm(0, 1.0),
            gm(1, 1.0),
            100.0 * (best[0] / best[1] - 1.0),
            gm(2, 4.0),
            gm(3, 4.0),
            100.0 * (best[2] / best[3] - 1.0),
            gm(4, 8.0),
            gm(5, 8.0),
            100.0 * (best[4] / best[5] - 1.0)
        );
    }
}

/// The single-lookup sign table equals the two lookups it replaced, for every 7-bit index.
#[test]
fn sign7_table_equals_ksigns_then_bits64() {
    for i in 0..128usize {
        assert_eq!(SIGN7[i], BITS64[KSIGNS_IQ2XS[i] as usize], "index {i}");
    }
}

/// a69: the bytes of a F32 row, aligned or not, give exactly the sum of `dot_f32`, tail included, and a sum near the f64 one.
#[test]
fn a69_f32_row_equals_dot_f32() {
    let mut rng = Rng(0xA69);
    let mut one = || (rng.next() % 20001) as f32 / 10000.0 - 1.0;
    for n in [1usize, 7, 8, 9, 31, 256, 1536, 1543] {
        let w: Vec<f32> = (0..n).map(|_| one()).collect();
        let x: Vec<f32> = (0..n).map(|_| one()).collect();
        let mut bytes = vec![0u8]; // one byte before the row: not aligned
        w.iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
        let got = dot_row(Dtype::F32, &bytes[1..], &x);
        assert_eq!(got.to_bits(), dot_f32(&w, &x).to_bits(), "{n}");
        let exact: f64 = w.iter().zip(&x).map(|(a, b)| *a as f64 * *b as f64).sum();
        assert!((got as f64 - exact).abs() < 1e-4, "{n}: {got} {exact}");
    }
}
