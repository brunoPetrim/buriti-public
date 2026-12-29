//! Tests of the activation transform of rotated weights (`hadamard.rs`): the fast transform against the dense matrix written from its definition
//! (`(-1)^popcount(r & c) / sqrt(block)`, f64), the order of the steps against the algebra `W x = W_f H D x`, and the SIMD kernels against the generic
//! code, bit for bit. Whole models are in `qwen35_had_tests.rs`. Planted defects: `BURITI_PLANT_A70_BONSAI` (`tools/plants.js`).

use super::*;

fn rnd(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    (*s % 20001) as f32 / 10000.0 - 1.0
}

fn sign_vec(n: usize, s: &mut u64) -> Vec<f32> {
    (0..n).map(|_| if rnd(s) < 0.0 { -1.0 } else { 1.0 }).collect()
}

/// `H x` by the definition of the matrix, block after block.
fn dense(x: &[f64], block: usize) -> Vec<f64> {
    let at = |r: usize, c: usize| if (r & c).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
    x.chunks(block).flat_map(|b| (0..block).map(|r| (0..block).map(|c| at(r, c) * b[c]).sum::<f64>() / (block as f64).sqrt()).collect::<Vec<f64>>()).collect()
}

fn had(block: usize, widths: &[usize], s: &mut u64) -> Had {
    Had { block, scale: 1.0 / (block as f32).sqrt(), signs: widths.iter().map(|w| (*w, sign_vec(*w, s))).collect(), folded: HashMap::from([(7, false)]), embd: true, heads: (6, 2) }
}

#[test]
fn a70_had_the_fast_transform_is_the_sylvester_matrix() {
    let mut s = 0x1234_5678_9ABC_DEF1u64;
    for bits in 0..=9 {
        let n = 1usize << bits;
        let x: Vec<f32> = (0..n).map(|_| rnd(&mut s)).collect();
        let want = dense(&x.iter().map(|v| *v as f64).collect::<Vec<f64>>(), n);
        let mut got = x.clone();
        super::super::kernels::fwht(&mut got, 1.0 / (n as f32).sqrt());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!((*g as f64 - w).abs() < 1e-5, "size {n}, value {i}: {g} vs {w}");
        }
    }
    // by hand: H2 (3, 1) = (4, 2) / sqrt(2); H4 (1, 0, 0, 0) = 0.5 everywhere; H4 of the second unit vector alternates
    let mut b = [3.0f32, 1.0];
    fwht_generic(&mut b, 1.0);
    assert_eq!(b, [4.0, 2.0]);
    let mut b = [0.0f32, 1.0, 0.0, 0.0];
    fwht_generic(&mut b, 0.5);
    assert_eq!(b, [0.5, -0.5, 0.5, -0.5]);
    let mut b = [0.0f32, 0.0, 1.0, 0.0];
    fwht_generic(&mut b, 0.5);
    assert_eq!(b, [0.5, 0.5, -0.5, -0.5]);
}

#[test]
fn a70_had_the_kernels_give_the_bits_of_the_generic_code() {
    let mut s = 0xFEED_0A70_0000_0001u64;
    for bits in 0..=13 {
        let n = 1usize << bits;
        for amp in [1.0f32, 1e-20, 1e20] {
            let mut x: Vec<f32> = (0..n).map(|_| rnd(&mut s) * amp).collect();
            x[n / 2] = 0.0;
            x[n / 3] = -0.0;
            let scale = 1.0 / (n as f32).sqrt();
            let (mut a, mut b) = (x.clone(), x.clone());
            fwht_generic(&mut a, scale);
            super::super::kernels::fwht(&mut b, scale);
            assert!(a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()), "dispatch, size {n}, amplitude {amp}");
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") {
                let mut c = x.clone();
                // SAFETY: AVX2 was just detected; the length is a power of two.
                unsafe { fwht_avx2(&mut c, scale) };
                assert!(a.iter().zip(&c).all(|(p, q)| p.to_bits() == q.to_bits()), "AVX2, size {n}, amplitude {amp}");
            }
        }
    }
}

/// The NEON kernel, on the emulator outside ARM; its self-test also refuses a wrong kernel.
#[test]
fn a70_had_the_neon_kernel_gives_the_bits_of_the_generic_code() {
    assert!(super::super::kernels::neon_had_self_test(plant() == 11));
    assert!(!super::super::kernels::neon_had_self_test(true), "the self-test must refuse a wrong kernel");
}

/// `W x = W_f (H D x)` with `W_f = W D H` built from the dense matrix, one row and several (one call), two widths; and `D H z` for the embedding.
#[test]
fn a70_had_the_input_undoes_a_folded_weight_and_embed_undoes_a_rotated_row() {
    let mut s = 0xA70_A70_A70u64;
    let h = had(16, &[32, 48], &mut s);
    for cols in [32usize, 48] {
        let d = h.signs[&cols].clone();
        let w: Vec<f64> = (0..cols).map(|_| rnd(&mut s) as f64).collect();
        // H is symmetric, so the row (W D) H is H applied to the row (W D)
        let wf = dense(&w.iter().zip(&d).map(|(a, b)| a * *b as f64).collect::<Vec<f64>>(), 16);
        let x: Vec<f32> = (0..3 * cols).map(|_| rnd(&mut s)).collect();
        let all = h.input(7, &x, cols);
        for (r, row) in x.chunks(cols).enumerate() {
            let want: f64 = w.iter().zip(row).map(|(a, b)| a * *b as f64).sum();
            let got: f64 = wf.iter().zip(&all[r * cols..]).map(|(a, b)| a * *b as f64).sum();
            assert!((got - want).abs() < 1e-5, "width {cols}, row {r}: {got} vs {want}");
            let one = h.input(7, row, cols);
            assert!(one.iter().zip(&all[r * cols..]).all(|(a, b)| a.to_bits() == b.to_bits()), "alone and in a batch, width {cols}, row {r}");
        }
        // the stored row of an embedding `h` is z = H D h
        let mut z: Vec<f32> = wf.iter().map(|v| *v as f32).collect();
        h.embed(&mut z);
        assert!(z.iter().zip(&w).all(|(a, b)| (*a as f64 - b).abs() < 1e-5), "embedding, width {cols}");
    }
}

/// `gdn_v_grouped` with 6 value heads for 2 key heads, 4 values per head. Tiled order of the graph (value head = key head + 2 * repeat):
/// k0r0 k1r0 k0r1 k1r1 k0r2 k1r2; grouped order of the fold: k0r0 k0r1 k0r2 k1r0 k1r1 k1r2, that is heads 0 2 4 1 3 5.
#[test]
fn a70_had_the_value_heads_go_to_the_grouped_order() {
    let mut h = Had { block: 1, scale: 1.0, signs: HashMap::new(), folded: HashMap::from([(7, true), (8, false)]), embd: false, heads: (6, 2) };
    let x: Vec<f32> = (0..24).map(|i| i as f32).collect();
    let want: Vec<f32> = [0, 2, 4, 1, 3, 5].iter().flat_map(|k| (0..4).map(move |j| (k * 4 + j) as f32)).collect();
    assert_eq!(h.input(7, &x, 24), want);
    assert_eq!(h.input(8, &x, 24), x, "another weight keeps the order");
    // and before the signs: the sign of place 4 goes to the value that arrives there (head 2)
    let mut d = vec![1.0f32; 24];
    d[4] = -1.0;
    h.signs.insert(24, d);
    assert_eq!(h.input(7, &x, 24)[4], -8.0);
}
