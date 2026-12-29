//! Optional 4-bit KV cache (`kv_type = "q4_0"`, experimental, ROADMAP item 132): K and V are stored as Q4_0 blocks (32 values = one
//! f16 scale + 32 codes of 4 bits, 18 bytes instead of 64 for f16: 28% of the f16 size) and the attention reads them directly.
//!
//! **Sources read before writing.** Block format and rounding: `quantize_row_q4_0_ref` of `ggml/src/ggml-quants.c`; rotation:
//! `ggml_gen_hadamard` and the constructor of `llama_kv_cache` in `src/llama-kv-cache.cpp`, `build_attn` in `src/llama-graph.cpp`
//! (llama.cpp tag b13683, commit d5805a310531, MIT; the rotation came with pull request 21038). Re-implemented here, not copied. The
//! rotation is the one idea taken from this family of methods (TurboQuant, arXiv 2504.19874, rotates at random so that every
//! coordinate has nearly the same distribution; QuaRot does it with a Hadamard matrix); its 1-bit correction of the inner product is
//! NOT implemented.
//!
//! **Rotation.** One large value in a block makes the step of the whole block large and the 31 other values disappear. An orthonormal
//! matrix H spreads it: `(H q) . (H k) = q . k`, and the output is a weighted sum of the rows `H v`, so `H` applied once more gives the
//! answer back (`H H = I`). Like llama.cpp: only when the head size is a multiple of 64, K in blocks of the largest `64 * 2^n` that
//! divides the head size, V in blocks of 64. `BURITI_KV_Q4_ROT=0` stores the values as they are (experiment only, read once).
//!
//! **Arithmetic (the contract of the three kernels: generic, AVX2, NEON give the SAME BITS).** The query is quantized to 8 bits per
//! block of 32 (`QBlk`), as llama.cpp does for its Q4_0 cache. Score of position t, head j: `s = 0`, then for every block b in order
//! `s = s + (dk * dq) * (I as f32)` with `I` the exact integer dot product of the codes, then `s * scale`. Output element i:
//! `acc = 0`, then for t = 0, 1, 2, ... `acc = acc + (p_t * d_t) * (code as f32)`, a multiplication and an addition, NOT fused, so that
//! a processor without FMA gives the same bits. Soft capping and softmax are the shared functions of `vmath.rs`.
//! Batch prefill and one token at a time call the same `store` and the same `attend`, so they agree bit for bit.

use super::{
    f16::f32_to_f16,
    kvq8::QB,
    quant::f16_to_f32,
    vmath::{soft_cap, softmax, MAX_HEAD_DIM},
};

#[path = "neon_attn_q4.rs"]
mod neon_attn_q4;

/// Blocks of the largest head.
const MAX_BLOCKS: usize = MAX_HEAD_DIM / QB;
/// Size of the rotation of V, and the smallest one of K.
const ROT_MIN: usize = 64;

/// One block: the f16 scale (bits) and 32 codes; `value = scale * (code - 8)`, value `i` in the low half of byte `i`, value `16 + i`
/// in the high half (the layout of `block_q4_0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Q4Blk {
    pub d: u16,
    pub q: [u8; QB / 2],
}

impl Q4Blk {
    pub const ZERO: Q4Blk = Q4Blk { d: 0, q: [0x88; QB / 2] };

    /// The 32 signed codes (-8 to 7).
    #[inline(always)]
    pub fn codes(&self) -> [i8; QB] {
        let mut o = [0i8; QB];
        for (i, &x) in self.q.iter().enumerate() {
            o[i] = (x & 15) as i8 - 8;
            o[i + QB / 2] = (x >> 4) as i8 - 8;
        }
        o
    }
}

/// Bytes one block takes (a block of 32 f16 values takes 64).
pub const BLOCK_BYTES: usize = std::mem::size_of::<Q4Blk>();

/// Planted bugs for the tests with teeth, `BURITI_PLANT_A70_KVQ4=<n>`: 1 the scale loses the sign of the largest value; 2 the two
/// halves of a block are swapped; 3 the query is not rotated; 4 the output is not rotated back; 5 V is rotated with the size of K;
/// 6 the last byte of a block is not restored from a saved file; 7 the type is not part of the identity of a saved file; 8 neither is
/// the rotation; 11 AVX2: the offset of the codes is not taken out of the score; 12 AVX2: the halves of V are swapped; 21 NEON: the
/// scores of positions 1 and 2 are swapped; 22 NEON: the high half of K is not read; 23 NEON: the halves of V are swapped; 24 NEON:
/// the scale of the query block is that of the first block.
pub(crate) fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A70_KVQ4").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == _n
    }
    #[cfg(not(test))]
    false
}

/// How a session stores its KV cache.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvKind {
    F16,
    Q8,
    Q4 { rot: bool },
}

impl KvKind {
    /// What the setting `kv_type` asks for. Anything but `q8_0` and `q4_0` is f16.
    pub fn parse(kv_type: &str) -> KvKind {
        let t = kv_type.trim();
        if super::kvq8::is_q8(t) {
            KvKind::Q8
        } else if t.eq_ignore_ascii_case("q4_0") {
            KvKind::Q4 { rot: rotation_on() }
        } else {
            KvKind::F16
        }
    }

    /// The name of the setting.
    pub fn name(self) -> &'static str {
        match self {
            KvKind::F16 => "f16",
            KvKind::Q8 => "q8_0",
            KvKind::Q4 { .. } => "q4_0",
        }
    }

    /// The name inside the identity of saved states: caches with different tags are never mixed.
    pub fn tag(self) -> &'static str {
        match self {
            KvKind::Q4 { .. } if plant(7) => "f16",
            KvKind::Q4 { rot: true } if !plant(8) => "q4_0-h",
            k => k.name(),
        }
    }

    /// Bytes of a KV cache that takes `f16_bytes` as f16 (whole blocks: `head_dim` is a multiple of 32 whenever a block type is used).
    pub fn plan_bytes(self, f16_bytes: u64) -> u64 {
        match self {
            KvKind::F16 => f16_bytes,
            KvKind::Q8 => super::kvq8::plan_bytes(f16_bytes, true),
            KvKind::Q4 { .. } => (f16_bytes as u128 * BLOCK_BYTES as u128 / (QB as u128 * 2)) as u64,
        }
    }
}

/// `BURITI_KV_Q4_ROT=0` switches the rotation off (environment only, read once per process).
pub(crate) fn rotation_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURITI_KV_Q4_ROT").map_or(true, |v| v.trim() != "0"))
}

/// Can the heads of this size be rotated? (the rule of llama.cpp)
pub fn can_rotate(hd: usize) -> bool {
    hd > 0 && hd % ROT_MIN == 0
}

/// Size of the rotation of K and of the query: the largest `64 * 2^n` that divides the head size.
fn rot_k(hd: usize) -> usize {
    let mut n = ROT_MIN;
    while hd % (2 * n) == 0 {
        n *= 2;
    }
    n
}

/// `x = H x` for every run of `n` values (`n` a power of two), `H[i][j] = (-1)^popcount(i & j) / sqrt(n)`: the matrix of
/// `ggml_gen_hadamard`, applied in `n log n` additions.
pub(crate) fn rotate(x: &mut [f32], n: usize) {
    debug_assert!(n.is_power_of_two() && x.len() % n == 0);
    let k = 1.0 / (n as f32).sqrt();
    for row in x.chunks_exact_mut(n) {
        let mut s = 1;
        while s < n {
            for c in row.chunks_exact_mut(2 * s) {
                let (a, b) = c.split_at_mut(s);
                for (p, q) in a.iter_mut().zip(b.iter_mut()) {
                    let (u, v) = (*p, *q);
                    *p = u + v;
                    *q = u - v;
                }
            }
            s *= 2;
        }
        for v in row.iter_mut() {
            *v *= k;
        }
    }
}

/// Quantizes `src` (a multiple of 32 values) into `dst`: the scale is the value of largest magnitude divided by -8, so that value is
/// exact (to the f16 rounding of the scale) and the other side ends at 7 steps.
pub fn quantize_row(src: &[f32], dst: &mut [Q4Blk]) {
    debug_assert_eq!(src.len(), dst.len() * QB);
    for (blk, x) in dst.iter_mut().zip(src.chunks_exact(QB)) {
        let (mut amax, mut max) = (0f32, 0f32);
        for &v in x {
            if amax < v.abs() {
                amax = v.abs();
                max = if plant(1) { amax } else { v };
            }
        }
        let d = if plant(1) { max / 8.0 } else { max / -8.0 };
        blk.d = f32_to_f16(d);
        if f16_to_f32(blk.d) == 0.0 {
            // below ~2e-7: stored as zeros, far below any real K or V value
            *blk = Q4Blk::ZERO;
            continue;
        }
        let id = 1.0 / d;
        let code = |v: f32| ((v * id + 8.5) as i32).clamp(0, 15) as u8;
        for (i, o) in blk.q.iter_mut().enumerate() {
            let (a, b) = (code(x[i]), code(x[i + QB / 2]));
            *o = if plant(2) { b | (a << 4) } else { a | (b << 4) };
        }
    }
}

/// Writes the K and V row of position `pos` into the cache of a layer. `k` and `v` are rotated in place (the caller does not read them
/// again).
pub fn store(k: &mut [f32], v: &mut [f32], kc: &mut [Q4Blk], vc: &mut [Q4Blk], pos: usize, hd: usize, rot: bool) {
    if rot {
        rotate(k, rot_k(hd));
        rotate(v, if plant(5) { rot_k(hd) } else { ROT_MIN });
    }
    let n = k.len() / QB;
    quantize_row(k, &mut kc[pos * n..(pos + 1) * n]);
    quantize_row(v, &mut vc[pos * n..(pos + 1) * n]);
}

/// One block of the query: 8-bit codes, their sum and the scale.
#[derive(Clone, Copy, Debug)]
pub(crate) struct QBlk {
    pub q: [i8; QB],
    /// read by the AVX2 kernel only (it multiplies the codes with their offset still in)
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub sum: i32,
    pub d: f32,
}

impl QBlk {
    const ZERO: QBlk = QBlk { q: [0; QB], sum: 0, d: 0.0 };
}

fn quantize_query(src: &[f32], dst: &mut [QBlk]) {
    debug_assert_eq!(src.len(), dst.len() * QB);
    for (blk, x) in dst.iter_mut().zip(src.chunks_exact(QB)) {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        if d < f32::MIN_POSITIVE {
            *blk = QBlk::ZERO;
            continue;
        }
        let inv = 1.0 / d;
        for (q, &v) in blk.q.iter_mut().zip(x) {
            let y = v * inv;
            *q = ((y + if y < 0.0 { -0.5 } else { 0.5 }) as i32).clamp(-127, 127) as i8;
        }
        blk.sum = blk.q.iter().map(|&q| q as i32).sum();
        blk.d = d;
    }
}

/// One token's attention for a KV head group over the positions `0 ..= pos` of the slices given. Same contract as
/// `vmath::attend_group_capped`; `rot` says how the cache was written.
#[allow(clippy::too_many_arguments)]
pub fn attend(q: &[f32], kc: &[Q4Blk], vc: &[Q4Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, rot: bool, scores: &mut [f32], out: &mut [f32]) {
    assert!(hd > 0 && hd <= MAX_HEAD_DIM && hd % QB == 0 && kv_dim % QB == 0 && (!rot || can_rotate(hd)));
    assert!(q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * (pos + 1));
    assert!(kc.len() >= (pos * kv_dim + (g + 1) * hd) / QB && vc.len() >= (pos * kv_dim + (g + 1) * hd) / QB);
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<QBlk>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    SCRATCH.with(|c| {
        let (qr, qb) = &mut *c.borrow_mut();
        qr.clear();
        qr.extend_from_slice(&q[..group * hd]);
        if rot && !plant(3) {
            rotate(qr, rot_k(hd));
        }
        qb.clear();
        qb.resize(group * hd / QB, QBlk::ZERO);
        quantize_query(qr, qb);
        attend_blocks(qb, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out);
    });
    if rot && !plant(4) {
        rotate(&mut out[..group * hd], ROT_MIN);
    }
}

/// The kernel of this processor (the bounds were checked by `attend`).
#[allow(clippy::too_many_arguments)]
fn attend_blocks(q: &[QBlk], kc: &[Q4Blk], vc: &[Q4Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if super::vmath::has_avx2() {
            // SAFETY: AVX2 was confirmed; the bounds were checked by the caller.
            return unsafe { attend_avx2(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if neon_attn_q4::enabled() {
            // SAFETY: NEON is part of ARMv8 (aarch64); the bounds were checked by the caller and `enabled` ran the self-test.
            return unsafe { neon_attn_q4::attend_neon(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out) };
        }
    }
    attend_generic(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out)
}

/// Soft capping and softmax of the scores of every head (the same code on every path).
fn weights(scores: &mut [f32], np: usize, cap: f32) {
    soft_cap(scores, cap);
    for row in scores.chunks_mut(np) {
        softmax(row);
    }
}

/// The generic path, the reference of the other two.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_generic(q: &[QBlk], kc: &[Q4Blk], vc: &[Q4Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    let (np, nb, bs) = (pos + 1, hd / QB, kv_dim / QB);
    let mut u = [([0i8; QB], 0f32); MAX_BLOCKS];
    for t in 0..np {
        for (c, b) in u.iter_mut().zip(&kc[t * bs + g * nb..][..nb]) {
            *c = (b.codes(), f16_to_f32(b.d));
        }
        for j in 0..group {
            let mut s = 0f32;
            for ((k, dk), qb) in u.iter().zip(&q[j * nb..(j + 1) * nb]) {
                let i: i32 = k.iter().zip(&qb.q).map(|(&a, &b)| a as i32 * b as i32).sum();
                s += (dk * qb.d) * i as f32;
            }
            scores[j * np + t] = s * scale;
        }
    }
    weights(&mut scores[..group * np], np, cap);
    out[..group * hd].fill(0.0);
    for t in 0..np {
        for (b, blk) in vc[t * bs + g * nb..][..nb].iter().enumerate() {
            let c = blk.codes();
            let d = f16_to_f32(blk.d);
            for j in 0..group {
                let w = scores[j * np + t] * d;
                for (o, &x) in out[j * hd + b * QB..][..QB].iter_mut().zip(&c) {
                    *o += w * x as f32;
                }
            }
        }
    }
}

/// The 32 codes of a block without the offset (0 to 15), one per byte.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn unpack_avx2(b: &Q4Blk) -> std::arch::x86_64::__m256i {
    use std::arch::x86_64::*;
    let x = _mm_loadu_si128(b.q.as_ptr() as *const __m128i);
    _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(x), x), _mm256_set1_epi8(15))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_avx2(q: &[QBlk], kc: &[Q4Blk], vc: &[Q4Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let (np, nb, bs) = (pos + 1, hd / QB, kv_dim / QB);
    let hb = g * nb;
    // 1) scores, four positions at a time (a shorter last group leaves the other lanes unused)
    let ones = _mm256_set1_epi16(1);
    let mut u = [[_mm256_setzero_si256(); 4]; MAX_BLOCKS];
    let mut d = [[0f32; 4]; MAX_BLOCKS];
    let mut t = 0;
    while t < np {
        let n = (np - t).min(4);
        for r in 0..n {
            for (b, blk) in kc[(t + r) * bs + hb..][..nb].iter().enumerate() {
                u[b][r] = unpack_avx2(blk);
                d[b][r] = f16_to_f32(blk.d);
            }
        }
        for j in 0..group {
            let mut s = _mm_setzero_ps();
            for (b, qb) in q[j * nb..(j + 1) * nb].iter().enumerate() {
                let qv = _mm256_loadu_si256(qb.q.as_ptr() as *const __m256i);
                // 0..=15 times -127..=127: a pair is at most 3810, no saturation
                let mut m = [_mm256_setzero_si256(); 4];
                for r in 0..4 {
                    m[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(u[b][r], qv), ones);
                }
                let a = _mm256_hadd_epi32(_mm256_hadd_epi32(m[0], m[1]), _mm256_hadd_epi32(m[2], m[3]));
                let i = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256::<1>(a));
                let i = if plant(11) { i } else { _mm_sub_epi32(i, _mm_set1_epi32(8 * qb.sum)) };
                let dd = _mm_mul_ps(_mm_loadu_ps(d[b].as_ptr()), _mm_set1_ps(qb.d));
                s = _mm_add_ps(s, _mm_mul_ps(dd, _mm_cvtepi32_ps(i)));
            }
            let mut four = [0f32; 4];
            _mm_storeu_ps(four.as_mut_ptr(), _mm_mul_ps(s, _mm_set1_ps(scale)));
            scores[j * np + t..][..n].copy_from_slice(&four[..n]);
        }
        t += n;
    }
    weights(&mut scores[..group * np], np, cap);
    // 2) weighted sum of V: two heads and one block per pass over the positions, the sums stay in registers
    let mut j = 0;
    while j < group {
        let jn = (group - j).min(2);
        for b in 0..nb {
            let sc = &scores[j * np..];
            let o = &mut out[j * hd + b * QB..];
            if jn == 2 {
                pv_avx2::<2>(&vc[hb + b..], bs, sc, np, o, hd);
            } else {
                pv_avx2::<1>(&vc[hb + b..], bs, sc, np, o, hd);
            }
        }
        j += jn;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn pv_avx2<const J: usize>(vc: &[Q4Blk], bs: usize, sc: &[f32], np: usize, o: &mut [f32], hd: usize) {
    use std::arch::x86_64::*;
    let eight = _mm256_set1_epi8(8);
    let mut acc = [[_mm256_setzero_ps(); 4]; J];
    for t in 0..np {
        let blk = &vc[t * bs];
        let x = _mm256_sub_epi8(unpack_avx2(blk), eight);
        let (mut lo, mut hi) = (_mm256_castsi256_si128(x), _mm256_extracti128_si256::<1>(x));
        if plant(12) {
            std::mem::swap(&mut lo, &mut hi);
        }
        let f = [
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo))),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi))),
        ];
        let d = f16_to_f32(blk.d);
        for (j, a) in acc.iter_mut().enumerate() {
            let w = _mm256_set1_ps(sc[j * np + t] * d);
            for (a, f) in a.iter_mut().zip(&f) {
                *a = _mm256_add_ps(*a, _mm256_mul_ps(w, *f)); // not fused: the contract of the module comment
            }
        }
    }
    for (j, a) in acc.iter().enumerate() {
        let row = &mut o[j * hd..][..QB];
        for (c, v) in a.iter().enumerate() {
            _mm256_storeu_ps(row.as_mut_ptr().add(c * 8), *v);
        }
    }
}

/// Deterministic data for the self-test of ARM64 and for the tests: a quantized query and random blocks.
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) fn sample(group: usize, hd: usize, pos: usize, n_kv: usize, seed: u64) -> (Vec<QBlk>, Vec<Q4Blk>, Vec<Q4Blk>) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut blocks = |n: usize, amp: f32| -> Vec<Q4Blk> {
        (0..n)
            .map(|_| {
                let sign = if next() % 2 == 0 { 1.0 } else { -1.0 };
                let mut b = Q4Blk { d: f32_to_f16(sign * amp * (1 + next() % 100) as f32 / 800.0), q: [0; QB / 2] };
                for x in b.q.iter_mut() {
                    *x = (next() >> 24) as u8;
                }
                b
            })
            .collect()
    };
    let n = (pos + 1) * n_kv * hd / QB;
    let (kc, vc) = (blocks(n, 2.0), blocks(n, 1.0));
    let q: Vec<f32> = (0..group * hd).map(|_| ((next() % 20001) as f32 / 10000.0) - 1.0).collect();
    let mut qb = vec![QBlk::ZERO; group * hd / QB];
    quantize_query(&q, &mut qb);
    (qb, kc, vc)
}

#[cfg(test)]
#[path = "kvq4_tests.rs"]
mod tests;
