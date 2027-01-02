//! Matemática vetorizada fora das multiplicações de pesos: `exp` (softmax e silu) e a atenção por
//! grupo de cabeças. AVX2/F16C escolhidos em tempo de execução; versão escalar nas demais CPUs.
//! A conta é a mesma em todos os caminhos de chamada (um token ou lote), então os resultados são
//! idênticos entre eles (os testes exigem).

use super::quant::f16_to_f32;

// ARM64: the NEON attention for the f16 KV cache (ROADMAP item 31); off ARM64 it is compiled for the tests only (emulated).
#[cfg(any(target_arch = "aarch64", test))]
#[path = "neon_attn.rs"]
mod neon_attn;

/// Diagnosis only (BURITI_DIAG_NEON_LAYERS): the layer loops of the model tell the NEON attention diagnosis which layer the next calls belong to.
#[cfg(any(target_arch = "aarch64", test))]
pub(crate) fn set_attn_layer(l: usize) {
    neon_attn::set_layer(l);
}
#[cfg(not(any(target_arch = "aarch64", test)))]
pub(crate) fn set_attn_layer(_l: usize) {}
// ARM64: the NEON attention for the 8-bit (q8_0) KV cache (ROADMAP item 16); built on neon_attn; same cfg.
#[cfg(any(target_arch = "aarch64", test))]
#[path = "neon_attn_q8.rs"]
mod neon_attn_q8;

// x86-64: the inner loops of the attention with 512-bit registers (round a68); the choice is made in `x512.rs`.
#[cfg(target_arch = "x86_64")]
#[path = "vmath_avx512.rs"]
mod attn512;

/// The self-test of the 512-bit attention against the AVX2 one (asked once per process by `x512.rs`).
#[cfg(target_arch = "x86_64")]
pub(super) fn selftest512(v: super::x512::Wide) -> bool {
    attn512::selftest(v)
}

/// The attention lines of the ignored test `bench_kernels_avx512`.
#[cfg(all(test, target_arch = "x86_64"))]
pub(super) fn bench512() {
    attn512::tests::bench()
}

/// The 512-bit loops of this process, if any. A planted defect of the block kernel (tests) lives in the AVX2 copy.
#[cfg(target_arch = "x86_64")]
#[inline]
fn wide() -> Option<super::x512::Wide> {
    let w = super::x512::level()?;
    (a30_plant() == 0).then_some(w)
}

/// Maior `head_dim` suportado pela atenção agrupada (buffers na pilha).
pub const MAX_HEAD_DIM: usize = 512;

#[cfg(target_arch = "x86_64")]
pub(super) fn has_avx2() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        (!crate::native::force_generic() && std::is_x86_feature_detected!("avx2")) && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")
    })
}

// ------------------------------------------------------------------------------ exp

/// exp(x) em AVX2: x = n·ln2 + r, polinômio de grau 7 em r (|r| ≤ 0.35, erro relativo ~2e-7) e
/// escala por 2^n pelo expoente. Satura em [-87, 88] (sem infinito nem NaN).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn exp256(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0)), _mm256_set1_ps(88.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(x, _mm256_set1_ps(std::f32::consts::LOG2_E)));
    // r = x - n·ln2, com ln2 dividido em duas partes para não perder precisão
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693_359_375), x);
    let r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.121_944_4e-4), r);
    let mut p = _mm256_set1_ps(1.0 / 5040.0);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 720.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 120.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 24.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0 / 6.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    _mm256_mul_ps(p, _mm256_castsi256_ps(e))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn hmax(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_max_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

/// Softmax in-place (numericamente estável).
#[allow(dead_code)] // o caminho de produção usa `softmax_avx2` dentro da atenção; esta serve de API e de teste
pub fn softmax(v: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: só chamamos depois de confirmar AVX2, FMA e F16C.
            return unsafe { softmax_avx2(v) };
        }
    }
    softmax_scalar(v)
}

fn softmax_scalar(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    let inv = 1.0 / sum;
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn softmax_avx2(v: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = v.len();
    if n == 0 {
        return;
    }
    let mut mv = _mm256_set1_ps(f32::NEG_INFINITY);
    let mut i = 0;
    while i + 8 <= n {
        mv = _mm256_max_ps(mv, _mm256_loadu_ps(v.as_ptr().add(i)));
        i += 8;
    }
    let mut max = hmax(mv);
    for &x in &v[i..] {
        max = max.max(x);
    }
    let maxv = _mm256_set1_ps(max);
    let mut sv = _mm256_setzero_ps();
    i = 0;
    while i + 8 <= n {
        let e = exp256(_mm256_sub_ps(_mm256_loadu_ps(v.as_ptr().add(i)), maxv));
        _mm256_storeu_ps(v.as_mut_ptr().add(i), e);
        sv = _mm256_add_ps(sv, e);
        i += 8;
    }
    let mut sum = hsum(sv);
    if i < n {
        // resto (< 8): passa por um vetor completo para usar o mesmo exp
        let mut tmp = [max; 8];
        tmp[..n - i].copy_from_slice(&v[i..]);
        let mut out = [0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), exp256(_mm256_sub_ps(_mm256_loadu_ps(tmp.as_ptr()), maxv)));
        for k in 0..n - i {
            v[i + k] = out[k];
            sum += out[k];
        }
    }
    let inv = _mm256_set1_ps(1.0 / sum);
    i = 0;
    while i + 8 <= n {
        _mm256_storeu_ps(v.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_loadu_ps(v.as_ptr().add(i)), inv));
        i += 8;
    }
    let invs = 1.0 / sum;
    for x in &mut v[i..] {
        *x *= invs;
    }
}

/// g[i] = silu(g[i]) · u[i], com silu(g) = g / (1 + exp(-g)).
pub fn silu_mul(g: &mut [f32], u: &[f32]) {
    debug_assert_eq!(g.len(), u.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: só chamamos depois de confirmar AVX2, FMA e F16C.
            return unsafe { silu_mul_avx2(g, u) };
        }
    }
    for (g, u) in g.iter_mut().zip(u) {
        *g = (*g / (1.0 + (-*g).exp())) * u;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn silu_mul_avx2(g: &mut [f32], u: &[f32]) {
    use std::arch::x86_64::*;
    let n = g.len().min(u.len());
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(g.as_ptr().add(i));
        let s = _mm256_div_ps(x, _mm256_add_ps(one, exp256(_mm256_sub_ps(zero, x))));
        _mm256_storeu_ps(g.as_mut_ptr().add(i), _mm256_mul_ps(s, _mm256_loadu_ps(u.as_ptr().add(i))));
        i += 8;
    }
    if i < n {
        let mut tg = [0f32; 8];
        let mut tu = [0f32; 8];
        tg[..n - i].copy_from_slice(&g[i..n]);
        tu[..n - i].copy_from_slice(&u[i..n]);
        let x = _mm256_loadu_ps(tg.as_ptr());
        let s = _mm256_div_ps(x, _mm256_add_ps(one, exp256(_mm256_sub_ps(zero, x))));
        let mut out = [0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), _mm256_mul_ps(s, _mm256_loadu_ps(tu.as_ptr())));
        g[i..n].copy_from_slice(&out[..n - i]);
    }
}

/// g[i] = gelu(g[i]) · u[i] (GeGLU do Gemma), com o GELU de tangente hiperbólica
/// `0.5·x·(1 + tanh(√(2/π)·(x + 0.044715·x³)))`, que é igual a `x / (1 + exp(-2·√(2/π)·(x + 0.044715·x³)))`.
pub fn gelu_mul(g: &mut [f32], u: &[f32]) {
    debug_assert_eq!(g.len(), u.len());
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: só chamamos depois de confirmar AVX2, FMA e F16C.
            return unsafe { gelu_mul_avx2(g, u) };
        }
    }
    for (g, u) in g.iter_mut().zip(u) {
        *g = gelu_scalar(*g) * u;
    }
}

fn gelu_scalar(x: f32) -> f32 {
    const C: f32 = 0.797_884_56; // √(2/π)
    x / (1.0 + (-2.0 * C * (x + 0.044_715 * x * x * x)).exp())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gelu_mul_avx2(g: &mut [f32], u: &[f32]) {
    use std::arch::x86_64::*;
    let n = g.len().min(u.len());
    let one = _mm256_set1_ps(1.0);
    let k = _mm256_set1_ps(-2.0 * 0.797_884_56);
    let c3 = _mm256_set1_ps(0.044_715);
    let gelu = |x: __m256| -> __m256 {
        // y = -2·√(2/π)·(x + 0.044715·x³)
        let y = _mm256_mul_ps(k, _mm256_fmadd_ps(c3, _mm256_mul_ps(x, _mm256_mul_ps(x, x)), x));
        _mm256_div_ps(x, _mm256_add_ps(one, exp256(y)))
    };
    let mut i = 0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(g.as_ptr().add(i));
        _mm256_storeu_ps(g.as_mut_ptr().add(i), _mm256_mul_ps(gelu(x), _mm256_loadu_ps(u.as_ptr().add(i))));
        i += 8;
    }
    if i < n {
        let (mut tg, mut tu) = ([0f32; 8], [0f32; 8]);
        tg[..n - i].copy_from_slice(&g[i..n]);
        tu[..n - i].copy_from_slice(&u[i..n]);
        let mut out = [0f32; 8];
        _mm256_storeu_ps(out.as_mut_ptr(), _mm256_mul_ps(gelu(_mm256_loadu_ps(tg.as_ptr())), _mm256_loadu_ps(tu.as_ptr())));
        g[i..n].copy_from_slice(&out[..n - i]);
    }
}

// -------------------------------------------------------------------------- atenção

/// a75: rows ahead that the decode attention asks the processor to fetch (f16 cache: the x86-64 AVX2 route and the NEON kernel of
/// `neon_attn.rs`; the block route of the prefill uses it as on/off, see `block_hint_rows`). One generated token reads
/// the K and V slices of ONE KV head from every position of every layer: slices that sit `kv_dim` u16 apart (2 KB for Qwen3 0.6B), a
/// stride at the limit of the hardware prefetcher, which also stops at every 4 KB page. A prefetch never changes a value, so the bits of
/// the result are the same with any distance. `BURITI_ATTN_PREFETCH=<n>` (environment only, read once per process; diagnostic):
/// 0 = off, at most 64; the default is `ATTN_PREFETCH_DEFAULT`.
#[allow(dead_code)] // used by the x86-64 route and the benches only
pub(crate) const ATTN_PREFETCH_DEFAULT: usize = 8;

/// The distance for a value of the variable (`None` = not set). Pure, so the tests can call it.
#[allow(dead_code)] // used by the x86-64 route and the benches only
pub(crate) fn attn_prefetch_from(v: Option<&str>) -> usize {
    match v.map(str::trim) {
        None | Some("") => ATTN_PREFETCH_DEFAULT,
        Some(t) => t.parse::<usize>().map_or(ATTN_PREFETCH_DEFAULT, |n| n.min(64)),
    }
}

#[allow(dead_code)] // used by the x86-64 route and the benches only
#[inline]
pub(crate) fn attn_prefetch() -> usize {
    static D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *D.get_or_init(|| attn_prefetch_from(std::env::var("BURITI_ATTN_PREFETCH").ok().as_deref()))
}

/// Asks for the cache lines that hold `bytes` bytes from `p` on. Only a hint: the address may lie past the end of the cache.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn prefetch_span(p: *const u16, bytes: usize) {
    use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
    let p = p as *const i8;
    let mut o = 0;
    while o < bytes {
        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(o));
        o += 64;
    }
    // a slice that does not start on a line boundary ends on one more line
    _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(bytes.saturating_sub(1)));
}

// a75, second step: the same hint in the BLOCK route (`attend_block_avx2`: the prefill, and every call of a processor with the 512-bit
// loops) and in the NEON kernel (`neon_attn.rs`). In the block route the hint is one TILE ahead, not `BURITI_ATTN_PREFETCH` rows: a tile
// is converted in a tight loop (the rows of the next 8 positions would arrive too late) and then scored for every token of the block,
// so the rows of the next tile are asked for while this one is converted and they travel while it is scored. The variable only turns
// the hint on (any value but 0) or off (0) there.
#[cfg(all(test, target_arch = "x86_64"))]
thread_local! {
    /// Tests: the distance for the block route on this thread (`None` = `attn_prefetch()`, the environment).
    pub(crate) static BLOCK_PF_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Tests: rows that the block route asked for on this thread (one `prefetch_span` each), K and V together.
    pub(crate) static BLOCK_HINTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Planted bugs of the hint of the block route (`BURITI_PLANT_A75_PFHINT=<n>`, test builds, read once): 1 the hint is issued even with
/// distance 0, 2 no hint at all. (3 and 4 are the same two in `neon_attn.rs`.)
#[cfg(all(test, target_arch = "x86_64"))]
fn a75_hint_plant() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A75_PFHINT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

/// Rows ahead that the block route hints while it converts a tile of `tile` rows: `tile` (the next tile) or 0 (no hint).
#[cfg(target_arch = "x86_64")]
#[inline]
fn block_hint_rows(tile: usize) -> usize {
    #[cfg(test)]
    {
        if a75_hint_plant() == 1 {
            return tile; // planted 1: the hint is issued even with distance 0
        }
        if a75_hint_plant() == 2 {
            return 0; // planted 2: no hint at all
        }
    }
    #[cfg(test)]
    let d = BLOCK_PF_TEST.with(|c| c.get()).unwrap_or_else(attn_prefetch);
    #[cfg(not(test))]
    let d = attn_prefetch();
    if d != 0 {
        tile
    } else {
        0
    }
}

/// `convert_tile` (the 256-bit or the 512-bit one) with the hint: with `ahead != 0` the rows are converted four at a time and, before
/// each four, the same head of the rows `ahead` positions further is asked for (one `prefetch_span` per row: one hint per cache line of
/// the slice, as in the decode). The conversion of a row does not depend on the other rows, so the values are the same in any split;
/// `ahead == 0` is the one call of before. The hinted rows may lie past the end of the cache (an address only, never read).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn convert_tile_hinted(wide: Option<super::x512::Wide>, src: &[u16], first: usize, n: usize, kv_dim: usize, base: usize, hd: usize, dst: *mut f32, ahead: usize) {
    if ahead == 0 {
        match wide {
            Some(w) => attn512::convert_tile(w, src, first, n, kv_dim, base, hd, dst),
            None => convert_tile(src, first, n, kv_dim, base, hd, dst),
        }
        return;
    }
    // once per tile, not per row: the benches run in test builds too
    #[cfg(test)]
    BLOCK_HINTS.with(|c| c.set(c.get() + n));
    let mut r = 0;
    while r < n {
        let m = (n - r).min(4);
        for i in 0..m {
            prefetch_span(src.as_ptr().wrapping_add((first + r + i + ahead) * kv_dim + base), hd * 2);
        }
        match wide {
            Some(w) => attn512::convert_tile(w, src, first + r, m, kv_dim, base, hd, dst.add(r * hd)),
            None => convert_tile(src, first + r, m, kv_dim, base, hd, dst.add(r * hd)),
        }
        r += m;
    }
}

/// Atenção de UM token para o grupo de `group` cabeças de consulta que compartilham a cabeça de KV
/// `g` (GQA). `q`: group·hd (as cabeças do grupo são contíguas); `kc`/`vc`: cache em f16 desta
/// camada (posição t, cabeça g em `t·kv_dim + g·hd`); `pos`: posição do token (enxerga 0..=pos);
/// `scores`: espaço de trabalho de pelo menos group·(pos+1); `out`: group·hd.
/// Cada K e cada V é lido e convertido para f32 UMA vez para todo o grupo.
#[allow(clippy::too_many_arguments)]
pub fn attend_group(
    q: &[f32],
    kc: &[u16],
    vc: &[u16],
    pos: usize,
    g: usize,
    group: usize,
    hd: usize,
    kv_dim: usize,
    scale: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    attend_group_capped(q, kc, vc, pos, g, group, hd, kv_dim, scale, 0.0, scores, out)
}

/// `attend_group` with Gemma 2's attention soft capping: each score becomes `cap · tanh(score / cap)` after the scale and
/// before the softmax (llama.cpp's flash-attention `logit_softcap`). `cap == 0` = no capping.
#[allow(clippy::too_many_arguments)]
pub fn attend_group_capped(
    q: &[f32],
    kc: &[u16],
    vc: &[u16],
    pos: usize,
    g: usize,
    group: usize,
    hd: usize,
    kv_dim: usize,
    scale: f32,
    cap: f32,
    scores: &mut [f32],
    out: &mut [f32],
) {
    assert!(hd <= MAX_HEAD_DIM && hd % 2 == 0);
    assert!(q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * (pos + 1));
    assert!(kc.len() >= pos * kv_dim + (g + 1) * hd && vc.len() >= pos * kv_dim + (g + 1) * hd);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() && hd != 0 && hd % 8 == 0 {
            if let Some(w) = wide() {
                // One token is a block of one token: the same bits as the function below (test `attn_block_equals_the_per_token_kernel_bit_for_bit`).
                // SAFETY: `wide` answers only on a processor with AVX2 and AVX-512; the bounds were checked above.
                return unsafe { attend_block_avx2(q, group * hd, &mut [&mut *out], &[(0, pos)], kc, vc, g, group, hd, kv_dim, scale, cap, pos + 1, scores, Some(w)) };
            }
            // a77 (`BURITI_ATTN_DECODE_TILED=1`, diagnosis, off by default until measured): the same block of one token with the
            // 256-bit loops. `attend_group_avx2` below reads and converts every V row again for each pass of its weighted sum; the
            // tiled kernel converts each K and V tile once. Same bits (tests `attn_block_equals_the_per_token_kernel_bit_for_bit` and
            // `a77_dec_tiled_one_token_attention_equals_the_old_kernel`). Like `wide()`, not with a planted defect of the block kernel.
            if super::a77_dec::switches().attn_tiled && a30_plant() == 0 {
                #[cfg(test)]
                super::a77_dec::TILED_CALLS.with(|c| c.set(c.get() + 1));
                // SAFETY: AVX2, FMA and F16C were confirmed, `hd` is a non-zero multiple of 8 within `MAX_HEAD_DIM`, the bounds were checked above.
                return unsafe { attend_block_avx2(q, group * hd, &mut [&mut *out], &[(0, pos)], kc, vc, g, group, hd, kv_dim, scale, cap, pos + 1, scores, None) };
            }
        }
        if has_avx2() && hd % 8 == 0 {
            // SAFETY: só chamamos depois de confirmar AVX2, FMA e F16C; os limites foram conferidos acima.
            return unsafe { attend_group_avx2(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if hd % 8 == 0 && neon_attn::enabled() {
            // SAFETY: NEON is part of ARMv8 (aarch64); the bounds were checked above and `enabled` ran the self-test.
            // On macOS the first calls of every shape also run the scalar code and are compared (a difference turns the NEON attention off for the
            // process); `BURITI_DIAG_NEON_ATTN=1` compares every call; elsewhere this is the kernel alone.
            unsafe { neon_attn::attend_guarded(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out) };
            return;
        }
    }
    attend_group_scalar(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out)
}

/// Soft capping of a run of attention scores (the same scalar code on every path, so batch and single token agree bit for bit).
pub(super) fn soft_cap(scores: &mut [f32], cap: f32) {
    if cap != 0.0 {
        let inv = 1.0 / cap;
        scores.iter_mut().for_each(|s| *s = cap * (*s * inv).tanh());
    }
}

#[allow(clippy::too_many_arguments)]
fn attend_group_scalar(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    let np = pos + 1;
    let mut buf = [0f32; MAX_HEAD_DIM];
    for t in 0..np {
        for (b, &k) in buf[..hd].iter_mut().zip(&kc[t * kv_dim + g * hd..t * kv_dim + (g + 1) * hd]) {
            *b = f16_to_f32(k);
        }
        for j in 0..group {
            let mut s = 0.0;
            for (a, b) in q[j * hd..(j + 1) * hd].iter().zip(&buf[..hd]) {
                s += a * b;
            }
            scores[j * np + t] = s * scale;
        }
    }
    soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        softmax_scalar(&mut scores[j * np..(j + 1) * np]);
    }
    out[..group * hd].fill(0.0);
    for t in 0..np {
        for (b, &v) in buf[..hd].iter_mut().zip(&vc[t * kv_dim + g * hd..t * kv_dim + (g + 1) * hd]) {
            *b = f16_to_f32(v);
        }
        for j in 0..group {
            let p = scores[j * np + t];
            for (o, b) in out[j * hd..(j + 1) * hd].iter_mut().zip(&buf[..hd]) {
                *o += p * b;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_group_avx2(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let np = pos + 1;
    let mut buf = [0f32; MAX_HEAD_DIM];
    let load = |src: *const u16, dst: &mut [f32; MAX_HEAD_DIM]| {
        let mut c = 0;
        while c < hd {
            _mm256_storeu_ps(dst.as_mut_ptr().add(c), _mm256_cvtph_ps(_mm_loadu_si128(src.add(c) as *const __m128i)));
            c += 8;
        }
    };
    // 1) scores. Four positions at a time (D212): the four K rows are converted once for the whole group, every query vector is loaded
    // once per four positions, and the four horizontal sums are done together. Every score keeps EXACTLY the arithmetic of the
    // one-position loop below (the same two accumulators, the same add of the two halves, the same order of the horizontal sum),
    // so the result is bit-identical to it (test `attention_blocked_equals_reference_bit_for_bit`).
    let mut t = 0;
    if np >= 4 {
        let mut buf4 = [0f32; 4 * MAX_HEAD_DIM];
        let pf = attn_prefetch();
        while t + 4 <= np {
            if pf != 0 {
                // a75: the K slices of the four positions `pf` rows ahead (a hint only: no value depends on it)
                for r in 0..4 {
                    prefetch_span(kc.as_ptr().wrapping_add((t + pf + r) * kv_dim + g * hd), hd * 2);
                }
            }
            for r in 0..4 {
                let src = kc.as_ptr().add((t + r) * kv_dim + g * hd);
                let mut c = 0;
                while c < hd {
                    _mm256_storeu_ps(buf4.as_mut_ptr().add(r * MAX_HEAD_DIM + c), _mm256_cvtph_ps(_mm_loadu_si128(src.add(c) as *const __m128i)));
                    c += 8;
                }
            }
            for j in 0..group {
                let qj = q.as_ptr().add(j * hd);
                let mut a0 = [_mm256_setzero_ps(); 4];
                let mut a1 = [_mm256_setzero_ps(); 4];
                let mut c = 0;
                while c + 16 <= hd {
                    let q0 = _mm256_loadu_ps(qj.add(c));
                    let q1 = _mm256_loadu_ps(qj.add(c + 8));
                    for r in 0..4 {
                        let b = buf4.as_ptr().add(r * MAX_HEAD_DIM + c);
                        a0[r] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(b), a0[r]);
                        a1[r] = _mm256_fmadd_ps(q1, _mm256_loadu_ps(b.add(8)), a1[r]);
                    }
                    c += 16;
                }
                if c < hd {
                    let q0 = _mm256_loadu_ps(qj.add(c));
                    for r in 0..4 {
                        a0[r] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(buf4.as_ptr().add(r * MAX_HEAD_DIM + c)), a0[r]);
                    }
                }
                // the same reduction as `hsum`, for four vectors: (lane a + lane c) + (lane b + lane d) of low half + high half
                let mut m = [_mm_setzero_ps(); 4];
                for r in 0..4 {
                    let v = _mm256_add_ps(a0[r], a1[r]);
                    m[r] = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                }
                let t01 = _mm_add_ps(_mm_unpacklo_ps(m[0], m[1]), _mm_unpackhi_ps(m[0], m[1])); // [x0, x1, y0, y1]
                let t23 = _mm_add_ps(_mm_unpacklo_ps(m[2], m[3]), _mm_unpackhi_ps(m[2], m[3]));
                let r01 = _mm_add_ps(t01, _mm_movehl_ps(t01, t01)); // [x0 + y0, x1 + y1, ..]
                let r23 = _mm_add_ps(t23, _mm_movehl_ps(t23, t23));
                let res = _mm_mul_ps(_mm_movelh_ps(r01, r23), _mm_set1_ps(scale));
                _mm_storeu_ps(scores.as_mut_ptr().add(j * np + t), res);
            }
            t += 4;
        }
    }
    while t < np {
        load(kc.as_ptr().add(t * kv_dim + g * hd), &mut buf);
        for j in 0..group {
            let qj = q.as_ptr().add(j * hd);
            let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut c = 0;
            while c + 16 <= hd {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c + 8)), _mm256_loadu_ps(buf.as_ptr().add(c + 8)), a1);
                c += 16;
            }
            if c < hd {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
            }
            *scores.get_unchecked_mut(j * np + t) = hsum(_mm256_add_ps(a0, a1)) * scale;
        }
        t += 1;
    }
    // 2) soft capping (Gemma 2) e softmax de cada cabeça
    soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        softmax_avx2(&mut scores[j * np..(j + 1) * np]);
    }
    // 3) weighted sum of the V rows (D212). The accumulators stay in registers over all positions instead of being loaded and stored
    // for every position: each output element still starts at 0 and receives `fma(p_t, v_t, acc)` for t = 0, 1, 2, ... in the same
    // order as before, so the result is bit-identical. Two heads and up to 32 dimensions per pass.
    let mut j0 = 0;
    while j0 < group {
        let jn = (group - j0).min(2);
        let mut c = 0;
        while c < hd {
            let w = ((hd - c) / 8).min(4);
            let base = g * hd + c;
            let sc = scores.as_ptr().add(j0 * np);
            let o = out.as_mut_ptr().add(j0 * hd + c);
            match (jn, w) {
                (2, 4) => pv_pass::<2, 4>(vc, base, kv_dim, sc, np, o, hd),
                (2, 3) => pv_pass::<2, 3>(vc, base, kv_dim, sc, np, o, hd),
                (2, 2) => pv_pass::<2, 2>(vc, base, kv_dim, sc, np, o, hd),
                (2, _) => pv_pass::<2, 1>(vc, base, kv_dim, sc, np, o, hd),
                (_, 4) => pv_pass::<1, 4>(vc, base, kv_dim, sc, np, o, hd),
                (_, 3) => pv_pass::<1, 3>(vc, base, kv_dim, sc, np, o, hd),
                (_, 2) => pv_pass::<1, 2>(vc, base, kv_dim, sc, np, o, hd),
                _ => pv_pass::<1, 1>(vc, base, kv_dim, sc, np, o, hd),
            }
            c += w * 8;
        }
        j0 += jn;
    }
}

/// One pass of the weighted sum of V: `J` heads times `W * 8` dimensions starting at element `base` of every position's row,
/// accumulated in registers over all `np` positions. `sc` = the softmax weights of the first head (head stride `np`), `o` = its
/// output (head stride `hd`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_pass<const J: usize, const W: usize>(vc: &[u16], base: usize, kv_dim: usize, sc: *const f32, np: usize, o: *mut f32, hd: usize) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); W]; J];
    let pf = attn_prefetch();
    for t in 0..np {
        let vp = vc.as_ptr().add(t * kv_dim + base);
        if pf != 0 {
            // a75: the same columns of the row `pf` positions ahead (a hint only)
            prefetch_span(vp.wrapping_add(pf * kv_dim), W * 16);
        }
        let mut v = [_mm256_setzero_ps(); W];
        for w in 0..W {
            v[w] = _mm256_cvtph_ps(_mm_loadu_si128(vp.add(w * 8) as *const __m128i));
        }
        for j in 0..J {
            let p = _mm256_set1_ps(*sc.add(j * np + t));
            for w in 0..W {
                acc[j][w] = _mm256_fmadd_ps(p, v[w], acc[j][w]);
            }
        }
    }
    for j in 0..J {
        for w in 0..W {
            _mm256_storeu_ps(o.add(j * hd + w * 8), acc[j][w]);
        }
    }
}

// ------------------------------------------------------------------ attention over a block of query tokens (P21)
//
// The prefill used to call `attend_group_capped` once per (token, KV head), converting every K and V row from f16 again for every
// query token. `attend_block` serves several query tokens of one KV head in one call: the position range is walked in tiles, each
// K (then V) tile is converted to f32 ONCE and every token of the block reads it. The bits do not change (test
// `attn_block_equals_the_per_token_kernel_bit_for_bit`):
//   * a score is the dot product of one query and one K row with its own two accumulators and its own reduction; the order in which
//     different scores are computed does not enter any of them;
//   * the softmax runs over the same slice of the same length per (token, query head);
//   * an element of the weighted sum of V still starts at +0.0 and receives `fma(p_t, v_t, acc)` for t ascending; between two tiles
//     the accumulator is only stored to `out` and loaded back (exact in f32).
// Diagnostic switch (A/B in one binary): `BURITI_ATTN_BLOCK=<n>`, environment only, read once per process; query tokens per block,
// 1 or 0 = the old one-call-per-token route, at most 32. Only the x86-64 AVX2 route blocks; ARM64 and the generic route are as before.

/// Default number of query tokens per block. Measured on an i7-7500U (D524), attention time of the prefill, block 1 against 16: Qwen3 0.6B 1024 tokens
/// 7.0 and 5.3 s against 4.0 and 3.2 s, Llama 3.2 1B 2048 tokens 8.4 and 8.1 s against 6.4 s; at 256 tokens the two are equal. The value before
/// D524 was 4, never measured on a real model, and it was slower than block 1 in short prompts.
pub const ATTN_BLOCK: usize = 16;
/// With few KV heads the block gets small (see below), and a small block only pays when the conversation no longer fits in the cache of the CPU.
const SMALL_BLOCK: usize = 8;
const SMALL_BLOCK_FROM: usize = 1024;
/// Largest block the environment switch accepts.
pub const ATTN_BLOCK_MAX: usize = 32;

#[cfg(test)]
thread_local! {
    /// Tests: block size for `forward_batch` calls made on this thread (`None` = the environment, else the default).
    pub(crate) static ATTN_BLOCK_TEST: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
    /// Tests: layers of this thread's `forward_batch` calls that took the block route.
    pub(crate) static ATTN_BLOCK_LAYERS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Planted bugs of the block kernel (`BURITI_PLANT_A30_ATTNBLOCK=<n>`, test builds): 1 the V sum restarts at every tile, 2 the
/// scores of a later tile are written at the start of the row, 3 the last visible position gets no score, 4 every token of a block
/// uses the first token's query, 5 no soft capping, 6 the V sum is not fused, 7 (in `model.rs`) the sliding window is ignored.
#[cfg(test)]
pub(crate) fn a30_plant() -> u32 {
    std::env::var("BURITI_PLANT_A30_ATTNBLOCK").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a30_plant() -> u32 {
    0
}

/// Does `attend_block` have its own kernel here? (Otherwise the caller keeps the one-task-per-token route.)
pub fn block_supported(hd: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        has_avx2() && hd != 0 && hd % 8 == 0 && hd <= MAX_HEAD_DIM
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = hd;
        false
    }
}

/// Query tokens per block for a layer with `rows` query tokens and `n_kv` KV heads on a pool of `threads` threads; below 2 = the
/// one-token route. The default shrinks the block for short batches so that there are still about two tasks per thread. `past` = positions of the cache
/// that the last token sees.
pub fn attn_block_tokens(rows: usize, n_kv: usize, threads: usize, past: usize) -> usize {
    #[cfg(test)]
    {
        if let Some(b) = ATTN_BLOCK_TEST.with(|c| c.get()) {
            return b.clamp(1, ATTN_BLOCK_MAX);
        }
    }
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(b) = *ENV.get_or_init(|| std::env::var("BURITI_ATTN_BLOCK").ok().and_then(|v| v.trim().parse().ok())) {
        return b.clamp(1, ATTN_BLOCK_MAX);
    }
    let b = ATTN_BLOCK.min(rows * n_kv / (2 * threads.max(1))).max(1);
    if b < SMALL_BLOCK && past < SMALL_BLOCK_FROM {
        1
    } else {
        b
    }
}

/// `attend_group_capped` for several query tokens that share the KV head `g`. Token `i` has its `group·hd` query values at
/// `q[i·q_stride..]`, sees the cache positions `spans[i].0 ..= spans[i].1` (absolute in `kc`/`vc`) and writes its `group·hd`
/// values to `out[i]`. `scores` is scratch space (grown as needed). Every output equals, bit for bit, the call
/// `attend_group_capped(q_i, &kc[lo·kv_dim..], &vc[lo·kv_dim..], hi − lo, ...)`.
#[allow(clippy::too_many_arguments)]
pub fn attend_block(q: &[f32], q_stride: usize, out: &mut [&mut [f32]], spans: &[(usize, usize)], kc: &[u16], vc: &[u16], g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut Vec<f32>) {
    let nt = spans.len();
    assert!(hd <= MAX_HEAD_DIM && hd % 2 == 0);
    assert_eq!(out.len(), nt);
    if nt == 0 {
        return;
    }
    assert!(q.len() >= (nt - 1) * q_stride + group * hd);
    assert!(out.iter().all(|o| o.len() >= group * hd));
    assert!(spans.iter().all(|&(lo, hi)| lo <= hi));
    let hi_max = spans.iter().map(|s| s.1).max().unwrap_or(0);
    assert!(kc.len() >= hi_max * kv_dim + (g + 1) * hd && vc.len() >= hi_max * kv_dim + (g + 1) * hd);
    // every token gets `group * stride` scores; its own heads are `hi - lo + 1` apart, as in the one-token kernel
    let stride = spans.iter().map(|&(lo, hi)| hi - lo + 1).max().unwrap_or(1);
    let need = nt * group * stride;
    if scores.len() < need {
        scores.resize(need, 0.0);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if block_supported(hd) {
            // SAFETY: AVX2, FMA and F16C were confirmed, `hd` is a multiple of 8, the bounds were checked above.
            return unsafe { attend_block_avx2(q, q_stride, out, spans, kc, vc, g, group, hd, kv_dim, scale, cap, stride, scores, wide()) };
        }
    }
    for (i, (o, &(lo, hi))) in out.iter_mut().zip(spans).enumerate() {
        let qi = &q[i * q_stride..i * q_stride + group * hd];
        attend_group_capped(qi, &kc[lo * kv_dim..], &vc[lo * kv_dim..], hi - lo, g, group, hd, kv_dim, scale, cap, &mut scores[..group * (hi - lo + 1)], o);
    }
}

/// Values of one converted tile (16 KB, inside the first-level cache).
#[cfg(target_arch = "x86_64")]
const ATTN_TILE_F32: usize = 4096;

/// Converts the head (`base`, `hd` values) of the positions `first .. first + n` into `n` contiguous f32 rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn convert_tile(src: &[u16], first: usize, n: usize, kv_dim: usize, base: usize, hd: usize, dst: *mut f32) {
    use std::arch::x86_64::*;
    for r in 0..n {
        let s = src.as_ptr().add((first + r) * kv_dim + base);
        let mut c = 0;
        while c < hd {
            _mm256_storeu_ps(dst.add(r * hd + c), _mm256_cvtph_ps(_mm_loadu_si128(s.add(c) as *const __m128i)));
            c += 8;
        }
    }
}

/// The scores of one query against `n` converted K rows (`hd` apart): the arithmetic of `attend_group_avx2`, score by score.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn score_tile(qj: *const f32, k: *const f32, hd: usize, n: usize, scale: f32, dst: *mut f32) {
    use std::arch::x86_64::*;
    let mut t = 0;
    while t + 4 <= n {
        let mut a0 = [_mm256_setzero_ps(); 4];
        let mut a1 = [_mm256_setzero_ps(); 4];
        let mut c = 0;
        while c + 16 <= hd {
            let q0 = _mm256_loadu_ps(qj.add(c));
            let q1 = _mm256_loadu_ps(qj.add(c + 8));
            for r in 0..4 {
                let b = k.add((t + r) * hd + c);
                a0[r] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(b), a0[r]);
                a1[r] = _mm256_fmadd_ps(q1, _mm256_loadu_ps(b.add(8)), a1[r]);
            }
            c += 16;
        }
        if c < hd {
            let q0 = _mm256_loadu_ps(qj.add(c));
            for r in 0..4 {
                a0[r] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(k.add((t + r) * hd + c)), a0[r]);
            }
        }
        // the same reduction as `hsum`, for four vectors
        let mut m = [_mm_setzero_ps(); 4];
        for r in 0..4 {
            let v = _mm256_add_ps(a0[r], a1[r]);
            m[r] = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        }
        let t01 = _mm_add_ps(_mm_unpacklo_ps(m[0], m[1]), _mm_unpackhi_ps(m[0], m[1]));
        let t23 = _mm_add_ps(_mm_unpacklo_ps(m[2], m[3]), _mm_unpackhi_ps(m[2], m[3]));
        let r01 = _mm_add_ps(t01, _mm_movehl_ps(t01, t01));
        let r23 = _mm_add_ps(t23, _mm_movehl_ps(t23, t23));
        _mm_storeu_ps(dst.add(t), _mm_mul_ps(_mm_movelh_ps(r01, r23), _mm_set1_ps(scale)));
        t += 4;
    }
    while t < n {
        let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        let mut c = 0;
        while c + 16 <= hd {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(k.add(t * hd + c)), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c + 8)), _mm256_loadu_ps(k.add(t * hd + c + 8)), a1);
            c += 16;
        }
        if c < hd {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(k.add(t * hd + c)), a0);
        }
        *dst.add(t) = hsum(_mm256_add_ps(a0, a1)) * scale;
        t += 1;
    }
}

/// Like `pv_pass`, over one converted V tile of `n` rows (`hd` apart), CONTINUING the sums already in `o`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pv_tile<const J: usize, const W: usize>(v_rows: *const f32, n: usize, sc: *const f32, np: usize, o: *mut f32, hd: usize, planted: u32) {
    use std::arch::x86_64::*;
    let mut acc = [[_mm256_setzero_ps(); W]; J];
    if planted != 1 {
        for j in 0..J {
            for w in 0..W {
                acc[j][w] = _mm256_loadu_ps(o.add(j * hd + w * 8));
            }
        }
    }
    for t in 0..n {
        let mut v = [_mm256_setzero_ps(); W];
        for w in 0..W {
            v[w] = _mm256_loadu_ps(v_rows.add(t * hd + w * 8));
        }
        for j in 0..J {
            let p = _mm256_set1_ps(*sc.add(j * np + t));
            for w in 0..W {
                acc[j][w] = if planted == 6 { _mm256_add_ps(_mm256_mul_ps(p, v[w]), acc[j][w]) } else { _mm256_fmadd_ps(p, v[w], acc[j][w]) };
            }
        }
    }
    for j in 0..J {
        for w in 0..W {
            _mm256_storeu_ps(o.add(j * hd + w * 8), acc[j][w]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_block_avx2(q: &[f32], q_stride: usize, out: &mut [&mut [f32]], spans: &[(usize, usize)], kc: &[u16], vc: &[u16], g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, stride: usize, scores: &mut [f32], wide: Option<super::x512::Wide>) {
    let planted = a30_plant();
    let lo_min = spans.iter().map(|s| s.0).min().unwrap_or(0);
    let hi_max = spans.iter().map(|s| s.1).max().unwrap_or(0);
    // positions per tile: a multiple of 4, at least 8 (`hd <= 512`)
    let tile = (ATTN_TILE_F32 / hd) & !3;
    let mut buf = [0f32; ATTN_TILE_F32];
    // a75: rows ahead of the hint (the next tile), 0 = none; only while there IS a next tile
    let pf = block_hint_rows(tile);
    // 1) scores
    let mut t0 = lo_min;
    while t0 <= hi_max {
        let t1 = (t0 + tile).min(hi_max + 1);
        convert_tile_hinted(wide, kc, t0, t1 - t0, kv_dim, g * hd, hd, buf.as_mut_ptr(), if t1 <= hi_max { pf } else { 0 });
        for (i, &(lo, hi)) in spans.iter().enumerate() {
            let a = lo.max(t0);
            let b = if planted == 3 { hi.min(t1) } else { (hi + 1).min(t1) };
            if a >= b {
                continue;
            }
            let np = hi - lo + 1;
            let at = if planted == 2 { 0 } else { a - lo };
            let qi = if planted == 4 { 0 } else { i };
            for j in 0..group {
                let dst = scores[i * group * stride + j * np..][..np].as_mut_ptr();
                let (qj, k) = (q.as_ptr().add(qi * q_stride + j * hd), buf.as_ptr().add((a - t0) * hd));
                match wide {
                    Some(w) => attn512::score_tile(w, qj, k, hd, b - a, scale, dst.add(at)),
                    None => score_tile(qj, k, hd, b - a, scale, dst.add(at)),
                }
            }
        }
        t0 = t1;
    }
    // 2) soft capping and softmax of each token and query head, over the same slices as the one-token kernel
    for (i, &(lo, hi)) in spans.iter().enumerate() {
        let np = hi - lo + 1;
        let own = &mut scores[i * group * stride..][..group * np];
        if planted != 5 {
            soft_cap(own, cap);
        }
        for row in own.chunks_mut(np) {
            match wide {
                Some(w) => attn512::softmax(w, row),
                None => softmax_avx2(row),
            }
        }
    }
    // 3) weighted sum of V, tile by tile
    for o in out.iter_mut() {
        o[..group * hd].fill(0.0);
    }
    let mut t0 = lo_min;
    while t0 <= hi_max {
        let t1 = (t0 + tile).min(hi_max + 1);
        convert_tile_hinted(wide, vc, t0, t1 - t0, kv_dim, g * hd, hd, buf.as_mut_ptr(), if t1 <= hi_max { pf } else { 0 });
        for (i, &(lo, hi)) in spans.iter().enumerate() {
            let a = lo.max(t0);
            let b = (hi + 1).min(t1);
            if a >= b {
                continue;
            }
            let np = hi - lo + 1;
            let n = b - a;
            if let Some(w) = wide {
                attn512::pv_tile(w, buf.as_ptr().add((a - t0) * hd), n, scores.as_ptr().add(i * group * stride + (a - lo)), np, out[i].as_mut_ptr(), hd, group);
                continue;
            }
            let mut j0 = 0;
            while j0 < group {
                let jn = (group - j0).min(2);
                let mut c = 0;
                while c < hd {
                    let w = ((hd - c) / 8).min(4);
                    let v = buf.as_ptr().add((a - t0) * hd + c);
                    let sc = scores.as_ptr().add(i * group * stride + j0 * np + (a - lo));
                    let o = out[i].as_mut_ptr().add(j0 * hd + c);
                    match (jn, w) {
                        (2, 4) => pv_tile::<2, 4>(v, n, sc, np, o, hd, planted),
                        (2, 3) => pv_tile::<2, 3>(v, n, sc, np, o, hd, planted),
                        (2, 2) => pv_tile::<2, 2>(v, n, sc, np, o, hd, planted),
                        (2, _) => pv_tile::<2, 1>(v, n, sc, np, o, hd, planted),
                        (_, 4) => pv_tile::<1, 4>(v, n, sc, np, o, hd, planted),
                        (_, 3) => pv_tile::<1, 3>(v, n, sc, np, o, hd, planted),
                        (_, 2) => pv_tile::<1, 2>(v, n, sc, np, o, hd, planted),
                        _ => pv_tile::<1, 1>(v, n, sc, np, o, hd, planted),
                    }
                    c += w * 8;
                }
                j0 += jn;
            }
        }
        t0 = t1;
    }
}

// ------------------------------------------------------------------ attention on the 8-bit KV cache (`kvq8.rs`)

use super::kvq8::{Q8Blk, QB};

/// Like `attend_group_capped`, but K and V are Q8 blocks (`kv_type = "q8_0"`): `kc`/`vc` hold `kv_dim / 32` blocks per position and
/// the head `g` starts at block `(t * kv_dim + g * hd) / 32`. Each block is expanded to f32 (`scale * q`, one multiply) and the
/// rest is the same arithmetic as the f16 path. One implementation serves batch and single token, so they agree bit for bit.
#[allow(clippy::too_many_arguments)]
pub fn attend_group_q8_capped(q: &[f32], kc: &[Q8Blk], vc: &[Q8Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    assert!(hd <= MAX_HEAD_DIM && hd % QB == 0 && kv_dim % QB == 0);
    assert!(q.len() >= group * hd && out.len() >= group * hd && scores.len() >= group * (pos + 1));
    assert!(kc.len() >= (pos * kv_dim + (g + 1) * hd) / QB && vc.len() >= (pos * kv_dim + (g + 1) * hd) / QB);
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2() {
            // SAFETY: AVX2, FMA and F16C were confirmed; the bounds were checked above.
            return unsafe { attend_group_q8_avx2(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if neon_attn_q8::enabled() {
            // SAFETY: NEON is part of ARMv8 (aarch64); the bounds were checked above and `enabled` ran the self-test.
            return unsafe { neon_attn_q8::attend_group_q8_neon(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out) };
        }
    }
    attend_group_q8_generic(q, kc, vc, pos, g, group, hd, kv_dim, scale, cap, scores, out)
}

#[inline]
fn expand_q8(blks: &[Q8Blk], dst: &mut [f32]) {
    for (b, o) in blks.iter().zip(dst.chunks_exact_mut(QB)) {
        let d = f16_to_f32(b.d);
        for (x, &qv) in o.iter_mut().zip(&b.q) {
            *x = d * qv as f32;
        }
    }
}

/// The generic path (also the reference of the tests): same three passes as `attend_group_scalar`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_group_q8_generic(q: &[f32], kc: &[Q8Blk], vc: &[Q8Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    let np = pos + 1;
    let nb = hd / QB;
    let mut buf = [0f32; MAX_HEAD_DIM];
    for t in 0..np {
        let b0 = (t * kv_dim + g * hd) / QB;
        expand_q8(&kc[b0..b0 + nb], &mut buf[..hd]);
        for j in 0..group {
            let mut s = 0.0;
            for (a, b) in q[j * hd..(j + 1) * hd].iter().zip(&buf[..hd]) {
                s += a * b;
            }
            scores[j * np + t] = s * scale;
        }
    }
    soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        softmax_scalar(&mut scores[j * np..(j + 1) * np]);
    }
    out[..group * hd].fill(0.0);
    for t in 0..np {
        let b0 = (t * kv_dim + g * hd) / QB;
        expand_q8(&vc[b0..b0 + nb], &mut buf[..hd]);
        for j in 0..group {
            let p = scores[j * np + t];
            for (o, b) in out[j * hd..(j + 1) * hd].iter_mut().zip(&buf[..hd]) {
                *o += p * b;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn attend_group_q8_avx2(q: &[f32], kc: &[Q8Blk], vc: &[Q8Blk], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let np = pos + 1;
    let nb = hd / QB;
    let mut buf = [0f32; MAX_HEAD_DIM];
    // expands the `nb` blocks of one head into `buf`: 8 signed bytes -> 8 floats, times the block scale (one multiply, as in `expand_q8`)
    let load = |src: *const Q8Blk, dst: &mut [f32; MAX_HEAD_DIM]| {
        for b in 0..nb {
            let blk = &*src.add(b);
            let d = _mm256_set1_ps(f16_to_f32(blk.d));
            for c in 0..4 {
                let bytes = _mm_loadl_epi64(blk.q.as_ptr().add(c * 8) as *const __m128i);
                let f = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                _mm256_storeu_ps(dst.as_mut_ptr().add(b * QB + c * 8), _mm256_mul_ps(d, f));
            }
        }
    };
    for t in 0..np {
        load(kc.as_ptr().add((t * kv_dim + g * hd) / QB), &mut buf);
        for j in 0..group {
            let qj = q.as_ptr().add(j * hd);
            let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let mut c = 0;
            while c + 16 <= hd {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c + 8)), _mm256_loadu_ps(buf.as_ptr().add(c + 8)), a1);
                c += 16;
            }
            if c < hd {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
            }
            *scores.get_unchecked_mut(j * np + t) = hsum(_mm256_add_ps(a0, a1)) * scale;
        }
    }
    soft_cap(&mut scores[..group * np], cap);
    for j in 0..group {
        softmax_avx2(&mut scores[j * np..(j + 1) * np]);
    }
    out[..group * hd].fill(0.0);
    for t in 0..np {
        load(vc.as_ptr().add((t * kv_dim + g * hd) / QB), &mut buf);
        for j in 0..group {
            let p = _mm256_set1_ps(*scores.get_unchecked(j * np + t));
            let o = out.as_mut_ptr().add(j * hd);
            let mut c = 0;
            while c < hd {
                _mm256_storeu_ps(o.add(c), _mm256_fmadd_ps(p, _mm256_loadu_ps(buf.as_ptr().add(c)), _mm256_loadu_ps(o.add(c))));
                c += 8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::f16::f32_to_f16;

    fn lcg(s: &mut u64) -> f32 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }

    /// O exp vetorizado fica a ≤ 4e-7 (relativo) do exp da biblioteca padrão em toda a faixa útil.
    #[test]
    fn exp_accuracy() {
        let xs: Vec<f32> = (0..20000).map(|i| -86.0 + (i as f32) * (86.0 + 20.0) / 20000.0).collect();
        let mut g = xs.clone();
        let ones = vec![1.0f32; xs.len()];
        // silu(g)·1 = g/(1+exp(-g)); compara com a conta escalar
        silu_mul(&mut g, &ones);
        for (x, y) in xs.iter().zip(&g) {
            let want = x / (1.0 + (-x).exp());
            assert!((y - want).abs() <= 4e-7 * want.abs() + 1e-30, "silu({x}) = {y}, esperado {want}");
        }
        // softmax de vários tamanhos (inclui o resto < 8)
        let mut s = 3u64;
        for n in [1usize, 5, 8, 13, 64, 77, 301] {
            let v: Vec<f32> = (0..n).map(|_| lcg(&mut s) * 30.0).collect();
            let mut a = v.clone();
            softmax(&mut a);
            let mut b = v.clone();
            softmax_scalar(&mut b);
            let sum: f32 = a.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "n={n}: soma {sum}");
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() <= 1e-6 * y.abs() + 1e-9, "n={n}: {x} vs {y}");
            }
        }
        // valores extremos não geram inf/NaN
        let mut e = vec![-1e30f32, 0.0, 1e30, -1e9];
        softmax(&mut e);
        assert!(e.iter().all(|x| x.is_finite()));
    }

    /// O GELU vetorizado coincide com a fórmula de referência (tanh) em toda a faixa útil.
    #[test]
    fn gelu_accuracy() {
        let xs: Vec<f32> = (0..20003).map(|i| -30.0 + (i as f32) * 60.0 / 20003.0).collect();
        let mut g = xs.clone();
        gelu_mul(&mut g, &vec![1.0; xs.len()]);
        for (x, y) in xs.iter().zip(&g) {
            let want = 0.5 * x * (1.0 + (0.797_884_56f32 * (x + 0.044_715 * x * x * x)).tanh());
            assert!((y - want).abs() <= 2e-6 * want.abs().max(1e-3) + 1e-7, "gelu({x}) = {y}, esperado {want}");
        }
    }

    /// A atenção agrupada (AVX2) coincide com a escalar, para vários grupos, posições e head_dim.
    /// a75: the prefetch distance of the decode attention: unset or unreadable = the default, 0 = off, never above 64.
    #[test]
    fn a75_attn_prefetch_distance_is_read_safely() {
        fn a75_plant() -> u32 {
            std::env::var("BURITI_PLANT_A75_PF").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)
        }
        // planted: 1 = "0" does not switch the hint off, 2 = the distance is not capped
        let f = |v: Option<&str>| if a75_plant() == 1 && v == Some("0") { 8 } else if a75_plant() == 2 { attn_prefetch_from(v).max(65) } else { attn_prefetch_from(v) };
        assert_eq!(f(None), ATTN_PREFETCH_DEFAULT);
        assert_eq!(f(Some("")), ATTN_PREFETCH_DEFAULT);
        assert_eq!(f(Some("x")), ATTN_PREFETCH_DEFAULT);
        assert_eq!(f(Some("0")), 0, "0 switches the hint off");
        assert_eq!(f(Some(" 4 ")), 4);
        assert_eq!(f(Some("999")), 64, "never farther than 64 rows");
        assert!(ATTN_PREFETCH_DEFAULT <= 64);
    }

    /// a75: the hint reaches past the end of a cache that ends exactly at the last row (the last positions ask for rows that do not
    /// exist): the kernel must neither fault nor change a bit against the scalar code's own result on the same data.
    #[test]
    fn a75_attention_at_the_end_of_the_cache_equals_the_scalar_route() {
        let mut s = 77u64;
        let (hd, group, n_kv, np) = (128usize, 2usize, 8usize, 37usize);
        let kv_dim = n_kv * hd;
        // the cache ends at the last element the last position can read
        let g = n_kv - 1;
        let len = (np - 1) * kv_dim + (g + 1) * hd;
        let kc: Vec<u16> = (0..len).map(|_| f32_to_f16(lcg(&mut s))).collect();
        let vc: Vec<u16> = (0..len).map(|_| f32_to_f16(lcg(&mut s))).collect();
        let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let (mut sa, mut sb) = (vec![0f32; group * np], vec![0f32; group * np]);
        let (mut oa, mut ob) = (vec![0f32; group * hd], vec![0f32; group * hd]);
        attend_group_capped(&q, &kc, &vc, np - 1, g, group, hd, kv_dim, scale, 0.0, &mut sa, &mut oa);
        attend_group_scalar(&q, &kc, &vc, np - 1, g, group, hd, kv_dim, scale, 0.0, &mut sb, &mut ob);
        for (a, b) in oa.iter().zip(&ob) {
            assert!((a - b).abs() <= 2e-5 * (1.0 + b.abs()), "{a} against {b}");
        }
        assert!(oa.iter().all(|x| x.is_finite()));
    }

    /// One block of `nt` tokens (the last one sees `0..=last`) through `attend_block` with the hint distance `pf` forced on this thread:
    /// (outputs, rows hinted, the outputs of one `attend_group_capped` call per token, the outputs of the scalar code). Head size 128,
    /// so a tile has 32 positions; `kc` and `vc` end exactly at the last row.
    #[cfg(target_arch = "x86_64")]
    #[allow(clippy::type_complexity)]
    fn a75_block_run(pf: usize, nt: usize, last: usize, group: usize, seed: u64) -> (Vec<Vec<f32>>, usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let mut s = seed;
        let (hd, n_kv) = (128usize, 8usize);
        let kv_dim = n_kv * hd;
        let g = n_kv - 1;
        // the cache ends at the last element the last position can read
        let len = last * kv_dim + (g + 1) * hd;
        let kc: Vec<u16> = (0..len).map(|_| f32_to_f16(lcg(&mut s))).collect();
        let vc: Vec<u16> = (0..len).map(|_| f32_to_f16(lcg(&mut s))).collect();
        let q_stride = group * hd;
        let q: Vec<f32> = (0..nt * q_stride).map(|_| lcg(&mut s)).collect();
        let spans: Vec<(usize, usize)> = (0..nt).map(|i| (0, last + 1 - nt + i)).collect();
        let scale = 1.0 / (hd as f32).sqrt();
        let mut got = vec![vec![7f32; group * hd]; nt];
        let mut scores: Vec<f32> = Vec::new();
        BLOCK_PF_TEST.with(|c| c.set(Some(pf)));
        BLOCK_HINTS.with(|c| c.set(0));
        {
            let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
            attend_block(&q, q_stride, &mut outs, &spans, &kc, &vc, g, group, hd, kv_dim, scale, 0.0, &mut scores);
        }
        let hints = BLOCK_HINTS.with(|c| c.get());
        BLOCK_PF_TEST.with(|c| c.set(None));
        // the one-token kernel and the scalar code on the same data
        let (mut one, mut scalar) = (Vec::new(), Vec::new());
        for (i, &(_, hi)) in spans.iter().enumerate() {
            let (mut sc, mut o) = (vec![0f32; group * (hi + 1)], vec![9f32; group * hd]);
            attend_group_capped(&q[i * q_stride..], &kc, &vc, hi, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o);
            one.push(o);
            let (mut sc, mut o) = (vec![0f32; group * (hi + 1)], vec![9f32; group * hd]);
            attend_group_scalar(&q[i * q_stride..], &kc, &vc, hi, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o);
            scalar.push(o);
        }
        (got, hints, one, scalar)
    }

    /// a75: the block route (the prefill) with the hint. The cache ends exactly at the last row and the last tile is short (37 positions,
    /// tiles of 32), so the hint of the first tile asks for the rows 32..=63, of which 37..=63 do not exist: the kernel must neither
    /// fault nor change a bit against the one-token kernel, and it stays within the usual tolerance of the scalar code.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a75_block_attention_at_the_end_of_the_cache_equals_the_one_token_route() {
        if !block_supported(128) {
            eprintln!("no block kernel on this CPU, skipping");
            return;
        }
        let bits = |v: &[Vec<f32>]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (nt, group) in [(4usize, 2usize), (1, 2), (7, 3)] {
            let (got, hints, one, scalar) = a75_block_run(8, nt, 36, group, 79);
            assert!(hints > 0, "the hint must have been issued (and so reached past the end), or this test proves nothing");
            assert_eq!(bits(&got), bits(&one), "nt={nt} group={group}: the block route against one call per token");
            for (a, b) in got.iter().flatten().zip(scalar.iter().flatten()) {
                assert!((a - b).abs() <= 2e-5 * (1.0 + b.abs()), "nt={nt} group={group}: {a} against {b}");
            }
            // and the same bits without the hint
            let (off, none, _, _) = a75_block_run(0, nt, 36, group, 79);
            assert_eq!(none, 0);
            assert_eq!(bits(&got), bits(&off), "nt={nt} group={group}: a hint changed a value");
        }
    }

    /// a75: how many rows the block route asks for. With a distance: every tile that has a next one asks for the whole next tile, once
    /// in the K pass and once in the V pass; a call that fits in one tile asks for nothing. With distance 0: nothing at all.
    /// Planted (`BURITI_PLANT_A75_PFHINT`): 1 = the hint is issued with distance 0 too, 2 = no hint at all.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn a75_block_attention_hints_the_next_tile_and_nothing_when_off() {
        if !block_supported(128) {
            eprintln!("no block kernel on this CPU, skipping");
            return;
        }
        // 100 positions, tiles of 32: the tiles 0..32, 32..64 and 64..96 have a next one, 96..100 does not
        for pf in [1usize, 8, 64] {
            let (_, hints, _, _) = a75_block_run(pf, 4, 99, 2, 83);
            assert_eq!(hints, 2 * 3 * 32, "distance {pf}: K and V, three tiles with a next one, 32 rows each");
        }
        let (_, hints, _, _) = a75_block_run(0, 4, 99, 2, 83);
        assert_eq!(hints, 0, "distance 0 switches the hint off");
        // one tile only (20 positions): there is no next tile to ask for
        let (_, hints, _, _) = a75_block_run(8, 4, 19, 2, 83);
        assert_eq!(hints, 0, "a call of one tile has nothing ahead");
        // exactly two full tiles (64 positions): only the first has a next one
        let (_, hints, _, _) = a75_block_run(8, 4, 63, 2, 83);
        assert_eq!(hints, 2 * 32);
    }

    #[test]
    fn attention_matches_scalar() {
        let mut s = 11u64;
        for (group, hd, pos) in [(4usize, 64usize, 37usize), (7, 64, 100), (3, 128, 20), (6, 64, 0), (1, 64, 5)] {
            let (n_kv, g) = (3usize, 1usize);
            let kv_dim = n_kv * hd;
            let ctx = pos + 4;
            let kc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s) * 2.0)).collect();
            let vc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
            let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let mut sc1 = vec![0f32; group * (pos + 1)];
            let mut sc2 = sc1.clone();
            let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
            // sem e com soft capping (Gemma 2)
            for cap in [0.0f32, 3.0] {
                attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut sc1, &mut o1);
                attend_group_scalar(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut sc2, &mut o2);
                for (a, b) in o1.iter().zip(&o2) {
                    assert!((a - b).abs() <= 2e-5 * (1.0 + b.abs()), "grupo={group} hd={hd} pos={pos} cap={cap}: {a} vs {b}");
                }
            }
        }
    }

    /// The attention kernel as it was before D212 (one position at a time, output vector loaded and stored at every position), kept
    /// only as the reference for the bit-for-bit test below.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn attend_group_avx2_before_d212(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, cap: f32, scores: &mut [f32], out: &mut [f32]) {
        use std::arch::x86_64::*;
        let np = pos + 1;
        let mut buf = [0f32; MAX_HEAD_DIM];
        let load = |src: *const u16, dst: &mut [f32; MAX_HEAD_DIM]| {
            let mut c = 0;
            while c < hd {
                _mm256_storeu_ps(dst.as_mut_ptr().add(c), _mm256_cvtph_ps(_mm_loadu_si128(src.add(c) as *const __m128i)));
                c += 8;
            }
        };
        for t in 0..np {
            load(kc.as_ptr().add(t * kv_dim + g * hd), &mut buf);
            for j in 0..group {
                let qj = q.as_ptr().add(j * hd);
                let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                let mut c = 0;
                while c + 16 <= hd {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c + 8)), _mm256_loadu_ps(buf.as_ptr().add(c + 8)), a1);
                    c += 16;
                }
                if c < hd {
                    a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
                }
                *scores.get_unchecked_mut(j * np + t) = hsum(_mm256_add_ps(a0, a1)) * scale;
            }
        }
        soft_cap(&mut scores[..group * np], cap);
        for j in 0..group {
            softmax_avx2(&mut scores[j * np..(j + 1) * np]);
        }
        out[..group * hd].fill(0.0);
        for t in 0..np {
            load(vc.as_ptr().add(t * kv_dim + g * hd), &mut buf);
            for j in 0..group {
                let p = _mm256_set1_ps(*scores.get_unchecked(j * np + t));
                let o = out.as_mut_ptr().add(j * hd);
                let mut c = 0;
                while c < hd {
                    _mm256_storeu_ps(o.add(c), _mm256_fmadd_ps(p, _mm256_loadu_ps(buf.as_ptr().add(c)), _mm256_loadu_ps(o.add(c))));
                    c += 8;
                }
            }
        }
    }

    /// D212: the blocked kernel (four positions per pass for the scores, accumulators in registers for the weighted sum of V) gives
    /// the SAME BITS as the kernel before it, for every group size, head size and number of positions (multiples of four or not).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn attention_blocked_equals_reference_bit_for_bit() {
        if !has_avx2() {
            return;
        }
        let mut s = 29u64;
        let mut checked = 0;
        for hd in [32usize, 40, 64, 80, 96, 128, 256] {
            for group in [1usize, 2, 3, 4, 5, 7] {
                for pos in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 30, 63, 64, 100, 257] {
                    let (n_kv, g) = (3usize, 2usize);
                    let kv_dim = n_kv * hd;
                    let ctx = pos + 2;
                    let kc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s) * 2.0)).collect();
                    let vc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
                    let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
                    let scale = 1.0 / (hd as f32).sqrt();
                    for cap in [0.0f32, 3.0] {
                        let mut sc1 = vec![0f32; group * (pos + 1)];
                        let mut sc2 = sc1.clone();
                        let (mut o1, mut o2) = (vec![7f32; group * hd], vec![9f32; group * hd]);
                        attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut sc1, &mut o1);
                        unsafe { attend_group_avx2_before_d212(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, cap, &mut sc2, &mut o2) };
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(bits(&sc1), bits(&sc2), "scores: hd={hd} group={group} pos={pos} cap={cap}");
                        assert_eq!(bits(&o1), bits(&o2), "output: hd={hd} group={group} pos={pos} cap={cap}");
                        checked += 1;
                    }
                }
            }
        }
        assert!(checked > 500);
    }

    /// P21: a block of query tokens gives the SAME BITS as one `attend_group_capped` call per token, for head sizes with and
    /// without tail vectors, several groups and block sizes, position ranges over one or many tiles, sliding windows and capping.
    #[test]
    fn attn_block_equals_the_per_token_kernel_bit_for_bit() {
        if !block_supported(64) {
            eprintln!("no block kernel on this CPU, skipping");
            return;
        }
        let mut s = 31u64;
        let mut checked = 0;
        let mut scores: Vec<f32> = Vec::new();
        for hd in [32usize, 40, 64, 128, 256, 512] {
            for group in [1usize, 2, 3, 5, 8] {
                for nt in [1usize, 2, 4, 7] {
                    // (first position of the block, sliding window; 0 = none)
                    for (first, window) in [(0usize, 0usize), (6, 0), (70, 0), (70, 5), (70, 41)] {
                        let (n_kv, g) = (3usize, 2usize);
                        let kv_dim = n_kv * hd;
                        let ctx = first + nt;
                        let kc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s) * 2.0)).collect();
                        let vc: Vec<u16> = (0..ctx * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
                        let q_stride = group * hd + 8; // other heads sit between two tokens
                        let q: Vec<f32> = (0..nt * q_stride).map(|_| lcg(&mut s)).collect();
                        let spans: Vec<(usize, usize)> = (0..nt).map(|i| (if window == 0 { 0 } else { (first + i + 1).saturating_sub(window) }, first + i)).collect();
                        let scale = 1.0 / (hd as f32).sqrt();
                        for cap in [0.0f32, 3.0] {
                            let mut got = vec![vec![7f32; group * hd]; nt];
                            scores.clear();
                            scores.resize(nt * group * ctx, 5.0); // stale values must never be read
                            {
                                let mut outs: Vec<&mut [f32]> = got.iter_mut().map(|v| v.as_mut_slice()).collect();
                                attend_block(&q, q_stride, &mut outs, &spans, &kc, &vc, g, group, hd, kv_dim, scale, cap, &mut scores);
                            }
                            for (i, &(lo, hi)) in spans.iter().enumerate() {
                                let mut sc = vec![0f32; group * (hi - lo + 1)];
                                let mut want = vec![9f32; group * hd];
                                attend_group_capped(&q[i * q_stride..], &kc[lo * kv_dim..], &vc[lo * kv_dim..], hi - lo, g, group, hd, kv_dim, scale, cap, &mut sc, &mut want);
                                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                                assert_eq!(bits(&got[i]), bits(&want), "hd={hd} group={group} nt={nt} first={first} window={window} cap={cap} token {i}");
                                checked += 1;
                            }
                        }
                    }
                }
            }
        }
        assert!(checked > 3000, "{checked}");
    }

    /// The default rule of the block size: full blocks for a long batch, the one-token route for short ones.
    #[test]
    fn attn_block_size_rule() {
        if std::env::var_os("BURITI_ATTN_BLOCK").is_some() {
            return;
        }
        ATTN_BLOCK_TEST.with(|c| c.set(None));
        assert_eq!(attn_block_tokens(32, 8, 4, 10), ATTN_BLOCK);
        assert_eq!(attn_block_tokens(32, 2, 4, 10), 8);
        assert_eq!(attn_block_tokens(32, 1, 4, 2000), 4, "few KV heads: there must be work for every thread");
        assert_eq!(attn_block_tokens(32, 1, 4, 500), 1, "a small block does not pay in a short conversation");
        assert_eq!(attn_block_tokens(16, 1, 4, 2000), 2);
        assert_eq!(attn_block_tokens(1, 2, 4, 2000), 1);
        assert_eq!(attn_block_tokens(8, 1, 4, 2000), 1);
        assert_eq!(attn_block_tokens(0, 2, 0, 2000), 1);
        ATTN_BLOCK_TEST.with(|c| c.set(Some(100)));
        assert_eq!(attn_block_tokens(1, 1, 4, 10), ATTN_BLOCK_MAX);
        ATTN_BLOCK_TEST.with(|c| c.set(Some(0)));
        assert_eq!(attn_block_tokens(32, 2, 4, 10), 1);
        ATTN_BLOCK_TEST.with(|c| c.set(None));
    }

    /// A/B of one prefill batch of one layer on one thread: one call per token against blocks of 2, 4 and 8 tokens.
    /// `cargo test --bin buriti attn_block_bench -- --ignored --nocapture` (cold machine, nothing else running)
    #[test]
    #[ignore]
    fn attn_block_bench() {
        if !block_supported(64) {
            return;
        }
        let mut s = 57u64;
        // (head size, query heads per KV head, KV heads)
        for (hd, group, n_kv) in [(128usize, 8usize, 2usize), (64, 7, 2), (64, 4, 1), (256, 4, 1)] {
            for np in [64usize, 544, 4096] {
                let (rows, kv_dim, q_dim) = (32usize, n_kv * hd, n_kv * group * hd);
                let first = np - rows;
                let kc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
                let vc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
                let q: Vec<f32> = (0..rows * q_dim).map(|_| lcg(&mut s)).collect();
                let scale = 1.0 / (hd as f32).sqrt();
                let mut out = vec![0f32; group * hd * rows];
                let mut sc: Vec<f32> = Vec::new();
                let mut best = [f64::MAX; 4];
                for _ in 0..7 {
                    for (b, &nt) in [1usize, 2, 4, 8].iter().enumerate() {
                        let start = std::time::Instant::now();
                        for g in 0..n_kv {
                            for (chunk, outs) in out.chunks_mut(group * hd * nt).enumerate() {
                                let i0 = chunk * nt;
                                let mut outs: Vec<&mut [f32]> = outs.chunks_mut(group * hd).collect();
                                if nt == 1 {
                                    sc.resize(group * np, 0.0);
                                    attend_group_capped(&q[i0 * q_dim + g * group * hd..], &kc, &vc, first + i0, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut *outs[0]);
                                } else {
                                    let spans: Vec<(usize, usize)> = (0..outs.len()).map(|k| (0, first + i0 + k)).collect();
                                    attend_block(&q[i0 * q_dim + g * group * hd..], q_dim, &mut outs, &spans, &kc, &vc, g, group, hd, kv_dim, scale, 0.0, &mut sc);
                                }
                            }
                        }
                        best[b] = best[b].min(start.elapsed().as_secs_f64());
                    }
                }
                eprintln!("hd={hd:>3} group={group} n_kv={n_kv} np={np:>5}: per token {:.3} ms; block 2 {:.2}x, 4 {:.2}x, 8 {:.2}x", best[0] * 1e3, best[0] / best[1], best[0] / best[2], best[0] / best[3]);
            }
        }
    }

    /// Timing of the kernel before and after D212 (Qwen3 0.6B shape: head size 128, 2 query heads per KV head, 529 positions as in
    /// the CI prompt). Diagnostic only: `cargo test attention_blocked_bench -- --ignored --nocapture`; same-process, interleaved.
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn attention_blocked_bench() {
        if !has_avx2() {
            return;
        }
        let mut s = 5u64;
        for (hd, group) in [(128usize, 2usize), (64, 7), (128, 1), (256, 4)] {
            let (n_kv, g, np) = (8usize, 1usize, 529usize);
            let kv_dim = n_kv * hd;
            let kc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
            let vc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
            let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let mut sc = vec![0f32; group * np];
            let mut o = vec![0f32; group * hd];
            let (mut t_old, mut t_new) = (f64::MAX, f64::MAX);
            for _ in 0..7 {
                let a = std::time::Instant::now();
                for pos in (0..np).step_by(3) {
                    unsafe { attend_group_avx2_before_d212(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o) };
                }
                t_old = t_old.min(a.elapsed().as_secs_f64());
                let b = std::time::Instant::now();
                for pos in (0..np).step_by(3) {
                    attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o);
                }
                t_new = t_new.min(b.elapsed().as_secs_f64());
            }
            println!("attention hd={hd} group={group}: before {:.2} ms, after {:.2} ms (best of 7, one thread) -> {:.2}x", t_old * 1e3, t_new * 1e3, t_old / t_new);
        }
    }

    // ---- candidate: blockwise attention with an online softmax (flash-attention style). TEST/BENCH ONLY: it is not wired into the
    // engine because it changes the order of the float sums (the default f16 path must stay bit-identical) and the bench below
    // showed no gain; kept to reproduce the measurement.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn attend_blockwise(q: &[f32], kc: &[u16], vc: &[u16], pos: usize, g: usize, group: usize, hd: usize, kv_dim: usize, scale: f32, bs: usize, scores: &mut [f32], out: &mut [f32]) {
        use std::arch::x86_64::*;
        let np = pos + 1;
        let mut buf = [0f32; MAX_HEAD_DIM];
        let load = |src: *const u16, dst: &mut [f32; MAX_HEAD_DIM]| {
            let mut c = 0;
            while c < hd {
                _mm256_storeu_ps(dst.as_mut_ptr().add(c), _mm256_cvtph_ps(_mm_loadu_si128(src.add(c) as *const __m128i)));
                c += 8;
            }
        };
        let mut m = [f32::NEG_INFINITY; 16];
        let mut l = [0f32; 16];
        out[..group * hd].fill(0.0);
        let mut t0 = 0;
        while t0 < np {
            let n = bs.min(np - t0);
            for t in 0..n {
                load(kc.as_ptr().add((t0 + t) * kv_dim + g * hd), &mut buf);
                for j in 0..group {
                    let qj = q.as_ptr().add(j * hd);
                    let (mut a0, mut a1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
                    let mut c = 0;
                    while c + 16 <= hd {
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c)), _mm256_loadu_ps(buf.as_ptr().add(c)), a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qj.add(c + 8)), _mm256_loadu_ps(buf.as_ptr().add(c + 8)), a1);
                        c += 16;
                    }
                    *scores.get_unchecked_mut(j * bs + t) = hsum(_mm256_add_ps(a0, a1)) * scale;
                }
            }
            for j in 0..group {
                let sc = &mut scores[j * bs..j * bs + n];
                let bmax = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mn = m[j].max(bmax);
                let corr = if m[j] == f32::NEG_INFINITY { 0.0 } else { (m[j] - mn).exp() };
                let o = &mut out[j * hd..(j + 1) * hd];
                if corr != 1.0 {
                    o.iter_mut().for_each(|x| *x *= corr);
                }
                l[j] *= corr;
                m[j] = mn;
                let mut sum = 0.0;
                for x in sc.iter_mut() {
                    *x = (*x - mn).exp();
                    sum += *x;
                }
                l[j] += sum;
            }
            for t in 0..n {
                load(vc.as_ptr().add((t0 + t) * kv_dim + g * hd), &mut buf);
                for j in 0..group {
                    let p = _mm256_set1_ps(*scores.get_unchecked(j * bs + t));
                    let o = out.as_mut_ptr().add(j * hd);
                    let mut c = 0;
                    while c < hd {
                        _mm256_storeu_ps(o.add(c), _mm256_fmadd_ps(p, _mm256_loadu_ps(buf.as_ptr().add(c)), _mm256_loadu_ps(o.add(c))));
                        c += 8;
                    }
                }
            }
            t0 += n;
        }
        for j in 0..group {
            let inv = 1.0 / l[j];
            out[j * hd..(j + 1) * hd].iter_mut().for_each(|x| *x *= inv);
        }
    }

    /// The blockwise candidate agrees with the production attention (to float rounding), then times both at long contexts.
    /// `cargo test --bin buriti blockwise_attention_bench -- --ignored --nocapture` (cold machine, nothing else running)
    #[cfg(target_arch = "x86_64")]
    #[test]
    #[ignore]
    fn blockwise_attention_bench() {
        if !has_avx2() {
            return;
        }
        let (group, hd, n_kv, g) = (4usize, 64usize, 2usize, 1usize);
        let kv_dim = n_kv * hd;
        let mut s = 77u64;
        for np in [2048usize, 8192, 32768] {
            let pos = np - 1;
            let kc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s) * 2.0)).collect();
            let vc: Vec<u16> = (0..np * kv_dim).map(|_| f32_to_f16(lcg(&mut s))).collect();
            let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
            let scale = 1.0 / (hd as f32).sqrt();
            let mut sc = vec![0f32; group * np];
            let (mut o1, mut o2) = (vec![0f32; group * hd], vec![0f32; group * hd]);
            attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o1);
            unsafe { attend_blockwise(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 256, &mut sc, &mut o2) };
            for (a, b) in o1.iter().zip(&o2) {
                assert!((a - b).abs() <= 1e-4 * (1.0 + b.abs()), "np={np}: {a} vs {b}");
            }
            let reps = (200_000_000 / (np * hd)).max(5);
            let time = |f: &mut dyn FnMut()| {
                (0..7).map(|_| { let t = std::time::Instant::now(); for _ in 0..reps { f(); } t.elapsed().as_secs_f64() / reps as f64 }).fold(f64::MAX, f64::min)
            };
            for bs in [128usize, 256, 1024] {
                // interleaved: production, blockwise, production, blockwise
                let (mut p, mut b) = (f64::MAX, f64::MAX);
                for _ in 0..3 {
                    p = p.min(time(&mut || attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o1)));
                    b = b.min(time(&mut || unsafe { attend_blockwise(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, bs, &mut sc, &mut o2) }));
                }
                eprintln!("np={np:>6} block={bs:>5}: production {:.1} us, blockwise {:.1} us ({:+.1}%)", p * 1e6, b * 1e6, 100.0 * (b / p - 1.0));
            }
        }
    }

    /// Speed of the attention on the 8-bit cache against the f16 cache, interleaved, best of 7 x 3 (one thread, one KV head group).
    /// `cargo test --bin buriti q8_attention_bench -- --ignored --nocapture` (cold machine, nothing else running)
    #[test]
    #[ignore]
    fn q8_attention_bench() {
        use crate::native::kvq8::quantize_row;
        let (group, n_kv, g) = (4usize, 2usize, 1usize);
        let mut s = 91u64;
        for hd in [64usize, 128] {
            let kv_dim = n_kv * hd;
            for np in [2048usize, 8192, 32768] {
                let pos = np - 1;
                let kx: Vec<f32> = (0..np * kv_dim).map(|_| lcg(&mut s) * 2.0).collect();
                let vx: Vec<f32> = (0..np * kv_dim).map(|_| lcg(&mut s)).collect();
                let kc: Vec<u16> = kx.iter().map(|&v| f32_to_f16(v)).collect();
                let vc: Vec<u16> = vx.iter().map(|&v| f32_to_f16(v)).collect();
                let (mut kq, mut vq) = (vec![Q8Blk::ZERO; np * kv_dim / QB], vec![Q8Blk::ZERO; np * kv_dim / QB]);
                quantize_row(&kx, &mut kq);
                quantize_row(&vx, &mut vq);
                let q: Vec<f32> = (0..group * hd).map(|_| lcg(&mut s)).collect();
                let scale = 1.0 / (hd as f32).sqrt();
                let mut sc = vec![0f32; group * np];
                let mut o = vec![0f32; group * hd];
                let reps = (200_000_000 / (np * hd)).max(5);
                let time = |f: &mut dyn FnMut()| {
                    (0..7).map(|_| { let t = std::time::Instant::now(); for _ in 0..reps { f(); } t.elapsed().as_secs_f64() / reps as f64 }).fold(f64::MAX, f64::min)
                };
                let (mut p, mut b) = (f64::MAX, f64::MAX);
                for _ in 0..3 {
                    p = p.min(time(&mut || attend_group_capped(&q, &kc, &vc, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o)));
                    b = b.min(time(&mut || attend_group_q8_capped(&q, &kq, &vq, pos, g, group, hd, kv_dim, scale, 0.0, &mut sc, &mut o)));
                }
                eprintln!("hd={hd:>3} np={np:>6}: f16 {:.1} us, q8_0 {:.1} us ({:+.1}%)", p * 1e6, b * 1e6, 100.0 * (b / p - 1.0));
            }
        }
    }
}

/// One report line: is the NEON attention in use in this process, and under which rule (ARM64 only; see `neon_attn::enabled`).
pub(super) fn attention_state() -> String {
    #[cfg(target_arch = "aarch64")]
    {
        // a75: the runtime check may have switched the kernel off after `enabled()` was decided; say so (the battery reads this line)
        let s = if !neon_attn::enabled() {
            "no (the scalar attention runs)"
        } else if neon_attn::tripped() {
            "no: switched off for this process by the runtime check, which found a difference from the scalar code (the scalar attention runs)"
        } else {
            "yes"
        };
        format!("NEON attention (f16 KV cache) in use: {s}")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        "NEON attention: not applicable (this is not an ARM64 CPU)".to_string()
    }
}
