// Packed decoders of the fast GEMM family (round a68). Each section starts with a `//@@ <FORMAT>` line, declares the weight bindings (0..n-1, the
// layout of `pack::repack_rows`) and defines
//   gq(lrow, c): the quants of the four consecutive columns c..c+3 (c a multiple of 4), as four SIGNED bytes in one word (F16: the two raw words);
//   gs(lrow, c): scale and minimum of the 16 columns that start at c (c a multiple of 16), so that weight = scale * quant + minimum.
// The offset of the signed formats is removed in all four bytes at once: ((v | 0x80..) - k * 0x01..) ^ 0x80.. never borrows between bytes.
// `p[2]` = columns, `p[3]` = blocks per row.
//@@ F16
alias RQ = vec2<u32>;
const RQ0: RQ = vec2<u32>(0u, 0u);
@group(0) @binding(0) var<storage, read> w: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    let at = (lrow * p[2] + c) >> 1u;
    return vec2<u32>(w[at], w[at + 1u]);
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    return vec2<f32>(1.0, 0.0);
}
//@@ Q8_0
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    return qs[(lrow * p[3] * 32u + c) >> 2u];
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    let b = c >> 5u;
    let v = unpack2x16float(sc[lrow * ((p[3] + 1u) / 2u) + (b >> 1u)]);
    return vec2<f32>(select(v.x, v.y, (b & 1u) == 1u), 0.0);
}
//@@ Q4_0
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> sc: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    let j = c & 31u;
    let word = qs[(lrow * p[3] + (c >> 5u)) * 4u + ((j & 15u) >> 2u)];
    let v = (word >> select(0u, 4u, j >= 16u)) & 0x0F0F0F0Fu;
    return ((v | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    let b = c >> 5u;
    let v = unpack2x16float(sc[lrow * ((p[3] + 1u) / 2u) + (b >> 1u)]);
    return vec2<f32>(select(v.x, v.y, (b & 1u) == 1u), 0.0);
}
//@@ Q4_1
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> dm: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    let j = c & 31u;
    let word = qs[(lrow * p[3] + (c >> 5u)) * 4u + ((j & 15u) >> 2u)];
    return (word >> select(0u, 4u, j >= 16u)) & 0x0F0F0F0Fu;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    return unpack2x16float(dm[lrow * p[3] + (c >> 5u)]);
}
//@@ Q5_0
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> qh: array<u32>;
@group(0) @binding(2) var<storage, read> sc: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    let j = c & 31u;
    let blk = lrow * p[3] + (c >> 5u);
    let word = qs[blk * 4u + ((j & 15u) >> 2u)];
    let t = qh[blk] >> j;
    let hi = ((t & 1u) << 4u) | ((t & 2u) << 11u) | ((t & 4u) << 18u) | ((t & 8u) << 25u);
    let v = ((word >> select(0u, 4u, j >= 16u)) & 0x0F0F0F0Fu) | hi;
    return ((v | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    let b = c >> 5u;
    let v = unpack2x16float(sc[lrow * ((p[3] + 1u) / 2u) + (b >> 1u)]);
    return vec2<f32>(select(v.x, v.y, (b & 1u) == 1u), 0.0);
}
//@@ Q5_1
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> qs: array<u32>;
@group(0) @binding(1) var<storage, read> qh: array<u32>;
@group(0) @binding(2) var<storage, read> dm: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    let j = c & 31u;
    let blk = lrow * p[3] + (c >> 5u);
    let word = qs[blk * 4u + ((j & 15u) >> 2u)];
    let t = qh[blk] >> j;
    let hi = ((t & 1u) << 4u) | ((t & 2u) << 11u) | ((t & 4u) << 18u) | ((t & 8u) << 25u);
    return ((word >> select(0u, 4u, j >= 16u)) & 0x0F0F0F0Fu) | hi;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    return unpack2x16float(dm[lrow * p[3] + (c >> 5u)]);
}
//@@ Q4_K
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> w: array<u32>;
fn sc_byte(base: u32, j: u32) -> u32 {
    return byte_of(w[base + 1u + (j >> 2u)], j & 3u);
}
// get_scale_min_k4 of ggml: 6-bit scale and min of group j (0..7).
fn scale_min(base: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(sc_byte(base, j) & 63u, sc_byte(base, j + 4u) & 63u);
    }
    let a = sc_byte(base, j + 4u);
    return vec2<u32>((a & 15u) | ((sc_byte(base, j - 4u) >> 6u) << 4u), (a >> 4u) | ((sc_byte(base, j) >> 6u) << 4u));
}
fn gq(lrow: u32, c: u32) -> RQ {
    let base = (lrow * p[3] + (c >> 8u)) * 36u;
    let g = (c & 255u) >> 5u;
    let off = (g >> 1u) * 32u + (c & 31u);
    return (w[base + 4u + (off >> 2u)] >> ((g & 1u) * 4u)) & 0x0F0F0F0Fu;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    let base = (lrow * p[3] + (c >> 8u)) * 36u;
    let dd = unpack2x16float(w[base]);
    let s = scale_min(base, (c & 255u) >> 5u);
    return vec2<f32>(dd.x * f32(s.x), -(dd.y * f32(s.y)));
}
//@@ Q5_K
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> w: array<u32>;
fn sc_byte(base: u32, j: u32) -> u32 {
    return byte_of(w[base + 1u + (j >> 2u)], j & 3u);
}
fn scale_min(base: u32, j: u32) -> vec2<u32> {
    if (j < 4u) {
        return vec2<u32>(sc_byte(base, j) & 63u, sc_byte(base, j + 4u) & 63u);
    }
    let a = sc_byte(base, j + 4u);
    return vec2<u32>((a & 15u) | ((sc_byte(base, j - 4u) >> 6u) << 4u), (a >> 4u) | ((sc_byte(base, j) >> 6u) << 4u));
}
fn gq(lrow: u32, c: u32) -> RQ {
    let base = (lrow * p[3] + (c >> 8u)) * 44u;
    let g = (c & 255u) >> 5u;
    let l = c & 31u;
    let off = (g >> 1u) * 32u + l;
    let nib = (w[base + 12u + (off >> 2u)] >> ((g & 1u) * 4u)) & 0x0F0F0F0Fu;
    let hi = ((w[base + 4u + (l >> 2u)] >> g) & 0x01010101u) << 4u;
    return nib | hi;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    let base = (lrow * p[3] + (c >> 8u)) * 44u;
    let dd = unpack2x16float(w[base]);
    let s = scale_min(base, (c & 255u) >> 5u);
    return vec2<f32>(dd.x * f32(s.x), -(dd.y * f32(s.y)));
}
//@@ Q6_K
alias RQ = u32;
const RQ0: RQ = 0u;
@group(0) @binding(0) var<storage, read> w: array<u32>;
fn gq(lrow: u32, c: u32) -> RQ {
    let base = (lrow * p[3] + (c >> 8u)) * 53u;
    let e = c & 255u;
    let n = e >> 7u;
    let quarter = (e & 127u) >> 5u;
    let l = e & 31u;
    let oq = n * 64u + (quarter & 1u) * 32u + l;
    let lo = (w[base + (oq >> 2u)] >> ((quarter >> 1u) * 4u)) & 0x0F0F0F0Fu;
    let hi = ((w[base + 32u + ((n * 32u + l) >> 2u)] >> (quarter * 2u)) & 0x03030303u) << 4u;
    return (((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}
fn gs(lrow: u32, c: u32) -> vec2<f32> {
    let base = (lrow * p[3] + (c >> 8u)) * 53u;
    let si = (c & 255u) >> 4u;
    return vec2<f32>(bitcast<f32>(w[base + 52u]) * f32(sbyte_of(w[base + 48u + (si >> 2u)], si & 3u)), 0.0);
}
