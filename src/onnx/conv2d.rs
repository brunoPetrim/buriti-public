//! 2-D convolution of the pure-Rust ONNX interpreter (a56, conv2d lot, 2026-12-25): `Conv` and `ConvTranspose` on NCHW float32 tensors, written for
//! the image models (U2-Net, Real-ESRGAN). The 1-D operators of `ops_nn.rs` stay as they are: `conv_any` and `conv_transpose_any` send a
//! tensor of rank 4 here and everything else to `wire.rs`.
//!
//! Attributes handled: `kernel_shape` (checked against the weights), `strides`, `dilations`, `pads` (`[top, left, bottom, right]`), `group`
//! (any count, depthwise included), `auto_pad` (`NOTSET`, `VALID`, `SAME_UPPER`, `SAME_LOWER`); `ConvTranspose` also `output_padding` and
//! `output_shape`.
//!
//! Speed and determinism. `Conv` copies the input once into a zero-padded buffer (so the inner loops have no bounds tests), packs the weights
//! of four output channels together and runs a register-blocked kernel: 4 output channels by 8 output columns of accumulators, one pass over
//! every tap `(input channel, kernel row, kernel column)`. The sum of one output element is always `bias + w0*x0 + w1*x1 + ...` in the order
//! of the taps (input channel, then kernel row, then kernel column), whatever the block it falls in and whatever the number of rayon threads, so
//! the bits never depend on the thread count. The parallel unit is one `(batch item, group, block of four output channels)`: its output is one
//! contiguous slice.
//!
//! Planted defects (tests only, `BURITI_PLANT_A56_CONV2D=<n>`, read once per process): the list is in `conv2d_tests.rs`.

use rayon::prelude::*;

use super::graph::Node;
use super::ops_basic::{need, opt};
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};
use super::wire;

/// True when the planted defect `n` of the family A56_CONV2D is on: `BURITI_PLANT_A56_CONV2D=<n>` (read once per process). Outside the tests it
/// is always false and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A56_CONV2D").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

const MAX_ATTR: i64 = 1 << 24;

// ------------------------------------------------------------------------------------------------ attributes (shared with pool.rs)

/// A list attribute of two values (one per spatial axis); absent gives `default` twice. Each value must be at least `min`.
pub(crate) fn pair(node: &Node, name: &str, default: usize, min: usize) -> R<[usize; 2]> {
    match node.ints(name)? {
        None => Ok([default; 2]),
        Some(l) => {
            if l.len() != 2 {
                return Err(format!("onnx: {}: {name} needs two values (a 2-D operator), got {}", node.op, l.len()));
            }
            let mut o = [0usize; 2];
            for i in 0..2 {
                if l[i] < min as i64 || l[i] > MAX_ATTR {
                    return Err(format!("onnx: {}: {name} has a value outside {min}..={MAX_ATTR}", node.op));
                }
                o[i] = l[i] as usize;
            }
            Ok(o)
        }
    }
}

/// The `pads` attribute as `[top, left, bottom, right]` (ONNX writes `[x1_begin, x2_begin, x1_end, x2_end]`); `None` when absent.
fn pads_attr(node: &Node) -> R<Option<[usize; 4]>> {
    match node.ints("pads")? {
        None => Ok(None),
        Some(l) => {
            if l.len() != 4 {
                return Err(format!("onnx: {}: pads needs four values (a 2-D operator), got {}", node.op, l.len()));
            }
            if l.iter().any(|&v| !(0..=MAX_ATTR).contains(&v)) {
                return Err(format!("onnx: {}: pads must be between 0 and {MAX_ATTR}", node.op));
            }
            let u: Vec<usize> = l.iter().map(|&v| v as usize).collect();
            // planted: the begin and the end of the rows are swapped
            Ok(Some(if plant(5) { [u[2], u[1], u[0], u[3]] } else { [u[0], u[1], u[2], u[3]] }))
        }
    }
}

/// Begin and end padding of one axis for `SAME_UPPER` (the extra cell goes at the end) or `SAME_LOWER` (at the beginning): the output has
/// `ceil(in / stride)` cells.
pub(crate) fn same_pads(inn: usize, k_eff: usize, stride: usize, upper: bool) -> (usize, usize) {
    let out = inn.div_ceil(stride);
    let total = ((out - 1) * stride + k_eff).saturating_sub(inn);
    if upper {
        (total / 2, total - total / 2)
    } else {
        (total - total / 2, total / 2)
    }
}

/// The padding of an operator that reads: from `auto_pad` or from `pads`. Returns `[top, left, bottom, right]`.
pub(crate) fn resolve_pads(node: &Node, inn: [usize; 2], k_eff: [usize; 2], stride: [usize; 2]) -> R<[usize; 4]> {
    let auto = node.string("auto_pad", "NOTSET")?;
    match auto.as_str() {
        "NOTSET" => Ok(pads_attr(node)?.unwrap_or([0; 4])),
        "VALID" => Ok([0; 4]),
        "SAME_UPPER" | "SAME_LOWER" => {
            let up = auto == "SAME_UPPER";
            let (t, b) = same_pads(inn[0], k_eff[0], stride[0], up);
            let (l, r) = same_pads(inn[1], k_eff[1], stride[1], up);
            Ok([t, l, b, r])
        }
        other => Err(format!("onnx: {}: auto_pad {other} is not supported", node.op)),
    }
}

fn opt_f32(t: Option<&Tensor>) -> R<Option<&[f32]>> {
    match t {
        Some(t) => Ok(Some(t.f32s()?)),
        None => Ok(None),
    }
}

// ------------------------------------------------------------------------------------------------ Conv

/// Output channels computed together (they share every load of the input).
const MB: usize = 4;
/// Output columns computed together.
const NB: usize = 8;

struct Plan<'a> {
    /// The zero-padded input `[N, C, hp, wp]`.
    xp: &'a [f32],
    w: &'a [f32],
    bias: Option<&'a [f32]>,
    c: usize,
    cg: usize,
    kh: usize,
    kw: usize,
    hp: usize,
    wp: usize,
    oh: usize,
    ow: usize,
    stride: [usize; 2],
    /// The dilation the taps use (the planted defects change it).
    tap_dil: [usize; 2],
}

/// `NBW` output columns of one output row for the (up to) four channels of a block: every accumulator starts at the bias and receives its taps
/// in the fixed order `(input channel, kernel row, kernel column)`.
#[inline(always)]
fn block<const NBW: usize>(p: &Plan, xbase: usize, wpk: &[f32], bias: &[f32; MB], oh: usize, ow0: usize, mc: usize, out: &mut [f32]) {
    let mut acc = [[0f32; NBW]; MB];
    for j in 0..MB {
        acc[j] = [bias[j]; NBW];
    }
    let (sh, sw) = (p.stride[0], p.stride[1]);
    let (dh, dw) = (p.tap_dil[0], p.tap_dil[1]);
    for cl in 0..p.cg {
        for kh in 0..p.kh {
            let row = xbase + (cl * p.hp + oh * sh + kh * dh) * p.wp + ow0 * sw;
            for kw in 0..p.kw {
                let off = row + kw * dw;
                let wv = &wpk[((cl * p.kh + kh) * p.kw + kw) * MB..][..MB];
                let mut xv = [0f32; NBW];
                if sw == 1 {
                    xv.copy_from_slice(&p.xp[off..off + NBW]);
                } else {
                    for l in 0..NBW {
                        xv[l] = p.xp[off + l * sw];
                    }
                }
                for j in 0..MB {
                    let wj = wv[j];
                    for l in 0..NBW {
                        acc[j][l] += wj * xv[l];
                    }
                }
            }
        }
    }
    let plane = p.oh * p.ow;
    for j in 0..mc {
        let o = j * plane + oh * p.ow + ow0;
        out[o..o + NBW].copy_from_slice(&acc[j]);
    }
}

/// `conv_task` compiled for AVX2: the same Rust code, so the same bits (a70).
///
/// # Safety
/// The processor must have AVX2 (`mm_fast::wide_cpu`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn conv_task_avx2(p: &Plan, ni: usize, g: usize, m0: usize, mc: usize, out: &mut [f32]) {
    conv_task_body(p, ni, g, m0, mc, out)
}

fn conv_task(p: &Plan, ni: usize, g: usize, m0: usize, mc: usize, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if super::mm_fast::wide_cpu() {
        // SAFETY: the processor was checked
        unsafe { conv_task_avx2(p, ni, g, m0, mc, out) };
        return;
    }
    conv_task_body(p, ni, g, m0, mc, out)
}

/// One task: the output channels `m0 .. m0 + mc` (`mc <= 4`, all in group `g`) of batch item `ni`; `out` is their `mc * oh * ow` values.
#[inline(always)]
fn conv_task_body(p: &Plan, ni: usize, g: usize, m0: usize, mc: usize, out: &mut [f32]) {
    let taps = p.cg * p.kh * p.kw;
    // the weights of the block side by side: [tap][channel]; a missing channel has zero weights and its output is dropped
    let mut wpk = vec![0f32; taps * MB];
    for j in 0..mc {
        let src = &p.w[(m0 + j) * taps..(m0 + j + 1) * taps];
        for (t, &v) in src.iter().enumerate() {
            wpk[t * MB + j] = v;
        }
    }
    let mut bias = [0f32; MB];
    if let Some(b) = p.bias {
        if !plant(10) {
            for j in 0..mc {
                bias[j] = b[m0 + j];
            }
        }
    }
    // planted: every group reads the first input channels
    let cbase = if plant(3) { 0 } else { g * p.cg };
    let xbase = (ni * p.c + cbase) * p.hp * p.wp;
    for oh in 0..p.oh {
        let mut ow0 = 0;
        while ow0 + NB <= p.ow {
            block::<NB>(p, xbase, &wpk, &bias, oh, ow0, mc, out);
            ow0 += NB;
        }
        while ow0 < p.ow {
            block::<1>(p, xbase, &wpk, &bias, oh, ow0, mc, out);
            ow0 += 1;
        }
    }
}

fn nonzero(dims: &[usize], what: &str) -> R<()> {
    if dims.iter().any(|&d| d == 0) {
        return Err(format!("onnx: {what}: no dimension may be zero"));
    }
    Ok(())
}

/// ONNX `Conv` in two dimensions. `x` is `[N, C, H, W]`, `w` is `[M, C/group, KH, KW]`, `pads` is `[top, left, bottom, right]`; the result is
/// `[N, M, OH, OW]` with `OH = (H + top + bottom - dil_h*(KH-1) - 1) / stride_h + 1` (the same for the width).
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv2d(
    x: &[f32],
    xs: [usize; 4],
    w: &[f32],
    ws: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    dil: [usize; 2],
    pads: [usize; 4],
    group: usize,
) -> R<(Vec<f32>, [usize; 4])> {
    let [n, c, h, wd] = xs;
    let [m, cg, kh, kw] = ws;
    nonzero(&xs, "Conv input")?;
    nonzero(&ws, "Conv weights")?;
    if stride.iter().any(|&s| s == 0) || dil.iter().any(|&d| d == 0) || group == 0 {
        return Err("onnx: Conv: strides, dilations and group must be at least 1".to_string());
    }
    if c % group != 0 || m % group != 0 || cg.checked_mul(group) != Some(c) {
        return Err(format!("onnx: Conv: the weights have {cg} input channels per group, the input has {c} channels in {group} groups"));
    }
    if checked_numel(&xs)? != x.len() {
        return Err("onnx: Conv: the input length does not match its shape".to_string());
    }
    if checked_numel(&ws)? != w.len() {
        return Err("onnx: Conv: the weight length does not match its shape".to_string());
    }
    if bias.is_some_and(|b| b.len() != m) {
        return Err("onnx: Conv: the bias must have one value per output channel".to_string());
    }
    let [pt, pl, pb, pr] = pads;
    let span_h = dil[0].saturating_mul(kh - 1).saturating_add(1);
    let span_w = dil[1].saturating_mul(kw - 1).saturating_add(1);
    let hp = h + pt + pb;
    let wp = wd + pl + pr;
    if hp < span_h || wp < span_w {
        return Err("onnx: Conv: the kernel is larger than the padded input".to_string());
    }
    let oh = (hp - span_h) / stride[0] + 1;
    let ow = (wp - span_w) / stride[1] + 1;
    let total = checked_numel(&[n, m, oh, ow])?;
    check_bytes(total, 4)?;
    check_bytes(checked_numel(&[n, c, hp, wp])?, 4)?;
    // the padded input, built once and shared by every task
    let top = if plant(1) && pt > 0 { pt - 1 } else { pt };
    let mut xp = vec![0f32; n * c * hp * wp];
    xp.par_chunks_mut(hp * wp).zip(x.par_chunks(h * wd)).for_each(|(dst, src)| {
        for y in 0..h {
            let d0 = (y + top) * wp + pl;
            dst[d0..d0 + wd].copy_from_slice(&src[y * wd..(y + 1) * wd]);
        }
    });
    // the dilation of the taps (planted: ignored, or the stride in its place)
    let tap_dil = if plant(2) {
        [1, 1]
    } else if plant(9) {
        [if stride[0] <= dil[0] { stride[0] } else { dil[0] }, if stride[1] <= dil[1] { stride[1] } else { dil[1] }]
    } else {
        dil
    };
    let plan = Plan { xp: &xp, w, bias, c, cg, kh, kw, hp, wp, oh, ow, stride, tap_dil };
    let mg = m / group;
    let mut tasks: Vec<(usize, usize, usize, usize)> = Vec::new();
    for ni in 0..n {
        for g in 0..group {
            let mut j = 0;
            while j < mg {
                let mc = (mg - j).min(MB);
                tasks.push((ni, g, g * mg + j, mc));
                j += mc;
            }
        }
    }
    let mut out = vec![0f32; total];
    {
        let mut pieces: Vec<((usize, usize, usize, usize), &mut [f32])> = Vec::with_capacity(tasks.len());
        let mut rest: &mut [f32] = &mut out;
        for t in tasks {
            let r = std::mem::take(&mut rest);
            let (head, tail) = r.split_at_mut(t.3 * oh * ow);
            pieces.push((t, head));
            rest = tail;
        }
        pieces.into_par_iter().for_each(|((ni, g, m0, mc), o)| conv_task(&plan, ni, g, m0, mc, o));
    }
    Ok((out, [n, m, oh, ow]))
}

/// A slow, obvious version of `conv2d` in f32 (one loop per element, the same order of the sum). The tests compare against their own f64
/// reference; this one is for ad-hoc checks (for example `conv2d_tests::a56_conv2d_speed_64_to_64_on_256` could be compared with it).
#[cfg(test)]
#[allow(clippy::too_many_arguments, dead_code)]
pub(crate) fn conv2d_reference(
    x: &[f32],
    xs: [usize; 4],
    w: &[f32],
    ws: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    dil: [usize; 2],
    pads: [usize; 4],
    group: usize,
) -> (Vec<f32>, [usize; 4]) {
    let [n, c, h, wd] = xs;
    let [m, cg, kh, kw] = ws;
    let hp = h + pads[0] + pads[2];
    let wp = wd + pads[1] + pads[3];
    let oh = (hp - (dil[0] * (kh - 1) + 1)) / stride[0] + 1;
    let ow = (wp - (dil[1] * (kw - 1) + 1)) / stride[1] + 1;
    let mg = m / group;
    let mut out = vec![0f32; n * m * oh * ow];
    for ni in 0..n {
        for o in 0..m {
            let g = o / mg;
            for y in 0..oh {
                for xx in 0..ow {
                    let mut s = bias.map_or(0.0, |b| b[o]);
                    for cl in 0..cg {
                        for a in 0..kh {
                            for b in 0..kw {
                                let iy = (y * stride[0] + a * dil[0]) as isize - pads[0] as isize;
                                let ix = (xx * stride[1] + b * dil[1]) as isize - pads[1] as isize;
                                if iy < 0 || ix < 0 || iy >= h as isize || ix >= wd as isize {
                                    continue;
                                }
                                let xv = x[((ni * c + g * cg + cl) * h + iy as usize) * wd + ix as usize];
                                s += w[((o * cg + cl) * kh + a) * kw + b] * xv;
                            }
                        }
                    }
                    out[((ni * m + o) * oh + y) * ow + xx] = s;
                }
            }
        }
    }
    (out, [n, m, oh, ow])
}

/// `Conv` of the executor: a tensor of rank 4 takes the 2-D path, the others the 1-D path of `wire.rs`.
pub(crate) fn conv_any(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    if need(ins, 0, "Conv")?.shape.len() == 4 {
        conv(node, ins)
    } else {
        wire::conv(node, ins)
    }
}

/// `ConvTranspose` of the executor: rank 4 takes the 2-D path, the others the 1-D path.
pub(crate) fn conv_transpose_any(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    if need(ins, 0, "ConvTranspose")?.shape.len() == 4 {
        conv_transpose(node, ins)
    } else {
        wire::conv_transpose(node, ins)
    }
}

fn kernel_check(node: &Node, w: &Tensor) -> R<()> {
    if let Some(ks) = node.ints("kernel_shape")? {
        if ks.len() != 2 || ks[0] != w.shape[2] as i64 || ks[1] != w.shape[3] as i64 {
            return Err(format!("onnx: {}: kernel_shape does not match the weights", node.op));
        }
    }
    Ok(())
}

fn group_of(node: &Node) -> R<usize> {
    usize::try_from(node.int("group", 1)?).map_err(|_| format!("onnx: {} has a bad group", node.op))
}

/// The node `Conv` on a tensor of rank 4.
pub(crate) fn conv(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "Conv")?;
    let w = need(ins, 1, "Conv")?;
    if x.shape.len() != 4 || w.shape.len() != 4 {
        return Err("onnx: 2-D Conv needs the input [N, C, H, W] and the weights [M, C/group, KH, KW]".to_string());
    }
    kernel_check(node, w)?;
    let stride = pair(node, "strides", 1, 1)?;
    let dil = pair(node, "dilations", 1, 1)?;
    let k_eff = [dil[0].saturating_mul(w.shape[2].saturating_sub(1)).saturating_add(1), dil[1].saturating_mul(w.shape[3].saturating_sub(1)).saturating_add(1)];
    let pads = resolve_pads(node, [x.shape[2], x.shape[3]], k_eff, stride)?;
    let bias = opt_f32(opt(ins, 2))?;
    let (out, sh) = conv2d(x.f32s()?, [x.shape[0], x.shape[1], x.shape[2], x.shape[3]], w.f32s()?, [w.shape[0], w.shape[1], w.shape[2], w.shape[3]], bias, stride, dil, pads, group_of(node)?)?;
    Tensor::new(sh.to_vec(), TensorData::F32(out))
}

// ------------------------------------------------------------------------------------------------ ConvTranspose

/// The positions `i` of an axis of `len_in` cells with `0 <= i * stride + off < len_out`, as a half-open range.
pub(crate) fn span(off: isize, len_in: usize, stride: usize, len_out: usize) -> (usize, usize) {
    let lo = if off >= 0 { 0 } else { ((-off) as usize).div_ceil(stride) };
    let top = len_out as isize - 1 - off;
    let hi = if top < 0 { 0 } else { (top as usize) / stride + 1 };
    (lo, hi.min(len_in))
}

/// One output plane of `conv_transpose2d` with a column stride above 1 (a70). The columns of one kernel column all have the same remainder by the
/// stride, so a row is kept as `stride` runs of neighbours (`row[phase][column / stride]`) while the sums are made and is woven together at the
/// end: the inner loop adds two plain runs. Every output element gets the same terms in the same order as the direct loop, so the same bits.
#[allow(clippy::too_many_arguments)]
fn strided_plane<'a>(
    plane: &mut [f32],
    [oh, ow]: [usize; 2],
    [h, wd]: [usize; 2],
    [kh, kw]: [usize; 2],
    stride: [usize; 2],
    dil: [usize; 2],
    [pt, pl]: [isize; 2],
    bias: f32,
    channels: std::ops::Range<usize>,
    x_of: impl Fn(usize) -> &'a [f32],
    w_of: impl Fn(usize) -> &'a [f32],
) {
    let sw = stride[1];
    let run = ow.div_ceil(sw);
    let mut tmp = vec![bias; oh * sw * run];
    // the kernel columns that touch the output: their weight index, the first and last input column, the phase and the first cell of the run
    let cols: Vec<(usize, usize, usize, usize, usize)> = (0..kw)
        .filter_map(|b| {
            let off = (b * dil[1]) as isize - pl;
            let (lo, hi) = span(off, wd, sw, ow);
            if lo >= hi {
                return None;
            }
            let pos = ((lo * sw) as isize + off) as usize;
            let phase = if super::ops_seg::plant70(15) { b % sw } else { pos % sw }; // planted: the padding is forgotten in the phase
            Some((b, lo, hi, phase, pos / sw))
        })
        .collect();
    for ci in channels {
        let (xp, wk) = (x_of(ci), w_of(ci));
        for ih in 0..h {
            let xrow = &xp[ih * wd..(ih + 1) * wd];
            for a in 0..kh {
                let y = (ih * stride[0] + a * dil[0]) as isize - pt;
                if y < 0 || y >= oh as isize {
                    continue;
                }
                let base = y as usize * sw * run;
                for &(b, lo, hi, phase, first) in &cols {
                    let wv = wk[a * kw + b];
                    let at = base + phase * run + first;
                    for (ov, &xv) in tmp[at..at + (hi - lo)].iter_mut().zip(&xrow[lo..hi]) {
                        *ov += wv * xv;
                    }
                }
            }
        }
    }
    for (y, orow) in plane.chunks_mut(ow).enumerate() {
        let base = y * sw * run;
        for (px, o) in orow.iter_mut().enumerate() {
            *o = tmp[base + (px % sw) * run + px / sw];
        }
    }
}

/// ONNX `ConvTranspose` in two dimensions. `x` is `[N, C, H, W]`, `w` is `[C, M/group, KH, KW]`, the result is `[N, M, OH, OW]` with
/// `OH = stride_h*(H-1) + output_padding_h + dil_h*(KH-1) + 1 - top - bottom` (the same for the width). Every output element receives its
/// contributions in the order (input channel, input row, kernel row, input column or kernel column), whatever the number of threads.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_transpose2d(
    x: &[f32],
    xs: [usize; 4],
    w: &[f32],
    ws: [usize; 4],
    bias: Option<&[f32]>,
    stride: [usize; 2],
    dil: [usize; 2],
    pads: [usize; 4],
    out_pad: [usize; 2],
    group: usize,
) -> R<(Vec<f32>, [usize; 4])> {
    let [n, c, h, wd] = xs;
    let [wc, mg, kh, kw] = ws;
    nonzero(&xs, "ConvTranspose input")?;
    nonzero(&ws, "ConvTranspose weights")?;
    if stride.iter().any(|&s| s == 0) || dil.iter().any(|&d| d == 0) || group == 0 {
        return Err("onnx: ConvTranspose: strides, dilations and group must be at least 1".to_string());
    }
    if wc != c || c % group != 0 {
        return Err("onnx: ConvTranspose: the weights must have one row per input channel and the group must divide the channels".to_string());
    }
    if checked_numel(&xs)? != x.len() || checked_numel(&ws)? != w.len() {
        return Err("onnx: ConvTranspose: a tensor length does not match its shape".to_string());
    }
    let m = mg.checked_mul(group).ok_or_else(|| "onnx: ConvTranspose: too many channels".to_string())?;
    if bias.is_some_and(|b| b.len() != m) {
        return Err("onnx: ConvTranspose: the bias must have one value per output channel".to_string());
    }
    let op = if plant(13) { [0, 0] } else { out_pad };
    let full_h = (h - 1) as u128 * stride[0] as u128 + op[0] as u128 + (kh as u128 - 1) * dil[0] as u128 + 1;
    let full_w = (wd - 1) as u128 * stride[1] as u128 + op[1] as u128 + (kw as u128 - 1) * dil[1] as u128 + 1;
    let cut_h = pads[0] as u128 + pads[2] as u128;
    let cut_w = pads[1] as u128 + pads[3] as u128;
    if full_h <= cut_h || full_w <= cut_w {
        return Err("onnx: ConvTranspose: the padding removes the whole output".to_string());
    }
    let oh = usize::try_from(full_h - cut_h).map_err(|_| "onnx: ConvTranspose: the output is too large".to_string())?;
    let ow = usize::try_from(full_w - cut_w).map_err(|_| "onnx: ConvTranspose: the output is too large".to_string())?;
    let total = checked_numel(&[n, m, oh, ow])?;
    check_bytes(total, 4)?;
    let cin_g = c / group;
    let (pt, pl) = (pads[0] as isize, pads[1] as isize);
    let mut out = vec![0f32; total];
    out.par_chunks_mut(oh * ow).enumerate().for_each(|(idx, plane)| {
        let ni = idx / m;
        let o = idx % m;
        let g = o / mg;
        let ml = o % mg;
        if stride[1] > 1 {
            let wo = |ci: usize| &w[(ci * mg + ml) * kh * kw..(ci * mg + ml + 1) * kh * kw];
            let xo = |ci: usize| &x[(ni * c + ci) * h * wd..(ni * c + ci + 1) * h * wd];
            strided_plane(plane, [oh, ow], [h, wd], [kh, kw], stride, dil, [pt, pl], bias.map_or(0.0, |b| b[o]), g * cin_g..(g + 1) * cin_g, xo, wo);
            return;
        }
        if let Some(b) = bias {
            plane.fill(b[o]);
        }
        for cl in 0..cin_g {
            let ci = g * cin_g + cl;
            let xplane = &x[(ni * c + ci) * h * wd..(ni * c + ci + 1) * h * wd];
            let wk = &w[(ci * mg + ml) * kh * kw..(ci * mg + ml + 1) * kh * kw];
            for ih in 0..h {
                let xrow = &xplane[ih * wd..(ih + 1) * wd];
                for a in 0..kh {
                    let y = (ih * stride[0] + a * dil[0]) as isize - pt;
                    if y < 0 || y >= oh as isize {
                        continue;
                    }
                    let orow = &mut plane[y as usize * ow..(y as usize + 1) * ow];
                    for b in 0..kw {
                        let wv = wk[a * kw + b];
                        let off = (b * dil[1]) as isize - pl;
                        let (lo, hi) = span(off, wd, stride[1], ow);
                        if lo >= hi {
                            continue;
                        }
                        let start = (lo as isize + off) as usize;
                        for (ov, &xv) in orow[start..start + (hi - lo)].iter_mut().zip(&xrow[lo..hi]) {
                            *ov += wv * xv;
                        }
                    }
                }
            }
        }
    });
    Ok((out, [n, m, oh, ow]))
}

/// The node `ConvTranspose` on a tensor of rank 4.
pub(crate) fn conv_transpose(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "ConvTranspose")?;
    let w = need(ins, 1, "ConvTranspose")?;
    if x.shape.len() != 4 || w.shape.len() != 4 {
        return Err("onnx: 2-D ConvTranspose needs the input [N, C, H, W] and the weights [C, M/group, KH, KW]".to_string());
    }
    kernel_check(node, w)?;
    let stride = pair(node, "strides", 1, 1)?;
    let dil = pair(node, "dilations", 1, 1)?;
    let out_pad = pair(node, "output_padding", 0, 0)?;
    let k_eff = [dil[0].saturating_mul(w.shape[2] - 1).saturating_add(1), dil[1].saturating_mul(w.shape[3] - 1).saturating_add(1)];
    let inn = [x.shape[2], x.shape[3]];
    let auto = node.string("auto_pad", "NOTSET")?;
    let want: Option<[usize; 2]> = match node.ints("output_shape")? {
        Some(l) => {
            if l.len() != 2 || l.iter().any(|&v| v <= 0 || v > MAX_ATTR) {
                return Err("onnx: ConvTranspose: output_shape needs two positive values".to_string());
            }
            Some([l[0] as usize, l[1] as usize])
        }
        None => None,
    };
    let want = match (&auto[..], want) {
        (_, Some(s)) => Some(s),
        ("SAME_UPPER" | "SAME_LOWER", None) => Some([inn[0] * stride[0], inn[1] * stride[1]]),
        _ => None,
    };
    let pads: [usize; 4] = match want {
        Some(os) => {
            // total_padding = stride*(in-1) + output_padding + k_eff - output_shape; SAME_UPPER puts the smaller half at the beginning
            let mut tot = [0usize; 2];
            for i in 0..2 {
                let full = stride[i] * (inn[i] - 1) + out_pad[i] + k_eff[i];
                if full < os[i] {
                    return Err("onnx: ConvTranspose: output_shape is larger than the operator can give".to_string());
                }
                tot[i] = full - os[i];
            }
            let upper = auto == "SAME_UPPER";
            let side = |t: usize| if upper { (t / 2, t - t / 2) } else { (t - t / 2, t / 2) };
            let (t, b) = side(tot[0]);
            let (l, r) = side(tot[1]);
            [t, l, b, r]
        }
        None => match auto.as_str() {
            "NOTSET" => pads_attr(node)?.unwrap_or([0; 4]),
            "VALID" => [0; 4],
            other => return Err(format!("onnx: ConvTranspose: auto_pad {other} is not supported")),
        },
    };
    let bias = opt_f32(opt(ins, 2))?;
    let (out, sh) = conv_transpose2d(
        x.f32s()?,
        [x.shape[0], x.shape[1], x.shape[2], x.shape[3]],
        w.f32s()?,
        [w.shape[0], w.shape[1], w.shape[2], w.shape[3]],
        bias,
        stride,
        dil,
        pads,
        out_pad,
        group_of(node)?,
    )?;
    Tensor::new(sh.to_vec(), TensorData::F32(out))
}
