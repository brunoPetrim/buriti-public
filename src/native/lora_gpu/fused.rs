//! A70-GPUTRAIN: the faster training program (the plan of `docs/studies-2026-12-28/139-gpu-training.md`) and the pure rules around it.
//!
//! What changes against the plain program of `ops.rs`, per layer: the frozen product, the bias and the LoRA part of a matrix are ONE step in each
//! direction (`Proj`, `Back`), the two products with only `rank` output columns have a kernel of their own (`Rank`) and so have the gradients
//! (`Grad`); `x A^T` is kept from the forward; the residual sums are one step; the second forward stops before the last projection, whose output
//! nobody reads; the last layer has no second forward, because its tape is still in the scratch; the first layer computes no gradient of its input,
//! because the embedding is not trained. 124 steps per layer become 80, 60 for the last layer and 75 for the first. The math is the same; only the order of some sums
//! changes, in the shader and in its mirror alike.
//!
//! Planted bugs (tests only, `BURITI_PLANT_A70_GPUTRAIN=<n>` or `set_plant70(n)`, a thread-local): 1 the second forward stops before keeping `x A^T` of the
//! last matrix, 2 the first gradient of a buffer is added to what the layer before left there, 3 the forward forgets the bias, 4 no layer gets
//! its second forward, 5 the cost limit of a submission is ignored, 6 a slower kernel wins, 7 no layer computes the gradient of its input,
//! 8 an architecture the program does not cover is accepted, 9 a kept program is reused for other buffers, 10 the scale is lost in `dH`,
//! 11 a width or a rank that is not a multiple of four is accepted.

#![allow(dead_code)]

use super::mirror;
use super::ops::{copy, zero, Dims, Layout, Op, M_D, M_G, M_K, M_O, M_Q, M_U, M_V};
use std::ops::Range;

#[cfg(test)]
thread_local! {
    static PLANT70: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
pub fn set_plant70(n: u32) {
    PLANT70.with(|c| c.set(n));
}
#[cfg(test)]
pub fn plant70(n: u32) -> bool {
    PLANT70.with(|c| c.get()) == n
}
#[cfg(not(test))]
#[inline(always)]
pub fn plant70(_n: u32) -> bool {
    false
}

/// The kernels read whole vectors: every side of a matrix and the rank have to be multiples of 4 (the rank is chosen by the person, 1 to 64).
pub fn fusable(d: &Dims) -> Result<(), String> {
    for (v, what) in [(d.d, "the model width"), (d.qd(), "the query width"), (d.kvd(), "the key and value width"), (d.ff, "the feed-forward width"), (d.r, "the LoRA rank")] {
        if (v == 0 || v % 4 != 0) && !plant70(11) {
            return Err(format!("{what} ({v}) is not a multiple of 4"));
        }
    }
    Ok(())
}

/// `h_i = x A^T`, kept for the backward.
fn keep_h(lay: &Layout, li: usize, i: usize, x: usize, t: usize, o: &mut Vec<Op>) {
    let (inn, _) = lay.dims.io(i);
    o.push(Op::Rank { x, a: lay.layers[li].a[i], h: lay.s.hs[i], t, r: lay.dims.r, k: inn, alpha: 1.0 });
}

fn proj(lay: &Layout, li: usize, i: usize, x: usize, y: usize, t: usize, o: &mut Vec<Op>) {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let (inn, out) = c.io(i);
    let bias = match i {
        _ if plant70(3) => None,
        M_Q => l.bq,
        M_K => l.bk,
        M_V => l.bv,
        _ => None,
    };
    keep_h(lay, li, i, x, t, o);
    o.push(Op::Proj { x, w: l.w[i], h: lay.s.hs[i], bt: l.bt[i], bias, y, t, n: out, k: inn, r: c.r, scale: c.scale });
}

/// Forward of layer `li`. `xout = None`: only the tape is wanted (the second forward), so the last projection and the sum after it are left out.
pub fn layer_fwd(lay: &Layout, li: usize, xin: usize, xout: Option<usize>, t: usize) -> Vec<Op> {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let s = &lay.s;
    let (d, ff, hd) = (c.d, c.ff, c.hd);
    let mut o: Vec<Op> = Vec::new();
    o.push(Op::RmsFwd { x: xin, w: l.attn_norm, y: s.n1, rstd: s.r1, n: d, rows: t, eps: c.eps });
    proj(lay, li, M_Q, s.n1, if c.qk_norm { s.q0 } else { s.qr }, t, &mut o);
    proj(lay, li, M_K, s.n1, if c.qk_norm { s.k0 } else { s.kr }, t, &mut o);
    proj(lay, li, M_V, s.n1, s.v, t, &mut o);
    if c.qk_norm {
        o.push(Op::RmsFwd { x: s.q0, w: l.q_norm.expect("q_norm"), y: s.qr, rstd: s.rq, n: hd, rows: t * c.nh, eps: c.eps });
        o.push(Op::RmsFwd { x: s.k0, w: l.k_norm.expect("k_norm"), y: s.kr, rstd: s.rk, n: hd, rows: t * c.nkv, eps: c.eps });
    }
    o.push(Op::Rope { x: s.qr, cs: s.cs, t, nheads: c.nh, hd, norm: c.rope_norm, inverse: false });
    o.push(Op::Rope { x: s.kr, cs: s.cs, t, nheads: c.nkv, hd, norm: c.rope_norm, inverse: false });
    o.push(Op::AttnFwd { q: s.qr, k: s.kr, v: s.v, ctx: s.ctx, mld: s.mld, t, nh: c.nh, nkv: c.nkv, hd });
    proj(lay, li, M_O, s.ctx, s.att, t, &mut o);
    o.push(Op::Add3 { a: xin, b: s.att, c: s.x1, n: t * d });
    o.push(Op::RmsFwd { x: s.x1, w: l.ffn_norm, y: s.n2, rstd: s.r2, n: d, rows: t, eps: c.eps });
    proj(lay, li, M_G, s.n2, s.g, t, &mut o);
    proj(lay, li, M_U, s.n2, s.u, t, &mut o);
    o.push(Op::SwigluFwd { g: s.g, u: s.u, a: s.a, n: t * ff });
    match xout {
        Some(xout) => {
            proj(lay, li, M_D, s.a, s.down, t, &mut o);
            o.push(Op::Add3 { a: s.x1, b: s.down, c: xout, n: t * d });
        }
        None if plant70(1) => {}
        None => keep_h(lay, li, M_D, s.a, t, &mut o),
    }
    o
}

/// Backward through matrix `i`: the gradients of its LoRA pair and, unless nobody needs it, the gradient `dx` of its input (`acc`: added).
#[allow(clippy::too_many_arguments)]
fn mat_bwd(lay: &Layout, li: usize, i: usize, x: usize, dy: usize, dx: Option<usize>, acc: bool, t: usize, o: &mut Vec<Op>) {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let s = &lay.s;
    let (inn, out) = c.io(i);
    let sb = if mirror::plant() == 9 { 1.0 } else { c.scale };
    let sh = if plant70(10) { 1.0 } else { c.scale };
    o.push(Op::Rank { x: dy, a: l.bt[i], h: s.dh, t, r: c.r, k: out, alpha: sh });
    o.push(Op::Grad { h: s.hs[i], d: dy, g: l.gbt[i], t, r: c.r, n: out, alpha: sb });
    o.push(Op::Grad { h: s.dh, d: x, g: l.ga[i], t, r: c.r, n: inn, alpha: 1.0 });
    if let Some(dx) = dx {
        o.push(Op::Back { dy, w: l.w[i], dh: s.dh, a: l.a[i], dx, t, n: inn, k: out, r: c.r, acc: acc || plant70(2) });
    }
}

/// Backward of layer `li` given the gradient `dy` of its output; the tape of the layer must be in the scratch. `dx = None`: the gradient of the
/// layer input is not wanted (the first layer).
pub fn layer_bwd(lay: &Layout, li: usize, xin: usize, dy: usize, dx: Option<usize>, t: usize) -> Vec<Op> {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let s = &lay.s;
    let (d, qd, kvd, ff, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.hd);
    let mut o: Vec<Op> = Vec::new();
    // MLP: x2 = x1 + down(a)
    mat_bwd(lay, li, M_D, s.a, dy, Some(s.d_a), false, t, &mut o);
    o.push(Op::SwigluBwd { g: s.g, u: s.u, da: s.d_a, dg: s.d_g, du: s.d_u, n: t * ff });
    mat_bwd(lay, li, M_G, s.n2, s.d_g, Some(s.d_n2), false, t, &mut o);
    mat_bwd(lay, li, M_U, s.n2, s.d_u, Some(s.d_n2), true, t, &mut o);
    o.push(copy(dy, s.d_x1, t * d));
    o.push(Op::RmsBwd { x: s.x1, w: l.ffn_norm, rstd: s.r2, dy: s.d_n2, dx: s.d_x1, n: d, rows: t });
    // attention: x1 = x0 + o(ctx)
    mat_bwd(lay, li, M_O, s.ctx, s.d_x1, Some(s.d_ctx), false, t, &mut o);
    o.push(Op::AttnD { dctx: s.d_ctx, ctx: s.ctx, mld: s.mld, t, nh: c.nh, hd });
    o.push(Op::AttnBwdQ { q: s.qr, k: s.kr, v: s.v, dctx: s.d_ctx, mld: s.mld, dq: s.dq, t, nh: c.nh, nkv: c.nkv, hd });
    o.push(Op::AttnBwdKv { q: s.qr, k: s.kr, v: s.v, dctx: s.d_ctx, mld: s.mld, dk: s.dk, dv: s.dv, t, nh: c.nh, nkv: c.nkv, hd });
    o.push(Op::Rope { x: s.dq, cs: s.cs, t, nheads: c.nh, hd, norm: c.rope_norm, inverse: true });
    o.push(Op::Rope { x: s.dk, cs: s.cs, t, nheads: c.nkv, hd, norm: c.rope_norm, inverse: true });
    let (dq_use, dk_use) = if c.qk_norm {
        o.push(zero(s.dq0, t * qd));
        o.push(Op::RmsBwd { x: s.q0, w: l.q_norm.expect("q_norm"), rstd: s.rq, dy: s.dq, dx: s.dq0, n: hd, rows: t * c.nh });
        o.push(zero(s.dk0, t * kvd));
        o.push(Op::RmsBwd { x: s.k0, w: l.k_norm.expect("k_norm"), rstd: s.rk, dy: s.dk, dx: s.dk0, n: hd, rows: t * c.nkv });
        (s.dq0, s.dk0)
    } else {
        (s.dq, s.dk)
    };
    let d_n1 = dx.map(|_| s.d_n1);
    mat_bwd(lay, li, M_Q, s.n1, dq_use, d_n1, false, t, &mut o);
    mat_bwd(lay, li, M_K, s.n1, dk_use, d_n1, true, t, &mut o);
    mat_bwd(lay, li, M_V, s.n1, s.dv, d_n1, true, t, &mut o);
    if let Some(dx) = dx {
        o.push(copy(s.d_x1, dx, t * d));
        o.push(Op::RmsBwd { x: xin, w: l.attn_norm, rstd: s.r1, dy: s.d_n1, dx, n: d, rows: t });
    }
    o
}

pub fn forward_program(lay: &Layout, t: usize) -> Vec<Vec<Op>> {
    (0..lay.nl).map(|li| layer_fwd(lay, li, lay.s.xs[li], Some(lay.s.xs[li + 1]), t)).collect()
}

/// Must run right after `forward_program` of the same sequence: the tape of the last layer is taken from there.
pub fn backward_program(lay: &Layout, t: usize) -> Vec<Vec<Op>> {
    let s = &lay.s;
    let (mut cur, mut oth) = (s.dya, s.dyb);
    let mut o = Vec::with_capacity(2 * lay.nl);
    for li in (0..lay.nl).rev() {
        if li + 1 < lay.nl && !plant70(4) {
            o.push(layer_fwd(lay, li, s.xs[li], None, t));
        }
        let dx = if li == 0 || plant70(7) { None } else { Some(oth) };
        o.push(layer_bwd(lay, li, s.xs[li], cur, dx, t));
        std::mem::swap(&mut cur, &mut oth);
    }
    o
}

// ---------------------------------------------------------------------------------------------------------------------
// Submissions
// ---------------------------------------------------------------------------------------------------------------------

/// Most multiply-adds of one submission. Windows resets a card whose submission takes about 2 s. The plain kernel makes about 10 G of them per second on
/// a GeForce 940MX (D424), so this is 0.4 s there; one step alone can cost more and then goes alone, as before.
pub const MAX_COST: u64 = 4_000_000_000;
/// Most steps of one submission: with a timer on every step it needs two of the 4096 queries of a set.
pub const MAX_STEPS: usize = 1000;

/// Cuts a list of steps into submissions, in order, none of them above the two limits (unless it is one step).
pub fn chunks(ops: &[Op], max_cost: u64) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let (mut from, mut sum) = (0usize, 0u64);
    for (i, op) in ops.iter().enumerate() {
        let c = op.cost();
        if i > from && ((sum + c > max_cost && !plant70(5)) || i - from >= MAX_STEPS) {
            out.push(from..i);
            from = i;
            sum = 0;
        }
        sum += c;
    }
    if from < ops.len() {
        out.push(from..ops.len());
    }
    out
}

/// What a kept list of bind groups depends on: the kernel and the buffers of every step (the sizes live in the parameters and the grids).
pub type Signature = Vec<(&'static str, Vec<usize>)>;

pub fn signature(ops: &[Op]) -> Signature {
    ops.iter().map(|o| (o.kernel(), o.bufs())).collect()
}

/// Whether bind groups made for `kept` serve `now`.
pub fn same_program(kept: &Signature, now: &Signature) -> bool {
    if plant70(9) {
        return kept.len() == now.len();
    }
    kept == now
}

// ---------------------------------------------------------------------------------------------------------------------
// The choice of the kernels
// ---------------------------------------------------------------------------------------------------------------------

/// Milliseconds of the forward and of the backward product.
pub type Pair = [f64; 2];

/// Which variant serves each direction, or `None` for the plain program. The program is one or the other as a whole, so the fastest variant of
/// each direction together have to beat the plain kernel by `min_gain`. A variant without a time (refused, or it failed) never wins.
pub fn decide(plain: Pair, tried: &[Option<Pair>], min_gain: f64) -> Option<[usize; 2]> {
    let good = |v: f64| v.is_finite() && v > 0.0;
    if !good(plain[0]) || !good(plain[1]) {
        return None;
    }
    let mut best: [Option<(usize, f64)>; 2] = [None, None];
    for (i, t) in tried.iter().enumerate() {
        let Some(t) = t else { continue };
        for dir in 0..2 {
            if good(t[dir]) && best[dir].is_none_or(|(_, b)| t[dir] < b) {
                best[dir] = Some((i, t[dir]));
            }
        }
    }
    let ((f, tf), (b, tb)) = (best[0]?, best[1]?);
    (tf + tb < (plain[0] + plain[1]) * (1.0 - min_gain) || plant70(6)).then_some([f, b])
}

// ---------------------------------------------------------------------------------------------------------------------
// The two shaders with a generated inner step
// ---------------------------------------------------------------------------------------------------------------------

/// `tile`: the inner step is a loop and the shared memory is cleared by wgpu, like the prefill kernel that won on the only card measured (D526).
/// `flat`: the step is written out (naga adds a bounds counter to loops) and the clear, which this kernel does not need, is off.
pub const VARIANTS: [&str; 2] = ["tile", "flat"];

/// The clear of the shared memory: only for the variant that keeps it.
pub fn zero_init(variant: &str) -> bool {
    variant == "tile"
}

fn inner(variant: &str, n: u32, body: impl Fn(&str) -> String) -> String {
    if variant == "tile" {
        return format!("        for (var g = 0u; g < {n}u; g = g + 1u) {{\n{}        }}\n", body("g"));
    }
    (0..n).map(|g| format!("        {{\n{}        }}\n", body(&format!("{g}u")))).collect()
}

fn assemble(src: &str, step: &str) -> String {
    src.replace("\r\n", "\n").replace("@STEP@\n", step)
}

pub fn proj_wgsl(variant: &str) -> String {
    let step = inner(variant, 4, |g| {
        let mut s = String::new();
        for j in 0..4u32 {
            s.push_str(&format!("            let x{j} = xt[{g} * 64u + {}u + lid.x];\n", j * 16));
        }
        for i in 0..4u32 {
            s.push_str(&format!("            let w{i} = wt[ws + {}u + {g}];\n", i * 4));
        }
        for j in 0..4u32 {
            s.push_str(&format!("            a{j} = a{j} + vec4<f32>(dot(w0, x{j}), dot(w1, x{j}), dot(w2, x{j}), dot(w3, x{j}));\n"));
        }
        s
    });
    assemble(include_str!("shaders/proj.wgsl"), &step)
}

pub fn back_wgsl(variant: &str) -> String {
    let step = inner(variant, 16, |g| {
        let mut s = format!("            let wk = wt[{g} * 16u + lid.x];\n            let dk = dt[{g} * 16u + lid.y];\n");
        for (j, lane) in ["x", "y", "z", "w"].iter().enumerate() {
            s.push_str(&format!("            a{j} = a{j} + dk.{lane} * wk;\n"));
        }
        s
    });
    assemble(include_str!("shaders/back.wgsl"), &step)
}
