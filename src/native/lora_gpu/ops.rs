//! A25-LORAGPU: the GPU training PROGRAM as data. One layer forward and one layer backward (with the LoRA pairs on the seven matrices, bias, optional
//! QK norm, RoPE, GQA attention, SwiGLU) are lists of `Op`s over numbered buffers. Two executors run the same list: `exec_mirror` (the CPU mirrors of
//! `mirror.rs`, in the normal test suite, compared with the CPU trainer) and `gpu_exec::GpuCtx::run_ops` (the WGSL kernels). Because the program is
//! built once and run by both, a test that passes on the mirror proves the dataflow that the GPU runs; only the kernels' own rounding is left to the GPU tests.
//!
//! Buffer table (`Layout`): the persistent buffers come first (frozen f32 weights, the LoRA pairs and their gradients, norms, biases), then the scratch
//! (tape of the layer being run, gradient work buffers, the layer-input checkpoints `xs`). All f32, row-major `[T, features]`.

#![allow(dead_code)]

use super::mirror;

pub const M_Q: usize = 0;
pub const M_K: usize = 1;
pub const M_V: usize = 2;
pub const M_O: usize = 3;
pub const M_G: usize = 4;
pub const M_U: usize = 5;
pub const M_D: usize = 6;

/// Shape and switches of the model (the fields of `Cfg` of `lora_p0` that the program needs) plus the LoRA rank and scale.
#[derive(Clone, Debug, PartialEq)]
pub struct Dims {
    pub d: usize,
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub ff: usize,
    pub eps: f32,
    pub rope_norm: bool,
    pub qk_norm: bool,
    pub bias: bool,
    pub r: usize,
    /// `alpha / rank`
    pub scale: f32,
}

impl Dims {
    pub fn qd(&self) -> usize {
        self.nh * self.hd
    }
    pub fn kvd(&self) -> usize {
        self.nkv * self.hd
    }
    /// (in, out) of the adaptable matrix `i`.
    pub fn io(&self, i: usize) -> (usize, usize) {
        match i {
            M_Q => (self.d, self.qd()),
            M_K | M_V => (self.d, self.kvd()),
            M_O => (self.qd(), self.d),
            M_G | M_U => (self.d, self.ff),
            _ => (self.ff, self.d),
        }
    }
}

#[derive(Clone, Debug)]
pub enum Op {
    Mm { mode: u32, a: usize, b: usize, c: usize, m: usize, n: usize, k: usize, alpha: f32, acc: bool },
    RmsFwd { x: usize, w: usize, y: usize, rstd: usize, n: usize, rows: usize, eps: f32 },
    RmsBwd { x: usize, w: usize, rstd: usize, dy: usize, dx: usize, n: usize, rows: usize },
    Rope { x: usize, cs: usize, t: usize, nheads: usize, hd: usize, norm: bool, inverse: bool },
    Bias { bias: usize, y: usize, n: usize, total: usize },
    AttnFwd { q: usize, k: usize, v: usize, ctx: usize, mld: usize, t: usize, nh: usize, nkv: usize, hd: usize },
    AttnD { dctx: usize, ctx: usize, mld: usize, t: usize, nh: usize, hd: usize },
    AttnBwdQ { q: usize, k: usize, v: usize, dctx: usize, mld: usize, dq: usize, t: usize, nh: usize, nkv: usize, hd: usize },
    AttnBwdKv { q: usize, k: usize, v: usize, dctx: usize, mld: usize, dk: usize, dv: usize, t: usize, nh: usize, nkv: usize, hd: usize },
    SwigluFwd { g: usize, u: usize, a: usize, n: usize },
    SwigluBwd { g: usize, u: usize, da: usize, dg: usize, du: usize, n: usize },
    /// op 0 zero, 1 copy, 2 add, 3 scaled copy
    Ew { op: u32, a: usize, c: usize, n: usize, alpha: f32 },
    /// `tg` and `mask` hold u32 values (as f32 bit patterns in the mirror's store)
    Ce { logits: usize, tg: usize, mask: usize, loss: usize, dl: usize, np: usize, v: usize, n_counted: u32 },
    Adam { w: usize, g: usize, m: usize, v: usize, n: usize, hp: mirror::AdamP },
    // --- the fused program (A70-GPUTRAIN, `fused.rs`); sizes and rank are multiples of 4 ---
    /// `Y[t, n] = X W^T (+ bias) (+ scale H BT)`, `W [n, k]`; `r = 0`: no LoRA part (`h` and `bt` are only bound)
    Proj { x: usize, w: usize, h: usize, bt: usize, bias: Option<usize>, y: usize, t: usize, n: usize, k: usize, r: usize, scale: f32 },
    /// `DX[t, n] (+)= DY W + DH A`, `W [k, n]`
    Back { dy: usize, w: usize, dh: usize, a: usize, dx: usize, t: usize, n: usize, k: usize, r: usize, acc: bool },
    /// `H[t, r] = alpha X A^T`, `A [r, k]`
    Rank { x: usize, a: usize, h: usize, t: usize, r: usize, k: usize, alpha: f32 },
    /// `G[r, n] += alpha H^T D`
    Grad { h: usize, d: usize, g: usize, t: usize, r: usize, n: usize, alpha: f32 },
    /// `c = a + b`
    Add3 { a: usize, b: usize, c: usize, n: usize },
}

/// How a kernel is dispatched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Work {
    /// one invocation per element (64 per workgroup)
    Elems(usize),
    /// one workgroup per row
    Rows(usize),
    /// 16 x 16 output tiles of an `m x n` product
    Tiles { m: usize, n: usize },
    /// a grid of `ceil(n / nb)` by `ceil(m / mb)` workgroups
    Blocks { m: usize, mb: usize, n: usize, nb: usize },
}

impl Op {
    pub fn kernel(&self) -> &'static str {
        match self {
            Op::Mm { .. } => "mm",
            Op::RmsFwd { .. } => "rms_fwd",
            Op::RmsBwd { .. } => "rms_bwd",
            Op::Rope { .. } => "rope",
            Op::Bias { .. } => "bias",
            Op::AttnFwd { .. } => "attn_fwd",
            Op::AttnD { .. } => "attn_d",
            Op::AttnBwdQ { .. } => "attn_bwd_q",
            Op::AttnBwdKv { .. } => "attn_bwd_kv",
            Op::SwigluFwd { .. } => "swiglu_fwd",
            Op::SwigluBwd { .. } => "swiglu_bwd",
            Op::Ew { .. } => "ew",
            Op::Ce { .. } => "ce",
            Op::Adam { .. } => "adam",
            Op::Proj { .. } => "proj",
            Op::Back { .. } => "back",
            Op::Rank { .. } => "rank",
            Op::Grad { .. } => "grad",
            Op::Add3 { .. } => "add3",
        }
    }

    /// The buffers bound to bindings 0.. (the parameter array is bound after them).
    pub fn bufs(&self) -> Vec<usize> {
        match *self {
            Op::Mm { a, b, c, .. } => vec![a, b, c],
            Op::RmsFwd { x, w, y, rstd, .. } => vec![x, w, y, rstd],
            Op::RmsBwd { x, w, rstd, dy, dx, .. } => vec![x, w, rstd, dy, dx],
            Op::Rope { x, cs, .. } => vec![x, cs],
            Op::Bias { bias, y, .. } => vec![bias, y],
            Op::AttnFwd { q, k, v, ctx, mld, .. } => vec![q, k, v, ctx, mld],
            Op::AttnD { dctx, ctx, mld, .. } => vec![dctx, ctx, mld],
            Op::AttnBwdQ { q, k, v, dctx, mld, dq, .. } => vec![q, k, v, dctx, mld, dq],
            Op::AttnBwdKv { q, k, v, dctx, mld, dk, dv, .. } => vec![q, k, v, dctx, mld, dk, dv],
            Op::SwigluFwd { g, u, a, .. } => vec![g, u, a],
            Op::SwigluBwd { g, u, da, dg, du, .. } => vec![g, u, da, dg, du],
            Op::Ew { a, c, .. } => vec![a, c],
            Op::Ce { logits, tg, mask, loss, dl, .. } => vec![logits, tg, mask, loss, dl],
            Op::Adam { w, g, m, v, .. } => vec![w, g, m, v],
            // without a bias the weights are bound in its place (every binding needs a buffer; both are read-only)
            Op::Proj { x, w, h, bt, bias, y, .. } => vec![x, w, h, bt, bias.unwrap_or(w), y],
            Op::Back { dy, w, dh, a, dx, .. } => vec![dy, w, dh, a, dx],
            Op::Rank { x, a, h, .. } => vec![x, a, h],
            Op::Grad { h, d, g, .. } => vec![h, d, g],
            Op::Add3 { a, b, c, .. } => vec![a, b, c],
        }
    }

    /// The parameter array the shader reads (`p`).
    pub fn params(&self) -> Vec<u32> {
        match *self {
            Op::Mm { mode, m, n, k, alpha, acc, .. } => vec![mode, m as u32, n as u32, k as u32, alpha.to_bits(), acc as u32],
            Op::RmsFwd { n, rows, eps, .. } => vec![n as u32, rows as u32, eps.to_bits()],
            Op::RmsBwd { n, rows, .. } => vec![n as u32, rows as u32],
            Op::Rope { t, nheads, hd, norm, inverse, .. } => vec![t as u32, nheads as u32, hd as u32, norm as u32, inverse as u32],
            Op::Bias { n, total, .. } => vec![n as u32, total as u32],
            Op::AttnFwd { t, nh, nkv, hd, .. } | Op::AttnBwdQ { t, nh, nkv, hd, .. } | Op::AttnBwdKv { t, nh, nkv, hd, .. } => {
                vec![t as u32, nh as u32, nkv as u32, hd as u32, (1.0 / (hd as f32).sqrt()).to_bits()]
            }
            Op::AttnD { t, nh, hd, .. } => vec![(t * nh) as u32, hd as u32],
            Op::SwigluFwd { n, .. } | Op::SwigluBwd { n, .. } => vec![n as u32],
            Op::Ew { op, n, alpha, .. } => vec![op, n as u32, alpha.to_bits()],
            Op::Ce { np, v, n_counted, .. } => vec![np as u32, v as u32, n_counted],
            Op::Adam { n, hp, .. } => vec![n as u32, hp.lr.to_bits(), hp.b1.to_bits(), hp.b2.to_bits(), hp.eps.to_bits(), hp.wd.to_bits(), hp.bc1.to_bits(), hp.bc2.to_bits(), hp.gscale.to_bits()],
            Op::Proj { bias, t, n, k, r, scale, .. } => vec![t as u32, n as u32, k as u32, r as u32, scale.to_bits(), bias.is_some() as u32],
            Op::Back { t, n, k, r, acc, .. } => vec![t as u32, n as u32, k as u32, r as u32, acc as u32],
            Op::Rank { t, r, k, alpha, .. } => vec![t as u32, r as u32, k as u32, alpha.to_bits()],
            Op::Grad { t, r, n, alpha, .. } => vec![t as u32, r as u32, n as u32, alpha.to_bits()],
            Op::Add3 { n, .. } => vec![n as u32],
        }
    }

    pub fn work(&self) -> Work {
        match *self {
            Op::Mm { m, n, .. } => Work::Tiles { m, n },
            Op::RmsFwd { rows, .. } | Op::RmsBwd { rows, .. } => Work::Rows(rows),
            Op::Rope { t, nheads, hd, .. } => Work::Elems(t * nheads * (hd / 2)),
            Op::Bias { total, .. } => Work::Elems(total),
            Op::AttnFwd { t, nh, .. } | Op::AttnBwdQ { t, nh, .. } => Work::Elems(t * nh),
            Op::AttnBwdKv { t, nkv, .. } => Work::Elems(t * nkv),
            Op::AttnD { t, nh, .. } => Work::Elems(t * nh),
            Op::SwigluFwd { n, .. } | Op::SwigluBwd { n, .. } | Op::Ew { n, .. } | Op::Adam { n, .. } => Work::Elems(n),
            Op::Ce { np, .. } => Work::Rows(np),
            Op::Proj { t, n, .. } | Op::Back { t, n, .. } => Work::Blocks { m: t, mb: 64, n, nb: 64 },
            Op::Rank { t, r, .. } => Work::Blocks { m: t, mb: 4, n: r, nb: 4 },
            Op::Grad { r, n, .. } => Work::Elems((r / 4) * (n / 4)),
            Op::Add3 { n, .. } => Work::Elems(n),
        }
    }

    /// Rough cost in multiply-adds, only to bound the time of one submission (`fused::chunks`). The attention kernels read their operands one by one,
    /// so their work counts eight times.
    pub fn cost(&self) -> u64 {
        let c = match *self {
            Op::Mm { m, n, k, .. } => m * n * k,
            Op::Proj { t, n, k, r, .. } | Op::Back { t, n, k, r, .. } => t * n * (k + r),
            Op::Rank { t, r, k, .. } => t * r * k,
            Op::Grad { t, r, n, .. } => t * r * n,
            Op::AttnFwd { t, nh, hd, .. } | Op::AttnBwdQ { t, nh, hd, .. } => 8 * 3 * t * t.div_ceil(2) * nh * hd,
            Op::AttnBwdKv { t, nh, hd, .. } => 8 * 4 * t * t.div_ceil(2) * nh * hd,
            Op::RmsFwd { n, rows, .. } | Op::RmsBwd { n, rows, .. } => 2 * n * rows,
            Op::Rope { t, nheads, hd, .. } | Op::AttnD { t, nh: nheads, hd, .. } => t * nheads * hd,
            Op::Bias { total, .. } => total,
            Op::Ce { np, v, .. } => 3 * np * v,
            Op::SwigluFwd { n, .. } | Op::SwigluBwd { n, .. } | Op::Ew { n, .. } | Op::Adam { n, .. } | Op::Add3 { n, .. } => n,
        };
        c as u64
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The buffer table
// ---------------------------------------------------------------------------------------------------------------------

/// Persistent buffers of one layer.
#[derive(Clone, Debug)]
pub struct LayerIds {
    /// frozen weights `[out, in]`
    pub w: [usize; 7],
    /// LoRA `A [r, in]` and `B^T [r, out]`, and their gradients
    pub a: [usize; 7],
    pub bt: [usize; 7],
    pub ga: [usize; 7],
    pub gbt: [usize; 7],
    pub attn_norm: usize,
    pub ffn_norm: usize,
    pub q_norm: Option<usize>,
    pub k_norm: Option<usize>,
    pub bq: Option<usize>,
    pub bk: Option<usize>,
    pub bv: Option<usize>,
}

/// Scratch buffers, shared by all layers (the tape of the layer that is running, the gradient work buffers, the layer-input checkpoints).
#[derive(Clone, Debug)]
pub struct Scratch {
    pub n1: usize,
    pub r1: usize,
    pub q0: usize,
    pub rq: usize,
    pub qr: usize,
    pub k0: usize,
    pub rk: usize,
    pub kr: usize,
    pub v: usize,
    pub ctx: usize,
    pub mld: usize,
    pub att: usize,
    pub x1: usize,
    pub n2: usize,
    pub r2: usize,
    pub g: usize,
    pub u: usize,
    pub a: usize,
    pub down: usize,
    pub h: usize,
    /// `x A^T` of each of the seven matrices, kept for the backward (the fused program)
    pub hs: [usize; 7],
    pub dh: usize,
    pub d_a: usize,
    pub d_g: usize,
    pub d_u: usize,
    pub d_n2: usize,
    pub d_x1: usize,
    pub d_ctx: usize,
    pub dq: usize,
    pub dq0: usize,
    pub dk: usize,
    pub dk0: usize,
    pub dv: usize,
    pub d_n1: usize,
    pub xtmp: usize,
    /// RoPE table `(sin, cos)` for positions `0..t_cap`
    pub cs: usize,
    /// ping-pong gradient of the layer output / input
    pub dya: usize,
    pub dyb: usize,
    /// layer inputs: `xs[l]` is the input of layer `l`, `xs[nl]` the output of the last one
    pub xs: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct Layout {
    pub dims: Dims,
    pub nl: usize,
    pub t_cap: usize,
    /// floats of every buffer; ids below `n_persist` are the persistent ones
    pub sizes: Vec<usize>,
    pub n_persist: usize,
    pub layers: Vec<LayerIds>,
    pub s: Scratch,
    /// which program runs: the one of `fused.rs` or the plain one of this file
    pub fused: bool,
}

fn add(sizes: &mut Vec<usize>, n: usize) -> usize {
    sizes.push(n.max(1));
    sizes.len() - 1
}

impl Layout {
    pub fn new(dims: &Dims, nl: usize, t_cap: usize) -> Layout {
        let c = dims;
        let (d, qd, kvd, ff, r, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.r, c.hd);
        let mut sz: Vec<usize> = Vec::new();
        let mut layers = Vec::with_capacity(nl);
        let dummy = add(&mut sz, 1);
        assert_eq!(dummy, DUMMY);
        for _ in 0..nl {
            let mut w = [0usize; 7];
            let mut a = [0usize; 7];
            let mut bt = [0usize; 7];
            let mut ga = [0usize; 7];
            let mut gbt = [0usize; 7];
            for i in 0..7 {
                let (inn, out) = c.io(i);
                w[i] = add(&mut sz, out * inn);
                a[i] = add(&mut sz, r * inn);
                bt[i] = add(&mut sz, r * out);
                ga[i] = add(&mut sz, r * inn);
                gbt[i] = add(&mut sz, r * out);
            }
            let attn_norm = add(&mut sz, d);
            let ffn_norm = add(&mut sz, d);
            let q_norm = if c.qk_norm { Some(add(&mut sz, hd)) } else { None };
            let k_norm = if c.qk_norm { Some(add(&mut sz, hd)) } else { None };
            let bq = if c.bias { Some(add(&mut sz, qd)) } else { None };
            let bk = if c.bias { Some(add(&mut sz, kvd)) } else { None };
            let bv = if c.bias { Some(add(&mut sz, kvd)) } else { None };
            layers.push(LayerIds { w, a, bt, ga, gbt, attn_norm, ffn_norm, q_norm, k_norm, bq, bk, bv });
        }
        let n_persist = sz.len();
        let t = t_cap;
        let (nh, nkv) = (c.nh, c.nkv);
        let qk = c.qk_norm;
        let s = Scratch {
            n1: add(&mut sz, t * d),
            r1: add(&mut sz, t),
            q0: add(&mut sz, if qk { t * qd } else { 1 }),
            rq: add(&mut sz, if qk { t * nh } else { 1 }),
            qr: add(&mut sz, t * qd),
            k0: add(&mut sz, if qk { t * kvd } else { 1 }),
            rk: add(&mut sz, if qk { t * nkv } else { 1 }),
            kr: add(&mut sz, t * kvd),
            v: add(&mut sz, t * kvd),
            ctx: add(&mut sz, t * qd),
            mld: add(&mut sz, t * nh * 3),
            att: add(&mut sz, t * d),
            x1: add(&mut sz, t * d),
            n2: add(&mut sz, t * d),
            r2: add(&mut sz, t),
            g: add(&mut sz, t * ff),
            u: add(&mut sz, t * ff),
            a: add(&mut sz, t * ff),
            down: add(&mut sz, t * d),
            h: add(&mut sz, t * r),
            hs: [(); 7].map(|_| add(&mut sz, t * r)),
            dh: add(&mut sz, t * r),
            d_a: add(&mut sz, t * ff),
            d_g: add(&mut sz, t * ff),
            d_u: add(&mut sz, t * ff),
            d_n2: add(&mut sz, t * d),
            d_x1: add(&mut sz, t * d),
            d_ctx: add(&mut sz, t * qd),
            dq: add(&mut sz, t * qd),
            dq0: add(&mut sz, if qk { t * qd } else { 1 }),
            dk: add(&mut sz, t * kvd),
            dk0: add(&mut sz, if qk { t * kvd } else { 1 }),
            dv: add(&mut sz, t * kvd),
            d_n1: add(&mut sz, t * d),
            xtmp: add(&mut sz, t * d),
            cs: add(&mut sz, t * (hd / 2) * 2),
            dya: add(&mut sz, t * d),
            dyb: add(&mut sz, t * d),
            xs: (0..=nl).map(|_| add(&mut sz, t * d)).collect(),
        };
        Layout { dims: c.clone(), nl, t_cap, sizes: sz, n_persist, layers, s, fused: false }
    }

    /// The same buffers with the program chosen (`fused` needs `fused::fusable`).
    pub fn with_program(dims: &Dims, nl: usize, t_cap: usize, fused: bool) -> Layout {
        Layout { fused, ..Layout::new(dims, nl, t_cap) }
    }

    /// The gradient buffers and their sizes, in the order of `flatten_params`.
    pub fn grads(&self) -> Vec<(usize, usize)> {
        let mut o = Vec::with_capacity(self.nl * 14);
        for l in &self.layers {
            for i in 0..7 {
                let (inn, out) = self.dims.io(i);
                o.push((l.ga[i], self.dims.r * inn));
                o.push((l.gbt[i], self.dims.r * out));
            }
        }
        o
    }

    /// Floats of the persistent part and of the scratch part.
    pub fn floats(&self) -> (usize, usize) {
        let p: usize = self.sizes[..self.n_persist].iter().sum();
        let s: usize = self.sizes[self.n_persist..].iter().sum();
        (p, s)
    }

    pub fn max_buffer(&self) -> usize {
        self.sizes.iter().copied().max().unwrap_or(0)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The program
// ---------------------------------------------------------------------------------------------------------------------

/// Id of the one-float buffer that is bound as the (unused) source of a zeroing op: a buffer must not be bound twice when one binding writes it.
pub const DUMMY: usize = 0;

pub(super) fn zero(c: usize, n: usize) -> Op {
    Op::Ew { op: 0, a: DUMMY, c, n, alpha: 0.0 }
}
pub(super) fn copy(a: usize, c: usize, n: usize) -> Op {
    Op::Ew { op: 1, a, c, n, alpha: 0.0 }
}
fn addto(a: usize, c: usize, n: usize) -> Op {
    Op::Ew { op: 2, a, c, n, alpha: 0.0 }
}

/// `y = x W^T (+ bias) (+ scale * (x A^T) B^T)` for the adapted matrix `i` of layer `li`, `t` rows.
fn proj(lay: &Layout, li: usize, i: usize, x: usize, y: usize, t: usize, ops: &mut Vec<Op>) {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let (inn, out) = c.io(i);
    ops.push(Op::Mm { mode: 0, a: x, b: l.w[i], c: y, m: t, n: out, k: inn, alpha: 1.0, acc: false });
    let bias = match i {
        M_Q => l.bq,
        M_K => l.bk,
        M_V => l.bv,
        _ => None,
    };
    if let Some(b) = bias {
        ops.push(Op::Bias { bias: b, y, n: out, total: t * out });
    }
    ops.push(Op::Mm { mode: 0, a: x, b: l.a[i], c: lay.s.h, m: t, n: c.r, k: inn, alpha: 1.0, acc: false });
    ops.push(Op::Mm { mode: 1, a: lay.s.h, b: l.bt[i], c: y, m: t, n: out, k: c.r, alpha: c.scale, acc: true });
}

/// Forward of layer `li` over `t` rows: reads `xin`, leaves the tape in the scratch and writes the layer output to `xout`.
pub fn layer_fwd(lay: &Layout, li: usize, xin: usize, xout: usize, t: usize) -> Vec<Op> {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let s = &lay.s;
    let (d, qd, kvd, ff, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.hd);
    let mut o: Vec<Op> = Vec::new();
    o.push(Op::RmsFwd { x: xin, w: l.attn_norm, y: s.n1, rstd: s.r1, n: d, rows: t, eps: c.eps });
    let qdst = if c.qk_norm { s.q0 } else { s.qr };
    let kdst = if c.qk_norm { s.k0 } else { s.kr };
    proj(lay, li, M_Q, s.n1, qdst, t, &mut o);
    proj(lay, li, M_K, s.n1, kdst, t, &mut o);
    proj(lay, li, M_V, s.n1, s.v, t, &mut o);
    if c.qk_norm {
        o.push(Op::RmsFwd { x: s.q0, w: l.q_norm.expect("q_norm"), y: s.qr, rstd: s.rq, n: hd, rows: t * c.nh, eps: c.eps });
        o.push(Op::RmsFwd { x: s.k0, w: l.k_norm.expect("k_norm"), y: s.kr, rstd: s.rk, n: hd, rows: t * c.nkv, eps: c.eps });
    }
    o.push(Op::Rope { x: s.qr, cs: s.cs, t, nheads: c.nh, hd, norm: c.rope_norm, inverse: false });
    o.push(Op::Rope { x: s.kr, cs: s.cs, t, nheads: c.nkv, hd, norm: c.rope_norm, inverse: false });
    o.push(Op::AttnFwd { q: s.qr, k: s.kr, v: s.v, ctx: s.ctx, mld: s.mld, t, nh: c.nh, nkv: c.nkv, hd });
    proj(lay, li, M_O, s.ctx, s.att, t, &mut o);
    o.push(copy(xin, s.x1, t * d));
    o.push(addto(s.att, s.x1, t * d));
    o.push(Op::RmsFwd { x: s.x1, w: l.ffn_norm, y: s.n2, rstd: s.r2, n: d, rows: t, eps: c.eps });
    proj(lay, li, M_G, s.n2, s.g, t, &mut o);
    proj(lay, li, M_U, s.n2, s.u, t, &mut o);
    o.push(Op::SwigluFwd { g: s.g, u: s.u, a: s.a, n: t * ff });
    proj(lay, li, M_D, s.a, s.down, t, &mut o);
    o.push(copy(s.x1, xout, t * d));
    o.push(addto(s.down, xout, t * d));
    let _ = (qd, kvd);
    o
}

/// `dx += dy W` through the frozen matrix `i` (`dy` is `[t, out]`, `dx` `[t, in]`).
fn bwd_x(lay: &Layout, li: usize, i: usize, dy: usize, dx: usize, t: usize, ops: &mut Vec<Op>) {
    let (inn, out) = lay.dims.io(i);
    ops.push(Op::Mm { mode: 1, a: dy, b: lay.layers[li].w[i], c: dx, m: t, n: inn, k: out, alpha: 1.0, acc: true });
}

/// The LoRA pair of matrix `i`: gradients into `ga`, `gbt` (accumulated) and `dx += dH A`. `x` is the input of the adapted matrix.
fn lora_bwd(lay: &Layout, li: usize, i: usize, x: usize, dy: usize, dx: usize, t: usize, ops: &mut Vec<Op>) {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let s = &lay.s;
    let (inn, out) = c.io(i);
    let sb = if mirror::plant() == 9 { 1.0 } else { c.scale };
    ops.push(Op::Mm { mode: 0, a: x, b: l.a[i], c: s.h, m: t, n: c.r, k: inn, alpha: 1.0, acc: false });
    ops.push(Op::Mm { mode: 0, a: dy, b: l.bt[i], c: s.dh, m: t, n: c.r, k: out, alpha: c.scale, acc: false });
    ops.push(Op::Mm { mode: 2, a: s.h, b: dy, c: l.gbt[i], m: c.r, n: out, k: t, alpha: sb, acc: true });
    ops.push(Op::Mm { mode: 2, a: s.dh, b: x, c: l.ga[i], m: c.r, n: inn, k: t, alpha: 1.0, acc: true });
    ops.push(Op::Mm { mode: 1, a: s.dh, b: l.a[i], c: dx, m: t, n: inn, k: c.r, alpha: 1.0, acc: true });
}

/// Backward of layer `li` over `t` rows given the gradient `dy` of its output; the tape must hold the forward of the same layer on `xin`
/// (run `layer_fwd` first). Writes the gradient of `xin` into `dx` and accumulates the LoRA gradients.
pub fn layer_bwd(lay: &Layout, li: usize, xin: usize, dy: usize, dx: usize, t: usize) -> Vec<Op> {
    let c = &lay.dims;
    let l = &lay.layers[li];
    let s = &lay.s;
    let (d, qd, kvd, ff, hd) = (c.d, c.qd(), c.kvd(), c.ff, c.hd);
    let mut o: Vec<Op> = Vec::new();
    // MLP: x2 = x1 + down(a)
    o.push(zero(s.d_a, t * ff));
    bwd_x(lay, li, M_D, dy, s.d_a, t, &mut o);
    lora_bwd(lay, li, M_D, s.a, dy, s.d_a, t, &mut o);
    o.push(Op::SwigluBwd { g: s.g, u: s.u, da: s.d_a, dg: s.d_g, du: s.d_u, n: t * ff });
    o.push(zero(s.d_n2, t * d));
    bwd_x(lay, li, M_G, s.d_g, s.d_n2, t, &mut o);
    lora_bwd(lay, li, M_G, s.n2, s.d_g, s.d_n2, t, &mut o);
    bwd_x(lay, li, M_U, s.d_u, s.d_n2, t, &mut o);
    lora_bwd(lay, li, M_U, s.n2, s.d_u, s.d_n2, t, &mut o);
    o.push(copy(dy, s.d_x1, t * d));
    o.push(Op::RmsBwd { x: s.x1, w: l.ffn_norm, rstd: s.r2, dy: s.d_n2, dx: s.d_x1, n: d, rows: t });
    // attention: x1 = x0 + o(ctx)
    o.push(zero(s.d_ctx, t * qd));
    bwd_x(lay, li, M_O, s.d_x1, s.d_ctx, t, &mut o);
    lora_bwd(lay, li, M_O, s.ctx, s.d_x1, s.d_ctx, t, &mut o);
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
    o.push(zero(s.d_n1, t * d));
    bwd_x(lay, li, M_Q, dq_use, s.d_n1, t, &mut o);
    lora_bwd(lay, li, M_Q, s.n1, dq_use, s.d_n1, t, &mut o);
    bwd_x(lay, li, M_K, dk_use, s.d_n1, t, &mut o);
    lora_bwd(lay, li, M_K, s.n1, dk_use, s.d_n1, t, &mut o);
    bwd_x(lay, li, M_V, s.dv, s.d_n1, t, &mut o);
    lora_bwd(lay, li, M_V, s.n1, s.dv, s.d_n1, t, &mut o);
    o.push(copy(s.d_x1, dx, t * d));
    o.push(Op::RmsBwd { x: xin, w: l.attn_norm, rstd: s.r1, dy: s.d_n1, dx, n: d, rows: t });
    o
}

/// Zeroes every gradient buffer (the start of a batch).
pub fn zero_grads(lay: &Layout) -> Vec<Op> {
    zero_ops(&lay.grads())
}

/// One zeroing step for each `(buffer, floats)`.
pub fn zero_ops(parts: &[(usize, usize)]) -> Vec<Op> {
    parts.iter().map(|&(id, n)| zero(id, n)).collect()
}

/// The forward of all layers over `t` rows, one list of steps per layer.
pub fn forward_program(lay: &Layout, t: usize) -> Vec<Vec<Op>> {
    if lay.fused {
        return super::fused::forward_program(lay, t);
    }
    (0..lay.nl).map(|li| layer_fwd(lay, li, lay.s.xs[li], lay.s.xs[li + 1], t)).collect()
}

/// The backward of all layers, from the gradient of the last output in `dya`: for each layer the forward again (its tape) and the backward.
pub fn backward_program(lay: &Layout, t: usize) -> Vec<Vec<Op>> {
    if lay.fused {
        return super::fused::backward_program(lay, t);
    }
    let s = &lay.s;
    let (mut cur, mut oth) = (s.dya, s.dyb);
    let mut o = Vec::with_capacity(2 * lay.nl);
    for li in (0..lay.nl).rev() {
        o.push(layer_fwd(lay, li, s.xs[li], s.xtmp, t));
        o.push(layer_bwd(lay, li, s.xs[li], cur, oth, t));
        std::mem::swap(&mut cur, &mut oth);
    }
    o
}

// ---------------------------------------------------------------------------------------------------------------------
// The CPU executor (the mirrors)
// ---------------------------------------------------------------------------------------------------------------------

fn bits(v: &[f32], n: usize) -> Vec<u32> {
    v[..n].iter().map(|x| x.to_bits()).collect()
}

/// Runs one op on a store of buffers (`Vec<f32>` per id) with the mirror kernels. An output buffer that is also an input panics (empty slice).
pub fn exec_one(op: &Op, st: &mut [Vec<f32>]) {
    match *op {
        Op::Mm { mode, a, b, c, m, n, k, alpha, acc } => {
            let mut co = std::mem::take(&mut st[c]);
            mirror::mm(mode, &st[a], &st[b], &mut co, m, n, k, alpha, acc);
            st[c] = co;
        }
        Op::RmsFwd { x, w, y, rstd, n, rows, eps } => {
            let mut yo = std::mem::take(&mut st[y]);
            let mut ro = std::mem::take(&mut st[rstd]);
            mirror::rms_fwd(&st[x], &st[w], &mut yo, &mut ro, n, rows, eps);
            st[y] = yo;
            st[rstd] = ro;
        }
        Op::RmsBwd { x, w, rstd, dy, dx, n, rows } => {
            let mut dxo = std::mem::take(&mut st[dx]);
            mirror::rms_bwd(&st[x], &st[w], &st[rstd], &st[dy], &mut dxo, n, rows);
            st[dx] = dxo;
        }
        Op::Rope { x, cs, t, nheads, hd, norm, inverse } => {
            let mut xo = std::mem::take(&mut st[x]);
            mirror::rope(&mut xo, &st[cs], t, nheads, hd, norm, inverse);
            st[x] = xo;
        }
        Op::Bias { bias, y, n, total } => {
            let mut yo = std::mem::take(&mut st[y]);
            mirror::bias_add(&st[bias], &mut yo, n, total);
            st[y] = yo;
        }
        Op::AttnFwd { q, k, v, ctx, mld, t, nh, nkv, hd } => {
            let mut co = std::mem::take(&mut st[ctx]);
            let mut mo = std::mem::take(&mut st[mld]);
            mirror::attn_fwd(&st[q], &st[k], &st[v], &mut co, &mut mo, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt());
            st[ctx] = co;
            st[mld] = mo;
        }
        Op::AttnD { dctx, ctx, mld, t, nh, hd } => {
            let mut mo = std::mem::take(&mut st[mld]);
            mirror::attn_d(&st[dctx], &st[ctx], &mut mo, t * nh, hd);
            st[mld] = mo;
        }
        Op::AttnBwdQ { q, k, v, dctx, mld, dq, t, nh, nkv, hd } => {
            let mut dqo = std::mem::take(&mut st[dq]);
            mirror::attn_bwd_q(&st[q], &st[k], &st[v], &st[dctx], &st[mld], &mut dqo, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt());
            st[dq] = dqo;
        }
        Op::AttnBwdKv { q, k, v, dctx, mld, dk, dv, t, nh, nkv, hd } => {
            let mut dko = std::mem::take(&mut st[dk]);
            let mut dvo = std::mem::take(&mut st[dv]);
            mirror::attn_bwd_kv(&st[q], &st[k], &st[v], &st[dctx], &st[mld], &mut dko, &mut dvo, t, nh, nkv, hd, 1.0 / (hd as f32).sqrt());
            st[dk] = dko;
            st[dv] = dvo;
        }
        Op::SwigluFwd { g, u, a, n } => {
            let mut ao = std::mem::take(&mut st[a]);
            mirror::swiglu_fwd(&st[g], &st[u], &mut ao, n);
            st[a] = ao;
        }
        Op::SwigluBwd { g, u, da, dg, du, n } => {
            let mut dgo = std::mem::take(&mut st[dg]);
            let mut duo = std::mem::take(&mut st[du]);
            mirror::swiglu_bwd(&st[g], &st[u], &st[da], &mut dgo, &mut duo, n);
            st[dg] = dgo;
            st[du] = duo;
        }
        Op::Ew { op, a, c, n, alpha } => {
            if a == c {
                // in place (zero): the source is not read
                mirror::ew(op, &[], &mut st[c], n, alpha);
            } else {
                let mut co = std::mem::take(&mut st[c]);
                mirror::ew(op, &st[a], &mut co, n, alpha);
                st[c] = co;
            }
        }
        Op::Ce { logits, tg, mask, loss, dl, np, v, n_counted } => {
            let tgv = bits(&st[tg], np);
            let mkv = bits(&st[mask], np);
            let mut lo = std::mem::take(&mut st[loss]);
            let mut dlo = std::mem::take(&mut st[dl]);
            mirror::ce_masked(&st[logits], &tgv, &mkv, &mut lo, &mut dlo, np, v, n_counted);
            st[loss] = lo;
            st[dl] = dlo;
        }
        Op::Adam { w, g, m, v, n, hp } => {
            let mut wo = std::mem::take(&mut st[w]);
            let mut mo = std::mem::take(&mut st[m]);
            let mut vo = std::mem::take(&mut st[v]);
            mirror::adam(&mut wo, &st[g], &mut mo, &mut vo, n, &hp);
            st[w] = wo;
            st[m] = mo;
            st[v] = vo;
        }
        Op::Proj { x, w, h, bt, bias, y, t, n, k, r, scale } => {
            let mut yo = std::mem::take(&mut st[y]);
            mirror::proj(&st[x], &st[w], &st[h], &st[bt], bias.map(|b| &st[b][..]), &mut yo, t, n, k, r, scale);
            st[y] = yo;
        }
        Op::Back { dy, w, dh, a, dx, t, n, k, r, acc } => {
            let mut dxo = std::mem::take(&mut st[dx]);
            mirror::back(&st[dy], &st[w], &st[dh], &st[a], &mut dxo, t, n, k, r, acc);
            st[dx] = dxo;
        }
        Op::Rank { x, a, h, t, r, k, alpha } => {
            let mut ho = std::mem::take(&mut st[h]);
            mirror::rank(&st[x], &st[a], &mut ho, t, r, k, alpha);
            st[h] = ho;
        }
        Op::Grad { h, d, g, t, r, n, alpha } => {
            let mut go = std::mem::take(&mut st[g]);
            mirror::mm(2, &st[h], &st[d], &mut go, r, n, t, alpha, true);
            st[g] = go;
        }
        Op::Add3 { a, b, c, n } => {
            let mut co = std::mem::take(&mut st[c]);
            for i in 0..n {
                co[i] = st[a][i] + st[b][i];
            }
            st[c] = co;
        }
    }
}

pub fn exec_mirror(ops: &[Op], st: &mut [Vec<f32>]) {
    for op in ops {
        exec_one(op, st);
    }
}
