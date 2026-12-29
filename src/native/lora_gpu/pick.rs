//! A70-GPUTRAIN: decides, when a run starts, whether the fused program is used on this card and with which variants of its two large kernels. Same rules as
//! `gpu::fast`: a kernel that does not compile, gives another result than its mirror or is not clearly faster is not used, and any trouble means the plain
//! program. The choice can cost speed, never a wrong gradient.

#![allow(dead_code)]

use super::fused::{self, Pair, VARIANTS};
use super::gpu_exec::GpuCtx;
use super::ops::{self, Dims, Op};
use crate::gpu::fast::{switched_off, MIN_GAIN};

pub struct Choice {
    pub fused: bool,
    /// one line for the log
    pub text: String,
}

/// Largest relative distance (L2) between a kernel and its mirror; the GPU tests of the plain kernels use 1e-5 for products.
pub const PROOF_TOL: f64 = 1e-5;
/// A value no kernel writes: an output left untouched is then a huge error.
const POISON: f32 = 1e30;

/// A small product that reaches every special case: more than one tile in both directions, a last tile that is not full, K and the number of
/// tokens that are not multiples of 16, more than 64 groups of four in a row of K. Returns the buffer sizes, the initial contents, the steps and the ids of the outputs.
#[allow(clippy::type_complexity)]
pub fn probe() -> (Vec<usize>, Vec<Vec<f32>>, Vec<Op>, Vec<usize>) {
    let (t, n, k, r) = (70usize, 100usize, 300usize, 8usize);
    // 0 x, 1 w, 2 h, 3 bt, 4 bias, 5 y, 6 dy, 7 dh, 8 a, 9 dx, 10 g, 11 c, 12 y without bias and LoRA
    let sizes = vec![t * k, n * k, t * r, r * n, n, t * n, t * n, t * r, r * k, t * k, r * n, t * k, t * n];
    let mut state = 0x9E37_79B9u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let outputs = vec![2usize, 5, 7, 9, 10, 11, 12];
    let init: Vec<Vec<f32>> = sizes
        .iter()
        .enumerate()
        .map(|(id, &len)| if outputs.contains(&id) && id != 10 { vec![POISON; len] } else { (0..len).map(|_| next()).collect() })
        .collect();
    let steps = vec![
        Op::Rank { x: 0, a: 8, h: 2, t, r, k, alpha: 1.0 },
        Op::Proj { x: 0, w: 1, h: 2, bt: 3, bias: Some(4), y: 5, t, n, k, r, scale: 0.5 },
        Op::Proj { x: 0, w: 1, h: 2, bt: 3, bias: None, y: 12, t, n, k, r: 0, scale: 0.5 },
        Op::Rank { x: 6, a: 3, h: 7, t, r, k: n, alpha: 0.5 },
        Op::Back { dy: 6, w: 1, dh: 7, a: 8, dx: 9, t, n: k, k: n, r, acc: false },
        Op::Back { dy: 5, w: 1, dh: 7, a: 8, dx: 9, t, n: k, k: n, r, acc: true },
        Op::Grad { h: 2, d: 6, g: 10, t, r, n, alpha: 0.5 },
        Op::Add3 { a: 0, b: 9, c: 11, n: t * k },
    ];
    (sizes, init, steps, outputs)
}

/// Relative L2 distance.
pub fn distance(got: &[f32], want: &[f32]) -> f64 {
    let (mut d, mut n) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        d += (*g as f64 - *w as f64).powi(2);
        n += (*w as f64).powi(2);
    }
    let e = (d / n.max(1e-300)).sqrt();
    if e.is_nan() {
        f64::INFINITY
    } else {
        e
    }
}

/// Runs the kernels that `ctx` holds on `probe` and compares every output with the mirrors.
pub fn prove(ctx: &GpuCtx) -> Result<(), String> {
    let (sizes, init, steps, outputs) = probe();
    let store = ctx.new_store(&sizes, sizes.len())?;
    for (id, d) in init.iter().enumerate() {
        ctx.upload(&store, id, d)?;
    }
    let mut want = init;
    ops::exec_mirror(&steps, &mut want);
    ctx.run_ops(&steps, &store)?;
    for id in outputs {
        let e = distance(&ctx.read(&store, id, sizes[id])?, &want[id]);
        if !(e <= PROOF_TOL) {
            return Err(format!("output {id} of the proof is off by {e:.1e}"));
        }
    }
    Ok(())
}

/// Best of three short runs, in milliseconds per run of the step.
fn time(ctx: &GpuCtx, store: &super::gpu_exec::GpuStore, op: Op) -> Result<f64, String> {
    const REPEAT: u32 = 3;
    let steps = [op];
    ctx.time_ops(&steps, store, 1)?; // the first run raises the clock of the card
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let r = ctx.time_ops(&steps, store, REPEAT)?;
        best = best.min(r.gpu_seconds.unwrap_or(r.wall_seconds));
    }
    Ok(best * 1e3 / REPEAT as f64)
}

/// The plain and the fused kernels on products of the model's width, 64 tokens.
fn race(ctx: &mut GpuCtx, d: &Dims) -> Result<Choice, String> {
    let (t, k, n) = (64usize, d.d, d.ff.min(1024));
    // the contents do not change the time of a product, so the zeros of new buffers serve
    let store = ctx.new_store(&[t * k, n * k, t * n], 3)?;
    let plain: Pair = [
        time(ctx, &store, Op::Mm { mode: 0, a: 0, b: 1, c: 2, m: t, n, k, alpha: 1.0, acc: false })?,
        time(ctx, &store, Op::Mm { mode: 1, a: 2, b: 1, c: 0, m: t, n: k, k: n, alpha: 1.0, acc: false })?,
    ];
    let mut tried: Vec<Option<Pair>> = Vec::new();
    let mut notes = vec![format!("plain {:.2} + {:.2} ms", plain[0], plain[1])];
    for v in VARIANTS {
        let one = (|| -> Result<Pair, String> {
            ctx.set_fused(v, v)?;
            prove(ctx)?;
            Ok([
                time(ctx, &store, Op::Proj { x: 0, w: 1, h: 0, bt: 1, bias: None, y: 2, t, n, k, r: 0, scale: 1.0 })?,
                time(ctx, &store, Op::Back { dy: 2, w: 1, dh: 2, a: 1, dx: 0, t, n: k, k: n, r: 0, acc: false })?,
            ])
        })();
        match one {
            Ok(p) => {
                notes.push(format!("{v} {:.2} + {:.2} ms", p[0], p[1]));
                tried.push(Some(p));
            }
            Err(e) => {
                notes.push(format!("{v} refused ({e})"));
                tried.push(None);
            }
        }
    }
    let win = fused::decide(plain, &tried, MIN_GAIN);
    if let Some([f, b]) = win {
        ctx.set_fused(VARIANTS[f], VARIANTS[b])?;
    }
    let what = win.map_or("the plain program".to_string(), |[f, b]| format!("the fused program, {} forward and {} backward", VARIANTS[f], VARIANTS[b]));
    Ok(Choice { fused: win.is_some(), text: format!("kernels: {what} (one product forward + backward: {})", notes.join(", ")) })
}

/// Never an error: whatever goes wrong, the plain program runs.
pub fn choose(ctx: &mut GpuCtx, d: &Dims) -> Choice {
    let plain = |why: String| Choice { fused: false, text: format!("kernels: the plain program ({why})") };
    if switched_off("BURITI_NO_GPU_FAST") {
        return plain("switched off".into());
    }
    if let Err(e) = fused::fusable(d) {
        return plain(e);
    }
    race(ctx, d).unwrap_or_else(plain)
}
