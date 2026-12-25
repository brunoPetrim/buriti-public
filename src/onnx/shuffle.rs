//! Pixel shuffle and two activations of the image models (a56, conv2d lot): `DepthToSpace` (modes `DCR` and `CRD`), `SpaceToDepth`,
//! `HardSigmoid` and `HardSwish`. The two shuffles move data and keep the element type of the input (every unpacked type); each output element
//! is one read of the input, so the result does not depend on the number of threads.
//!
//! With the block size `b`, `DepthToSpace` turns `[N, C, H, W]` into `[N, C/(b*b), H*b, W*b]`:
//! * `DCR` (the default): the channel of the input is `(bh * b + bw) * Cout + co`, the order of Reshape `[N, b, b, Cout, H, W]` and Transpose
//!   `[0, 3, 4, 1, 5, 2]`;
//! * `CRD`: the channel is `co * b * b + bh * b + bw`, the order of Reshape `[N, Cout, b, b, H, W]` and Transpose `[0, 1, 4, 2, 5, 3]`
//!   (the pixel shuffle of PyTorch).
//!
//! `SpaceToDepth` is the inverse of the `DCR` order: `[N, C, H, W]` to `[N, C*b*b, H/b, W/b]`, the output channel being `(bh * b + bw) * C + ci`.

use rayon::prelude::*;

use super::conv2d::plant;
use super::graph::Node;
use super::ops_basic::unary_f32;
use super::ops_extra::tmap;
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

fn block_size(node: &Node, x: &Tensor) -> R<usize> {
    if x.shape.len() != 4 {
        return Err(format!("onnx: {} needs an input of shape [N, C, H, W]", node.op));
    }
    if x.shape.iter().any(|&d| d == 0) {
        return Err(format!("onnx: {}: no dimension may be zero", node.op));
    }
    let b = node.int("blocksize", 0)?;
    if b < 1 || b > 4096 {
        return Err(format!("onnx: {} needs a blocksize between 1 and 4096", node.op));
    }
    Ok(b as usize)
}

fn d2s<T: Copy + Send + Sync>(v: &[T], dims: [usize; 4], b: usize, crd: bool) -> Vec<T> {
    let [n, c, h, w] = dims;
    let cout = c / (b * b);
    let (ho, wo) = (h * b, w * b);
    (0..n * cout * ho * wo)
        .into_par_iter()
        .map(|i| {
            let ox = i % wo;
            let oy = (i / wo) % ho;
            let co = (i / (wo * ho)) % cout;
            let ni = i / (wo * ho * cout);
            let (bw, x) = (ox % b, ox / b);
            let (bh, y) = (oy % b, oy / b);
            let ci = if crd { co * b * b + bh * b + bw } else { (bh * b + bw) * cout + co };
            v[((ni * c + ci) * h + y) * w + x]
        })
        .collect()
}

/// `DepthToSpace`.
pub(crate) fn depth_to_space(node: &Node, x: &Tensor) -> R<Tensor> {
    let b = block_size(node, x)?;
    let mode = node.string("mode", "DCR")?;
    // planted: the two orders of the channels are swapped
    let crd = match mode.as_str() {
        "DCR" => plant(7),
        "CRD" => !plant(7),
        other => return Err(format!("onnx: DepthToSpace: the mode {other} is not supported (DCR or CRD)")),
    };
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    if c % (b * b) != 0 {
        return Err(format!("onnx: DepthToSpace: the {c} channels are not a multiple of blocksize squared ({})", b * b));
    }
    let shape = vec![n, c / (b * b), h * b, w * b];
    check_bytes(checked_numel(&shape)?, 8)?;
    let data = tmap!(x, v => d2s(v, [n, c, h, w], b, crd));
    Tensor::new(shape, data)
}

fn s2d<T: Copy + Send + Sync>(v: &[T], dims: [usize; 4], b: usize) -> Vec<T> {
    let [n, c, h, w] = dims;
    let (ho, wo) = (h / b, w / b);
    let cout = c * b * b;
    (0..n * cout * ho * wo)
        .into_par_iter()
        .map(|i| {
            let ox = i % wo;
            let oy = (i / wo) % ho;
            let co = (i / (wo * ho)) % cout;
            let ni = i / (wo * ho * cout);
            let ci = co % c;
            let r = co / c;
            let (bh, bw) = (r / b, r % b);
            v[((ni * c + ci) * h + oy * b + bh) * w + ox * b + bw]
        })
        .collect()
}

/// `SpaceToDepth`.
pub(crate) fn space_to_depth(node: &Node, x: &Tensor) -> R<Tensor> {
    let b = block_size(node, x)?;
    let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
    if h % b != 0 || w % b != 0 {
        return Err(format!("onnx: SpaceToDepth: the size {h}x{w} is not a multiple of the blocksize {b}"));
    }
    let shape = vec![n, c * b * b, h / b, w / b];
    check_bytes(checked_numel(&shape)?, 8)?;
    let data = tmap!(x, v => s2d(v, [n, c, h, w], b));
    Tensor::new(shape, data)
}

/// `HardSigmoid`: `max(0, min(1, alpha * x + beta))`, `alpha = 0.2` and `beta = 0.5` by default.
pub(crate) fn hard_sigmoid(node: &Node, x: &Tensor) -> R<Tensor> {
    let alpha = node.float("alpha", 0.2)?;
    let beta = node.float("beta", 0.5)?;
    unary_f32(x, "HardSigmoid", move |v| (alpha * v + beta).min(1.0).max(0.0))
}

/// `HardSwish`: `x * max(0, min(1, x / 6 + 0.5))`.
pub(crate) fn hard_swish(x: &Tensor) -> R<Tensor> {
    unary_f32(x, "HardSwish", |v| v * (v * (1.0 / 6.0) + 0.5).min(1.0).max(0.0))
}
