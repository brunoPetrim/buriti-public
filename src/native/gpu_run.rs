//! The GPU passes of a request (round a68): one place for the whole model on the GPU and for a model divided between GPU and CPU
//! (`model/gpu_split.rs`), used by the prompt and the answer loops of `run` and by the warm-up of the fixed prefix.

use super::Gpu;
#[cfg(feature = "gpu")]
use super::{model::gpu_split, prefill_batch, Model, Session};

/// The layer where the CPU takes over, when the model is divided; `None` for a model that is whole on the GPU and without a GPU.
pub(super) fn split_of(gpu: Option<&Gpu>) -> Option<usize> {
    #[cfg(feature = "gpu")]
    {
        gpu.and_then(|g| g.split_at())
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = gpu;
        None
    }
}

/// The next part of the prompt, `tokens[from..]` (the index is the position): writes the caches, appends the tokens done to `sess.tokens`
/// and, when it reaches the end of `tokens` and `want` is true, leaves the logits of the last token in `sess.logits`. Returns the new position. A
/// model that is whole on the GPU does one batch; a divided one goes on to the end of `tokens`, or stops between two batches when `cancelled`. After an
/// error the caller must forget the cache (`sess.tokens.clear()`).
#[cfg(feature = "gpu")]
pub(super) fn prefill(model: &Model, g: &Gpu, sess: &mut Session, tokens: &[u32], from: usize, want: bool, cancelled: &dyn Fn() -> bool) -> Result<usize, String> {
    let cap = g.prefill_capacity();
    let Some(lo) = g.split_at() else {
        let end = (from + cap).min(tokens.len());
        if let Some(l) = g.prefill_part(&tokens[from..end], from, want && end == tokens.len())? {
            sess.logits.copy_from_slice(&l);
        }
        sess.tokens.extend_from_slice(&tokens[from..end]);
        return Ok(end);
    };
    let batch = prefill_batch();
    let mut done = from;
    gpu_split::prefill_divided(tokens, from, cap, gpu_split::overlap(), cancelled, &|t, p| g.prefill_hidden(t, p), &mut |t, p, hidden, last| {
        g.awake_while(|| model.forward_tail(sess, lo, &hidden, p, want && last, batch))?;
        sess.tokens.extend_from_slice(t);
        done = p + t.len();
        Ok(())
    })?;
    Ok(done)
}

/// One token of the answer at position `pos`: the logits of what follows go to `sess.logits`. `sess.tokens` is the caller's.
#[cfg(feature = "gpu")]
pub(super) fn decode(model: &Model, g: &Gpu, sess: &mut Session, token: u32, pos: usize) -> Result<(), String> {
    match g.split_at() {
        None => sess.logits.copy_from_slice(&g.forward(token, pos)?),
        Some(lo) => {
            let hidden = g.forward_hidden(token, pos)?;
            g.awake_while(|| model.forward_tail(sess, lo, &hidden, pos, true, 1))?
        }
    }
    Ok(())
}
