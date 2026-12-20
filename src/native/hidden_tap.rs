//! Intermediate hidden states of a plain dense model, for the text encoder of FLUX.2 klein (ROADMAP item 35, `imagegen/flux2/`).
//!
//! The DiT of FLUX.2 klein does not read logits: it reads the hidden vectors of Qwen3-4B after 9, 18 and 27 layers (the
//! `hidden_states[9]`, `[18]`, `[27]` of the reference pipeline, before the final norm), for exactly 512 positions. The prompt is
//! the chat template with one user turn and thinking off, padded on the right with `<|endoftext|>`; the padding positions are
//! computed too and the DiT reads them, so their attention must be the reference one: a padding position sees the real positions
//! only (the reference masks every padding key, for every query).
//!
//! The batch loop of `Model` does the arithmetic (no second implementation). The only additions there are: a [`HiddenTap`] carried
//! by the session, a copy of the hidden vectors before the layers it names, a key limit for the attention, and a stop after the
//! last tapped layer (the later layers and the output head are never computed).
//!
//! Planted bugs (tests only, `BURITI_PLANT_A26_FLUX`): 10 padding positions attend to every earlier position, 11 the tap is one
//! layer late, 12 no padding at all, 15 the prompt ends without the empty think block.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use super::model::{Model, Session};
use super::tokenizer::Tokenizer;

/// Tokens per batch call of the hook (the memory of one call grows with this number).
const CHUNK: usize = 64;

fn plant(n: u32) -> bool {
    crate::imagegen::flux2::plant(n)
}

/// What the batch loop collects for one call.
pub(crate) struct HiddenTap {
    /// Numbers of layers already run at which the hidden vectors are copied (0 = the embeddings).
    after: Vec<usize>,
    /// Positions from this one on see only the positions before it.
    key_limit: usize,
    /// One list per entry of `after`: `positions * n_embd` values, appended call after call.
    out: Vec<Vec<f32>>,
}

impl HiddenTap {
    fn new(after: &[usize], key_limit: usize) -> HiddenTap {
        HiddenTap { after: after.to_vec(), key_limit: key_limit.max(1), out: vec![Vec::new(); after.len()] }
    }

    /// The last row of the KV cache the query at `pos` may see.
    pub(super) fn last_key(&self, pos: usize) -> usize {
        if plant(10) {
            pos
        } else {
            pos.min(self.key_limit - 1)
        }
    }

    /// Called with the hidden vectors after `done` layers. True when nothing later is wanted.
    pub(super) fn record(&mut self, done: usize, x: &[f32]) -> bool {
        let want = if plant(11) { done.wrapping_sub(1) } else { done };
        for (a, o) in self.after.iter().zip(&mut self.out) {
            if *a == want {
                o.extend_from_slice(x);
            }
        }
        self.after.iter().all(|a| *a <= want && done > 0)
    }
}

/// Runs `ids` (the real tokens) followed by padding up to `max_len` positions and returns `[max_len, after.len() * n_embd]`:
/// for each position the hidden vectors of every tap, one after the other.
pub(crate) fn hidden_taps(model: &Model, ids: &[u32], pad_id: u32, max_len: usize, after: &[usize], cancel: &AtomicBool) -> Result<Vec<f32>, String> {
    let (n_embd, n_layer, n_vocab) = (model.cfg.n_embd, model.cfg.n_layer, model.cfg.n_vocab);
    if ids.is_empty() || max_len == 0 || after.is_empty() {
        return Err("the text encoder has nothing to read".into());
    }
    if after.iter().any(|&a| a == 0 || a > n_layer) {
        return Err(format!("the text encoder has {n_layer} layers, fewer than this image model reads"));
    }
    // the reference cuts the whole templated text at `max_len` tokens
    let real = ids.len().min(max_len);
    let mut all = ids[..real].to_vec();
    if !plant(12) {
        all.resize(max_len, pad_id);
    }
    if all.iter().any(|&t| t as usize >= n_vocab) {
        return Err("the text encoder vocabulary does not hold this prompt".into());
    }
    // 16-bit KV cache: the context is exactly the padded length
    let mut s: Session = model.new_session_kv(max_len, false);
    let mut tap = HiddenTap::new(after, real);
    let mut start = 0;
    for chunk in all.chunks(CHUNK) {
        if cancel.load(Ordering::SeqCst) {
            return Err("cancelled".into());
        }
        s.tap = Some(tap);
        model.forward_batch(&mut s, chunk, start, false);
        tap = s.tap.take().ok_or("the text encoder lost its state")?;
        start += chunk.len();
    }
    let mut out = vec![0f32; max_len * after.len() * n_embd];
    for (j, layer) in tap.out.iter().enumerate() {
        if layer.len() != all.len() * n_embd {
            return Err("the text encoder returned an unexpected number of values".into());
        }
        for (i, row) in layer.chunks_exact(n_embd).enumerate() {
            let at = i * after.len() * n_embd + j * n_embd;
            out[at..at + n_embd].copy_from_slice(row);
        }
    }
    Ok(out)
}

/// The token ids of the Qwen3 chat template with one user turn, a generation prompt and thinking off. The user text is only ever
/// encoded as plain text: it cannot write `<|im_start|>` or `<|im_end|>`.
pub(crate) fn klein_prompt_ids(tok: &Tokenizer, prompt: &str) -> Result<Vec<u32>, String> {
    let special = |s: &str| tok.lookup_text(s).ok_or_else(|| format!("the text encoder has no {s} token"));
    let (start, end) = (special("<|im_start|>")?, special("<|im_end|>")?);
    let mut ids = vec![start];
    ids.extend(tok.encode_plain(&format!("user\n{prompt}")));
    ids.push(end);
    ids.extend(tok.encode_plain("\n"));
    ids.push(start);
    ids.extend(tok.encode_plain(if plant(15) { "assistant\n" } else { "assistant\n<think>\n\n</think>\n\n" }));
    Ok(ids)
}

/// Loads the text encoder GGUF (mapped, not repacked: the weights stay in the file), reads the prompt and frees everything.
/// Returns `[max_len, after.len() * n_embd]` and the number of values per position.
pub(crate) fn text_features(path: &Path, prompt: &str, max_len: usize, after: &[usize], cancel: &AtomicBool) -> Result<(Vec<f32>, usize), String> {
    let loading = crate::imagegen::loadclock::span();
    let model = Model::load_with(path, false)?;
    drop(loading);
    let arch = model.gguf_meta().get("general.architecture").and_then(super::gguf::Value::as_str).unwrap_or("");
    if arch != "qwen3" {
        return Err(format!("the text encoder must be a Qwen3 model, this file is {arch}"));
    }
    let ids = klein_prompt_ids(&model.tok, prompt)?;
    let pad = model.tok.lookup_text("<|endoftext|>").ok_or("the text encoder has no <|endoftext|> token")?;
    let out = hidden_taps(&model, &ids, pad, max_len, after, cancel)?;
    Ok((out, after.len() * model.cfg.n_embd))
}

#[cfg(test)]
#[path = "hidden_tap_tests.rs"]
mod tests;
