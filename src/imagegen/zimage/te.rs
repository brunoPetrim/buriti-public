//! Text encoder of Z-Image: Qwen3 4B read by the native engine. The reference takes `hidden_states[-2]` of transformers, which is
//! the output of the next-to-last layer (no final norm): exactly what a pipeline stage holding the layers `[0, n-1)` returns, so
//! nothing of the engine changes.

use std::path::Path;

use crate::native::gguf::Gguf;
use crate::native::model::stage::{Stage, StageIn, StageOut};
use crate::native::Tokenizer;

use super::plant;

/// The reference truncates the whole templated prompt to this many tokens.
pub(crate) const MAX_TOKENS: usize = 512;

/// How many layers the encoder runs.
pub(crate) fn layers_used(n_layer: usize) -> usize {
    if plant(16) {
        n_layer
    } else {
        n_layer.saturating_sub(1)
    }
}

/// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n` (the Qwen3 template with thinking enabled adds nothing else).
/// The user's text only goes through `encode`, so it can never become a control token.
pub(crate) fn prompt_ids(encode: &dyn Fn(&str) -> Vec<u32>, im_start: u32, im_end: u32, prompt: &str) -> Vec<u32> {
    let mut ids = vec![im_start];
    ids.extend(encode(&format!("user\n{prompt}")));
    ids.push(im_end);
    ids.extend(encode("\n"));
    ids.push(im_start);
    ids.extend(encode("assistant\n"));
    ids.truncate(MAX_TOKENS);
    ids
}

/// The caption features: one row of the model's width per token.
pub fn encode(path: &Path, prompt: &str) -> Result<Vec<f32>, String> {
    let loading = crate::imagegen::loadclock::span();
    let g = Gguf::open_weights(path)?;
    let n_layer = g.u64("qwen3.block_count").map_err(|_| "the text encoder file is not a Qwen3 model".to_string())? as usize;
    let tok = Tokenizer::from_gguf(&g)?;
    let special = |s: &str| tok.lookup_text(s).ok_or_else(|| format!("the text encoder has no token {s}"));
    let ids = prompt_ids(&|s| tok.encode_plain(s), special("<|im_start|>")?, special("<|im_end|>")?, prompt);
    let stage = Stage::from_gguf(g, 0, layers_used(n_layer), true)?;
    drop(loading);
    let mut session = stage.new_session(ids.len(), false);
    match stage.forward(&mut session, StageIn::Tokens(&ids), 0, false)? {
        StageOut::Hidden(h) => Ok(h),
        _ => Err("the text encoder did not return hidden states".into()),
    }
}
