//! Cloudflare Clef decision models in the own engine (Clef 27B, Clef-Flash 9B; Clef 2 only the head so far).
//!
//! A decision model reads a state and a schema of typed questions and returns one probability per option of every question
//! in ONE forward pass (no text is generated). The backbone is the Qwen3.5 engine (`general.architecture = "clef"` in the
//! GGUF loads as Qwen3.5: `model.rs` and `qwen35.rs`); this module holds the head (`head.rs`), the shared types
//! (`types.rs`), the prompt encoder and the answer mapping (`encode.rs`, another hand) and `ClefModel`, the pieces put
//! together: backbone, head and the output embedding the head reads.
//!
//! Source of the behaviour: `joint_schema_model.py` of `Cloudflare/clef-flash` (read as text, never run). Checked so far
//! ONLY against a naive f64 reference written from the same reading (tests of `head_tests.rs`); not against llama.cpp and
//! not on a real file: see the notes of the lot (D-number of the Clef lot).
//!
//! Planted defects (tests only, `BURITI_PLANT_A40_CLEF=<n>`, ids 1 to 20 in `head.rs`): the list is in `head_tests.rs`.

pub(crate) mod encode;
pub(crate) mod head;
pub(crate) mod types;

#[cfg(test)]
mod head_tests;

use std::path::Path;
use std::sync::atomic::AtomicBool;

pub(crate) use head::ClefHead;
pub(crate) use types::{EncQuestion, Encoded, QKind, Question, QuestionScores, Span};

use super::gguf::{Gguf, Value};
use super::model::Model;
use super::quant::dequant_row;
use super::tokenizer::Tokenizer;

/// In-process switch of the planted defects (tests only): the tests that use it take turns.
#[cfg(test)]
pub(crate) static PLANT_TEST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// True when the planted defect `n` is on: `BURITI_PLANT_A40_CLEF=<n>` (read once per process, so the lead can run the test
/// executable with a defect planted) or the in-process switch. Outside the tests it is always false and disappears.
#[cfg(test)]
#[inline]
pub(super) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("BURITI_PLANT_A40_CLEF").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    env == n || PLANT_TEST.load(std::sync::atomic::Ordering::Relaxed) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant(_n: u32) -> bool {
    false
}

/// A loaded Clef decision model: the Qwen3.5 backbone of the engine, the joint schema head and the output embedding matrix.
pub(crate) struct ClefModel {
    /// The backbone (also the owner of the tokenizer: `model.tok`).
    pub(crate) model: Model,
    head: ClefHead,
    /// The same file, opened for the rows of the output embedding (the head reads them for the lexical prior).
    g: Gguf,
    lm_name: &'static str,
}

impl ClefModel {
    /// Loads a Clef GGUF file (not a model folder). Errors are English text.
    pub(crate) fn load(path: &Path) -> Result<ClefModel, String> {
        if path.is_dir() {
            return Err("a Clef decision model must be a GGUF file".into());
        }
        let g = Gguf::open(path)?;
        let arch = g.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("?");
        if arch != "clef" {
            return Err(format!("this file is not a Clef decision model (architecture '{arch}'); the own engine reads the architecture 'clef' (Clef-Flash, Clef)"));
        }
        let head = ClefHead::load(&g)?;
        let model = Model::load(path)?;
        let n_embd = model.cfg.n_embd;
        if head.hidden_size() != n_embd {
            return Err(format!("the head of this Clef file reads vectors of {} values and the backbone gives {n_embd}", head.hidden_size()));
        }
        let lm_name = if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" };
        let info = g.tensors.get(lm_name).ok_or("the Clef file has no output embedding matrix")?;
        if info.dims.len() != 2 || info.dims[0] != n_embd || info.dims[1] < model.tok.vocab_size() {
            return Err(format!("tensor {lm_name} has the shape {:?}, the Clef head expects [{n_embd}, vocabulary]", info.dims));
        }
        Ok(ClefModel { model, head, g, lm_name })
    }

    /// The tokenizer of the backbone (plain text encoding: user text never becomes a special token).
    pub(crate) fn tokenizer(&self) -> &Tokenizer {
        &self.model.tok
    }

    /// The row of the output embedding of token `id`, decoded to f32 (zeros for an id outside the matrix: callers check the ids
    /// of the input against the vocabulary before the model runs, so this never happens in a request).
    fn lm_row(&self, id: u32, out: &mut [f32]) {
        let info = &self.g.tensors[self.lm_name];
        let Some(dtype) = Gguf::dtype_of(info) else {
            out.fill(0.0);
            return;
        };
        let (cols, rows) = (info.dims[0], info.dims[1]);
        let (be, bb) = dtype.block();
        let row_bytes = cols / be * bb;
        let start = info.offset + id as usize * row_bytes;
        if id as usize >= rows || out.len() != cols || start + row_bytes > self.g.mmap.len() {
            out.fill(0.0);
            return;
        }
        dequant_row(dtype, &self.g.mmap[start..start + row_bytes], out);
    }

    /// Runs the backbone over `enc.ids` (one batch prefill, the hidden vectors of every position) and then the head. Returns
    /// the probabilities per question, in option order (`QuestionScores::option_ids` is left empty: the caller knows the names).
    pub(crate) fn decide(&self, enc: &Encoded, cancel: &AtomicBool) -> Result<Vec<QuestionScores>, String> {
        let n_embd = self.model.cfg.n_embd;
        let hidden = self.model.q35_hidden_all(&enc.ids, cancel)?;
        self.head.score(&hidden, enc.ids.len(), n_embd, enc, &|id, out| self.lm_row(id, out))
    }
}
