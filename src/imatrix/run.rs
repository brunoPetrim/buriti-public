//! The calibration runner (A33-IMATRIX): tokenize the text, cut it into blocks of `ctx` tokens, run every block through the own engine
//! with the collector of `collect.rs` installed, write the matrix.
//!
//! Method (llama.cpp `tools/imatrix/imatrix.cpp`, b13526, as a reference): one tokenization of the whole text; block `i` is
//! `tokens[i*ctx .. (i+1)*ctx]`; when the model adds a BOS token the FIRST token of every block is replaced by it; each block runs from
//! position 0 with an empty cache (no cache is carried from one block to the next); the activations of EVERY position are recorded,
//! including the input of the output matrix (the logits of all positions are asked for there; here the final normed states of the
//! forward pass are given to the hook). No sampling, no chat template.
//!
//! The work runs wherever [`run`] is called: in production that is the child process of `child.rs`.

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
};

use crate::{
    errcode::{coded, coded_owned},
    native::model::Model,
};

use super::{collect, plant, CALIB_TEXT, MAX_TEXT_BYTES};

/// Tokens per forward call inside a block (the memory of the work buffers grows with it; the sums do not depend on it).
pub const SUB_BATCH: usize = 256;

/// What one run is asked to do.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub model_path: PathBuf,
    /// `None` = the calibration text that ships with Buriti
    pub text_path: Option<PathBuf>,
    pub chunks: u32,
    pub ctx: u32,
    /// the final file (the matrix is written to `<out_path>.part` first and renamed)
    pub out_path: PathBuf,
    /// the model's file name, for the record next to the matrix
    pub model_name: String,
    /// 0 = every core
    pub threads: usize,
}

/// A progress report.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Update {
    /// `loading` (reading the model), `running` (the blocks) or `saving`
    pub phase: &'static str,
    /// blocks finished
    pub chunk: u32,
    /// blocks planned (0 while loading)
    pub chunks: u32,
    pub tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RunEnd {
    Done { chunks: u32, tokens: u64, tensors: usize },
    Interrupted,
}

fn io_err(e: impl std::fmt::Display) -> String {
    coded_owned("err_imatrix_io", vec![e.to_string()], format!("Could not read or write the importance matrix file: {e}"))
}

/// One text for every reason the own engine cannot be used (the reason is the argument).
fn engine_err(reason: &str) -> String {
    coded("err_imatrix_engine", &[reason], format!("An importance matrix can only be made for a model that the built-in engine runs ({reason})."))
}

fn text_err(why: &str) -> String {
    coded("err_imatrix_text", &[why], format!("The text file cannot be used: {why}"))
}

/// The checks of a text file the person chose, without reading it: an absolute `.txt` path, a real file, not larger than [`MAX_TEXT_BYTES`].
/// The same checks as the other paths the person chooses.
pub fn check_text_path(p: &Path) -> Result<(), String> {
    let s = p.to_string_lossy();
    crate::fsafe::local_abs_path(p)?; // NET-07
    if s.contains('\0') || !p.is_absolute() || !s.to_ascii_lowercase().ends_with(".txt") {
        return Err(text_err("use the full path of a .txt file"));
    }
    let md = std::fs::metadata(p).map_err(|_| text_err("the file was not found"))?;
    if !md.is_file() {
        return Err(text_err("the path is not a file"));
    }
    if md.len() > MAX_TEXT_BYTES {
        return Err(text_err("the file is larger than 64 MB"));
    }
    Ok(())
}

/// The calibration text and the label of the dataset. A user file goes through [`check_text_path`] and must not be empty.
pub fn read_text(text_path: Option<&Path>) -> Result<(String, String), String> {
    let Some(p) = text_path else {
        // embedded with include_str!: a checkout with CRLF line ends must give the same text (and so the same matrix) as one with LF
        return Ok((CALIB_TEXT.replace("\r\n", "\n"), "Buriti calibration text".to_string()));
    };
    check_text_path(p)?;
    let bytes = std::fs::read(p).map_err(|e| text_err(&e.to_string()))?;
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if text.trim().is_empty() {
        return Err(text_err("the file is empty"));
    }
    let label = p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "text".to_string());
    Ok((text, label))
}

/// Cuts the token stream into at most `max_chunks` blocks of exactly `ctx` tokens (a shorter tail is dropped, as llama.cpp does); the first
/// token of every block becomes `bos` when the model adds one.
pub fn plan_chunks(tokens: &[u32], ctx: usize, max_chunks: usize, bos: Option<u32>) -> Vec<Vec<u32>> {
    if ctx == 0 {
        return Vec::new();
    }
    let mut n = (tokens.len() / ctx).min(max_chunks);
    if plant(8) {
        n = n.saturating_sub(1); // planted: the last block is lost
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut c = tokens[i * ctx..(i + 1) * ctx].to_vec();
        if let Some(b) = bos {
            if !(plant(7) && i > 0) {
                c[0] = b; // planted (7): only the first block starts with BOS
            }
        }
        out.push(c);
    }
    out
}

/// The tokens of `text` for this model (BOS first when the model adds one), using at most `max_bytes` of the text.
pub fn tokenize(model: &Model, text: &str, max_bytes: usize) -> Vec<u32> {
    let mut end = text.len().min(max_bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    model.tok.raw_prompt(&text[..end])
}

/// Runs the blocks through the model. The collector must already be installed by the caller. `Ok(false)` = cancelled.
pub fn run_blocks(model: &Model, blocks: &[Vec<u32>], cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<bool, String> {
    let ctx = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
    if ctx == 0 {
        return Ok(true);
    }
    let total = blocks.len() as u32;
    let mut session = model.new_session(ctx);
    let mut tokens_done = 0u64;
    for (i, block) in blocks.iter().enumerate() {
        let mut start = if plant(24) && i > 0 { 1 } else { 0 }; // planted (24): a block continues after the one before it
        for sub in block.chunks(SUB_BATCH) {
            if cancel.load(Ordering::SeqCst) && !plant(21) {
                return Ok(false); // planted (21): a cancel is ignored
            }
            // the final normed states of every position of the sub-batch (the input of the output matrix); every layer runs for every row
            let mut hidden = Vec::with_capacity(sub.len() * model.cfg.n_embd);
            model.forward_hidden(&mut session, sub, start, &mut hidden)?;
            if !plant(9) {
                model.imatrix_record_output(&hidden, sub.len()); // planted (9): the output matrix is never recorded
            }
            start += sub.len();
            tokens_done += sub.len() as u64;
        }
        on(&Update { phase: "running", chunk: i as u32 + 1, chunks: total, tokens: tokens_done });
    }
    Ok(true)
}

/// The whole job: load, tokenize, collect, write. Blocking (minutes to hours for a big model).
pub fn run(spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
    on(&Update { phase: "loading", chunk: 0, chunks: 0, tokens: 0 });
    let (text, dataset) = read_text(spec.text_path.as_deref())?;
    let model = Model::load(&spec.model_path).map_err(|e| match crate::fallback::unsupported_reason(&e) {
        Some(_) => engine_err(crate::errcode::english(&e).trim_end_matches('.')),
        None => e,
    })?;
    if let (Err(what), false) = (model.imatrix_support(), plant(22)) {
        // planted (22): the check is skipped
        return Err(engine_err(&format!("{what} is not supported for this yet")));
    }
    if cancel.load(Ordering::SeqCst) {
        return Ok(RunEnd::Interrupted);
    }
    let ctx = spec.ctx as usize;
    let max_chunks = spec.chunks.max(1) as usize;
    // about 8 bytes per token is more than any text needs: a huge file is not tokenized beyond what the blocks can use
    let tokens = tokenize(&model, &text, ctx.saturating_mul(max_chunks).saturating_mul(8).max(1 << 20));
    let blocks = plan_chunks(&tokens, ctx, max_chunks, model.tok.bos());
    if blocks.is_empty() {
        return Err(coded_owned(
            "err_imatrix_short",
            vec![tokens.len().to_string(), ctx.to_string()],
            format!("The text is too short: it has {} tokens and one block needs {ctx}.", tokens.len()),
        ));
    }
    let (mm, tensors) = model.imatrix_source();
    let guard = collect::install(collect::Collector::for_model(mm, tensors)).map_err(|_| coded("err_imatrix_busy", &[], "Another heavy job is running (a conversion, a quantization, a training, a picture, a video, a comparison, a chat answer or another importance matrix). Wait until it ends, then try again."))?;
    on(&Update { phase: "running", chunk: 0, chunks: blocks.len() as u32, tokens: 0 });
    let finished = run_blocks(&model, &blocks, cancel, on)?;
    if !finished {
        return Ok(RunEnd::Interrupted);
    }
    on(&Update { phase: "saving", chunk: blocks.len() as u32, chunks: blocks.len() as u32, tokens: 0 });
    let im = guard.snapshot(blocks.len() as u32, &dataset);
    if guard.skipped_rows() > 0 {
        crate::devpanel::log(format!("[imatrix] {} rows were left out because they held values that are not finite", guard.skipped_rows()));
    }
    drop(guard);
    let n_tensors = im.entries.len();
    let part = {
        let mut s = spec.out_path.as_os_str().to_os_string();
        s.push(".part");
        PathBuf::from(s)
    };
    if let Some(d) = spec.out_path.parent() {
        std::fs::create_dir_all(d).map_err(io_err)?;
    }
    if let Err(e) = crate::quantize::imatrix::write_gguf_ctx(&part, &im, spec.ctx) {
        let _ = std::fs::remove_file(&part);
        return Err(e);
    }
    std::fs::rename(&part, &spec.out_path).map_err(|e| {
        let _ = std::fs::remove_file(&part);
        io_err(e)
    })?;
    let total_tokens = blocks.len() as u64 * ctx as u64;
    super::write_meta(&spec.out_path, &spec.model_name, blocks.len() as u32, &dataset, spec.ctx, total_tokens)?;
    Ok(RunEnd::Done { chunks: blocks.len() as u32, tokens: total_tokens, tensors: n_tensors })
}
