//! Data for the tiny from-scratch trainer (docs/ROADMAP-DEEPSEEK.md, DS-8c; round a72): a byte-level BPE trainer, a streaming text
//! loader, the token file on disk and the batches the trainer reads.
//!
//! **Which tokenizer, and why.** The trained model is exported later (DS-8d) as a GGUF of the `deepseek2` layout, and that file has to
//! be tokenized the same way by the own engine and by llama.cpp. For `general.architecture = "deepseek2"` the own engine accepts exactly
//! two pre-tokenizers (`src/native/tokenizer.rs`, `from_gguf_with`): `"deepseek-llm"` and `"gigachat"`; the second one comes with the
//! GigaChat chat format, so the vocabulary trained here is a `tokenizer.ggml.model = "gpt2"` vocabulary with
//! `tokenizer.ggml.pre = "deepseek-llm"`, the layout of DeepSeek-V2-Lite itself: GPT-2 byte table, merges as `"left right"` strings and
//! the texts `<｜begin▁of▁sentence｜>` / `<｜end▁of▁sentence｜>` for the two control tokens. The trainer cuts the text with the SAME
//! function the engine uses when it tokenizes (`native/deepseek2/pretok.rs`, `split`), so no merge ever crosses a pre-token and the
//! greedy lowest-rank merging of the engine (`Tokenizer::bpe`) and of llama.cpp (`llm_tokenizer_bpe_session::tokenize`) rebuilds the
//! tokens of the training. The ids: 0 to 255 are the bytes, 256.. are the merges in the order they were learnt, then BOS and EOS (the
//! layout of the synthetic model of `native/deepseek2/ds2_tests.rs`, plus merges).
//!
//! **What is where.** `bpe.rs`: the vocabulary (trainer, encode, decode, hash, file, GGUF keys). `text.rs`: documents out of a text
//! file, read as a stream, and the held-out rule. `tokfile.rs`: the token file. `batches.rs`: fixed-length sequences in batches.
//!
//! Nothing in this module is called by the program yet (no screen, no command): DS-8e wires it.
#![allow(dead_code, unused_imports)]

mod batches;
mod bpe;
mod text;
mod tokfile;

#[cfg(test)]
mod tests;

use std::path::Path;

pub(crate) use batches::{Batch, Batches};
pub(crate) use bpe::{Encoder, Trainer, Vocab};
pub(crate) use text::{DocReader, Layout};
pub(crate) use tokfile::{Header, Split, TokenFile, TokenFileWriter};

/// True when the planted defect `n` is on (read once per process). Always false outside the tests.
#[cfg(test)]
pub(crate) fn td_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A72_TD").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn td_plant(_n: u32) -> bool {
    false
}

/// How a vocabulary is trained from a text file.
#[derive(Clone, Debug)]
pub(crate) struct VocabOptions {
    /// every token: the 256 bytes, the merges and the two control tokens (so at least 258)
    pub vocab_size: usize,
    /// a pair seen fewer times than this is never merged (2 is the usual value)
    pub min_count: u64,
    /// stop reading after this many bytes of text (0 = the whole file): a vocabulary does not need gigabytes
    pub max_bytes: u64,
    /// the held-out share, in documents per 10 000; those documents are NOT shown to the trainer of the vocabulary
    pub heldout_per_10k: u32,
}

impl Default for VocabOptions {
    fn default() -> Self {
        VocabOptions { vocab_size: 4096, min_count: 2, max_bytes: 0, heldout_per_10k: 100 }
    }
}

fn open_text(input: &Path) -> Result<std::io::BufReader<std::fs::File>, String> {
    let f = std::fs::File::open(input).map_err(|e| format!("cannot open the text file: {e}"))?;
    Ok(std::io::BufReader::with_capacity(1 << 20, f))
}

/// The layout of a text file, from its first 64 KiB (see `Layout::detect`).
pub(crate) fn detect_layout(input: &Path) -> Result<Layout, String> {
    use std::io::Read;
    let f = std::fs::File::open(input).map_err(|e| format!("cannot open the text file: {e}"))?;
    let mut head = Vec::new();
    f.take(64 * 1024).read_to_end(&mut head).map_err(|e| format!("cannot read the text file: {e}"))?;
    Ok(Layout::detect(&head))
}

/// Trains a vocabulary on the training documents of `input` (the file is read as a stream; the memory used is the table of distinct
/// pre-tokens, not the text). `progress` gets the bytes read so far, once per document.
pub(crate) fn train_vocab(input: &Path, layout: &Layout, o: &VocabOptions, progress: &mut dyn FnMut(u64)) -> Result<Vocab, String> {
    if o.heldout_per_10k > 10_000 {
        return Err("the held-out share is more than the whole text".into());
    }
    let mut docs = DocReader::new(open_text(input)?, layout.clone());
    let mut trainer = Trainer::new();
    let mut doc = Vec::new();
    while docs.next_doc(&mut doc)? {
        if !text::is_held_out(&doc, o.heldout_per_10k) {
            trainer.feed(&doc);
        }
        progress(docs.bytes_read());
        if o.max_bytes != 0 && docs.bytes_read() >= o.max_bytes {
            break;
        }
    }
    trainer.finish(o.vocab_size, o.min_count)
}

/// Tokenizes `input` once into the token file `out`: every document becomes BOS, its tokens, EOS; a document goes to the held-out
/// part when the hash of its text says so (`text::is_held_out`), so the choice does not move when the file grows.
pub(crate) fn tokenize_file(input: &Path, layout: &Layout, vocab: &Vocab, out: &Path, heldout_per_10k: u32, progress: &mut dyn FnMut(u64)) -> Result<Header, String> {
    let mut docs = DocReader::new(open_text(input)?, layout.clone());
    let mut w = TokenFileWriter::create(out, vocab, heldout_per_10k)?;
    let mut enc = Encoder::new(vocab);
    let (mut doc, mut ids) = (Vec::new(), Vec::new());
    let mut index = 0u64;
    while docs.next_doc(&mut doc)? {
        // planted defect 5: the side depends on the POSITION of the document, so it moves when a document is added before it
        let held = text::is_held_out(&doc, heldout_per_10k) ^ (td_plant(5) && index % 2 == 1);
        ids.clear();
        enc.encode_into(&doc, &mut ids);
        w.push_doc(&ids, held)?;
        index += 1;
        progress(docs.bytes_read());
    }
    w.finish(docs.bytes_read())
}
