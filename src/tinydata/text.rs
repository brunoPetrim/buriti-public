//! Documents out of a plain text file, read as a stream (a file larger than the memory works: one document is held at a time), and
//! the rule that sends a document to the held-out part.
//!
//! Two layouts:
//! - `Layout::Separator`: a document ends at a LINE that holds only the separator. This is TinyStories
//!   (`roneneldan/TinyStories`, files `TinyStories-train.txt`, `TinyStories-valid.txt`, `TinyStoriesV2-GPT4-*.txt`; the first and the
//!   last bytes of three of them were read with range requests on 2026-12-29): UTF-8 text, the stories separated by the line
//!   `<|endoftext|>`, with empty lines around it in the V2 files, and no separator after the last story.
//! - `Layout::BlankLine`: any other text; a document is a paragraph (lines up to an empty line).
//!
//! The text of a document is the lines between two boundaries with the white space at both ends removed, so it does not depend on
//! what comes before or after it in the file.

use std::io::{BufRead, Read};

use sha2::{Digest, Sha256};

/// The separator line of the TinyStories text files.
pub(crate) const TINYSTORIES_SEPARATOR: &[u8] = b"<|endoftext|>";
/// A line longer than this is cut here (a file with no line ends would otherwise be read whole into memory). The cut may fall
/// inside a character; the bytes are kept, and the tokenizer writes bytes that are not UTF-8 one by one.
pub(crate) const MAX_LINE: usize = 1 << 20;
/// A document longer than this ends here and the rest is the next document.
pub(crate) const MAX_DOC: usize = 8 << 20;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    /// a document ends at a line that holds only these bytes (white space around them is ignored)
    Separator(Vec<u8>),
    /// a document ends at an empty line
    BlankLine,
}

fn trim(mut b: &[u8]) -> &[u8] {
    while let [first, rest @ ..] = b {
        if first.is_ascii_whitespace() {
            b = rest;
        } else {
            break;
        }
    }
    while let [rest @ .., last] = b {
        if last.is_ascii_whitespace() {
            b = rest;
        } else {
            break;
        }
    }
    b
}

impl Layout {
    pub(crate) fn tinystories() -> Layout {
        Layout::Separator(TINYSTORIES_SEPARATOR.to_vec())
    }

    /// The layout of a file from its first bytes: the TinyStories one when a line holds only `<|endoftext|>`, paragraphs otherwise.
    pub(crate) fn detect(head: &[u8]) -> Layout {
        if head.split(|&b| b == b'\n').any(|line| trim(line) == TINYSTORIES_SEPARATOR) {
            Layout::tinystories()
        } else {
            Layout::BlankLine
        }
    }
}

/// Reads the documents of a text one at a time.
pub(crate) struct DocReader<R: BufRead> {
    r: R,
    layout: Layout,
    line: Vec<u8>,
    done: bool,
    bytes: u64,
}

impl<R: BufRead> DocReader<R> {
    pub(crate) fn new(r: R, layout: Layout) -> DocReader<R> {
        DocReader { r, layout, line: Vec::new(), done: false, bytes: 0 }
    }

    /// The bytes of the file read so far.
    pub(crate) fn bytes_read(&self) -> u64 {
        self.bytes
    }

    /// The next document into `out` (its old content is dropped). `Ok(false)` at the end of the text. Empty documents are skipped.
    pub(crate) fn next_doc(&mut self, out: &mut Vec<u8>) -> Result<bool, String> {
        loop {
            out.clear();
            while !self.done {
                self.line.clear();
                let n = Read::take(&mut self.r, MAX_LINE as u64).read_until(b'\n', &mut self.line).map_err(|e| format!("cannot read the text file: {e}"))?;
                if n == 0 {
                    self.done = true;
                    break;
                }
                self.bytes += n as u64;
                let content = trim(&self.line);
                let boundary = match &self.layout {
                    Layout::Separator(sep) => content == &sep[..],
                    Layout::BlankLine => content.is_empty(),
                };
                if boundary {
                    if trim(out).is_empty() {
                        out.clear();
                        continue;
                    }
                    break;
                }
                out.extend_from_slice(&self.line);
                if out.len() >= MAX_DOC {
                    break;
                }
            }
            // the white space at both ends goes away
            let end = out.len() - out.iter().rev().take_while(|b| b.is_ascii_whitespace()).count();
            out.truncate(end);
            let start = out.iter().take_while(|b| b.is_ascii_whitespace()).count();
            out.drain(..start);
            if !out.is_empty() {
                return Ok(true);
            }
            if self.done {
                return Ok(false);
            }
        }
    }
}

/// True when a document belongs to the held-out part: the first 8 bytes of the SHA-256 of its text, as a number, modulo 10 000, are
/// below `per_10k`. Only the text decides, so the side of a document is the same when the file grows, shrinks or is reordered, and two
/// equal documents are always on the same side.
pub(crate) fn is_held_out(doc: &[u8], per_10k: u32) -> bool {
    let mut h = Sha256::new();
    h.update(b"buriti tinydata split v1\n");
    h.update(doc);
    let d = h.finalize();
    let v = u64::from_le_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]);
    v % 10_000 < per_10k as u64
}
