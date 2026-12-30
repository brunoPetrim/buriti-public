//! The token file: the text tokenized ONCE, so a training run only reads numbers.
//!
//! Layout (little endian):
//! ```text
//!   0  8  magic "BTDTOK01"
//!   8  4  header length (128)
//!  12  4  bytes per token: 2 when the vocabulary has at most 65 536 tokens, else 4
//!  16  4  vocabulary size (every id in the file is below it)
//!  20  4  held-out share, documents per 10 000
//!  24 32  the hash that names the vocabulary (`Vocab::hash`)
//!  56  8  tokens of the training part
//!  64  8  tokens of the held-out part
//!  72  8  documents of the training part
//!  80  8  documents of the held-out part
//!  88 32  SHA-256 of the data (training part, then held-out part)
//! 120  8  bytes of text that were read
//! 128     the training tokens, then the held-out tokens
//! ```
//! Each part is a plain stream: BOS, the tokens of a document, EOS, BOS, ... A file whose length is not exactly what the header says
//! (cut short, or longer) does not open, and a file made with another vocabulary does not open. `open` never reads the data;
//! `verify` reads all of it and compares the SHA-256.

use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use sha2::{Digest, Sha256};

use super::{bpe::Vocab, td_plant};

const MAGIC: &[u8; 8] = b"BTDTOK01";
pub(crate) const HEADER_LEN: usize = 128;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Header {
    /// 2 or 4
    pub width: u32,
    pub vocab_size: u32,
    pub heldout_per_10k: u32,
    pub vocab_hash: [u8; 32],
    pub train_tokens: u64,
    pub held_tokens: u64,
    pub train_docs: u64,
    pub held_docs: u64,
    pub data_hash: [u8; 32],
    pub source_bytes: u64,
}

impl Header {
    fn to_bytes(&self) -> [u8; HEADER_LEN] {
        let mut b = [0u8; HEADER_LEN];
        b[..8].copy_from_slice(MAGIC);
        b[8..12].copy_from_slice(&(HEADER_LEN as u32).to_le_bytes());
        b[12..16].copy_from_slice(&self.width.to_le_bytes());
        b[16..20].copy_from_slice(&self.vocab_size.to_le_bytes());
        b[20..24].copy_from_slice(&self.heldout_per_10k.to_le_bytes());
        b[24..56].copy_from_slice(&self.vocab_hash);
        b[56..64].copy_from_slice(&self.train_tokens.to_le_bytes());
        b[64..72].copy_from_slice(&self.held_tokens.to_le_bytes());
        b[72..80].copy_from_slice(&self.train_docs.to_le_bytes());
        b[80..88].copy_from_slice(&self.held_docs.to_le_bytes());
        b[88..120].copy_from_slice(&self.data_hash);
        b[120..128].copy_from_slice(&self.source_bytes.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8; HEADER_LEN]) -> Result<Header, String> {
        let u32_at = |at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
        let u64_at = |at: usize| u64::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3], b[at + 4], b[at + 5], b[at + 6], b[at + 7]]);
        let hash_at = |at: usize| {
            let mut h = [0u8; 32];
            h.copy_from_slice(&b[at..at + 32]);
            h
        };
        if &b[..8] != MAGIC || u32_at(8) as usize != HEADER_LEN {
            return Err("this is not a token file of this version".into());
        }
        let h = Header {
            width: u32_at(12),
            vocab_size: u32_at(16),
            heldout_per_10k: u32_at(20),
            vocab_hash: hash_at(24),
            train_tokens: u64_at(56),
            held_tokens: u64_at(64),
            train_docs: u64_at(72),
            held_docs: u64_at(80),
            data_hash: hash_at(88),
            source_bytes: u64_at(120),
        };
        if (h.width != 2 && h.width != 4) || h.heldout_per_10k > 10_000 || (h.width == 2 && h.vocab_size > 65_536) {
            return Err("the token file is damaged (its header makes no sense)".into());
        }
        Ok(h)
    }

    /// The length the whole file must have; `None` when the numbers of the header overflow.
    fn file_len(&self) -> Option<u64> {
        self.train_tokens.checked_add(self.held_tokens)?.checked_mul(self.width as u64)?.checked_add(HEADER_LEN as u64)
    }
}

/// Which part of the token file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Split {
    Train,
    HeldOut,
}

fn held_tmp_path(path: &Path) -> PathBuf {
    let mut name = path.file_name().map(|n| n.to_os_string()).unwrap_or_default();
    name.push(".held.tmp");
    path.with_file_name(name)
}

/// Writes a token file one document at a time. The training tokens go straight to the file; the held-out tokens wait in a second
/// file beside it (`<name>.held.tmp`) and are appended by `finish`, which also writes the header. Until `finish` the file has an
/// empty header and does not open.
pub(crate) struct TokenFileWriter {
    path: PathBuf,
    tmp: PathBuf,
    train: BufWriter<File>,
    held: BufWriter<File>,
    hash: Sha256,
    head: Header,
    bos: u32,
    eos: u32,
    buf: Vec<u8>,
}

impl TokenFileWriter {
    pub(crate) fn create(path: &Path, vocab: &Vocab, heldout_per_10k: u32) -> Result<TokenFileWriter, String> {
        if heldout_per_10k > 10_000 {
            return Err("the held-out share is more than the whole text".into());
        }
        let err = |e: std::io::Error| format!("cannot write the token file: {e}");
        let tmp = held_tmp_path(path);
        let mut train = BufWriter::with_capacity(1 << 20, File::create(path).map_err(err)?);
        train.write_all(&[0u8; HEADER_LEN]).map_err(err)?;
        let held = BufWriter::with_capacity(1 << 16, File::create(&tmp).map_err(err)?);
        let head = Header {
            width: if vocab.len() <= 65_536 { 2 } else { 4 },
            vocab_size: vocab.len() as u32,
            heldout_per_10k,
            vocab_hash: vocab.hash(),
            train_tokens: 0,
            held_tokens: 0,
            train_docs: 0,
            held_docs: 0,
            data_hash: [0u8; 32],
            source_bytes: 0,
        };
        Ok(TokenFileWriter { path: path.to_path_buf(), tmp, train, held, hash: Sha256::new(), head, bos: vocab.bos(), eos: vocab.eos(), buf: Vec::new() })
    }

    /// Adds one document: BOS, `ids`, EOS. An id outside the vocabulary is an error.
    pub(crate) fn push_doc(&mut self, ids: &[u32], held: bool) -> Result<(), String> {
        let err = |e: std::io::Error| format!("cannot write the token file: {e}");
        self.buf.clear();
        let width = self.head.width;
        let (bos, eos) = (self.bos, self.eos);
        for &id in std::iter::once(&bos).chain(ids).chain(std::iter::once(&eos)) {
            if id >= self.head.vocab_size {
                return Err("a token id is outside the vocabulary".into());
            }
            if width == 2 {
                self.buf.extend_from_slice(&(id as u16).to_le_bytes());
            } else {
                self.buf.extend_from_slice(&id.to_le_bytes());
            }
        }
        let n = ids.len() as u64 + 2;
        if held {
            self.held.write_all(&self.buf).map_err(err)?;
            self.head.held_tokens += n;
            self.head.held_docs += 1;
        } else {
            self.train.write_all(&self.buf).map_err(err)?;
            self.hash.update(&self.buf);
            self.head.train_tokens += n;
            self.head.train_docs += 1;
        }
        Ok(())
    }

    /// Appends the held-out part, writes the header and removes the second file. `source_bytes`: the bytes of text that were read.
    pub(crate) fn finish(self, source_bytes: u64) -> Result<Header, String> {
        let err = |e: std::io::Error| format!("cannot write the token file: {e}");
        let TokenFileWriter { path: _, tmp, mut train, held, mut hash, mut head, .. } = self;
        let held_file = held.into_inner().map_err(|e| format!("cannot write the token file: {}", e.error()))?;
        drop(held_file);
        let mut from = File::open(&tmp).map_err(err)?;
        let mut chunk = vec![0u8; 1 << 16];
        loop {
            let n = from.read(&mut chunk).map_err(err)?;
            if n == 0 {
                break;
            }
            train.write_all(&chunk[..n]).map_err(err)?;
            hash.update(&chunk[..n]);
        }
        drop(from);
        let d = hash.finalize();
        head.data_hash.copy_from_slice(&d);
        head.source_bytes = source_bytes;
        let mut file = train.into_inner().map_err(|e| format!("cannot write the token file: {}", e.error()))?;
        file.seek(SeekFrom::Start(0)).map_err(err)?;
        file.write_all(&head.to_bytes()).map_err(err)?;
        file.flush().map_err(err)?;
        drop(file);
        std::fs::remove_file(&tmp).ok();
        Ok(head)
    }
}

/// An open token file. Reading is by position (`seek` + `read_exact`), so a file larger than the memory works and a short read is an
/// error, never a panic.
pub(crate) struct TokenFile {
    file: File,
    head: Header,
    buf: Vec<u8>,
}

impl TokenFile {
    /// Opens a token file that was made with `vocab`. Refused: another vocabulary, a header that makes no sense, a length that is not
    /// the one the header gives.
    pub(crate) fn open(path: &Path, vocab: &Vocab) -> Result<TokenFile, String> {
        let mut file = File::open(path).map_err(|e| format!("cannot open the token file: {e}"))?;
        let mut b = [0u8; HEADER_LEN];
        file.read_exact(&mut b).map_err(|_| "the token file is cut short (its header is not whole)".to_string())?;
        let head = Header::from_bytes(&b)?;
        // planted defect 6: any vocabulary is accepted
        if (head.vocab_hash != vocab.hash() || head.vocab_size as usize != vocab.len()) && !td_plant(6) {
            return Err("the token file was made with another vocabulary; tokenize the text again".into());
        }
        let len = file.metadata().map_err(|e| format!("cannot open the token file: {e}"))?.len();
        // planted defect 7: the length is not compared
        if head.file_len() != Some(len) && !td_plant(7) {
            return Err("the token file is cut short or damaged (its length is not the one its header gives)".into());
        }
        Ok(TokenFile { file, head, buf: Vec::new() })
    }

    pub(crate) fn header(&self) -> &Header {
        &self.head
    }

    /// The tokens of a part.
    pub(crate) fn len(&self, split: Split) -> u64 {
        match split {
            Split::Train => self.head.train_tokens,
            Split::HeldOut => self.head.held_tokens,
        }
    }

    /// Appends `n` tokens of `split`, from token `start`, to `out`. Outside the part, a short read or an id outside the vocabulary:
    /// an error.
    pub(crate) fn read(&mut self, split: Split, start: u64, n: usize, out: &mut Vec<u32>) -> Result<(), String> {
        let len = self.len(split);
        let end = start.checked_add(n as u64).filter(|e| *e <= len).ok_or("a read outside the token file")?;
        debug_assert!(end <= len);
        let width = self.head.width as usize;
        let base = match split {
            Split::Train => 0,
            Split::HeldOut => self.head.train_tokens,
        };
        let damaged = || "the token file is cut short or damaged".to_string();
        let at = base.checked_add(start).and_then(|t| t.checked_mul(width as u64)).and_then(|t| t.checked_add(HEADER_LEN as u64)).ok_or_else(damaged)?;
        let bytes = n.checked_mul(width).ok_or_else(damaged)?;
        self.buf.clear();
        self.buf.resize(bytes, 0);
        self.file.seek(SeekFrom::Start(at)).map_err(|e| format!("cannot read the token file: {e}"))?;
        self.file.read_exact(&mut self.buf).map_err(|_| damaged())?;
        out.reserve(n);
        for c in self.buf.chunks_exact(width) {
            let id = if width == 2 { u16::from_le_bytes([c[0], c[1]]) as u32 } else { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) };
            if id >= self.head.vocab_size {
                return Err(damaged());
            }
            out.push(id);
        }
        Ok(())
    }

    /// Reads the whole data and compares its SHA-256 with the header (seconds for a large file: call it once, not at every open).
    pub(crate) fn verify(&mut self) -> Result<(), String> {
        let err = |e: std::io::Error| format!("cannot read the token file: {e}");
        self.file.seek(SeekFrom::Start(HEADER_LEN as u64)).map_err(err)?;
        let mut h = Sha256::new();
        let mut chunk = vec![0u8; 1 << 16];
        loop {
            let n = self.file.read(&mut chunk).map_err(err)?;
            if n == 0 {
                break;
            }
            h.update(&chunk[..n]);
        }
        let d = h.finalize();
        if d[..] != self.head.data_hash[..] {
            return Err("the token file is damaged (its data does not match its checksum)".into());
        }
        Ok(())
    }
}
