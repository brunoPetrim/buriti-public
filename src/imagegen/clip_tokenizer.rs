//! CLIP byte-pair-encoding tokenizer for the image generation text encoder.
//!
//! Reproduces `transformers.CLIPTokenizer` (the slow, ftfy-based path, which the fast
//! `tokenizer.json` path matches): clean the text, lowercase, split with the CLIP pattern, map bytes to
//! printable characters, apply the merges by rank with the `</w>` end-of-word marker, look the
//! pieces up in `vocab.json`, add BOS and EOS, truncate to 77 and pad.
//!
//! Differences from the Python reference (documented, not hidden):
//! - `ftfy.fix_text` (mojibake repair, Unicode normalisation) is NOT available. We apply only the
//!   HTML unescape (twice, as `basic_clean` does) for the common entities, collapse whitespace and trim.
//!   Text that ftfy would repair (mis-decoded UTF-8) is tokenised as it is.
//! - `\p{L}` and `\p{N}` use Rust's `char::is_alphabetic` and `char::is_numeric`. They agree on
//!   letters and digits; they differ on a few rare code points (combining marks that Rust counts as
//!   alphabetic, letter-like numbers).
//! - No Unicode NFC normalisation (the fast tokenizer applies it): text with decomposed accents
//!   (`e` + U+0301) is tokenised as written, not as the composed `é`.
//! - Python `str.lower()` and Rust `to_lowercase()` differ on a handful of special cases (final sigma).
//!
//! The text of the user NEVER becomes a special token: the `<|startoftext|>` and `<|endoftext|>`
//! alternatives of the reference pattern are left out, so that text is split as plain punctuation and
//! letters. BOS and EOS are added only by `encode`.
//!
//! The files (`vocab.json`, `merges.txt`) come from the model folder (the catalog downloads them with
//! the model). Parsing is bounds-checked: a malformed file is an error, never a panic.

use std::collections::HashMap;
use std::path::Path;

pub const BOS_ID: u32 = 49406;
pub const EOS_ID: u32 = 49407;
pub const CONTEXT: usize = 77;
/// Size limit of the files read (the real ones are 1.1 MB and 0.5 MB).
const MAX_FILE: u64 = 8 * 1024 * 1024;

/// Test-only planted bugs (CLAUDE.md principle 3): `BURITI_PLANT=<name>` makes the code wrong on purpose.
#[cfg(test)]
pub(crate) fn plant(name: &str) -> bool {
    std::env::var("BURITI_PLANT").map_or(false, |v| v.split(',').any(|x| x == name))
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_name: &str) -> bool {
    false
}

pub struct ClipTokenizer {
    vocab: HashMap<String, u32>,
    /// (left, right) -> rank (lower merges first).
    ranks: HashMap<(String, String), u32>,
    byte_enc: Vec<char>,
    pad_id: u32,
}

/// GPT-2/CLIP `bytes_to_unicode`: printable bytes map to themselves, the others to 256, 257, ...
fn bytes_to_unicode() -> Vec<char> {
    let mut printable = vec![false; 256];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        printable[b as usize] = true;
    }
    let mut out = Vec::with_capacity(256);
    let mut n = 0u32;
    for b in 0..256usize {
        if printable[b] {
            out.push(char::from_u32(b as u32).unwrap());
        } else {
            out.push(char::from_u32(256 + n).unwrap());
            n += 1;
        }
    }
    out
}

fn read_limited(path: &Path) -> Result<String, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    if meta.len() > MAX_FILE {
        return Err(format!("{} is too large for a tokenizer file", path.display()));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    String::from_utf8(bytes).map_err(|_| format!("{} is not valid UTF-8", path.display()))
}

fn html_entity(name: &str) -> Option<char> {
    match name {
        "amp" => Some('&'),
        "lt" => Some('<'),
        "gt" => Some('>'),
        "quot" => Some('"'),
        "apos" => Some('\''),
        "nbsp" => Some('\u{a0}'),
        _ => {
            let num = name.strip_prefix('#')?;
            let v = if let Some(h) = num.strip_prefix('x').or_else(|| num.strip_prefix('X')) {
                u32::from_str_radix(h, 16).ok()?
            } else {
                num.parse::<u32>().ok()?
            };
            char::from_u32(v)
        }
    }
}

/// One pass of `html.unescape` for the entities that matter in prompts.
fn unescape_once(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        // an entity is at most ~10 characters long
        let end = tail.char_indices().take(12).find(|&(_, c)| c == ';').map(|(j, _)| j);
        match end.and_then(|j| html_entity(&tail[..j]).map(|c| (j, c))) {
            Some((j, c)) => {
                out.push(c);
                rest = &tail[j + 1..];
            }
            None => {
                out.push('&');
                rest = tail;
            }
        }
    }
    out.push_str(rest);
    out
}

/// `whitespace_clean(basic_clean(text))` without ftfy, then lowercase.
pub fn clean_text(text: &str) -> String {
    let t = unescape_once(&unescape_once(text));
    let t = t.trim();
    let mut out = String::with_capacity(t.len());
    let mut prev_space = false;
    for c in t.chars() {
        if c.is_whitespace() {
            if !prev_space {
                out.push(' ');
            }
            prev_space = true;
        } else {
            out.push(c);
            prev_space = false;
        }
    }
    out.trim().to_lowercase()
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic()
}
fn is_number(c: char) -> bool {
    c.is_numeric()
}

/// The CLIP split pattern without its special-token alternatives:
/// `'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+` (applied like `re.findall`).
fn split_words(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '\'' {
            let rest = &chars[i + 1..];
            let mut took = 0;
            for suf in ["s", "t", "re", "ve", "m", "ll", "d"] {
                let n = suf.chars().count();
                if rest.len() >= n && rest[..n].iter().copied().eq(suf.chars()) {
                    took = n + 1;
                    break;
                }
            }
            if took > 0 {
                out.push(chars[i..i + took].iter().collect());
                i += took;
                continue;
            }
        }
        let start = i;
        if is_letter(c) {
            while i < chars.len() && is_letter(chars[i]) {
                i += 1;
            }
        } else if is_number(c) {
            i += 1;
        } else {
            while i < chars.len() && !chars[i].is_whitespace() && !is_letter(chars[i]) && !is_number(chars[i]) {
                i += 1;
            }
        }
        out.push(chars[start..i].iter().collect());
    }
    out
}

impl ClipTokenizer {
    /// Load `vocab.json` and `merges.txt`. `pad_id` is 0 (the "!" token) for SD 2.x / SD-Turbo and
    /// 49407 for the OpenAI CLIP models of SD 1.x.
    pub fn from_files(vocab_json: &Path, merges_txt: &Path, pad_id: u32) -> Result<ClipTokenizer, String> {
        let v = read_limited(vocab_json)?;
        let m = read_limited(merges_txt)?;
        Self::from_strings(&v, &m, pad_id)
    }

    pub fn from_strings(vocab_json: &str, merges_txt: &str, pad_id: u32) -> Result<ClipTokenizer, String> {
        let vocab: HashMap<String, u32> =
            serde_json::from_str(vocab_json).map_err(|e| format!("vocab.json is not a valid token table: {e}"))?;
        if vocab.is_empty() || vocab.len() > 100_000 {
            return Err("vocab.json has an implausible size".into());
        }
        let max_id = vocab.values().copied().max().unwrap_or(0);
        if max_id as usize >= 100_000 {
            return Err("vocab.json has an id out of range".into());
        }
        for (name, id) in [("<|startoftext|>", BOS_ID), ("<|endoftext|>", EOS_ID)] {
            if vocab.get(name) != Some(&id) {
                return Err(format!("vocab.json does not map {name} to {id}"));
            }
        }
        // As in transformers: the merges used are the first `vocab - 256 * 2 - 2` lines after the header.
        let want = vocab.len().saturating_sub(512 + 2);
        let mut ranks = HashMap::new();
        let mut lines = merges_txt.lines();
        let first = lines.next().ok_or("merges.txt is empty")?;
        let mut pending = if first.starts_with("#version") { None } else { Some(first) };
        let mut rank = 0u32;
        loop {
            let line = match pending.take() {
                Some(l) => l,
                None => match lines.next() {
                    Some(l) => l,
                    None => break,
                },
            };
            if rank as usize >= want {
                break;
            }
            let mut it = line.split(' ');
            let (a, b) = match (it.next(), it.next(), it.next()) {
                (Some(a), Some(b), None) if !a.is_empty() && !b.is_empty() => (a, b),
                _ => return Err(format!("merges.txt line {} is not a pair", rank + 2)),
            };
            ranks.entry((a.to_string(), b.to_string())).or_insert(rank);
            rank += 1;
        }
        if (rank as usize) < want {
            return Err(format!("merges.txt has {rank} merges, expected {want}"));
        }
        Ok(ClipTokenizer { vocab, ranks, byte_enc: bytes_to_unicode(), pad_id })
    }

    /// BPE of one pre-split word (already lowercase). Returns the vocabulary pieces.
    fn bpe(&self, word: &str) -> Vec<String> {
        let mut sym: Vec<String> = word.bytes().map(|b| self.byte_enc[b as usize].to_string()).collect();
        if let Some(last) = sym.last_mut() {
            if !plant("no_endw") {
                last.push_str("</w>");
            }
        }
        while sym.len() > 1 {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..sym.len() - 1 {
                if let Some(&r) = self.ranks.get(&(sym[i].clone(), sym[i + 1].clone())) {
                    let better = |br: u32| if plant("merge_order") { r > br } else { r < br };
                    if best.map_or(true, |(br, _)| better(br)) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, bi)) = best else { break };
            let (a, b) = (sym[bi].clone(), sym[bi + 1].clone());
            // merge every non-overlapping occurrence of the pair, left to right
            let mut next = Vec::with_capacity(sym.len());
            let mut i = 0;
            while i < sym.len() {
                if i + 1 < sym.len() && sym[i] == a && sym[i + 1] == b {
                    next.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    next.push(sym[i].clone());
                    i += 1;
                }
            }
            sym = next;
        }
        sym
    }

    /// Token ids of the text without BOS, EOS or padding.
    pub fn tokenize(&self, text: &str) -> Vec<u32> {
        let cleaned = clean_text(text);
        let mut ids = Vec::new();
        for w in split_words(&cleaned) {
            for piece in self.bpe(&w) {
                // an unknown piece cannot happen with the real vocabulary (every byte is in it);
                // fall back to the EOS id, the reference's unk token
                ids.push(self.vocab.get(&piece).copied().unwrap_or(EOS_ID));
            }
        }
        ids
    }

    /// `[BOS] tokens [EOS]` truncated to `CONTEXT` and padded with the pad id: always exactly 77 ids.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = self.tokenize(text);
        ids.truncate(if plant("trunc76") { CONTEXT - 3 } else { CONTEXT - 2 });
        let mut out = Vec::with_capacity(CONTEXT);
        out.push(BOS_ID);
        out.extend(ids);
        out.push(EOS_ID);
        out.resize(CONTEXT, if plant("pad") { EOS_ID } else { self.pad_id });
        out
    }

    /// Index of the (first) EOS in an encoded prompt (the pooled position of CLIP).
    pub fn eos_index(ids: &[u32]) -> usize {
        ids.iter().position(|&i| i == EOS_ID).unwrap_or(ids.len().saturating_sub(1))
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id
    }
}

#[cfg(test)]
#[path = "clip_tokenizer_tests.rs"]
mod tests;
