//! The `Precompiled` normalizer: the SentencePiece normalization rules (`nmt_nfkc` and friends) as a compiled character map.
//! Layout of `precompiled_charsmap` (base64): a little-endian u32 with the size in BYTES of the trie, the trie (an array of
//! little-endian u32 units of a darts-clone double array), then the replacement strings, each ending in a zero byte. A leaf
//! value is the byte offset of its replacement.
//!
//! Deviation from the `tokenizers` crate, stated plainly: that crate cuts the text into grapheme clusters first and looks a short
//! cluster up as a whole; this reader does not segment graphemes and instead, at every position, replaces the LONGEST key that
//! matches (what SentencePiece itself does). The two agree whenever no key is a prefix of another key.

use super::{unsupported, TjResult};

#[derive(Debug, Clone)]
pub struct Precompiled {
    trie: Vec<u32>,
    pool: Vec<u8>,
}

/// Standard base64 (RFC 4648), padding optional, ASCII whitespace ignored.
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let mut acc: u32 = 0;
    let mut bits = 0;
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return None,
        } as u32;
        acc = (acc << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((acc >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn label(unit: u32) -> u32 {
    unit & 0x8000_00FF
}
fn offset(unit: u32) -> usize {
    ((unit >> 10) << ((unit & 0x200) >> 6)) as usize
}
fn has_leaf(unit: u32) -> bool {
    (unit >> 8) & 1 == 1
}

impl Precompiled {
    pub fn from_base64(s: &str) -> TjResult<Precompiled> {
        let bytes = base64_decode(s).ok_or_else(|| unsupported("precompiled_charsmap is not valid base64"))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> TjResult<Precompiled> {
        if bytes.len() < 4 {
            return Err(unsupported("precompiled_charsmap is too short"));
        }
        let size = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let end = 4usize.checked_add(size).ok_or_else(|| unsupported("precompiled_charsmap trie size overflows"))?;
        if size % 4 != 0 || size == 0 || end > bytes.len() {
            return Err(unsupported("precompiled_charsmap trie size is inconsistent"));
        }
        let trie: Vec<u32> = bytes[4..end].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(Precompiled { trie, pool: bytes[end..].to_vec() })
    }

    /// The longest key that is a prefix of `bytes`: `(key length in bytes, offset of the replacement in the pool)`.
    fn longest(&self, bytes: &[u8]) -> Option<(usize, usize)> {
        let mut pos: usize = 0;
        let unit = *self.trie.first()?;
        pos ^= offset(unit);
        let mut best = None;
        for (k, &c) in bytes.iter().enumerate() {
            pos ^= c as usize;
            let unit = *self.trie.get(pos)?;
            if label(unit) != c as u32 {
                break;
            }
            pos ^= offset(unit);
            if has_leaf(unit) {
                let leaf = *self.trie.get(pos)?;
                best = Some((k + 1, (leaf & 0x7FFF_FFFF) as usize));
                if super::plant(9) {
                    break; // planted bug 9: the shortest key wins
                }
            }
        }
        best
    }

    pub fn normalize(&self, text: &str) -> String {
        let bytes = text.as_bytes();
        let mut out = String::with_capacity(text.len());
        let mut p = 0;
        while p < bytes.len() {
            // `p` is always a character boundary of `text`
            if let Some((len, at)) = self.longest(&bytes[p..]) {
                if let Some(tail) = self.pool.get(at..) {
                    let end = tail.iter().position(|b| *b == 0).unwrap_or(tail.len());
                    out.push_str(&String::from_utf8_lossy(&tail[..end]));
                    p += len;
                    continue;
                }
            }
            let c = match text.get(p..).and_then(|t| t.chars().next()) {
                Some(c) => c,
                None => break,
            };
            out.push(c);
            p += c.len_utf8();
        }
        out
    }
}
