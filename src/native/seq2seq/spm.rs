//! Reader of a SentencePiece `.spm` file: the few fields of the protobuf a unigram tokenizer needs. The bytes come from a download, so every
//! length is checked and a malformed file gives an error, never a panic.
//!
//! Field numbers: `sentencepiece_model.proto` of google/sentencepiece v0.2.0 (`ModelProto`, `SentencePiece`, `TrainerSpec`,
//! `NormalizerSpec`), read on 2026-12-28.

/// The pieces in the order of the file and the flags that change how a text is cut.
#[derive(Debug, Default, PartialEq)]
pub struct SpmModel {
    pub pieces: Vec<String>,
    pub scores: Vec<f32>,
    /// 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused, 6 byte
    pub types: Vec<u8>,
    pub charsmap: Vec<u8>,
    pub add_dummy_prefix: bool,
    pub remove_extra_whitespaces: bool,
    pub whitespace_as_suffix: bool,
    pub byte_fallback: bool,
}

/// Far above any published tokenizer.
const MAX_PIECES: usize = 1_000_000;

fn bad(what: &str) -> String {
    format!("invalid SentencePiece file: {what}")
}

/// One field of a message.
enum Field<'a> {
    Int(u64),
    Bytes(&'a [u8]),
    F32(f32),
    /// a fixed 64-bit value: no field read here has one
    Other,
}

struct Msg<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Msg<'a> {
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let c = *self.b.get(self.p).ok_or_else(|| bad("a number is cut off"))?;
            self.p += 1;
            v |= u64::from(c & 0x7f) << shift;
            if c & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err(bad("a number is too long"))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or_else(|| bad("a field is cut off"))?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }

    /// The next field, `None` at the end of the message.
    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>, String> {
        if self.p >= self.b.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let f = match key & 7 {
            0 => Field::Int(self.varint()?),
            1 => {
                self.take(8)?;
                Field::Other
            }
            2 => {
                let n = usize::try_from(self.varint()?).map_err(|_| bad("a field is cut off"))?;
                Field::Bytes(self.take(n)?)
            }
            5 => {
                let c = self.take(4)?;
                Field::F32(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            }
            _ => return Err(bad("unknown kind of field")),
        };
        Ok(Some((key >> 3, f)))
    }
}

/// Reads the whole file. Only unigram models are accepted (the default of the format).
pub fn parse(b: &[u8]) -> Result<SpmModel, String> {
    let mut m = SpmModel { add_dummy_prefix: true, remove_extra_whitespaces: true, ..Default::default() };
    let mut top = Msg { b, p: 0 };
    while let Some((n, f)) = top.next()? {
        let Field::Bytes(body) = f else { continue };
        let mut sub = Msg { b: body, p: 0 };
        match n {
            1 => {
                let (mut piece, mut score, mut ty) = (String::new(), 0f32, 1u8);
                while let Some((n, f)) = sub.next()? {
                    match (n, f) {
                        (1, Field::Bytes(s)) => piece = std::str::from_utf8(s).map_err(|_| bad("a piece is not UTF-8"))?.to_string(),
                        (2, Field::F32(s)) => score = s,
                        (3, Field::Int(t)) => ty = u8::try_from(t).ok().filter(|t| (1..=6).contains(t)).ok_or_else(|| bad("unknown type of piece"))?,
                        _ => {}
                    }
                }
                if piece.is_empty() || !score.is_finite() || m.pieces.len() >= MAX_PIECES {
                    return Err(bad("empty piece, invalid score or too many pieces"));
                }
                m.pieces.push(piece);
                m.scores.push(score);
                m.types.push(ty);
            }
            2 => {
                while let Some((n, f)) = sub.next()? {
                    match (n, f) {
                        (3, Field::Int(t)) if t != 1 => return Err(bad("not a unigram model")),
                        (24, Field::Int(v)) => m.whitespace_as_suffix = v != 0,
                        (35, Field::Int(v)) => m.byte_fallback = v != 0,
                        _ => {}
                    }
                }
            }
            3 => {
                while let Some((n, f)) = sub.next()? {
                    match (n, f) {
                        (2, Field::Bytes(s)) => m.charsmap = s.to_vec(),
                        (3, Field::Int(v)) => m.add_dummy_prefix = v != 0,
                        (4, Field::Int(v)) => m.remove_extra_whitespaces = v != 0,
                        // the tokenizer always writes a space as U+2581
                        (5, Field::Int(0)) => return Err(bad("spaces are not escaped")),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    if m.types.iter().filter(|t| **t == 2).count() != 1 {
        return Err(bad("it must have exactly one unknown piece"));
    }
    Ok(m)
}

/// Writes a small `.spm` file for the tests.
#[cfg(test)]
pub fn write_for_test(m: &SpmModel) -> Vec<u8> {
    fn varint(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8 & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn int(out: &mut Vec<u8>, n: u64, v: u64) {
        varint(out, n << 3);
        varint(out, v);
    }
    fn bytes(out: &mut Vec<u8>, n: u64, b: &[u8]) {
        varint(out, n << 3 | 2);
        varint(out, b.len() as u64);
        out.extend_from_slice(b);
    }
    let mut out = Vec::new();
    for i in 0..m.pieces.len() {
        let mut p = Vec::new();
        bytes(&mut p, 1, m.pieces[i].as_bytes());
        varint(&mut p, 2 << 3 | 5);
        p.extend_from_slice(&m.scores[i].to_le_bytes());
        // like the real files: the default type is not written
        if m.types[i] != 1 {
            int(&mut p, 3, u64::from(m.types[i]));
        }
        bytes(&mut out, 1, &p);
    }
    let mut t = Vec::new();
    int(&mut t, 3, 1);
    int(&mut t, 24, u64::from(m.whitespace_as_suffix));
    int(&mut t, 35, u64::from(m.byte_fallback));
    bytes(&mut out, 2, &t);
    let mut n = Vec::new();
    if !m.charsmap.is_empty() {
        bytes(&mut n, 2, &m.charsmap);
    }
    int(&mut n, 3, u64::from(m.add_dummy_prefix));
    int(&mut n, 4, u64::from(m.remove_extra_whitespaces));
    bytes(&mut out, 3, &n);
    out
}
