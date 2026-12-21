//! The `decoder` of a `tokenizer.json`: `Sequence`, `ByteLevel`, `Metaspace`, `WordPiece`, `Replace`, `ByteFallback`, `Fuse`,
//! `Strip`. (`CTC` is refused.) A decoder turns the list of token texts into the list of strings that are joined into the text.

use serde_json::Value as Json;

use super::normalizer::{replace_all, Pat};
use super::pretok::{char_byte, metaspace_params, Scheme};
use super::{unsupported, TjResult};

#[derive(Debug, Clone)]
pub enum Decoder {
    Sequence(Vec<Decoder>),
    ByteLevel,
    Metaspace { rep: char, scheme: Scheme },
    WordPiece { prefix: String, cleanup: bool },
    Replace { pat: Pat, content: String },
    ByteFallback,
    Fuse,
    Strip { content: char, start: usize, stop: usize },
}

impl Decoder {
    pub fn from_json(v: &Json) -> TjResult<Decoder> {
        Self::from_json_depth(v, 0)
    }

    fn from_json_depth(v: &Json, depth: usize) -> TjResult<Decoder> {
        if depth > 16 {
            return Err(unsupported("decoders nested too deeply"));
        }
        let ty = v.get("type").and_then(|t| t.as_str()).ok_or_else(|| unsupported("a decoder without a type"))?;
        Ok(match ty {
            "Sequence" => {
                let list = v.get("decoders").and_then(|a| a.as_array()).ok_or_else(|| unsupported("Sequence decoder without a list"))?;
                let mut out = Vec::with_capacity(list.len());
                for d in list {
                    out.push(Self::from_json_depth(d, depth + 1)?);
                }
                Decoder::Sequence(out)
            }
            "ByteLevel" => Decoder::ByteLevel,
            "Metaspace" => {
                let (rep, scheme) = metaspace_params(v)?;
                Decoder::Metaspace { rep, scheme }
            }
            "WordPiece" => Decoder::WordPiece {
                prefix: v.get("prefix").and_then(|s| s.as_str()).unwrap_or("##").to_string(),
                cleanup: v.get("cleanup").and_then(|b| b.as_bool()).unwrap_or(true),
            },
            "Replace" => Decoder::Replace {
                pat: Pat::from_json(v.get("pattern").ok_or_else(|| unsupported("Replace decoder without a pattern"))?)?,
                content: v.get("content").and_then(|s| s.as_str()).ok_or_else(|| unsupported("Replace decoder without content"))?.to_string(),
            },
            "ByteFallback" => Decoder::ByteFallback,
            "Fuse" => Decoder::Fuse,
            "Strip" => {
                let content = v.get("content").and_then(|s| s.as_str()).and_then(|s| s.chars().next()).ok_or_else(|| unsupported("Strip decoder without content"))?;
                let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0).min(1_000_000) as usize;
                Decoder::Strip { content, start: n("start"), stop: n("stop") }
            }
            other => return Err(unsupported(&format!("decoder {other}"))),
        })
    }

    pub fn chain(&self, tokens: Vec<String>) -> TjResult<Vec<String>> {
        match self {
            Decoder::Sequence(v) => {
                let mut cur = tokens;
                for d in v {
                    cur = d.chain(cur)?;
                }
                Ok(cur)
            }
            Decoder::ByteLevel => {
                // every token's characters back to bytes (a character outside the table keeps its own UTF-8 bytes), one lossy decode
                let mut bytes: Vec<u8> = Vec::new();
                for t in &tokens {
                    let mapped: Option<Vec<u8>> = t.chars().map(char_byte).collect();
                    match mapped {
                        Some(b) => bytes.extend(b),
                        None => bytes.extend_from_slice(t.as_bytes()),
                    }
                }
                Ok(vec![String::from_utf8_lossy(&bytes).into_owned()])
            }
            Decoder::Metaspace { rep, scheme } => Ok(tokens
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    let mut s: String = t.chars().map(|c| if c == *rep { ' ' } else { c }).collect();
                    if i == 0 && *scheme != Scheme::Never && s.starts_with(' ') {
                        s.remove(0);
                    }
                    s
                })
                .collect()),
            Decoder::WordPiece { prefix, cleanup } => Ok(tokens
                .into_iter()
                .enumerate()
                .map(|(i, t)| {
                    let mut s = if i == 0 {
                        t
                    } else {
                        match t.strip_prefix(prefix.as_str()) {
                            Some(rest) => rest.to_string(),
                            None => format!(" {t}"),
                        }
                    };
                    if *cleanup {
                        s = wordpiece_cleanup(&s);
                    }
                    s
                })
                .collect()),
            Decoder::Replace { pat, content } => {
                let mut out = Vec::with_capacity(tokens.len());
                for t in &tokens {
                    out.push(replace_all(pat, t, content)?);
                }
                Ok(out)
            }
            Decoder::ByteFallback => {
                let mut out: Vec<String> = Vec::with_capacity(tokens.len());
                let mut buf: Vec<u8> = Vec::new();
                let flush = |buf: &mut Vec<u8>, out: &mut Vec<String>| {
                    if buf.is_empty() {
                        return;
                    }
                    match String::from_utf8(buf.clone()) {
                        Ok(s) => out.push(s),
                        Err(_) => {
                            for _ in 0..buf.len() {
                                out.push("\u{fffd}".to_string());
                            }
                        }
                    }
                    buf.clear();
                };
                for t in tokens {
                    match parse_byte_token(&t) {
                        Some(b) => buf.push(b),
                        None => {
                            flush(&mut buf, &mut out);
                            out.push(t);
                        }
                    }
                }
                flush(&mut buf, &mut out);
                Ok(out)
            }
            Decoder::Fuse => Ok(vec![tokens.concat()]),
            Decoder::Strip { content, start, stop } => Ok(tokens
                .into_iter()
                .map(|t| {
                    let chars: Vec<char> = t.chars().collect();
                    let mut start_cut = 0;
                    for (i, c) in chars.iter().enumerate().take(*start) {
                        if c == content {
                            start_cut = i + 1;
                        } else {
                            break;
                        }
                    }
                    let mut stop_cut = chars.len();
                    for i in 0..*stop {
                        if i >= chars.len() {
                            break;
                        }
                        let index = chars.len() - i - 1;
                        if chars[index] == *content {
                            stop_cut = index;
                        } else {
                            break;
                        }
                    }
                    if start_cut >= stop_cut {
                        String::new()
                    } else {
                        chars[start_cut..stop_cut].iter().collect()
                    }
                })
                .collect()),
        }
    }
}

/// `<0xAB>` -> the byte.
fn parse_byte_token(t: &str) -> Option<u8> {
    let h = t.strip_prefix("<0x")?.strip_suffix('>')?;
    if h.len() != 2 {
        return None;
    }
    u8::from_str_radix(h, 16).ok()
}

fn wordpiece_cleanup(s: &str) -> String {
    s.replace(" .", ".")
        .replace(" ?", "?")
        .replace(" !", "!")
        .replace(" ,", ",")
        .replace(" ' ", "'")
        .replace(" n't", "n't")
        .replace(" 'm", "'m")
        .replace(" do not", " don't")
        .replace(" 's", "'s")
        .replace(" 've", "'ve")
        .replace(" 're", "'re")
}
