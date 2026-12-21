//! The `normalizer` of a `tokenizer.json`: `Sequence`, `NFC`, `NFD`, `NFKC`, `NFKD`, `Lowercase`, `StripAccents`, `Strip`,
//! `Prepend`, `Append`, `Replace`, `BertNormalizer`, `Nmt` and `Precompiled` (the SentencePiece character map).

use serde_json::Value as Json;

use super::precompiled::Precompiled;
use super::regex::Regex;
use super::uni;
use super::{plant, unsupported, TjResult};

/// A `Replace`/`Split` pattern: a literal string or a regular expression.
#[derive(Debug, Clone)]
pub enum Pat {
    Str(String),
    Re(Regex),
}

impl Pat {
    pub fn from_json(v: &Json) -> TjResult<Pat> {
        if let Some(s) = v.get("String").and_then(|s| s.as_str()) {
            if s.is_empty() {
                return Err(unsupported("an empty string pattern"));
            }
            return Ok(Pat::Str(s.to_string()));
        }
        if let Some(r) = v.get("Regex").and_then(|s| s.as_str()) {
            return Regex::new(r).map(Pat::Re).map_err(|e| unsupported(&e));
        }
        Err(unsupported("a pattern that is neither {\"String\"} nor {\"Regex\"}"))
    }

    /// Non-overlapping matches as `(start, end)` in CHARACTERS of `chars`.
    pub fn find_all(&self, chars: &[char]) -> TjResult<Vec<(usize, usize)>> {
        match self {
            Pat::Re(r) => r.find_all(chars).map_err(|e| unsupported(&e)),
            Pat::Str(s) => {
                let needle: Vec<char> = s.chars().collect();
                let mut out = Vec::new();
                let mut i = 0;
                while i + needle.len() <= chars.len() {
                    if chars[i..i + needle.len()] == needle[..] {
                        out.push((i, i + needle.len()));
                        i += needle.len();
                    } else {
                        i += 1;
                    }
                }
                Ok(out)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum Normalizer {
    Sequence(Vec<Normalizer>),
    Nfc,
    Nfd,
    Nfkc,
    Nfkd,
    Lowercase,
    StripAccents,
    Strip { left: bool, right: bool },
    Prepend(String),
    Append(String),
    Replace { pat: Pat, content: String },
    Bert { clean_text: bool, chinese: bool, strip_accents: Option<bool>, lowercase: bool },
    Nmt,
    Precompiled(Precompiled),
}

fn bool_of(v: &Json, key: &str, default: bool) -> bool {
    v.get(key).and_then(|b| b.as_bool()).unwrap_or(default)
}

impl Normalizer {
    pub fn from_json(v: &Json) -> TjResult<Normalizer> {
        Self::from_json_depth(v, 0)
    }

    fn from_json_depth(v: &Json, depth: usize) -> TjResult<Normalizer> {
        if depth > 16 {
            return Err(unsupported("normalizers nested too deeply"));
        }
        let ty = v.get("type").and_then(|t| t.as_str()).ok_or_else(|| unsupported("a normalizer without a type"))?;
        Ok(match ty {
            "Sequence" => {
                let list = v.get("normalizers").and_then(|a| a.as_array()).ok_or_else(|| unsupported("Sequence normalizer without a list"))?;
                let mut out = Vec::with_capacity(list.len());
                for n in list {
                    out.push(Self::from_json_depth(n, depth + 1)?);
                }
                Normalizer::Sequence(out)
            }
            "NFC" => Normalizer::Nfc,
            "NFD" => Normalizer::Nfd,
            "NFKC" => Normalizer::Nfkc,
            "NFKD" => Normalizer::Nfkd,
            "Lowercase" => Normalizer::Lowercase,
            "StripAccents" => Normalizer::StripAccents,
            "Strip" => Normalizer::Strip { left: bool_of(v, "strip_left", true), right: bool_of(v, "strip_right", true) },
            "Prepend" => Normalizer::Prepend(v.get("prepend").and_then(|s| s.as_str()).ok_or_else(|| unsupported("Prepend without text"))?.to_string()),
            "Append" => Normalizer::Append(v.get("append").and_then(|s| s.as_str()).ok_or_else(|| unsupported("Append without text"))?.to_string()),
            "Replace" => {
                let pat = Pat::from_json(v.get("pattern").ok_or_else(|| unsupported("Replace without a pattern"))?)?;
                let content = v.get("content").and_then(|s| s.as_str()).ok_or_else(|| unsupported("Replace without content"))?.to_string();
                Normalizer::Replace { pat, content }
            }
            "BertNormalizer" => Normalizer::Bert {
                clean_text: bool_of(v, "clean_text", true),
                chinese: bool_of(v, "handle_chinese_chars", true),
                strip_accents: v.get("strip_accents").and_then(|b| b.as_bool()),
                lowercase: bool_of(v, "lowercase", true),
            },
            "Nmt" => Normalizer::Nmt,
            "Precompiled" => {
                let b64 = v.get("precompiled_charsmap").and_then(|s| s.as_str()).ok_or_else(|| unsupported("Precompiled without precompiled_charsmap"))?;
                Normalizer::Precompiled(Precompiled::from_base64(b64)?)
            }
            other => return Err(unsupported(&format!("normalizer {other}"))),
        })
    }

    pub fn apply(&self, text: &str) -> TjResult<String> {
        Ok(match self {
            Normalizer::Sequence(v) => {
                let mut s = text.to_string();
                if plant(5) {
                    // planted bug 5: the members of a Sequence run in the wrong order
                    for n in v.iter().rev() {
                        s = n.apply(&s)?;
                    }
                } else {
                    for n in v {
                        s = n.apply(&s)?;
                    }
                }
                s
            }
            Normalizer::Nfc => uni::nfc(text),
            Normalizer::Nfd => uni::nfd(text),
            Normalizer::Nfkc => uni::nfkc(text),
            Normalizer::Nfkd => uni::nfkd(text),
            Normalizer::Lowercase => lowercase(text),
            Normalizer::StripAccents => strip_accents(text),
            Normalizer::Strip { left, right } => {
                let mut s = text;
                if *left {
                    s = s.trim_start_matches(char::is_whitespace);
                }
                if *right {
                    s = s.trim_end_matches(char::is_whitespace);
                }
                s.to_string()
            }
            Normalizer::Prepend(p) => {
                if text.is_empty() {
                    String::new()
                } else {
                    format!("{p}{text}")
                }
            }
            Normalizer::Append(p) => {
                if text.is_empty() {
                    String::new()
                } else {
                    format!("{text}{p}")
                }
            }
            Normalizer::Replace { pat, content } => replace_all(pat, text, content)?,
            Normalizer::Bert { clean_text, chinese, strip_accents: sa, lowercase: lc } => {
                let mut s = text.to_string();
                if *clean_text {
                    s = s
                        .chars()
                        .filter(|&c| !(c == '\0' || c == '\u{fffd}' || is_control(c)))
                        .map(|c| if c.is_whitespace() { ' ' } else { c })
                        .collect();
                }
                if *chinese {
                    let mut o = String::with_capacity(s.len());
                    for c in s.chars() {
                        if is_cjk(c) {
                            o.push(' ');
                            o.push(c);
                            o.push(' ');
                        } else {
                            o.push(c);
                        }
                    }
                    s = o;
                }
                if sa.unwrap_or(*lc) {
                    s = strip_accents(&s);
                }
                if *lc {
                    s = lowercase(&s);
                }
                s
            }
            Normalizer::Nmt => text
                .chars()
                .filter_map(|c| match c as u32 {
                    0x0001..=0x0008 | 0x000B | 0x000E..=0x001F | 0x007F | 0x008F | 0x009F => None,
                    0x0009 | 0x000A | 0x000C | 0x000D | 0x1680 | 0x200B..=0x200F | 0x2028 | 0x2029 | 0x2581 | 0xFEFF | 0xFFFD => Some(' '),
                    _ => Some(c),
                })
                .collect(),
            Normalizer::Precompiled(p) => p.normalize(text),
        })
    }
}

/// Replaces every match of `pat` in `text` with `content` (literal text, no group references).
pub fn replace_all(pat: &Pat, text: &str, content: &str) -> TjResult<String> {
    let chars: Vec<char> = text.chars().collect();
    let ms = pat.find_all(&chars)?;
    let mut out = String::with_capacity(text.len());
    let mut prev = 0;
    for (a, b) in ms {
        out.extend(chars[prev..a].iter());
        out.push_str(content);
        prev = b;
    }
    out.extend(chars[prev..].iter());
    Ok(out)
}

/// Per-character lowercase (as the `tokenizers` crate does; no final-sigma rule).
fn lowercase(s: &str) -> String {
    s.chars().flat_map(|c| c.to_lowercase()).collect()
}

/// NFD, then drop the non-spacing marks.
fn strip_accents(s: &str) -> String {
    uni::nfd(s).chars().filter(|c| !uni::is_mn(*c)).collect()
}

fn is_control(c: char) -> bool {
    if c.is_whitespace() {
        return false;
    }
    thread_local! { static C: Option<uni::CatSet> = uni::CatSet::parse("C"); }
    C.with(|s| s.as_ref().is_some_and(|s| s.contains(c)))
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0x20000..=0x2A6DF | 0x2A700..=0x2B73F | 0x2B740..=0x2B81F | 0x2B820..=0x2CEAF | 0xF900..=0xFAFF | 0x2F800..=0x2FA1F)
}
