//! The `post_processor` of a `tokenizer.json`: `TemplateProcessing`, `RobertaProcessing`, `BertProcessing`, `ByteLevel` (no-op
//! on ids) and `Sequence`. Inserts BOS/EOS/CLS/SEP and gives the type ids of a sentence pair.

use std::collections::HashMap;

use serde_json::Value as Json;

use super::{unsupported, TjResult};

/// Ids and segment (type) ids of one encoded sequence or of the final result.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Encoding {
    pub ids: Vec<u32>,
    pub type_ids: Vec<u32>,
}

impl Encoding {
    pub fn new(ids: Vec<u32>, type_id: u32) -> Encoding {
        let type_ids = vec![type_id; ids.len()];
        Encoding { ids, type_ids }
    }
    fn push(&mut self, id: u32, ty: u32) {
        self.ids.push(id);
        self.type_ids.push(ty);
    }
    fn extend(&mut self, other: &Encoding, ty: Option<u32>) {
        for (i, id) in other.ids.iter().enumerate() {
            self.push(*id, ty.unwrap_or_else(|| other.type_ids.get(i).copied().unwrap_or(0)));
        }
    }
}

#[derive(Debug, Clone)]
enum Piece {
    Special(String, u32),
    /// `false` = `$A`, `true` = `$B`
    Seq(bool, u32),
}

#[derive(Debug, Clone)]
pub struct Template {
    single: Vec<Piece>,
    pair: Option<Vec<Piece>>,
    specials: HashMap<String, Vec<u32>>,
}

#[derive(Debug, Clone)]
pub enum Post {
    Template(Template),
    Roberta { sep: (String, u32), cls: (String, u32) },
    Bert { sep: (String, u32), cls: (String, u32) },
    ByteLevel,
    Sequence(Vec<Post>),
}

fn pieces_of(v: Option<&Json>, specials: &HashMap<String, Vec<u32>>) -> TjResult<Vec<Piece>> {
    let list = v.and_then(|x| x.as_array()).ok_or_else(|| unsupported("a template is not a list of pieces"))?;
    let mut out = Vec::with_capacity(list.len());
    for p in list {
        let ty = |o: &Json| o.get("type_id").and_then(|t| t.as_u64()).unwrap_or(0) as u32;
        if let Some(s) = p.get("SpecialToken") {
            let id = s.get("id").and_then(|i| i.as_str()).ok_or_else(|| unsupported("a template SpecialToken without an id"))?;
            if !specials.contains_key(id) {
                return Err(unsupported(&format!("template token {id:?} is not in special_tokens")));
            }
            out.push(Piece::Special(id.to_string(), ty(s)));
        } else if let Some(s) = p.get("Sequence") {
            let which = match s.get("id").and_then(|i| i.as_str()) {
                Some("A") => false,
                Some("B") => true,
                _ => return Err(unsupported("a template Sequence id is not A or B")),
            };
            out.push(Piece::Seq(which, ty(s)));
        } else {
            return Err(unsupported("a template piece that is neither SpecialToken nor Sequence"));
        }
    }
    Ok(out)
}

fn tok_id(v: &Json, key: &str) -> TjResult<(String, u32)> {
    match v.get(key).and_then(|a| a.as_array()).map(|a| a.as_slice()) {
        Some([t, i]) => match (t.as_str(), i.as_u64()) {
            (Some(t), Some(i)) if i <= u32::MAX as u64 => Ok((t.to_string(), i as u32)),
            _ => Err(unsupported(&format!("{key} is not [token, id]"))),
        },
        _ => Err(unsupported(&format!("{key} is not [token, id]"))),
    }
}

impl Post {
    pub fn from_json(v: &Json) -> TjResult<Post> {
        Self::from_json_depth(v, 0)
    }

    fn from_json_depth(v: &Json, depth: usize) -> TjResult<Post> {
        if depth > 16 {
            return Err(unsupported("post-processors nested too deeply"));
        }
        let ty = v.get("type").and_then(|t| t.as_str()).ok_or_else(|| unsupported("a post-processor without a type"))?;
        Ok(match ty {
            "TemplateProcessing" => {
                let mut specials: HashMap<String, Vec<u32>> = HashMap::new();
                if let Some(obj) = v.get("special_tokens").and_then(|s| s.as_object()) {
                    for (name, e) in obj {
                        let ids = e.get("ids").and_then(|a| a.as_array()).ok_or_else(|| unsupported("special_tokens entry without ids"))?;
                        let mut out = Vec::with_capacity(ids.len());
                        for i in ids {
                            out.push(i.as_u64().filter(|x| *x <= u32::MAX as u64).ok_or_else(|| unsupported("a special token id is not a number"))? as u32);
                        }
                        specials.insert(name.clone(), out);
                    }
                }
                let single = pieces_of(v.get("single"), &specials)?;
                let pair = match v.get("pair") {
                    None | Some(Json::Null) => None,
                    p => Some(pieces_of(p, &specials)?),
                };
                Post::Template(Template { single, pair, specials })
            }
            "RobertaProcessing" => Post::Roberta { sep: tok_id(v, "sep")?, cls: tok_id(v, "cls")? },
            "BertProcessing" => Post::Bert { sep: tok_id(v, "sep")?, cls: tok_id(v, "cls")? },
            "ByteLevel" => Post::ByteLevel,
            "Sequence" => {
                let list = v.get("processors").and_then(|a| a.as_array()).ok_or_else(|| unsupported("Sequence post-processor without a list"))?;
                let mut out = Vec::with_capacity(list.len());
                for p in list {
                    out.push(Self::from_json_depth(p, depth + 1)?);
                }
                Post::Sequence(out)
            }
            other => return Err(unsupported(&format!("post-processor {other}"))),
        })
    }

    /// Number of special tokens the processor adds to a single sequence (for the caller's budget arithmetic).
    pub fn added_for_single(&self) -> usize {
        match self {
            Post::Template(t) => t.single.iter().map(|p| if let Piece::Special(n, _) = p { t.specials.get(n).map_or(0, |v| v.len()) } else { 0 }).sum(),
            Post::Roberta { .. } | Post::Bert { .. } => 2,
            Post::ByteLevel => 0,
            Post::Sequence(v) => v.iter().map(|p| p.added_for_single()).sum(),
        }
    }

    /// One or two sequences in, one or two out (`Sequence` feeds each processor with the result of the previous one).
    pub fn process(&self, encs: Vec<Encoding>, add_special: bool) -> TjResult<Vec<Encoding>> {
        if encs.is_empty() {
            return Ok(encs);
        }
        match self {
            Post::ByteLevel => Ok(encs),
            Post::Sequence(v) => {
                let mut cur = encs;
                for p in v {
                    cur = p.process(cur, add_special)?;
                }
                Ok(cur)
            }
            Post::Template(t) => {
                let pieces = if encs.len() >= 2 {
                    t.pair.as_ref().ok_or_else(|| unsupported("this template has no pair form"))?
                } else {
                    &t.single
                };
                let mut out = Encoding::default();
                for p in pieces {
                    match p {
                        Piece::Seq(is_b, ty) => {
                            let src = encs.get(usize::from(*is_b)).ok_or_else(|| unsupported("the template uses $B but there is one sequence"))?;
                            out.extend(src, Some(*ty));
                        }
                        Piece::Special(name, ty) => {
                            if add_special {
                                for id in t.specials.get(name).map(|v| v.as_slice()).unwrap_or(&[]) {
                                    out.push(*id, *ty);
                                }
                            }
                        }
                    }
                }
                Ok(vec![out])
            }
            Post::Roberta { sep, cls } => {
                if !add_special {
                    return Ok(encs);
                }
                let mut out = Encoding::default();
                out.push(cls.1, 0);
                out.extend(&encs[0], Some(0));
                out.push(sep.1, 0);
                if let Some(b) = encs.get(1) {
                    out.push(sep.1, 0);
                    out.extend(b, Some(0));
                    out.push(sep.1, 0);
                }
                Ok(vec![out])
            }
            Post::Bert { sep, cls } => {
                if !add_special {
                    return Ok(encs);
                }
                let mut out = Encoding::default();
                out.push(cls.1, 0);
                out.extend(&encs[0], Some(0));
                out.push(sep.1, 0);
                if let Some(b) = encs.get(1) {
                    out.extend(b, Some(1));
                    out.push(sep.1, 1);
                }
                Ok(vec![out])
            }
        }
    }
}

impl Post {
    /// Does the single-sequence template write a special token (a BOS or CLS)? The same rule as `tokenizer::template_adds_special`
    /// of the metadata converter: a `TemplateProcessing` whose `single` template has a special token, also inside a `Sequence`.
    pub fn adds_special(&self) -> bool {
        match self {
            Post::Template(t) => t.single.iter().any(|p| matches!(p, Piece::Special(..))),
            Post::Sequence(v) => v.iter().any(Post::adds_special),
            _ => false,
        }
    }
}
