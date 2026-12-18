//! Tool calls in fragments for the formats whose arguments are not JSON text (A21, item 15; see `incr.rs`).
//!
//! Qwen3-Coder / Qwen3.5 / Qwen4 / Granite 4.2 (`<function=NAME><parameter=K>V</parameter></function>`), MiniCPM5 (`<function name="N"><param name="K">V</param>`),
//! Laguna (`<tool_call>N<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>`) and Gemma 4 (`<|tool_call>call:N{k:V,...}<tool_call|>`) write each argument
//! between tags or marks, and the parser types a value by the declared schema (a string stays text, an integer is read as JSON...). A value therefore exists only
//! when its closing tag (Gemma 4: its closing mark and the `,` or `}` after it) has arrived. This reader sends ONE ARGUMENT AT A TIME:
//! - the first chunk (`Frag::Start`) goes out when the head of the call named an offered function (Gemma 4 and Laguna: the whole name, up to `{` / the first key);
//! - each finished argument goes out as `{"key":value` (the first) or `,"key":value` (the others), made with `J::render(Style::Compact)` of a one-member object
//!   with the brackets cut off, so the concatenation of the pieces plus the final `}` is BYTE-IDENTICAL to the parser's `arguments` (`J::Obj(args).render`);
//! - the closing `}` (or `{}` for a call with no argument) goes out when the closing tag of the call has arrived AND the required arguments are all there.
//!
//! What is checked BEFORE a piece goes out, so a wrong argument is never sent: the argument is declared by the function, it is not repeated, its value fits the
//! declared type (`xml::typed` / Gemma 4 `check`). What can only be known at the end: a missing required argument (the closing `}` is then NOT sent and the call
//! stays incomplete, the stream ends with `buriti_tool_call_error` as for the JSON formats), and text after the call that the parser rejects.
//! The decision of where a value ends needs a look-ahead (`\n</parameter>` counts only when the next thing is `<parameter=` or `</function>`): while the look-ahead
//! is incomplete the reader waits (`R::Need`), so a prefix of the answer never makes it decide differently from the whole text.
//!
//! Not streamed (the call comes whole at the end, as before): a head that is not the expected layout, an unknown function, any argument that does not validate.

use super::super::gemma4::{self, G4Tool, IncErr, IncMem};
use super::super::xml::{self, XmlTool};
use super::super::{minicpm, Style, ToolFormat, J};
use super::{plant21 as plant, Frag, Streamed, R};

const QWEN_FUNC: &str = "<function=";
const QWEN_FUNC_END: &str = "</function>";
const QWEN_PARAM: &str = "<parameter=";
const QWEN_VALUE_END: &str = "\n</parameter>";

const MINI_OPEN: &str = "<function name=\"";
const MINI_PARAM: &str = "<param name=\"";
const MINI_CDATA: &str = "<![CDATA[";
const MINI_PARAM_END: &str = "</param>";

const GLM_OPEN: &str = "<tool_call>";
const GLM_CLOSE: &str = "</tool_call>";
const GLM_KEY: &str = "<arg_key>";
const GLM_KEY_END: &str = "</arg_key>";
const GLM_VAL: &str = "<arg_value>";
const GLM_VAL_END: &str = "</arg_value>";

const G4_OPEN: &str = "<|tool_call>";

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Dialect {
    Qwen,
    MiniCpm,
    Glm,
    Gemma4,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum XSt {
    /// looking for the opener of a call (`later`: a call after the first one)
    Seek { later: bool },
    Head,
    Params,
    Off,
}

enum P {
    Piece { key: String, value: J, used: usize, last: bool },
    Close { used: usize },
}

/// What a value ends at: the value, and the text after its closing tag.
enum Sp<'a> {
    Need,
    Done(&'a str, &'a str),
}

pub struct XIncr {
    dialect: Dialect,
    offered: Vec<String>,
    schemas: Vec<XmlTool>,
    g4: Vec<G4Tool>,
    gen_id: fn() -> String,
    pos: usize,
    started: bool,
    st: XSt,
    calls: Vec<Streamed>,
    /// the function of the call being read, and the arguments already sent for it
    name: String,
    keys: Vec<String>,
    /// Gemma 4: the last argument was read together with the `}` of the call
    ending: bool,
}

impl XIncr {
    pub(super) fn for_format(fmt: &ToolFormat, offered: &[String], gen_id: fn() -> String) -> Option<XIncr> {
        let (dialect, schemas, g4) = match fmt {
            ToolFormat::QwenXml { schemas, .. } | ToolFormat::Qwen4Xml { schemas } | ToolFormat::XmlChat { schemas, .. } => (Dialect::Qwen, schemas.clone(), Vec::new()),
            ToolFormat::MiniCpm { schemas } => (Dialect::MiniCpm, schemas.clone(), Vec::new()),
            ToolFormat::GlmXml { schemas } => (Dialect::Glm, schemas.clone(), Vec::new()),
            ToolFormat::Gemma4 { schemas } => (Dialect::Gemma4, Vec::new(), schemas.clone()),
            _ => return None,
        };
        Some(XIncr {
            dialect,
            offered: offered.to_vec(),
            schemas,
            g4,
            gen_id,
            pos: 0,
            started: false,
            st: XSt::Seek { later: false },
            calls: Vec::new(),
            name: String::new(),
            keys: Vec::new(),
            ending: false,
        })
    }

    pub(super) fn calls(&self) -> &[Streamed] {
        &self.calls
    }

    fn schema(&self) -> Option<&XmlTool> {
        self.schemas.iter().find(|t| t.name == self.name)
    }

    fn offered_ok(&self, name: &str) -> bool {
        plant(9) || self.offered.iter().any(|o| o == name)
    }

    // ---------------------------------------------------------------- where a call starts

    fn find_open(&self, rest: &str, later: bool) -> Option<usize> {
        match self.dialect {
            Dialect::Qwen if later => rest.find("<tool_call>"),
            Dialect::Qwen => xml::find_open(rest, &self.offered),
            Dialect::MiniCpm => minicpm::find_open(rest),
            Dialect::Glm => super::super::laguna::find_open(rest),
            Dialect::Gemma4 => gemma4::find_open(rest),
        }
    }

    // ---------------------------------------------------------------- the head of a call: the name of the function and how many bytes it took

    fn head(&self, rest: &str) -> Result<(String, usize), R> {
        match self.dialect {
            Dialect::Qwen => {
                let body = rest.strip_prefix("<tool_call>").unwrap_or(rest);
                let body = body.trim_start();
                let Some(s) = body.strip_prefix(QWEN_FUNC) else {
                    return Err(if QWEN_FUNC.starts_with(body) { R::Need } else { R::Fail });
                };
                let gt = match s.find('>') {
                    Some(g) => g,
                    None => return Err(if s.len() > 128 { R::Fail } else { R::Need }),
                };
                let name = &s[..gt];
                if !self.offered_ok(name) {
                    return Err(R::Fail);
                }
                Ok((name.to_string(), rest.len() - s[gt + 1..].len()))
            }
            Dialect::MiniCpm => {
                let s = rest.strip_prefix(MINI_OPEN).ok_or(R::Fail)?;
                let q = match s.find('"') {
                    Some(q) => q,
                    None => return Err(if s.len() > 128 { R::Fail } else { R::Need }),
                };
                let name = &s[..q];
                let after = &s[q + 1..];
                match after.strip_prefix('>') {
                    Some(r) => {
                        if !self.offered_ok(name) {
                            return Err(R::Fail);
                        }
                        Ok((name.to_string(), rest.len() - r.len()))
                    }
                    None if after.is_empty() => Err(R::Need),
                    None => Err(R::Fail),
                }
            }
            Dialect::Glm => {
                let body = rest.strip_prefix(GLM_OPEN).unwrap_or(rest);
                let end = [GLM_KEY, GLM_CLOSE].iter().filter_map(|m| body.find(*m)).min();
                let Some(end) = end else {
                    return Err(if body.len() > 128 { R::Fail } else { R::Need });
                };
                let name = body[..end].trim();
                if !self.offered_ok(name) {
                    return Err(R::Fail);
                }
                Ok((name.to_string(), rest.len() - body[end..].len()))
            }
            Dialect::Gemma4 => {
                let body = rest.strip_prefix(G4_OPEN).unwrap_or(rest);
                match gemma4::inc_head(body, &self.offered, &self.g4, plant(9)) {
                    Ok((name, used)) => Ok((name, rest.len() - body.len() + used)),
                    Err(IncErr::Need) => Err(R::Need),
                    Err(IncErr::Fail) => Err(R::Fail),
                }
            }
        }
    }

    // ---------------------------------------------------------------- the arguments

    fn close(&self, used: usize) -> Result<P, R> {
        if !plant(7) {
            match self.dialect {
                Dialect::Gemma4 => {
                    if !gemma4::inc_required(&self.name, &self.g4, &self.keys) {
                        return Err(R::Fail);
                    }
                }
                _ => {
                    if let Some(t) = self.schema() {
                        if t.params.iter().any(|p| p.required && !self.keys.contains(&p.name)) {
                            return Err(R::Fail);
                        }
                    }
                }
            }
        }
        Ok(P::Close { used })
    }

    fn declared(&self, key: &str) -> Result<&xml::XmlParam, R> {
        let p = self.schema().and_then(|t| t.params.iter().find(|p| p.name == key)).ok_or(R::Fail)?;
        if self.keys.iter().any(|k| k == key) {
            return Err(R::Fail);
        }
        Ok(p)
    }

    fn param(&self, rest: &str) -> Result<P, R> {
        match self.dialect {
            Dialect::Qwen => {
                let t = rest.trim_start();
                let lead = rest.len() - t.len();
                if t.is_empty() {
                    return Err(R::Need);
                }
                if t.starts_with(QWEN_FUNC_END) {
                    return self.close(lead + QWEN_FUNC_END.len());
                }
                if QWEN_FUNC_END.starts_with(t) || QWEN_PARAM.starts_with(t) {
                    return Err(R::Need);
                }
                let r = t.strip_prefix(QWEN_PARAM).ok_or(R::Fail)?;
                let gt = r.find('>').ok_or(R::Need)?;
                let pname = &r[..gt];
                if pname.is_empty() || pname.contains(|c: char| c == '<' || c.is_whitespace()) {
                    return Err(R::Fail);
                }
                let v = &r[gt + 1..];
                let v = v.strip_prefix('\n').unwrap_or(v);
                let Sp::Done(raw, next) = split_qwen(v) else { return Err(R::Need) };
                let p = self.declared(pname)?;
                let value = if plant(4) { J::Str(raw.to_string()) } else { xml::typed(raw, p).map_err(|_| R::Fail)? };
                Ok(P::Piece { key: pname.to_string(), value, used: rest.len() - next.len(), last: false })
            }
            Dialect::MiniCpm => {
                let t = rest.trim_start();
                let lead = rest.len() - t.len();
                if t.is_empty() {
                    return Err(R::Need);
                }
                if t.starts_with(QWEN_FUNC_END) {
                    return self.close(lead + QWEN_FUNC_END.len());
                }
                if QWEN_FUNC_END.starts_with(t) || MINI_PARAM.starts_with(t) {
                    return Err(R::Need);
                }
                let r = t.strip_prefix(MINI_PARAM).ok_or(R::Fail)?;
                let q = r.find('"').ok_or(R::Need)?;
                let pname = &r[..q];
                if pname.is_empty() || pname.contains(|c: char| c == '<' || c == '>' || c.is_whitespace()) {
                    return Err(R::Fail);
                }
                let after = &r[q + 1..];
                let v = match after.strip_prefix('>') {
                    Some(v) => v,
                    None if after.is_empty() => return Err(R::Need),
                    None => return Err(R::Fail),
                };
                let Sp::Done(raw, next) = split_mini(v) else { return Err(R::Need) };
                let p = self.declared(pname)?;
                let value = if plant(4) { J::Str(raw.to_string()) } else { minicpm::typed(raw, p).map_err(|_| R::Fail)? };
                Ok(P::Piece { key: pname.to_string(), value, used: rest.len() - next.len(), last: false })
            }
            Dialect::Glm => {
                let t = rest.trim_start();
                let lead = rest.len() - t.len();
                if t.is_empty() {
                    return Err(R::Need);
                }
                if t.starts_with(GLM_CLOSE) {
                    return self.close(lead + GLM_CLOSE.len());
                }
                if GLM_CLOSE.starts_with(t) || GLM_KEY.starts_with(t) {
                    return Err(R::Need);
                }
                let r = t.strip_prefix(GLM_KEY).ok_or(R::Fail)?;
                let ke = r.find(GLM_KEY_END).ok_or(R::Need)?;
                let key = r[..ke].trim();
                if key.is_empty() || key.contains(|c: char| c == '<' || c.is_whitespace()) {
                    return Err(R::Fail);
                }
                let r = r[ke + GLM_KEY_END.len()..].trim_start();
                let Some(v) = r.strip_prefix(GLM_VAL) else {
                    return Err(if r.is_empty() || GLM_VAL.starts_with(r) { R::Need } else { R::Fail });
                };
                let Sp::Done(raw, next) = split_glm(v) else { return Err(R::Need) };
                let p = self.declared(key)?;
                let value = if plant(4) { J::Str(raw.to_string()) } else { xml::typed(raw, p).map_err(|_| R::Fail)? };
                Ok(P::Piece { key: key.to_string(), value, used: rest.len() - next.len(), last: false })
            }
            Dialect::Gemma4 => {
                if self.ending {
                    return self.close(0);
                }
                match gemma4::inc_member(rest, self.keys.is_empty(), &self.name, &self.g4, &self.keys, plant(6), plant(10)) {
                    Ok(IncMem::Close(used)) => self.close(used),
                    Ok(IncMem::Member { key, value, used, last }) => Ok(P::Piece { key, value, used, last }),
                    Err(IncErr::Need) => Err(R::Need),
                    Err(IncErr::Fail) => Err(R::Fail),
                }
            }
        }
    }

    // ---------------------------------------------------------------- the reader

    /// Reads what `all` has now and returns what can go out (cheap to call after every piece: it resumes where it stopped).
    pub(super) fn advance(&mut self, all: &str, from: usize) -> Vec<Frag> {
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            self.pos = from;
        }
        loop {
            match self.st {
                XSt::Off => return out,
                XSt::Seek { later } => {
                    let Some(rest) = all.get(self.pos..) else { return out };
                    match self.find_open(rest, later) {
                        Some(p) => {
                            self.pos += p;
                            self.st = XSt::Head;
                        }
                        None => return out,
                    }
                }
                XSt::Head => {
                    let Some(rest) = all.get(self.pos..) else { return out };
                    match self.head(rest) {
                        Err(R::Need) => return out,
                        Err(R::Fail) => {
                            self.st = XSt::Off;
                            return out;
                        }
                        Ok((name, used)) => {
                            self.pos += used;
                            let index = self.calls.len();
                            let id = (self.gen_id)();
                            out.push(Frag::Start { index, id: id.clone(), name: name.clone() });
                            self.calls.push(Streamed { id, name: name.clone(), args: String::new() });
                            self.name = name;
                            self.keys.clear();
                            self.ending = false;
                            self.st = XSt::Params;
                        }
                    }
                }
                XSt::Params => {
                    let Some(rest) = all.get(self.pos..) else { return out };
                    match self.param(rest) {
                        Err(R::Need) => return out,
                        Err(R::Fail) => {
                            self.st = XSt::Off;
                            return out;
                        }
                        Ok(P::Piece { key, value, used, last }) => {
                            let one = J::Obj(vec![(key.clone(), value)]).render(Style::Compact);
                            let inner = one.get(1..one.len().saturating_sub(1)).unwrap_or("");
                            let lead = if self.keys.is_empty() {
                                "{"
                            } else if plant(2) {
                                ""
                            } else {
                                ","
                            };
                            let text = format!("{lead}{inner}");
                            self.keys.push(key);
                            self.ending = last;
                            self.pos += used;
                            self.push_args(text, &mut out);
                        }
                        Ok(P::Close { used }) => {
                            self.pos += used;
                            let text = if self.keys.is_empty() { "{}" } else if plant(3) { "" } else { "}" };
                            self.push_args(text.to_string(), &mut out);
                            self.ending = false;
                            self.st = if plant(5) { XSt::Off } else { XSt::Seek { later: true } };
                        }
                    }
                }
            }
        }
    }

    fn push_args(&mut self, text: String, out: &mut Vec<Frag>) {
        if text.is_empty() {
            return;
        }
        let index = self.calls.len() - 1;
        if let Some(last) = self.calls.last_mut() {
            last.args.push_str(&text);
        }
        out.push(Frag::Args { index, text });
    }
}

// ---------------------------------------------------------------------------- where a value ends (with the look-ahead the parsers use)

/// Qwen XML (`xml::split_value`): the value ends at the first `\n</parameter>` followed (after an optional newline and spaces) by `<parameter=` or `</function>`.
/// A look-ahead that is empty or only the start of one of the two is NOT decided yet.
fn split_qwen(v: &str) -> Sp<'_> {
    let mut from = 0;
    while let Some(i) = v[from..].find(QWEN_VALUE_END) {
        let at = from + i;
        let after = &v[at + QWEN_VALUE_END.len()..];
        let after = after.strip_prefix('\n').unwrap_or(after);
        let t = after.trim_start();
        if plant(1) || t.starts_with(QWEN_PARAM) || t.starts_with(QWEN_FUNC_END) {
            return Sp::Done(&v[..at], after);
        }
        if t.is_empty() || QWEN_PARAM.starts_with(t) || QWEN_FUNC_END.starts_with(t) {
            return Sp::Need;
        }
        from = at + 1;
    }
    Sp::Need
}

/// MiniCPM5 (`minicpm::split_value`): a CDATA value ends at a `]]>` followed by `</param>`; any other value at the first `</param>`.
fn split_mini(v: &str) -> Sp<'_> {
    let t = v.trim_start();
    if t.is_empty() || (t.len() < MINI_CDATA.len() && MINI_CDATA.starts_with(t)) {
        return Sp::Need;
    }
    match t.strip_prefix(MINI_CDATA) {
        Some(body) => {
            let mut from = 0;
            while let Some(i) = body[from..].find("]]>") {
                let at = from + i;
                let tr = body[at + 3..].trim_start();
                if let Some(next) = tr.strip_prefix(MINI_PARAM_END) {
                    return Sp::Done(&body[..at], next);
                }
                if tr.is_empty() || MINI_PARAM_END.starts_with(tr) {
                    return Sp::Need;
                }
                from = at + 1;
            }
            Sp::Need
        }
        None => match v.find(MINI_PARAM_END) {
            Some(i) => Sp::Done(&v[..i], &v[i + MINI_PARAM_END.len()..]),
            None => Sp::Need,
        },
    }
}

/// Laguna (`laguna::split_value`): the value ends at the first `</arg_value>` followed (after spaces) by `<arg_key>` or `</tool_call>`.
fn split_glm(v: &str) -> Sp<'_> {
    let mut from = 0;
    while let Some(i) = v[from..].find(GLM_VAL_END) {
        let at = from + i;
        let after = &v[at + GLM_VAL_END.len()..];
        let t = after.trim_start();
        if plant(1) || t.starts_with(GLM_KEY) || t.starts_with(GLM_CLOSE) {
            return Sp::Done(&v[..at], after);
        }
        if t.is_empty() || GLM_KEY.starts_with(t) || GLM_CLOSE.starts_with(t) {
            return Sp::Need;
        }
        from = at + 1;
    }
    Sp::Need
}
