//! Tool calls in FRAGMENTS in the stream (A19, item 11; gap G1 of `docs/AGENT-CLIENTS.md`).
//!
//! The OpenAI streaming form sends a call as `delta.tool_calls[i]`: a first chunk with `index`, `id`, `type` and `function.name` (empty `arguments`), then
//! chunks with pieces of the `arguments` text. Until now `ToolStream` kept the whole call until the model finished and sent it in one chunk. `Incr` reads
//! the text of the call AS IT ARRIVES and says what can already go out, for the formats whose arguments are JSON text inside the answer:
//! Hermes (`<tool_call>{"name": N, "arguments": {...}}`), Llama 3 (`{"name": N, "parameters": {...}}`), Mistral Nemo (`[TOOL_CALLS][{...}, ...]`), Ministral and
//! Devstral (`[TOOL_CALLS]N[ARGS]{...}`) and the three Json3 families (SmolLM3 `<tool_call>`, Phi-4-mini `functools[...]`, Granite 3 `<|tool_call|>[...]`).
//! GigaChat (A21) is a JSON format too (`<|function_call|>{"name": N, "arguments": {...}}`, one call per message) and streams like Hermes.
//! DeepSeek-R1-0528 (A26): `<call_begin>function<sep>NAME\n\`\`\`json\n{...}\n\`\`\`<call_end>`, the arguments are the JSON of the fenced block; the next
//! call is read only directly after `<call_end>` (white space apart), as the parser does.
//!
//! A21 (`incr_x.rs`): the formats whose arguments are NOT JSON text stream ONE ARGUMENT AT A TIME: the Qwen XML family (Qwen3-Coder, Qwen3.5, Qwen4, Granite 4.2),
//! MiniCPM5, Laguna and Gemma 4. A value is typed by the declared schema and only known when its closing tag (or, in Gemma 4, its closing mark and the
//! delimiter after it) has arrived, so a fragment carries `{"key":value` for each finished argument and a last one carries the closing `}`; the pieces are
//! made with the same `J::render(Style::Compact)` as the parser, so they add up to the same text. Harmony keeps the whole-call form (the engine's
//! splitter writes the finished call as ONE marker, so nothing of it exists before the end). See the decision text for the reasons.
//!
//! The contract (tested on every call of the `tools/fixtures/tool-prompts/` fixtures and on hand-written hard cases, split at every position):
//! - The fragments, concatenated, are BYTE-IDENTICAL to the `arguments` of the same call in the whole-call form. The parser writes the arguments with
//!   `J::render(Style::Compact)` (no space outside strings, strings re-encoded by `serde_json`); the scanner below makes the same text on the fly (white
//!   space outside strings dropped, escapes decoded and written again as `serde_json` writes the character, a surrogate pair decoded).
//! - `index` is the position of the call in the answer, also across several calls (`[TOOL_CALLS][{..}, {..}]`, several `<tool_call>` blocks).
//! - A call is only STARTED (first chunk) when its head matched the layout up to the `{` of the arguments and its name is an offered function:
//!   `<tool_call>` ws `{` ws `"name"` ws `:` ws `"NAME"` ws `,` ws `"arguments"` ws `:` ws `{`. Any other layout (the key `arguments` before `name`, the arguments
//!   as a text, an unknown function) is NOT streamed: it comes whole at the end, as before, or as the error.
//! - What cannot be taken back: once a call was started it stays sent. When the answer then turns out invalid (the JSON breaks, the schema check of the
//!   parser fails, the model is cut by `max_tokens`) the stream ends with the engine's `finish_reason` and `buriti_tool_call_error`, and the tail text is
//!   NOT repeated as content; the client holds an incomplete call (as with OpenAI itself on a cut call). `openai.rs` and `ToolStream::finish` do this.
//! - When the parser and the scanner disagree (the same key written twice, an extra member after the arguments that changes what the parser reads) the
//!   stream says so in `buriti_tool_call_error` instead of pretending: the check is in `openai.rs` (`fragment_mismatch`).
//!
//! The `/v1/chat/completions`, Anthropic (A24) and Responses (A26) streams turn this on (`ToolStream::stream_fragments`); the Ollama route keeps the
//! whole-call form by design (its stream has no partial calls).

use serde_json::Value;

use super::ToolFormat;

#[path = "incr_x.rs"]
mod x;

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_A19_STREAM=<n>`. Compiled to `false` outside tests.
/// 1: white space outside strings is copied; 2: `\/` is written `\/` (the parser writes `/`); 3: every call has index 0; 4: a function that was not offered
/// is streamed; 5: the closing `}` of the arguments is lost; 6: `\uXXXX` is written as it came (the parser writes the character); 7: after the first call of a
/// list the others are not streamed.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A19_STREAM").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

/// Planted bugs of round a21 (`BURITI_PLANT_A21_FRAG=<n>`; compiled to `false` outside tests). 1: the XML value ends at the first closing tag; 2: no comma between
/// two arguments; 3: the closing `}` of an XML/Gemma call is lost; 4: every XML value stays text; 5: only the first call of an answer is streamed (XML/Gemma);
/// 6: Gemma reads a bare token at the end of the text as finished; 7: the required-argument check at the end of the call is skipped; 8: after the call of a
/// GigaChat answer the reader looks for another one; 9: a function that was not offered is streamed (XML/Gemma); 10: a repeated Gemma key is accepted.
#[cfg(test)]
pub(crate) fn plant21(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A21_FRAG").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant21(_: u8) -> bool {
    false
}

/// Planted bugs of round a26 (`BURITI_PLANT_A26_FRAG=<n>`; compiled to `false` outside tests). 1: DeepSeek is not streamed; 2: only its first call is streamed;
/// 3: after a DeepSeek call the reader looks for another opener anywhere in the text; 4: a DeepSeek call without `<calls_begin>` is not read; 5: the Responses
/// stream does not turn the fragments on; 6: Responses sends a streamed call again, whole; 7: Responses keeps the text item open when a call starts; 8: a
/// Responses delta loses its first character (from the second piece on); 9: Responses marks a broken call `completed`; 10: Responses does not close a call
/// before the next one.
#[cfg(test)]
pub(crate) fn plant26(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A26_FRAG").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant26(_: u8) -> bool {
    false
}

/// What can go out now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Frag {
    /// First chunk of a call: `id`, `type: "function"`, `function.name`, empty `arguments`.
    Start { index: usize, id: String, name: String },
    /// A piece of the `arguments` text.
    Args { index: usize, text: String },
}

/// What was sent for one call (the stream compares it with the parsed call at the end).
#[derive(Clone, Debug)]
pub struct Streamed {
    pub id: String,
    pub name: String,
    pub args: String,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Shape {
    /// each call has its own opener (`<tool_call>`): `opener` ws object
    Single,
    /// the whole answer is the object (Llama 3)
    Bare,
    /// `opener` ws `[` object (`,` object)* `]` (the `[` is part of the opener when it ends with it: `functools[`)
    List,
    /// `[TOOL_CALLS]NAME[ARGS]{json}`, repeated
    MistralArgs,
    /// GigaChat: `<|function_call|>` ws object, ONE call (a second marker makes the whole answer invalid, so nothing after the first call is streamed)
    Giga,
    /// DeepSeek-R1-0528: `[<calls_begin>]` ws (`<call_begin>function<sep>NAME` newline, fenced json block, `<call_end>`)+
    R1,
}

enum St {
    Seek,
    Head { later: bool },
    Args(Scan),
    Tail,
    Off,
}

enum R {
    Need,
    Fail,
}

/// A cursor over the bytes after `pos`; every step says `Need` when the text ends before it is decided and `Fail` when it cannot match.
struct Cur<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> Cur<'a> {
    fn ws(&mut self) -> Result<(), R> {
        while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
        if self.i >= self.b.len() {
            Err(R::Need)
        } else {
            Ok(())
        }
    }
    fn peek(&self) -> Result<u8, R> {
        self.b.get(self.i).copied().ok_or(R::Need)
    }
    fn lit(&mut self, l: &str) -> Result<(), R> {
        for &c in l.as_bytes() {
            match self.b.get(self.i) {
                None => return Err(R::Need),
                Some(&x) if x == c => self.i += 1,
                Some(_) => return Err(R::Fail),
            }
        }
        Ok(())
    }
    /// `"key"` for one of `keys`.
    fn key(&mut self, keys: &[&str]) -> Result<(), R> {
        let rest = &self.b[self.i..];
        let mut need = false;
        for k in keys {
            let want = format!("\"{k}\"");
            let w = want.as_bytes();
            if rest.len() >= w.len() {
                if &rest[..w.len()] == w {
                    self.i += w.len();
                    return Ok(());
                }
            } else if w.starts_with(rest) {
                need = true;
            }
        }
        Err(if need { R::Need } else { R::Fail })
    }
    /// A JSON string without escapes, at most `max` bytes.
    fn plain_string(&mut self, max: usize) -> Result<String, R> {
        self.lit("\"")?;
        let from = self.i;
        loop {
            match self.b.get(self.i) {
                None => return Err(R::Need),
                Some(b'"') => break,
                Some(b'\\') => return Err(R::Fail),
                Some(_) => self.i += 1,
            }
            if self.i - from > max {
                return Err(R::Fail);
            }
        }
        let s = String::from_utf8(self.b[from..self.i].to_vec()).map_err(|_| R::Fail)?;
        self.i += 1;
        Ok(s)
    }
    /// The `{` that opens the arguments (not consumed).
    fn expect_object(&mut self) -> Result<(), R> {
        if self.peek()? == b'{' {
            Ok(())
        } else {
            Err(R::Fail)
        }
    }
}

enum Esc {
    None,
    Slash,
    /// collecting the 4 hex digits of `\uXXXX`; `hi` is a high surrogate read just before
    Hex { n: u8, acc: u32, hi: Option<u32> },
    /// after a high surrogate: expecting `\` (stage 0) and `u` (stage 1)
    Pair { hi: u32, stage: u8 },
}

enum Res {
    More,
    Done,
    Fail,
}

/// The arguments object as it is written, turned into what `J::render(Style::Compact)` of the parsed value writes.
struct Scan {
    depth: usize,
    in_str: bool,
    esc: Esc,
}

const MAX_DEPTH: usize = 64;

const K_ARGS: &[&str] = &["arguments"];
const K_ARGS_OR_PARAMS: &[&str] = &["arguments", "parameters"];
const K_PARAMS_OR_ARGS: &[&str] = &["parameters", "arguments"];
const K_NONE: &[&str] = &[];

/// The text `serde_json` writes for one character inside a string (no quotes).
fn encoded(ch: char) -> String {
    let s = serde_json::to_string(&ch.to_string()).unwrap_or_else(|_| "\"\"".into());
    s[1..s.len() - 1].to_string()
}

impl Scan {
    fn new() -> Scan {
        Scan { depth: 0, in_str: false, esc: Esc::None }
    }

    fn feed(&mut self, c: char, out: &mut String) -> Res {
        if !self.in_str {
            match c {
                ' ' | '\t' | '\n' | '\r' => {
                    if plant(1) {
                        out.push(c);
                    }
                }
                '"' => {
                    self.in_str = true;
                    out.push('"');
                }
                '{' | '[' => {
                    self.depth += 1;
                    if self.depth > MAX_DEPTH {
                        return Res::Fail;
                    }
                    out.push(c);
                }
                '}' | ']' => {
                    if self.depth == 0 {
                        return Res::Fail;
                    }
                    self.depth -= 1;
                    if !(plant(5) && self.depth == 0) {
                        out.push(c);
                    }
                    if self.depth == 0 {
                        return Res::Done;
                    }
                }
                other => out.push(other),
            }
            return Res::More;
        }
        match std::mem::replace(&mut self.esc, Esc::None) {
            Esc::None => match c {
                '"' => {
                    self.in_str = false;
                    out.push('"');
                }
                '\\' => self.esc = Esc::Slash,
                c if (c as u32) < 0x20 => return Res::Fail,
                c => out.push(c),
            },
            Esc::Slash => {
                let ch = match c {
                    '"' => '"',
                    '\\' => '\\',
                    '/' => {
                        if plant(2) {
                            out.push_str("\\/");
                            return Res::More;
                        }
                        '/'
                    }
                    'b' => '\u{8}',
                    'f' => '\u{c}',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => {
                        self.esc = Esc::Hex { n: 0, acc: 0, hi: None };
                        return Res::More;
                    }
                    _ => return Res::Fail,
                };
                out.push_str(&encoded(ch));
            }
            Esc::Hex { n, acc, hi } => {
                let Some(d) = c.to_digit(16) else { return Res::Fail };
                let (n, acc) = (n + 1, acc * 16 + d);
                if n < 4 {
                    self.esc = Esc::Hex { n, acc, hi };
                    return Res::More;
                }
                match hi {
                    Some(h) => {
                        if !(0xDC00..=0xDFFF).contains(&acc) {
                            return Res::Fail;
                        }
                        match char::from_u32(0x10000 + ((h - 0xD800) << 10) + (acc - 0xDC00)) {
                            Some(ch) => out.push_str(&encoded(ch)),
                            None => return Res::Fail,
                        }
                    }
                    None if (0xD800..=0xDBFF).contains(&acc) => self.esc = Esc::Pair { hi: acc, stage: 0 },
                    None if (0xDC00..=0xDFFF).contains(&acc) => return Res::Fail,
                    None => match char::from_u32(acc) {
                        Some(ch) if plant(6) => {
                            let _ = ch;
                            out.push_str(&format!("\\u{acc:04x}"));
                        }
                        Some(ch) => out.push_str(&encoded(ch)),
                        None => return Res::Fail,
                    },
                }
            }
            Esc::Pair { hi, stage } => {
                if stage == 0 && c == '\\' {
                    self.esc = Esc::Pair { hi, stage: 1 };
                } else if stage == 1 && c == 'u' {
                    self.esc = Esc::Hex { n: 0, acc: 0, hi: Some(hi) };
                } else {
                    return Res::Fail;
                }
            }
        }
        Res::More
    }
}

/// The incremental reader of one answer (see the module text): the JSON formats (`JsonIncr`) and, since A21, the formats whose arguments are written as
/// XML or key/value text (`x::XIncr`: Qwen XML family, MiniCPM5, Laguna, Gemma 4), which stream one argument at a time.
pub enum Incr {
    Json(JsonIncr),
    X(x::XIncr),
}

/// Stream the XML family one argument per chunk in the program? OFF (lead, 2026-12-18): see `tools.rs`; the code and its tests stay for a later,
/// safe design (hold the call until every argument is checked, or send the bad call as text without retracting anything).
pub const STREAM_XML_ARGS: bool = false;

impl Incr {
    pub fn is_xml(&self) -> bool {
        matches!(self, Incr::X(_))
    }

    /// `None` for the formats that keep the whole-call form.
    pub fn for_format(fmt: &ToolFormat, offered: &[String], gen_id: fn() -> String) -> Option<Incr> {
        if let Some(j) = JsonIncr::for_format(fmt, offered, gen_id) {
            return Some(Incr::Json(j));
        }
        x::XIncr::for_format(fmt, offered, gen_id).map(Incr::X)
    }

    /// How many calls were started.
    pub fn started(&self) -> usize {
        self.calls().len()
    }

    /// What was sent for each started call.
    pub fn calls(&self) -> &[Streamed] {
        match self {
            Incr::Json(j) => j.calls(),
            Incr::X(x) => x.calls(),
        }
    }

    /// Reads what `all` has now and returns what can go out (see `JsonIncr::advance`).
    pub fn advance(&mut self, all: &str, from: usize) -> Vec<Frag> {
        match self {
            Incr::Json(j) => j.advance(all, from),
            Incr::X(x) => x.advance(all, from),
        }
    }
}

pub struct JsonIncr {
    shape: Shape,
    opener: &'static str,
    keys: &'static [&'static str],
    offered: Vec<String>,
    gen_id: fn() -> String,
    pos: usize,
    started: bool,
    st: St,
    calls: Vec<Streamed>,
}

impl JsonIncr {
    /// `None` for the formats that keep the whole-call form.
    pub fn for_format(fmt: &ToolFormat, offered: &[String], gen_id: fn() -> String) -> Option<JsonIncr> {
        use super::{fam3::Kind as K3, mistral::Kind as KM};
        let (shape, opener, keys): (Shape, &'static str, &'static [&'static str]) = match fmt {
            ToolFormat::Hermes { .. } => (Shape::Single, "<tool_call>", K_ARGS_OR_PARAMS),
            ToolFormat::Llama3 => (Shape::Bare, "", K_PARAMS_OR_ARGS),
            ToolFormat::Mistral { kind: KM::Json } => (Shape::List, super::mistral::OPEN, K_ARGS),
            ToolFormat::Mistral { kind: KM::Args } => (Shape::MistralArgs, super::mistral::OPEN, K_NONE),
            ToolFormat::Json3 { kind, .. } => match kind {
                K3::SmolXml => (Shape::Single, kind.opener(), K_ARGS),
                K3::Phi4Mini | K3::Granite3 => (Shape::List, kind.opener(), K_ARGS),
            },
            // A21: GigaChat writes ONE call per message, `<|function_call|>{"name": N, "arguments": {...}}` (the arguments as an object are JSON text)
            ToolFormat::GigaChat { .. } => (Shape::Giga, super::deepseek::FUNCTION_CALL, K_ARGS),
            // A26: the opener of R1 is one of two tokens (`deepseek::find_open`)
            ToolFormat::DeepSeek { .. } if !plant26(1) => (Shape::R1, super::deepseek::CALL_BEGIN, K_NONE),
            _ => return None,
        };
        Some(JsonIncr { shape, opener, keys, offered: offered.to_vec(), gen_id, pos: 0, started: false, st: St::Seek, calls: Vec::new() })
    }

    /// How many calls were started.
    pub fn started(&self) -> usize {
        self.calls.len()
    }

    /// What was sent for each started call.
    pub fn calls(&self) -> &[Streamed] {
        &self.calls
    }

    fn obj_head(&self, cur: &mut Cur<'_>) -> Result<String, R> {
        cur.ws()?;
        cur.lit("{")?;
        cur.ws()?;
        cur.lit("\"name\"")?;
        cur.ws()?;
        cur.lit(":")?;
        cur.ws()?;
        let name = cur.plain_string(128)?;
        if !plant(4) && !self.offered.iter().any(|o| *o == name) {
            return Err(R::Fail);
        }
        cur.ws()?;
        cur.lit(",")?;
        cur.ws()?;
        cur.key(self.keys)?;
        cur.ws()?;
        cur.lit(":")?;
        cur.ws()?;
        cur.expect_object()?;
        Ok(name)
    }

    fn head(&self, cur: &mut Cur<'_>, later: bool) -> Result<String, R> {
        match self.shape {
            Shape::Single | Shape::Giga => {
                cur.lit(self.opener)?;
                self.obj_head(cur)
            }
            Shape::Bare => self.obj_head(cur),
            Shape::List => {
                if !later {
                    cur.lit(self.opener)?;
                    if !self.opener.ends_with('[') {
                        cur.ws()?;
                        cur.lit("[")?;
                    }
                }
                self.obj_head(cur)
            }
            Shape::MistralArgs => {
                cur.lit(self.opener)?;
                let from = cur.i;
                loop {
                    match cur.b.get(cur.i) {
                        None => return Err(R::Need),
                        Some(b'[') => break,
                        Some(b) if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.') => cur.i += 1,
                        Some(_) => return Err(R::Fail),
                    }
                    if cur.i - from > 128 {
                        return Err(R::Fail);
                    }
                }
                let name = String::from_utf8(cur.b[from..cur.i].to_vec()).map_err(|_| R::Fail)?;
                if !plant(4) && !self.offered.iter().any(|o| *o == name) {
                    return Err(R::Fail);
                }
                cur.lit("[ARGS]")?;
                cur.ws()?;
                cur.expect_object()?;
                Ok(name)
            }
            Shape::R1 => self.r1_head(cur, later),
        }
    }

    /// The head of one DeepSeek-R1 call, up to the `{` of the fenced block; the same steps as `deepseek::r1_call`.
    fn r1_head(&self, cur: &mut Cur<'_>, later: bool) -> Result<String, R> {
        use super::deepseek::{CALLS_BEGIN, CALL_BEGIN, SEP};
        if !later {
            let from = cur.i;
            match cur.lit(CALLS_BEGIN) {
                Ok(()) => {}
                Err(R::Need) => return Err(R::Need),
                Err(R::Fail) if plant26(4) => return Err(R::Fail),
                Err(R::Fail) => cur.i = from,
            }
        }
        cur.ws()?;
        cur.lit(CALL_BEGIN)?;
        cur.lit("function")?;
        cur.lit(SEP)?;
        let from = cur.i;
        loop {
            match cur.b.get(cur.i) {
                None => return Err(R::Need),
                Some(b'\n') => break,
                Some(_) => cur.i += 1,
            }
            if cur.i - from > 256 {
                return Err(R::Fail);
            }
        }
        let name = std::str::from_utf8(&cur.b[from..cur.i]).map_err(|_| R::Fail)?.trim().to_string();
        if !plant(4) && !self.offered.iter().any(|o| *o == name) {
            return Err(R::Fail);
        }
        cur.i += 1;
        cur.lit("```json")?;
        cur.ws()?;
        cur.expect_object()?;
        Ok(name)
    }

    /// After the arguments of a call in a list: the rest of the call object, then `,` (another call: `true`) or `]` (`false`).
    fn tail(&self, cur: &mut Cur<'_>) -> Result<bool, R> {
        cur.ws()?;
        if self.shape == Shape::R1 {
            // the fence and the end token; the head of the next call says whether there is one
            cur.lit("```")?;
            cur.lit(super::deepseek::CALL_END)?;
            return Ok(true);
        }
        match cur.peek()? {
            b'}' => cur.i += 1,
            b',' => {
                cur.i += 1;
                cur.ws()?;
                cur.lit("\"id\"")?;
                cur.ws()?;
                cur.lit(":")?;
                cur.ws()?;
                cur.plain_string(64)?;
                cur.ws()?;
                cur.lit("}")?;
            }
            _ => return Err(R::Fail),
        }
        cur.ws()?;
        match cur.peek()? {
            b',' => {
                cur.i += 1;
                Ok(true)
            }
            b']' => {
                cur.i += 1;
                Ok(false)
            }
            _ => Err(R::Fail),
        }
    }

    /// Reads what `all` has now and returns what can go out. `from` is where the buffered text starts (everything before it was sent as content).
    /// Cheap to call after every piece: it resumes where it stopped.
    pub fn advance(&mut self, all: &str, from: usize) -> Vec<Frag> {
        let mut out = Vec::new();
        if !self.started {
            self.started = true;
            self.pos = from;
        }
        loop {
            let st = std::mem::replace(&mut self.st, St::Off);
            match st {
                St::Off => return out,
                St::Seek => {
                    if self.shape == Shape::Bare {
                        self.st = St::Head { later: false };
                        continue;
                    }
                    let Some(rest) = all.get(self.pos..) else { return out };
                    let found = if self.shape == Shape::R1 { super::deepseek::find_open(false, rest) } else { rest.find(self.opener) };
                    match found {
                        Some(p) => {
                            self.pos += p;
                            self.st = St::Head { later: false };
                        }
                        None => {
                            self.st = St::Seek;
                            return out;
                        }
                    }
                }
                St::Head { later } => {
                    let mut cur = Cur { b: &all.as_bytes()[self.pos.min(all.len())..], i: 0 };
                    match self.head(&mut cur, later) {
                        Err(R::Need) => {
                            self.st = St::Head { later };
                            return out;
                        }
                        Err(R::Fail) => return out,
                        Ok(name) => {
                            self.pos += cur.i;
                            let index = self.calls.len();
                            let id = (self.gen_id)();
                            out.push(Frag::Start { index: if plant(3) { 0 } else { index }, id: id.clone(), name: name.clone() });
                            self.calls.push(Streamed { id, name, args: String::new() });
                            self.st = St::Args(Scan::new());
                        }
                    }
                }
                St::Args(mut scan) => {
                    let mut piece = String::new();
                    let (mut used, mut done, mut fail) = (0usize, false, false);
                    for c in all.get(self.pos..).unwrap_or("").chars() {
                        match scan.feed(c, &mut piece) {
                            Res::More => used += c.len_utf8(),
                            Res::Done => {
                                used += c.len_utf8();
                                done = true;
                                break;
                            }
                            Res::Fail => {
                                fail = true;
                                break;
                            }
                        }
                    }
                    self.pos += used;
                    if !piece.is_empty() {
                        let index = self.calls.len() - 1;
                        if let Some(last) = self.calls.last_mut() {
                            last.args.push_str(&piece);
                        }
                        out.push(Frag::Args { index: if plant(3) { 0 } else { index }, text: piece });
                    }
                    if fail {
                        return out;
                    }
                    if !done {
                        self.st = St::Args(scan);
                        return out;
                    }
                    self.st = match self.shape {
                        Shape::List if !plant(7) => St::Tail,
                        Shape::R1 if !plant26(2) => St::Tail,
                        Shape::Single | Shape::MistralArgs => St::Seek,
                        Shape::Giga if plant21(8) => St::Seek,
                        _ => St::Off,
                    };
                }
                St::Tail => {
                    let mut cur = Cur { b: &all.as_bytes()[self.pos.min(all.len())..], i: 0 };
                    match self.tail(&mut cur) {
                        Err(R::Need) => {
                            self.st = St::Tail;
                            return out;
                        }
                        Err(R::Fail) => return out,
                        Ok(more) => {
                            self.pos += cur.i;
                            self.st = if plant26(3) && self.shape == Shape::R1 {
                                St::Seek
                            } else if more {
                                St::Head { later: true }
                            } else {
                                St::Seek
                            };
                        }
                    }
                }
            }
        }
    }
}

/// The `delta.tool_calls` entries (OpenAI form) for these fragments.
pub fn frags_value(frags: &[Frag]) -> Value {
    Value::Array(
        frags
            .iter()
            .map(|f| match f {
                Frag::Start { index, id, name } => serde_json::json!({ "index": index, "id": id, "type": "function", "function": { "name": name, "arguments": "" } }),
                Frag::Args { index, text } => serde_json::json!({ "index": index, "function": { "arguments": text } }),
            })
            .collect(),
    )
}

#[cfg(test)]
#[path = "incr_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "incr_a26_tests.rs"]
mod tests_a26;
