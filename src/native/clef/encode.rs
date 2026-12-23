//! Clef decision models, the request side and the answer side (fork B of the Clef lot, 2026-12-22).
//!
//! The ENCODER is a port of `encode_record` and `question_options` of `joint_schema_model.py` of `Cloudflare/clef-flash` (and of
//! `clef-2`, whose copy differs only in the media path and in two input checks). The prompt is a fixed frame around two pieces of
//! user data:
//!
//! ```text
//! <|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n{state}{schema}\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:
//! ```
//!
//! and the schema block is `\n\nSCHEMA FIELDS:\n` followed, for each question, by
//! `\nFIELD n\nID: id\nTYPE: kind\nINSTRUCTION: ` `instruction` `\nALLOWED OPTIONS:\n` then per option `OPTION k: ` `{"description":..,"option_id":..}` `\n`
//! and `END FIELD\n`. The reference tokenizes EVERY piece on its own (so the pre-tokenizer never sees across a piece boundary) and
//! records the token range of the instruction text (the question span) and of each option JSON (the option spans); the head reads
//! exactly those ranges. This file reproduces the same piece boundaries.
//!
//! Differences from the reference, all on purpose:
//! - the reference tokenizes with the HF tokenizer, which turns a special token that a USER typed (`<|im_end|>` inside a state or an
//!   instruction) into the real control token. Here only the fixed frame carries control tokens; every piece of user data goes
//!   through `Tokenizer::encode_plain` (rule of CLAUDE.md: user text never becomes a special token);
//! - question ids, instructions and criteria must be TEXTS (the Ollama API says so; the reference would `json.dumps` any value);
//! - the keys `true`/`false` are the only ones a `noul` question may override (the reference ignores other keys);
//! - text only: images are refused (no vision path in this lot);
//! - the order of the questions and of the criteria is the order the client wrote them (read with the order-keeping JSON reader of
//!   the Jinja module: the project's `serde_json` sorts keys).
//!
//! The ANSWER side is `systemone_answer` of the same file (rounding to 4 places, argmax in the client's order, the expected level of a
//! `score`). Planted bugs (tests only, `BURITI_PLANT_A40_CLEFB=<n>`; table in `tools/plants.js`):
//!  1 a `choice` keeps the client's order instead of sorting its keys    2 a too long input is cut at the END (the schema tail goes), not in the state
//!  3 a user's `<|im_end|>` / `<|im_start|>` becomes the control token    4 probabilities are rounded to 3 places
//!  5 a `noul` answers P(false)                                           6 a `score` counts levels from 1
//!  7 the question span starts at the field header                         8 the option JSON keeps `option_id` first (unsorted keys)
//!  9 the spans are not moved behind the state                            10 the route accepts `images` (clef_api.rs)
//! 11 the route ignores an unknown field (clef_api.rs)                    12 the route takes any GGUF for a decision model (clef_api.rs)
//! 13 `usage.input_tokens` is 0 (clef_api.rs)                           14 an option is tokenized together with its `OPTION k: ` label, not on its own
//! 15 a `choice` is answered by scanning the SORTED options, not the client's order

use serde_json::{json, Map, Value};

use super::types::{EncQuestion, Encoded, QKind, Question, QuestionScores, Span};
use crate::jinja::{dump_json, Dict, JStr, JsonOpts, Value as JV};

pub(crate) use crate::native::tokenizer::Tokenizer;

// ------------------------------------------------------------------ plants

#[cfg(test)]
pub(crate) fn a40_clefb_plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A40_CLEFB").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn a40_clefb_plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------ constants

/// The fixed system sentence of the reference.
pub const SYSTEM_PROMPT: &str = "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";
/// `max_length` of the reference: tokens of the whole input (the state is what gives way).
pub const DEFAULT_MAX_LENGTH: usize = 16384;
pub const MAX_QUESTIONS: usize = 64;
pub const MAX_ID_CHARS: usize = 100;
pub const MIN_CHOICES: usize = 2;
pub const MAX_CHOICES: usize = 26;
pub const MIN_LEVELS: usize = 2;
pub const MAX_LEVELS: usize = 10;
/// Characters of one instruction or of one criterion text (a guard against a body that only wants CPU time).
pub const MAX_TEXT_CHARS: usize = 8_000;
/// Characters of the state before it is even tokenized (about 250k tokens; the reference cuts at 16384 TOKENS, this only guards the tokenizer).
pub const MAX_STATE_CHARS: usize = 1_000_000;

pub const NOUL_TRUE: &str = "The proposition is true or the answer is yes.";
pub const NOUL_FALSE: &str = "The proposition is false or the answer is no.";

// stable codes of the /v1 error object (English texts; never shown on a screen, so no translation keys)
pub const E_BAD: &str = "err_clef_bad_request";
pub const E_IMAGES: &str = "err_clef_images_unsupported";
pub const E_SCHEMA_LONG: &str = "err_clef_schema_too_long";
pub const E_STATE_LONG: &str = "err_clef_state_too_long";
pub const E_CONTEXT: &str = "err_clef_context";
pub const E_NOT_DECISION: &str = "err_clef_not_a_decision_model";
pub const E_NEEDS_NATIVE: &str = "err_clef_needs_native_engine";
pub const E_MODEL_REQUIRED: &str = "err_clef_model_required";
pub const E_FILE: &str = "err_clef_bad_file";

/// An error of this module: a stable code for the API and an English message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClefError {
    pub code: &'static str,
    pub message: String,
}

impl ClefError {
    pub fn new(code: &'static str, message: impl Into<String>) -> ClefError {
        ClefError { code, message: message.into() }
    }
    pub fn bad(message: impl Into<String>) -> ClefError {
        ClefError::new(E_BAD, message)
    }
}

impl std::fmt::Display for ClefError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl QKind {
    /// The `TYPE:` word of the prompt and of the request.
    pub fn name(self) -> &'static str {
        match self {
            QKind::Noul => "noul",
            QKind::Choice => "choice",
            QKind::Score => "score",
        }
    }
}

// ------------------------------------------------------------------ JSON rendering (Python `json.dumps`)

fn render_opts(sort_keys: bool) -> JsonOpts {
    JsonOpts { indent: None, ensure_ascii: false, sort_keys, item_sep: Some(",".to_string()), key_sep: Some(":".to_string()) }
}

/// `render` of the reference: a text as it is, anything else as `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)`.
pub fn render_value(v: &JV) -> Result<String, ClefError> {
    match v {
        JV::Str(s) => Ok(s.text.clone()),
        other => dump_json(other, &render_opts(true)).map_err(|e| ClefError::bad(format!("the state cannot be written as JSON: {e}"))),
    }
}

/// The JSON text of one option: `{"description": .., "option_id": ..}` with the keys sorted, as `render(semantics)` writes it.
pub fn option_json(option_id: &str, description: &str) -> String {
    let mut d = Dict::new();
    d.set(JStr::lit("option_id"), JV::Str(JStr::lit(option_id)));
    d.set(JStr::lit("description"), JV::Str(JStr::lit(description)));
    // the reference sorts the keys: `description` comes before `option_id`
    dump_json(&JV::dict(d), &render_opts(!a40_clefb_plant(8))).unwrap_or_default()
}

// ------------------------------------------------------------------ the questions of a request

fn check_id(id: &str) -> Result<(), ClefError> {
    if id.is_empty() {
        return Err(ClefError::bad("a question name is empty."));
    }
    if id.chars().count() > MAX_ID_CHARS {
        return Err(ClefError::bad(format!("the question name `{}...` has more than {MAX_ID_CHARS} characters.", id.chars().take(20).collect::<String>())));
    }
    if !id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-')) {
        return Err(ClefError::bad(format!("the question name `{id}` may only have letters, digits and the characters _ . -")));
    }
    Ok(())
}

fn text_of<'a>(id: &str, what: &str, v: &'a JV) -> Result<&'a str, ClefError> {
    match v {
        JV::Str(s) => {
            if s.text.chars().count() > MAX_TEXT_CHARS {
                return Err(ClefError::bad(format!("`{id}`: {what} has more than {MAX_TEXT_CHARS} characters.")));
            }
            Ok(s.text.as_str())
        }
        _ => Err(ClefError::bad(format!("`{id}`: {what} must be a text."))),
    }
}

/// The questions of a request, from the OBJECT `questions` (the order of the client is kept). Everything is checked before any model work.
pub fn parse_questions(d: &Dict) -> Result<Vec<Question>, ClefError> {
    if d.len() == 0 {
        return Err(ClefError::bad("`questions` is empty: at least one question is required."));
    }
    if d.len() > MAX_QUESTIONS {
        return Err(ClefError::bad(format!("`questions` has {} questions; the maximum is {MAX_QUESTIONS}.", d.len())));
    }
    let mut out = Vec::with_capacity(d.len());
    for (key, val) in &d.items {
        let id = key.text.clone();
        check_id(&id)?;
        let q = match val {
            JV::Dict(q) => q.borrow(),
            _ => return Err(ClefError::bad(format!("`{id}`: a question must be an object with `type`, `instructions` and `criteria`."))),
        };
        if let Some((k, _)) = q.items.iter().find(|(k, _)| !matches!(k.text.as_str(), "type" | "instructions" | "criteria")) {
            return Err(ClefError::bad(format!("`{id}.{}` is not supported: a question has `type`, `instructions` and `criteria`.", k.text)));
        }
        let kind = match q.get("type") {
            Some(JV::Str(s)) => match s.text.as_str() {
                "noul" => QKind::Noul,
                "choice" => QKind::Choice,
                "score" => QKind::Score,
                _ => return Err(ClefError::bad(format!("`{id}`: type must be noul, choice, or score."))),
            },
            _ => return Err(ClefError::bad(format!("`{id}`: type must be noul, choice, or score."))),
        };
        // an empty or missing instruction is replaced by the question name (the reference does the same)
        let instruction = match q.get("instructions") {
            None | Some(JV::None) | Some(JV::Undefined) => String::new(),
            Some(v) => text_of(&id, "`instructions`", v)?.to_string(),
        };
        let instruction = if instruction.is_empty() { id.clone() } else { instruction };
        let criteria = q.get("criteria").filter(|c| !matches!(c, JV::None | JV::Undefined));
        let (options, client_order): (Vec<(String, String)>, Vec<String>) = match kind {
            QKind::Noul => {
                let (mut yes, mut no) = (NOUL_TRUE.to_string(), NOUL_FALSE.to_string());
                if let Some(c) = criteria {
                    let c = match c {
                        JV::Dict(c) => c.borrow(),
                        _ => return Err(ClefError::bad(format!("`{id}`: the criteria of a noul question must be an object with the keys true and false."))),
                    };
                    for (k, v) in &c.items {
                        let t = text_of(&id, "a criterion", v)?.to_string();
                        match k.text.as_str() {
                            "true" => yes = t,
                            "false" => no = t,
                            other => return Err(ClefError::bad(format!("`{id}`: a noul question only has the criteria `true` and `false`, not `{other}`."))),
                        }
                    }
                }
                (vec![("true".to_string(), yes), ("false".to_string(), no)], vec!["true".to_string(), "false".to_string()])
            }
            QKind::Choice => {
                let c = match criteria {
                    Some(JV::Dict(c)) => c.borrow(),
                    Some(_) => return Err(ClefError::bad(format!("`{id}`: the criteria of a choice question must be an object (option name to description)."))),
                    None => return Err(ClefError::bad(format!("`{id}`: criteria must not be empty."))),
                };
                if c.len() < MIN_CHOICES || c.len() > MAX_CHOICES {
                    return Err(ClefError::bad(format!("`{id}`: a choice question has {MIN_CHOICES} to {MAX_CHOICES} options, not {}.", c.len())));
                }
                let mut opts = Vec::with_capacity(c.len());
                for (k, v) in &c.items {
                    opts.push((k.text.clone(), text_of(&id, "a criterion", v)?.to_string()));
                }
                let client: Vec<String> = opts.iter().map(|(k, _)| k.clone()).collect();
                // the reference: `sorted((str(key), value) ...)`: by the code points of the key (the same order as the bytes of UTF-8)
                if !a40_clefb_plant(1) {
                    opts.sort_by(|a, b| a.0.cmp(&b.0));
                }
                (opts, client)
            }
            QKind::Score => {
                let c = match criteria {
                    Some(JV::List(c)) => c.borrow(),
                    Some(_) => return Err(ClefError::bad(format!("`{id}`: the criteria of a score question must be a list of texts, lowest level first."))),
                    None => return Err(ClefError::bad(format!("`{id}`: criteria must not be empty."))),
                };
                if c.len() < MIN_LEVELS || c.len() > MAX_LEVELS {
                    return Err(ClefError::bad(format!("`{id}`: a score question has {MIN_LEVELS} to {MAX_LEVELS} levels, not {}.", c.len())));
                }
                let mut opts = Vec::with_capacity(c.len());
                for (i, v) in c.iter().enumerate() {
                    opts.push((i.to_string(), text_of(&id, "a criterion", v)?.to_string()));
                }
                let client: Vec<String> = opts.iter().map(|(k, _)| k.clone()).collect();
                (opts, client)
            }
        };
        out.push(Question { id, kind, instruction, options, client_order });
    }
    Ok(out)
}

// ------------------------------------------------------------------ the encoder

/// Plain text of the user, never read for control tokens. (Planted bug 3 reads them, as the HF tokenizer of the reference does.)
fn user_ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    if a40_clefb_plant(3) {
        return leaky_ids(tok, text);
    }
    tok.encode_plain(text)
}

#[cfg(test)]
fn leaky_ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    const MARKS: [&str; 2] = ["<|im_end|>", "<|im_start|>"];
    let mut out = Vec::new();
    let mut rest = text;
    loop {
        let hit = MARKS.iter().filter_map(|m| rest.find(m).map(|i| (i, *m))).min_by_key(|(i, _)| *i);
        match hit {
            Some((i, m)) => {
                out.extend(tok.encode_plain(&rest[..i]));
                out.push(tok.lookup_text(m).unwrap_or(0));
                rest = &rest[i + m.len()..];
            }
            None => {
                out.extend(tok.encode_plain(rest));
                return out;
            }
        }
    }
}
#[cfg(not(test))]
fn leaky_ids(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode_plain(text)
}

/// The control tokens of the frame, by their text; a vocabulary without them is not the one of a Clef model.
struct Frame {
    im_start: u32,
    im_end: u32,
    think: u32,
    end_think: u32,
}

impl Frame {
    fn of(tok: &Tokenizer) -> Result<Frame, ClefError> {
        let need = |s: &str| tok.lookup_text(s).ok_or_else(|| ClefError::new(E_FILE, format!("the file is not a Clef model (the token `{s}` is missing from its vocabulary).")));
        Ok(Frame { im_start: need("<|im_start|>")?, im_end: need("<|im_end|>")?, think: need("<think>")?, end_think: need("</think>")? })
    }

    /// `<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n` tokenized piece by piece around the control tokens.
    fn prefix(&self, tok: &Tokenizer) -> Vec<u32> {
        let mut v = vec![self.im_start];
        v.extend(tok.encode_plain(&format!("system\n{SYSTEM_PROMPT}")));
        v.push(self.im_end);
        v.extend(tok.encode_plain("\n"));
        v.push(self.im_start);
        v.extend(tok.encode_plain("user\nSTATE:\n"));
        v
    }

    /// `\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:`
    fn suffix(&self, tok: &Tokenizer) -> Vec<u32> {
        let mut v = tok.encode_plain("\n");
        v.push(self.im_end);
        v.extend(tok.encode_plain("\n"));
        v.push(self.im_start);
        v.extend(tok.encode_plain("assistant\n"));
        v.push(self.think);
        v.extend(tok.encode_plain("\n\n"));
        v.push(self.end_think);
        v.extend(tok.encode_plain("\n\nJOINT SCHEMA DECISIONS:"));
        v
    }
}

/// A question inside the schema block, spans relative to the start of the block.
struct RelQuestion {
    q: usize,
    question: Span,
    options: Vec<Span>,
}

/// The whole input of the backbone and the spans the head reads. `state_text` is the rendered state (`render_value`).
/// `max_length`: tokens of the whole input; the state gives way (the reference cuts `state_ids[: max_length - fixed_length]`); a
/// schema that alone does not fit is refused. `max_state_tokens`: an extra cut of the state, `None` for none.
pub fn encode_record(tok: &Tokenizer, state_text: &str, questions: &[Question], max_length: usize, max_state_tokens: Option<usize>) -> Result<Encoded, ClefError> {
    if questions.is_empty() {
        return Err(ClefError::bad("`questions` is empty: at least one question is required."));
    }
    if max_length == 0 {
        return Err(ClefError::bad("max_length must be positive."));
    }
    if state_text.chars().count() > MAX_STATE_CHARS {
        return Err(ClefError::new(E_STATE_LONG, format!("`state` has more than {MAX_STATE_CHARS} characters; send a shorter state.")));
    }
    let frame = Frame::of(tok)?;
    // ---- the schema block
    let mut schema: Vec<u32> = tok.encode_plain("\n\nSCHEMA FIELDS:\n");
    let mut rel: Vec<RelQuestion> = Vec::with_capacity(questions.len());
    for (i, q) in questions.iter().enumerate() {
        let header_start = schema.len();
        schema.extend(user_ids(tok, &format!("\nFIELD {}\nID: {}\nTYPE: {}\nINSTRUCTION: ", i + 1, q.id, q.kind.name())));
        let q_start = if a40_clefb_plant(7) { header_start } else { schema.len() };
        schema.extend(user_ids(tok, &q.instruction));
        let q_end = schema.len();
        schema.extend(tok.encode_plain("\nALLOWED OPTIONS:\n"));
        let mut spans = Vec::with_capacity(q.options.len());
        for (k, (option_id, description)) in q.options.iter().enumerate() {
            let label = format!("OPTION {}: ", k + 1);
            let json = option_json(option_id, description);
            if a40_clefb_plant(14) {
                // planted: label and option in ONE piece (the pre-tokenizer then sees across the boundary)
                let head = tok.encode_plain(&label).len();
                let start = schema.len() + head;
                schema.extend(user_ids(tok, &format!("{label}{json}")));
                spans.push(Span { start, end: schema.len() });
            } else {
                schema.extend(tok.encode_plain(&label));
                let start = schema.len();
                schema.extend(user_ids(tok, &json));
                spans.push(Span { start, end: schema.len() });
            }
            schema.extend(tok.encode_plain("\n"));
        }
        schema.extend(tok.encode_plain("END FIELD\n"));
        rel.push(RelQuestion { q: i, question: Span { start: q_start, end: q_end }, options: spans });
    }
    // ---- the frame and the state
    let prefix = frame.prefix(tok);
    let suffix = frame.suffix(tok);
    let mut state = user_ids(tok, state_text);
    if let Some(m) = max_state_tokens {
        state.truncate(m);
    }
    let fixed = prefix.len() + schema.len() + suffix.len();
    if fixed > max_length {
        return Err(ClefError::new(E_SCHEMA_LONG, format!("the schema needs {fixed} tokens before the state; the maximum is {max_length}. Use fewer or shorter questions and criteria.")));
    }
    if !a40_clefb_plant(2) {
        state.truncate(max_length - fixed);
    }
    let offset = if a40_clefb_plant(9) { 0 } else { prefix.len() + state.len() };
    let mut ids = prefix;
    ids.extend_from_slice(&state);
    ids.extend_from_slice(&schema);
    ids.extend_from_slice(&suffix);
    if a40_clefb_plant(2) {
        ids.truncate(max_length); // planted: the end of the prompt (the schema tail and the answer slot) is cut instead of the state
    }
    let out_q: Vec<EncQuestion> = rel
        .into_iter()
        .map(|r| {
            let option_spans: Vec<Span> = r.options.iter().map(|s| Span { start: s.start + offset, end: s.end + offset }).collect();
            let option_token_ids = option_spans.iter().map(|s| ids.get(s.start..s.end).map(<[u32]>::to_vec).unwrap_or_default()).collect();
            EncQuestion { id: questions[r.q].id.clone(), kind: questions[r.q].kind, question_span: Span { start: r.question.start + offset, end: r.question.end + offset }, option_spans, option_token_ids }
        })
        .collect();
    if ids.is_empty() {
        return Err(ClefError::bad("the request produced no model input."));
    }
    Ok(Encoded { ids, questions: out_q })
}

// ------------------------------------------------------------------ the answers

/// Python's `round(x, 4)`: the decimal text is rounded exactly (half to even on the exact binary value), then read back.
pub fn round4(x: f64) -> f64 {
    let places = if a40_clefb_plant(4) { 3 } else { 4 };
    format!("{x:.places$}").parse::<f64>().unwrap_or(x)
}

/// The probability of the option named `option`: the head answers by POSITION (the order of `q.options`; its `option_ids` may be empty).
fn prob_of(q: &Question, s: &QuestionScores, option: &str) -> Result<f64, String> {
    q.options.iter().position(|(o, _)| o == option).and_then(|i| s.probs.get(i)).map(|p| f64::from(*p)).ok_or_else(|| format!("the head gave no probability for the option `{option}` of `{}`", q.id))
}

/// `systemone_answer` of the reference for one question. `s.probs` are the probabilities of the options in the order of `q.options`.
pub fn answer(q: &Question, s: &QuestionScores) -> Result<Value, String> {
    if s.id != q.id || s.kind != q.kind || s.probs.len() != q.options.len() {
        return Err(format!("the head answered another question than `{}`", q.id));
    }
    match q.kind {
        QKind::Noul => {
            let p = if a40_clefb_plant(5) { f64::from(*s.probs.last().unwrap_or(&0.0)) } else { prob_of(q, s, "true")? };
            Ok(json!({ "type": "noul", "noul": round4(p) }))
        }
        QKind::Choice => {
            // the first of the equal probabilities, in the order of the client, wins (Python's `max` over the criteria)
            let mut best: Option<(&String, f64)> = None;
            let sorted: Vec<String> = q.options.iter().map(|(o, _)| o.clone()).collect();
            let scan = if a40_clefb_plant(15) { &sorted } else { &q.client_order };
            for id in scan {
                let p = prob_of(q, s, id)?;
                if best.map_or(true, |(_, b)| p > b) {
                    best = Some((id, p));
                }
            }
            let (choice, p) = best.ok_or("a choice question without options")?;
            let mut probs = Map::new();
            for id in &q.client_order {
                probs.insert(id.clone(), json!(round4(prob_of(q, s, id)?)));
            }
            Ok(json!({ "type": "choice", "choice": choice, "confidence": round4(p), "probabilities": probs }))
        }
        QKind::Score => {
            let mut expected = 0.0f64;
            let mut top = f64::MIN;
            let mut legend = Map::new();
            let mut probs = Map::new();
            for (i, (level, text)) in q.options.iter().enumerate() {
                let p = prob_of(q, s, level)?;
                let weight = if a40_clefb_plant(6) { i + 1 } else { i };
                expected += weight as f64 * p;
                top = top.max(p);
                legend.insert(level.clone(), json!(text));
                probs.insert(level.clone(), json!(round4(p)));
            }
            Ok(json!({ "type": "score", "score": round4(expected), "confidence": round4(top), "legend": legend, "probabilities": probs }))
        }
    }
}

/// `answers` of the response: one entry per question name.
pub fn answers(questions: &[Question], scores: &[QuestionScores]) -> Result<Map<String, Value>, String> {
    if scores.len() != questions.len() {
        return Err(format!("the head answered {} questions, {} were asked", scores.len(), questions.len()));
    }
    let mut out = Map::new();
    for (q, s) in questions.iter().zip(scores) {
        out.insert(q.id.clone(), answer(q, s)?);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "encode_tests.rs"]
pub(crate) mod encode_tests; // `byte_tokenizer` is shared with the tests of the route (`clef_api_tests.rs`)
