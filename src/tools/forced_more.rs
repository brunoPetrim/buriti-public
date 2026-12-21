//! `tool_choice` "required" or a named function for the call formats that are not plain JSON or XML text (A19, item 10): the Mistral
//! `[TOOL_CALLS]` family, Granite 3, DeepSeek-R1-0528 and GigaChat. The sibling of `xml_forced.rs` and of `jsonschema::grammar_for_calls`.
//!
//! These formats open (or close) the call with a SPECIAL TOKEN of the model (`[TOOL_CALLS]`, `[ARGS]`, `<|tool_call|>`, the DeepSeek tool
//! markers, `<|function_call|>`). The byte grammar only spells bytes, so two things make it work:
//! 1. `native::Loaded::trie` lets the token whose bytes are EXACTLY one of `MARKERS` be produced inside a grammar (the way D103 already did for
//!    `<tool_call>`); the grammar then writes the marker as a literal and the model may emit the real special token for it (or spell it with text
//!    tokens, which the parsers read the same, because `Tokenizer::token_bytes` decodes these tokens to their literal text; see `deepseek.rs`).
//! 2. The end of the answer is NOT in the grammar where the model closes it with its own end token (Mistral `</s>`, Granite end of text, GigaChat
//!    `<|message_sep|>`, DeepSeek `<|end_of_sentence|>`): when the grammar is complete only the end tokens are allowed (`Constraint::mask`), and the
//!    parsers accept a call without the closing text (`parse_giga`, `mistral::parse`, `fam3::parse`).
//!
//! What each grammar accepts is exactly what the matching `parse` reads back (the tests do both directions):
//! - Mistral Nemo (`Layout::MistralJson`): `[TOOL_CALLS][{"name": "N", "arguments": ARGS, "id": "<9 letters or digits>"}, ...]`. The id is mandatory
//!   (the template of the model writes it, and a call without it is outside the training format).
//! - Ministral 3 / Devstral (`Layout::MistralArgs`): `[TOOL_CALLS]N[ARGS]ARGS` repeated.
//! - Granite 3 (`Layout::Granite3`): `<|tool_call|>[{"name": "N", "arguments": ARGS}, ...]`.
//! - DeepSeek-R1-0528 (`Layout::DeepSeek`): `<calls_begin><call_begin>function<sep>N\n```json\nARGS\n```<call_end>` (the next calls after a newline)
//!   `<calls_end>`.
//! - GigaChat (`Layout::GigaChat`): `<|function_call|>{"name": "N", "arguments": ARGS}`, ONE call (the template writes one per message).
//! `ARGS` is the JSON grammar of the declared schema (`Conv::arguments`, D82/D103), so the arguments follow the schema exactly as for Hermes.
//!
//! Done in `forced_rest.rs` (A24): Harmony (gpt-oss), Gemma 4, MiniCPM5 and Laguna (the GLM
//! XML format).

use serde_json::Value;

use crate::grammar::{Builder, ByteSet, Grammar, Sym};
use crate::jsonschema::Conv;

use super::deepseek as ds;
use super::mistral;

/// Planted bugs for the tests (principle 3 of CLAUDE.md): `BURITI_PLANT_A19_FORCE=<n>`.
/// 1: the Mistral/Granite list is not closed with `]`; 2: the Ministral call has no `[ARGS]`; 3: the DeepSeek block has no `calls_end`; 4: GigaChat writes
/// `"parameters"` instead of `"arguments"`; 5: the trie whitelist forgets `[ARGS]`; 6: `max_calls` is ignored (always the cap); 7: the Mistral id may
/// has 8 characters. Compiled to `false` outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A19_FORCE").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Layout {
    MistralJson,
    MistralArgs,
    Granite3,
    DeepSeek,
    GigaChat,
}

/// The cap of calls in one forced answer (the same as `forced::MAX_CALLS`).
const CAP: usize = 8;

const ARGS_MARK: &str = "[ARGS]";
const GRANITE_OPEN: &str = "<|tool_call|>";

/// Every text of a special token the forced grammars above write (`native::Loaded::trie` adds the tokens with exactly these bytes).
pub(crate) fn markers() -> Vec<&'static str> {
    let mut v = vec![mistral::OPEN, GRANITE_OPEN, ds::CALLS_BEGIN, ds::CALLS_END, ds::CALL_BEGIN, ds::CALL_END, ds::SEP, ds::FUNCTION_CALL];
    if !plant(5) {
        v.push(ARGS_MARK);
    }
    v
}

/// True when `bytes` are exactly one of `markers()`.
pub(crate) fn is_marker(bytes: &[u8]) -> bool {
    markers().iter().any(|m| m.as_bytes() == bytes) || super::forced_rest::is_marker(bytes) || super::forced_dsml::is_marker(bytes)
}

fn rule(r: u32) -> Sym {
    Sym::Rule(r)
}

/// The rule for up to `n - 1` more calls, each after `sep`.
fn more_calls(c: &mut Conv<'_>, one: u32, n: usize, sep: &str) -> u32 {
    let mut next = Builder::lit(sep);
    next.push(rule(one));
    c.b.up_to(next, n - 1)
}

/// One to `max_calls` calls of the given functions in the layout of the model (`Value::Null` or a schema without properties = no arguments).
pub(crate) fn grammar_for_calls(layout: Layout, calls: &[(&str, &Value)], max_calls: usize) -> Result<Grammar, String> {
    if calls.is_empty() {
        return Err("there is no function to call".into());
    }
    let max_calls = if plant(6) { CAP } else { max_calls.clamp(1, CAP) };
    let dummy = Value::Null;
    let mut c = Conv::new(&dummy);
    let alnum = ByteSet::range(b'0', b'9').union(ByteSet::range(b'a', b'z')).union(ByteSet::range(b'A', b'Z'));
    let mut alts = Vec::new();
    for &(name, schema) in calls {
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) {
            return Err(format!("function {name:?}: the name cannot be written in this call format"));
        }
        let args = c.arguments(schema).map_err(|e| format!("function `{name}`: {e}"))?;
        let nm = serde_json::to_string(name).map_err(|e| e.to_string())?;
        let mut seq: Vec<Sym>;
        match layout {
            Layout::MistralJson | Layout::Granite3 => {
                seq = Builder::lit(&format!("{{\"name\": {nm}, \"arguments\": "));
                seq.push(rule(args));
                if layout == Layout::MistralJson {
                    seq.extend(Builder::lit(", \"id\": \""));
                    for _ in 0..9 {
                        seq.push(Sym::Set(alnum));
                    }
                    if plant(7) {
                        // planted: an id of 8 characters (the parser does not care, the template does)
                        seq.pop();
                    }
                    seq.extend(Builder::lit("\"}"));
                } else {
                    seq.extend(Builder::lit("}"));
                }
            }
            Layout::MistralArgs => {
                seq = Builder::lit(&format!("{}{name}{}", mistral::OPEN, if plant(2) { "" } else { ARGS_MARK }));
                seq.push(rule(args));
            }
            Layout::DeepSeek => {
                seq = Builder::lit(&format!("{}function{}{name}\n```json\n", ds::CALL_BEGIN, ds::SEP));
                seq.push(rule(args));
                seq.extend(Builder::lit(&format!("\n```{}", ds::CALL_END)));
            }
            Layout::GigaChat => {
                let key = if plant(4) { "parameters" } else { "arguments" };
                seq = Builder::lit(&format!("{}{{\"name\": {nm}, \"{key}\": ", ds::FUNCTION_CALL));
                seq.push(rule(args));
                seq.extend(Builder::lit("}"));
            }
        }
        alts.push(seq);
    }
    let one = c.b.rule_of(alts);
    let mut root: Vec<Sym> = Vec::new();
    match layout {
        Layout::MistralJson | Layout::Granite3 => {
            root.extend(Builder::lit(if layout == Layout::MistralJson { mistral::OPEN } else { GRANITE_OPEN }));
            root.extend(Builder::lit("["));
            root.push(rule(one));
            if max_calls > 1 {
                let more = more_calls(&mut c, one, max_calls, ", ");
                root.push(rule(more));
            }
            if !plant(1) {
                root.extend(Builder::lit("]"));
            }
        }
        Layout::MistralArgs => {
            root.push(rule(one));
            if max_calls > 1 {
                let more = more_calls(&mut c, one, max_calls, "");
                root.push(rule(more));
            }
        }
        Layout::DeepSeek => {
            root.extend(Builder::lit(ds::CALLS_BEGIN));
            root.push(rule(one));
            if max_calls > 1 {
                let more = more_calls(&mut c, one, max_calls, "\n");
                root.push(rule(more));
            }
            if !plant(3) {
                root.extend(Builder::lit(ds::CALLS_END));
            }
        }
        Layout::GigaChat => root.push(rule(one)),
    }
    let root = c.b.rule_of(vec![root]);
    c.b.build(root)
}

#[cfg(test)]
#[path = "forced_more_tests.rs"]
mod tests;
