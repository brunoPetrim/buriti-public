//! Tool prompts of the Liquid models through `tools::plan` and the tokenizer (round a24, agent x11, item 28): LFM2.5 (the template embedded in the catalog file), LFM2
//! (the template of the Hub, which also covers LFM2-MoE) and LFM3 (the template embedded in the catalog file).
//!
//! What each check is worth: the templates are the REAL ones (`tools/fixtures/templates/lfm2.5-1.2b-file.jinja`, `lfm2-1.2b-hub.jinja`, `lfm3-1.7b.jinja`), but llama.cpp
//! was not run: the expected prompts were written BY HAND from the Jinja source, never produced by the code under test. They are a reading of the templates, not
//! llama.cpp output. The tokenizer is a byte-level vocabulary with no merges (id < 256 is the byte itself), so a marker that came out as a TOKEN shows as its text and as
//! an id above 255: the tests count the ids.
//!
//! Planted defects (`BURITI_PLANT_A24_LFMT=<n>`): 8 the marker characters are written as text (every prompt below with a call or a wrapped list fails).

use super::*;
use crate::native::gguf::Value;
use std::collections::HashMap;

fn byte_tok(arch: &str, specials: &[&str], eos: &str, tmpl: &str) -> Result<Tokenizer, String> {
    let mut vocab: Vec<String> = Vec::new();
    let mut types: Vec<Value> = Vec::new();
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        vocab.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
    }
    let mut n = 0u32;
    for b in 0..=255u32 {
        if vocab[b as usize].is_empty() {
            vocab[b as usize] = char::from_u32(256 + n).unwrap().to_string();
            n += 1;
        }
        types.push(Value::U(1));
    }
    for t in specials {
        vocab.push(t.to_string());
        types.push(Value::U(3));
    }
    let id_of = |s: &str| 256 + specials.iter().position(|x| *x == s).expect("special in the list") as u64;
    let mut meta = HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S(arch.into()));
    meta.insert("tokenizer.ggml.model".to_string(), Value::S("gpt2".into()));
    meta.insert("tokenizer.ggml.pre".to_string(), Value::S("lfm2".into()));
    meta.insert("tokenizer.ggml.tokens".to_string(), Value::A(vocab.into_iter().map(Value::S).collect()));
    meta.insert("tokenizer.ggml.token_type".to_string(), Value::A(types));
    meta.insert("tokenizer.ggml.merges".to_string(), Value::A(vec![]));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U(id_of(eos)));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), Value::U(id_of("<|startoftext|>")));
    meta.insert("tokenizer.chat_template".to_string(), Value::S(tmpl.into()));
    Tokenizer::from_gguf(&Gguf::from_parts(meta, HashMap::new(), Vec::new()))
}

fn show(specials: &[&str], ids: &[u32]) -> String {
    let mut out: Vec<u8> = Vec::new();
    for &i in ids {
        if i < 256 {
            out.push(i as u8);
        } else {
            out.extend(specials[i as usize - 256].bytes());
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

const LFM2_SPECIALS: &[&str] = &["<|startoftext|>", "<|im_start|>", "<|im_end|>", "<|tool_call_start|>", "<|tool_call_end|>", "<|tool_list_start|>", "<|tool_list_end|>", "<|tool_response_start|>", "<|tool_response_end|>"];
const LFM3_SPECIALS: &[&str] = &["<|startoftext|>", "<|im_start|>", "<|im_end|>"];
const PLAIN_TPL: &str = include_str!("../../tools/fixtures/templates/lfm2.5-1.2b-file.jinja");
const WRAPPED_TPL: &str = include_str!("../../tools/fixtures/templates/lfm2-1.2b-hub.jinja");
const LFM3_TPL: &str = include_str!("../../tools/fixtures/templates/lfm3-1.7b.jinja");

fn plain() -> Tokenizer {
    byte_tok("lfm2", LFM2_SPECIALS, "<|im_end|>", PLAIN_TPL).expect("LFM2.5 tokenizer with the file template")
}
fn wrapped() -> Tokenizer {
    byte_tok("lfm2moe", LFM2_SPECIALS, "<|im_end|>", WRAPPED_TPL).expect("LFM2 tokenizer with the Hub template")
}
fn lfm3() -> Tokenizer {
    byte_tok("lfm3", LFM3_SPECIALS, "<|im_end|>", LFM3_TPL).expect("LFM3 tokenizer with the file template")
}

const TOOL: &str = r#"{"type":"function","function":{"name":"get_candidate_status","description":"Status","parameters":{"type":"object","properties":{"candidate_id":{"type":"string"}},"required":["candidate_id"]}}}"#;
const TOOL_SPACED: &str = r#"{"type": "function", "function": {"name": "get_candidate_status", "description": "Status", "parameters": {"type": "object", "properties": {"candidate_id": {"type": "string"}}, "required": ["candidate_id"]}}}"#;
const TOOL_LINE: &str = r#"{"name": "get_candidate_status", "description": "Status", "parameters": {"type": "object", "properties": {"candidate_id": {"type": "string"}}, "required": ["candidate_id"]}}"#;

/// The conversation: a question, a call by the assistant, its result, and the generation prompt.
const CHAT: &str = r#"[{"role":"user","content":"Status of 12345?"},{"role":"assistant","content":"Checking.","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_candidate_status","arguments":"{\"candidate_id\":\"12345\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"[{\"status\": \"ok\"}]"}]"#;

fn prompt(tok: &Tokenizer, specials: &[&str], messages: &str, thinking: bool) -> (String, Vec<u32>) {
    let raw = format!(r#"{{"messages":{messages},"tools":[{TOOL}]}}"#);
    let body: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let p = crate::tools::plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap_or_else(|e| panic!("plan: {e}"));
    let ids = tok.chat_prompt_think(&p.messages, None, thinking);
    (show(specials, &ids), ids)
}

fn count(ids: &[u32], special: &str) -> usize {
    let id = 256 + LFM2_SPECIALS.iter().position(|x| *x == special).expect("special in the list") as u32;
    ids.iter().filter(|&&i| i == id).count()
}

#[test]
fn the_template_text_decides_the_tool_format() {
    use crate::tools::{lfm::Kind, xml, ToolFormat, ToolSupport};
    assert!(matches!(plain().tool_support(), ToolSupport::Yes(ToolFormat::LfmPy { kind: Kind::Plain, .. })));
    assert!(matches!(wrapped().tool_support(), ToolSupport::Yes(ToolFormat::LfmPy { kind: Kind::Wrapped, .. })));
    assert!(matches!(lfm3().tool_support(), ToolSupport::Yes(ToolFormat::XmlChat { kind: xml::Kind::Lfm3, .. })));
    // a template without tools stays "no function calling" (not "not implemented")
    let none = byte_tok("lfm2", LFM2_SPECIALS, "<|im_end|>", "{{- bos_token -}}<|im_start|>{{ message }}").expect("tokenizer");
    assert!(matches!(none.tool_support(), ToolSupport::No(m) if m.contains("no function calling")), "{:?}", none.tool_support());
    // a layout that lists tools but not as the two known ones is refused, not guessed
    let odd = byte_tok("lfm2", LFM2_SPECIALS, "<|im_end|>", "{{- bos_token -}}<|im_start|> List of tools: <<{{ tools }}>>").expect("tokenizer");
    assert!(matches!(odd.tool_support(), ToolSupport::No(m) if m.contains("not implemented")));
    // a vocabulary without the call markers cannot be prompted: refused, naming what is missing
    let few = byte_tok("lfm2", &["<|startoftext|>", "<|im_start|>", "<|im_end|>"], "<|im_end|>", PLAIN_TPL).expect("tokenizer");
    assert!(matches!(few.tool_support(), ToolSupport::No(m) if m.contains("<|tool_call_start|>")), "{:?}", few.tool_support());
    // the wrapped layout also needs the list and response markers
    let part = byte_tok("lfm2", &LFM2_SPECIALS[..5], "<|im_end|>", WRAPPED_TPL).expect("tokenizer");
    assert!(matches!(part.tool_support(), ToolSupport::No(m) if m.contains("<|tool_list_start|>")));
    // a LFM3 template with a layout of another shape is refused
    let odd3 = byte_tok("lfm3", LFM3_SPECIALS, "<|im_end|>", "{%- set enable_thinking = true -%}<|im_start|><think></think> <tools>").expect("tokenizer");
    assert!(matches!(odd3.tool_support(), ToolSupport::No(m) if m.contains("not implemented")), "{:?}", odd3.tool_support());
}

#[test]
fn lfm25_prompt_with_tools_and_a_call_in_the_history() {
    let tok = plain();
    let (text, ids) = prompt(&tok, LFM2_SPECIALS, CHAT, true);
    let want = format!(
        "<|startoftext|><|im_start|>system\nList of tools: [{TOOL_SPACED}]<|im_end|>\n<|im_start|>user\nStatus of 12345?<|im_end|>\n<|im_start|>assistant\nChecking.<|tool_call_start|>[get_candidate_status(candidate_id='12345')]<|tool_call_end|><|im_end|>\n<|im_start|>tool\n[{{\"status\": \"ok\"}}]<|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(text, want);
    // the call markers are TOKENS (ids above the bytes), once each
    assert_eq!((count(&ids, "<|tool_call_start|>"), count(&ids, "<|tool_call_end|>")), (1, 1));
}

#[test]
fn lfm2_wrapped_prompt_puts_the_markers_around_the_list_and_the_result() {
    let tok = wrapped();
    let (text, ids) = prompt(&tok, LFM2_SPECIALS, CHAT, true);
    let want = format!(
        "<|startoftext|><|im_start|>system\nList of tools: <|tool_list_start|>[{TOOL_SPACED}]<|tool_list_end|><|im_end|>\n<|im_start|>user\nStatus of 12345?<|im_end|>\n<|im_start|>assistant\nChecking.<|tool_call_start|>[get_candidate_status(candidate_id='12345')]<|tool_call_end|><|im_end|>\n<|im_start|>tool\n<|tool_response_start|>[{{\"status\": \"ok\"}}]<|tool_response_end|><|im_end|>\n<|im_start|>assistant\n"
    );
    assert_eq!(text, want);
    for m in ["<|tool_list_start|>", "<|tool_list_end|>", "<|tool_call_start|>", "<|tool_call_end|>", "<|tool_response_start|>", "<|tool_response_end|>"] {
        assert_eq!(count(&ids, m), 1, "{m} must be one token");
    }
}

#[test]
fn a_marker_typed_by_the_user_stays_text() {
    let tok = plain();
    let (_, ids) = prompt(&tok, LFM2_SPECIALS, r#"[{"role":"user","content":"a <|tool_call_start|> b  c"}]"#, true);
    // the vocabulary has the marker as a control token: text never becomes it, and a private-use character typed by the user is plain text
    assert_eq!(count(&ids, "<|tool_call_start|>"), 0);
}

#[test]
fn lfm3_prompt_with_tools_a_call_and_a_result() {
    let tok = lfm3();
    let chat = r#"[{"role":"system","content":"S"},{"role":"user","content":"Status of 12345?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_candidate_status","arguments":"{\"candidate_id\":\"12345\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]"#;
    let (text, _) = prompt(&tok, LFM3_SPECIALS, chat, true);
    let want = format!(
        "<|startoftext|><|im_start|>system\nS\n\n<tools>\n{TOOL_LINE}\n</tools><|im_end|>\n<|im_start|>user\nStatus of 12345?<|im_end|>\n<|im_start|>assistant\n<think></think><tool_call>\n<function=get_candidate_status>\n<parameter=candidate_id>\n12345\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>tool\n<tool_response>\nok\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>"
    );
    assert_eq!(text, want);
    // thinking off: the generation prompt closes the empty block
    let (off, _) = prompt(&tok, LFM3_SPECIALS, chat, false);
    assert!(off.ends_with("<|im_start|>assistant\n<think></think>"), "{off}");
}

/// ROADMAP item 28 (e): two consecutive results stay two `tool` turns (the real template would merge results with the same call id; the id is not kept).
/// The plant `BURITI_PLANT_A24_LFMT=14` (a result in a user turn) is caught here too.
#[test]
fn lfm3_two_results_stay_two_turns() {
    let tok = lfm3();
    let chat = r#"[{"role":"user","content":"Two"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_candidate_status","arguments":"{\"candidate_id\":\"1\"}"}},{"id":"c2","type":"function","function":{"name":"get_candidate_status","arguments":"{\"candidate_id\":\"2\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"r1"},{"role":"tool","tool_call_id":"c2","content":"r2"}]"#;
    let (text, _) = prompt(&tok, LFM3_SPECIALS, chat, true);
    assert!(text.contains("<|im_start|>tool\n<tool_response>\nr1\n</tool_response><|im_end|>\n<|im_start|>tool\n<tool_response>\nr2\n</tool_response><|im_end|>\n"), "{text}");
    assert_eq!(text.matches("<|im_start|>tool\n").count(), 2, "{text}");
}
