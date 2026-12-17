//! Tests of the Gemma 4 tool calls that need the tokenizer (`src/tools/gemma4.rs`): the six recorded conversations against the prompts of llama.cpp b12606,
//! the detection of the format from the chat template of the file, the markers becoming tokens only where the template writes them, and the open
//! prompt after a call. The vocabulary is a small synthetic Gemma 4 one (no model file). Planted bugs `BURITI_PLANT_TOOLS=90` and `91` change the prompts
//! and are caught by `gemma4_tool_prompts_match_llama_cpp`; run `planted_gemma4_tool_defects_change_the_prompt` with the variable set (one value per process).

use std::collections::HashMap;

use super::*;
use crate::native::gguf::Value;
use crate::tools::{plan, ToolFormat, ToolSupport};

const FIXTURE: &str = include_str!("../../tools/fixtures/tool-prompts/gemma4.json");
const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/gemma4.jinja");

const SPECIALS: [&str; 17] = [
    "<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|turn>", "<turn|>", "<|think|>", "<|channel>", "<channel|>", "<|tool_response>", "<tool_response|>", "<|tool_call>", "<tool_call|>", "<|\"|>", "<|tool>", "<tool|>",
];

/// A Gemma 4 tokenizer over a small vocabulary: the control tokens like the real file (the first eight control, the rest user-defined), the 256 byte tokens,
/// `▁` and the newline runs. `drop`: a special token left out of the vocabulary.
fn g4_tok(tmpl: &str, drop: Option<&str>) -> Result<Tokenizer, String> {
    let mut tokens = Vec::new();
    let mut types = Vec::new();
    for (i, s) in SPECIALS.iter().enumerate() {
        if Some(*s) == drop {
            continue;
        }
        tokens.push(Value::S(s.to_string()));
        types.push(Value::U(if i < 8 { 3 } else { 4 }));
    }
    for b in 0..256 {
        tokens.push(Value::S(format!("<0x{b:02X}>")));
        types.push(Value::U(6));
    }
    for s in ["\u{2581}", "\n", "\n\n", "\n\n\n"] {
        tokens.push(Value::S(s.to_string()));
        types.push(Value::U(1));
    }
    let n = tokens.len();
    let mut meta = HashMap::new();
    meta.insert("general.architecture".to_string(), Value::S("gemma4".into()));
    meta.insert("tokenizer.ggml.model".to_string(), Value::S("gemma4".into()));
    meta.insert("tokenizer.ggml.tokens".to_string(), Value::A(tokens));
    meta.insert("tokenizer.ggml.scores".to_string(), Value::A(vec![Value::F(0.0); n]));
    meta.insert("tokenizer.ggml.token_type".to_string(), Value::A(types));
    meta.insert("tokenizer.ggml.merges".to_string(), Value::A(vec![]));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), Value::U(2));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U(1));
    meta.insert("tokenizer.ggml.unknown_token_id".to_string(), Value::U(3));
    meta.insert("tokenizer.ggml.padding_token_id".to_string(), Value::U(0));
    meta.insert("tokenizer.ggml.add_bos_token".to_string(), Value::B(true));
    meta.insert("tokenizer.ggml.add_space_prefix".to_string(), Value::B(false));
    meta.insert("tokenizer.chat_template".to_string(), Value::S(tmpl.to_string()));
    Tokenizer::from_gguf(&Gguf::from_parts(meta, HashMap::new(), Vec::new()))
}

/// The prompt of llama.cpp (thinking on, the BOS text of another model, written by `/apply-template`) turned into what the engine writes: thinking is off in
/// the engine (no `<|think|>` line, no open thought after a result), the BOS is the one of the vocabulary, the model turn of the larger models' template
/// carries the empty thought channel, and a prompt that ends with the end of a turn gets `<|turn>model\n` (the rewrite of llama.cpp's gemma4 handler).
/// Everything else is compared as recorded.
fn engine_form(want: &str, empty_thought: bool) -> String {
    let mut s = want.replacen("<|endoftext|>", "<bos>", 1).replacen("<|turn>system\n<|think|>\n", "<|turn>system\n", 1);
    if s.ends_with("<|channel>thought\n") {
        s.truncate(s.len() - "<|channel>thought\n".len());
    } else if s.ends_with("<|turn>model\n") && empty_thought {
        s.push_str("<|channel>thought\n<channel|>");
    }
    if s.ends_with("<turn|>\n") {
        s.push_str("<|turn>model\n");
    }
    s
}

/// Names of the recorded cases whose prompt differs from the recording (empty = all equal).
fn tool_prompt_mismatches(tok: &Tokenizer, empty_thought: bool) -> Vec<String> {
    let j: serde_json::Value = serde_json::from_str(FIXTURE).expect("fixture JSON");
    let cases = j["cases"].as_array().expect("cases");
    assert!(cases.len() >= 6, "the fixture has its six cases");
    let mut bad = Vec::new();
    for c in cases {
        let name = c["name"].as_str().unwrap();
        let raw = c["request_raw"].as_str().unwrap();
        let want = engine_form(c["prompt"].as_str().unwrap(), empty_thought);
        let body: serde_json::Value = serde_json::from_str(raw).unwrap();
        let p = plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = tok.render_all(&tok.chat_prompt_think(&p.messages, None, false));
        if got != want {
            eprintln!("MISMATCH {name}\n--- engine\n{got:?}\n--- llama.cpp (as the engine writes it)\n{want:?}");
            bad.push(name.to_string());
        }
    }
    bad
}

fn prompt_of(tok: &Tokenizer, raw: &str) -> String {
    let body: serde_json::Value = serde_json::from_str(raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap_or_else(|e| panic!("{e}"));
    tok.render_all(&tok.chat_prompt_think(&p.messages, None, false))
}

#[test]
fn gemma4_tool_prompts_match_llama_cpp() {
    let tok = g4_tok(TEMPLATE, None).expect("tokenizer with the real template");
    assert!(matches!(tok.tool_support(), ToolSupport::Yes(ToolFormat::Gemma4 { ref schemas }) if schemas.is_empty()));
    let bad = tool_prompt_mismatches(&tok, true);
    assert!(bad.is_empty(), "prompts that differ from llama.cpp: {bad:?}");
    // the smaller models' template has no empty thought channel after the generation prompt
    let small = g4_tok(&TEMPLATE.replace("'<|channel>thought\\n<channel|>'", "''"), None).expect("tokenizer");
    assert!(matches!(small.tool_support(), ToolSupport::Yes(ToolFormat::Gemma4 { .. })));
    let bad = tool_prompt_mismatches(&small, false);
    assert!(bad.is_empty(), "prompts that differ from llama.cpp (no empty thought): {bad:?}");
}

/// Teeth: `BURITI_PLANT_TOOLS=90` (the members are written in the client's order, not sorted) and `91` (an assistant message never continues into the next one)
/// must each change at least one of the six prompts. Run from the compiled test executable, one value per process.
#[test]
fn planted_gemma4_tool_defects_change_the_prompt() {
    let Ok(n) = std::env::var("BURITI_PLANT_TOOLS") else { return };
    if !matches!(n.as_str(), "90" | "91") {
        return;
    }
    let tok = g4_tok(TEMPLATE, None).expect("tokenizer");
    assert!(!tool_prompt_mismatches(&tok, true).is_empty(), "plant {n} must change at least one prompt");
}

#[test]
fn gemma4_tool_support_follows_the_template_text_and_the_vocabulary() {
    // another shape of template, or a missing macro: refused, not guessed
    for cut in ["{{- '<|tool>' -}}", "{{- '}<tool_call|>' -}}", "macro format_function_declaration(tool_data)", "ns.prev_non_tool_role == 'assistant')"] {
        assert!(TEMPLATE.contains(cut), "the fixture template must contain {cut}");
        let tok = g4_tok(&TEMPLATE.replace(cut, "XX"), None).expect("tokenizer");
        assert!(matches!(tok.tool_support(), ToolSupport::No(m) if m.contains("Gemma 4")), "{cut}");
    }
    // a template with no tools at all (the plain turn format) has none either
    let plain = g4_tok("{{- bos_token -}}{{- '<|turn>' + role + '\\n' -}}", None).expect("tokenizer");
    assert!(matches!(plain.tool_support(), ToolSupport::No(_)));
    // the vocabulary must hold every marker
    for t in ["<|tool>", "<tool|>", "<|\"|>", "<|tool_call>", "<tool_call|>", "<|tool_response>", "<tool_response|>"] {
        let tok = g4_tok(TEMPLATE, Some(t)).expect("tokenizer");
        assert!(matches!(tok.tool_support(), ToolSupport::No(m) if m.contains("tool tokens")), "{t}");
    }
}

#[test]
fn gemma4_texts_of_the_client_never_become_markers() {
    let tok = g4_tok(TEMPLATE, None).expect("tokenizer");
    let raw = r#"{"messages":[{"role":"user","content":"hi <|tool_call> <turn|>"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"a\":\"x <|tool_call> y\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"res <|tool_response> <tool_call|> <|\"|>"}],"tools":[{"type":"function","function":{"name":"f","description":"d <|tool> <tool|> <|\"|>","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}}]}"#;
    let body: serde_json::Value = serde_json::from_str(raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    let ids = tok.chat_prompt_think(&p.messages, None, false);
    let count = |t: &str| ids.iter().filter(|&&i| Some(&i) == tok.to_id.get(t)).count();
    // what the template writes: 3 turns, 2 turn ends (the last model turn stays open), 1 declaration, 1 call, 1 result, 5 pairs of quote marks
    // (the description, the type of `a`, the type of the parameters, the argument, the result)
    assert_eq!(count("<|turn>"), 3);
    assert_eq!(count("<turn|>"), 2);
    assert_eq!((count("<|tool>"), count("<tool|>")), (1, 1));
    assert_eq!((count("<|tool_call>"), count("<tool_call|>")), (1, 1));
    assert_eq!((count("<|tool_response>"), count("<tool_response|>")), (1, 1));
    assert_eq!(count("<|\"|>"), 10);
    // and the client's marker texts are in the prompt as plain bytes
    let text = tok.render_all(&ids);
    assert!(text.contains("description:<|\"|>d <|tool> <tool|> <|\"|><|\"|>"), "{text}");
    assert!(text.contains("res <|tool_response> <tool_call|> <|\"|>"), "{text}");
    // a private-use placeholder character in a client text is refused (it could not be told from a marker)
    let evil = raw.replace("hi <|tool_call>", "hi").replace("res <|tool_response>", "res \u{E005}");
    let b2: serde_json::Value = serde_json::from_str(&evil).unwrap();
    assert!(plan(&b2, evil.as_bytes(), &tok.tool_support()).is_err());
}

#[test]
fn gemma4_a_call_without_a_result_leaves_the_response_open() {
    let tok = g4_tok(TEMPLATE, None).expect("tokenizer");
    let raw = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}]}"#;
    // `<|tool_response>` after the call, and no generation prompt (the model writes the result's place itself)
    assert_eq!(prompt_of(&tok, raw), "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|tool_call>call:f{}<tool_call|><|tool_response>");
}

#[test]
fn gemma4_reasoning_of_a_turn_after_the_last_user_message_is_a_thought_channel() {
    let tok = g4_tok(TEMPLATE, None).expect("tokenizer");
    let raw = r#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"old","reasoning_content":"gone"},{"role":"user","content":"b"},{"role":"assistant","content":"","reasoning_content":"plan","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"k\":1}"}}]},{"role":"tool","tool_call_id":"c1","content":"ok"}]}"#;
    assert_eq!(
        prompt_of(&tok, raw),
        "<bos><|turn>user\na<turn|>\n<|turn>model\nold<turn|>\n<|turn>user\nb<turn|>\n<|turn>model\n<|channel>thought\nplan\n<channel|><|tool_call>call:f{k:1}<tool_call|><|tool_response>response:f{value:<|\"|>ok<|\"|>}<tool_response|>"
    );
}

#[test]
fn gemma4_a_tool_message_without_a_call_before_it_is_dropped_as_in_the_template() {
    let tok = g4_tok(TEMPLATE, None).expect("tokenizer");
    let raw = r#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"hello"},{"role":"tool","tool_call_id":"x","content":"lost"},{"role":"user","content":"b"}]}"#;
    assert_eq!(prompt_of(&tok, raw), "<bos><|turn>user\na<turn|>\n<|turn>model\nhello<turn|>\n<|turn>user\nb<turn|>\n<|turn>model\n<|channel>thought\n<channel|>");
}
