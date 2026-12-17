//! Tool prompts of SmolLM3 (XML mode), Phi-4-mini and Granite 3.x (0.8.5, `src/tools/fam3.rs`) through `tools::plan` and the tokenizer.
//!
//! What each check is worth (read before trusting it):
//! - Granite 3.x: the six cases of `tools/fixtures/tool-prompts/granite3.json` were recorded from llama.cpp b12606 with the real template, and
//!   llama.cpp DOES render the tools of this template, so the equality is against llama.cpp.
//! - SmolLM3 and Phi-4-mini: llama.cpp b12606 renders NO tool text for these two templates from the OpenAI `tools` field (the templates read `xml_tools`/`python_tools`
//!   and a `tools` key of the system message). The fixtures are therefore the prompts WITHOUT tools; the history, the system block and the tool-result turns are
//!   compared with them, and the tool text itself is compared with the text written BY HAND from the Jinja source of the real template (never produced by
//!   the code under test). That hand text is a reading of the template, not a llama.cpp output.
//! Planted bugs `BURITI_PLANT_TOOLS=60,61,62,63,67` are caught by `planted_prompt_defects_change_the_prompt` and by the tests named there.

use super::*;
use crate::native::gguf::Value;
use crate::tools::fam3::PHI_DEFAULT_SYSTEM;
use std::collections::HashMap;

fn byte_tok(arch: &str, pre: &str, specials: &[&str], eos: &str, tmpl: &str) -> Result<Tokenizer, String> {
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
    meta.insert("tokenizer.ggml.pre".to_string(), Value::S(pre.into()));
    meta.insert("tokenizer.ggml.tokens".to_string(), Value::A(vocab.into_iter().map(Value::S).collect()));
    meta.insert("tokenizer.ggml.token_type".to_string(), Value::A(types));
    meta.insert("tokenizer.ggml.merges".to_string(), Value::A(vec![]));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), Value::U(id_of(eos)));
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

fn cases(src: &str) -> Vec<(String, String, String)> {
    let j: serde_json::Value = serde_json::from_str(src).expect("fixture JSON");
    j["cases"].as_array().expect("cases").iter().map(|c| (c["name"].as_str().unwrap().to_string(), c["request_raw"].as_str().unwrap().to_string(), c["prompt"].as_str().unwrap().to_string())).collect()
}

/// The names of the cases whose prompt differs from the expected one. `norm(name, fixture prompt, engine prompt)` returns the pair to compare.
fn mismatches(tok: &Tokenizer, specials: &[&str], fixture: &str, norm: &dyn Fn(&str, &str, String) -> (String, String)) -> Vec<String> {
    let mut bad = Vec::new();
    let all = cases(fixture);
    assert!(all.len() >= 6, "the fixture has its cases");
    for (name, raw, want) in all {
        let body: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let plan = crate::tools::plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = show(specials, &tok.chat_prompt_think(&plan.messages, None, true));
        let (got, want) = norm(&name, &want, got);
        if got != want {
            eprintln!("MISMATCH {name}\n--- engine\n{got:?}\n--- expected\n{want:?}");
            bad.push(name);
        }
    }
    bad
}

fn is_json3(tok: &Tokenizer, k: crate::tools::fam3::Kind) -> bool {
    matches!(tok.tool_support(), crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::Json3 { kind, .. }) if kind == k)
}

// ------------------------------------------------------------------ SmolLM3

const S3_SPECIALS: &[&str] = &["<|im_start|>", "<|im_end|>", "<|end_of_text|>"];
const SMOL_FIXTURE: &str = include_str!("../../tools/fixtures/tool-prompts/smollm3.json");

fn smol_tok() -> Tokenizer {
    byte_tok("smollm3", "smaug-bpe", S3_SPECIALS, "<|im_end|>", include_str!("../../tools/fixtures/templates/smollm3.jinja")).expect("smollm3 tokenizer with the real template")
}

// `tool | string` of the `function` object of the two tools of the fixtures, written by hand (single quotes; a string with an escape keeps its JSON form)
const T1_PY: &str = r#"{'name': 'get_weather', 'description': 'Weather of a city', 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string', 'description': 'The city'}, 'days': {'type': 'integer'}}, 'required': ['city']}}"#;
const T2_PY: &str = r#"{'name': 'plan_trip', 'description': "Planeja uma viagem – température d'une ville ✓\nsecond line", 'parameters': {'type': 'object', 'properties': {'stops': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Paradas'}, 'options': {'type': 'object', 'properties': {'fast': {'type': 'boolean'}}}, 'budget': {'type': 'number'}, 'note': {'type': ['string', 'null']}}, 'required': ['stops']}}"#;

/// The fixture prompt (no tools in it) with the tools block of the template written where the template writes it: after the instructions, before the end tag.
fn smol_expected(name: &str, want: &str) -> String {
    let want = want.replace("16 December 2026", &today_long());
    let tools: Vec<&str> = match name {
        "tools_user" | "tool_round_trip" | "two_calls_no_text" => vec![T1_PY],
        "tools_system_user" => vec![T1_PY, T2_PY],
        "argument_types" => vec![T2_PY],
        _ => vec![],
    };
    if tools.is_empty() {
        return want;
    }
    let mut block = String::from("### Tools\n\nYou may call one or more functions to assist with the user query.\nYou are provided with function signatures within <tools></tools> XML tags:\n\n<tools>\n");
    for t in &tools {
        block.push_str(t);
        block.push('\n');
    }
    block.push_str("</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>\n\n<|im_end|>\n");
    let at = 1 + want[1..].find("<|im_start|>").expect("a second turn");
    format!("{}{}{}", &want[..at], block, &want[at..])
}

fn smol_mismatches() -> Vec<String> {
    mismatches(&smol_tok(), S3_SPECIALS, SMOL_FIXTURE, &|name, want, got| (got, smol_expected(name, want)))
}

#[test]
fn smollm3_tool_prompts_match_the_template() {
    let tok = smol_tok();
    assert!(is_json3(&tok, crate::tools::fam3::Kind::SmolXml));
    let bad = smol_mismatches();
    assert!(bad.is_empty(), "prompts that differ from the template: {bad:?}");
}

/// A tool result is a user turn, an assistant message with calls is written with its text only (the template does not write `tool_calls`), the
/// system block is closed by the tools block, and `tool_choice: none` gives the plain no-tools prompt.
#[test]
fn smollm3_history_and_tool_choice_none() {
    let tok = smol_tok();
    let raw = r#"{"messages":[{"role":"user","content":"a"},{"role":"assistant","content":"","tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"r"}],"tool_choice":"none","tools":[{"type":"function","function":{"name":"f"}}]}"#;
    let body: serde_json::Value = serde_json::from_str(raw).unwrap();
    let p = crate::tools::plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    assert!(p.offered.is_empty());
    let s = show(S3_SPECIALS, &tok.chat_prompt_think(&p.messages, None, true));
    assert!(!s.contains("### Tools") && s.ends_with("<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<|im_end|>\n<|im_start|>user\nr<|im_end|>\n<|im_start|>assistant\n"), "{s}");
}

// ------------------------------------------------------------------ Phi-4-mini

const PHI_SPECIALS: &[&str] = &["<|endoftext|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>", "<|tool|>", "<|/tool|>"];
const PHI_FIXTURE: &str = include_str!("../../tools/fixtures/tool-prompts/phi4mini.json");

fn phi_tok() -> Tokenizer {
    byte_tok("phi3", "gpt-4o", PHI_SPECIALS, "<|endoftext|>", include_str!("../../tools/fixtures/templates/phi4mini.jinja")).expect("phi-4-mini tokenizer with the real template")
}

/// The engine prompt without the BOS, without the tool list and without the system turn made for it: what llama.cpp renders (it renders no tools here).
fn phi_without_tools(mine: &str, want: &str) -> String {
    let mut s = mine.strip_prefix("<|endoftext|>").unwrap_or(mine).to_string();
    if let Some(a) = s.find("<|tool|>[") {
        let b = s.find("<|/tool|>").expect("the list is closed") + "<|/tool|>".len();
        s.replace_range(a..b, "");
    }
    let made = format!("<|system|>{PHI_DEFAULT_SYSTEM}<|end|>");
    if !want.starts_with("<|system|>") {
        if let Some(r) = s.strip_prefix(&made) {
            s = r.to_string();
        }
    }
    s
}

fn phi_mismatches() -> Vec<String> {
    mismatches(&phi_tok(), PHI_SPECIALS, PHI_FIXTURE, &|_, want, got| (phi_without_tools(&got, want), want.to_string()))
}

#[test]
fn phi4mini_prompts_match_llama_cpp_apart_from_the_tool_list() {
    let tok = phi_tok();
    assert!(is_json3(&tok, crate::tools::fam3::Kind::Phi4Mini));
    let bad = phi_mismatches();
    assert!(bad.is_empty(), "prompts that differ from llama.cpp (tools removed): {bad:?}");
}

const PHI_TOOLS_USER: &str = "<|system|>You are a helpful assistant with some tools.<|tool|>[{\"name\": \"get_weather\", \"description\": \"Weather of a city\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"The city\"}, \"days\": {\"type\": \"integer\"}}, \"required\": [\"city\"]}}]<|/tool|><|end|><|user|>Weather in Paris?<|end|><|assistant|>";

fn phi_tools_user() -> String {
    let tok = phi_tok();
    let (_, raw, _) = cases(PHI_FIXTURE).into_iter().find(|c| c.0 == "tools_user").unwrap();
    let body: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let plan = crate::tools::plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    let s = show(PHI_SPECIALS, &tok.chat_prompt_think(&plan.messages, None, true));
    s.strip_prefix("<|endoftext|>").unwrap_or(&s).to_string()
}

/// The tool list and the system turn made for it, as the model card of Phi-4-mini writes them (the hand text above), with the two tags as single tokens.
#[test]
fn phi4mini_tool_list_is_written_between_the_two_tool_tokens() {
    assert_eq!(phi_tools_user(), PHI_TOOLS_USER);
    // the tags are the ids of the vocabulary, not text
    let tok = phi_tok();
    let (_, raw, _) = cases(PHI_FIXTURE).into_iter().find(|c| c.0 == "tools_system_user").unwrap();
    let body: serde_json::Value = serde_json::from_str(&raw).unwrap();
    let plan = crate::tools::plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    let ids = tok.chat_prompt_think(&plan.messages, None, true);
    let open = 256 + PHI_SPECIALS.iter().position(|s| *s == "<|tool|>").unwrap() as u32;
    let close = 256 + PHI_SPECIALS.iter().position(|s| *s == "<|/tool|>").unwrap() as u32;
    assert_eq!(ids.iter().filter(|&&i| i == open).count(), 1);
    assert_eq!(ids.iter().filter(|&&i| i == close).count(), 1);
    // user text that spells the tag stays text
    let raw2 = r#"{"messages":[{"role":"user","content":"x <|tool|> y"}]}"#;
    let body2: serde_json::Value = serde_json::from_str(raw2).unwrap();
    let plan2 = crate::tools::plan(&body2, raw2.as_bytes(), &tok.tool_support()).unwrap();
    let ids2 = tok.chat_prompt_think(&plan2.messages, None, true);
    assert_eq!(ids2.iter().filter(|&&i| i == open).count(), 0, "user text never becomes the special token");
}

// ------------------------------------------------------------------ Granite 3.x

const G3_SPECIALS: &[&str] = &["<|end_of_text|>", "<|start_of_role|>", "<|end_of_role|>", "<|tool_call|>"];
const G3_FIXTURE: &str = include_str!("../../tools/fixtures/tool-prompts/granite3.json");

fn g3_tok() -> Tokenizer {
    byte_tok("granitemoe", "refact", G3_SPECIALS, "<|end_of_text|>", include_str!("../../tools/fixtures/templates/granite-3.1.jinja")).expect("granite 3 tokenizer with the real template")
}

fn g3_mismatches() -> Vec<String> {
    mismatches(&g3_tok(), G3_SPECIALS, G3_FIXTURE, &|_, want, got| (got, want.to_string()))
}

#[test]
fn granite3_tool_prompts_match_llama_cpp() {
    let tok = g3_tok();
    assert!(is_json3(&tok, crate::tools::fam3::Kind::Granite3));
    let bad = g3_mismatches();
    assert!(bad.is_empty(), "prompts that differ from llama.cpp: {bad:?}");
}

// ------------------------------------------------------------------ refusals and plants

/// A template of another shape is refused, not guessed: SmolLM3 without the tool variables, a Phi-3 style template, Granite without the tool turn.
#[test]
fn another_template_shape_is_not_enabled() {
    let s = byte_tok("smollm3", "smaug-bpe", S3_SPECIALS, "<|im_end|>", "<|im_start|>system\n## Metadata Reasoning Mode").unwrap();
    assert!(matches!(s.tool_support(), crate::tools::ToolSupport::No(m) if m.contains("SmolLM3")));
    let p = byte_tok("phi3", "gpt-4o", PHI_SPECIALS, "<|endoftext|>", "{{'<|user|>' + m + '<|end|>'}}").unwrap();
    assert!(matches!(p.tool_support(), crate::tools::ToolSupport::No(_)));
    let g = byte_tok("granitemoe", "refact", G3_SPECIALS, "<|end_of_text|>", "<|start_of_role|>user<|end_of_role|>x<|end_of_text|> ").unwrap();
    assert!(matches!(g.tool_support(), crate::tools::ToolSupport::No(_)));
}

/// Teeth (principle 3): `BURITI_PLANT_TOOLS=60,61,62,63,67` plants one defect in a renderer of `fam3.rs`; with the variable set this test must find the
/// defect (the real runs of the equality tests above FAIL under the same variable). One value per process, from the compiled executable.
#[test]
fn planted_prompt_defects_change_the_prompt() {
    let Ok(n) = std::env::var("BURITI_PLANT_TOOLS") else { return };
    match n.parse::<u8>().unwrap_or(0) {
        60 | 61 => assert!(!smol_mismatches().is_empty(), "plant {n} must change the SmolLM3 prompt"),
        62 => assert_ne!(phi_tools_user(), PHI_TOOLS_USER, "plant 62 must change the Phi-4-mini tool list"),
        63 | 67 => assert!(!g3_mismatches().is_empty(), "plant {n} must change the Granite 3 prompt"),
        _ => {}
    }
}

