//! Tests of the Mistral tool formats (`mistral.rs`). Planted bugs (`BURITI_PLANT_TOOLS=50..56`, see `plant` in `mistral.rs`; one value per process,
//! run from the compiled test executable) and the tests that must FAIL under each:
//! 50 (a string member of a tool written through `tojson`, escaped) `nemo_tool_prompts_match_llama_cpp`; 51 (`,` instead of `, ` between two calls)
//! `nemo_tool_prompts_match_llama_cpp`; 52 (a second call lost by the parser) `json_parser_*`, `args_parser_*`; 53 (the call characters of the client are not removed)
//! `client_text_never_becomes_a_marker`; 54 (an id that fits is rewritten) `nemo_tool_prompts_match_llama_cpp`; 55 (the Nemo tools block in front of the wrong user
//! message, `tokenizer.rs`) `nemo_tool_prompts_match_llama_cpp`; 56 (the stream lets the start of `[TOOL_CALLS]` through) `stream_holds_back_the_opener`.
//! `planted_prompt_defects_change_the_prompt` proves 50, 51, 54 and 55 change a prompt.
//!
//! The prompt tests compare the token ids, turned back into text, with what llama.cpp b12606 renders (`/apply-template --jinja`) from the REAL chat template
//! of each model file (`tools/fixtures/templates/`, `tools/fixtures/tool-prompts/`). In those renderings the BOS is written as `<|endoftext|>` and the EOS as
//! `<|im_end|>` (the small model the lead used had no BOS text of its own): the synthetic vocabulary below names its BOS and EOS the same way, so the
//! text is compared as it is, with the BOS id the tokenizer adds itself standing for the `{{ bos_token }}` of the template.

use serde_json::json;

use super::*;
use crate::native::gguf::{Gguf, Value as GV};
use crate::native::Tokenizer;
use crate::tools::{parse_output, plan, ToolChoice, ToolFormat, ToolStream, ToolSupport};

const NEMO: &str = include_str!("../../tools/fixtures/templates/mistral-nemo.jinja");
const MINISTRAL: &str = include_str!("../../tools/fixtures/templates/ministral3.jinja");
const DEVSTRAL: &str = include_str!("../../tools/fixtures/templates/devstral.jinja");
const V03: &str = include_str!("../../tools/fixtures/templates/mistral-v03.jinja");
const NEMO_FIX: &str = include_str!("../../tools/fixtures/tool-prompts/mistral-nemo.json");
const MINISTRAL_FIX: &str = include_str!("../../tools/fixtures/tool-prompts/ministral3.json");
const DEVSTRAL_FIX: &str = include_str!("../../tools/fixtures/tool-prompts/devstral.json");
const V03_FIX: &str = include_str!("../../tools/fixtures/tool-prompts/mistral-v03.json");

/// ids 256.. in this order: BOS, EOS, then the control tokens of the Mistral vocabularies
const SPECIALS: &[&str] = &["<|endoftext|>", "<|im_end|>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[ARGS]"];

/// A "tekken" tokenizer over bytes (the same construction as the other synthetic tokenizers of the engine tests).
fn tok_with(arch: &str, tmpl: &str, specials: &[&str]) -> Result<Tokenizer, String> {
    let mut vocab: Vec<String> = Vec::new();
    let mut types: Vec<GV> = Vec::new();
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
        types.push(GV::U(1));
    }
    for t in specials {
        vocab.push(t.to_string());
        types.push(GV::U(3));
    }
    let mut meta = std::collections::HashMap::new();
    meta.insert("general.architecture".to_string(), GV::S(arch.into()));
    meta.insert("tokenizer.ggml.model".to_string(), GV::S("gpt2".into()));
    meta.insert("tokenizer.ggml.pre".to_string(), GV::S("tekken".into()));
    meta.insert("tokenizer.ggml.tokens".to_string(), GV::A(vocab.into_iter().map(GV::S).collect()));
    meta.insert("tokenizer.ggml.token_type".to_string(), GV::A(types));
    meta.insert("tokenizer.ggml.merges".to_string(), GV::A(vec![GV::S("z z".into())]));
    meta.insert("tokenizer.ggml.bos_token_id".to_string(), GV::U(256));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), GV::U(257));
    meta.insert("tokenizer.ggml.add_bos_token".to_string(), GV::B(true));
    meta.insert("tokenizer.chat_template".to_string(), GV::S(tmpl.into()));
    Tokenizer::from_gguf(&Gguf::from_parts(meta, std::collections::HashMap::new(), Vec::new()))
}

fn tok(arch: &str, tmpl: &str) -> Tokenizer {
    tok_with(arch, tmpl, SPECIALS).expect("tokenizer")
}

fn show(ids: &[u32]) -> String {
    let mut out: Vec<u8> = Vec::new();
    for &i in ids {
        if i < 256 {
            out.push(i as u8);
        } else {
            out.extend(SPECIALS[i as usize - 256].bytes());
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The names of the cases whose prompt differs from llama.cpp's (empty = all equal).
fn mismatches(t: &Tokenizer, fixture: &str) -> Vec<String> {
    let j: serde_json::Value = serde_json::from_str(fixture).expect("fixture JSON");
    let cases = j["cases"].as_array().expect("cases");
    assert!(cases.len() >= 6, "the fixture has its six cases");
    let mut bad = Vec::new();
    for c in cases {
        let (name, raw, want) = (c["name"].as_str().unwrap(), c["request_raw"].as_str().unwrap(), c["prompt"].as_str().unwrap());
        let body: serde_json::Value = serde_json::from_str(raw).unwrap();
        let p = plan(&body, raw.as_bytes(), &t.tool_support()).unwrap_or_else(|e| panic!("{name}: {e}"));
        let got = show(&t.chat_prompt_think(&p.messages, None, true));
        if got != want {
            eprintln!("MISMATCH {name}\n--- engine\n{got:?}\n--- llama.cpp\n{want:?}");
            bad.push(name.to_string());
        }
    }
    bad
}

fn is_mistral(t: &Tokenizer, k: Kind) -> bool {
    matches!(t.tool_support(), ToolSupport::Yes(ToolFormat::Mistral { kind }) if kind == k)
}

#[test]
fn nemo_tool_prompts_match_llama_cpp() {
    let t = tok("llama", NEMO);
    assert!(is_mistral(&t, Kind::Json), "{:?}", t.tool_support());
    let bad = mismatches(&t, NEMO_FIX);
    assert!(bad.is_empty(), "prompts that differ from llama.cpp: {bad:?}");
}

#[test]
fn ministral3_tool_prompts_match_llama_cpp() {
    let t = tok("mistral3", MINISTRAL);
    assert!(is_mistral(&t, Kind::Args), "{:?}", t.tool_support());
    let bad = mismatches(&t, MINISTRAL_FIX);
    assert!(bad.is_empty(), "prompts that differ from llama.cpp: {bad:?}");
}

#[test]
fn devstral_tool_prompts_match_llama_cpp() {
    let t = tok("mistral3", DEVSTRAL);
    assert!(is_mistral(&t, Kind::Args), "{:?}", t.tool_support());
    let bad = mismatches(&t, DEVSTRAL_FIX);
    assert!(bad.is_empty(), "prompts that differ from llama.cpp: {bad:?}");
}

/// Teeth: with a defect planted, the prompts of the Nemo fixture differ. The planted run of the other tests is what fails; this one proves the defects are visible.
#[test]
fn planted_prompt_defects_change_the_prompt() {
    let Ok(n) = std::env::var("BURITI_PLANT_TOOLS") else { return };
    if !matches!(n.as_str(), "50" | "51" | "54" | "55") {
        return;
    }
    assert!(!mismatches(&tok("llama", NEMO), NEMO_FIX).is_empty(), "plant {n} must change at least one prompt");
}

/// The Mistral 7B v0.3 file used for the fixtures has NO tools in its template (llama.cpp renders `tools` away), and the official template with
/// `[AVAILABLE_TOOLS]` was never recorded: the family stays refused. The refusal is by the template text: a template with the marker and any other
/// layout is `not implemented`, and the file template is `no template`.
#[test]
fn mistral_v03_file_has_no_tools_in_its_template() {
    assert!(!V03.contains("AVAILABLE_TOOLS") && !V03.contains("TOOL_CALLS"));
    let j: serde_json::Value = serde_json::from_str(V03_FIX).unwrap();
    let c = &j["cases"][0];
    assert_eq!(c["name"], "tools_user");
    assert_eq!(c["prompt"], "<|endoftext|>[INST] Weather in Paris? [/INST]", "llama.cpp renders the request with tools WITHOUT any tools block");
    // a Tekken tokenizer with the v0.3 text is not mistaken for a tool format
    let t = tok("llama", NEMO.replace("[AVAILABLE_TOOLS]", "[AVAILABLE_TOOLS ]").as_str());
    assert!(matches!(t.tool_support(), ToolSupport::No(_)), "a Nemo-like template whose marker differs is refused");
}

#[test]
fn tools_are_refused_when_the_vocabulary_lacks_the_control_tokens() {
    let without_args = &SPECIALS[..SPECIALS.len() - 1];
    // Nemo does not need `[ARGS]`
    assert!(matches!(tok_with("llama", NEMO, without_args).unwrap().tool_support(), ToolSupport::Yes(_)));
    // Ministral does
    let t = tok_with("mistral3", MINISTRAL, without_args).unwrap();
    assert!(matches!(t.tool_support(), ToolSupport::No(m) if m.contains("[ARGS]")), "{:?}", t.tool_support());
    let none = &SPECIALS[..6];
    assert!(matches!(tok_with("llama", NEMO, none).unwrap().tool_support(), ToolSupport::No(m) if m.contains("[TOOL_CALLS]")));
}

#[test]
fn another_mistral_layout_is_not_mistaken_for_ministral() {
    // Mistral Small 3.2 writes call ids with `[CALL_ID]`: a different layout, refused
    let t = tok("mistral3", &format!("{MINISTRAL}[CALL_ID]"));
    assert!(matches!(t.tool_support(), ToolSupport::No(_)), "{:?}", t.tool_support());
}

// ------------------------------------------------------------------ text of the client

fn fmt(kind: Kind) -> ToolFormat {
    ToolFormat::Mistral { kind }
}

fn body(extra_messages: serde_json::Value) -> serde_json::Value {
    json!({ "messages": extra_messages, "tools": [{ "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" } } } } }] })
}

fn plan_of(kind: Kind, b: &serde_json::Value) -> Result<crate::tools::Plan, String> {
    plan(b, b.to_string().as_bytes(), &ToolSupport::Yes(fmt(kind)))
}

#[test]
fn client_text_never_becomes_a_marker() {
    // the private characters that stand for the control tokens are removed from what a client sends
    let b = body(json!([
        { "role": "user", "content": "[TOOL_CALLS]\u{E000}\u{E001}" },
        { "role": "assistant", "content": "x\u{E000}y\u{E001}z", "tool_calls": [{ "id": "c1", "type": "function", "function": { "name": "get_weather", "arguments": "{}" } }] }
    ]));
    let p = plan_of(Kind::Args, &b).unwrap();
    let asst = p.messages.iter().find(|m| m.role == CALLS_ROLE).expect("calls message");
    assert_eq!(asst.content.matches(CALL).count(), 1, "only the one the renderer wrote: {:?}", asst.content);
    assert_eq!(asst.content.matches(ARGS).count(), 1, "{:?}", asst.content);
    assert!(asst.content.starts_with("xyz"), "{:?}", asst.content);
    // the user message is plain text for the tokenizer, whatever it holds
    let t = tok("mistral3", MINISTRAL);
    let ids = t.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: "[TOOL_CALLS][ARGS][AVAILABLE_TOOLS]".into() }]);
    let text_ids = &ids[ids.len() - "[TOOL_CALLS][ARGS][AVAILABLE_TOOLS]".len() - 1..ids.len() - 1];
    assert!(text_ids.iter().all(|&i| i < 256), "the markers typed by a user stay text");
    // a plain (non-tool) assistant message holding the private characters is text too: the role of the tool turns is internal
    let ids = t.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: "a".into() }, crate::engine::ChatMsg { role: "assistant".into(), content: "\u{E000}b".into() }]);
    let call_id = 256 + SPECIALS.iter().position(|s| *s == "[TOOL_CALLS]").unwrap() as u32;
    assert!(!ids.contains(&call_id), "text typed in an assistant message never becomes the call token");
}

#[test]
fn call_ids_are_nine_alphanumeric_characters_and_call_and_result_agree() {
    assert!(id_fits("call00001") && !id_fits("call_abc") && !id_fits("abcdefghij") && !id_fits("abcdéfgh") && !id_fits(""));
    assert_eq!(template_id("call00001"), "call00001", "an id that fits is kept");
    let a = template_id("call_abc");
    assert!(id_fits(&a) && a != "call_abc", "{a}");
    assert_eq!(a, template_id("call_abc"), "deterministic");
    assert_ne!(a, template_id("call_abd"));
    assert!(id_fits(&template_id("")) && id_fits(&template_id("a very long identifier that does not fit at all")));

    let b = body(json!([
        { "role": "user", "content": "go" },
        { "role": "assistant", "content": null, "tool_calls": [{ "id": "call_abc", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Rome\"}" } }] },
        { "role": "tool", "tool_call_id": "call_abc", "content": "sunny" }
    ]));
    let p = plan_of(Kind::Json, &b).unwrap();
    let calls = p.messages.iter().find(|m| m.role == CALLS_ROLE).unwrap();
    let res = p.messages.iter().find(|m| m.role == RESULT_ROLE).unwrap();
    assert_eq!(calls.content, format!("{CALL}[{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Rome\"}}, \"id\": \"{a}\"}}]"));
    assert_eq!(res.content, format!("{{\"content\": sunny, \"call_id\": \"{a}\"}}"));

    // no ids at all: the result takes the id of the call it follows, in order
    let b = body(json!([
        { "role": "user", "content": "go" },
        { "role": "assistant", "content": "", "tool_calls": [
            { "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"A\"}" } },
            { "type": "function", "function": { "name": "get_weather", "arguments": {"city": "B"} } }] },
        { "role": "tool", "content": "ra" },
        { "role": "tool", "content": "rb" }
    ]));
    let p = plan_of(Kind::Json, &b).unwrap();
    let (i0, i1) = (template_id("call-index-0"), template_id("call-index-1"));
    assert_ne!(i0, i1);
    let calls = p.messages.iter().find(|m| m.role == CALLS_ROLE).unwrap();
    assert!(calls.content.contains(&format!("\"id\": \"{i0}\"")) && calls.content.contains(&format!("\"id\": \"{i1}\"")), "{}", calls.content);
    let res: Vec<&str> = p.messages.iter().filter(|m| m.role == RESULT_ROLE).map(|m| m.content.as_str()).collect();
    assert_eq!(res, vec![format!("{{\"content\": ra, \"call_id\": \"{i0}\"}}"), format!("{{\"content\": rb, \"call_id\": \"{i1}\"}}")]);

    // a result with nothing to answer, and a system message that is not the first one: the templates raise, so does the renderer
    assert!(plan_of(Kind::Json, &body(json!([{ "role": "user", "content": "a" }, { "role": "tool", "content": "x" }]))).is_err());
    assert!(plan_of(Kind::Args, &body(json!([{ "role": "user", "content": "a" }, { "role": "system", "content": "x" }]))).is_err());
}

#[test]
fn tools_block_follows_the_system_message_and_nothing_is_added_without_tools() {
    let b = body(json!([{ "role": "system", "content": "S" }, { "role": "user", "content": "u" }]));
    let roles = |k| plan_of(k, &b).unwrap().messages.iter().map(|m| m.role.clone()).collect::<Vec<_>>();
    assert_eq!(roles(Kind::Args), ["system", TOOLS_ROLE, "user"]);
    assert_eq!(roles(Kind::Json), ["system", TOOLS_ROLE, "user"]);
    // tool_choice none: the model does not see the tools
    let mut none = b.clone();
    none["tool_choice"] = json!("none");
    assert_eq!(plan_of(Kind::Json, &none).unwrap().messages.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(), ["system", "user"]);
}

#[test]
fn context_policy_keeps_the_tools_block_with_the_system_prefix() {
    use crate::ctxpolicy::{fit, Policy};
    let m = |r: &str, c: &str| crate::engine::ChatMsg { role: r.into(), content: c.into() };
    let msgs = vec![m("system", "SS"), m(TOOLS_ROLE, "TOOLSBLOCK"), m("user", "old-question"), m("assistant", "old-answer"), m("user", "new-question")];
    let count = |x: &[crate::engine::ChatMsg]| x.iter().map(|y| y.content.len()).sum::<usize>();
    let f = fit(&msgs, Policy::Window, count(&msgs) - 1, &count).unwrap();
    let roles: Vec<&str> = f.messages.iter().map(|x| x.role.as_str()).collect();
    assert_eq!(roles, ["system", TOOLS_ROLE, "user"], "the first turn goes, the tools stay");
}

// ------------------------------------------------------------------ the model's output

fn offered() -> Vec<String> {
    vec!["get_weather".to_string(), "now".to_string()]
}

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

#[test]
fn json_parser_reads_the_call_list_all_or_nothing() {
    let f = fmt(Kind::Json);
    let one = parse_output(&f, "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"abc123xyz\"}]", &offered(), &mut ids());
    assert_eq!(one.error, None);
    assert_eq!(one.content, None);
    assert_eq!(one.calls, vec![Call { id: "call_1".into(), name: "get_weather".into(), arguments: "{\"city\":\"Paris\"}".into() }], "the id of the model is replaced by the server's");
    // two calls, text before them, the arguments as a JSON text, no arguments
    let two = parse_output(&f, "Checking.\n[TOOL_CALLS][{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"A\\\"}\"},{\"name\":\"now\"}]", &offered(), &mut ids());
    assert_eq!(two.error, None);
    assert_eq!(two.content.as_deref(), Some("Checking."));
    assert_eq!(two.calls.iter().map(|c| (c.name.as_str(), c.arguments.as_str())).collect::<Vec<_>>(), [("get_weather", "{\"city\":\"A\"}"), ("now", "{}")]);
    // no marker: text, even if it looks like JSON
    let plain = parse_output(&f, "[{\"name\": \"get_weather\", \"arguments\": {}}]", &offered(), &mut ids());
    assert_eq!((plain.calls.len(), plain.error.as_deref()), (0, None));
    // everything below is refused as a whole: the raw text comes back with the reason, no call survives
    for bad in [
        "[TOOL_CALLS][{\"name\": \"delete_all\", \"arguments\": {}}]",
        "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {}}, {\"name\": \"delete_all\", \"arguments\": {}}]",
        "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": [1]}]",
        "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Pa",
        "[TOOL_CALLS][]",
        "[TOOL_CALLS]{\"name\": \"get_weather\", \"arguments\": {}}",
        "[TOOL_CALLS][{\"arguments\": {}}]",
        "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {}}] and more text",
        "[TOOL_CALLS][1]",
        "[TOOL_CALLS]",
    ] {
        let o = parse_output(&f, bad, &offered(), &mut ids());
        assert!(o.calls.is_empty() && o.error.is_some() && o.content.as_deref() == Some(bad), "{bad}: {o:?}");
    }
}

#[test]
fn args_parser_reads_name_args_pairs_all_or_nothing() {
    let f = fmt(Kind::Args);
    let one = parse_output(&f, "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}", &offered(), &mut ids());
    assert_eq!(one.error, None);
    assert_eq!(one.calls, vec![Call { id: "call_1".into(), name: "get_weather".into(), arguments: "{\"city\":\"Paris\"}".into() }]);
    let two = parse_output(&f, "On it.[TOOL_CALLS]get_weather[ARGS]{\"city\":\"A\"}[TOOL_CALLS]now[ARGS]{}", &offered(), &mut ids());
    assert_eq!(two.error, None);
    assert_eq!(two.content.as_deref(), Some("On it."));
    assert_eq!(two.calls.iter().map(|c| (c.id.as_str(), c.name.as_str(), c.arguments.as_str())).collect::<Vec<_>>(), [("call_1", "get_weather", "{\"city\":\"A\"}"), ("call_2", "now", "{}")]);
    // an empty argument text is an empty object
    assert_eq!(parse_output(&f, "[TOOL_CALLS]now[ARGS]", &offered(), &mut ids()).calls[0].arguments, "{}");
    assert!(parse_output(&f, "no marker here", &offered(), &mut ids()).calls.is_empty());
    for bad in [
        "[TOOL_CALLS]delete_all[ARGS]{}",
        "[TOOL_CALLS]get_weather{\"city\":\"x\"}",
        "[TOOL_CALLS]get_weather[ARGS][1]",
        "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"x",
        "[TOOL_CALLS]get_weather[ARGS]{} trailing",
        "[TOOL_CALLS]now[ARGS]{}[TOOL_CALLS]delete_all[ARGS]{}",
        "[TOOL_CALLS]",
    ] {
        let o = parse_output(&f, bad, &offered(), &mut ids());
        assert!(o.calls.is_empty() && o.error.is_some() && o.content.as_deref() == Some(bad), "{bad}: {o:?}");
    }
}

#[test]
fn stream_holds_back_the_opener() {
    for (kind, text) in [(Kind::Args, ["Let me check.\n[TOOL_", "CALLS]get_weather[ARGS]{\"city\":", "\"Paris\"}"]), (Kind::Json, ["Let me check.\n[TOOL_", "CALLS][{\"name\": \"get_weather\", \"arguments\": ", "{\"city\":\"Paris\"}}]"])] {
        let f = fmt(kind);
        let mut s = ToolStream::new(&f, &offered());
        let mut shown = String::new();
        for (i, part) in text.iter().enumerate() {
            let out = s.feed(part);
            if i == 0 {
                assert_eq!(out, "Let me check.", "the start of the opener is held back");
            }
            shown.push_str(&out);
        }
        let d = s.finish(&mut ids());
        shown.push_str(&d.tail);
        assert_eq!(shown, "Let me check.", "{kind:?}");
        assert_eq!(d.outcome.error, None, "{kind:?}");
        assert_eq!(d.outcome.calls.len(), 1, "{kind:?}");
        assert_eq!(d.outcome.calls[0].arguments, "{\"city\":\"Paris\"}");
    }
    // text that merely looks like the start of the marker is released when it turns out not to be one
    let mut s = ToolStream::new(&fmt(Kind::Json), &offered());
    let a = s.feed("see [TOOL");
    let b = s.feed("S] list");
    let d = s.finish(&mut ids());
    assert_eq!(format!("{a}{b}{}", d.tail), "see [TOOLS] list");
    assert!(d.outcome.calls.is_empty());
}

#[test]
fn forced_choice_is_enforced_by_a_grammar_and_describe_says_mistral() {
    // A19: the call marker is a control token the trie now lets a grammar write (`tools/forced_more.rs`, tests in `forced_more_tests.rs`)
    let b = body(json!([{ "role": "user", "content": "x" }]));
    for kind in [Kind::Json, Kind::Args] {
        let g = crate::forced::grammar(&b, &fmt(kind), &["get_weather".to_string()], &ToolChoice::Required).unwrap().expect("a grammar");
        assert!(!g.start().is_empty());
        let d = ToolSupport::Yes(fmt(kind)).describe();
        assert_eq!(d["format"], "mistral");
        assert_eq!(d["forced_choice"], true);
    }
}
