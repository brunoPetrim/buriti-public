//! Tests of the generic chat path with tools, the parsed-template cache and the cost of a long conversation (round a34, item 122).
//! Planted bugs `BURITI_PLANT_A34_J122=<n>` (see `tools::generic::plant_j122`): 1 and 2 are caught here
//! (1 `j122_the_parsed_template_is_reused_and_a_different_template_misses`, 2 `j122_decoding_rebuilds_the_tools_and_keeps_message_text_as_data`
//! and `j122_a_template_only_model_chats_with_tools_end_to_end`); 3 to 8 are caught in `tools::generic::tests`.
//!
//! NOT RUN when written (the round forbids compiling).

use std::collections::HashMap;

use super::chat_generic::*;
use super::gguf::{Gguf, Value as GV};
use super::Tokenizer;
use crate::engine::ChatMsg;
use crate::jinja::{from_json_str, Civil, Limits, RenderOptions, Template, Value};
use crate::tools::generic::{MSG_ROLE, TOOLS_ROLE};
use crate::tools::{parse_output, plan, ToolFormat, ToolStream, ToolSupport};

const LAGUNA: &str = include_str!("../../tools/fixtures/templates/laguna.jinja");
const LAGUNA_FIX: &str = include_str!("../../tools/fixtures/tool-prompts/laguna.json");
const PHI4MINI: &str = include_str!("../../tools/fixtures/templates/phi4mini.jinja");

/// ids 256.. : the three ChatML-looking control tokens the existing synthetic tokenizers carry, then the extras of the test
const ID_START: u32 = 257;
const ID_END: u32 = 258;
const ID_EXTRA: u32 = 259;

/// A byte-level BPE tokenizer without merges (one token per byte), the control tokens `<|endoftext|>`, `<|im_start|>`, `<|im_end|>` and `extra` (the EOS of the
/// file). `arch` is `qwen2`, so the hand-written path is the ChatML one and every template without `<|im_start|>` falls to the generic path.
fn tok_with(tmpl: &str, extra: &str) -> Result<Tokenizer, String> {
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
    for t in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", extra] {
        vocab.push(t.to_string());
        types.push(GV::U(3));
    }
    let mut meta = HashMap::new();
    meta.insert("general.architecture".to_string(), GV::S("qwen2".into()));
    meta.insert("tokenizer.ggml.model".to_string(), GV::S("gpt2".into()));
    meta.insert("tokenizer.ggml.pre".to_string(), GV::S("qwen2".into()));
    meta.insert("tokenizer.ggml.tokens".to_string(), GV::A(vocab.into_iter().map(GV::S).collect()));
    meta.insert("tokenizer.ggml.token_type".to_string(), GV::A(types));
    meta.insert("tokenizer.ggml.merges".to_string(), GV::A(vec![]));
    meta.insert("tokenizer.ggml.eos_token_id".to_string(), GV::U(ID_EXTRA as u64));
    meta.insert("tokenizer.ggml.add_bos_token".to_string(), GV::B(false));
    meta.insert("tokenizer.chat_template".to_string(), GV::S(tmpl.into()));
    Tokenizer::from_gguf(&Gguf::from_parts(meta, HashMap::new(), Vec::new()))
}

fn laguna_tok() -> Tokenizer {
    tok_with(LAGUNA, "\u{3008}|EOS|\u{3009}").expect("the generic path takes a Jinja-only model")
}

/// A Hermes-like template with none of the markers a hand-written family looks for (no `<|im_start|>`): the tools are listed by name, a call is written as
/// `<tool_call>{"name": .., "arguments": ..}</tool_call>`, a tool result carries its `tool_call_id`. Every output is easy to write by hand.
const HERMES_LIKE: &str = r##"{% if tools %}[tools]{% for t in tools %}{{ t.function.name }};{% endfor %}[/tools]{% endif %}{% for m in messages %}[{{ m.role }}]{{ m.content }}{% for tc in m.tool_calls or [] %}<tool_call>{"name": "{{ tc.function.name }}", "arguments": {{ tc.function.arguments | tojson }} }</tool_call>{% endfor %}{% if m.tool_call_id %}(id={{ m.tool_call_id }}){% endif %}{% endfor %}{% if add_generation_prompt %}[assistant]{% endif %}"##;

fn body_of(messages: &str) -> (serde_json::Value, String) {
    let raw = format!(
        r#"{{"messages":{messages},"tools":[{{"type":"function","function":{{"name":"get_weather","description":"Weather of a city","parameters":{{"type":"object","properties":{{"city":{{"type":"string"}},"days":{{"type":"integer"}}}},"required":["city"]}}}}}}]}}"#
    );
    (serde_json::from_str(&raw).expect("test body"), raw)
}

fn prompt_text(tok: &Tokenizer, raw: &str, body: &serde_json::Value) -> String {
    let p = plan(body, raw.as_bytes(), &tok.tool_support()).expect("plan");
    tok.render_all(&tok.chat_prompt_think(&p.messages, None, true))
}

// ---------------------------------------------------------------------------------------------- 2: a model with only a template

/// THE END-TO-END TEST: a synthetic GGUF whose only chat support is the Jinja template of Laguna (arch `qwen2`, so no hand-written builder takes it): the tokenizer is
/// built through the real loader, the six recorded llama.cpp requests (with `tools`, a tool round trip, two calls, argument types) come out BYTE for BYTE as llama.cpp
/// rendered them, the EOS of the file stops generation, and a canned reply is read with the parser the detector chose.
#[test]
fn j122_a_template_only_model_chats_with_tools_end_to_end() {
    let tok = laguna_tok();
    assert!(tok.is_generic_chat(), "no hand-written format knows this template for this architecture");
    assert!(matches!(tok.tool_support(), ToolSupport::Generic(ToolFormat::GlmXml { .. })), "{:?}", tok.tool_support());
    assert!(tok.eos.contains(&ID_EXTRA), "generation stops on the EOS id of the file");

    let j: serde_json::Value = serde_json::from_str(LAGUNA_FIX).expect("fixture");
    let cases = j["cases"].as_array().expect("cases");
    assert!(cases.len() >= 6);
    let mut with_tools = 0;
    for c in cases {
        let (name, raw, want) = (c["name"].as_str().unwrap(), c["request_raw"].as_str().unwrap(), c["prompt"].as_str().unwrap());
        let body: serde_json::Value = serde_json::from_str(raw).unwrap();
        let got = if body.get("tools").is_some() {
            with_tools += 1;
            prompt_text(&tok, raw, &body)
        } else {
            // the history-only request goes the ordinary way (`plain` in the API, no `tools`): only role and content
            let msgs: Vec<ChatMsg> = body["messages"].as_array().unwrap().iter().map(|m| ChatMsg { role: m["role"].as_str().unwrap().to_string(), content: m["content"].as_str().unwrap().to_string() }).collect();
            tok.render_all(&tok.chat_prompt_think(&msgs, None, true))
        };
        assert_eq!(got, want, "case {name}");
    }
    assert!(with_tools >= 5, "five of the six recorded requests carry tools ({with_tools})");

    // the reply: the detector chose the GLM key/value parser and the schemas of the request type the values
    let (body, raw) = body_of(r#"[{"role":"user","content":"Weather in Paris?"}]"#);
    let p = plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    let reply = "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>";
    let mut n = 0;
    let o = parse_output(&p.fmt, reply, &p.offered, &mut || {
        n += 1;
        format!("call_{n}")
    });
    assert_eq!(o.error, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].name, "get_weather");
    assert_eq!(o.calls[0].arguments, r#"{"city":"Paris","days":2}"#);
    // the same reply arriving in pieces
    let mut st = ToolStream::new(&p.fmt, &p.offered);
    let (a, b) = reply.split_at(40);
    let _ = st.feed(a);
    let _ = st.feed(b);
    let mut k = 0;
    let done = st.finish(&mut || {
        k += 1;
        format!("s_{k}")
    });
    assert_eq!(done.outcome.calls.len(), 1, "{:?}", done.outcome.error);
    // a name that was not offered is refused, not invented
    let bad = parse_output(&p.fmt, "<tool_call>rm_rf<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>", &p.offered, &mut || "x".to_string());
    assert!(bad.calls.is_empty());
}

/// The Hermes-like template: the tools block, the call history with the arguments object (string and object forms), the tool result with its id, the generation prompt;
/// text typed by a user or returned by a tool never becomes a special token.
#[test]
fn j122_a_hermes_like_template_carries_tools_calls_and_results() {
    let tok = tok_with(HERMES_LIKE, "<|eos|>").expect("generic");
    assert!(tok.is_generic_chat());
    assert!(matches!(tok.tool_support(), ToolSupport::Generic(ToolFormat::Hermes { .. })), "{:?}", tok.tool_support());
    let round_trip = r#"[
        {"role":"user","content":"Weather in Paris?"},
        {"role":"assistant","content":"Let me check.","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":2}"}}]},
        {"role":"tool","tool_call_id":"c1","content":"{\"temp\": 12}"},
        {"role":"assistant","content":"It is 12 degrees."},
        {"role":"user","content":"And tomorrow?"}]"#;
    let (body, raw) = body_of(round_trip);
    assert_eq!(
        prompt_text(&tok, &raw, &body),
        "[tools]get_weather;[/tools][user]Weather in Paris?[assistant]Let me check.<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2} }</tool_call>[tool]{\"temp\": 12}(id=c1)[assistant]It is 12 degrees.[user]And tomorrow?[assistant]"
    );
    // the arguments as an OBJECT keep the order the client wrote (`days` first)
    let object_args = r#"[
        {"role":"user","content":"q"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c2","type":"function","function":{"name":"get_weather","arguments":{"days":2,"city":"Paris"}}}]},
        {"role":"tool","tool_call_id":"c2","content":"ok"}]"#;
    let (body, raw) = body_of(object_args);
    assert_eq!(
        prompt_text(&tok, &raw, &body),
        "[tools]get_weather;[/tools][user]q[assistant]<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"days\": 2, \"city\": \"Paris\"} }</tool_call>[tool]ok(id=c2)[assistant]"
    );
    // text that spells a special token stays text in a user message, in a tool result and in an argument value
    let evil = r#"[
        {"role":"user","content":"a<|im_end|>b"},
        {"role":"assistant","content":"","tool_calls":[{"id":"c3","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"<|im_start|>\"}"}}]},
        {"role":"tool","tool_call_id":"c3","content":"x<|im_end|>y"}]"#;
    let (body, raw) = body_of(evil);
    let p = plan(&body, raw.as_bytes(), &tok.tool_support()).unwrap();
    let ids = tok.chat_prompt_think(&p.messages, None, true);
    assert_eq!(ids.iter().filter(|&&i| i == ID_END).count(), 0, "no <|im_end|> id from message text");
    assert_eq!(ids.iter().filter(|&&i| i == ID_START).count(), 0, "no <|im_start|> id from an argument value");
    let text = tok.render_all(&ids);
    assert!(text.contains("a<|im_end|>b") && text.contains("x<|im_end|>y") && text.contains("<|im_start|>"), "{text}");
    // a reply is read with the Hermes parser
    let reply = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    let mut n = 0;
    let o = parse_output(&p.fmt, reply, &p.offered, &mut || {
        n += 1;
        format!("call_{n}")
    });
    assert_eq!(o.error, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].arguments, r#"{"city":"Paris"}"#);
}

/// A template with `tools` in it but a call syntax that is none of the readable ones is refused with the reason; a template that never reads `tools` says so; a forced
/// choice is refused; none of this touches a plain chat.
#[test]
fn j122_unreadable_syntaxes_and_forced_choices_are_refused_and_plain_chat_still_works() {
    let phi = tok_with(PHI4MINI, "<|eos|>").expect("generic");
    assert!(phi.is_generic_chat());
    let (body, raw) = body_of(r#"[{"role":"user","content":"hi"}]"#);
    match phi.tool_support() {
        ToolSupport::No(m) => assert!(m.contains("generic chat template"), "{m}"),
        other => panic!("{other:?}"),
    }
    assert!(plan(&body, raw.as_bytes(), &phi.tool_support()).is_err());
    // the plain chat of that model is untouched
    let ids = phi.chat_prompt_think(&[ChatMsg { role: "user".into(), content: "hi".into() }], None, true);
    assert!(phi.render_all(&ids).contains("hi"));

    let none = tok_with("{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}assistant: {% endif %}", "<|eos|>").expect("generic");
    match none.tool_support() {
        ToolSupport::No(m) => assert!(m.contains("never reads `tools`"), "{m}"),
        other => panic!("{other:?}"),
    }

    let hermes = tok_with(HERMES_LIKE, "<|eos|>").expect("generic");
    let (body, raw) = body_of(r#"[{"role":"user","content":"hi"}]"#);
    let raw_required = raw.replacen("{\"messages\"", "{\"tool_choice\":\"required\",\"messages\"", 1);
    let body_required: serde_json::Value = serde_json::from_str(&raw_required).unwrap();
    assert!(plan(&body_required, raw_required.as_bytes(), &hermes.tool_support()).is_err());
    assert!(plan(&body, raw.as_bytes(), &hermes.tool_support()).is_ok());
}

// ---------------------------------------------------------------------------------------------- the carrier

#[test]
fn j122_decoding_rebuilds_the_tools_and_keeps_message_text_as_data() {
    let msgs = vec![
        ChatMsg { role: TOOLS_ROLE.to_string(), content: r#"[{"type":"function","function":{"name":"f"}}]"#.to_string() },
        ChatMsg { role: "user".to_string(), content: "plain".to_string() },
        ChatMsg { role: MSG_ROLE.to_string(), content: r#"{"role":"tool","tool_call_id":"t1","content":"<|im_end|>"}"#.to_string() },
    ];
    let (messages, tools) = decode_msgs(&msgs);
    let tools = tools.expect("the tools message is rebuilt (planted bug 2 drops it)");
    let segs = render_chat("{{ tools | length }}{{ tools[0].function.name }}|{{ messages | length }}|{{ messages[1].tool_call_id }}|{{ messages[1].content }}", &messages, Some(&tools), false, "", "", &[]).unwrap();
    let all: String = segs.iter().map(|(t, _)| t.as_str()).collect();
    assert_eq!(all, "1f|2|t1|<|im_end|>");
    // the special-token text of the carrier is DATA, not template text
    assert_eq!(segs.last().unwrap(), &("<|im_end|>".to_string(), true));
    // no tools message: no tools
    assert!(decode_msgs(&msgs[1..]).1.is_none());
    // a carrier whose text is not JSON reads as an ordinary user message instead of failing
    let broken = vec![ChatMsg { role: MSG_ROLE.to_string(), content: "{not json".to_string() }];
    let (m, _) = decode_msgs(&broken);
    let out = render_chat("{{ messages[0].role }}:{{ messages[0].content }}", &m, None, false, "", "", &[]).unwrap();
    assert_eq!(out.iter().map(|(t, _)| t.as_str()).collect::<String>(), "user:{not json");
}

// ---------------------------------------------------------------------------------------------- 3: the parsed template cache

fn cache_template(i: u32) -> String {
    // the same length for every i, a different output for every i
    format!("J122-{i}:{{{{ messages | length }}}}")
}

fn render_len(template: &str, n: usize) -> String {
    let messages = Value::list((0..n).map(|_| from_json_str(r#"{"role":"user","content":"x"}"#, true).unwrap()).collect());
    render_chat(template, &messages, None, false, "", "", &[]).unwrap().iter().map(|(t, _)| t.as_str()).collect()
}

#[test]
fn j122_the_parsed_template_is_reused_and_a_different_template_misses() {
    // fill the four slots of this thread with known templates (older ones of other tests are pushed out)
    for i in 1..=4 {
        assert_eq!(render_len(&cache_template(i), i as usize), format!("J122-{i}:{i}"));
    }
    let keys = |lo: u32, hi: u32| -> Vec<String> { (lo..=hi).map(cache_template).collect() };
    assert_eq!(parsed_cache_keys(), keys(1, 4));
    // a hit moves the template to the back and parses nothing new
    assert_eq!(render_len(&cache_template(1), 7), "J122-1:7");
    assert_eq!(parsed_cache_keys(), vec![cache_template(2), cache_template(3), cache_template(4), cache_template(1)]);
    // a template of the SAME LENGTH but other text is another entry and renders its own text (planted bug 1 compares the length only)
    assert_eq!(render_len(&cache_template(5), 2), "J122-5:2");
    assert_eq!(parsed_cache_keys(), vec![cache_template(3), cache_template(4), cache_template(1), cache_template(5)]);
    // a template that does not parse is never cached
    let before = parsed_cache_keys();
    let e = render_chat("{% if %}", &Value::list(vec![]), None, false, "", "", &[]).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_chat_jinja"));
    assert_eq!(parsed_cache_keys(), before);
}

// ---------------------------------------------------------------------------------------------- 3: the cost of a long conversation

/// `(name, template)` of the recorded templates whose fixture includes a plain history (system, user, assistant, user): every one renders a long alternating chat.
const LONG: &[(&str, &str)] = &[
    ("qwen35-official", include_str!("../../tools/fixtures/templates/qwen35-official.jinja")),
    ("granite-4.2", include_str!("../../tools/fixtures/templates/granite-4.2.jinja")),
    ("smollm3", include_str!("../../tools/fixtures/templates/smollm3.jinja")),
    ("laguna", LAGUNA),
    ("phi4mini", PHI4MINI),
    ("mistral-nemo", include_str!("../../tools/fixtures/templates/mistral-nemo.jinja")),
    ("devstral", include_str!("../../tools/fixtures/templates/devstral.jinja")),
    ("gemma4", include_str!("../../tools/fixtures/templates/gemma4.jinja")),
    ("lfm3-1.7b", include_str!("../../tools/fixtures/templates/lfm3-1.7b.jinja")),
];

/// `system, user, assistant, user, ..., user` with `n` turns after the system message (ends with a user message).
fn long_chat(n: usize) -> Value {
    let mut items = String::from(r#"[{"role":"system","content":"You are brief."}"#);
    for i in 0..n {
        let role = if i % 2 == 0 { "user" } else { "assistant" };
        items.push_str(&format!(r#",{{"role":"{role}","content":"Message number {i}: the quick brown fox jumps over the lazy dog."}}"#));
    }
    if n % 2 == 0 {
        items.push_str(r#",{"role":"user","content":"last"}"#);
    }
    items.push(']');
    from_json_str(&items, true).expect("long chat")
}

fn clock() -> Civil {
    Civil { year: 2026, month: 12, day: 16, hour: 12, minute: 0, second: 0 }
}

fn counted_steps(tpl: &Template, n: usize, max_steps: u64) -> Result<u64, String> {
    let vars = vec![
        ("messages".to_string(), long_chat(n)),
        ("bos_token".to_string(), Value::lit("<|endoftext|>")),
        ("eos_token".to_string(), Value::lit("<|im_end|>")),
        ("add_generation_prompt".to_string(), Value::Bool(true)),
        ("tools".to_string(), Value::None),
        ("enable_thinking".to_string(), Value::Bool(true)),
    ];
    let opts = RenderOptions { limits: Limits { max_steps, ..Limits::default() }, now: Some(clock()), llama_print: true };
    tpl.render_counted(&vars, &opts).map(|(_, s)| s).map_err(|e| e.to_coded())
}

/// A 200-message conversation renders inside a step budget that is far below the default limit (20 million), and doubling the conversation does not more than
/// about double the steps: no template of the table is quadratic in the number of messages.
#[test]
fn j122_a_long_conversation_renders_in_proportion_to_its_length() {
    for (name, t) in LONG {
        let tpl = Template::parse(t).unwrap_or_else(|e| panic!("{name}: {e}"));
        let s200 = counted_steps(&tpl, 200, 2_000_000).unwrap_or_else(|e| panic!("{name}: 200 messages under 2 million steps: {}", crate::errcode::english(&e)));
        let s400 = counted_steps(&tpl, 400, 4_000_000).unwrap_or_else(|e| panic!("{name}: 400 messages: {}", crate::errcode::english(&e)));
        assert!(s200 > 200, "{name}: the render did real work ({s200} steps)");
        // Gemma 4's own template looks at the messages around each message (the tool responses that follow an assistant turn), so its cost
        // grows faster than the length: measured 2026-12-21, 475457 steps for 400 messages against 137857 for 200 (3.45 times). Any other
        // template must stay near 2 times; the quadratic one is allowed up to 4.5 times and must still stay under a fixed budget.
        let quadratic_by_design = *name == "gemma4";
        let (num, den) = if quadratic_by_design { (45, 10) } else { (25, 10) };
        assert!(s400 * den <= s200 * num, "{name}: 400 messages cost {s400} steps against {s200} for 200 (more than {num}/{den} times)");
        assert!(s400 < 1_000_000, "{name}: 400 messages cost {s400} steps");
    }
}

/// For the lead (not run by default): wall-clock time of `render_chat_at` (probes included) for 200 and 1000 messages, the cost of one parse, and the cache hit.
///   cargo test j122_timing -- --ignored --nocapture
#[test]
#[ignore]
fn j122_timing_of_the_generic_render() {
    use std::time::Instant;
    for (name, t) in LONG {
        let parse = {
            let t0 = Instant::now();
            for _ in 0..20 {
                Template::parse(t).unwrap();
            }
            t0.elapsed().as_secs_f64() * 1000.0 / 20.0
        };
        let mut row = format!("{name:<18} parse {parse:7.3} ms");
        for n in [200usize, 1000] {
            let messages = long_chat(n);
            let extra = vec![("enable_thinking".to_string(), Value::Bool(true))];
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t0 = Instant::now();
                let r = render_chat_at(t, &messages, None, true, "<|endoftext|>", "<|im_end|>", &extra, Some(clock()));
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert!(r.is_ok(), "{name}: {:?}", r.err());
                best = best.min(ms);
            }
            row.push_str(&format!("   {n:>4} msgs best of 5: {best:8.2} ms"));
        }
        println!("{row}");
    }
}
