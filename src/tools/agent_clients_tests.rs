//! Tests of the request and answer shapes that agent clients (OpenClaw, Continue, Cline, Open WebUI) use with `tools` (D-CLIENTS,
//! `docs/AGENT-CLIENTS.md`). The request shapes are built from the published docs and sources of those projects, NOT captured from
//! the real programs (nobody ran them): they pin what Buriti does with each shape. No model file, no network.
//!
//! Planted bugs (`BURITI_PLANT_CLIENTS=<n>`, see `clients::plant`; run the compiled test executable with the variable set):
//! 31 (`answer_start` ignores `</think>`) is caught by `an_opener_inside_the_reasoning_is_not_a_call` and
//! `the_reasoning_opener_stream_assembles`; 32 (no keep-alive comment) by `a_buffered_tool_call_keeps_the_connection_alive`
//! in `openai.rs`. The other tests pin behaviour that already existed (they have no planted bug: they fail if the behaviour changes).

use super::*;

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

fn names(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

fn hermes() -> ToolFormat {
    ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None }
}

fn plan_with(raw: &str, fmt: ToolFormat) -> Result<Plan, String> {
    let body: Value = serde_json::from_str(raw).unwrap();
    plan(&body, raw.as_bytes(), &ToolSupport::Yes(fmt))
}

const XML_TOOLS: &str = r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{"type":"string"}},"required":["s"]}}}]"#;

fn xml_fmt() -> ToolFormat {
    let schemas = parse_tools(&format!(r#"{{"tools":{XML_TOOLS}}}"#)).unwrap().iter().map(xml::schema_of).collect();
    ToolFormat::QwenXml { next: true, schemas }
}

// ------------------------------------------------------------------ request shapes

/// The shape Continue sends (`openaiTypeConverters.ts`): `strict`, `parallel_tool_calls`, `tool_choice: "auto"`, an empty assistant
/// text written as one space, a tool result whose content is a list of text parts.
#[test]
fn continue_shaped_request() {
    let raw = r#"{"model":"m","stream":true,"stream_options":{"include_usage":true},"max_tokens":2048,"parallel_tool_calls":true,"tool_choice":"auto",
      "tools":[{"type":"function","function":{"name":"read_file","description":"Read","parameters":{"type":"object","properties":{"filepath":{"type":"string"}},"required":["filepath"]},"strict":false}}],
      "messages":[{"role":"system","content":"sys"},{"role":"user","content":[{"type":"text","text":"Read a.txt"}]},
        {"role":"assistant","content":" ","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"filepath\":\"a.txt\"}"}}]},
        {"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"hello"},{"type":"text","text":" world"}]}]}"#;
    let p = plan_with(raw, hermes()).unwrap();
    assert_eq!(p.offered, names(&["read_file"]));
    assert_eq!(p.choice, ToolChoice::Auto);
    assert!(p.messages[0].content.starts_with("sys\n\n# Tools"), "{}", p.messages[0].content);
    assert!(p.messages[0].content.contains("\"strict\": false"), "`strict` stays in the tool text, in the client's order");
    assert_eq!((p.messages[1].role.as_str(), p.messages[1].content.as_str()), ("user", "Read a.txt"));
    assert_eq!(p.messages[2].role, "assistant");
    assert!(p.messages[2].content.contains("\"arguments\": {\"filepath\": \"a.txt\"}}"), "{}", p.messages[2].content);
    assert_eq!((p.messages[3].role.as_str(), p.messages[3].content.as_str()), ("user", "<tool_response>\nhello world\n</tool_response>"));
}

/// The shape of OpenClaw's gateway docs and its `compat` flags: role `developer`, an assistant with `content: null`, a tool result
/// with an EMPTY list of parts ("if a tool produces no text, still send a result with content '' or an empty text-part array"),
/// a `name` on the tool message and one tool message without `tool_call_id`.
#[test]
fn openclaw_shaped_request() {
    let raw = r#"{"tools":[{"type":"function","function":{"name":"exec","parameters":{}}}],
      "messages":[{"role":"developer","content":"rules"},{"role":"user","content":"run it"},
        {"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"exec","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"exec","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"c1","name":"exec","content":[]},
        {"role":"tool","name":"exec","content":"x"}]}"#;
    let p = plan_with(raw, hermes()).unwrap();
    assert!(p.messages[0].content.starts_with("rules\n\n# Tools"), "{}", p.messages[0].content);
    assert_eq!(p.messages[2].content, "<tool_call>\n{\"name\": \"exec\", \"arguments\": {}}\n</tool_call>\n<tool_call>\n{\"name\": \"exec\", \"arguments\": {}}\n</tool_call>");
    assert_eq!(p.messages[3].content, "<tool_response>\n\n</tool_response>\n<tool_response>\nx\n</tool_response>", "both results are ONE user turn, in order");
    assert_eq!(p.messages.len(), 4);
}

/// `parameters` missing, `{}` and without `type`: all accepted (the OpenAI API accepts them); a no-argument call is read back.
#[test]
fn tools_with_empty_or_untyped_parameters() {
    let raw = r#"{"tools":[{"type":"function","function":{"name":"ping"}},{"type":"function","function":{"name":"empty","parameters":{}}},
      {"type":"function","function":{"name":"untyped","parameters":{"properties":{"a":{"type":"string"}}}}}],
      "messages":[{"role":"user","content":"x"}]}"#;
    for fmt in [hermes(), ToolFormat::Llama3, xml_fmt()] {
        assert_eq!(plan_with(raw, fmt).unwrap().offered, names(&["ping", "empty", "untyped"]));
    }
    let p = plan_with(raw, xml_fmt()).unwrap();
    let o = parse_output(&p.fmt, "<tool_call>\n<function=ping>\n</function>\n</tool_call>", &p.offered, &mut ids());
    assert_eq!((o.error.clone(), o.calls.len()), (None, 1), "{o:?}");
    assert_eq!(o.calls[0].arguments, "{}");
    let o = parse_output(&p.fmt, "<tool_call>\n<function=untyped>\n<parameter=a>\nv\n</parameter>\n</function>\n</tool_call>", &p.offered, &mut ids());
    assert_eq!(o.calls[0].arguments, "{\"a\":\"v\"}");
    // an argument the tool does not declare is refused (all or nothing), the raw text comes back
    let o = parse_output(&p.fmt, "<tool_call>\n<function=ping>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>", &p.offered, &mut ids());
    assert!(o.calls.is_empty() && o.error.as_deref().unwrap_or("").contains("not declared"), "{o:?}");
}

/// What `tool_choice` accepts today (documented in `docs/AGENT-CLIENTS.md`): the forms of the OpenAI API a client sends, and a clear
/// refusal for the newer ones (`allowed_tools`, `custom`) and for the legacy `role: "function"`.
#[test]
fn tool_choice_and_role_forms() {
    let base = |choice: &str| {
        format!(r#"{{"tools":[{{"type":"function","function":{{"name":"a"}}}}],{choice}"messages":[{{"role":"user","content":"x"}}]}}"#)
    };
    for ok in ["", r#""tool_choice":null,"#, r#""tool_choice":"auto","#, r#""tool_choice":"none","#, r#""tool_choice":{"type":"function","function":{"name":"a"}},"#] {
        assert!(plan_with(&base(ok), hermes()).is_ok(), "{ok}");
    }
    for bad in [r#""tool_choice":{"type":"allowed_tools","allowed_tools":{"mode":"auto","tools":[]}},"#, r#""tool_choice":{"type":"custom","custom":{"name":"a"}},"#, r#""tool_choice":"any","#] {
        assert!(plan_with(&base(bad), hermes()).is_err(), "{bad}");
    }
    let legacy = r#"{"tools":[{"type":"function","function":{"name":"a"}}],"messages":[{"role":"function","name":"a","content":"x"}]}"#;
    assert!(plan_with(legacy, hermes()).unwrap_err().contains("role `function`"));
    // A24: every call format has a grammar for a forced call now (MiniCPM5 was the last one refused here); a schema that cannot be enforced is still refused with the reason
    let body: Value = serde_json::from_str(&base(r#""tool_choice":"required","#)).unwrap();
    let minicpm = ToolFormat::MiniCpm { schemas: vec![] };
    assert!(crate::forced::grammar(&body, &minicpm, &names(&["a"]), &ToolChoice::Required).map(|g| g.is_some()).unwrap_or(false));
    let bad: Value = serde_json::from_str(r#"{"tools":[{"type":"function","function":{"name":"a","parameters":{"type":"object","properties":{"x":{"type":"string","pattern":"^a"}}}}}],"messages":[{"role":"user","content":"x"}]}"#).unwrap();
    let e = crate::forced::grammar(&bad, &minicpm, &names(&["a"]), &ToolChoice::Required).err().expect("refused");
    assert!(e.contains("cannot be enforced"), "{e}");
    // the Qwen XML formats now have their own grammar for a forced call (`tools/xml_forced.rs`)
    assert!(crate::forced::grammar(&body, &xml_fmt(), &names(&["a"]), &ToolChoice::Required).map(|g| g.is_some()).unwrap_or(false));
}

// ------------------------------------------------------------------ the answer, streamed

const CALL: &str = "<tool_call>\n<function=f>\n<parameter=s>\nhi\n</parameter>\n</function>\n</tool_call>";

/// Feeds `text` one character at a time (the worst cut) and returns everything that would go out as `content` plus the outcome.
fn stream_chars(fmt: &ToolFormat, text: &str) -> (String, Outcome) {
    let mut s = ToolStream::new(fmt, &names(&["f"]));
    let mut live = String::new();
    for c in text.chars() {
        live.push_str(&s.feed(&c.to_string()));
    }
    let d = s.finish(&mut ids());
    live.push_str(&d.tail);
    (live, d.outcome)
}

/// Text before an XML call goes out as content, the call comes out whole in the shape OpenAI clients read (`index`, `id`, `type`,
/// `function.name`, `function.arguments` as a JSON text); a call cut by `max_tokens` is plain text with the error.
#[test]
fn xml_stream_shapes() {
    let (content, o) = stream_chars(&xml_fmt(), &format!("I will check.\n{CALL}"));
    assert_eq!(content, "I will check.");
    assert_eq!((o.error.clone(), o.calls.len()), (None, 1));
    let v = calls_value(&o.calls, true);
    assert_eq!((v[0]["index"].clone(), v[0]["type"].clone(), v[0]["function"]["name"].clone()), (json!(0), json!("function"), json!("f")));
    assert!(v[0]["id"].as_str().unwrap().starts_with("call_"));
    assert_eq!(v[0]["function"]["arguments"], "{\"s\":\"hi\"}");
    // only the call: no content at all
    let (content, o) = stream_chars(&xml_fmt(), CALL);
    assert_eq!((content.as_str(), o.calls.len()), ("", 1));
    // cut inside the call (`max_tokens`): everything comes back once as text, with the error
    let cut = "Go.\n<tool_call>\n<function=f>\n<parameter=s>\nhel";
    let (content, o) = stream_chars(&xml_fmt(), cut);
    assert_eq!(content, cut);
    assert!(o.calls.is_empty() && o.error.is_some(), "{o:?}");
}

const THINK: &str = "Hmm, maybe I write <tool_call> now.\n</think>\n\n";

/// A model that thinks aloud may write an opener inside its reasoning. The call after the reasoning is still read, and the
/// reasoning text (with its opener) is still content. Planted bug 31 makes the first opener (inside the reasoning) the start of the
/// call: the whole answer would come back as text with an error.
#[test]
fn an_opener_inside_the_reasoning_is_not_a_call() {
    let text = format!("{THINK}{CALL}");
    let o = parse_output(&xml_fmt(), &text, &names(&["f"]), &mut ids());
    assert_eq!(o.error, None, "{o:?}");
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].arguments, "{\"s\":\"hi\"}");
    assert_eq!(o.content.as_deref(), Some("Hmm, maybe I write <tool_call> now.\n</think>"));
    // without the reasoning rule the first opener would be the one inside the reasoning
    let naive = text.find("<tool_call>").unwrap();
    assert_eq!(naive, "Hmm, maybe I write ".len());
    assert_eq!(xml::find_open(&text, &names(&["f"])), Some(THINK.len()), "the call after the reasoning");
    // no `</think>`: nothing changes (a model without reasoning, or one still thinking)
    assert_eq!(xml::find_open(CALL, &names(&["f"])), Some(0));
    assert_eq!(xml::find_open("x <tool_call> y", &names(&["f"])), Some(2));
    // a plain answer after the reasoning is plain text, no error
    let o = parse_output(&xml_fmt(), "think <tool_call>?</think>The answer.", &names(&["f"]), &mut ids());
    assert_eq!((o.calls.len(), o.error, o.content.as_deref()), (0, None, Some("think <tool_call>?</think>The answer.")));
}

/// The same text streamed one character at a time: nothing is lost or duplicated, the call is found.
#[test]
fn the_reasoning_opener_stream_assembles() {
    let (content, o) = stream_chars(&xml_fmt(), &format!("{THINK}{CALL}"));
    assert_eq!((o.error.clone(), o.calls.len()), (None, 1), "{o:?}");
    assert_eq!(content, "Hmm, maybe I write <tool_call> now.\n</think>");
    // reasoning, then a plain answer: all of it comes out as content exactly once
    let text = "think <tool_call> more</think>\n\nDone.";
    let (content, o) = stream_chars(&xml_fmt(), text);
    assert_eq!((content.as_str(), o.calls.len(), o.error), (text, 0, None));
}
