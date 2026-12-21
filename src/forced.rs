//! `tool_choice` "required" or a named function, ENFORCED (D103): the answer is constrained by a byte grammar (D82) that
//! only accepts a call in the model's own format (D79) whose arguments match the function's JSON Schema. Own engine only.
//!
//! A schema the grammar cannot enforce is refused with an error: nothing is silently relaxed beyond what D82 already
//! states (object members come out in a fixed order and no member outside `properties` is produced).

use std::sync::Arc;

use serde_json::Value;

use crate::{
    grammar::Grammar,
    jsonschema::{grammar_for_calls, CallShape},
    tools::{ToolChoice, ToolFormat},
};

/// The most calls in one answer when the client asks for several. A forced answer is ONE call unless the request says
/// `parallel_tool_calls: true`: allowed to repeat, a small model (Qwen3 0.6B, real run) kept writing calls until
/// `max_tokens` cut the last one, which made the whole answer invalid.
pub(crate) const MAX_CALLS: usize = 8;

/// `None` when the choice does not force a call. `body` is the chat request, `offered` the names `tools::plan` kept.
pub fn grammar(body: &Value, fmt: &ToolFormat, offered: &[String], choice: &ToolChoice) -> Result<Option<Arc<Grammar>>, String> {
    if !matches!(choice, ToolChoice::Required | ToolChoice::Named(_)) {
        return Ok(None);
    }
    let parallel = match body.get("parallel_tool_calls") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`parallel_tool_calls` must be true or false.".into()),
    };
    let null = Value::Null;
    let tools = body.get("tools").and_then(Value::as_array).map(Vec::as_slice).unwrap_or(&[]);
    let mut calls: Vec<(&str, &Value)> = Vec::new();
    for name in offered {
        let schema = tools
            .iter()
            .filter_map(|t| t.get("function"))
            .find(|f| f.get("name").and_then(Value::as_str) == Some(name))
            .and_then(|f| f.get("parameters"))
            .unwrap_or(&null);
        calls.push((name.as_str(), schema));
    }
    let shape = match fmt {
        // the XML call has no JSON arguments object: its own grammar (`tools/xml_forced.rs`), with the same refusals
        ToolFormat::QwenXml { .. } | ToolFormat::Qwen4Xml { .. } | ToolFormat::XmlChat { .. } => {
            let max_calls = if parallel && *choice == ToolChoice::Required { MAX_CALLS } else { 1 };
            let g = crate::tools::xml_forced::grammar_for_calls(&calls, max_calls).map_err(|e| format!("`tool_choice` cannot be enforced: {e}"))?;
            if g.start().is_empty() {
                return Err("`tool_choice` cannot be enforced: the grammar accepts no text.".into());
            }
            return Ok(Some(Arc::new(g)));
        }
        // A24: Harmony (gpt-oss), Gemma 4, MiniCPM5 and Laguna: the control tokens are literals the trie lets a grammar write (`tools/forced_rest.rs`)
        ToolFormat::MiniCpm { .. } | ToolFormat::GlmXml { .. } | ToolFormat::Gemma4 { .. } | ToolFormat::Harmony { .. } => {
            use crate::tools::forced_rest::{grammar_for_calls as rest, Fmt};
            let kind = match fmt {
                ToolFormat::MiniCpm { .. } => Fmt::MiniCpm,
                ToolFormat::GlmXml { .. } => Fmt::Laguna,
                ToolFormat::Gemma4 { .. } => Fmt::Gemma4,
                _ => Fmt::Harmony,
            };
            let max_calls = if parallel && *choice == ToolChoice::Required && kind != Fmt::Harmony { MAX_CALLS } else { 1 };
            let g = rest(kind, &calls, max_calls).map_err(|e| format!("`tool_choice` cannot be enforced: {e}"))?;
            if g.start().is_empty() {
                return Err("`tool_choice` cannot be enforced: the grammar accepts no text.".into());
            }
            return Ok(Some(Arc::new(g)));
        }
        // LFM2 writes its calls as a Python list between `<|tool_call_start|>` and `<|tool_call_end|>`: no grammar yet, refuse, never silently relax
        ToolFormat::LfmPy { .. } => return Err("`tool_choice` \"required\" or a named function cannot be enforced for the Python-list call format of LFM2 yet; use \"auto\".".into()),
        // A34: the DSML calls of DeepSeek-V4.1 (`tools/forced_dsml.rs`); the `｜DSML｜` token is a literal the trie lets a grammar write
        ToolFormat::Dsml { .. } => {
            let max_calls = if parallel && *choice == ToolChoice::Required { MAX_CALLS } else { 1 };
            let g = crate::tools::forced_dsml::grammar_for_calls(&calls, max_calls).map_err(|e| format!("`tool_choice` cannot be enforced: {e}"))?;
            if g.start().is_empty() {
                return Err("`tool_choice` cannot be enforced: the grammar accepts no text.".into());
            }
            return Ok(Some(Arc::new(g)));
        }
        // A19: the call is written with special tokens (`[TOOL_CALLS]`, `<|tool_call|>`, the DeepSeek tool markers, `<|function_call|>`) that the trie lets a grammar
        // produce (`tools/forced_more.rs`); the layouts are not expressible with `CallShape`, so each has its own grammar
        ToolFormat::DeepSeek { .. } | ToolFormat::GigaChat { .. } | ToolFormat::Mistral { .. } | ToolFormat::Json3 { kind: crate::tools::fam3::Kind::Granite3, .. } => {
            use crate::tools::forced_more::{grammar_for_calls as more, Layout};
            let layout = match fmt {
                ToolFormat::DeepSeek { .. } => Layout::DeepSeek,
                ToolFormat::GigaChat { .. } => Layout::GigaChat,
                ToolFormat::Mistral { kind: crate::tools::mistral::Kind::Json } => Layout::MistralJson,
                ToolFormat::Mistral { .. } => Layout::MistralArgs,
                _ => Layout::Granite3,
            };
            let max_calls = if parallel && *choice == ToolChoice::Required && layout != Layout::GigaChat { MAX_CALLS } else { 1 };
            let g = more(layout, &calls, max_calls).map_err(|e| format!("`tool_choice` cannot be enforced: {e}"))?;
            if g.start().is_empty() {
                return Err("`tool_choice` cannot be enforced: the grammar accepts no text.".into());
            }
            return Ok(Some(Arc::new(g)));
        }
        ToolFormat::Json3 { kind, .. } => crate::tools::fam3::call_shape(*kind, parallel && *choice == ToolChoice::Required, MAX_CALLS)?,
        ToolFormat::Hermes { .. } => CallShape {
            before: "<tool_call>\n{\"name\": ",
            middle: ", \"arguments\": ",
            after: "}\n</tool_call>",
            separator: "\n",
            // a named function is called once; the Llama template only takes one call, Hermes takes several
            max_calls: if parallel && *choice == ToolChoice::Required { MAX_CALLS } else { 1 },
        },
        ToolFormat::Llama3 => CallShape { before: "{\"name\": ", middle: ", \"parameters\": ", after: "}", separator: "", max_calls: 1 },
    };
    let g = grammar_for_calls(&calls, &shape).map_err(|e| format!("`tool_choice` cannot be enforced: {e}"))?;
    if g.start().is_empty() {
        return Err("`tool_choice` cannot be enforced: the grammar accepts no text.".into());
    }
    Ok(Some(Arc::new(g)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::{parse_output, plan, ToolSupport};
    use serde_json::json;

    fn hermes() -> ToolFormat {
        ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None }
    }

    fn body() -> Value {
        json!({ "messages": [{ "role": "user", "content": "x" }], "tools": [
            { "type": "function", "function": { "name": "get_weather", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "unit": { "enum": ["c", "f"] } }, "required": ["city"] } } },
            { "type": "function", "function": { "name": "now" } },
        ] })
    }

    fn g(fmt: &ToolFormat, choice: ToolChoice, extra: Value) -> Grammar {
        let mut b = body();
        b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let offered: Vec<String> = match &choice {
            ToolChoice::Named(n) => vec![n.clone()],
            _ => vec!["get_weather".into(), "now".into()],
        };
        Arc::try_unwrap(grammar(&b, fmt, &offered, &choice).unwrap().unwrap()).ok().unwrap()
    }

    fn call(name: &str, args: &str) -> String {
        format!("<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {args}}}\n</tool_call>")
    }

    #[test]
    fn auto_and_none_are_not_constrained() {
        for c in [ToolChoice::Auto, ToolChoice::None] {
            assert!(grammar(&body(), &hermes(), &["now".into()], &c).unwrap().is_none());
        }
    }

    #[test]
    fn required_accepts_only_calls_with_valid_arguments() {
        let g = g(&hermes(), ToolChoice::Required, json!({ "parallel_tool_calls": true }));
        let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s}");
        let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s}");
        let a = call("get_weather", "{\"city\":\"Paris\"}");
        ok(&a);
        ok(&call("get_weather", "{\"city\": \"Paris\", \"unit\": \"c\"}"));
        ok(&call("now", "{}"));
        ok(&format!("{a}\n{}", call("now", "{}")));
        no("It is sunny.");
        no("");
        no(&format!("Sure. {a}"));
        no(&format!("{a} done"));
        no(&call("get_weather", "{}")); // required argument missing
        no(&call("get_weather", "{\"city\":3}"));
        no(&call("get_weather", "{\"city\":\"x\",\"unit\":\"k\"}"));
        no(&call("get_weather", "{\"city\":\"x\",\"extra\":1}"));
        no(&call("delete_all", "{}"));
        no(&call("now", "{\"a\":1}")); // a function without parameters takes none
        // what the grammar accepts is what the parser reads back
        let out = parse_output(&hermes(), &format!("{a}\n{}", call("now", "{}")), &["get_weather".into(), "now".into()], &mut || "id".into());
        assert_eq!(out.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "now"]);
        assert!(out.error.is_none() && out.content.is_none());
    }

    #[test]
    fn named_and_non_parallel_give_exactly_one_call() {
        let a = call("get_weather", "{\"city\":\"x\"}");
        let two = format!("{a}\n{a}");
        let named = g(&hermes(), ToolChoice::Named("get_weather".into()), json!({}));
        assert!(named.matches(a.as_bytes()) && !named.matches(two.as_bytes()) && !named.matches(call("now", "{}").as_bytes()));
        let one = g(&hermes(), ToolChoice::Required, json!({ "parallel_tool_calls": false }));
        assert!(one.matches(a.as_bytes()) && !one.matches(two.as_bytes()));
        // without saying anything: one call
        let silent = g(&hermes(), ToolChoice::Required, json!({}));
        assert!(silent.matches(a.as_bytes()) && !silent.matches(two.as_bytes()));
        // asked for several: up to the cap
        let many = g(&hermes(), ToolChoice::Required, json!({ "parallel_tool_calls": true }));
        assert!(many.matches(vec![a.clone(); MAX_CALLS].join("\n").as_bytes()));
        assert!(!many.matches(vec![a.clone(); MAX_CALLS + 1].join("\n").as_bytes()));
        assert!(grammar(&json!({ "parallel_tool_calls": "no" }), &hermes(), &[], &ToolChoice::Required).is_err());
    }

    #[test]
    fn llama3_format() {
        let g = g(&ToolFormat::Llama3, ToolChoice::Required, json!({}));
        assert!(g.matches(b"{\"name\": \"get_weather\", \"parameters\": {\"city\":\"x\"}}"));
        assert!(g.matches(b"{\"name\": \"now\", \"parameters\": {}}"));
        for no in ["{\"name\": \"get_weather\", \"parameters\": {}}", "{\"name\": \"x\", \"parameters\": {}}", "hello", "{\"name\": \"now\", \"parameters\": {}}{\"name\": \"now\", \"parameters\": {}}"] {
            assert!(!g.matches(no.as_bytes()), "{no}");
        }
        let out = parse_output(&ToolFormat::Llama3, "{\"name\": \"now\", \"parameters\": {}}", &["now".into()], &mut || "id".into());
        assert_eq!(out.calls.len(), 1);
    }

    #[test]
    fn unsupported_schemas_are_refused_with_the_function_name() {
        let run = |params: Value| {
            let b = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": [{ "type": "function", "function": { "name": "f", "parameters": params } }] });
            let p = plan(&b, b.to_string().as_bytes(), &ToolSupport::Yes(hermes())).unwrap();
            let mut with = b.clone();
            with["tool_choice"] = json!("required");
            grammar(&with, &p.fmt, &p.offered, &ToolChoice::Required).map(|g| g.is_some())
        };
        for bad in [
            json!({ "type": "object", "properties": { "a": { "type": "string", "pattern": "^x" } } }),
            json!({ "type": "object", "properties": { "a": { "type": "integer", "minimum": 1 } } }),
            json!({ "type": "object", "allOf": [] }),
            json!({ "type": "object", "minProperties": 1 }),
            json!({ "type": "string" }),
            json!({ "anyOf": [{ "type": "object" }, { "type": "string" }] }),
            json!({ "type": "object", "properties": { "a": { "$ref": "http://x/y" } } }),
            json!({ "type": "object", "additionalProperties": { "type": "string" } }),
        ] {
            let e = run(bad.clone()).unwrap_err();
            assert!(e.contains("cannot be enforced") && e.contains("`f`"), "{bad}: {e}");
        }
        for good in [json!({}), json!({ "type": "object" }), json!({ "type": "object", "properties": {} }), json!({ "properties": { "a": { "$ref": "#/$defs/n" } }, "$defs": { "n": { "type": "integer" } } })] {
            assert_eq!(run(good.clone()), Ok(true), "{good}");
        }
    }
}
