//! Tests of the DSML tool calls (DeepSeek-V4.1): the history encoding, the output parser and the stream. The call text is the one of the
//! official `encoding/tests` (MIT).

use serde_json::json;

use super::*;
use crate::tools::{self, ToolFormat, ToolStream};

const RAW: &str = r#"{"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"}},"required":["location"]}}}]}"#;

const CALL: &str = "Let me see.\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

fn parsed(text: &str) -> Outcome {
    let t = tools::parse_tools(RAW).unwrap();
    let schemas: Vec<XmlTool> = t.iter().map(xml::schema_of).collect();
    let mut n = 0;
    parse(text, &["get_weather".to_string()], &schemas, &mut || {
        n += 1;
        format!("call_{n}")
    })
}

fn good_call() -> Result<(), String> {
    let o = parsed(CALL);
    if o.error.is_some() || o.content.as_deref() != Some("Let me see.") || o.calls.len() != 1 {
        return Err(format!("{:?} {:?} {}", o.error, o.content, o.calls.len()));
    }
    let a: serde_json::Value = serde_json::from_str(&o.calls[0].arguments).map_err(|e| e.to_string())?;
    if a != json!({"location": "Beijing", "days": 3}) {
        return Err(format!("arguments {a}"));
    }
    let two = CALL.replace("\n</｜DSML｜ calls>", "\n<｜DSML｜ invoke name=\"get_weather\">\n<｜DSML｜ parameter name=\"location\" string=\"true\">X</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>");
    let o = parsed(&two);
    if o.calls.len() != 2 || o.calls[1].id != "call_2" {
        return Err(format!("two calls: {:?}", o.error));
    }
    Ok(())
}

fn bad_calls_stay_text() -> Result<(), String> {
    let bad = [
        CALL.replace("get_weather\">", "rm\">"),
        CALL.replace("name=\"days\"", "name=\"nights\""),
        CALL.replace("name=\"days\"", "name=\"location\""),
        CALL.replace("<｜DSML｜ parameter name=\"location\" string=\"true\">Beijing</｜DSML｜ parameter>\n", ""),
        CALL.replace("string=\"false\">3", "string=\"false\">three"),
        CALL.replace("string=\"false\">3", "string=\"true\">3"),
        CALL.replace("string=\"false\">3", "string=\"false\">\"3\""),
        CALL.replace("\n</｜DSML｜ calls>", ""),
        format!("{CALL} and more"),
        "<｜DSML｜ calls>\n</｜DSML｜ calls>".to_string(),
    ];
    for text in bad {
        let o = parsed(&text);
        if !o.calls.is_empty() || o.error.is_none() || o.content.as_deref() != Some(text.as_str()) {
            return Err(format!("accepted: {text:?}"));
        }
    }
    let o = parsed("no call here");
    if o.error.is_some() || o.content.as_deref() != Some("no call here") {
        return Err("plain text".into());
    }
    Ok(())
}

/// The text before the block flows, the block never does, whatever the size of the pieces.
fn stream() -> Result<(), String> {
    let fmt = ToolFormat::Dsml { schemas: tools::parse_tools(RAW).unwrap().iter().map(xml::schema_of).collect() };
    for size in [1usize, 3, 1000] {
        let mut s = ToolStream::new(&fmt, &["get_weather".to_string()]);
        let chars: Vec<char> = CALL.chars().collect();
        let live: String = chars.chunks(size).map(|c| s.feed(&c.iter().collect::<String>())).collect();
        if live != "Let me see." {
            return Err(format!("pieces of {size}: {live:?}"));
        }
    }
    Ok(())
}

fn history() -> Result<(), String> {
    let messages = json!([
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "c", "reasoning_content": "why", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\":\"B\",\"opts\":{\"a\":[1,2]}}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "22"}
    ]);
    let t = tools::parse_tools(RAW).unwrap();
    let msgs = render(&messages, &t)?;
    let roles: Vec<&str> = msgs.iter().map(|m| m.role.as_str()).collect();
    if roles != [TOOLS_ROLE, "user", REASONING_ROLE, "assistant", CALLS_ROLE, "tool"] {
        return Err(format!("roles {roles:?}"));
    }
    let calls = decode_history(&msgs[4].content);
    let args: Vec<(&str, bool, &str)> = calls[0].args.iter().map(|(k, s, v)| (k.as_str(), *s, v.as_str())).collect();
    if calls[0].name != "get_weather" || args != [("location", true, "B"), ("opts", false, "{\"a\": [1, 2]}")] {
        return Err(format!("args {args:?}"));
    }
    Ok(())
}

const CHECKS: &[(&str, fn() -> Result<(), String>)] = &[("good_call", good_call), ("bad_calls_stay_text", bad_calls_stay_text), ("stream", stream), ("history", history)];

#[test]
fn dsml_calls_are_written_and_read() {
    for (name, f) in CHECKS {
        if let Err(e) = f() {
            panic!("{name}: {e}");
        }
    }
}

#[test]
fn every_planted_dsml_defect_is_caught() {
    let missed: Vec<u8> = (1..=6u8)
        .filter(|&id| {
            PLANT.with(|p| p.set(id));
            let caught = CHECKS.iter().any(|(_, f)| f().is_err());
            PLANT.with(|p| p.set(0));
            !caught
        })
        .collect();
    assert!(missed.is_empty(), "planted defects not caught: {missed:?}");
}

#[test]
fn a_forced_call_gets_a_grammar_and_auto_works() {
    let fmt = ToolFormat::Dsml { schemas: vec![] };
    let mut body = json!({"messages": [{"role": "user", "content": "hi"}], "tools": serde_json::from_str::<serde_json::Value>(RAW).unwrap()["tools"].clone()});
    let support = tools::ToolSupport::Yes(fmt);
    let p = tools::plan(&body, body.to_string().as_bytes(), &support).unwrap();
    assert!(matches!(p.fmt, ToolFormat::Dsml { ref schemas } if schemas.len() == 1));
    body["tool_choice"] = json!("required");
    let p = tools::plan(&body, body.to_string().as_bytes(), &support).unwrap();
    // A34: a forced call is no longer refused (the grammar is tested in `forced_dsml_tests.rs`)
    assert!(crate::forced::grammar(&body, &p.fmt, &p.offered, &p.choice).unwrap().is_some());
}
