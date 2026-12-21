//! Tests of `forced_dsml.rs` (forced `tool_choice` for the DeepSeek-V4.1 DSML calls). Planted bugs (`BURITI_PLANT_A34_DS41=1..12`, see `plant`; one value per
//! process, run from the compiled test executable) and the test that must FAIL under each:
//! 1 (invoke not closed): `by_hand`, `walks`; 2 (`required` ignored): `by_hand`; 3 (a text may hold its closing tag): `by_hand`; 4 (integer with `string="true"`):
//! `by_hand`; 5 (string with `string="false"`): `by_hand`; 6 (`max_calls` ignored): `call_counts_follow_the_request`; 7 (no newline between calls): `by_hand`;
//! 8 (marker list forgets `｜DSML｜`): `the_trie_lets_a_grammar_write_the_marker`; 9 (block not closed): `by_hand`; 10 (JSON strings may hold `<`): `by_hand`;
//! 11 (string enum member with JSON quotes): `by_hand`; 12 (no parameters written with one newline): `by_hand`.
//! The parser (`dsml::parse`) is the oracle: every text the grammar accepts is read back as the call it describes (`by_hand` and `walks`).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use serde_json::{json, Value};

use super::*;
use crate::grammar::{Constraint, Stack, TokenTrie};
use crate::tools::{parse_output, plan, ToolChoice, ToolFormat, ToolSupport};

fn weather() -> Value {
    json!({ "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" }, "unit": { "type": "string", "enum": ["c", "f"] } }, "required": ["city"] })
}

fn deep() -> Value {
    json!({ "type": "object", "properties": {
        "note": { "type": ["string", "null"] },
        "opts": { "type": "object", "properties": { "fast": { "type": "boolean" }, "n": { "type": "number" } }, "required": ["fast"] },
        "tags": { "type": "array", "items": { "type": "string" } }
    }, "required": ["opts"] })
}

/// Parameters without `type` (enum members of both kinds, a free one) and a boolean.
fn mixed() -> Value {
    json!({ "type": "object", "properties": { "flag": { "type": "boolean" }, "free": {}, "level": { "enum": [1, 2] }, "mode": { "enum": ["a", "b"] } }, "required": ["mode"] })
}

fn tool(name: &str, params: Option<Value>) -> Value {
    let mut f = json!({ "name": name, "description": "d" });
    if let Some(p) = params {
        f["parameters"] = p;
    }
    json!({ "type": "function", "function": f })
}

fn standard_tools() -> Vec<Value> {
    vec![tool("get_weather", Some(weather())), tool("now", None), tool("deep", Some(deep())), tool("mixed", Some(mixed()))]
}

fn fmt() -> ToolFormat {
    ToolFormat::Dsml { schemas: vec![] }
}

fn built_with(tools: Vec<Value>, choice: ToolChoice, extra: Value) -> (crate::tools::Plan, Arc<Grammar>) {
    let mut b = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": tools });
    b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let p = plan(&b, b.to_string().as_bytes(), &ToolSupport::Yes(fmt())).unwrap();
    let offered: Vec<String> = match &choice {
        ToolChoice::Named(n) => vec![n.clone()],
        _ => p.offered.clone(),
    };
    let g = crate::forced::grammar(&b, &p.fmt, &offered, &choice).unwrap().expect("a forced grammar");
    (p, g)
}

fn built(choice: ToolChoice, extra: Value) -> (crate::tools::Plan, Arc<Grammar>) {
    built_with(standard_tools(), choice, extra)
}

fn read(p: &crate::tools::Plan, text: &str) -> crate::tools::Outcome {
    let mut n = 0;
    parse_output(&p.fmt, text, &p.offered, &mut || {
        n += 1;
        format!("call_{n}")
    })
}

fn assert_one(o: &crate::tools::Outcome, name: &str, args: &str) {
    assert!(o.error.is_none() && o.content.is_none(), "{o:?}");
    assert_eq!(o.calls.len(), 1, "{o:?}");
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), (name, args));
}

// the text of the template (`prompt.rs`)
fn st(name: &str, v: &str) -> String {
    format!("<｜DSML｜ parameter name=\"{name}\" string=\"true\">{v}</｜DSML｜ parameter>")
}
fn js(name: &str, v: &str) -> String {
    format!("<｜DSML｜ parameter name=\"{name}\" string=\"false\">{v}</｜DSML｜ parameter>")
}
fn inv(name: &str, params: &[String]) -> String {
    if params.is_empty() {
        return format!("<｜DSML｜ invoke name=\"{name}\">\n\n</｜DSML｜ invoke>");
    }
    format!("<｜DSML｜ invoke name=\"{name}\">\n{}\n</｜DSML｜ invoke>", params.join("\n"))
}
fn blk(invokes: &[String]) -> String {
    format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", invokes.join("\n"))
}

#[test]
fn by_hand() {
    let (p, g) = built(ToolChoice::Required, json!({ "parallel_tool_calls": true }));
    let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s:?}");
    let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s:?}");
    let a = blk(&[inv("get_weather", &[st("city", "Paris")])]);
    ok(&a);
    ok(&format!("\n\n{a}")); // what the template writes after the text of a turn
    ok(&blk(&[inv("get_weather", &[st("city", "Paris"), js("days", "3"), st("unit", "c")])]));
    ok(&blk(&[inv("get_weather", &[st("city", "New\nYork <b> & \"q\""), js("days", "-12")])]));
    ok(&blk(&[inv("get_weather", &[st("city", "")])]));
    ok(&blk(&[inv("now", &[])]));
    ok(&blk(&[inv("get_weather", &[st("city", "a")]), inv("now", &[])]));
    ok(&blk(&[inv("deep", &[st("note", "hi"), js("opts", "{\"fast\":true,\"n\":2.5}"), js("tags", "[\"a\",\"b\"]")])]));
    ok(&blk(&[inv("deep", &[js("note", "null"), js("opts", "{\"fast\": false}"), js("tags", "[]")])]));
    ok(&blk(&[inv("deep", &[js("opts", "{\"fast\":true}")])]));
    // no `type`: an enum of strings is text, of numbers JSON; a parameter with nothing is free text
    ok(&blk(&[inv("mixed", &[st("free", "any <text>"), js("level", "2"), st("mode", "b")])]));
    ok(&blk(&[inv("mixed", &[js("flag", "true"), st("mode", "a")])]));
    // no
    no("It is sunny.");
    no("");
    no(&format!("Sure. {a}"));
    no(&format!("{a} done"));
    no(&a.replace("\n</｜DSML｜ calls>", "")); // the block is closed
    no(&a.replace("\n</｜DSML｜ invoke>", "")); // so is the invoke
    no(&blk(&[inv("get_weather", &[])])); // required argument missing
    no(&blk(&[inv("get_weather", &[js("city", "\"Paris\"")])])); // a string is text
    no(&blk(&[inv("get_weather", &[st("city", "x"), st("days", "3")])])); // an integer is JSON
    no(&blk(&[inv("get_weather", &[st("city", "x"), js("days", "1.5")])]));
    no(&blk(&[inv("get_weather", &[st("city", "x"), js("days", "\"3\"")])]));
    no(&blk(&[inv("get_weather", &[st("city", "x"), st("unit", "k")])]));
    no(&blk(&[inv("get_weather", &[st("city", "x"), st("extra", "1")])]));
    no(&blk(&[inv("get_weather", &[st("city", "x"), st("city", "y")])])); // repeated
    no(&blk(&[inv("get_weather", &[js("days", "3"), st("city", "x")])])); // order of `properties`
    no(&blk(&[inv("delete_all", &[])]));
    no(&blk(&[inv("now", &[st("a", "1")])])); // a function without parameters takes none
    no(&blk(&[inv("get_weather", &[st("city", "a</｜DSML｜ parameter>b")])])); // a text never holds its closing tag
    no(&blk(&[inv("deep", &[js("opts", "{\"fast\":true}"), js("tags", "[\"a<b\"]")])])); // `<` raw inside a JSON string
    no(&blk(&[inv("deep", &[js("opts", "{\"n\":1}")])])); // the nested required member
    no(&blk(&[inv("mixed", &[st("mode", "\"a\"")])])); // an enum text as written, no quotes
    no(&blk(&[inv("mixed", &[st("mode", "c")])]));
    no(&blk(&[inv("mixed", &[js("level", "3"), st("mode", "a")])]));
    no(&a.replace("string=\"true\"", "string=\"false\""));
    no(&a.replace("<｜DSML｜ calls>", "<｜DSML｜ call>"));

    // what the grammar accepts the parser reads back
    assert_one(&read(&p, &a), "get_weather", "{\"city\":\"Paris\"}");
    assert_one(&read(&p, &format!("\n\n{a}")), "get_weather", "{\"city\":\"Paris\"}");
    assert_one(&read(&p, &blk(&[inv("get_weather", &[st("city", "Paris"), js("days", "3"), st("unit", "c")])])), "get_weather", "{\"city\":\"Paris\",\"days\":3,\"unit\":\"c\"}");
    assert_one(&read(&p, &blk(&[inv("get_weather", &[st("city", "New\nYork <b>")])])), "get_weather", "{\"city\":\"New\\nYork <b>\"}");
    assert_one(&read(&p, &blk(&[inv("now", &[])])), "now", "{}");
    assert_one(&read(&p, &blk(&[inv("deep", &[st("note", "hi"), js("opts", "{\"fast\":true,\"n\":2.5}"), js("tags", "[\"a\",\"b\"]")])])), "deep", "{\"note\":\"hi\",\"opts\":{\"fast\":true,\"n\":2.5},\"tags\":[\"a\",\"b\"]}");
    assert_one(&read(&p, &blk(&[inv("deep", &[js("note", "null"), js("opts", "{\"fast\":false}")])])), "deep", "{\"note\":null,\"opts\":{\"fast\":false}}");
    assert_one(&read(&p, &blk(&[inv("mixed", &[st("free", "x"), js("level", "2"), st("mode", "b")])])), "mixed", "{\"free\":\"x\",\"level\":2,\"mode\":\"b\"}");
    let two = blk(&[inv("get_weather", &[st("city", "a")]), inv("now", &[])]);
    let o = read(&p, &two);
    assert!(o.error.is_none(), "{o:?}");
    assert_eq!(o.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "now"]);
}

#[test]
fn call_counts_follow_the_request() {
    let a = blk(&[inv("now", &[])]);
    let many = |n: usize| blk(&vec![inv("now", &[]); n]);
    // a named function, or nothing said: exactly one call
    let (_, named) = built(ToolChoice::Named("now".into()), json!({ "parallel_tool_calls": true }));
    assert!(named.matches(a.as_bytes()) && !named.matches(many(2).as_bytes()));
    let (_, silent) = built(ToolChoice::Required, json!({}));
    assert!(silent.matches(a.as_bytes()) && !silent.matches(many(2).as_bytes()));
    let (_, off) = built(ToolChoice::Required, json!({ "parallel_tool_calls": false }));
    assert!(off.matches(a.as_bytes()) && !off.matches(many(2).as_bytes()));
    // asked for several: up to the cap
    let (_, on) = built(ToolChoice::Required, json!({ "parallel_tool_calls": true }));
    assert!(on.matches(many(2).as_bytes()) && on.matches(many(crate::forced::MAX_CALLS).as_bytes()) && !on.matches(many(crate::forced::MAX_CALLS + 1).as_bytes()));
    // a named function is the only one that can be called
    assert!(!named.matches(blk(&[inv("get_weather", &[st("city", "x")])]).as_bytes()));
    assert!(crate::forced::grammar(&json!({ "parallel_tool_calls": "no" }), &fmt(), &[], &ToolChoice::Required).is_err());
}

#[test]
fn refuses_what_it_cannot_enforce() {
    let call = |name: &str, schema: Value| grammar_for_calls(&[(name, &schema)], 1);
    let refused = |name: &str, schema: Value, word: &str| {
        let e = call(name, schema).err().unwrap_or_else(|| panic!("accepted a schema that must be refused ({word})"));
        assert!(e.contains(word), "{e}");
    };
    assert!(grammar_for_calls(&[], 1).is_err());
    refused("bad name", json!(null), "name");
    refused("f", json!({ "type": "object", "properties": { "x": { "anyOf": [{ "type": "string" }] } } }), "anyOf");
    refused("f", json!({ "type": "object", "properties": { "x": { "$ref": "#/x" } } }), "$ref");
    refused("f", json!({ "type": "object", "properties": { "x": { "type": ["string", "array"] } } }), "mixes");
    refused("f", json!({ "type": "object", "properties": { "x": { "type": "string", "enum": ["a</｜DSML｜ parameter>"] } } }), "closing tag");
    refused("f", json!({ "type": "object", "properties": { "x": { "enum": [[1]] } } }), "array or object");
    refused("f", json!({ "type": "object", "properties": { "x": { "type": "string", "enum": [1] } } }), "not allowed");
    refused("f", json!({ "type": "object", "properties": { "x": { "type": "integer", "enum": ["a"] } } }), "not string");
    refused("f", json!({ "type": "object", "properties": { "x": { "enum": [] } } }), "empty");
    refused("f", json!({ "type": "object", "properties": { "a b": { "type": "string" } } }), "parameter name");
    refused("f", json!({ "type": "object", "properties": { "x": { "type": "string" } }, "required": ["y"] }), "required property");
    refused("f", json!({ "type": "array" }), "type");
    refused("f", json!({ "type": "object", "additionalProperties": { "type": "string" } }), "additionalProperties");
    // what is accepted: an object without properties and no schema at all take no parameter
    assert!(call("f", json!({ "type": "object" })).is_ok() && call("f", Value::Null).is_ok());
}

// ------------------------------------------------------------------ the marker and the trie

#[test]
fn the_trie_lets_a_grammar_write_the_marker() {
    assert!(is_marker("｜DSML｜".as_bytes()) && markers().contains(&"｜DSML｜"));
    assert!(crate::tools::forced_more::is_marker("｜DSML｜".as_bytes()), "the engine asks forced_more::is_marker, which must know this one too");
    for no in ["", "DSML", "<｜DSML｜", "｜DSML｜ calls", "<think>", "</think>"] {
        assert!(!is_marker(no.as_bytes()), "{no}");
    }
    // a toy vocabulary: ids 0..=255 are the single bytes, then the `｜DSML｜` token and a stop token
    let marker = "｜DSML｜".as_bytes().to_vec();
    let trie = Arc::new(TokenTrie::build(258, |id| if id < 256 { Some(vec![id as u8]) } else if id == 256 { Some(marker.clone()).filter(|b| is_marker(b)) } else { None }));
    let (_, g) = built(ToolChoice::Named("now".into()), json!({}));
    let mut c = Constraint::new(g, trie, vec![257]).unwrap();
    let mask = |c: &mut Constraint| {
        let mut logits = vec![0.0f32; 258];
        assert!(c.mask(&mut logits));
        logits
    };
    let l = mask(&mut c);
    assert!(l[b'<' as usize].is_finite() && l[b'\n' as usize].is_finite(), "the call opens with `<` (or the two newlines of the template)");
    assert!(l[256] == f32::NEG_INFINITY && l[257] == f32::NEG_INFINITY && l[b'x' as usize] == f32::NEG_INFINITY);
    assert!(c.accept(b"<"));
    let l = mask(&mut c);
    assert!(l[256].is_finite(), "the marker token follows `<`");
    assert!(l[0xEF].is_finite(), "the same marker spelled with bytes stays possible");
    assert!(l[b'a' as usize] == f32::NEG_INFINITY);
    assert!(c.accept("｜DSML｜ calls>\n<｜DSML｜ invoke name=\"now\">\n\n</｜DSML｜ invoke>\n</｜DSML｜ calls>".as_bytes()));
    assert!(c.is_complete());
    let l = mask(&mut c);
    assert!(l[257].is_finite(), "the grammar is complete: only the stop token ends the answer");
    assert!(l[b'<' as usize] == f32::NEG_INFINITY && l[256] == f32::NEG_INFINITY && l[b'\n' as usize] == f32::NEG_INFINITY);
}

// ------------------------------------------------------------------ the shortest calls

/// The shortest text that completes the grammar from the start (every byte but NUL).
fn shortest(g: &Grammar) -> String {
    let start = g.start();
    let mut seen: HashSet<Vec<Stack>> = HashSet::new();
    seen.insert(start.clone());
    let mut queue: VecDeque<(Vec<Stack>, Vec<u8>)> = VecDeque::new();
    queue.push_back((start, Vec::new()));
    while let Some((s, path)) = queue.pop_front() {
        let allowed = g.allowed(&s);
        for b in 1..=255u8 {
            if !allowed.contains(b) {
                continue;
            }
            let n = g.step(&s, b);
            if n.is_empty() || seen.contains(&n) {
                continue;
            }
            let mut np = path.clone();
            np.push(b);
            if Grammar::is_complete(&n) {
                return String::from_utf8(np).expect("UTF-8: the literals are UTF-8 and the shortest text holds no free byte");
            }
            seen.insert(n.clone());
            queue.push_back((n, np));
        }
        assert!(seen.len() < 300_000, "the search for a completion grew too large");
    }
    panic!("the grammar accepts nothing");
}

#[test]
fn walks() {
    // the shortest call of each function (required parameters only) is read back by the parser as a call of that function with those parameters
    for (name, args) in [("get_weather", "{\"city\":\"\"}"), ("now", "{}"), ("deep", "{\"opts\":{\"fast\":true}}"), ("mixed", "{\"mode\":\"a\"}")] {
        let (p, g) = built(ToolChoice::Named(name.into()), json!({}));
        let text = shortest(&g);
        assert!(g.matches(text.as_bytes()), "{name}: {text:?}");
        assert_one(&read(&p, &text), name, args);
        assert!(text.starts_with("<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"") && text.ends_with("\n</｜DSML｜ invoke>\n</｜DSML｜ calls>"), "{text:?}");
    }
}

#[test]
fn the_description_says_a_forced_call_is_enforced() {
    let d = ToolSupport::Yes(fmt()).describe();
    assert_eq!(d["forced_choice"], true);
    assert!(!d["note"].as_str().unwrap().contains("refused: it cannot be enforced"), "{d}");
}
