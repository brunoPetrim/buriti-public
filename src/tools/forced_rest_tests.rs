//! Tests of `forced_rest.rs` (forced `tool_choice` for Harmony, Gemma 4, MiniCPM5 and Laguna). Planted bugs (`BURITI_PLANT_A24_FORCEREST=1..15`, see `plant`;
//! one value per process, run from the compiled test executable) and the test that must FAIL under each:
//! 1 (free text may hold its terminator): `free_text_excludes_exactly_the_terminator`, `laguna_by_hand`; 2 (Harmony header without `<|constrain|>json`):
//! `harmony_by_hand`; 3 (Harmony writes the first name): `harmony_by_hand`; 4 (Gemma 4 ignores `required`): `gemma4_by_hand`; 5 (Gemma 4 enum without
//! quote marks): `gemma4_by_hand`; 6 (Gemma 4 integer accepts a fraction): `gemma4_by_hand`; 7 (XML-like formats ignore `required`): `minicpm_by_hand`,
//! `laguna_by_hand`; 8 (Laguna without `</tool_call>`): `laguna_by_hand`; 9 (MiniCPM CDATA may hold `]]>`): `minicpm_by_hand`; 10 (MiniCPM without
//! `</function>`): `minicpm_by_hand`; 11 (Gemma 4 ignores `nullable`): `gemma4_by_hand`; 12 (JSON strings may hold `<`): `minicpm_by_hand`, `laguna_by_hand`;
//! 13 (marker list forgets `<|constrain|>`): `the_trie_lets_a_grammar_write_the_control_tokens`; 14 (`max_calls` ignored): `call_counts_follow_the_request`;
//! 15 (Gemma 4 members in byte order): `gemma4_by_hand`.
//! The round trip with each parser (the oracle) is in the by-hand tests (a call the grammar accepts is read back) and in
//! `walks_are_read_back_by_the_parsers` (every complete state of the grammars of small schemas, plus random walks).

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use serde_json::{json, Value};

use super::*;
use crate::grammar::{Constraint, Stack, TokenTrie};
use crate::tools::{parse_output, plan, ToolChoice, ToolFormat, ToolSupport};

const ALL: [Fmt; 4] = [Fmt::Harmony, Fmt::Gemma4, Fmt::MiniCpm, Fmt::Laguna];

fn fmt_of(f: Fmt) -> ToolFormat {
    match f {
        Fmt::Harmony => ToolFormat::Harmony { schemas: vec![] },
        Fmt::Gemma4 => ToolFormat::Gemma4 { schemas: vec![] },
        Fmt::MiniCpm => ToolFormat::MiniCpm { schemas: vec![] },
        Fmt::Laguna => ToolFormat::GlmXml { schemas: vec![] },
    }
}

fn weather() -> Value {
    json!({ "type": "object", "properties": { "city": { "type": "string" }, "days": { "type": "integer" }, "unit": { "type": "string", "enum": ["c", "f"] } }, "required": ["city"] })
}

fn deep() -> Value {
    json!({ "type": "object", "properties": {
        "maybe": { "type": "string", "nullable": true },
        "note": { "type": ["string", "null"] },
        "opts": { "type": "object", "properties": { "fast": { "type": "boolean" }, "n": { "type": "number" } }, "required": ["fast"] },
        "tags": { "type": "array", "items": { "type": "string" } }
    }, "required": ["opts"] })
}

fn tool(name: &str, params: Option<Value>) -> Value {
    let mut f = json!({ "name": name, "description": "d" });
    if let Some(p) = params {
        f["parameters"] = p;
    }
    json!({ "type": "function", "function": f })
}

fn body_with(tools: Vec<Value>, extra: Value) -> Value {
    let mut b = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": tools });
    b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    b
}

fn standard_tools() -> Vec<Value> {
    vec![
        tool("get_weather", Some(weather())),
        tool("now", None),
        tool("mixed", Some(json!({ "type": "object", "properties": { "Zeta": { "type": "string" }, "alpha": { "type": "integer" } }, "required": ["Zeta"] }))),
        tool("deep", Some(deep())),
    ]
}

/// The plan of the request and the grammar `forced::grammar` builds for it.
fn built_with(f: Fmt, tools: Vec<Value>, choice: ToolChoice, extra: Value) -> (crate::tools::Plan, Arc<Grammar>) {
    let b = body_with(tools, extra);
    let p = plan(&b, b.to_string().as_bytes(), &ToolSupport::Yes(fmt_of(f))).unwrap();
    let offered: Vec<String> = match &choice {
        ToolChoice::Named(n) => vec![n.clone()],
        _ => p.offered.clone(),
    };
    let g = crate::forced::grammar(&b, &p.fmt, &offered, &choice).unwrap().expect("a forced grammar");
    (p, g)
}

fn built(f: Fmt, choice: ToolChoice, extra: Value) -> (crate::tools::Plan, Arc<Grammar>) {
    built_with(f, standard_tools(), choice, extra)
}

/// What the engine hands the parser for a Harmony answer: the splitter turns the channel header and the body of the call into the marker
/// (`<|call|>`, the closing token, is a stop id and never part of the text).
fn harmony_text(text: &str) -> String {
    let t = text.strip_prefix(H_CHANNEL).expect("the answer starts with the channel token");
    let (header, body) = t.split_once(H_MESSAGE).expect("the message token");
    crate::tools::harmony::call_marker(header.trim(), body).expect("a recipient")
}

fn read(f: Fmt, p: &crate::tools::Plan, text: &str) -> crate::tools::Outcome {
    let text = if f == Fmt::Harmony { harmony_text(text) } else { text.to_string() };
    let mut n = 0;
    parse_output(&p.fmt, &text, &p.offered, &mut || {
        n += 1;
        format!("call_{n}")
    })
}

fn assert_one(o: &crate::tools::Outcome, name: &str, args: &str) {
    assert!(o.error.is_none() && o.content.is_none(), "{o:?}");
    assert_eq!(o.calls.len(), 1, "{o:?}");
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), (name, args));
}

// ------------------------------------------------------------------ the free text automaton

#[test]
fn free_text_excludes_exactly_the_terminator() {
    // every string over a small alphabet up to length 7: accepted exactly when it does not contain the terminator (the overlapping prefixes of `]]>` and
    // `<|"|>` are what a naive automaton gets wrong)
    for (term, alphabet) in [(&b"]]>"[..], &b"]>a"[..]), (&b"<|\"|>"[..], &b"<|\">a"[..]), (&b"</arg_value>"[..], &b"</a>"[..])] {
        let mut b = Builder::new();
        let t = free_text_until(&mut b, term);
        let g = b.build(t).unwrap();
        let mut level: Vec<Vec<u8>> = vec![Vec::new()];
        for _ in 0..8 {
            for s in &level {
                let has = s.windows(term.len()).any(|w| w == term);
                assert_eq!(g.matches(s), !has, "{:?} against {:?}", String::from_utf8_lossy(s), String::from_utf8_lossy(term));
            }
            level = level.iter().flat_map(|s| alphabet.iter().map(move |c| [s.as_slice(), &[*c]].concat())).collect();
            if level.len() > 20_000 {
                level.truncate(20_000);
            }
        }
        // NUL never; the terminator in the middle of a longer text is refused too
        assert!(!g.matches(b"a\0b"));
        let mut long = b"xx".to_vec();
        long.extend_from_slice(term);
        long.extend_from_slice(b"yy");
        assert!(!g.matches(&long));
    }
}

// ------------------------------------------------------------------ Harmony

fn h_call(name: &str, args: &str) -> String {
    format!("{H_CHANNEL}commentary to=functions.{name} {H_CONSTRAIN}json{H_MESSAGE}{args}")
}

#[test]
fn harmony_by_hand() {
    let (p, g) = built(Fmt::Harmony, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
    let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s:?}");
    let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s:?}");
    let a = h_call("get_weather", "{\"city\":\"Paris\"}");
    ok(&a);
    ok(&h_call("get_weather", "{\"city\": \"Paris\", \"days\": 3, \"unit\": \"c\"}"));
    ok(&h_call("now", "{}"));
    ok(&h_call("mixed", "{\"Zeta\":\"x\"}"));
    ok(&h_call("deep", "{\"opts\":{\"fast\":true},\"tags\":[\"a\"]}"));
    no("It is sunny.");
    no("");
    no(&format!("Sure. {a}"));
    no(&format!("{a} done"));
    no(&format!("{a}{a}")); // ONE call: `<|call|>` ends the generation
    no(&format!("{a}<|call|>")); // the stop token is not text of the grammar: the engine ends the answer when the grammar is complete
    no(&h_call("get_weather", "{}")); // required argument missing
    no(&h_call("get_weather", "{\"city\":3}"));
    no(&h_call("get_weather", "{\"city\":\"x\",\"unit\":\"k\"}"));
    no(&h_call("get_weather", "{\"city\":\"x\",\"extra\":1}"));
    no(&h_call("delete_all", "{}"));
    no(&h_call("now", "{\"a\":1}")); // a function without parameters takes none
    no(&a.replace(&format!("{H_CONSTRAIN}json"), "")); // the header of the template: `<|constrain|>json`
    no(&a.replace("commentary", "analysis"));
    no(&a.replace("functions.", ""));
    // what the grammar accepts the parser reads back, with the arguments compact
    assert_one(&read(Fmt::Harmony, &p, &a), "get_weather", "{\"city\":\"Paris\"}");
    assert_one(&read(Fmt::Harmony, &p, &h_call("get_weather", "{\"city\": \"Paris\", \"days\": 3, \"unit\": \"c\"}")), "get_weather", "{\"city\":\"Paris\",\"days\":3,\"unit\":\"c\"}");
    assert_one(&read(Fmt::Harmony, &p, &h_call("now", "{}")), "now", "{}");
    // a named function
    let (_, named) = built(Fmt::Harmony, ToolChoice::Named("now".into()), json!({}));
    assert!(named.matches(h_call("now", "{}").as_bytes()) && !named.matches(a.as_bytes()));
}

#[test]
fn harmony_function_without_declared_properties_takes_no_member() {
    // the prompt shows `() => any` for it and `harmony::parse` refuses any member: the grammar writes `{}` only (an open object would be refused by the parser)
    let (p, g) = built_with(Fmt::Harmony, vec![tool("bare", Some(json!({ "type": "object" })))], ToolChoice::Required, json!({}));
    assert!(g.matches(h_call("bare", "{}").as_bytes()) && !g.matches(h_call("bare", "{\"a\":1}").as_bytes()));
    assert_one(&read(Fmt::Harmony, &p, &h_call("bare", "{}")), "bare", "{}");
}

// ------------------------------------------------------------------ Gemma 4

fn gq(s: &str) -> String {
    format!("{G_QUOTE}{s}{G_QUOTE}")
}

fn g_call(name: &str, args: &str) -> String {
    format!("{G_OPEN}call:{name}{{{args}}}{G_CLOSE}")
}

#[test]
fn gemma4_by_hand() {
    let (p, g) = built(Fmt::Gemma4, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
    let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s:?}");
    let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s:?}");
    let a = g_call("get_weather", &format!("city:{}", gq("Paris")));
    ok(&a);
    ok(&g_call("get_weather", &format!("city:{},days:3,unit:{}", gq("Paris"), gq("c"))));
    ok(&g_call("get_weather", &format!("city:{}", gq("New \"York\",\n{x}: [1]"))));
    ok(&g_call("get_weather", &format!("city:{},days:-12", gq(""))));
    ok(&g_call("now", ""));
    // the members stand in the order of the template (`dictsort`, case-insensitive): `alpha` before `Zeta`
    ok(&g_call("mixed", &format!("alpha:1,Zeta:{}", gq("x"))));
    ok(&g_call("mixed", &format!("Zeta:{}", gq("x"))));
    no(&g_call("mixed", &format!("Zeta:{},alpha:1", gq("x"))));
    // nested values, a list of types, `nullable`
    ok(&g_call("deep", &format!("maybe:null,note:null,opts:{{fast:true,n:2.5}},tags:[{},{}]", gq("a"), gq("b"))));
    ok(&g_call("deep", &format!("note:{},opts:{{fast:false}},tags:[]", gq("n"))));
    ok(&g_call("deep", "opts:{fast:true}"));
    no(&g_call("deep", "opts:{n:1}")); // the nested required member
    no(&g_call("deep", "opts:{fast:true,zzz:1}")); // not declared
    no(&g_call("deep", &format!("opts:{{fast:true}},tags:[1]")));
    no(&g_call("deep", &format!("opts:{{fast:true}},tags:{}", gq("a"))));
    no(&g_call("deep", &format!("maybe:3,opts:{{fast:true}}")));
    no(&g_call("deep", "tags:[]")); // `opts` is required
    no("It is sunny.");
    no("");
    no(&format!("Sure. {a}"));
    no(&format!("{a} done"));
    no(&a.replace(G_CLOSE, "")); // the closing marker is written
    no(&g_call("get_weather", "")); // required argument missing
    no(&g_call("get_weather", "city:3"));
    no(&g_call("get_weather", &format!("city:{},days:1.5", gq("x"))));
    no(&g_call("get_weather", &format!("city:{},days:{}", gq("x"), gq("3"))));
    no(&g_call("get_weather", &format!("city:{},unit:{}", gq("x"), gq("k"))));
    no(&g_call("get_weather", &format!("city:{},extra:1", gq("x"))));
    no(&g_call("get_weather", &format!("city:{G_QUOTE}a{G_QUOTE}b{G_QUOTE}"))); // a quote mark inside the text ends it
    no(&g_call("delete_all", ""));
    no(&g_call("now", "a:1"));
    // what the grammar accepts the parser reads back
    assert_one(&read(Fmt::Gemma4, &p, &a), "get_weather", "{\"city\":\"Paris\"}");
    assert_one(&read(Fmt::Gemma4, &p, &g_call("get_weather", &format!("city:{},days:3,unit:{}", gq("Paris"), gq("c")))), "get_weather", "{\"city\":\"Paris\",\"days\":3,\"unit\":\"c\"}");
    assert_one(&read(Fmt::Gemma4, &p, &g_call("get_weather", &format!("city:{}", gq("New \"York\",\n{x}: [1]")))), "get_weather", "{\"city\":\"New \\\"York\\\",\\n{x}: [1]\"}");
    assert_one(&read(Fmt::Gemma4, &p, &g_call("now", "")), "now", "{}");
    assert_one(&read(Fmt::Gemma4, &p, &g_call("deep", &format!("maybe:null,note:null,opts:{{fast:true,n:2.5}},tags:[{},{}]", gq("a"), gq("b")))), "deep", "{\"maybe\":null,\"note\":null,\"opts\":{\"fast\":true,\"n\":2.5},\"tags\":[\"a\",\"b\"]}");
    // several calls follow each other (the request said `parallel_tool_calls: true`)
    let two = format!("{a}{}", g_call("now", ""));
    ok(&two);
    let o = read(Fmt::Gemma4, &p, &two);
    assert!(o.error.is_none(), "{o:?}");
    assert_eq!(o.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "now"]);
}

#[test]
fn gemma4_node_without_type_is_any_value_and_enum_texts_are_checked() {
    // a list with no `items` and an item schema without `type`: the parser checks nothing there, the grammar writes any value
    let t = tool("anyl", Some(json!({ "type": "object", "properties": { "l": { "type": "array" }, "k": { "type": "array", "items": { "description": "d" } } } })));
    let (p, g) = built_with(Fmt::Gemma4, vec![t], ToolChoice::Required, json!({}));
    for s in ["l:[1,true,null,{a:1,b:[]},[2]]", "k:[]", "k:[3],l:[]"] {
        let text = g_call("anyl", s);
        assert!(g.matches(text.as_bytes()), "{text}");
        assert!(read(Fmt::Gemma4, &p, &text).error.is_none(), "{text}");
    }
    assert!(!g.matches(g_call("anyl", "l:{a:1}").as_bytes()));
    // an enum text that holds the quote mark cannot be written
    let bad = body_with(vec![tool("e", Some(json!({ "type": "object", "properties": { "t": { "type": "string", "enum": ["a<|\"|>b"] } } })))], json!({}));
    let e = crate::forced::grammar(&bad, &ToolFormat::Gemma4 { schemas: vec![] }, &["e".to_string()], &ToolChoice::Required).err().expect("refused");
    assert!(e.contains("cannot be enforced") && e.contains("`e`"), "{e}");
}

// ------------------------------------------------------------------ MiniCPM5

fn m_param(k: &str, v: &str) -> String {
    format!("<param name=\"{k}\">{v}</param>")
}

fn m_call(name: &str, params: &str) -> String {
    format!("<function name=\"{name}\">{params}</function>")
}

#[test]
fn minicpm_by_hand() {
    let (p, g) = built(Fmt::MiniCpm, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
    let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s:?}");
    let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s:?}");
    let a = m_call("get_weather", &m_param("city", "Paris"));
    ok(&a);
    ok(&m_call("get_weather", &format!("{}{}{}", m_param("city", "Paris"), m_param("days", "3"), m_param("unit", "c"))));
    ok(&m_call("get_weather", &m_param("city", "<![CDATA[a < b & c\nline]]>")));
    ok(&m_call("get_weather", &m_param("city", "")));
    ok(&m_call("now", ""));
    ok(&m_call("deep", &format!("{}{}", m_param("opts", "{\"fast\":true}"), m_param("tags", "[\"a\",\"b\"]"))));
    ok(&m_call("deep", &m_param("opts", "{\"fast\":true,\"n\":2.5}")));
    ok(&m_call("deep", &format!("{}{}", m_param("note", "null"), m_param("opts", "{\"fast\":true}"))));
    ok(&m_call("deep", &format!("{}{}", m_param("opts", "{\"fast\":true}"), m_param("tags", "[\"\\u003c/param>\"]")))); // `<` said with an escape
    no("It is sunny.");
    no("");
    no(&format!("Sure. {a}"));
    no(&format!("{a} done"));
    no(&a.replace("</function>", "")); // the call is closed
    no(&m_call("get_weather", "")); // required argument missing
    no(&m_call("get_weather", &m_param("city", "x").replace("x", "<b>")));
    no(&m_call("get_weather", &m_param("city", "a & b"))); // the template wraps `&` and newlines in CDATA
    no(&m_call("get_weather", &m_param("city", "a\nb")));
    no(&m_call("get_weather", &m_param("city", "<![CDATA[a]]>b]]>"))); // the first `]]>` closes the block
    no(&m_call("get_weather", &m_param("city", "<![CDATA[a")));
    no(&m_call("get_weather", &format!("{}{}", m_param("city", "x"), m_param("days", "x"))));
    no(&m_call("get_weather", &format!("{}{}", m_param("city", "x"), m_param("days", "1.5"))));
    no(&m_call("get_weather", &format!("{}{}", m_param("city", "x"), m_param("unit", "k"))));
    no(&m_call("get_weather", &format!("{}{}", m_param("city", "x"), m_param("extra", "1"))));
    no(&m_call("delete_all", ""));
    no(&m_call("now", &m_param("a", "1")));
    // a JSON value can never carry the closing tag of the value raw
    no(&m_call("deep", &format!("{}{}", m_param("opts", "{\"fast\":true}"), m_param("tags", "[\"</param>\"]"))));
    no(&m_call("deep", &m_param("opts", "{\"fast\":true,\"x\":1}")));
    no(&m_call("deep", &m_param("opts", "{\"n\":1}")));
    // what the grammar accepts the parser reads back
    assert_one(&read(Fmt::MiniCpm, &p, &a), "get_weather", "{\"city\":\"Paris\"}");
    assert_one(&read(Fmt::MiniCpm, &p, &m_call("get_weather", &format!("{}{}{}", m_param("city", "Paris"), m_param("days", "3"), m_param("unit", "c")))), "get_weather", "{\"city\":\"Paris\",\"days\":3,\"unit\":\"c\"}");
    assert_one(&read(Fmt::MiniCpm, &p, &m_call("get_weather", &m_param("city", "<![CDATA[a < b & c\nline]]>"))), "get_weather", "{\"city\":\"a < b & c\\nline\"}");
    assert_one(&read(Fmt::MiniCpm, &p, &m_call("deep", &format!("{}{}", m_param("opts", "{\"fast\":true}"), m_param("tags", "[\"\\u003c/param>\"]")))), "deep", "{\"opts\":{\"fast\":true},\"tags\":[\"</param>\"]}");
    assert_one(&read(Fmt::MiniCpm, &p, &m_call("now", "")), "now", "{}");
    // several calls, a newline between them
    let two = format!("{a}\n{}", m_call("now", ""));
    ok(&two);
    no(&format!("{a}{}", m_call("now", "")));
    let o = read(Fmt::MiniCpm, &p, &two);
    assert!(o.error.is_none(), "{o:?}");
    assert_eq!(o.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "now"]);
}

// ------------------------------------------------------------------ Laguna

fn l_param(k: &str, v: &str) -> String {
    format!("{L_KEY_OPEN}{k}{L_KEY_CLOSE}{L_VAL_OPEN}{v}{L_VAL_CLOSE}")
}

fn l_call(name: &str, params: &str) -> String {
    format!("<tool_call>{name}{params}</tool_call>")
}

#[test]
fn laguna_by_hand() {
    let (p, g) = built(Fmt::Laguna, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
    let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s:?}");
    let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s:?}");
    let a = l_call("get_weather", &l_param("city", "Paris"));
    ok(&a);
    ok(&l_call("get_weather", &format!("{}{}{}", l_param("city", "Paris"), l_param("days", "3"), l_param("unit", "c"))));
    ok(&l_call("get_weather", &l_param("city", "a <b> & ]]> \n <arg_key>x</arg_key> </tool_call>")));
    ok(&l_call("get_weather", &l_param("city", "")));
    ok(&l_call("now", ""));
    ok(&l_call("deep", &format!("{}{}", l_param("opts", "{\"fast\":true}"), l_param("tags", "[\"a\",\"b\"]"))));
    ok(&l_call("deep", &format!("{}{}", l_param("note", "null"), l_param("opts", "{\"fast\":true,\"n\":2.5}"))));
    ok(&l_call("deep", &format!("{}{}", l_param("opts", "{\"fast\":true}"), l_param("tags", "[\"\\u003c/arg_value>\"]"))));
    no("It is sunny.");
    no("");
    no(&format!("Sure. {a}"));
    no(&format!("{a} done"));
    no(&a.replace("</tool_call>", "")); // the call is closed
    no(&l_call("get_weather", "")); // required argument missing
    no(&l_call("get_weather", &l_param("city", "a</arg_value>b"))); // the closing tag cannot be inside the text
    no(&l_call("get_weather", &format!("{}{}", l_param("city", "x"), l_param("days", "x"))));
    no(&l_call("get_weather", &format!("{}{}", l_param("city", "x"), l_param("days", "1.5"))));
    no(&l_call("get_weather", &format!("{}{}", l_param("city", "x"), l_param("unit", "k"))));
    no(&l_call("get_weather", &format!("{}{}", l_param("city", "x"), l_param("extra", "1"))));
    no(&l_call("delete_all", ""));
    no(&l_call("now", &l_param("a", "1")));
    no(&l_call("deep", &format!("{}{}", l_param("opts", "{\"fast\":true}"), l_param("tags", "[\"</arg_value>\"]"))));
    no(&l_call("deep", &format!("{}{}", l_param("opts", "{\"fast\":true}"), l_param("tags", "[\"<\"]"))));
    no(&l_call("deep", &l_param("opts", "{\"n\":1}")));
    // what the grammar accepts the parser reads back
    assert_one(&read(Fmt::Laguna, &p, &a), "get_weather", "{\"city\":\"Paris\"}");
    assert_one(&read(Fmt::Laguna, &p, &l_call("get_weather", &format!("{}{}{}", l_param("city", "Paris"), l_param("days", "3"), l_param("unit", "c")))), "get_weather", "{\"city\":\"Paris\",\"days\":3,\"unit\":\"c\"}");
    assert_one(&read(Fmt::Laguna, &p, &l_call("get_weather", &l_param("city", "a <b> & ]]> \n <arg_key>x</arg_key> </tool_call>"))), "get_weather", "{\"city\":\"a <b> & ]]> \\n <arg_key>x</arg_key> </tool_call>\"}");
    assert_one(&read(Fmt::Laguna, &p, &l_call("deep", &format!("{}{}", l_param("opts", "{\"fast\":true}"), l_param("tags", "[\"\\u003c/arg_value>\"]")))), "deep", "{\"opts\":{\"fast\":true},\"tags\":[\"</arg_value>\"]}");
    assert_one(&read(Fmt::Laguna, &p, &l_call("now", "")), "now", "{}");
    // several calls, nothing between them (as the template writes the history)
    let two = format!("{a}{}", l_call("now", ""));
    ok(&two);
    let o = read(Fmt::Laguna, &p, &two);
    assert!(o.error.is_none(), "{o:?}");
    assert_eq!(o.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "now"]);
}

// ------------------------------------------------------------------ call counts, refusals, the trie

#[test]
fn call_counts_follow_the_request() {
    for f in ALL {
        // a valid call of `now` (no arguments) or of `get_weather` (a city)
        let one = |name: &str| {
            let weather = name == "get_weather";
            match f {
                Fmt::Harmony => h_call(name, if weather { "{\"city\":\"x\"}" } else { "{}" }),
                Fmt::Gemma4 => g_call(name, &if weather { format!("city:{}", gq("x")) } else { String::new() }),
                Fmt::MiniCpm => m_call(name, &if weather { m_param("city", "x") } else { String::new() }),
                Fmt::Laguna => l_call(name, &if weather { l_param("city", "x") } else { String::new() }),
            }
        };
        let sep = if f == Fmt::MiniCpm { "\n" } else { "" };
        let n = |k: usize| vec![one("now"); k].join(sep);
        // without saying anything, or non-parallel: one call
        for extra in [json!({}), json!({ "parallel_tool_calls": false })] {
            let (_, g) = built(f, ToolChoice::Required, extra);
            assert!(g.matches(n(1).as_bytes()) && !g.matches(n(2).as_bytes()), "{f:?}");
        }
        // a named function is called once even when parallel calls are allowed
        let (_, g) = built(f, ToolChoice::Named("now".into()), json!({ "parallel_tool_calls": true }));
        assert!(g.matches(n(1).as_bytes()) && !g.matches(n(2).as_bytes()), "{f:?}");
        assert!(!g.matches(one("get_weather").as_bytes()), "only the named function");
        let (_, any) = built(f, ToolChoice::Required, json!({}));
        assert!(any.matches(one("get_weather").as_bytes()) && any.matches(one("now").as_bytes()), "{f:?}: both functions are valid calls");
        // parallel: up to the cap (Harmony writes ONE call per message)
        let (_, g) = built(f, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
        if f == Fmt::Harmony {
            assert!(g.matches(n(1).as_bytes()) && !g.matches(n(2).as_bytes()));
        } else {
            assert!(g.matches(n(crate::forced::MAX_CALLS).as_bytes()), "{f:?}");
            assert!(!g.matches(n(crate::forced::MAX_CALLS + 1).as_bytes()), "{f:?}");
        }
    }
}

#[test]
fn unsupported_schemas_and_names_are_refused_with_the_function_name() {
    let run = |f: Fmt, params: Value, name: &str| {
        let b = body_with(vec![tool(name, Some(params))], json!({}));
        crate::forced::grammar(&b, &fmt_of(f), &[name.to_string()], &ToolChoice::Required).map(|g| g.is_some())
    };
    for f in ALL {
        for bad in [
            json!({ "type": "object", "properties": { "a": { "type": "string", "pattern": "^x" } } }),
            json!({ "type": "object", "properties": { "a": { "type": "integer", "minimum": 1 } } }),
            json!({ "type": "object", "properties": { "a": { "anyOf": [{ "type": "string" }, { "type": "integer" }] } } }),
            json!({ "type": "string" }),
        ] {
            // Harmony writes the JSON of the schema, which handles `anyOf` (the parser does not check it, the grammar is stricter)
            if f == Fmt::Harmony && bad.to_string().contains("anyOf") {
                continue;
            }
            let e = run(f, bad.clone(), "f").unwrap_err();
            assert!(e.contains("cannot be enforced") && e.contains("`f`"), "{f:?} {bad}: {e}");
        }
        assert!(run(f, json!({ "type": "object", "properties": { "a": { "type": "string" } } }), "a b").is_err(), "{f:?}: a name with a space");
        assert_eq!(run(f, json!({ "type": "object", "properties": {} }), "f"), Ok(true), "{f:?}");
    }
    // the XML-like formats read a parameter by its `type`: one without it cannot be enforced, nor can a string mixed with an array
    for f in [Fmt::MiniCpm, Fmt::Laguna] {
        for bad in [
            json!({ "type": "object", "properties": { "a": {} } }),
            json!({ "type": "object", "properties": { "a": { "type": ["string", "array"] } } }),
            json!({ "type": "object", "properties": { "a": { "type": "string", "enum": ["x</param>y</arg_value>"] } } }),
            json!({ "type": "object", "properties": { "a": { "type": "object", "properties": { "b": { "enum": ["x<y"] } } } } }),
            json!({ "type": "object", "properties": { "a b": { "type": "string" } } }),
        ] {
            let e = run(f, bad.clone(), "f").unwrap_err();
            assert!(e.contains("cannot be enforced") && e.contains("`f`"), "{f:?} {bad}: {e}");
        }
    }
    // the formats are described as enforceable
    for f in ALL {
        assert_eq!(ToolSupport::Yes(fmt_of(f)).describe()["forced_choice"], json!(true), "{f:?}");
    }
}

#[test]
fn the_trie_lets_a_grammar_write_the_control_tokens() {
    for m in markers() {
        assert!(is_marker(m.as_bytes()), "{m}");
    }
    for m in [H_CHANNEL, H_CONSTRAIN, H_MESSAGE, G_OPEN, G_CLOSE, G_QUOTE, L_VAL_OPEN, L_VAL_CLOSE] {
        assert!(markers().contains(&m), "{m}");
    }
    assert!(crate::tools::forced_more::is_marker(H_CONSTRAIN.as_bytes()), "the engine asks forced_more::is_marker, which must know these too");
    for no in ["", "hello", "<|channel", "<|start|>", "<|end|>", "<|call|>", "<|return|>", "<|im_end|>", "<|turn>"] {
        assert!(!is_marker(no.as_bytes()), "{no}");
    }
    // a toy vocabulary: ids 0..=255 are the single bytes, then the Harmony control tokens of the template
    let toks: [&[u8]; 5] = [b"<|channel|>", b"<|constrain|>", b"<|message|>", b"<|call|>", b"<|start|>"];
    let trie = Arc::new(TokenTrie::build(256 + toks.len(), |id| if id < 256 { Some(vec![id as u8]) } else { Some(toks[(id - 256) as usize].to_vec()).filter(|b| is_marker(b)) }));
    let (_, g) = built(Fmt::Harmony, ToolChoice::Named("now".into()), json!({}));
    let mut c = Constraint::new(g, trie.clone(), vec![259]).unwrap();
    let mask = |c: &mut Constraint| {
        let mut logits = vec![0.0f32; 256 + toks.len()];
        assert!(c.mask(&mut logits));
        logits
    };
    let l = mask(&mut c);
    assert!(l[256].is_finite(), "the answer starts with the channel token");
    assert!(l[257] == f32::NEG_INFINITY && l[258] == f32::NEG_INFINITY && l[260] == f32::NEG_INFINITY, "no other control token here");
    assert!(l[b'<' as usize].is_finite(), "the same token spelled with text stays possible");
    assert!(c.accept(b"<|channel|>commentary to=functions.now "));
    let l = mask(&mut c);
    assert!(l[257].is_finite(), "the constrain token comes after the recipient");
    assert!(l[256] == f32::NEG_INFINITY && l[259] == f32::NEG_INFINITY, "not the channel token again, not the end token yet");
    assert!(c.accept(b"<|constrain|>json<|message|>{}"));
    assert!(c.is_complete());
    let l = mask(&mut c);
    assert!(l[259].is_finite(), "the grammar is complete: `<|call|>` (a stop token of the model) ends the call");
    assert!(l[256] == f32::NEG_INFINITY && l[b'x' as usize] == f32::NEG_INFINITY, "nothing else after the call");
}

// ------------------------------------------------------------------ walks over the grammars

/// Printable ASCII (no backslash) and newline first.
fn pick(allowed: &ByteSet, r: usize) -> Option<u8> {
    let ascii: Vec<u8> = std::iter::once(b'\n').chain((0x20u8..=0x7e).filter(|b| *b != b'\\')).filter(|b| allowed.contains(*b)).collect();
    if ascii.is_empty() {
        None
    } else {
        Some(ascii[r % ascii.len()])
    }
}

/// The shortest continuation that completes the grammar from `st`.
fn shortest_completion(g: &Grammar, st: Vec<Stack>) -> Vec<u8> {
    if Grammar::is_complete(&st) {
        return Vec::new();
    }
    let alpha: Vec<u8> = std::iter::once(b'\n').chain(0x20u8..=0x7e).collect();
    let mut seen: HashSet<Vec<Stack>> = HashSet::new();
    seen.insert(st.clone());
    let mut queue: VecDeque<(Vec<Stack>, Vec<u8>)> = VecDeque::new();
    queue.push_back((st, Vec::new()));
    while let Some((s, path)) = queue.pop_front() {
        let allowed = g.allowed(&s);
        for &b in &alpha {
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
                return np;
            }
            seen.insert(n.clone());
            queue.push_back((n, np));
        }
        assert!(seen.len() < 300_000, "the search for a completion grew too large");
    }
    panic!("no completion from this state");
}

fn walk(g: &Grammar, seed: u64, steps: usize) -> String {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678_9ABC_DEF1);
    let mut next = move || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) as usize
    };
    let mut st = g.start();
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..steps {
        if Grammar::is_complete(&st) && next() % 3 == 0 {
            break;
        }
        let allowed = g.allowed(&st);
        let Some(b) = pick(&allowed, next()) else { break };
        st = g.step(&st, b);
        out.push(b);
    }
    out.extend(shortest_completion(g, st));
    assert!(g.matches(&out), "the walk must end in a complete state");
    String::from_utf8(out).expect("ASCII only")
}

/// One distinct complete state each, the shortest text that reaches it (breadth first, at most `max_states` states looked at).
fn complete_states(g: &Grammar, max_states: usize) -> Vec<String> {
    let alpha: Vec<u8> = std::iter::once(b'\n').chain(0x20u8..=0x7e).collect();
    let start = g.start();
    let mut seen: HashSet<Vec<Stack>> = HashSet::new();
    seen.insert(start.clone());
    let mut queue: VecDeque<(Vec<Stack>, Vec<u8>)> = VecDeque::new();
    queue.push_back((start, Vec::new()));
    let mut out = Vec::new();
    while let Some((s, path)) = queue.pop_front() {
        if Grammar::is_complete(&s) && !path.is_empty() {
            out.push(String::from_utf8(path.clone()).expect("ASCII only"));
        }
        if seen.len() > max_states {
            continue;
        }
        let allowed = g.allowed(&s);
        for &b in &alpha {
            if !allowed.contains(b) {
                continue;
            }
            let n = g.step(&s, b);
            if n.is_empty() || seen.contains(&n) {
                continue;
            }
            let mut np = path.clone();
            np.push(b);
            seen.insert(n.clone());
            queue.push_back((n, np));
        }
    }
    out
}

/// A walk that alternates random steps with stretches of the shortest completion. The plain random walk almost never gets OUT of a free text whose
/// end is a long marker (Gemma 4: `<|"|>`), so the members after a text member (an optional one that comes last in the template order) were never reached;
/// the stretches of completion close the text, and the random steps after it choose between a comma and the closing brace.
fn walk_guided(g: &Grammar, seed: u64, steps: usize) -> String {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0xD1B5_4A32_D192_ED03);
    let mut next = move || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) as usize
    };
    let mut st = g.start();
    let mut out: Vec<u8> = Vec::new();
    let mut done = 0;
    while done < steps {
        if Grammar::is_complete(&st) && next() % 3 == 0 {
            break;
        }
        // a few random steps ...
        for _ in 0..1 + next() % 3 {
            let allowed = g.allowed(&st);
            let Some(b) = pick(&allowed, next()) else { break };
            st = g.step(&st, b);
            out.push(b);
            done += 1;
        }
        // ... then follow the shortest completion for a while
        let plan = shortest_completion(g, st.clone());
        let take = (1 + next() % 20).min(plan.len());
        for &b in &plan[..take] {
            st = g.step(&st, b);
            out.push(b);
            done += 1;
        }
    }
    out.extend(shortest_completion(g, st));
    assert!(g.matches(&out), "the guided walk must end in a complete state");
    String::from_utf8(out).expect("ASCII only")
}

/// The parameters of the small schemas of the property test (one function each).
fn small_schemas() -> Vec<Value> {
    vec![
        json!({ "type": "object", "properties": {} }),
        json!({ "type": "object", "properties": { "s": { "type": "string" } }, "required": ["s"] }),
        json!({ "type": "object", "properties": { "n": { "type": "integer" } } }),
        json!({ "type": "object", "properties": { "x": { "type": "number" }, "b": { "type": "boolean" } }, "required": ["b"] }),
        json!({ "type": "object", "properties": { "e": { "type": "string", "enum": ["red", "green"] }, "z": { "type": "boolean" } }, "required": ["e"] }),
        json!({ "type": "object", "properties": { "m": { "type": ["string", "null"] }, "k": { "type": "integer" } } }),
        json!({ "type": "object", "properties": { "l": { "type": "array", "items": { "type": "string" } } } }),
        json!({ "type": "object", "properties": { "o": { "type": "object", "properties": { "a": { "type": "integer" }, "c": { "type": "string" } }, "required": ["a"] } }, "required": ["o"] }),
        json!({ "type": "object", "properties": { "A": { "type": "string" }, "b": { "type": "string" }, "C": { "type": "string" } }, "required": ["b"] }),
    ]
}

#[test]
fn walks_are_read_back_by_the_parsers() {
    for f in ALL {
        for (i, params) in small_schemas().into_iter().enumerate() {
            let (p, g) = built_with(f, vec![tool("t", Some(params.clone()))], ToolChoice::Required, json!({}));
            let props = params["properties"].as_object().unwrap();
            let required: Vec<&str> = params.get("required").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            let mut texts: Vec<String> = complete_states(&g, 12_000);
            assert!(!texts.is_empty(), "{f:?} schema {i}: no complete state reached");
            let structural = texts.len();
            for seed in 0..25u64 {
                texts.push(walk(&g, seed + 100 * i as u64, 40 + (seed as usize % 6) * 30));
                texts.push(walk_guided(&g, seed + 100 * i as u64, 40 + (seed as usize % 6) * 30));
            }
            // the guided walk leaves the optional members to chance: keep drawing until every name was written (bounded)
            let mut extra = 0u64;
            while extra < 800 && !props.keys().all(|k| texts.iter().any(|t| t.contains(&format!("{k}:")))) {
                texts.push(walk_guided(&g, 10_000 + extra + 100 * i as u64, 60 + (extra as usize % 6) * 30));
                extra += 1;
            }
            let mut seen_members = HashSet::new();
            for (k, text) in texts.iter().enumerate() {
                let o = read(f, &p, text);
                assert!(o.error.is_none(), "{f:?} schema {i} text {k} (structural {structural}): {o:?} for {text:?}");
                assert!(o.content.is_none(), "{f:?}: nothing but the call: {text:?}");
                assert_eq!(o.calls.len(), 1, "{f:?}: {text:?}");
                assert_eq!(o.calls[0].name, "t");
                // a number of hundreds of digits is a valid text of the grammar but outside the range of a double: the parser says so, nothing else is wrong
                let v: Value = match serde_json::from_str(&o.calls[0].arguments) {
                    Ok(v) => v,
                    Err(e) if e.to_string().contains("out of range") => {
                        for k in props.keys() {
                            if o.calls[0].arguments.contains(&format!("{k}:")) || o.calls[0].arguments.contains(&format!("\"{k}\":")) {
                                seen_members.insert(k.clone());
                            }
                        }
                        continue;
                    }
                    Err(e) => panic!("{f:?}: {e}: {}", o.calls[0].arguments),
                };
                let obj = v.as_object().unwrap();
                assert!(obj.keys().all(|k| props.contains_key(k)), "{f:?}: {}", o.calls[0].arguments);
                assert!(required.iter().all(|r| obj.contains_key(*r)), "{f:?}: {}", o.calls[0].arguments);
                seen_members.extend(obj.keys().cloned());
            }
            // the optional members are reached too (the states of the grammar include them)
            assert!(props.keys().all(|k| seen_members.contains(k)), "{f:?} schema {i}: the walks reached {seen_members:?} of {:?}", props.keys().collect::<Vec<_>>());
        }
    }
}
