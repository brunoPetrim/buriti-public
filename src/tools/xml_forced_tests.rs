//! Tests of the XML forced-call grammar (`xml_forced.rs`). Planted bugs (`BURITI_PLANT_XMLFORCE=1..4`, see `plant`) are caught by:
//! 1 (no `</function>`): `accepts_and_rejects_by_hand`, `generated_calls_are_read_back_by_the_parser`, `parallel_calls`, `every_xml_format_is_forced`;
//! 2 (free text may contain the terminator): `free_text_excludes_exactly_the_terminator`;
//! 3 (`required` ignored): `accepts_and_rejects_by_hand`;
//! 4 (string enum members quoted): `accepts_and_rejects_by_hand`, `generated_calls_are_read_back_by_the_parser`.

use std::collections::{HashSet, VecDeque};

use serde_json::{json, Value};

use super::*;
use crate::grammar::Stack;
use crate::tools::xml::{schema_of, Kind};
use crate::tools::{parse_output, ToolChoice, ToolFormat};

/// The parameters of the function `f`: one parameter of every kind the grammar knows (alphabetical: a b e m n o s t).
fn f_params() -> Value {
    json!({
        "type": "object",
        "properties": {
            "s": { "type": "string" },
            "n": { "type": "integer" },
            "b": { "type": "boolean" },
            "o": { "type": "object", "properties": { "k": { "type": "string" } }, "required": ["k"] },
            "a": { "type": "array", "items": { "type": "integer" }, "maxItems": 3 },
            "m": { "type": ["string", "null"] },
            "e": { "enum": ["c", "f"] },
            "t": { "type": "string", "enum": ["red", "green"] }
        },
        "required": ["s"]
    })
}

fn tools_body() -> Value {
    json!({
        "messages": [{ "role": "user", "content": "x" }],
        "tools": [
            { "type": "function", "function": { "name": "f", "parameters": f_params() } },
            { "type": "function", "function": { "name": "g" } },
        ]
    })
}

fn build(max_calls: usize) -> Grammar {
    let f = f_params();
    let null = Value::Null;
    grammar_for_calls(&[("f", &f), ("g", &null)], max_calls).unwrap()
}

fn p(k: &str, v: &str) -> String {
    format!("<parameter={k}>\n{v}\n</parameter>\n")
}

fn call(name: &str, body: &str) -> String {
    format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
}

fn offered() -> Vec<String> {
    vec!["f".to_string(), "g".to_string()]
}

fn fmt() -> ToolFormat {
    let raw = tools_body().to_string();
    let schemas = crate::tools::parse_tools(&raw).unwrap().iter().map(schema_of).collect();
    ToolFormat::QwenXml { next: true, schemas }
}

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

/// What the parser says about a text that the grammar accepted: the same calls, no error, no leftover text.
fn parsed(text: &str) -> crate::tools::Outcome {
    let o = parse_output(&fmt(), text, &offered(), &mut ids());
    assert!(o.error.is_none() && o.content.is_none() && !o.calls.is_empty(), "the parser does not read {text:?}: {:?}", o.error);
    o
}

#[test]
fn accepts_and_rejects_by_hand() {
    let g = build(1);
    let full = [p("a", "[1, 2]"), p("b", "true"), p("e", "c"), p("m", "null"), p("n", "-5"), p("o", "{\"k\": \"v\"}"), p("s", "x"), p("t", "green")].concat();
    let ok = [
        call("g", ""),
        call("f", &p("s", "hello")),
        call("f", &p("s", "line one\nline two\n")),
        call("f", &p("s", "")),
        call("f", &p("s", "<b>not a tag</b> & \"quotes\" \\ é ✓")),
        call("f", &[p("n", "5"), p("s", "x")].concat()),
        call("f", &[p("m", "some text"), p("s", "x")].concat()),
        call("f", &[p("e", "f"), p("s", "x"), p("t", "red")].concat()),
        call("f", &[p("a", "[]"), p("s", "x")].concat()),
        call("f", &full),
    ];
    for t in &ok {
        assert!(g.matches(t.as_bytes()), "must match: {t:?}");
        let o = parsed(t);
        assert_eq!(o.calls.len(), 1);
    }
    // what the parser reads back: text stays text, JSON keeps its type, the enum text is the bare text
    let args = |t: &str| serde_json::from_str::<Value>(&parsed(t).calls[0].arguments).unwrap();
    assert_eq!(args(&call("f", &full)), json!({ "a": [1, 2], "b": true, "e": "c", "m": null, "n": -5, "o": { "k": "v" }, "s": "x", "t": "green" }));
    assert_eq!(args(&call("f", &p("s", "line one\nline two\n"))), json!({ "s": "line one\nline two\n" }));
    let no = [
        String::new(),
        "hello".to_string(),
        format!("Sure.\n{}", call("g", "")),
        format!("{}\n", call("g", "")),
        format!("{}\n{}", call("g", ""), call("g", "")), // one call only
        call("f", ""),                                   // `s` is required
        call("f", &[p("s", "x"), p("n", "5")].concat()), // fixed order
        call("f", &[p("n", "x"), p("s", "y")].concat()),
        call("f", &[p("n", "5.5"), p("s", "y")].concat()),
        call("f", &[p("b", "yes"), p("s", "y")].concat()),
        call("f", &[p("e", "k"), p("s", "y")].concat()),
        call("f", &[p("e", "\"c\""), p("s", "y")].concat()), // quoted: the parser would keep the quotes
        call("f", &[p("s", "y"), p("t", "blue")].concat()),
        call("f", &[p("o", "{}"), p("s", "y")].concat()),
        call("f", &[p("a", "[1,2,3,4]"), p("s", "y")].concat()),
        call("f", &[p("s", "x"), p("s", "y")].concat()), // repeated
        call("f", &[p("zzz", "1"), p("s", "x")].concat()),
        call("g", &p("s", "x")), // a function without parameters takes none
        call("h", ""),
        "<tool_call>\n<function=f>\n<parameter=s>\nx\n</parameter></function>\n</tool_call>".to_string(),
        "<tool_call>\n<function=f>\n<parameter=s>\nx\n</parameter>\n</function></tool_call>".to_string(),
        "<function=g>\n</function>".to_string(),
    ];
    for t in &no {
        assert!(!g.matches(t.as_bytes()), "must NOT match: {t:?}");
    }
}

#[test]
fn free_text_excludes_exactly_the_terminator() {
    let g = build(1);
    let s = |v: &str| g.matches(call("f", &p("s", v)).as_bytes());
    // text that merely looks like the terminator, or ends/starts with parts of it
    for v in ["x\n</parameter", "\n</parameter", "</parameter>", "x</parameter>", "\n\n</param", "a\n</parameter\n</parameter", "\n<\n</p\n</parameter x", "\n", "\n\n\n", "x\n"] {
        assert!(s(v), "must match: {v:?}");
        // and the parser reads back exactly that text
        let o = parsed(&call("f", &p("s", v)));
        assert_eq!(serde_json::from_str::<Value>(&o.calls[0].arguments).unwrap(), json!({ "s": v }), "{v:?}");
    }
    // the terminator inside the text: the value would end there. (The parser alone is more lenient than the grammar here, it would
    // accept `a\n</parameter>` when `</function>` follows; the grammar never lets the model write it, so the first terminator the parser
    // finds is always the one the grammar wrote.)
    for v in ["a\n</parameter>\nb", "\n</parameter>", "a\n</parameter>", "\n\n</parameter>\n</parameter>x", "\n</parameter>\n</function>"] {
        assert!(!s(v), "must NOT match: {v:?}");
    }
    // NUL is not text
    assert!(!s("a\0b"));
}

#[test]
fn parallel_calls() {
    let g = build(3);
    let a = call("g", "");
    let b = call("f", &p("s", "x"));
    for n in 1..=3 {
        let t = vec![if n % 2 == 0 { b.clone() } else { a.clone() }; n].join("\n");
        assert!(g.matches(t.as_bytes()), "{t:?}");
        assert_eq!(parsed(&t).calls.len(), n);
    }
    assert!(!g.matches(vec![a.clone(); 4].join("\n").as_bytes()));
    assert!(!g.matches(format!("{a}{a}").as_bytes()), "calls are separated by a newline");
    assert!(!g.matches(format!("{a}\n").as_bytes()));
}

#[test]
fn unsupported_schemas_are_refused() {
    let err = |params: Value| {
        grammar_for_calls(&[("f", &params)], 1).err().unwrap_or_else(|| panic!("must be refused: {params}"))
    };
    let cases = [
        (json!({ "type": "object", "properties": { "a": { "type": "string", "pattern": "^x" } } }), "not supported"),
        (json!({ "type": "object", "properties": { "a": { "type": "string", "minLength": 2 } } }), "not supported"),
        (json!({ "type": "object", "properties": { "a": { "type": "integer", "minimum": 1 } } }), "not supported"),
        (json!({ "type": "object", "properties": { "a": { "$ref": "#/$defs/x" } }, "$defs": { "x": { "type": "integer" } } }), "'$ref'"),
        (json!({ "type": "object", "properties": { "a": { "anyOf": [{ "type": "integer" }, { "type": "string" }] } } }), "'anyOf'"),
        (json!({ "type": "object", "properties": { "a": {} } }), "needs a `type`"),
        (json!({ "type": "object", "properties": { "a": { "description": "x" } } }), "needs a `type`"),
        (json!({ "type": "object", "properties": { "a": { "type": ["string", "object"] } } }), "mixes"),
        (json!({ "type": "object", "properties": { "a": { "type": ["string", "array"] } } }), "mixes"),
        (json!({ "type": "object", "properties": { "a": { "type": "string", "enum": [1, 2] } } }), "not a string"),
        (json!({ "type": "object", "properties": { "a": { "enum": ["5"] } } }), "read back as JSON"),
        (json!({ "type": "object", "properties": { "a": { "enum": ["ok", "null"] } } }), "read back as JSON"),
        (json!({ "type": "object", "properties": { "a": { "const": "true" } } }), "read back as JSON"),
        (json!({ "type": "object", "properties": { "a": { "type": "string", "enum": ["x\n</parameter>y"] } } }), "end-of-value"),
        (json!({ "type": "object", "properties": { "a": { "type": "integer", "enum": ["x"] } } }), "string value"),
        (json!({ "type": "object", "properties": { "a": { "type": ["string", "null"], "enum": ["x"] } } }), "type list"),
        (json!({ "type": "object", "properties": { "a": { "enum": [] } } }), "empty 'enum'"),
        (json!({ "type": "object", "properties": { "a": { "type": "foo" } } }), "unknown type"),
        (json!({ "type": "object", "properties": { "a": { "type": "array", "items": [{ "type": "string" }] } } }), "tuples"),
        (json!({ "type": "object", "properties": { "a b": { "type": "string" } } }), "cannot be written"),
        (json!({ "type": "object", "properties": { "a>": { "type": "string" } } }), "cannot be written"),
        (json!({ "type": "object", "properties": { "a": { "type": "string" } }, "required": ["b"] }), "required property 'b'"),
        (json!({ "type": "object", "additionalProperties": { "type": "string" } }), "additionalProperties"),
        (json!({ "type": "object", "allOf": [] }), "not supported"),
        (json!({ "type": "string" }), "must have"),
        (json!({ "anyOf": [{ "type": "object" }] }), "not 'anyOf'"),
        (json!(5), "must be an object"),
    ];
    for (schema, want) in cases {
        let e = err(schema.clone());
        assert!(e.contains("function `f`") && e.contains(want), "{schema}: {e}");
    }
    // a parameter name is in the message
    assert!(err(json!({ "type": "object", "properties": { "zeta": { "type": "string", "pattern": "x" } } })).contains("parameter `zeta`"));
    // no function at all
    assert!(grammar_for_calls(&[], 1).is_err());
    // what is fine: no parameters in three spellings, an untyped enum of non-strings, strings that are not JSON
    let none = [Value::Null, json!({}), json!({ "type": "object" }), json!({ "type": "object", "properties": {} })];
    for params in &none {
        let g = grammar_for_calls(&[("f", params)], 1).unwrap();
        assert!(g.matches(call("f", "").as_bytes()) && !g.matches(call("f", &p("a", "1")).as_bytes()), "{params}");
    }
    let params = json!({ "type": "object", "properties": { "a": { "enum": [1, 2, true] }, "b": { "enum": ["5x", "no"] }, "c": { "const": 7 } }, "required": ["a", "b", "c"] });
    let g = grammar_for_calls(&[("f", &params)], 1).unwrap();
    let t = call("f", &[p("a", "true"), p("b", "5x"), p("c", "7")].concat());
    assert!(g.matches(t.as_bytes()));
    assert!(!g.matches(call("f", &[p("a", "3"), p("b", "5x"), p("c", "7")].concat()).as_bytes()));
    // the parser, given the same schema, reads the enum values with their types (the string `5x` stays text)
    let raw = json!({ "tools": [{ "type": "function", "function": { "name": "f", "parameters": params } }] }).to_string();
    let schemas = crate::tools::parse_tools(&raw).unwrap().iter().map(schema_of).collect();
    let o = parse_output(&ToolFormat::QwenXml { next: true, schemas }, &t, &["f".to_string()], &mut ids());
    assert!(o.error.is_none(), "{:?}", o.error);
    assert_eq!(serde_json::from_str::<Value>(&o.calls[0].arguments).unwrap(), json!({ "a": true, "b": "5x", "c": 7 }));
}

#[test]
fn every_xml_format_is_forced() {
    let body = tools_body();
    let formats = [
        ToolFormat::QwenXml { next: true, schemas: vec![] },
        ToolFormat::QwenXml { next: false, schemas: vec![] },
        ToolFormat::Qwen4Xml { schemas: vec![] },
        ToolFormat::XmlChat { kind: Kind::Qwen35, schemas: vec![] },
        ToolFormat::XmlChat { kind: Kind::Granite4, schemas: vec![] },
    ];
    let a = call("g", "");
    let b = call("f", &p("s", "x"));
    for f in &formats {
        let two = ["f".to_string(), "g".to_string()];
        let one = crate::forced::grammar(&body, f, &two, &ToolChoice::Required).unwrap().unwrap();
        assert!(one.matches(a.as_bytes()) && one.matches(b.as_bytes()) && !one.matches(format!("{a}\n{b}").as_bytes()), "{f:?}");
        let mut many_body = body.clone();
        many_body["parallel_tool_calls"] = json!(true);
        let many = crate::forced::grammar(&many_body, f, &two, &ToolChoice::Required).unwrap().unwrap();
        assert!(many.matches(format!("{a}\n{b}").as_bytes()) && many.matches(vec![a.clone(); 8].join("\n").as_bytes()) && !many.matches(vec![a.clone(); 9].join("\n").as_bytes()));
        // a named function: only that one, once
        let named = crate::forced::grammar(&many_body, f, &["f".to_string()], &ToolChoice::Named("f".into())).unwrap().unwrap();
        assert!(named.matches(b.as_bytes()) && !named.matches(a.as_bytes()) && !named.matches(format!("{b}\n{b}").as_bytes()));
        assert!(crate::forced::grammar(&body, f, &two, &ToolChoice::Auto).unwrap().is_none());
    }
    // a schema the grammar cannot enforce is refused, with the function name
    let mut bad = body.clone();
    bad["tools"][0]["function"]["parameters"]["properties"]["s"]["pattern"] = json!("^x");
    let e = crate::forced::grammar(&bad, &formats[0], &["f".to_string()], &ToolChoice::Required).err().expect("refused");
    assert!(e.contains("cannot be enforced") && e.contains("`f`"), "{e}");
    let d = crate::tools::ToolSupport::Yes(formats[3].clone()).describe();
    assert_eq!(d["forced_choice"].as_bool(), Some(true));
}

// ------------------------------------------------------------------ deterministic walks over the grammar

fn alphabet() -> Vec<u8> {
    let mut v = vec![b'\n'];
    // no backslash: random JSON escapes (a lone `\ud800`) are not what these tests are about
    v.extend((0x20u8..=0x7e).filter(|b| *b != b'\\'));
    v
}

/// The shortest continuation (printable ASCII and newline) that completes the grammar from `st`.
fn shortest_completion(g: &Grammar, st: Vec<Stack>) -> Vec<u8> {
    if Grammar::is_complete(&st) {
        return Vec::new();
    }
    let alpha = alphabet();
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

/// A deterministic random walk of `steps` bytes (biased to the bytes of the terminator, to meet the near misses), stopped early at
/// a complete state now and then, then the shortest completion. The result is accepted by the grammar by construction of `step`.
fn walk(g: &Grammar, seed: u64, steps: usize) -> String {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678_9ABC_DEF1);
    let mut next = move || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) as usize
    };
    let alpha = alphabet();
    let hot: Vec<u8> = b"\n</>parameter".to_vec();
    let mut st = g.start();
    let mut out: Vec<u8> = Vec::new();
    for _ in 0..steps {
        if Grammar::is_complete(&st) && next() % 3 == 0 {
            break;
        }
        let allowed = g.allowed(&st);
        let pool: Vec<u8> = if next() % 3 == 0 { hot.iter().copied().filter(|b| allowed.contains(*b)).collect() } else { Vec::new() };
        let pool = if pool.is_empty() { alpha.iter().copied().filter(|b| allowed.contains(*b)).collect::<Vec<u8>>() } else { pool };
        if pool.is_empty() {
            break;
        }
        let b = pool[next() % pool.len()];
        st = g.step(&st, b);
        out.push(b);
    }
    out.extend(shortest_completion(g, st));
    assert!(g.matches(&out), "the walk must end in a complete state");
    String::from_utf8(out).expect("printable ASCII and newlines")
}

/// The arguments the parser read must have the type the schema of `f` says.
fn check_typed(o: &crate::tools::Outcome) {
    for c in &o.calls {
        let v: Value = serde_json::from_str(&c.arguments).unwrap();
        let obj = v.as_object().unwrap();
        if c.name == "f" {
            assert!(obj.contains_key("s"), "the required parameter is missing: {}", c.arguments);
        } else {
            assert!(obj.is_empty(), "{}", c.arguments);
        }
        for (k, x) in obj {
            let ok = match k.as_str() {
                "s" => x.is_string(),
                "t" => x == "red" || x == "green",
                "n" => x.is_number(),
                "b" => x.is_boolean(),
                "e" => x == "c" || x == "f",
                "m" => x.is_string() || x.is_null(),
                "o" => x.as_object().is_some_and(|m| m.len() == 1 && m.get("k").is_some_and(Value::is_string)),
                "a" => x.as_array().is_some_and(|a| a.len() <= 3 && a.iter().all(Value::is_number)),
                _ => false,
            };
            assert!(ok, "parameter {k} read as {x} in {}", c.arguments);
        }
    }
}

#[test]
fn generated_calls_are_read_back_by_the_parser() {
    for max in [1usize, 3] {
        let g = build(max);
        let mut seen_f = 0;
        let mut distinct = HashSet::new();
        for seed in 0..40u64 {
            let text = walk(&g, seed, 25 + (seed as usize % 7) * 20);
            let o = parsed(&text);
            assert!(o.calls.len() <= max);
            check_typed(&o);
            seen_f += o.calls.iter().filter(|c| c.name == "f").count();
            distinct.insert(text);
        }
        assert!(seen_f > 0 && distinct.len() > 10, "the walks must reach `f` and differ ({seen_f}, {})", distinct.len());
    }
}
