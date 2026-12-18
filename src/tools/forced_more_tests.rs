//! Tests of `forced_more.rs` (forced `tool_choice` for the Mistral family, Granite 3, DeepSeek-R1-0528 and GigaChat). Planted bugs
//! (`BURITI_PLANT_A19_FORCE=1..7`, see `plant`; one value per process, run from the compiled test executable) and the test that must FAIL under each:
//! 1 (list not closed): `accepts_and_rejects_by_hand`, `walks_are_read_back_by_the_parsers`; 2 (no `[ARGS]`): the same two; 3 (no `calls_end`): the same two;
//! 4 (`"parameters"` for GigaChat): the same two; 5 (`[ARGS]` missing from the trie whitelist): `the_trie_lets_a_grammar_write_exactly_the_markers`;
//! 6 (`max_calls` ignored): `call_counts_follow_the_request`; 7 (an id of 8 characters): `accepts_and_rejects_by_hand`.

use std::collections::{HashSet, VecDeque};
use std::sync::Arc;

use serde_json::{json, Value};

use super::*;
use crate::grammar::{Constraint, Stack, TokenTrie};
use crate::tools::deepseek::{CALLS_BEGIN, CALLS_END, CALL_BEGIN, CALL_END, FUNCTION_CALL, SEP};
use crate::tools::fam3::Kind as K3;
use crate::tools::{parse_output, plan, ToolChoice, ToolFormat, ToolSupport};

fn body_with(extra: Value) -> Value {
    let mut b = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": [
        { "type": "function", "function": { "name": "get_weather", "description": "w", "parameters": { "type": "object", "properties": { "city": { "type": "string" }, "unit": { "enum": ["c", "f"] } }, "required": ["city"] } } },
        { "type": "function", "function": { "name": "now" } },
    ] });
    b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    b
}

fn format_of(layout: Layout) -> ToolFormat {
    match layout {
        Layout::MistralJson => ToolFormat::Mistral { kind: mistral::Kind::Json },
        Layout::MistralArgs => ToolFormat::Mistral { kind: mistral::Kind::Args },
        Layout::Granite3 => ToolFormat::Json3 { kind: K3::Granite3, schemas: vec![] },
        Layout::DeepSeek => ToolFormat::DeepSeek { schemas: vec![] },
        Layout::GigaChat => ToolFormat::GigaChat { schemas: vec![] },
    }
}

const ALL: [Layout; 5] = [Layout::MistralJson, Layout::MistralArgs, Layout::Granite3, Layout::DeepSeek, Layout::GigaChat];

/// The plan of the request (fills in the schemas the parser validates against) and the grammar `forced::grammar` builds for it.
fn built(layout: Layout, choice: ToolChoice, extra: Value) -> (crate::tools::Plan, Arc<Grammar>) {
    let b = body_with(extra);
    let p = plan(&b, b.to_string().as_bytes(), &ToolSupport::Yes(format_of(layout))).unwrap();
    let offered: Vec<String> = match &choice {
        ToolChoice::Named(n) => vec![n.clone()],
        _ => p.offered.clone(),
    };
    let g = crate::forced::grammar(&b, &p.fmt, &offered, &choice).unwrap().expect("a forced grammar");
    (p, g)
}

fn read(p: &crate::tools::Plan, text: &str) -> crate::tools::Outcome {
    let mut n = 0;
    parse_output(&p.fmt, text, &p.offered, &mut || {
        n += 1;
        format!("call_{n}")
    })
}

/// One call of `name` with `args` (a JSON text) in the layout.
fn call(layout: Layout, name: &str, args: &str, id: &str) -> String {
    match layout {
        Layout::MistralJson => format!("{{\"name\": \"{name}\", \"arguments\": {args}, \"id\": \"{id}\"}}"),
        Layout::Granite3 => format!("{{\"name\": \"{name}\", \"arguments\": {args}}}"),
        Layout::MistralArgs => format!("[TOOL_CALLS]{name}[ARGS]{args}"),
        Layout::DeepSeek => format!("{CALL_BEGIN}function{SEP}{name}\n```json\n{args}\n```{CALL_END}"),
        Layout::GigaChat => format!("{FUNCTION_CALL}{{\"name\": \"{name}\", \"arguments\": {args}}}"),
    }
}

/// The whole answer for these calls.
fn answer(layout: Layout, calls: &[(&str, &str)]) -> String {
    let items: Vec<String> = calls.iter().map(|(n, a)| call(layout, n, a, "abc123XYZ")).collect();
    match layout {
        Layout::MistralJson => format!("[TOOL_CALLS][{}]", items.join(", ")),
        Layout::Granite3 => format!("<|tool_call|>[{}]", items.join(", ")),
        Layout::MistralArgs | Layout::GigaChat => items.concat(),
        Layout::DeepSeek => format!("{CALLS_BEGIN}{}{CALLS_END}", items.join("\n")),
    }
}

#[test]
fn accepts_and_rejects_by_hand() {
    for layout in ALL {
        let (p, g) = built(layout, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
        let ok = |s: &str| assert!(g.matches(s.as_bytes()), "{layout:?} must match: {s:?}");
        let no = |s: &str| assert!(!g.matches(s.as_bytes()), "{layout:?} must NOT match: {s:?}");
        let a = answer(layout, &[("get_weather", "{\"city\":\"Paris\"}")]);
        ok(&a);
        ok(&answer(layout, &[("get_weather", "{\"city\": \"Paris\", \"unit\": \"c\"}")]));
        ok(&answer(layout, &[("now", "{}")]));
        no("It is sunny.");
        no("");
        no(&format!("Sure. {a}"));
        no(&format!("{a} done"));
        no(&answer(layout, &[("get_weather", "{}")])); // required argument missing
        no(&answer(layout, &[("get_weather", "{\"city\":3}")]));
        no(&answer(layout, &[("get_weather", "{\"city\":\"x\",\"unit\":\"k\"}")]));
        no(&answer(layout, &[("get_weather", "{\"city\":\"x\",\"extra\":1}")]));
        no(&answer(layout, &[("delete_all", "{}")]));
        no(&answer(layout, &[("now", "{\"a\":1}")])); // a function without parameters takes none
        // what the grammar accepts the parser reads back, with the arguments compact
        let o = read(&p, &a);
        assert!(o.error.is_none() && o.content.is_none(), "{layout:?}: {o:?}");
        assert_eq!(o.calls.len(), 1, "{layout:?}");
        assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), ("get_weather", "{\"city\":\"Paris\"}"), "{layout:?}");
        // several calls (the request said `parallel_tool_calls: true`)
        let two = answer(layout, &[("get_weather", "{\"city\":\"A\"}"), ("now", "{}")]);
        if layout == Layout::GigaChat {
            no(&two); // the template writes ONE call per message
        } else {
            ok(&two);
            let o = read(&p, &two);
            assert!(o.error.is_none(), "{layout:?}: {o:?}");
            assert_eq!(o.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "now"], "{layout:?}");
        }
    }
    // layout details
    let (_, g) = built(Layout::MistralJson, ToolChoice::Required, json!({}));
    for bad in [
        "[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}}]",                                 // the id is mandatory
        "[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}, \"id\": \"abc12345\"}]",           // 8 characters
        "[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}, \"id\": \"abc1234567\"}]",         // 10 characters
        "[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}, \"id\": \"abc-12345\"}]",          // not alphanumeric
        "[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}, \"id\": \"abc123456\"}",           // list not closed
    ] {
        assert!(!g.matches(bad.as_bytes()), "{bad}");
    }
    assert!(g.matches(b"[TOOL_CALLS][{\"name\": \"now\", \"arguments\": {}, \"id\": \"abc123456\"}]"));
    let (_, g) = built(Layout::MistralArgs, ToolChoice::Required, json!({}));
    assert!(!g.matches(b"[TOOL_CALLS]now{}") && !g.matches(b"[TOOL_CALLS]now[ARGS]") && g.matches(b"[TOOL_CALLS]now[ARGS]{}"));
    let (_, g) = built(Layout::DeepSeek, ToolChoice::Required, json!({}));
    let good = answer(Layout::DeepSeek, &[("now", "{}")]);
    assert!(g.matches(good.as_bytes()));
    assert!(!g.matches(good.strip_suffix(CALLS_END).unwrap().as_bytes()), "the block must be closed");
    assert!(!g.matches(good.replace("function", "func").as_bytes()));
    let (_, g) = built(Layout::GigaChat, ToolChoice::Required, json!({}));
    assert!(!g.matches(format!("{FUNCTION_CALL}{{\"name\": \"now\", \"parameters\": {{}}}}").as_bytes()));
    assert!(g.matches(format!("{FUNCTION_CALL}{{\"name\": \"now\", \"arguments\": {{}}}}").as_bytes()));
}

#[test]
fn call_counts_follow_the_request() {
    for layout in ALL {
        let one = ("get_weather", "{\"city\":\"x\"}");
        let n = |k: usize| answer(layout, &vec![one; k]);
        // without saying anything, or non-parallel: one call
        for extra in [json!({}), json!({ "parallel_tool_calls": false })] {
            let (_, g) = built(layout, ToolChoice::Required, extra);
            assert!(g.matches(n(1).as_bytes()) && !g.matches(n(2).as_bytes()), "{layout:?}");
        }
        // a named function is called once even when parallel calls are allowed
        let (_, g) = built(layout, ToolChoice::Named("get_weather".into()), json!({ "parallel_tool_calls": true }));
        assert!(g.matches(n(1).as_bytes()) && !g.matches(n(2).as_bytes()), "{layout:?}");
        assert!(!g.matches(answer(layout, &[("now", "{}")]).as_bytes()), "only the named function");
        // parallel: up to the cap (GigaChat writes one call per message)
        let (_, g) = built(layout, ToolChoice::Required, json!({ "parallel_tool_calls": true }));
        if layout == Layout::GigaChat {
            assert!(g.matches(n(1).as_bytes()) && !g.matches(n(2).as_bytes()));
        } else {
            assert!(g.matches(n(8).as_bytes()), "{layout:?}");
            assert!(!g.matches(n(9).as_bytes()), "{layout:?}");
        }
    }
}

// ------------------------------------------------------------------ deterministic walks over the grammar

/// Printable ASCII (no backslash) and newline first; the high bytes only where the grammar has nothing else (the multi-byte characters of the
/// DeepSeek markers).
fn pick(allowed: &ByteSet, r: usize) -> Option<u8> {
    let ascii: Vec<u8> = std::iter::once(b'\n').chain((0x20u8..=0x7e).filter(|b| *b != b'\\')).filter(|b| allowed.contains(*b)).collect();
    if !ascii.is_empty() {
        return Some(ascii[r % ascii.len()]);
    }
    let high: Vec<u8> = (0x80u8..=0xff).filter(|b| allowed.contains(*b)).collect();
    if high.is_empty() {
        None
    } else {
        Some(high[r % high.len()])
    }
}

/// The shortest continuation that completes the grammar from `st`.
fn shortest_completion(g: &Grammar, st: Vec<Stack>) -> Vec<u8> {
    if Grammar::is_complete(&st) {
        return Vec::new();
    }
    let alpha: Vec<u8> = std::iter::once(b'\n').chain((0x20u8..=0xff).filter(|b| *b != b'\\')).collect();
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
    String::from_utf8(out).expect("ASCII, newlines and the characters of the markers")
}

#[test]
fn walks_are_read_back_by_the_parsers() {
    for layout in ALL {
        for max in [1usize, 3] {
            let extra = if max > 1 { json!({ "parallel_tool_calls": true }) } else { json!({}) };
            let (p, g) = built(layout, ToolChoice::Required, extra);
            let mut seen_weather = 0;
            let mut distinct = HashSet::new();
            for seed in 0..30u64 {
                let text = walk(&g, seed, 30 + (seed as usize % 7) * 25);
                let o = read(&p, &text);
                assert!(o.error.is_none(), "{layout:?}: {o:?} for {text:?}");
                assert!(o.content.is_none(), "{layout:?}: nothing but the call: {text:?}");
                // `parallel_tool_calls: true` lets the grammar repeat up to crate::forced::MAX_CALLS (not up to the `max` of this loop)
                let cap = if layout == Layout::GigaChat || max == 1 { 1 } else { crate::forced::MAX_CALLS };
                assert!(!o.calls.is_empty() && o.calls.len() <= cap, "{layout:?}: {} calls in {text:?}", o.calls.len());
                for c in &o.calls {
                    let v: Value = serde_json::from_str(&c.arguments).unwrap();
                    let obj = v.as_object().unwrap();
                    if c.name == "get_weather" {
                        seen_weather += 1;
                        assert!(obj.get("city").is_some_and(Value::is_string), "{}", c.arguments);
                        assert!(obj.get("unit").is_none_or(|u| u == "c" || u == "f"), "{}", c.arguments);
                        assert!(obj.keys().all(|k| k == "city" || k == "unit"), "{}", c.arguments);
                    } else {
                        assert_eq!(c.name, "now");
                        assert!(obj.is_empty(), "{}", c.arguments);
                    }
                }
                distinct.insert(text);
            }
            assert!(seen_weather > 0 && distinct.len() > 5, "{layout:?}: the walks must reach get_weather and differ ({seen_weather}, {})", distinct.len());
        }
    }
}

// ------------------------------------------------------------------ the trie, the refusals

#[test]
fn the_trie_lets_a_grammar_write_exactly_the_markers() {
    for m in ["[TOOL_CALLS]", "[ARGS]", "<|tool_call|>", "<|function_call|>", CALLS_BEGIN, CALLS_END, CALL_BEGIN, CALL_END, SEP] {
        assert!(is_marker(m.as_bytes()), "{m}");
    }
    for no in ["", "hello", "[TOOL_CALLS", "[tool_calls]", "<|im_end|>", "<|end_of_text|>", "[INST]"] {
        assert!(!is_marker(no.as_bytes()), "{no}");
    }
    // a toy vocabulary: ids 0..=255 are the single bytes, 256 is the special token `[TOOL_CALLS]`, 257 another special token
    let specials: [&[u8]; 2] = [b"[TOOL_CALLS]", b"<|other|>"];
    let trie = Arc::new(TokenTrie::build(258, |id| if id < 256 { Some(vec![id as u8]) } else { Some(specials[(id - 256) as usize].to_vec()).filter(|b| is_marker(b)) }));
    let (_, g) = built(Layout::MistralArgs, ToolChoice::Required, json!({}));
    let mut c = Constraint::new(g, trie, vec![]).unwrap();
    let mut logits = vec![0.0f32; 258];
    assert!(c.mask(&mut logits));
    assert!(logits[256].is_finite(), "the marker token must be allowed where the grammar writes the marker");
    assert!(logits[b'[' as usize].is_finite(), "the same marker spelled with text tokens stays possible");
    assert!(logits[257] == f32::NEG_INFINITY, "a special token that is not a marker is never allowed");
    assert!(logits[b'x' as usize] == f32::NEG_INFINITY);
    // after the marker the grammar wants a function name, not the marker again
    assert!(c.accept(b"[TOOL_CALLS]"));
    let mut logits = vec![0.0f32; 258];
    assert!(c.mask(&mut logits));
    assert!(logits[256] == f32::NEG_INFINITY && logits[b'n' as usize].is_finite());
}

#[test]
fn the_formats_that_stay_refused_say_so_and_unsupported_schemas_name_the_function() {
    let b = body_with(json!({}));
    for f in [ToolFormat::Harmony { schemas: vec![] }, ToolFormat::Gemma4 { schemas: vec![] }, ToolFormat::MiniCpm { schemas: vec![] }, ToolFormat::GlmXml { schemas: vec![] }] {
        let e = crate::forced::grammar(&b, &f, &["now".to_string()], &ToolChoice::Required).err().expect("refused");
        assert!(e.contains("cannot be enforced") && e.contains("auto"), "{e}");
    }
    for layout in ALL {
        let bad = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": [{ "type": "function", "function": { "name": "f", "parameters": { "type": "object", "properties": { "a": { "type": "string", "pattern": "^x" } } } } }] });
        let e = crate::forced::grammar(&bad, &format_of(layout), &["f".to_string()], &ToolChoice::Required).err().expect("refused");
        assert!(e.contains("cannot be enforced") && e.contains("`f`"), "{layout:?}: {e}");
    }
    // a name the call format cannot write
    assert!(grammar_for_calls(Layout::DeepSeek, &[("a b", &Value::Null)], 1).is_err());
}
