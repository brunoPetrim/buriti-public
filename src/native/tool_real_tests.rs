//! A REAL tool call through the XML chat layouts (D270): the prompt comes from `tools::plan` with the template of the file, the model
//! generates greedily, and the text is read back with `tools::parse_output`. Ignored (needs the file of the model):
//! `BURITI_TEST_MODEL=<granite-4.2-3b-Q4_K_M.gguf or a Qwen3.5 / Ornith file> cargo test --bin buriti tool_call_real -- --ignored --nocapture`
//! Optional: `BURITI_TEST_NGEN` (default 200 new tokens).
use super::*;

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32
}

#[test]
#[ignore]
fn tool_call_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let n_gen: usize = std::env::var("BURITI_TEST_NGEN").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    let raw = r#"{"tools":[{"type":"function","function":{"name":"get_weather","description":"Get the current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city name"},"days":{"type":"integer","description":"How many days"}},"required":["city"]}}}],"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}]}"#;
    let body: serde_json::Value = serde_json::from_str(raw).unwrap();
    let support = m.tok.tool_support();
    println!("TOOL_SUPPORT {support:?}");
    let plan = crate::tools::plan(&body, raw.as_bytes(), &support).expect("the plan");
    // thinking off keeps the answer short; the call itself is what is checked
    let ids = m.tok.chat_prompt_think(&plan.messages, None, false);
    println!("PROMPT {} ids, end {:?}", ids.len(), m.tok.render_all(&ids[ids.len().saturating_sub(12)..]));
    let mut s = m.new_session(ids.len() + n_gen + 8);
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
        i = end;
    }
    let (mut pos, mut out) = (ids.len(), Vec::new());
    for _ in 0..n_gen {
        let next = argmax(&s.logits);
        if m.tok.eos.contains(&next) {
            break;
        }
        out.extend(m.tok.token_bytes(next));
        m.forward(&mut s, next, pos, true);
        pos += 1;
    }
    let text = String::from_utf8_lossy(&out).into_owned();
    println!("GENERATED {text:?}");
    let mut n = 0;
    let outcome = crate::tools::parse_output(&plan.fmt, &text, &plan.offered, &mut || {
        n += 1;
        format!("call_{n}")
    });
    println!("OUTCOME content={:?} error={:?} calls={:?}", outcome.content, outcome.error, outcome.calls.iter().map(|c| (&c.name, &c.arguments)).collect::<Vec<_>>());
    assert!(outcome.error.is_none(), "the call did not validate: {:?}", outcome.error);
    assert_eq!(outcome.calls.len(), 1, "one call expected");
    assert_eq!(outcome.calls[0].name, "get_weather");
    assert!(outcome.calls[0].arguments.to_lowercase().contains("paris"), "the city argument: {}", outcome.calls[0].arguments);
}
