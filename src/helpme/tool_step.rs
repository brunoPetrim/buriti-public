//! The "tool round trip" step of the battery (0.8.5): for a model whose own engine reports tool support (`ToolSupport::Yes`), ONE `tools`
//! request (a function `get_weather(city)`, the user text "What is the weather in Paris? Use the tool."), greedy, thinking off where the
//! template allows it. It passes when the answer is exactly one call of that function with a `city` argument that contains "Paris" (any
//! case). The call is then answered with a `tool` message and the second turn passes when the model answers with plain, non-empty text
//! that contains no call.
//!
//! Two layers: the JUDGEMENT is pure (`judge_turns`, `judge_tool_step`, `judge_api_turns`: no model, no network, tested with fixed texts)
//! and the STEP (`run`) only talks to the program's own `/v1/chat/completions` over loopback, like every other step. A model without tool
//! support (and every model on the GPU or llama.cpp engines, which report none) is shown as SKIPPED "not applicable", never as a failure.
//! A wrong answer is a FINDING (a small model may still get the format wrong: that is information about the model or the template, not a
//! crash); a transport error is a FAIL.

use serde_json::{json, Value};

use super::{
    report::Status,
    steps::{clip, is_stop, Ctx, Target, CHAT_TIMEOUT},
};
use crate::tools::{self, Call, ToolFormat, ToolSupport};

pub const TOOL_NAME: &str = "get_weather";
pub const USER_TEXT: &str = "What is the weather in Paris? Use the tool.";
/// What the tool "returns" in the second turn.
pub const TOOL_RESULT: &str = "{\"city\":\"Paris\",\"temperature_c\":18,\"sky\":\"cloudy\"}";

/// Test-only: `BURITI_PLANT_BATTERY=<n>` plants defect `n` in the judgement, to prove the tests reprove it (1 = the `city` argument is not
/// checked, 2 = two calls are accepted, 3 = a second turn that calls again is accepted, 4 = an empty second turn is accepted, 5 = a call to
/// another function is accepted, 6 = the match of "Paris" is case sensitive). Never true outside tests.
fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_BATTERY").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Pass(String),
    Fail(String),
}

/// What one answer of the model came to: the valid calls, the validation error of a call that did not parse, the plain text.
#[derive(Clone, Debug, Default)]
pub struct Turn {
    pub calls: Vec<Call>,
    pub error: Option<String>,
    pub text: String,
}

/// The generated text read as the model's call format (the parser of `/v1`), offering only `get_weather`.
pub fn turn_from_text(text: &str, fmt: &ToolFormat) -> Turn {
    let offered = vec![TOOL_NAME.to_string()];
    let mut n = 0u32;
    let mut mk = || {
        n += 1;
        format!("call_{n}")
    };
    let o = tools::parse_output(fmt, text, &offered, &mut mk);
    Turn { calls: o.calls, error: o.error, text: o.content.unwrap_or_default() }
}

/// The answer of `/v1/chat/completions` (not streamed) read as a turn: `message.tool_calls`, `buriti_tool_call_error` and `message.content`.
pub fn turn_from_api(resp: &Value) -> Turn {
    let m = &resp["choices"][0]["message"];
    let calls = m["tool_calls"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|c| Call {
                    id: c["id"].as_str().unwrap_or("").to_string(),
                    name: c["function"]["name"].as_str().unwrap_or("").to_string(),
                    arguments: c["function"]["arguments"].as_str().unwrap_or("").to_string(),
                })
                .collect()
        })
        .unwrap_or_default();
    Turn { calls, error: resp["buriti_tool_call_error"].as_str().map(str::to_string), text: m["content"].as_str().unwrap_or("").to_string() }
}

/// First turn: exactly one valid call of `get_weather` whose `city` contains "Paris".
fn judge_first(t: &Turn) -> Result<String, String> {
    if let Some(e) = &t.error {
        return Err(format!("the answer looked like a call but did not validate: {}", clip(e, 160)));
    }
    if t.calls.is_empty() {
        return Err(format!("no call: the model answered with text (\"{}\")", clip(&t.text, 60)));
    }
    if t.calls.len() != 1 && !plant(2) {
        return Err(format!("{} calls instead of exactly one", t.calls.len()));
    }
    let c = &t.calls[0];
    if c.name != TOOL_NAME && !plant(5) {
        return Err(format!("a call to `{}` instead of `{TOOL_NAME}`", clip(&c.name, 40)));
    }
    let args: Value = serde_json::from_str(&c.arguments).map_err(|_| "the call arguments are not a JSON object".to_string())?;
    let city = args.get("city").and_then(Value::as_str);
    if plant(1) {
        return Ok(format!("{TOOL_NAME}({})", clip(&c.arguments, 60)));
    }
    let Some(city) = city else {
        return Err("the call has no `city` argument that is a text".to_string());
    };
    let has_paris = if plant(6) { city.contains("Paris") } else { city.to_lowercase().contains("paris") };
    if !has_paris {
        return Err(format!("the `city` argument is \"{}\", not Paris", clip(city, 40)));
    }
    Ok(format!("{TOOL_NAME}(city=\"{}\")", clip(city, 40)))
}

/// Second turn: plain text, not empty, no call (valid or not).
fn judge_second(t: &Turn) -> Result<usize, String> {
    if !t.calls.is_empty() && !plant(3) {
        return Err("the second turn called a function again instead of answering".to_string());
    }
    if let Some(e) = &t.error {
        if !plant(3) {
            return Err(format!("the second turn contains a call that did not validate: {}", clip(e, 120)));
        }
    }
    let n = t.text.trim().chars().count();
    if n == 0 && !plant(4) {
        return Err("the second turn is empty".to_string());
    }
    Ok(n)
}

/// The judgement over two parsed turns.
pub fn judge_turns(t1: &Turn, t2: &Turn) -> Verdict {
    let call = match judge_first(t1) {
        Ok(c) => c,
        Err(e) => return Verdict::Fail(format!("first turn: {e}")),
    };
    match judge_second(t2) {
        Ok(n) => Verdict::Pass(format!("called {call}; after the tool result it answered in plain text ({n} characters)")),
        Err(e) => Verdict::Fail(format!("first turn ok ({call}), but {e}")),
    }
}

/// The judgement over the two generated TEXTS, read as the format `fmt` of the model (for `QwenXml`, `Qwen4Xml` and `XmlChat` the `fmt`
/// must carry the tool schemas: take it from `prepared_format`).
pub fn judge_tool_step(text_turn1: &str, text_turn2: &str, fmt: &ToolFormat) -> Verdict {
    judge_turns(&turn_from_text(text_turn1, fmt), &turn_from_text(text_turn2, fmt))
}

/// The judgement over the two answers of the program's API (what the step really gets).
pub fn judge_api_turns(resp1: &Value, resp2: &Value) -> Verdict {
    judge_turns(&turn_from_api(resp1), &turn_from_api(resp2))
}

/// The tool list of the request.
pub fn tools_def() -> Value {
    json!([{ "type": "function", "function": {
        "name": TOOL_NAME,
        "description": "Get the current weather in a city.",
        "parameters": { "type": "object", "properties": { "city": { "type": "string", "description": "The name of the city" } }, "required": ["city"] }
    } }])
}

/// Greedy, no thinking where the template has the switch (other models ignore it).
fn base_body(messages: Value) -> Value {
    json!({
        "messages": messages,
        "tools": tools_def(),
        "temperature": 0,
        "max_tokens": 400,
        "stream": false,
        "chat_template_kwargs": { "enable_thinking": false }
    })
}

pub fn first_body() -> Value {
    base_body(json!([{ "role": "user", "content": USER_TEXT }]))
}

/// The second request: the user text, the model's own call message, and the tool result. `None` when the first answer carried no call id.
pub fn second_body(first_resp: &Value) -> Option<Value> {
    let m = &first_resp["choices"][0]["message"];
    let calls = m["tool_calls"].as_array().filter(|a| !a.is_empty())?;
    let id = calls[0]["id"].as_str()?.to_string();
    Some(base_body(json!([
        { "role": "user", "content": USER_TEXT },
        { "role": "assistant", "content": m["content"].clone(), "tool_calls": calls },
        { "role": "tool", "tool_call_id": id, "content": TOOL_RESULT },
    ])))
}

/// The format of a model with the schemas of `get_weather` filled in (what the parser needs for the XML formats), by the same `plan` the
/// server uses. `Err` = the model has no tool support (the reason).
pub fn prepared_format(support: &ToolSupport) -> Result<ToolFormat, String> {
    let body = first_body();
    tools::plan(&body, body.to_string().as_bytes(), support).map(|p| p.fmt)
}

/// Runs the step on the model that is loaded now (called by `steps::model::run_model`). Returns true when the job was stopped.
pub async fn run(ctx: &Ctx, me: &Target, group: Option<&str>) -> bool {
    let j = &ctx.job;
    const NAME: &str = "tool round trip";
    let support = crate::server::active(&ctx.st).await.tool_support();
    if !matches!(support, ToolSupport::Yes(_) | ToolSupport::Generic(_)) {
        j.item("models", Status::Skipped, NAME, "not applicable: this model has no tool calling in the own engine (its chat template has none, or the engine is not the own engine)", group);
        return false;
    }
    let r1 = match ctx.post(me, "/v1/chat/completions", first_body(), CHAT_TIMEOUT).await {
        Ok(r) => r,
        Err(e) if is_stop(&e) => return true,
        Err(e) => {
            j.item("models", Status::Fail, NAME, &format!("the first request failed: {}", clip(&e, 160)), group);
            return false;
        }
    };
    let Some(v1) = r1.json.clone().filter(|_| r1.status == 200) else {
        j.item("models", Status::Fail, NAME, &format!("the first request answered status {}: {}", r1.status, clip(&r1.text, 160)), group);
        return false;
    };
    let t1 = turn_from_api(&v1);
    if let Err(e) = judge_first(&t1) {
        j.item("models", Status::Finding, NAME, &format!("first turn: {e}"), group);
        return false;
    }
    let Some(body2) = second_body(&v1) else {
        j.item("models", Status::Finding, NAME, "first turn: the call came back without an id, so the tool result could not be sent back", group);
        return false;
    };
    let r2 = match ctx.post(me, "/v1/chat/completions", body2, CHAT_TIMEOUT).await {
        Ok(r) => r,
        Err(e) if is_stop(&e) => return true,
        Err(e) => {
            j.item("models", Status::Fail, NAME, &format!("the second request failed: {}", clip(&e, 160)), group);
            return false;
        }
    };
    let Some(v2) = r2.json.clone().filter(|_| r2.status == 200) else {
        j.item("models", Status::Fail, NAME, &format!("the second request answered status {}: {}", r2.status, clip(&r2.text, 160)), group);
        return false;
    };
    match judge_api_turns(&v1, &v2) {
        Verdict::Pass(d) => j.item("models", Status::Pass, NAME, &d, group),
        Verdict::Fail(d) => j.item("models", Status::Finding, NAME, &d, group),
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hermes() -> ToolFormat {
        ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None }
    }
    fn call(args: &str) -> String {
        format!("<tool_call>\n{{\"name\": \"get_weather\", \"arguments\": {args}}}\n</tool_call>")
    }
    const GOOD1: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
    const GOOD2: &str = "It is 18 degrees and cloudy in Paris.";

    fn is_pass(v: &Verdict) -> bool {
        matches!(v, Verdict::Pass(_))
    }
    fn fails_with(v: &Verdict, part: &str) -> bool {
        matches!(v, Verdict::Fail(m) if m.contains(part))
    }

    /// Fails with `BURITI_PLANT_BATTERY=1..6` (see `plant`): each planted defect makes at least one of these checks wrong.
    #[test]
    fn a_correct_round_trip_passes() {
        assert!(is_pass(&judge_tool_step(GOOD1, GOOD2, &hermes())));
        // other spellings of the city that contain Paris
        assert!(is_pass(&judge_tool_step(&call("{\"city\": \"paris\"}"), GOOD2, &hermes())));
        assert!(is_pass(&judge_tool_step(&call("{\"city\": \"PARIS, France\"}"), GOOD2, &hermes())));
        // text before the call does not matter, one call is one call
        assert!(is_pass(&judge_tool_step(&format!("I will check.\n{GOOD1}"), GOOD2, &hermes())));
    }

    #[test]
    fn no_call_fails() {
        let v = judge_tool_step("The weather in Paris is usually mild.", GOOD2, &hermes());
        assert!(fails_with(&v, "no call"), "{v:?}");
    }

    #[test]
    fn two_calls_fail() {
        let two = format!("{GOOD1}\n{GOOD1}");
        let v = judge_tool_step(&two, GOOD2, &hermes());
        assert!(fails_with(&v, "2 calls"), "{v:?}");
    }

    #[test]
    fn a_call_to_another_function_fails() {
        let other = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";
        let v = judge_tool_step(other, GOOD2, &hermes());
        assert!(matches!(v, Verdict::Fail(_)), "{v:?}");
        // the same at the level of the parsed turn (the parser itself refuses an unoffered name, so build the turn by hand)
        let t = Turn { calls: vec![Call { id: "c".into(), name: "get_time".into(), arguments: "{\"city\":\"Paris\"}".into() }], error: None, text: String::new() };
        let v = judge_turns(&t, &Turn { text: GOOD2.into(), ..Default::default() });
        assert!(fails_with(&v, "get_time"), "{v:?}");
    }

    #[test]
    fn an_invalid_call_fails() {
        let cut = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": ";
        let v = judge_tool_step(cut, GOOD2, &hermes());
        assert!(fails_with(&v, "did not validate"), "{v:?}");
    }

    #[test]
    fn the_city_must_be_a_text_that_contains_paris() {
        for args in ["{\"city\": \"London\"}", "{}", "{\"city\": 75001}", "{\"town\": \"Paris\"}"] {
            let v = judge_tool_step(&call(args), GOOD2, &hermes());
            assert!(matches!(v, Verdict::Fail(_)), "{args}: {v:?}");
        }
        let v = judge_tool_step(&call("{\"city\": \"London\"}"), GOOD2, &hermes());
        assert!(fails_with(&v, "not Paris"), "{v:?}");
    }

    #[test]
    fn a_second_turn_that_calls_again_fails() {
        let v = judge_tool_step(GOOD1, GOOD1, &hermes());
        assert!(fails_with(&v, "again"), "{v:?}");
        // a second turn with a broken call is not plain text either
        let cut = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": ";
        let v = judge_tool_step(GOOD1, cut, &hermes());
        assert!(matches!(v, Verdict::Fail(_)), "{v:?}");
    }

    #[test]
    fn an_empty_second_turn_fails() {
        for t2 in ["", "   \n  "] {
            let v = judge_tool_step(GOOD1, t2, &hermes());
            assert!(fails_with(&v, "empty"), "{t2:?}: {v:?}");
        }
    }

    #[test]
    fn the_api_answers_are_judged_the_same_way() {
        let r1 = json!({ "choices": [{ "message": { "role": "assistant", "content": null,
            "tool_calls": [{ "id": "call_1", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }] }, "finish_reason": "tool_calls" }] });
        let r2 = json!({ "choices": [{ "message": { "role": "assistant", "content": GOOD2 }, "finish_reason": "stop" }] });
        assert!(is_pass(&judge_api_turns(&r1, &r2)));
        // no call: the error field of a call that did not validate is read too
        let bad = json!({ "choices": [{ "message": { "role": "assistant", "content": "<tool_call>{" } }], "buriti_tool_call_error": "the call is not valid JSON" });
        assert!(fails_with(&judge_api_turns(&bad, &r2), "did not validate"));
        // two calls
        let two = json!({ "choices": [{ "message": { "role": "assistant", "content": null, "tool_calls": [
            { "id": "a", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } },
            { "id": "b", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }] } }] });
        assert!(fails_with(&judge_api_turns(&two, &r2), "2 calls"));
        // second turn calls again
        assert!(fails_with(&judge_api_turns(&r1, &r1), "again"));
        // second turn empty
        let empty = json!({ "choices": [{ "message": { "role": "assistant", "content": "" } }] });
        assert!(fails_with(&judge_api_turns(&r1, &empty), "empty"));
    }

    #[test]
    fn the_requests_have_the_expected_shape() {
        let b1 = first_body();
        assert_eq!(b1["temperature"], 0);
        assert_eq!(b1["stream"], false);
        assert_eq!(b1["tools"][0]["function"]["name"], TOOL_NAME);
        assert_eq!(b1["messages"][0]["content"], USER_TEXT);
        assert_eq!(b1["chat_template_kwargs"]["enable_thinking"], false);
        let r1 = json!({ "choices": [{ "message": { "role": "assistant", "content": null,
            "tool_calls": [{ "id": "call_7", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } }] } }] });
        let b2 = second_body(&r1).unwrap();
        let m = b2["messages"].as_array().unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(m[1]["role"], "assistant");
        assert_eq!(m[1]["tool_calls"][0]["id"], "call_7");
        assert_eq!(m[2]["role"], "tool");
        assert_eq!(m[2]["tool_call_id"], "call_7");
        assert_eq!(m[2]["content"], TOOL_RESULT);
        // no call in the first answer: no second request
        let none = json!({ "choices": [{ "message": { "role": "assistant", "content": "hi" } }] });
        assert!(second_body(&none).is_none());
    }

    #[test]
    fn the_prepared_format_follows_the_support() {
        let ok = prepared_format(&ToolSupport::Yes(hermes()));
        assert!(ok.is_ok(), "{ok:?}");
        let no = prepared_format(&ToolSupport::llama_cpp());
        assert!(no.is_err());
    }
}
