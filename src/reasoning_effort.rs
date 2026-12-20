//! A21: the reasoning effort of gpt-oss (Harmony). The chat template of the file writes `Reasoning: <effort>` into the system message
//! (`reasoning_effort` variable, default `medium`; `native/gptoss/harmony.rs`). Before 0.8.6 the own engine always wrote `medium`. Now the effort
//! comes from the request (`reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort`, the Ollama `think` level) or from
//! the setting `reasoning_effort` (default `medium`, so nothing changes for anyone who does not touch it). Only gpt-oss reads it; every other
//! model ignores it (the prompt is the same bytes as before). Anthropic's `thinking.budget_tokens` becomes a level in `anthropic.rs`
//! through [`of_budget`] (A27-E7); it is written into the chat body, so it reaches only the models that read the level.

use serde_json::Value;

/// The three levels the gpt-oss template knows.
pub(crate) const LEVELS: [&str; 3] = ["low", "medium", "high"];

/// Spellings of other APIs that mean "no override here" (they only act on the thinking switch, `openai::parse_enable_thinking`).
const NO_OVERRIDE: [&str; 5] = ["none", "off", "disabled", "minimal", "xhigh"];

/// The level an Anthropic `thinking.budget_tokens` asks for: up to 4096 tokens = `low`, up to 16384 = `medium`, more = `high`. The
/// thresholds are a choice (the levels of the model are words, not token counts), not a measurement.
pub(crate) fn of_budget(tokens: u64) -> &'static str {
    let strict = u64::from(crate::imagegen::loadclock::plant(2));
    if tokens <= 4096 - strict {
        "low"
    } else if tokens <= 16384 - strict {
        "medium"
    } else {
        "high"
    }
}

/// Planted defects (CLAUDE.md principle 3; `BURITI_PLANT_A21_EFFORT=<n>`), always false outside the tests.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A21_EFFORT").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

/// The level a request asks for. `Ok(None)` = the request says nothing about the level (use the setting). Looked up in this order, the first key
/// that is present and not `null` decides: `chat_template_kwargs.reasoning_effort` (what llama-server takes), `reasoning_effort` (OpenAI),
/// `reasoning.effort` (OpenAI Responses, OpenRouter). `low`, `medium` and `high` (any case) are levels; `none`, `off`, `disabled`, `minimal`
/// and `xhigh` are valid for the thinking switch and leave the level alone; anything else is an error (English, `/v1` errors do not use `tm()`).
pub(crate) fn parse_request(v: &Value) -> Result<Option<String>, String> {
    let kwargs = v.get("chat_template_kwargs").and_then(|k| k.get("reasoning_effort"));
    let top = v.get("reasoning_effort");
    let nested = if plant(3) { None } else { v.get("reasoning").and_then(|r| r.get("effort")) };
    let Some(raw) = [kwargs, top, nested].into_iter().flatten().find(|x| !x.is_null()) else {
        return Ok(None);
    };
    let bad = || "`reasoning_effort` must be \"low\", \"medium\" or \"high\".".to_string();
    let s = raw.as_str().ok_or_else(bad)?.trim().to_ascii_lowercase();
    if LEVELS.contains(&s.as_str()) {
        return Ok(Some(s));
    }
    if NO_OVERRIDE.contains(&s.as_str()) || plant(5) {
        return Ok(None);
    }
    Err(bad())
}

/// The effort a gpt-oss request runs with: the request's level when it has one, else the setting (`low`, `medium`, `high`; anything else, which
/// `Settings::sanitize` never lets through, is `medium`).
pub(crate) fn effective(request: Option<&str>, setting: &str) -> Option<String> {
    let pick = |s: &str| LEVELS.iter().find(|l| **l == s).map(|l| l.to_string());
    let (first, second) = if plant(4) { (setting, request.unwrap_or("")) } else { (request.unwrap_or(""), setting) };
    Some(pick(first).or_else(|| pick(second)).unwrap_or_else(|| "medium".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn p(v: Value) -> Result<Option<String>, String> {
        parse_request(&v)
    }

    #[test]
    fn each_api_spelling_is_read() {
        assert_eq!(p(json!({})), Ok(None));
        assert_eq!(p(json!({ "reasoning_effort": null })), Ok(None));
        for l in LEVELS {
            assert_eq!(p(json!({ "reasoning_effort": l })), Ok(Some(l.to_string())), "chat completions {l}");
            assert_eq!(p(json!({ "reasoning": { "effort": l } })), Ok(Some(l.to_string())), "Responses / OpenRouter {l}");
            assert_eq!(p(json!({ "chat_template_kwargs": { "reasoning_effort": l } })), Ok(Some(l.to_string())), "llama-server kwargs {l}");
        }
        assert_eq!(p(json!({ "reasoning_effort": " HIGH " })), Ok(Some("high".to_string())), "case and spaces");
        // priority: kwargs, then the top-level key, then reasoning.effort
        assert_eq!(p(json!({ "chat_template_kwargs": { "reasoning_effort": "low" }, "reasoning_effort": "high", "reasoning": { "effort": "medium" } })), Ok(Some("low".to_string())));
        assert_eq!(p(json!({ "reasoning_effort": "high", "reasoning": { "effort": "low" } })), Ok(Some("high".to_string())));
        // this parser does not read the Anthropic thinking budget (`anthropic.rs` turns it into `reasoning_effort` before)
        assert_eq!(p(json!({ "thinking": { "type": "enabled", "budget_tokens": 20000 } })), Ok(None));
    }

    /// A27-E7. Planted: `BURITI_PLANT_A27_E7=2` moves the thresholds.
    #[test]
    fn a_thinking_budget_becomes_a_level() {
        for (n, want) in [(0, "low"), (1024, "low"), (4096, "low"), (4097, "medium"), (10_000, "medium"), (16_384, "medium"), (16_385, "high"), (32_000, "high"), (u64::MAX, "high")] {
            assert_eq!(of_budget(n), want, "{n}");
        }
    }

    #[test]
    fn spellings_that_only_switch_thinking_leave_the_level_alone() {
        for e in ["none", "off", "disabled", "minimal", "xhigh", "None"] {
            assert_eq!(p(json!({ "reasoning_effort": e })), Ok(None), "{e}");
        }
    }

    #[test]
    fn an_invalid_value_is_refused_in_english() {
        for bad in [json!("banana"), json!(""), json!(3), json!(true), json!(["low"])] {
            let e = p(json!({ "reasoning_effort": bad })).unwrap_err();
            assert!(e.contains("reasoning_effort") && e.contains("\"low\", \"medium\" or \"high\""), "{bad}: {e}");
        }
        assert!(p(json!({ "reasoning": { "effort": "turbo" } })).is_err());
        assert!(p(json!({ "chat_template_kwargs": { "reasoning_effort": 1 } })).is_err());
    }

    #[test]
    fn the_request_wins_over_the_setting_and_the_default_is_medium() {
        assert_eq!(effective(None, "medium").as_deref(), Some("medium"));
        assert_eq!(effective(None, "high").as_deref(), Some("high"));
        assert_eq!(effective(Some("low"), "high").as_deref(), Some("low"));
        assert_eq!(effective(Some("high"), "low").as_deref(), Some("high"));
        assert_eq!(effective(None, "weird").as_deref(), Some("medium"));
    }

    #[test]
    fn the_sampling_options_carry_the_request_level() {
        let s = crate::openai::parse_sampling(&json!({ "reasoning_effort": "low" }));
        assert_eq!(s.reasoning_effort.as_deref(), Some("low"));
        // "none" switches thinking off and sets no level
        let s = crate::openai::parse_sampling(&json!({ "reasoning_effort": "none" }));
        assert_eq!((s.reasoning_effort, s.enable_thinking), (None, Some(false)));
    }

    #[test]
    fn the_responses_api_carries_reasoning_effort_into_the_chat_body() {
        let conv = |extra: Value| {
            let mut b = json!({ "input": "x" });
            b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            crate::responses::convert(&b, &b.to_string())
        };
        let c = conv(json!({ "reasoning": { "effort": "high" } })).unwrap();
        assert_eq!(c.chat["reasoning_effort"], "high");
        assert!(conv(json!({ "reasoning": { "effort": "banana" } })).unwrap_err().contains("reasoning_effort"));
        assert!(conv(json!({ "reasoning": { "summary": "auto" } })).is_err(), "summary stays refused");
        assert!(conv(json!({ "reasoning": null })).is_ok());
        assert!(conv(json!({})).unwrap().chat.get("reasoning_effort").is_none());
    }
}
