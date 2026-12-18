//! What happens when the conversation does not fit in the context (ROADMAP "Context overflow policy", D234).
//!
//! One place for every chat route (the web chat `/api/chat`, `/v1/chat/completions` and the routes built on it:
//! `/v1/responses`, `/v1/messages`, `/api/chat` of the Ollama format). The setting `context_overflow` chooses:
//!
//! * `window` (default): drop the OLDEST whole turns until the prompt fits. The system prompt(s) and the last turn
//!   (the last user message and what follows it) are never dropped. Before D234 the own engine did the same, one message at a
//!   time and silently; llama.cpp got an error from llama-server.
//! * `middle`: keep the system prompt(s), the FIRST turn and the most recent turns; drop from the second turn on. When even that
//!   does not fit, the first turn goes too (then it is the same as `window`).
//! * `stop`: drop nothing; refuse with `err_ctx_full` (what a client that wants to know gets instead of a silent cut).
//!
//! A turn starts at each `user` message (what comes before the first one, if it is not a system prompt, is a turn of its own);
//! the leading `system` messages are the system prompt. Tokens are counted by the engine's tokenizer when it has one (the own
//! engine: `Engine::count_prompt_tokens`, the real chat template), and estimated otherwise (llama.cpp tokenizes inside its own
//! process: characters / 3.5 plus a few tokens per message; a guess that llama-server still checks).
//!
//! The pure part (`fit`) takes the messages, the budget and a counter; the async part (`prepare`) knows the settings and the engine.
//! Not for requests with images or audio: those keep their old rule (nothing is dropped; the size check refuses what cannot fit).

use std::sync::Arc;

use crate::engine::{ChatMsg, Engine};

/// What to do when the prompt does not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Window,
    Middle,
    Stop,
}

impl Policy {
    /// The setting value; anything unknown is the default.
    pub fn parse(s: &str) -> Policy {
        match s.trim().to_ascii_lowercase().as_str() {
            "middle" => Policy::Middle,
            "stop" => Policy::Stop,
            _ => Policy::Window,
        }
    }
}

/// The normalised setting value (`Settings::sanitize`).
pub fn normalize_setting(s: &str) -> String {
    match Policy::parse(s) {
        Policy::Window => "window",
        Policy::Middle => "middle",
        Policy::Stop => "stop",
    }
    .to_string()
}

/// The result of `fit`.
#[derive(Debug)]
pub struct Fit {
    pub messages: Vec<ChatMsg>,
    /// messages left out
    pub dropped: usize,
    /// the prompt is within the budget (false = even the system prompt and the last turn alone are over it)
    pub fits: bool,
    /// tokens of the original conversation and of what is kept
    pub before: usize,
    pub after: usize,
}

/// The prompt does not fit and the policy is `stop`.
#[derive(Debug, PartialEq)]
pub struct Overflow {
    pub used: usize,
    pub budget: usize,
}

/// Does a leading message with this role belong to the prefix that is never given up? `system` and the internal roles that start with
/// it (`system+tools`, `system+mistral-tools`), `developer` (the system prompt of the o-series, gpt-oss and Gemma 4 formats) and the
/// declarations messages whose internal role does not start with `system` (`harmony+tools`, GigaChat's `function descriptions`):
/// without them a tool-using chat would lose its tool declarations together with the first turn (A19-CTXROLES-1, D286 item 8).
pub fn is_prefix_role(role: &str) -> bool {
    #[cfg(test)]
    {
        if crate::native::model::a19_plant("CTXROLES") == 1 {
            return role == "system"; // the old rule, planted
        }
    }
    role.starts_with("system") || role == "developer" || role == crate::tools::harmony::ROLE_TOOLS || role == crate::tools::deepseek::GIGA_TOOLS_ROLE
}

/// Splits `messages` into (system prefix length, turns as index ranges).
fn turns(messages: &[ChatMsg]) -> (usize, Vec<(usize, usize)>) {
    // the leading system prompt(s), developer message(s) and tool declarations belong to the prefix that is never given up
    let sys = messages.iter().take_while(|m| is_prefix_role(&m.role)).count();
    let mut out: Vec<(usize, usize)> = Vec::new();
    for (i, m) in messages.iter().enumerate().skip(sys) {
        if m.role == "user" || out.is_empty() {
            out.push((i, i + 1));
        } else if let Some(last) = out.last_mut() {
            last.1 = i + 1;
        }
    }
    (sys, out)
}

/// What stays when the turns listed in `gone` (indexes into `turns`) are removed.
fn without(messages: &[ChatMsg], sys: usize, turns: &[(usize, usize)], gone: &[usize]) -> Vec<ChatMsg> {
    let mut out: Vec<ChatMsg> = messages[..sys].to_vec();
    for (k, &(a, b)) in turns.iter().enumerate() {
        if !gone.contains(&k) {
            out.extend_from_slice(&messages[a..b]);
        }
    }
    out
}

/// Applies `policy` so that `count(messages) <= budget`. `count` must grow when messages are added (a prompt of fewer turns is
/// never longer); it is called O(log turns) times, because the tokenizer of the own engine runs over the whole prompt each time.
pub fn fit(messages: &[ChatMsg], policy: Policy, budget: usize, count: &dyn Fn(&[ChatMsg]) -> usize) -> Result<Fit, Overflow> {
    let before = count(messages);
    let within = |n: usize| n <= budget;
    if within(before) {
        return Ok(Fit { messages: messages.to_vec(), dropped: 0, fits: true, before, after: before });
    }
    if policy == Policy::Stop {
        return Err(Overflow { used: before, budget });
    }
    let (sys, ts) = turns(messages);
    // the order in which turns are given up; the last turn is never in it
    let n = ts.len();
    let order: Vec<usize> = if n <= 1 {
        vec![]
    } else {
        match policy {
            Policy::Middle => (1..n - 1).chain(std::iter::once(0)).collect(),
            _ => (0..n - 1).collect(),
        }
    };
    let candidate = |k: usize| {
        without(messages, sys, &ts, &order[..k])
    };
    // the smallest k that fits (binary search; the minimal prompt is k = order.len())
    let (mut lo, mut hi) = (0usize, order.len());
    while lo < hi {
        let mid = (lo + hi) / 2;
        if within(count(&candidate(mid))) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let kept = candidate(lo);
    let after = count(&kept);
    let dropped = messages.len() - kept.len();
    Ok(Fit { messages: kept, dropped, fits: within(after), before, after })
}

/// Tokens of a conversation when the engine cannot count them: characters / 3.5 and 4 tokens of role markers per message.
pub fn estimate(messages: &[ChatMsg]) -> usize {
    messages.iter().map(|m| crate::attach::estimate_tokens(&m.content) + 4).sum::<usize>() + 3
}

/// Room kept for the answer: what the request asks (1024 when it does not say, as the own engine does), at most half the context.
pub fn reserve(ctx: usize, max_tokens: Option<u32>) -> usize {
    (max_tokens.unwrap_or(1024) as usize).clamp(1, (ctx / 2).max(1))
}

/// The messages to send and how many were left out. `Err` is a coded error text (`err_ctx_full` for the `stop` policy,
/// `err_ctx_over` when the system prompt and the last turn alone cannot be sent at all).
pub async fn prepare(engine: &Arc<dyn Engine>, settings: &crate::config::Settings, messages: Vec<ChatMsg>, max_tokens: Option<u32>, thinking: bool) -> Result<(Vec<ChatMsg>, usize), String> {
    let policy = Policy::parse(&settings.context_overflow);
    let ctx = settings.ctx_size as usize;
    let budget = ctx.saturating_sub(reserve(ctx, max_tokens));
    // a token is at least one byte: when even the bytes (plus a generous allowance for the role markers of the template) fit, nothing
    // can be over the budget and the tokenizer is not run at all (the common case: a short chat)
    if messages.iter().map(|m| m.content.len() + 12).sum::<usize>() + 16 <= budget {
        return Ok((messages, 0));
    }
    let engine = engine.clone();
    let route = tokio::task::spawn_blocking(move || {
        let count = |m: &[ChatMsg]| engine.count_prompt_tokens(m, thinking).unwrap_or_else(|| estimate(m));
        decide(&messages, policy, ctx, budget, &count)
    })
    .await
    .map_err(|_| "internal failure while counting the context".to_string())?;
    let (kept, dropped) = route?;
    if dropped > 0 {
        eprintln!("[context] {dropped} message(s) left out ({policy:?}): the conversation does not fit in {ctx} tokens");
    }
    Ok((kept, dropped))
}

/// `fit` plus the two errors; separate from `prepare` so the tests need no engine.
pub fn decide(messages: &[ChatMsg], policy: Policy, ctx: usize, budget: usize, count: &dyn Fn(&[ChatMsg]) -> usize) -> Result<(Vec<ChatMsg>, usize), String> {
    match fit(messages, policy, budget, count) {
        Err(o) => Err(crate::errcode::coded(
            "err_ctx_full",
            &[&o.used.to_string(), &o.budget.to_string()],
            format!("The conversation does not fit in the context (about {} tokens; the limit is {}). Start a new conversation, shorten it, raise the context in Settings, or choose another overflow policy.", o.used, o.budget),
        )),
        // the system prompt and the last turn alone are over the budget: the answer will be cut short by the context, as it always was;
        // only when there is no room even for one more token is the request refused (what the own engine did: `err_ctx_short`)
        Ok(f) if !f.fits && f.after + 1 >= ctx => Err(crate::errcode::coded(
            "err_ctx_over",
            &[&f.after.to_string(), &budget.to_string()],
            format!("The message is too large for the configured context (about {} tokens; the limit is {}). Remove or shorten the attachments, or raise the context in Settings.", f.after, budget),
        )),
        Ok(f) => Ok((f.messages, f.dropped)),
    }
}

/// The header that tells a client how many messages were left out (only when some were).
pub const HEADER: &str = "x-buriti-context-dropped";

/// Adds `HEADER` to a response when `dropped > 0`.
pub fn mark(mut resp: axum::response::Response, dropped: usize) -> axum::response::Response {
    if dropped > 0 {
        if let Ok(v) = axum::http::HeaderValue::from_str(&dropped.to_string()) {
            resp.headers_mut().insert(axum::http::HeaderName::from_static(HEADER), v);
        }
    }
    resp
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(role: &str, content: &str) -> ChatMsg {
        ChatMsg { role: role.into(), content: content.into() }
    }

    /// 1 token per character: easy arithmetic.
    fn chars(msgs: &[ChatMsg]) -> usize {
        msgs.iter().map(|x| x.content.len()).sum()
    }

    /// system "S" + n turns, each "uN"(10 chars) and "aN"(10 chars): 20 per turn.
    fn convo(n: usize) -> Vec<ChatMsg> {
        let mut v = vec![m("system", "SYSTEMPR!!")]; // 10
        for i in 0..n {
            v.push(m("user", &format!("user-turn{i:02}"))); // 11
            v.push(m("assistant", &format!("asst-turn{i:02}"))); // 11
        }
        v
    }

    fn texts(msgs: &[ChatMsg]) -> Vec<String> {
        msgs.iter().map(|x| x.content.clone()).collect()
    }

    #[test]
    fn fits_means_untouched() {
        let c = convo(3);
        let n = chars(&c);
        let f = fit(&c, Policy::Window, n, &chars).unwrap();
        assert_eq!((f.dropped, f.fits, f.messages.len()), (0, true, c.len()), "exactly at the budget is a fit");
        assert_eq!(texts(&f.messages), texts(&c));
        // off by one under the budget: one turn goes
        let f = fit(&c, Policy::Window, n - 1, &chars).unwrap();
        assert_eq!(f.dropped, 2);
        assert!(f.after <= n - 1);
    }

    #[test]
    fn window_drops_the_oldest_whole_turns_and_keeps_system_and_last() {
        let c = convo(5); // 10 + 5*22 = 120
        let f = fit(&c, Policy::Window, 10 + 2 * 22, &chars).unwrap();
        assert!(f.fits);
        assert_eq!(f.dropped, 6, "three whole turns");
        assert_eq!(texts(&f.messages), vec!["SYSTEMPR!!", "user-turn03", "asst-turn03", "user-turn04", "asst-turn04"]);
        // the same input gives the same answer
        let g = fit(&c, Policy::Window, 10 + 2 * 22, &chars).unwrap();
        assert_eq!((texts(&f.messages), f.dropped, f.after), (texts(&g.messages), g.dropped, g.after));
        // a budget of 1: only the system prompt and the last turn stay, and it is said that it does not fit
        let f = fit(&c, Policy::Window, 1, &chars).unwrap();
        assert!(!f.fits);
        assert_eq!(texts(&f.messages), vec!["SYSTEMPR!!", "user-turn04", "asst-turn04"]);
    }

    #[test]
    fn the_last_user_message_is_never_cut() {
        let mut c = convo(4);
        c.push(m("user", "the-final-question"));
        for budget in [0, 5, 30, 60, 100] {
            for p in [Policy::Window, Policy::Middle] {
                let f = fit(&c, p, budget, &chars).unwrap();
                assert_eq!(f.messages.last().unwrap().content, "the-final-question", "{p:?} {budget}");
                assert_eq!(f.messages[0].content, "SYSTEMPR!!", "{p:?} {budget}");
            }
        }
    }

    #[test]
    fn middle_keeps_the_first_turn_and_the_newest() {
        let c = convo(5);
        let f = fit(&c, Policy::Middle, 10 + 3 * 22, &chars).unwrap();
        assert!(f.fits);
        assert_eq!(f.dropped, 4);
        assert_eq!(texts(&f.messages), vec!["SYSTEMPR!!", "user-turn00", "asst-turn00", "user-turn03", "asst-turn03", "user-turn04", "asst-turn04"]);
        // with room for the system prompt and the last turn only, the first turn goes too
        let f = fit(&c, Policy::Middle, 10 + 22, &chars).unwrap();
        assert_eq!(texts(&f.messages), vec!["SYSTEMPR!!", "user-turn04", "asst-turn04"]);
    }

    #[test]
    fn stop_refuses_and_drops_nothing() {
        let c = convo(5);
        let o = fit(&c, Policy::Stop, 50, &chars).unwrap_err();
        assert_eq!(o, Overflow { used: 120, budget: 50 });
        assert!(fit(&c, Policy::Stop, 120, &chars).is_ok());
        let e = decide(&c, Policy::Stop, 100, 50, &chars).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).unwrap(), "err_ctx_full");
        assert_eq!(crate::errcode::parse(&e).unwrap().1, vec!["120", "50"]);
    }

    #[test]
    fn a_conversation_without_a_system_prompt_or_starting_with_an_assistant() {
        let c = vec![m("assistant", "hello!"), m("user", "q1"), m("assistant", "a1"), m("user", "q2")];
        let f = fit(&c, Policy::Window, 4, &chars).unwrap();
        assert_eq!(texts(&f.messages), vec!["q2"]);
        let f = fit(&c, Policy::Window, 8, &chars).unwrap();
        assert_eq!(texts(&f.messages), vec!["q1", "a1", "q2"]);
        // a single message: nothing to drop
        let one = vec![m("user", "only")];
        let f = fit(&one, Policy::Window, 1, &chars).unwrap();
        assert_eq!((f.messages.len(), f.dropped, f.fits), (1, 0, false));
    }

    #[test]
    fn hard_limit_only_when_nothing_more_can_be_sent() {
        let c = vec![m("system", "ss"), m("user", &"x".repeat(60))];
        // over the budget but there is room in the context: sent as it is (the answer is cut by the context, as before)
        assert!(decide(&c, Policy::Window, 100, 40, &chars).is_ok());
        // no room for even one more token: refused with the old code
        let e = decide(&c, Policy::Window, 62, 40, &chars).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).unwrap(), "err_ctx_over");
    }

    #[test]
    fn reserve_follows_the_own_engine() {
        assert_eq!(reserve(2048, None), 1024);
        assert_eq!(reserve(2048, Some(100)), 100);
        assert_eq!(reserve(2048, Some(5000)), 1024, "at most half the context");
        assert_eq!(reserve(256, None), 128);
        assert_eq!(reserve(2048, Some(0)), 1);
        assert_eq!(Policy::parse(" MIDDLE "), Policy::Middle);
        assert_eq!(Policy::parse("stop"), Policy::Stop);
        assert_eq!(Policy::parse("weird"), Policy::Window);
        assert_eq!(normalize_setting("weird"), "window");
    }

    #[test]
    fn the_counter_is_called_a_logarithmic_number_of_times() {
        let c = convo(300);
        let calls = std::cell::Cell::new(0);
        let count = |x: &[ChatMsg]| {
            calls.set(calls.get() + 1);
            chars(x)
        };
        let f = fit(&c, Policy::Window, 500, &count).unwrap();
        assert!(f.fits);
        assert!(calls.get() <= 14, "{} calls", calls.get());
    }

    /// The leading messages of the layouts the tool formats produce: what must never be given up (A19-CTXROLES-1, D286 item 8).
    /// `BURITI_PLANT_A19_CTXROLES=1` brings back the old rule (only `system`), which must fail `internal_roles_are_never_dropped`.
    fn prefix_layouts() -> Vec<Vec<&'static str>> {
        vec![
            vec!["developer"],
            vec!["system", crate::tools::TOOLS_SYSTEM_ROLE],
            vec![crate::tools::TOOLS_SYSTEM_ROLE],
            vec![crate::tools::harmony::ROLE_TOOLS],
            vec!["developer", crate::tools::harmony::ROLE_TOOLS],
            vec!["system", crate::tools::deepseek::GIGA_TOOLS_ROLE],
            vec!["system", crate::tools::mistral::TOOLS_ROLE],
        ]
    }

    fn with_prefix(roles: &[&str], turns: usize) -> Vec<ChatMsg> {
        let mut v: Vec<ChatMsg> = roles.iter().enumerate().map(|(i, r)| m(r, &format!("PREFIX-{i:03}"))).collect(); // 10 chars each
        for i in 0..turns {
            v.push(m("user", &format!("user-turn{i:02}")));
            v.push(m("assistant", &format!("asst-turn{i:02}")));
        }
        v
    }

    #[test]
    fn internal_roles_are_never_dropped() {
        for roles in prefix_layouts() {
            let c = with_prefix(&roles, 5);
            let pfx = 10 * roles.len();
            // room for the prefix and three turns: both drop two turns (4 messages); Window the oldest, Middle the ones after the first
            for (policy, keeps_first) in [(Policy::Window, false), (Policy::Middle, true)] {
                let f = fit(&c, policy, pfx + 3 * 22, &chars).unwrap();
                assert!(f.fits, "{roles:?} {policy:?}");
                for (i, r) in roles.iter().enumerate() {
                    assert_eq!((f.messages[i].role.as_str(), f.messages[i].content.as_str()), (*r, format!("PREFIX-{i:03}").as_str()), "{roles:?} {policy:?}: the prefix message {i} is intact");
                }
                assert_eq!(f.dropped, 4, "{roles:?} {policy:?}");
                assert_eq!(texts(&f.messages).last().unwrap(), "asst-turn04", "{roles:?} {policy:?}");
                assert_eq!(f.messages[roles.len()].content == "user-turn00", keeps_first, "{roles:?} {policy:?}: the first turn is kept only by Middle");
            }
            // no room for anything but the prefix and the last turn: the prefix is still there
            for policy in [Policy::Window, Policy::Middle] {
                let f = fit(&c, policy, 1, &chars).unwrap();
                assert!(!f.fits);
                assert_eq!(f.messages.len(), roles.len() + 2, "{roles:?} {policy:?}");
                assert_eq!(f.messages[..roles.len()].iter().map(|x| x.role.as_str()).collect::<Vec<_>>(), roles, "{roles:?} {policy:?}");
            }
            // Stop drops nothing at all: it refuses
            assert_eq!(fit(&c, Policy::Stop, 50, &chars).unwrap_err().budget, 50, "{roles:?}");
            assert_eq!(fit(&c, Policy::Stop, 10_000, &chars).unwrap().dropped, 0, "{roles:?}");
            let e = decide(&c, Policy::Stop, 100, 50, &chars).unwrap_err();
            assert_eq!(crate::errcode::code_of(&e).unwrap(), "err_ctx_full", "{roles:?}");
        }
    }

    /// Only LEADING messages are the prefix: the same roles after a user message belong to that turn (and go with it), and an ordinary
    /// first message that is not a system role starts the first turn.
    #[test]
    fn the_prefix_is_only_the_leading_messages() {
        for r in ["developer", "system", crate::tools::TOOLS_SYSTEM_ROLE, crate::tools::harmony::ROLE_TOOLS, crate::tools::deepseek::GIGA_TOOLS_ROLE] {
            assert!(is_prefix_role(r), "{r}");
        }
        for r in ["user", "assistant", "tool", "assistant+calls", "assistant+call", "functions+result", "tool+mistral", "gemma4+turn", "gemma4+open"] {
            assert!(!is_prefix_role(r), "{r}");
        }
        let c = vec![m("user", "first"), m("developer", "late-dev"), m("assistant", "a"), m("user", "last")];
        let (sys, ts) = turns(&c);
        assert_eq!((sys, ts), (0, vec![(0, 3), (3, 4)]));
        let f = fit(&c, Policy::Window, 5, &chars).unwrap();
        assert_eq!(texts(&f.messages), vec!["last"], "a late developer message goes with its turn");
    }
}

#[cfg(test)]
#[path = "ctxpolicy_http_tests.rs"]
mod http_tests;
