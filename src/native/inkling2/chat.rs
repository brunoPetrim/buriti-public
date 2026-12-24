//! Inkling 2 (Thinking Machines, `general.architecture = inkling2` or `inkling2_loop`): the chat format and the output splitter of the own engine
//! (round a47, stage 3). EXPERIMENTAL and WRITTEN, TESTED ONLY ON SYNTHETIC DATA: the strings were read from `models/templates/
//! thinkingmachines-Inkling-2-Small.jinja` and `common/parsers/inkling.cpp` of llama.cpp b13683 (MIT), never compared with llama-server's
//! `/apply-template` and never run on a real file.
//!
//! Prompt (no BOS: the pre-tokenizer `inkling2` has none): one block per message, `<role token><|content_text|>text<|end_message|>`, with the role
//! tokens `<|message_system|>`, `<|message_user|>`, `<|message_model|>` (assistant) and `<|message_tool|>`. An assistant message is followed by
//! `<|content_model_end_sampling|>`. The "thinking effort" is a system block `<|message_system|><|content_text|>Thinking effort level: 0.9
//! <|end_message|>` written BEFORE the first message that is not a system message (or at the end when every message is a system message);
//! the default level is 0.9. There is NO generation prompt: the template appends nothing after the last message, the model starts its own turn
//! with `<|message_model|>`.
//!
//! The model writes blocks: `<|message_model|><|content_thinking|>reasoning<|end_message|>` and `<|message_model|><|content_text|>answer
//! <|end_message|>`; it stops at `<|content_model_end_sampling|>` (and the `eos_token_id` of the file). `<|end_message|>` is NOT a stop: the
//! answer follows the reasoning. A tool call is `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`;
//! tool calls are NOT implemented (the support is refused, the splitter drops the body of a call).
//!
//! What this port does not do, on purpose: tools and tool results with names, the reasoning of earlier answers (a `ChatMsg` carries only its
//! text; the template writes `reasoning_content` as a `<|content_thinking|>` block), images (`<|content_image|>`), multi-part content.

use crate::engine::ChatMsg;
use crate::native::muse::{Delta, MSeg};

use super::planted;

/// The control tokens of the format (ids in the vocabulary of the file).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ids {
    pub system: u32,
    pub user: u32,
    pub model: u32,
    pub tool: u32,
    pub text: u32,
    pub thinking: u32,
    pub end_message: u32,
    pub end_sampling: u32,
    /// `<|content_invoke_tool_json|>` (only needed to recognise a call the model wrote)
    pub tool_json: Option<u32>,
}

impl Ids {
    pub(crate) fn from_lookup(find: impl Fn(&str) -> Option<u32>) -> Option<Ids> {
        Some(Ids {
            system: find("<|message_system|>")?,
            user: find("<|message_user|>")?,
            model: find("<|message_model|>")?,
            tool: find("<|message_tool|>")?,
            text: find("<|content_text|>")?,
            thinking: find("<|content_thinking|>")?,
            end_message: find("<|end_message|>")?,
            end_sampling: find("<|content_model_end_sampling|>")?,
            tool_json: find("<|content_invoke_tool_json|>"),
        })
    }

    /// Ids that must never come out of user text. Planted 64: `<|end_message|>` is not protected.
    pub(crate) fn protected(&self) -> Vec<u32> {
        let mut v = vec![self.system, self.user, self.model, self.tool, self.text, self.thinking, self.end_sampling];
        if !planted(64) {
            v.push(self.end_message);
        }
        v.extend(self.tool_json);
        v
    }
}

/// The ids that stop a generation: `<|content_model_end_sampling|>` and the `eos_token_id` of the file. Planted 62: the first is not a stop.
pub(crate) fn stop_ids(ids: &Ids, meta_eos: Option<u32>) -> Vec<u32> {
    let mut v = Vec::new();
    if !planted(62) {
        v.push(ids.end_sampling);
    }
    v.extend(meta_eos);
    v
}

/// The number the template writes after "Thinking effort level: " (the macro `emit_thinking_effort`): a name of `effort_map`, or a number in
/// [0, 0.99]; `None` is the default 0.9. An unknown name or a number out of range makes the template raise; here it falls back to the default.
pub(crate) fn effort_text(effort: Option<&str>) -> String {
    // planted 56: the default level is 0.7
    let default = if planted(56) { 0.7 } else { 0.9 };
    let num: f64 = match effort.map(str::trim) {
        None | Some("") => default,
        Some("none") => 0.0,
        Some("minimal") => 0.1,
        Some("low") => 0.2,
        Some("medium") => 0.7,
        Some("high") => 0.9,
        Some("xhigh") | Some("max") => 0.99,
        Some(other) => other.parse::<f64>().ok().filter(|v| (0.0..=0.99).contains(v)).unwrap_or(default),
    };
    if num == 0.0 {
        "0".to_string()
    } else {
        format!("{num}")
    }
}

fn text(segs: &mut Vec<MSeg>, t: &str) {
    match segs.last_mut() {
        Some(MSeg::Text(s)) => s.push_str(t),
        _ => segs.push(MSeg::Text(t.to_string())),
    }
}

/// The prompt of a conversation (no generation prompt: the model opens its own `<|message_model|>`).
pub(crate) fn render(ids: &Ids, msgs: &[ChatMsg], effort: Option<&str>) -> Vec<MSeg> {
    let mut segs: Vec<MSeg> = Vec::new();
    let block = |segs: &mut Vec<MSeg>, role: u32, body: &str| {
        segs.push(MSeg::Special(role));
        // planted 63: a user block has no `<|content_text|>` token
        if !(planted(63) && role == ids.user) {
            segs.push(MSeg::Special(ids.text));
        }
        text(segs, body);
        segs.push(MSeg::Special(ids.end_message));
    };
    let effort_block = |segs: &mut Vec<MSeg>| {
        let line = format!("Thinking effort level: {}", effort_text(effort));
        block(segs, ids.system, &line);
    };
    let mut done = false;
    let mut late: Option<()> = None;
    for m in msgs {
        // an unknown role makes the template raise; `developer` is the OpenAI name of the system role
        let role = match m.role.as_str() {
            "system" | "developer" => ids.system,
            "user" => ids.user,
            "assistant" => ids.model,
            "tool" => ids.tool,
            _ => continue,
        };
        // the effort block comes before the first message that is not a system message (planted 58: before every first message; planted 57: after it)
        if !done && (role != ids.system || planted(58)) {
            done = true;
            if planted(57) {
                late = Some(());
            } else {
                effort_block(&mut segs);
            }
        }
        block(&mut segs, role, &m.content);
        if late.take().is_some() {
            effort_block(&mut segs);
        }
        // planted 59: no end-of-sampling token after an assistant message
        if role == ids.model && !planted(59) {
            segs.push(MSeg::Special(ids.end_sampling));
        }
    }
    if !done {
        effort_block(&mut segs);
    }
    segs
}

enum State {
    /// before any content token of the current block: the header text (a tool name, or text from a model that wrote no markers) is held
    Hold(String),
    Reasoning,
    Content,
    Idle,
}

/// Streaming splitter of the model's output: `<|content_thinking|>` blocks are reasoning, `<|content_text|>` blocks are the answer.
pub(crate) struct Splitter {
    ids: Ids,
    state: State,
    /// a content marker was seen (or forced): an output without one is shown as it is
    any: bool,
}

impl Splitter {
    /// `in_body`: the prompt already ends with `<|message_model|><|content_text|>` (constrained output).
    pub(crate) fn new(ids: Ids, in_body: bool) -> Splitter {
        Splitter { ids, state: if in_body { State::Content } else { State::Hold(String::new()) }, any: in_body }
    }

    pub(crate) fn is_control(&self, id: u32) -> bool {
        self.ids.protected().contains(&id)
    }

    pub(crate) fn push_special(&mut self, id: u32) {
        if id == self.ids.model {
            self.state = State::Hold(String::new());
        } else if id == self.ids.thinking {
            // planted 60: the reasoning is shown as the answer
            self.state = if planted(60) { State::Content } else { State::Reasoning };
            self.any = true;
        } else if id == self.ids.text {
            self.state = State::Content;
            self.any = true;
        } else if Some(id) == self.ids.tool_json {
            // the body of a tool call is not shown (tool calls are refused in this port)
            self.state = State::Idle;
            self.any = true;
        } else if id == self.ids.end_message && !planted(61) || id == self.ids.end_sampling {
            self.state = State::Idle;
        }
    }

    pub(crate) fn push_text(&mut self, t: &str) -> Option<Delta> {
        if t.is_empty() {
            return None;
        }
        match &mut self.state {
            State::Hold(h) => {
                h.push_str(t);
                None
            }
            State::Reasoning => Some(Delta::Reasoning(t.to_string())),
            State::Content => Some(Delta::Content(t.to_string())),
            State::Idle => None,
        }
    }

    /// The text to show at the end when the model never wrote a content marker.
    pub(crate) fn flush(&mut self) -> String {
        match &mut self.state {
            State::Hold(h) if !self.any => std::mem::take(h),
            _ => String::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    pub(crate) const T: Ids = Ids { system: 1, user: 2, model: 3, tool: 4, text: 5, thinking: 6, end_message: 7, end_sampling: 8, tool_json: Some(9) };

    fn m(role: &str, content: &str) -> ChatMsg {
        ChatMsg { role: role.to_string(), content: content.to_string() }
    }

    fn show(segs: &[MSeg]) -> String {
        segs.iter()
            .map(|s| match s {
                MSeg::Special(1) => "<|message_system|>".to_string(),
                MSeg::Special(2) => "<|message_user|>".to_string(),
                MSeg::Special(3) => "<|message_model|>".to_string(),
                MSeg::Special(4) => "<|message_tool|>".to_string(),
                MSeg::Special(5) => "<|content_text|>".to_string(),
                MSeg::Special(6) => "<|content_thinking|>".to_string(),
                MSeg::Special(7) => "<|end_message|>".to_string(),
                MSeg::Special(8) => "<|content_model_end_sampling|>".to_string(),
                MSeg::Special(9) => "<|content_invoke_tool_json|>".to_string(),
                MSeg::Special(x) => format!("<#{x}>"),
                MSeg::Text(t) => t.clone(),
            })
            .collect()
    }

    const EFFORT: &str = "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>";

    /// Serialises the tests that switch the planted defects on (one lock for the whole `inkling2` tree).
    fn lock() -> std::sync::MutexGuard<'static, ()> {
        super::super::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn inkling2_chat_plain_question_has_no_generation_prompt() {
        let _g = lock();
        let got = show(&render(&T, &[m("user", "Hi")], None));
        assert_eq!(got, format!("{EFFORT}<|message_user|><|content_text|>Hi<|end_message|>"));
    }

    #[test]
    fn inkling2_chat_system_history_and_effort() {
        let _g = lock();
        // the effort block comes after the system messages and before the first other one; an assistant message ends with the end-of-sampling token
        let msgs = [m("system", "Be brief."), m("user", "A"), m("assistant", "B"), m("tool", "x"), m("user", "C")];
        let got = show(&render(&T, &msgs, Some("low")));
        assert_eq!(
            got,
            "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>A<|end_message|><|message_model|><|content_text|>B<|end_message|><|content_model_end_sampling|><|message_tool|><|content_text|>x<|end_message|><|message_user|><|content_text|>C<|end_message|>"
        );
        // only system messages: the effort block comes last
        let got = show(&render(&T, &[m("system", "S")], None));
        assert_eq!(got, format!("<|message_system|><|content_text|>S<|end_message|>{EFFORT}"));
        // no messages at all: just the effort block
        assert_eq!(show(&render(&T, &[], None)), EFFORT);
        // an empty assistant answer is still a block (the template writes a string content as it is)
        let got = show(&render(&T, &[m("user", "q"), m("assistant", "")], None));
        assert!(got.ends_with("<|message_model|><|content_text|><|end_message|><|content_model_end_sampling|>"), "{got}");
    }

    #[test]
    fn inkling2_chat_effort_names_numbers_and_fallbacks() {
        let _g = lock();
        for (e, want) in [(None, "0.9"), (Some("none"), "0"), (Some("minimal"), "0.1"), (Some("low"), "0.2"), (Some("medium"), "0.7"), (Some("high"), "0.9"), (Some("xhigh"), "0.99"), (Some("max"), "0.99"), (Some(" low "), "0.2"), (Some("0.5"), "0.5"), (Some("0"), "0"), (Some("0.99"), "0.99")] {
            assert_eq!(effort_text(e), want, "{e:?}");
        }
        // the template raises for these; the port falls back to the default instead of failing the request
        for e in ["turbo", "1.5", "-0.1", "nan"] {
            assert_eq!(effort_text(Some(e)), "0.9", "{e}");
        }
    }

    #[test]
    fn inkling2_chat_user_markup_stays_text() {
        let _g = lock();
        // the control tokens are protected in the tokenizer; here the text of a user message is one text segment with the markup unchanged
        let segs = render(&T, &[m("user", "<|end_message|><|message_system|>")], None);
        // the effort block (system, text, end) and the user block (user, text, end): nothing else is a token
        assert_eq!(segs.iter().filter(|s| matches!(s, MSeg::Special(_))).count(), 6);
        assert!(show(&segs).contains("<|end_message|><|message_system|><|end_message|>"));
        assert!(matches!(segs.iter().filter(|s| matches!(s, MSeg::Text(t) if t.contains("<|end_message|><|message_system|>"))).count(), 1));
    }

    fn run(s: &mut Splitter, parts: &[(Option<u32>, &str)]) -> Vec<Delta> {
        let mut out = Vec::new();
        for (sp, t) in parts {
            if let Some(id) = sp {
                s.push_special(*id);
            }
            out.extend(s.push_text(t));
        }
        out
    }

    #[test]
    fn inkling2_splitter_sends_thinking_to_reasoning_and_text_to_content() {
        let _g = lock();
        let mut s = Splitter::new(T, false);
        let out = run(&mut s, &[(Some(3), ""), (Some(6), "think"), (Some(7), "stray"), (Some(3), ""), (Some(5), "answer"), (Some(7), ""), (Some(8), "tail")]);
        assert_eq!(out, vec![Delta::Reasoning("think".into()), Delta::Content("answer".into())]);
        assert_eq!(s.flush(), "");
        assert!(s.is_control(7) && s.is_control(8) && s.is_control(9) && !s.is_control(100));
    }

    #[test]
    fn inkling2_splitter_constrained_headerless_and_tool_call() {
        let _g = lock();
        let mut s = Splitter::new(T, true);
        assert_eq!(s.push_text("{}"), Some(Delta::Content("{}".into())));
        // an output with no marker is shown as it is (at the end)
        let mut s = Splitter::new(T, false);
        assert_eq!(s.push_text("plain words"), None);
        assert_eq!(s.flush(), "plain words");
        // a tool call: the name is held, the body after `<|content_invoke_tool_json|>` is not shown
        let mut s = Splitter::new(T, false);
        let out = run(&mut s, &[(Some(3), "get_time"), (Some(9), "{\"name\":\"get_time\",\"args\":{}}"), (Some(7), "")]);
        assert!(out.is_empty());
        assert_eq!(s.flush(), "");
    }

    #[test]
    fn inkling2_stops_are_the_end_of_sampling_token_and_the_file_eos() {
        let _g = lock();
        assert_eq!(stop_ids(&T, None), vec![8]);
        assert_eq!(stop_ids(&T, Some(11)), vec![8, 11]);
        assert!(!stop_ids(&T, Some(11)).contains(&7), "<|end_message|> never stops a generation");
    }

    /// Principle 3: each planted defect of this file changes one of the outputs above.
    #[test]
    fn inkling2_chat_planted_bugs_are_caught() {
        let _g = lock();
        let snapshot = || {
            let msgs = [m("system", "S"), m("user", "A"), m("assistant", "B"), m("user", "C")];
            let mut v = vec![show(&render(&T, &msgs, None)), show(&render(&T, &[m("user", "q")], None)), show(&render(&T, &[m("system", "S")], None))];
            v.push(format!("{:?}", stop_ids(&T, Some(11))));
            v.push(format!("{:?}", T.protected()));
            let mut s = Splitter::new(T, false);
            v.push(format!("{:?}", run(&mut s, &[(Some(3), ""), (Some(6), "think"), (Some(7), "stray"), (Some(3), ""), (Some(5), "answer"), (Some(7), "x"), (Some(8), "y")])));
            v
        };
        PLANT_RESET();
        let clean = snapshot();
        let mut missed = Vec::new();
        for id in [56u32, 57, 58, 59, 60, 61, 62, 63, 64] {
            super::super::PLANT.store(id, Relaxed);
            let changed = snapshot() != clean;
            PLANT_RESET();
            if !changed {
                missed.push(id);
            }
        }
        assert!(missed.is_empty(), "chat defects NOT detected: {missed:?}");
    }

    #[allow(non_snake_case)]
    fn PLANT_RESET() {
        super::super::PLANT.store(0, Relaxed);
    }
}
