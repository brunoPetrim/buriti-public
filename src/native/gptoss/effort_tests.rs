//! A21: the gpt-oss reasoning effort in the Harmony system message (`Tokenizer::chat_prompt_full`, `harmony::render_prompt`).
//! The expected text is written out by hand from the template of the file (`tools/fixtures/templates/gptoss.jinja`: `"Reasoning: " + reasoning_effort + "\n\n"`,
//! default `medium`); the existing fixture test (`tools_tests::prompts_match_llama_cpp`) is the independent control for the default.
//! Planted defects (`BURITI_PLANT_A21_EFFORT=<n>`, one per process, run from the compiled test executable):
//!   2 the effort is dropped, `medium` is always written -> `each_level_is_written_exactly_as_the_template_does`
//!   (1, 3, 4, 5, 6, 7 live in `config.rs`, `reasoning_effort.rs`, `responses.rs`, `ollama_http_tests.rs`; see DECISION-DRAFT of A21-EFFORT)

use super::tools_tests::{show, tok, TEMPLATE};
use crate::engine::ChatMsg;

fn m(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

const HEAD: &str = "<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.\nKnowledge cutoff: 2024-06\nCurrent date: ";
const TAIL: &str = "\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.<|end|>";

fn date_of(prompt: &str) -> String {
    prompt.split("Current date: ").nth(1).map(|s| s[..10].to_string()).expect("the prompt has the date line")
}

#[test]
fn each_level_is_written_exactly_as_the_template_does() {
    let t = tok(TEMPLATE);
    let msgs = [m("user", "Hi")];
    let default = show(&t, &t.chat_prompt_opts(&msgs, None, true, false));
    let date = date_of(&default);
    for level in ["low", "medium", "high"] {
        let want = format!("{HEAD}{date}\n\nReasoning: {level}{TAIL}<|start|>user<|message|>Hi<|end|><|start|>assistant");
        let got = show(&t, &t.chat_prompt_full(&msgs, None, true, false, Some(level)));
        assert_eq!(got, want, "{level}");
    }
    // no effort given = medium, byte for byte what every earlier version wrote
    let medium = show(&t, &t.chat_prompt_full(&msgs, None, true, false, None));
    assert_eq!(medium, default);
    assert_eq!(default, format!("{HEAD}{date}\n\nReasoning: medium{TAIL}<|start|>user<|message|>Hi<|end|><|start|>assistant"));
    // the same ids for the same text: only the effort word differs between the three prompts
    let (lo, hi) = (t.chat_prompt_full(&msgs, None, true, false, Some("low")), t.chat_prompt_full(&msgs, None, true, false, Some("high")));
    assert_ne!(lo, hi);
    // a developer message and a history keep their place; the effort changes only the system block
    let msgs = [m("system", "Be brief."), m("user", "A"), m("assistant", "B"), m("user", "C")];
    let (lo, med) = (show(&t, &t.chat_prompt_full(&msgs, None, true, false, Some("low"))), show(&t, &t.chat_prompt_full(&msgs, None, true, false, None)));
    assert_eq!(lo.replace("Reasoning: low", "Reasoning: medium"), med);
}

#[test]
fn an_unknown_effort_falls_back_to_medium_in_the_renderer() {
    let t = tok(TEMPLATE);
    let got = show(&t, &t.chat_prompt_full(&[m("user", "x")], None, true, false, Some("turbo")));
    assert!(got.contains("Reasoning: medium\n\n"), "{got}");
}

#[test]
fn the_effort_does_not_depend_on_the_thinking_switch() {
    // gpt-oss has no thinking switch (the template ignores it): the same prompt either way
    let t = tok(TEMPLATE);
    let msgs = [m("user", "Hi")];
    assert_eq!(t.chat_prompt_full(&msgs, None, false, false, Some("high")), t.chat_prompt_full(&msgs, None, true, false, Some("high")));
}
