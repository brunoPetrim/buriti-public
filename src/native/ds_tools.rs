//! Prompt layout of the tool calls of DeepSeek-R1-0528-Qwen3-8B and GigaChat 3.1 inside `Tokenizer::chat_prompt_think` (0.8.5). A child module of
//! `tokenizer.rs` (declared there with `#[path]`), so it can use the private `Seg`, `split_markers` and the fields of the tokenizer.
//!
//! The templates (`tools/fixtures/templates/deepseek-r1-0528.jinja`, `gigachat.jinja`) write their tool syntax with SPECIAL TOKENS. The renderers of
//! `src/tools/deepseek.rs` hand over plain `ChatMsg`s with internal roles (the client can never send those roles); the special tokens are written HERE as ids,
//! from the fixed template text, and the text of a client (a system message, a tool description, a result) stays plain text: the ids of these markers are
//! also in `protected` (see `from_gguf`), so typing a marker in a message never produces the token.

use std::collections::HashMap;

use super::{deepseek_answer, split_markers, Seg, Tokenizer};
use crate::engine::ChatMsg;
use crate::tools::deepseek as dk;
use crate::tools::{ToolFormat, ToolSupport, TOOLS_SYSTEM_ROLE};

/// The ids of the tool markers must be in the vocabulary, or the tool support is switched off (the format could not be written as the model knows it).
pub(super) fn gate(sup: ToolSupport, to_id: &HashMap<String, u32>) -> ToolSupport {
    let missing = match &sup {
        ToolSupport::Yes(ToolFormat::DeepSeek { .. }) => dk::R1_MARKERS.iter().find(|t| !to_id.contains_key(**t)).copied(),
        ToolSupport::Yes(ToolFormat::GigaChat { .. }) => (!to_id.contains_key(dk::FUNCTION_CALL)).then_some(dk::FUNCTION_CALL),
        _ => None,
    };
    match missing {
        Some(t) => ToolSupport::No(format!("The vocabulary of this model has no `{t}` token, so its function-call format cannot be written as the model expects. Use Qwen2.5/Qwen3 or Llama 3.1/3.2 for function calling.")),
        None => sup,
    }
}

fn text(segs: &mut Vec<Seg>, t: &str) {
    if t.is_empty() {
        return;
    }
    match segs.last_mut() {
        Some(Seg::Text(s)) => s.push_str(t),
        _ => segs.push(Seg::Text(t.to_string())),
    }
}

/// The DeepSeek tool markers that this vocabulary has, with their ids.
fn marks(tok: &Tokenizer) -> Vec<(&'static str, u32)> {
    dk::R1_MARKERS.iter().filter_map(|t| tok.to_id.get(*t).map(|&id| (*t, id))).collect()
}

/// A marker as its id (or as text when the vocabulary lacks it, as llama.cpp would tokenize it).
fn mark(segs: &mut Vec<Seg>, marks: &[(&str, u32)], name: &str) {
    match marks.iter().find(|(t, _)| *t == name) {
        Some((_, id)) => segs.push(Seg::Special(*id)),
        None => text(segs, name),
    }
}

/// Does this conversation use the tool layout of the R1-0528 template? Only when the file's template has it (`ToolFormat::DeepSeek`) and the messages carry
/// the internal roles of `tools/deepseek.rs` (a tools message, an assistant message with calls) or a tool result.
pub(super) fn uses_tool_layout(tok: &Tokenizer, msgs: &[ChatMsg]) -> bool {
    matches!(tok.tool_support, ToolSupport::Yes(ToolFormat::DeepSeek { .. })) && msgs.iter().any(|m| m.role == TOOLS_SYSTEM_ROLE || m.role == dk::CALLS_ROLE || m.role == "tool")
}

/// The prompt of `deepseek-r1-0528.jinja` for a conversation with tools or tool results (the BOS is already in `segs`). The state variables of the template
/// (`is_tool`, `is_output_first`) are kept as it keeps them: a user turn clears `is_tool` WITHOUT writing `outputs_end`, an assistant turn with calls resets
/// `is_output_first`, and the generation prompt is written only when the last turn was not a tool result.
pub(super) fn r1_segs(tok: &Tokenizer, msgs: &[ChatMsg], user: u32, assistant: u32, eos: u32, segs: &mut Vec<Seg>) {
    let marks = marks(tok);
    let marks = &marks[..];
    // all system messages joined by a blank line, then the tools text (`ns.system_prompt + '\n\n' + tool_ns.text` when the joined text is not empty)
    let sys = msgs.iter().filter(|m| m.role == "system").map(|m| m.content.as_str()).collect::<Vec<_>>().join("\n\n");
    text(segs, &sys);
    if let Some(t) = msgs.iter().find(|m| m.role == TOOLS_SYSTEM_ROLE) {
        if !sys.is_empty() {
            text(segs, "\n\n");
        }
        for s in split_markers(&dk::r1_tools_header(), marks) {
            match s {
                Seg::Special(id) => segs.push(Seg::Special(id)),
                Seg::Text(x) => text(segs, &x),
            }
        }
        text(segs, &t.content);
    }
    let real: Vec<&ChatMsg> = msgs.iter().filter(|m| m.role != TOOLS_SYSTEM_ROLE).collect();
    let last = real.len().saturating_sub(1);
    let (mut is_tool, mut output_first) = (false, true);
    for (i, m) in real.iter().enumerate() {
        match m.role.as_str() {
            "user" => {
                is_tool = false;
                segs.push(Seg::Special(user));
                text(segs, &m.content);
                // the template writes the assistant tag after every user turn but the very last message
                if i != last {
                    segs.push(Seg::Special(assistant));
                }
            }
            "assistant" => {
                if is_tool {
                    if !dk::plant(74) {
                        mark(segs, marks, dk::OUTPUTS_END);
                    }
                    is_tool = false;
                }
                text(segs, deepseek_answer(&m.content));
                segs.push(Seg::Special(eos));
            }
            r if r == dk::CALLS_ROLE => {
                let (t, calls) = dk::read_calls_msg(&m.content).unwrap_or_else(|| (m.content.clone(), Vec::new()));
                if is_tool {
                    mark(segs, marks, dk::OUTPUTS_END);
                }
                is_tool = false;
                output_first = true;
                text(segs, deepseek_answer(&t));
                mark(segs, marks, dk::CALLS_BEGIN);
                for (n, (name, args)) in calls.iter().enumerate() {
                    if n > 0 {
                        text(segs, "\n");
                    }
                    mark(segs, marks, dk::CALL_BEGIN);
                    text(segs, "function");
                    mark(segs, marks, dk::SEP);
                    text(segs, &format!("{name}\n```json\n{args}\n```"));
                    mark(segs, marks, dk::CALL_END);
                }
                mark(segs, marks, dk::CALLS_END);
                segs.push(Seg::Special(eos));
            }
            "tool" => {
                is_tool = true;
                if output_first {
                    mark(segs, marks, dk::OUTPUTS_BEGIN);
                    mark(segs, marks, dk::OUTPUT_BEGIN);
                    text(segs, &m.content);
                    mark(segs, marks, dk::OUTPUT_END);
                    output_first = false;
                } else {
                    if !dk::plant(72) {
                        text(segs, "\n");
                    }
                    mark(segs, marks, dk::OUTPUT_BEGIN);
                    text(segs, &m.content);
                    mark(segs, marks, dk::OUTPUT_END);
                }
            }
            // system messages are in the joined text; any other role is skipped, as the template does
            _ => {}
        }
    }
    if is_tool {
        mark(segs, marks, dk::OUTPUTS_END);
    } else {
        segs.push(Seg::Special(assistant));
    }
}

/// One assistant message of GigaChat with calls: `assistant` + ROLE_SEP + text + `<|function_call|>` + `{"name": "NAME", "arguments": ARGS}` + MESSAGE_SEP. The
/// template writes ONLY the first call of a message (`message.tool_calls[0]`).
pub(super) fn gigachat_call(segs: &mut Vec<Seg>, content: &str, role_sep: u32, message_sep: u32, function_call: Option<u32>) {
    let (t, calls) = dk::read_calls_msg(content).unwrap_or_else(|| (content.to_string(), Vec::new()));
    text(segs, "assistant");
    segs.push(Seg::Special(role_sep));
    text(segs, &t);
    let n = if dk::plant(76) { calls.len() } else { calls.len().min(1) };
    for (name, args) in calls.iter().take(n) {
        match function_call {
            Some(id) => segs.push(Seg::Special(id)),
            None => text(segs, dk::FUNCTION_CALL),
        }
        text(segs, &format!("{{\"name\": \"{name}\", \"arguments\": {args}}}"));
    }
    segs.push(Seg::Special(message_sep));
}

#[cfg(test)]
#[path = "ds_tools_tests.rs"]
mod tests;
