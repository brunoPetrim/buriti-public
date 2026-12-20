//! DeepSeek-V4.1 inside the tokenizer (ROADMAP item 51): the special tokens, the `joyai-llm` pre-tokenizer and the chat prompt. A child module of
//! `tokenizer.rs` (declared there with `#[path]`), so it can use the private `Seg`, `split_markers` and the fields of the tokenizer.
//!
//! Read as TEXT from the official repository `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`chat_template.jinja`, `encoding/encoding.py`, `tokenizer.json`,
//! MIT) and from llama.cpp `src/llama-vocab.cpp` (MIT). The token types were read from the header of a public GGUF: `<think>`, `</think>` and the DSML
//! name token are user-defined (4) there, the role markers are control (3). Not compared with llama.cpp: no real vocabulary was run.
//!
//! The client's text never becomes one of the markers: template pieces are written as ids, everything from a message stays `Seg::Text`, and the
//! three user-defined markers are in `protected`.
//!
//! Not written (the template has them; the engine has no way to receive them): `latest_reminder`, `task` turns, `response_format`, images, tool
//! namespaces, `drop_thinking = false` without tools. Tool results keep the order the client sent (the template sorts them by call id).

use std::collections::HashMap;

use super::{is_number, split_markers, Seg, Tokenizer};
use crate::engine::ChatMsg;
use crate::tools::dsml as d;

/// Planted defects for the tests (`BURITI_PLANT_A27_DSPROMPT=<n>`).
#[cfg(test)]
thread_local!(pub(super) static PLANT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) });
#[cfg(test)]
fn planted(n: u8) -> bool {
    PLANT.with(|p| p.get()) == n || std::env::var("BURITI_PLANT_A27_DSPROMPT").is_ok_and(|v| v == n.to_string())
}
#[cfg(not(test))]
#[inline(always)]
fn planted(_n: u8) -> bool {
    false
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Ids {
    pub bos: u32,
    pub eos: u32,
    pub system: u32,
    pub user: u32,
    pub assistant: u32,
    pub think: u32,
    pub think_end: u32,
    pub dsml: u32,
}

impl Ids {
    /// Every marker: a client's text never becomes one of them.
    pub(super) fn protected(&self) -> [u32; 8] {
        [self.bos, self.eos, self.system, self.user, self.assistant, self.think, self.think_end, self.dsml]
    }
}

/// The ids of a `deepseek41` file, or the reason it is refused (another pre-tokenizer or template is refused, never guessed).
pub(super) fn ids(g: &crate::native::gguf::Gguf, to_id: &HashMap<String, u32>) -> Result<Ids, String> {
    let meta = |k: &str| g.meta.get(k).and_then(|v| v.as_str()).unwrap_or("");
    let pre = meta("tokenizer.ggml.pre");
    // the unsloth files name it "joyai-llm", which llama.cpp treats as "deepseek-v3"
    if pre != "joyai-llm" && pre != "deepseek-v3" {
        return Err(crate::errcode::coded("err_pretok", &[pre], format!("pre-tokenizer '{pre}' is not supported for DeepSeek-V4.1 (only 'joyai-llm' / 'deepseek-v3')")));
    }
    let tmpl = meta("tokenizer.chat_template");
    if !tmpl.is_empty() && !(tmpl.contains(d::SYSTEM) && tmpl.contains("Reasoning Effort: ") && tmpl.contains(d::DSML)) {
        return Err(crate::errcode::coded("err_chat_template", &["deepseek41"], "the chat template of the model (architecture 'deepseek41') is not a supported format; use llama.cpp".to_string()));
    }
    let find = |s: &str| to_id.get(s).copied().ok_or_else(|| format!("missing token: {s} (the model chat format is not recognised)"));
    Ok(Ids {
        bos: find("<｜begin▁of▁sentence｜>")?,
        eos: find("<｜end▁of▁sentence｜>")?,
        system: find(d::SYSTEM)?,
        user: find("<｜User｜>")?,
        assistant: find("<｜Assistant｜>")?,
        think: find("<think>")?,
        think_end: find("</think>")?,
        dsml: find(d::DSML)?,
    })
}

fn is_cjk(c: char) -> bool {
    // [一-龥぀-ゟ゠-ヿ]
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x30FF)
}

fn is_letter_or_mark(c: char) -> bool {
    matches!(crate::native::ucat::category(c), crate::native::ucat::LETTER | crate::native::ucat::MARK)
}

/// `[\p{P}\p{S}]`: what is neither a letter, a mark, a number, white space nor a control character. (Format characters and unassigned code
/// points fall in here too, unlike the real property.)
fn is_punct_or_symbol(c: char) -> bool {
    crate::native::ucat::category(c) == 0 && !c.is_whitespace() && !c.is_control()
}

/// One match of the third expression at `i`, or `None`.
fn match3(c: &[char], i: usize) -> Option<usize> {
    let n = c.len();
    let ch = c[i];
    let run = |mut k: usize, f: &dyn Fn(char) -> bool| {
        while k < n && f(c[k]) {
            k += 1;
        }
        k
    };
    // 1) ASCII punctuation followed by ASCII letters
    if ch.is_ascii_punctuation() && i + 1 < n && c[i + 1].is_ascii_alphabetic() && !planted(1) {
        return Some(run(i + 1, &|x| x.is_ascii_alphabetic()));
    }
    // 2) an optional character that is no CR, LF, letter, punctuation or symbol, then letters and marks
    let opt = ch != '\r' && ch != '\n' && crate::native::ucat::category(ch) != crate::native::ucat::LETTER && !is_punct_or_symbol(ch);
    if opt && i + 1 < n && is_letter_or_mark(c[i + 1]) {
        return Some(run(i + 1, &is_letter_or_mark));
    }
    if is_letter_or_mark(ch) {
        return Some(run(i, &is_letter_or_mark));
    }
    // 3) " "? punctuation or symbols, then CR / LF
    let j = if ch == ' ' { i + 1 } else { i };
    let k = run(j, &is_punct_or_symbol);
    if k > j {
        return Some(run(k, &|x| x == '\r' || x == '\n'));
    }
    // 4) \s*[\r\n]+ | \s+(?!\S) | \s+
    let ws = run(i, &char::is_whitespace);
    if ws > i {
        if let Some(m) = (i..ws).rev().find(|&m| c[m] == '\r' || c[m] == '\n') {
            return Some(m + 1);
        }
        return Some(if ws < n && ws - 1 > i { ws - 1 } else { ws });
    }
    None
}

/// The pieces `(start, end)` of the `joyai-llm` pre-tokenizer: three expressions applied in cascade (`\p{N}{1,3}`, the CJK runs, the DeepSeek
/// expression), each one inside the pieces the previous ones left, so a lookahead never sees past its piece.
pub(super) fn pieces(c: &[char]) -> Vec<(usize, usize)> {
    let n = c.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let number = is_number(c[i]) && !planted(2);
        let end = if number {
            let mut k = i + 1;
            while k < n && k - i < 3 && is_number(c[k]) {
                k += 1;
            }
            k
        } else {
            let cjk = is_cjk(c[i]);
            let mut k = i + 1;
            while k < n && is_cjk(c[k]) == cjk && (planted(2) || !is_number(c[k])) {
                k += 1;
            }
            k
        };
        if number {
            out.push((i, end));
        } else {
            let seg = &c[i..end];
            let mut p = 0;
            let mut gap = 0;
            while p < seg.len() {
                match match3(seg, p) {
                    Some(e) => {
                        if p > gap {
                            out.push((i + gap, i + p));
                        }
                        out.push((i + p, i + e));
                        p = e;
                        gap = e;
                    }
                    None => p += 1,
                }
            }
            if seg.len() > gap {
                out.push((i + gap, i + seg.len()));
            }
        }
        i = end;
    }
    out
}

/// The "Reasoning Effort" number of the template for the request's effort word.
fn budget(effort: Option<&str>) -> u32 {
    match effort {
        Some("minimal") | Some("low") => 50,
        Some("max") if !planted(3) => 100,
        _ => 75,
    }
}

enum Turn {
    Sys { text: String, tools: Option<String> },
    User { parts: Vec<String>, asks: bool },
    Asst { reasoning: String, content: String, calls: Vec<d::HistoryCall> },
}

/// The template's first two passes: tool results become parts of a user turn, consecutive user turns merge, the tools attach to the leading
/// system message (or to a new empty one).
fn turns(msgs: &[ChatMsg]) -> Vec<Turn> {
    let mut out: Vec<Turn> = Vec::new();
    let mut reasoning = String::new();
    for m in msgs {
        match m.role.as_str() {
            "system" | "developer" => out.push(Turn::Sys { text: m.content.clone(), tools: None }),
            d::TOOLS_ROLE => match out.first_mut() {
                Some(Turn::Sys { tools, .. }) if tools.is_none() => *tools = Some(m.content.clone()),
                _ => out.insert(0, Turn::Sys { text: String::new(), tools: Some(m.content.clone()) }),
            },
            "user" | "tool" => {
                let user = m.role == "user";
                let part = if user { m.content.clone() } else { format!("<tool_result>{}</tool_result>", m.content) };
                match out.last_mut() {
                    Some(Turn::User { parts, asks }) if !planted(4) => {
                        parts.push(part);
                        *asks |= user;
                    }
                    _ => out.push(Turn::User { parts: vec![part], asks: user }),
                }
            }
            d::REASONING_ROLE => reasoning = m.content.clone(),
            "assistant" => {
                let mut content = m.content.clone();
                let mut r = std::mem::take(&mut reasoning);
                // an answer sent back with its reasoning inside the text
                if let Some(at) = content.rfind("</think>") {
                    let head = content[..at].trim_start_matches("<think>").to_string();
                    content = content[at + "</think>".len()..].to_string();
                    if r.is_empty() {
                        r = head;
                    }
                }
                out.push(Turn::Asst { reasoning: r, content, calls: Vec::new() });
            }
            d::CALLS_ROLE => {
                let list = d::decode_history(&m.content);
                match out.last_mut() {
                    Some(Turn::Asst { calls, .. }) => calls.extend(list),
                    _ => out.push(Turn::Asst { reasoning: std::mem::take(&mut reasoning), content: String::new(), calls: list }),
                }
            }
            _ => {}
        }
    }
    out
}

/// A piece of the template's own text: its marker names become their ids.
fn fixed(segs: &mut Vec<Seg>, ids: &Ids, t: &str) {
    let marks = [("<think>", ids.think), ("</think>", ids.think_end), (d::DSML, ids.dsml)];
    for s in split_markers(t, &marks) {
        match s {
            Seg::Special(id) => segs.push(Seg::Special(id)),
            Seg::Text(x) => text(segs, &x),
        }
    }
}

/// The text of a client.
fn text(segs: &mut Vec<Seg>, t: &str) {
    if t.is_empty() {
        return;
    }
    match segs.last_mut() {
        Some(Seg::Text(s)) => s.push_str(t),
        _ => segs.push(Seg::Text(t.to_string())),
    }
}

/// The prompt of `chat_template.jinja` with `add_generation_prompt`.
pub(super) fn render(ids: &Ids, msgs: &[ChatMsg], thinking: bool, effort: Option<&str>) -> Vec<Seg> {
    let turns = turns(msgs);
    let asks = |i: usize, t: &Turn| match t {
        Turn::Sys { .. } => i > 0,
        Turn::User { asks, .. } => *asks || planted(5),
        Turn::Asst { .. } => false,
    };
    let last_user = turns.iter().enumerate().filter(|(i, t)| asks(*i, t)).map(|(i, _)| i).last();
    // tools anywhere keep the reasoning of every turn
    let drop = !turns.iter().any(|t| matches!(t, Turn::Sys { tools: Some(_), .. })) || planted(6);
    let after_last = |i: usize| last_user.is_none_or(|u| i > u);
    let mut segs = vec![Seg::Special(ids.bos)];
    for (i, turn) in turns.iter().enumerate() {
        if i == 0 {
            if thinking || matches!(turn, Turn::Sys { .. }) {
                segs.push(Seg::Special(ids.system));
            }
            if thinking {
                text(&mut segs, &format!("Reasoning Effort: {} (range 1-100, the higher the value, the more thorough the reasoning)\n\n", budget(effort)));
            }
        }
        match turn {
            Turn::Sys { text: t, tools } => {
                if i > 0 {
                    segs.push(Seg::Special(ids.system));
                }
                text(&mut segs, t);
                if let Some(schemas) = tools {
                    fixed(&mut segs, ids, d::TOOLS_HEAD);
                    text(&mut segs, schemas);
                    text(&mut segs, d::TOOLS_TAIL);
                }
            }
            Turn::User { parts, .. } => {
                segs.push(Seg::Special(ids.user));
                text(&mut segs, &parts.join("\n\n"));
            }
            Turn::Asst { reasoning, content, calls } => {
                if thinking && (!drop || after_last(i)) {
                    text(&mut segs, reasoning);
                    segs.push(Seg::Special(ids.think_end));
                }
                text(&mut segs, content);
                if !calls.is_empty() {
                    fixed(&mut segs, ids, "\n\n<｜DSML｜ calls>\n");
                    for (n, c) in calls.iter().enumerate() {
                        if n > 0 {
                            text(&mut segs, "\n");
                        }
                        fixed(&mut segs, ids, "<｜DSML｜ invoke name=\"");
                        text(&mut segs, &c.name);
                        text(&mut segs, "\">\n");
                        for (k, (key, string, value)) in c.args.iter().enumerate() {
                            if k > 0 {
                                text(&mut segs, "\n");
                            }
                            fixed(&mut segs, ids, "<｜DSML｜ parameter name=\"");
                            text(&mut segs, key);
                            text(&mut segs, if *string { "\" string=\"true\">" } else { "\" string=\"false\">" });
                            text(&mut segs, value);
                            fixed(&mut segs, ids, "</｜DSML｜ parameter>");
                        }
                        fixed(&mut segs, ids, "\n</｜DSML｜ invoke>");
                    }
                    fixed(&mut segs, ids, "\n</｜DSML｜ calls>");
                }
                segs.push(Seg::Special(ids.eos));
            }
        }
        // the transition to the answer: before an assistant turn, or at the end
        let next_is_asst = matches!(turns.get(i + 1), Some(Turn::Asst { .. }));
        let wants = matches!(turn, Turn::User { .. }) || (matches!(turn, Turn::Sys { .. }) && i > 0);
        if wants && (next_is_asst || i + 1 == turns.len()) {
            segs.push(Seg::Special(ids.assistant));
            // an earlier turn of a conversation without tools is closed at once
            let open = thinking && (!drop || last_user.is_none_or(|u| i >= u));
            segs.push(Seg::Special(if open { ids.think } else { ids.think_end }));
        }
    }
    segs
}

impl Tokenizer {
    /// The `</think>` id when `prompt` ends inside an open reasoning block of a DeepSeek-V4.1 model: the generation loop sends what comes
    /// before that token as `reasoning_content`. `None` for every other model.
    pub(crate) fn open_reasoning_end(&self, prompt: &[u32]) -> Option<u32> {
        let super::Chat::Dsv41 { ids } = self.chat else { return None };
        (prompt.last() == Some(&ids.think) && !planted(7)).then_some(ids.think_end)
    }
}

#[cfg(test)]
#[path = "prompt_tests.rs"]
mod tests;
