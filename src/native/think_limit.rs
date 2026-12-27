//! A limit on the thinking of a reasoning model, and the "answer now" button (A64-THINK). Off unless the request asks for it: then nothing here runs.
//!
//! When the model has thought for `limit` tokens, or the person asks for the answer, the engine writes the end of the thinking itself (a short sentence
//! and `</think>`, or the change to the final channel of gpt-oss) and the model goes on from there. The tokens written this way go through the ordinary
//! generation loop, so the KV cache, the draft models, the GPU and the shared batches see them as any other token.
//! It trades quality for time: a hard question whose thinking is cut can be answered worse. The page says so.
//!
//! Test-only planted defects, `BURITI_PLANT_A64_THINK=<n>`: 1 the limit is ignored, 2 the button is ignored, 3 what comes before the thinking counts as thinking, 4 no room is
//! left for the answer, 5 a prompt that opens the thinking is not seen, 6 a thinking that ended by itself is closed again, 7 the end of the gpt-oss
//! thinking is written without the final channel, 8 a button pressed after the end of the answer is kept, 9 the cut may split a character.

use std::{
    cell::RefCell,
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use super::{gptoss::harmony::HarmonyIds, tokenizer::Tokenizer};

const OPEN: &str = "<think>";
const CLOSE: &str = "</think>";
/// The sentence that the Qwen team suggests for a thinking that is cut short; the model reads it as its own words.
const LAST_WORDS: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n";
/// How long the cut waits for the end of a character of several tokens.
const PATIENCE: usize = 8;

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A64_THINK").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// What one request asks for.
#[derive(Clone, Debug, Default)]
pub struct Ask {
    pub limit: Option<usize>,
    /// set by `/api/answer-now`
    pub now: Option<Arc<AtomicBool>>,
}

thread_local! {
    static CURRENT: RefCell<Option<Ask>> = const { RefCell::new(None) };
}

/// The request that this thread generates for, until the guard goes away (as `draft::enter`).
pub struct Entered(Option<Ask>);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.with(|c| *c.borrow_mut() = self.0.take());
    }
}

pub fn enter(ask: Option<Ask>) -> Entered {
    Entered(CURRENT.with(|c| c.replace(ask.filter(|a| a.limit.is_some() || a.now.is_some()))))
}

/// The marks of the thinking in the vocabulary of a model.
#[derive(Clone, Debug)]
pub(crate) struct Marks {
    pub open: Option<u32>,
    pub close: Option<u32>,
    pub harmony: Option<HarmonyIds>,
    /// what the engine writes to end the thinking
    pub ending: Vec<u32>,
}

impl Marks {
    pub(crate) fn of(tok: &Tokenizer) -> Marks {
        if let Some(h) = tok.harmony_ids() {
            let mut ending = vec![h.end, h.start];
            ending.extend(tok.encode_plain("assistant"));
            ending.push(h.channel);
            ending.extend(tok.encode_plain(if plant(7) { "analysis" } else { "final" }));
            ending.push(h.message);
            return Marks { open: None, close: None, harmony: Some(h), ending };
        }
        let close = tok.token_named(CLOSE);
        let mut ending = tok.encode_plain(LAST_WORDS);
        match close {
            Some(id) => ending.push(id),
            None => ending.extend(tok.encode_plain(CLOSE)),
        }
        ending.extend(tok.encode_plain("\n\n"));
        Marks { open: tok.token_named(OPEN), close, harmony: None, ending }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Where {
    /// nothing but white space or the start of `<think>` so far (gpt-oss: outside the analysis)
    Start,
    Inside,
    /// the answer is being written: nothing more to do
    Done,
}

pub(crate) struct Limiter {
    limit: Option<usize>,
    now: Option<Arc<AtomicBool>>,
    marks: Marks,
    at: Where,
    /// tokens of thinking so far
    count: usize,
    /// the end of the text, enough to see a mark that is written with several tokens
    seen: Vec<u8>,
    /// gpt-oss: between `<|channel|>` and `<|message|>`
    header: bool,
    queue: VecDeque<u32>,
}

impl Limiter {
    /// `prompt_end` = the text of the last tokens of the prompt; `inside` = the prompt is known to end inside the thinking.
    pub fn new(ask: Ask, marks: Marks, prompt_end: &str, inside: bool, max_new: usize) -> Limiter {
        // a limit of the size of the whole answer would leave no room for the answer itself
        let room = if plant(4) { max_new } else { (max_new - max_new / 4).max(1) };
        let opened = marks.harmony.is_none() && (inside || prompt_end.trim_end().ends_with(OPEN)) && !plant(5);
        Limiter {
            limit: ask.limit.map(|l| l.clamp(1, room)),
            now: ask.now,
            marks,
            at: if opened { Where::Inside } else { Where::Start },
            count: 0,
            seen: Vec::new(),
            header: false,
            queue: VecDeque::new(),
        }
    }

    /// For the request of this thread; `None` when it asks for nothing.
    pub(super) fn here(tok: &Tokenizer, prompt: &[u32], max_new: usize) -> Option<Limiter> {
        let ask = CURRENT.with(|c| c.borrow().clone())?;
        let end = tok.render_all(&prompt[prompt.len().saturating_sub(12)..]);
        Some(Limiter::new(ask, Marks::of(tok), &end, tok.open_reasoning_end(prompt).is_some(), max_new))
    }

    /// The token the engine writes itself at this step, or `None` = the model chooses. `split` = the last character is not complete yet.
    pub fn forced(&mut self, split: bool) -> Option<u32> {
        if let Some(t) = self.queue.pop_front() {
            return Some(t);
        }
        if self.at != Where::Inside && !(plant(6) && self.count > 0) {
            return None;
        }
        let over = self.limit.is_some_and(|l| self.count >= l) && !plant(1);
        let asked = self.now.as_ref().is_some_and(|n| n.load(Ordering::SeqCst)) && !plant(2);
        if !over && !asked {
            return None;
        }
        // a character may take several tokens: wait for its end, but not for ever
        if split && self.limit.is_none_or(|l| self.count < l + PATIENCE) && !plant(9) {
            return None;
        }
        self.at = Where::Done;
        self.count = 0;
        self.queue = self.marks.ending.iter().copied().collect();
        self.queue.pop_front()
    }

    /// Every token of the answer, written by the model or by `forced`, with its bytes.
    pub fn saw(&mut self, id: u32, bytes: &[u8]) {
        if self.at == Where::Done {
            return;
        }
        if self.at == Where::Inside || plant(3) {
            self.count += 1;
        }
        if let Some(h) = self.marks.harmony {
            if id == h.channel {
                self.header = true;
                self.seen.clear();
            } else if id == h.message && self.header {
                self.header = false;
                let name = String::from_utf8_lossy(&self.seen).trim_start().to_string();
                self.at = if name.starts_with("analysis") {
                    Where::Inside
                } else if name.starts_with("final") {
                    Where::Done
                } else {
                    Where::Start
                };
            } else if id == h.end {
                self.at = Where::Start;
            } else if self.header && self.seen.len() < 64 {
                self.seen.extend_from_slice(bytes);
            }
            return;
        }
        self.seen.extend_from_slice(bytes);
        match self.at {
            Where::Start => {
                let from = self.seen.iter().position(|b| !b.is_ascii_whitespace()).unwrap_or(self.seen.len());
                let t = &self.seen[from..];
                if self.marks.open == Some(id) || t.starts_with(OPEN.as_bytes()) {
                    self.at = Where::Inside;
                    self.seen.clear();
                } else if !OPEN.as_bytes().starts_with(t) {
                    self.at = Where::Done; // this model answers without thinking
                }
            }
            Where::Inside => {
                if self.marks.close == Some(id) || self.seen.windows(CLOSE.len()).any(|w| w == CLOSE.as_bytes()) {
                    self.at = Where::Done;
                }
                let cut = self.seen.len().saturating_sub(CLOSE.len());
                self.seen.drain(..cut);
            }
            Where::Done => {}
        }
    }
}
