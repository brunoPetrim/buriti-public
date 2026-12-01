//! `logprobs` for the `/v1` API (D91).
//!
//! The numbers are the **log-softmax of the model's raw logits**: before the repetition/frequency/presence penalties, the
//! temperature, the top-k/top-p/min-p cuts and the grammar mask of `response_format`. They describe the model, not the sampler
//! (llama-server's default does the same). So the token that was sampled is not necessarily the first of `top_logprobs`, and
//! under a grammar it can have a very low value.
//!
//! This file holds the three parts that are independent of a model: reading the request fields, the engine-side `Tracker`
//! (one entry per generated token, released together with the text it belongs to) and the helpers `openai.rs` uses to put the
//! pieces of a stream back together.

use serde_json::{json, Map, Value};

/// Largest `top_logprobs` of `/v1/chat/completions` (OpenAI's limit).
pub const MAX_CHAT_TOP: u64 = 20;
/// Largest `logprobs` of `/v1/completions` (OpenAI's limit).
pub const MAX_COMPLETION_TOP: u64 = 5;

// ---------------------------------------------------------------- request

fn field<'a>(body: &'a Value, key: &str) -> Option<&'a Value> {
    body.get(key).filter(|v| !v.is_null())
}

/// Chat: `logprobs` (boolean) and `top_logprobs` (0..=20, only with `logprobs: true`). `Some(n)` = requested with `n`
/// alternatives per token.
pub fn parse_chat(body: &Value) -> Result<Option<usize>, &'static str> {
    let on = match field(body, "logprobs") {
        None => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err("`logprobs` must be true or false in /v1/chat/completions."),
    };
    let top = match field(body, "top_logprobs") {
        None => None,
        Some(v) => match v.as_u64() {
            Some(n) if n <= MAX_CHAT_TOP => Some(n as usize),
            _ => return Err("`top_logprobs` must be an integer from 0 to 20."),
        },
    };
    match (on, top) {
        (false, Some(_)) => Err("`top_logprobs` requires `logprobs: true`."),
        (false, None) => Ok(None),
        (true, n) => Ok(Some(n.unwrap_or(0))),
    }
}

/// Completions (legacy API): `logprobs` is the number of alternatives (0..=5). `echo` is not implemented, so it is refused
/// together with `logprobs` (the client would expect the log-probabilities of the prompt too).
pub fn parse_completions(body: &Value) -> Result<Option<usize>, &'static str> {
    if field(body, "top_logprobs").is_some() {
        return Err("`top_logprobs` only exists in /v1/chat/completions; /v1/completions takes `logprobs` as a number from 0 to 5.");
    }
    let n = match field(body, "logprobs") {
        None => return Ok(None),
        Some(v) => match v.as_u64() {
            Some(n) if n <= MAX_COMPLETION_TOP => n as usize,
            _ => return Err("`logprobs` must be an integer from 0 to 5 in /v1/completions."),
        },
    };
    if field(body, "echo").is_some_and(|e| e != &Value::Bool(false)) {
        return Err("`echo` is not supported, so it cannot be combined with `logprobs` (the prompt's log-probabilities are not returned).");
    }
    Ok(Some(n))
}

// ---------------------------------------------------------------- engine side

/// One generated token waiting for its text to be sent.
struct Entry {
    /// byte position, in the text given to the stop filter, of the first byte of this token
    start: usize,
    /// same, one past its last byte
    end: usize,
    bytes: Vec<u8>,
    logprob: f32,
    top: Vec<(Vec<u8>, f32)>,
}

/// Collects the log-probabilities of one generation. Call order for each generated token: `capture` (before anything changes
/// the logits), `token` (once sampled), `text` (what the UTF-8 decoder released), `release` (what the stop filter let out).
/// At the end, `finish`.
///
/// An entry is sent together with (never before) the text that holds all its bytes, so with `stop` texts the entries stay
/// behind while the filter holds the text back, and those that start after the cut are dropped. A token that straddles the cut
/// is kept whole.
pub struct Tracker {
    top_n: usize,
    /// chat shape (`content[]`) or the legacy completions shape (`tokens`, `token_logprobs`, `top_logprobs`, `text_offset`)
    chat: bool,
    raw: Vec<f32>,
    pending: std::collections::VecDeque<Entry>,
    /// all the text given to the stop filter so far
    decoded: String,
    /// bytes of `decoded` that have left the stop filter
    sent: usize,
    /// (byte position, characters before it) of the last `text_offset`, so that each one costs only the new text
    cursor: (usize, usize),
    emitted: bool,
}

/// `(natural log of the sum of exp(logit))`, in f64.
fn log_sum_exp(logits: &[f32]) -> f64 {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    max + logits.iter().map(|&l| (l as f64 - max).exp()).sum::<f64>().ln()
}

/// The `n` largest logits, in decreasing order (ties by id).
fn top_ids(logits: &[f32], n: usize) -> Vec<u32> {
    let n = n.min(logits.len());
    if n == 0 {
        return Vec::new();
    }
    let by = |a: &u32, b: &u32| logits[*b as usize].total_cmp(&logits[*a as usize]).then(a.cmp(b));
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    if n < idx.len() {
        idx.select_nth_unstable_by(n - 1, by);
        idx.truncate(n);
    }
    idx.sort_unstable_by(by);
    idx
}

impl Tracker {
    pub fn new(top_n: usize, chat: bool) -> Self {
        Tracker { top_n, chat, raw: Vec::new(), pending: Default::default(), decoded: String::new(), sent: 0, cursor: (0, 0), emitted: false }
    }

    /// Keeps a copy of the raw logits: the grammar mask and the penalties change them in place afterwards.
    pub fn capture(&mut self, logits: &[f32]) {
        self.raw.clear();
        self.raw.extend_from_slice(logits);
    }

    /// The token chosen from the captured logits. `incomplete` = bytes the UTF-8 decoder is still holding (before this token).
    pub fn token(&mut self, id: u32, incomplete: usize, bytes_of: impl Fn(u32) -> Vec<u8>) {
        let lse = log_sum_exp(&self.raw);
        let raw = &self.raw;
        let lp = |i: u32| (raw.get(i as usize).map_or(f32::NEG_INFINITY, |&l| l) as f64 - lse).max(f32::MIN as f64) as f32;
        let top = top_ids(raw, self.top_n).into_iter().map(|i| (bytes_of(i), lp(i))).collect();
        let start = self.decoded.len() + incomplete;
        self.pending.push_back(Entry { start, end: start, bytes: bytes_of(id), logprob: lp(id), top });
    }

    /// The text the UTF-8 decoder released for the last token, and the bytes it still holds.
    pub fn text(&mut self, text: &str, incomplete: usize) {
        self.decoded.push_str(text);
        if let Some(e) = self.pending.back_mut() {
            e.end = self.decoded.len() + incomplete;
        }
    }

    /// `n` more bytes left the stop filter: returns the entries whose text is now complete, if any.
    pub fn release(&mut self, n: usize) -> Option<Value> {
        self.sent += n;
        let mut ready = Vec::new();
        while self.pending.front().is_some_and(|e| e.end <= self.sent) {
            ready.extend(self.pending.pop_front());
        }
        (!ready.is_empty()).then(|| self.shape(ready))
    }

    /// End of the generation, after `n` more bytes of held text. If text was cut off (a `stop` match), only the entries that
    /// start before the cut remain; otherwise all of them (including a character left incomplete by `max_tokens`).
    /// Returns `None` only if there is nothing to add to what was already sent.
    pub fn finish(&mut self, n: usize) -> Option<Value> {
        self.sent += n;
        let cut = self.sent < self.decoded.len();
        let sent = self.sent;
        let rest: Vec<Entry> = self.pending.drain(..).filter(|e| !cut || e.start < sent).collect();
        (!rest.is_empty() || !self.emitted).then(|| self.shape(rest))
    }

    /// Characters of the generated text before byte `pos` (a position inside a character counts as the start of it).
    fn char_offset(&mut self, pos: usize) -> usize {
        let mut pos = pos.min(self.decoded.len());
        while !self.decoded.is_char_boundary(pos) {
            pos -= 1;
        }
        let (at, chars) = self.cursor;
        let n = if pos >= at { chars + self.decoded[at..pos].chars().count() } else { self.decoded[..pos].chars().count() };
        self.cursor = (pos, n);
        n
    }

    fn shape(&mut self, entries: Vec<Entry>) -> Value {
        self.emitted = true;
        if self.chat {
            let one = |bytes: &[u8], lp: f32| json!({ "token": String::from_utf8_lossy(bytes), "logprob": lp, "bytes": bytes });
            let content: Vec<Value> = entries
                .iter()
                .map(|e| {
                    let mut v = one(&e.bytes, e.logprob);
                    v["top_logprobs"] = e.top.iter().map(|(b, lp)| one(b, *lp)).collect();
                    v
                })
                .collect();
            return json!({ "content": content });
        }
        let (mut tokens, mut lps, mut tops, mut offsets) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for e in entries {
            // legacy shape: the alternatives are a map token -> logprob; the sampled token is always in it (as OpenAI does)
            let mut map = Map::new();
            for (b, lp) in e.top.iter().map(|(b, lp)| (b, *lp)).chain([(&e.bytes, e.logprob)]) {
                map.entry(legacy_token(b)).or_insert_with(|| json!(lp)); // same text twice: keep the first (the likelier one)
            }
            offsets.push(self.char_offset(e.start));
            tokens.push(legacy_token(&e.bytes));
            lps.push(e.logprob);
            tops.push(Value::Object(map));
        }
        json!({ "tokens": tokens, "token_logprobs": lps, "top_logprobs": tops, "text_offset": offsets })
    }
}

/// The legacy shape has no `bytes` field: a piece that is not valid UTF-8 on its own (part of a character) is written as
/// `bytes:\xe2\x82`, so that nothing is lost.
fn legacy_token(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => format!("bytes:{}", bytes.iter().map(|b| format!("\\x{b:02x}")).collect::<String>()),
    }
}

// ---------------------------------------------------------------- response side

/// Appends the `logprobs` object of one stream chunk to the accumulated one (both shapes are objects of arrays).
pub fn merge(acc: &mut Value, part: &Value) {
    let Some(part) = part.as_object() else { return };
    let Some(all) = acc.as_object_mut() else {
        *acc = Value::Object(part.clone());
        return;
    };
    for (k, v) in part {
        match (all.get_mut(k).and_then(Value::as_array_mut), v.as_array()) {
            (Some(a), Some(b)) => a.extend(b.iter().cloned()),
            _ => {
                all.insert(k.clone(), v.clone());
            }
        }
    }
}

/// Cuts the alternatives of an engine event down to the number requested. Only llama-server's events need it: it returns
/// nothing at all with 0 alternatives, so it is asked for at least 1.
pub fn trim_event(mut v: Value, n: usize) -> Value {
    if let Some(content) = v.pointer_mut("/choices/0/logprobs/content").and_then(Value::as_array_mut) {
        for e in content {
            if let Some(top) = e.get_mut("top_logprobs").and_then(Value::as_array_mut) {
                top.truncate(n);
            }
        }
    }
    v
}

#[cfg(test)]
#[path = "logprobs_http_tests.rs"]
mod http_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_fields() {
        let p = |v: Value| parse_chat(&v);
        assert_eq!(p(json!({})), Ok(None));
        assert_eq!(p(json!({ "logprobs": false })), Ok(None));
        assert_eq!(p(json!({ "logprobs": null, "top_logprobs": null })), Ok(None));
        assert_eq!(p(json!({ "logprobs": true })), Ok(Some(0)));
        assert_eq!(p(json!({ "logprobs": true, "top_logprobs": 0 })), Ok(Some(0)));
        assert_eq!(p(json!({ "logprobs": true, "top_logprobs": 20 })), Ok(Some(20)));
        for bad in [
            json!({ "logprobs": 1 }),
            json!({ "logprobs": "true" }),
            json!({ "logprobs": true, "top_logprobs": 21 }),
            json!({ "logprobs": true, "top_logprobs": -1 }),
            json!({ "logprobs": true, "top_logprobs": 1.5 }),
            json!({ "logprobs": true, "top_logprobs": "5" }),
            json!({ "top_logprobs": 3 }),
            json!({ "logprobs": false, "top_logprobs": 0 }),
        ] {
            assert!(p(bad.clone()).is_err(), "{bad}");
        }
    }

    #[test]
    fn completion_fields() {
        let p = |v: Value| parse_completions(&v);
        assert_eq!(p(json!({})), Ok(None));
        assert_eq!(p(json!({ "logprobs": null })), Ok(None));
        assert_eq!(p(json!({ "logprobs": 0 })), Ok(Some(0)));
        assert_eq!(p(json!({ "logprobs": 5, "echo": false })), Ok(Some(5)));
        assert_eq!(p(json!({ "echo": true })), Ok(None)); // without logprobs nothing changes (echo stays ignored, as before)
        for bad in [
            json!({ "logprobs": 6 }),
            json!({ "logprobs": -1 }),
            json!({ "logprobs": true }),
            json!({ "logprobs": 2.0 }),
            json!({ "top_logprobs": 2 }),
            json!({ "logprobs": 1, "echo": true }),
        ] {
            assert!(p(bad.clone()).is_err(), "{bad}");
        }
    }

    /// Fake vocabulary; ids 10 and 11 are the two halves of the euro sign (e2 82 | ac).
    fn bytes_of(id: u32) -> Vec<u8> {
        match id {
            0 => b"a".to_vec(),
            1 => "ção ".as_bytes().to_vec(),
            2 => b"ST".to_vec(),
            3 => b"OP".to_vec(),
            4 => b"xS".to_vec(),
            10 => vec![0xE2, 0x82],
            11 => vec![0xAC],
            _ => b"?".to_vec(),
        }
    }

    /// Runs the tracker exactly as `native::run` does, with the real UTF-8 decoder and stop filter. Returns the chunks as
    /// (text sent, logprobs sent).
    fn drive(ids: &[u32], stops: &[&str], chat: bool, top_n: usize) -> Vec<(String, Option<Value>)> {
        let stops: Vec<String> = stops.iter().map(|s| s.to_string()).collect();
        let (mut utf8, mut stopper) = (crate::native::Utf8Stream::default(), crate::native::Stopper::new(&stops, None));
        let mut t = Tracker::new(top_n, chat);
        let mut out = Vec::new();
        for &id in ids {
            let mut logits = vec![0f32; 12];
            logits[id as usize] = 2.0;
            t.capture(&logits);
            t.token(id, utf8.pending(), bytes_of);
            let text = utf8.push(&bytes_of(id));
            t.text(&text, utf8.pending());
            let (o, hit) = stopper.push(&text);
            let lp = t.release(o.len());
            if !o.is_empty() || lp.is_some() {
                out.push((o, lp));
            }
            if hit {
                break;
            }
        }
        let rest = stopper.flush();
        let lp = t.finish(rest.len());
        out.push((rest, lp));
        out
    }

    fn collect(chunks: &[(String, Option<Value>)]) -> (String, Value) {
        let mut all = Value::Null;
        let mut text = String::new();
        for (t, lp) in chunks {
            text.push_str(t);
            if let Some(lp) = lp {
                merge(&mut all, lp);
            }
        }
        (text, all)
    }

    fn bytes_in(content: &Value) -> Vec<u8> {
        content.as_array().unwrap().iter().flat_map(|e| e["bytes"].as_array().unwrap().iter().map(|b| b.as_u64().unwrap() as u8)).collect()
    }

    #[test]
    fn split_character_has_the_raw_bytes_and_arrives_with_the_text() {
        let chunks = drive(&[0, 10, 11, 0], &[], true, 1);
        let (text, lp) = collect(&chunks);
        assert_eq!(text, "a€a");
        assert_eq!(bytes_in(&lp["content"]), text.as_bytes(), "the bytes of all tokens are the text");
        assert_eq!(lp["content"][1]["bytes"], json!([0xE2, 0x82]));
        assert_eq!(lp["content"][2]["bytes"], json!([0xAC]));
        // the first half is not announced before the character is on the wire: both halves come in the chunk of the "€"
        let euro = chunks.iter().find(|(t, _)| t == "€").expect("chunk with the euro sign");
        assert_eq!(euro.1.as_ref().unwrap()["content"].as_array().unwrap().len(), 2);
        // top_logprobs: n entries, the chosen token first here (its logit is the largest)
        assert_eq!(lp["content"][0]["top_logprobs"].as_array().unwrap().len(), 1);
        assert_eq!(lp["content"][0]["top_logprobs"][0]["token"], "a");
    }

    #[test]
    fn text_offset_counts_characters_not_bytes() {
        let (text, lp) = collect(&drive(&[1, 10, 11, 1, 0], &[], false, 2));
        assert_eq!(text, "ção €ção a");
        assert_eq!(lp["text_offset"], json!([0, 4, 4, 5, 9]), "both halves of the euro sign point at the same character");
        assert_eq!(lp["tokens"], json!(["ção ", "bytes:\\xe2\\x82", "bytes:\\xac", "ção ", "a"]));
        assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), 5);
        assert_eq!(lp["top_logprobs"].as_array().unwrap().len(), 5);
        assert!(lp["top_logprobs"][0].as_object().unwrap().len() >= 2);
    }

    #[test]
    fn stop_text_drops_the_tokens_after_the_cut_and_keeps_the_straddling_one() {
        // "a" "xS" "T"... the stop "ST" begins in the middle of "xS": that token stays whole, the following ones go
        let (text, lp) = collect(&drive(&[0, 4, 3, 0], &["SOP"], true, 0));
        assert_eq!(text, "ax");
        assert_eq!(lp["content"].as_array().unwrap().iter().map(|e| e["token"].as_str().unwrap()).collect::<Vec<_>>(), ["a", "xS"]);
        // a stop that is exactly some tokens: none of them is reported
        let (text, lp) = collect(&drive(&[0, 2, 3], &["STOP"], false, 0));
        assert_eq!(text, "a");
        assert_eq!(lp["tokens"], json!(["a"]));
        // a held-back piece that turns out not to be a stop is reported, once, in order
        let chunks = drive(&[0, 2, 0], &["STOP"], true, 0);
        let (text, lp) = collect(&chunks);
        assert_eq!(text, "aSTa");
        assert_eq!(bytes_in(&lp["content"]), b"aSTa");
        // while "ST" is held back its entry is held back too: entries never run ahead of the text
        let (mut text_bytes, mut entry_bytes) = (0, 0);
        for (t, part) in &chunks {
            text_bytes += t.len();
            entry_bytes += part.as_ref().map_or(0, |p| bytes_in(&p["content"]).len());
            assert!(entry_bytes <= text_bytes, "entries ran ahead of the text: {entry_bytes} > {text_bytes}");
        }
    }

    #[test]
    fn character_left_incomplete_at_the_end_is_still_reported() {
        let (text, lp) = collect(&drive(&[0, 10], &[], true, 0));
        assert_eq!(text, "a");
        assert_eq!(lp["content"][1]["bytes"], json!([0xE2, 0x82]));
    }

    #[test]
    fn nothing_generated_gives_empty_arrays() {
        let (_, lp) = collect(&drive(&[], &[], true, 3));
        assert_eq!(lp, json!({ "content": [] }));
        let (_, lp) = collect(&drive(&[], &[], false, 3));
        assert_eq!(lp, json!({ "tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": [] }));
    }

    #[test]
    fn values_are_the_log_softmax_and_the_alternatives_are_sorted() {
        let logits = [1.0f32, 3.0, -2.0, 2.0];
        let mut t = Tracker::new(3, true);
        t.capture(&logits);
        t.token(2, 0, |i| vec![b'0' + i as u8]);
        t.text("2", 0);
        let lp = t.release(1).unwrap();
        let sum: f64 = logits.iter().map(|&l| (l as f64).exp()).sum();
        let want = |i: usize| logits[i] as f64 - sum.ln();
        let e = &lp["content"][0];
        assert!((e["logprob"].as_f64().unwrap() - want(2)).abs() < 1e-6, "{e}");
        let top = e["top_logprobs"].as_array().unwrap();
        assert_eq!(top.iter().map(|x| x["token"].as_str().unwrap()).collect::<Vec<_>>(), ["1", "3", "0"]);
        for (x, i) in top.iter().zip([1, 3, 0]) {
            assert!((x["logprob"].as_f64().unwrap() - want(i)).abs() < 1e-6, "{x}");
        }
        // more alternatives than the vocabulary: all of it, sorted, no panic
        assert_eq!(top_ids(&logits, 10), [1, 3, 0, 2]);
        // a vocabulary large enough for the partial selection to leave the head out of order, against a full sort
        let big: Vec<f32> = (0..5000).map(|i| ((i as f32) * 12.9898).sin() * 40.0).collect();
        let mut full: Vec<u32> = (0..big.len() as u32).collect();
        full.sort_by(|&a, &b| big[b as usize].total_cmp(&big[a as usize]).then(a.cmp(&b)));
        for n in [1, 5, 20, 100] {
            assert_eq!(top_ids(&big, n), full[..n], "top {n}");
        }
    }

    #[test]
    fn merge_concatenates_and_trim_cuts() {
        let mut acc = Value::Null;
        merge(&mut acc, &Value::Null);
        assert!(acc.is_null());
        merge(&mut acc, &json!({ "content": [1] }));
        merge(&mut acc, &json!({ "content": [2, 3] }));
        assert_eq!(acc, json!({ "content": [1, 2, 3] }));
        let ev = json!({ "choices": [{ "logprobs": { "content": [{ "top_logprobs": [1, 2] }, { "top_logprobs": [3] }] } }] });
        assert_eq!(trim_event(ev.clone(), 0)["choices"][0]["logprobs"]["content"][0]["top_logprobs"], json!([]));
        assert_eq!(trim_event(ev.clone(), 5), ev);
        assert_eq!(trim_event(json!({ "choices": [] }), 0), json!({ "choices": [] }));
    }
}
