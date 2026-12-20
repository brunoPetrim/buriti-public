//! The Whisper decoding loop (A25-WHISPER, wh2): special-token prompt, language detection, the logit rules (blank
//! suppression, timestamp pairing, initial cap, monotonic timestamps, timestamp-versus-text), greedy sampling,
//! temperature fallback, no-speech, segments from the timestamp tokens and how far the window advances.
//!
//! Rules: docs/specs/Whisper-in-Rust.md sections 4.4 and 4.6 (read from whisper.cpp master, NOT yet re-read against
//! the tag of the validated binary, spec risk R2). One call decodes ONE 30 s window of encoder output.
//!
//! The caller (wh3) owns the window loop:
//! - segment times are relative to the START of the window: add `seek_s` (the window offset) yourself;
//! - the next window starts at `seek_s + advance_s` (from `decode_window_ex`; with the plain `decode_window` use
//!   the end of the last segment, or 30 s when there is none, and 30 s after a single-timestamp ending);
//! - history conditioning: keep the token ids that `WindowResult::history` gives back and pass them in
//!   `WindowParams::past` for the next window (whisper.cpp's `prompt_past1`: timestamps included, rolled over all
//!   windows). This module uses them only below temperature 0.5 and caps them; the caller clears them for the last
//!   5 s of audio. `DecodeOptions::prompt` is the user's initial prompt, used when `past` is empty.
//!
//! Greedy decoding at temperature 0 is the loop of this file; beam search and the sampling of the fallback temperatures
//! (`best_of` decoders) run in `beam.rs` with the generators of `rng.rs`, so they draw what whisper.cpp draws. Word
//! timestamps come from the cross-attention (`align.rs`). Left out on purpose: `suppress_nst`, tinydiarize, `max_len`
//! splitting.
//! When a window ends with text followed by one timestamp, the whole window is consumed (whisper.cpp's "single
//! timestamp ending"); otherwise the next window starts at the last timestamp and the text after it is dropped, to be
//! decoded again.
//! Always on, as in the server defaults: the temperature ladder t, t+0.2, ... <= 1.0 with the entropy (2.4) and
//! log-probability (-1.0) / no-speech (0.6) thresholds.

use super::{
    align::{alignment_heads, words_from_attention, words_per_segment, Word},
    beam::{run_decoders, MAX_BEAM},
    decoder::{DecoderSession, WhisperDecoder},
    reader::WhisperBin,
    rng::Samplers,
    tokens::{encode_prompt, plant, plant26, plant27, plant28, plant29, space_token, token_bytes, Specials, TextStream, LANG_CODES, TS_STEP_S},
};

#[derive(Default)]
pub struct DecodeOptions {
    /// `None` or `"auto"`: detect it on this window; otherwise a two-letter code of the table.
    pub language: Option<String>,
    pub translate: bool,
    pub timestamps: bool,
    /// first temperature of the ladder (0 = greedy)
    pub temperature: f32,
    /// the user's initial prompt (whisper.cpp `initial_prompt`), tokenised by the greedy longest match
    pub prompt: Option<String>,
    /// cap on the generated tokens of one window; 0 = the default (`n_text_ctx / 2 - 4`)
    pub max_tokens: usize,
    /// fill `Segment::words` from the cross-attention
    pub word_timestamps: bool,
    /// beam width at temperature 0; 0 or 1 = greedy
    pub beam_size: usize,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Segment {
    /// seconds from the START OF THE WINDOW
    pub start_s: f32,
    pub end_s: f32,
    /// raw text, usually with a leading space; the caller trims
    pub text: String,
    /// the text tokens of the segment (no timestamps, no specials), for the next window's history
    pub tokens: Vec<u32>,
    /// word times from the start of the window; empty unless asked for
    pub words: Vec<Word>,
}

/// Extra, optional parameters of a window (kept out of `DecodeOptions` to leave the shared contract as it is).
pub struct WindowParams {
    /// Frames (10 ms) of audio left in the clip from the start of this window (NOT capped at 3000: the end-of-audio
    /// rule compares the last timestamp with it); the last window of a clip has fewer than 3000.
    pub audio_frames: usize,
    /// Rolling history (token ids) of the windows before this one.
    pub past: Vec<u32>,
    /// The generators of the clip (shared by all its windows).
    pub samplers: Samplers,
}

impl Default for WindowParams {
    fn default() -> Self {
        WindowParams { audio_frames: 3000, past: Vec::new(), samplers: Samplers::default() }
    }
}

pub struct WindowResult {
    pub segments: Vec<Segment>,
    /// How far the next window starts after this one starts, in seconds (the last timestamp, or the whole window).
    pub advance_s: f32,
    /// The same in 10 ms frames.
    pub advance_frames: usize,
    /// Whisper's own verdict that this window is silence or noise (no segments are returned then).
    pub no_speech: bool,
    pub no_speech_prob: f32,
    pub avg_logprob: f32,
    /// Language used (the detected one in auto mode).
    pub language: String,
    /// Temperature of the attempt that produced the result.
    pub temperature: f32,
    /// The text tokens of the window that count.
    pub text_tokens: Vec<u32>,
    /// The history for the next window: what this window's prompt used, then its result ids (timestamps included).
    pub history: Vec<u32>,
}

// ---------------------------------------------------------------- logit rules (pure functions)

const NEG: f32 = f32::NEG_INFINITY;
/// max initial timestamp: 1.0 s in units of 0.02 s
const MAX_INITIAL_TS: usize = 50;
pub(crate) const ENTROPY_THOLD: f64 = 2.4;
const LOGPROB_THOLD: f32 = -1.0;
const NO_SPEECH_THOLD: f32 = 0.6;
pub(crate) const ENTROPY_WINDOW: usize = 32;

pub struct Rules<'a> {
    pub sp: &'a Specials,
    /// id of the single-space token (suppressed together with `eot` at the first generated token)
    pub space_id: Option<u32>,
    pub timestamps: bool,
    pub temperature: f32,
}

#[inline]
fn mask(l: &mut [f32], i: usize) {
    if let Some(v) = l.get_mut(i) {
        *v = NEG;
    }
}

fn mask_range(l: &mut [f32], a: usize, b: usize) {
    let b = b.min(l.len());
    if a < b {
        l[a..b].iter_mut().for_each(|v| *v = NEG);
    }
}

/// `ln(sum(exp(v)))`, `-inf` for an empty or all `-inf` slice.
pub fn logsumexp(v: &[f32]) -> f32 {
    let m = v.iter().cloned().fold(NEG, f32::max);
    if !m.is_finite() {
        return NEG;
    }
    let s: f64 = v.iter().map(|&x| ((x - m) as f64).exp()).sum();
    m + (s.ln() as f32)
}

pub fn log_softmax(v: &[f32]) -> Vec<f32> {
    let z = logsumexp(v);
    if !z.is_finite() {
        return vec![NEG; v.len()];
    }
    v.iter().map(|&x| x - z).collect()
}

/// Probability of one id under the softmax of `v`.
pub fn prob_of(v: &[f32], id: usize) -> f32 {
    let z = logsumexp(v);
    if !z.is_finite() || id >= v.len() {
        return 0.0;
    }
    (v[id] - z).exp()
}

/// The filters of `whisper_process_logits`, in the order of the spec (4.4):
/// temperature, blank at the first token, `notimestamps`, the other special tokens, timestamp pairing, the initial
/// timestamp cap, no timestamp below the last one (`ts_floor`, 0 when none was emitted yet), then the
/// timestamp-versus-text rule. `gen` is what was generated so far (without the prompt). Returns the log-softmax
/// computed BEFORE the last rule (it is what is recorded as the log-probability of the sampled token).
pub fn process_logits(r: &Rules, logits: &mut [f32], gen: &[u32], ts_floor: usize) -> Vec<f32> {
    let sp = r.sp;
    let (eot, beg) = (sp.eot as usize, sp.beg as usize);
    let n = logits.len();
    if r.temperature > 0.0 {
        logits.iter_mut().for_each(|v| *v /= r.temperature);
    }
    // blank (and end of text) are not allowed as the very first token
    if gen.is_empty() || plant(90) {
        mask(logits, eot);
        if let Some(s) = r.space_id {
            mask(logits, s as usize);
        }
    }
    mask(logits, sp.not as usize);
    if !r.timestamps {
        mask_range(logits, beg, n);
    }
    for id in [sp.sot, sp.nosp, sp.solm, sp.translate, sp.transcribe, sp.prev] {
        mask(logits, id as usize);
    }
    for l in 0..sp.n_lang {
        mask(logits, sp.lang_token(l) as usize);
    }
    // timestamps come in pairs, except directly before the end of text
    if !plant(15) {
        let last_ts = gen.last().map_or(false, |&t| t >= sp.beg);
        let penultimate_ts = gen.len() < 2 || gen[gen.len() - 2] >= sp.beg;
        if last_ts {
            if penultimate_ts {
                mask_range(logits, beg, n); // has to be a non-timestamp
            } else {
                mask_range(logits, 0, eot); // cannot be a normal text token
            }
        }
    }
    // the first timestamp is at most `<|1.00|>`
    if gen.is_empty() && !plant(16) {
        mask_range(logits, beg + MAX_INITIAL_TS + 1, n);
    }
    // timestamps do not go back
    if ts_floor > 0 && !plant(17) {
        mask_range(logits, beg, beg + ts_floor);
    }
    let logprobs = log_softmax(logits);
    // when the timestamps together are more likely than the best text token, only a timestamp is allowed
    if !plant(18) && beg <= n {
        let ts_lp = logsumexp(&logprobs[beg..]);
        let max_text = logprobs[..beg.min(n)].iter().cloned().fold(NEG, f32::max);
        if ts_lp > max_text {
            mask_range(logits, 0, beg);
        }
    }
    logprobs
}

/// Language detection from the logits after `<|startoftranscript|>`: softmax over ONLY the language tokens.
/// Returns (language index, its probability).
pub fn language_from_logits(logits: &[f32], sp: &Specials) -> (usize, f32) {
    let a = (sp.sot + 1) as usize;
    let b = (a + sp.n_lang).min(logits.len());
    if a >= b {
        return (0, 0.0);
    }
    let lang = &logits[a..b];
    let mut best = 0;
    for (i, &v) in lang.iter().enumerate() {
        if v > lang[best] {
            best = i;
        }
    }
    if plant(93) {
        // planted: the probability is taken over the whole vocabulary
        return (best, prob_of(logits, a + best));
    }
    (best, prob_of(lang, best))
}

/// Detects the language of a window with a fresh session. `("", 0.0)` when the vocabulary is not a multilingual one.
pub fn detect_language(dec: &WhisperDecoder, enc_out: &[f32], bin: &WhisperBin) -> (String, f32) {
    let sp = match Specials::new(bin.hp.n_vocab) {
        Ok(s) => s,
        Err(_) => return (String::new(), 0.0),
    };
    let mut s = dec.new_session(enc_out);
    detect_in(&mut s, &sp)
}

fn detect_in(s: &mut DecoderSession, sp: &Specials) -> (String, f32) {
    let logits = s.step(&[sp.sot]);
    let (i, p) = language_from_logits(&logits, sp);
    (LANG_CODES.get(i).copied().unwrap_or("en").to_string(), p)
}

// ---------------------------------------------------------------- the loop over one attempt

/// Where the logits come from: the real decoder session, or a script in the tests.
pub(crate) trait LogitSource {
    /// Feeds tokens (the whole prompt first, then one token at a time) and returns the logits of the last one.
    fn feed(&mut self, toks: &[u32]) -> Vec<f32>;
    /// Start a new attempt over the same audio.
    fn restart(&mut self);
    /// An independent copy of the sequence so far (beam search); `None` when the source cannot branch.
    fn fork(&self) -> Option<Box<dyn LogitSource>> {
        None
    }
}

impl LogitSource for DecoderSession {
    fn feed(&mut self, toks: &[u32]) -> Vec<f32> {
        self.step(toks)
    }
    fn restart(&mut self) {
        DecoderSession::reset(self)
    }
    fn fork(&self) -> Option<Box<dyn LogitSource>> {
        Some(Box::new(self.branch()))
    }
}

fn argmax(v: &[f32]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, &x) in v.iter().enumerate() {
        // the first of equal maxima wins (whisper.cpp: `result.p < probs[i]`)
        if x.is_finite() && best.map_or(true, |b| x > v[b] || (plant29(4) && x == v[b])) {
            best = Some(i);
        }
    }
    best
}

/// Diagnostic (tests only, `BURITI_TEST_WHISPER_FORCE=<step>:<timestamp>[,...]`): the timestamp (0.02 s units) to take at a
/// step of a window that has NO history, to see whether one near-tie explains how the later windows close their segments.
fn forced_timestamp(spec: &str, step: usize, prompt: &[u32], sp: &Specials) -> Option<u32> {
    if prompt.first() == Some(&sp.prev) && !plant29(2) {
        return None;
    }
    spec.split(',').find_map(|p| {
        let (s, t) = p.split_once(':')?;
        let (s, t) = (s.trim().parse::<usize>().ok()?, t.trim().parse::<u32>().ok()?);
        (s == step || plant29(3)).then_some(sp.beg + t)
    })
}

/// The `n` likeliest timestamps as (0.02 s units, log-probability, probability), the likeliest first.
fn top_timestamps(logprobs: &[f32], beg: usize, n: usize) -> Vec<(usize, f32, f32)> {
    let mut ts: Vec<(usize, f32, f32)> = logprobs.iter().skip(beg).enumerate().filter(|(_, v)| v.is_finite()).map(|(i, &v)| (i, v, v.exp())).collect();
    ts.sort_by(|a, b| if plant29(1) { a.1.total_cmp(&b.1) } else { b.1.total_cmp(&a.1) });
    ts.truncate(n);
    ts
}

pub(crate) struct LoopCfg<'a> {
    pub rules: Rules<'a>,
    pub max_steps: usize,
    /// audio frames (10 ms) left in the clip from the start of the window (may be more than 3000)
    pub window_frames: usize,
}

pub(crate) struct LoopOut {
    /// generated tokens, the final `eot` NOT included
    pub tokens: Vec<u32>,
    pub sum_logprob: f64,
    /// sampled tokens, the final `eot` included
    pub n_sampled: usize,
    pub no_speech: f32,
    pub has_ts: bool,
    /// frames (10 ms) of the last timestamp; 3000 while none was emitted
    pub seek_delta: usize,
    pub failed: bool,
    pub completed: bool,
    /// whisper.cpp's `result_len`: the tokens up to the last timestamp after `<|0.00|>`. It is `tokens.len() + 1`
    /// when the end of text is part of the result.
    pub result_len: usize,
    /// sum of the log-probabilities of those `result_len` tokens
    pub result_sum: f64,
    /// failed before the result could be scored (whisper.cpp then has no average log-probability)
    pub unscored: bool,
}

/// whisper.cpp's "end of segment" rule for `result_len`, applied when the end of text is reached. `n` counts the
/// generated tokens with the end of text. Returns true when the attempt failed.
pub(crate) fn end_of_text(timestamps: bool, window_frames: usize, n: usize, sum: f64, seek_delta: &mut usize, result_len: &mut usize, result_sum: &mut f64) -> bool {
    if *result_len == 0 && timestamps {
        if *seek_delta + 10 >= window_frames {
            *result_len = n;
            *result_sum = sum;
        } else {
            return !plant27(10); // text with no closing timestamp
        }
    }
    if !timestamps {
        *result_len = n;
        *result_sum = sum;
        *seek_delta = 3000;
    }
    false
}

/// The first `result_len` tokens (with the end of text when it is one of them).
pub(crate) fn result_ids(tokens: &[u32], result_len: usize, eot: u32) -> Vec<u32> {
    let mut v = tokens[..result_len.min(tokens.len())].to_vec();
    if result_len > tokens.len() {
        v.push(eot);
    }
    v
}

/// Entropy (natural log) of the token histogram of the last 32 tokens.
pub(crate) fn tail_entropy(tokens: &[u32]) -> f64 {
    let tail = &tokens[tokens.len().saturating_sub(ENTROPY_WINDOW)..];
    let mut counts: Vec<(u32, usize)> = Vec::new();
    for &t in tail {
        match counts.iter_mut().find(|c| c.0 == t) {
            Some(c) => c.1 += 1,
            None => counts.push((t, 1)),
        }
    }
    let n = tail.len() as f64;
    counts.iter().map(|&(_, c)| c as f64 / n).map(|p| -p * p.ln()).sum()
}

pub(crate) fn run_loop(src: &mut dyn LogitSource, prompt: &[u32], cfg: &LoopCfg, cancel: &dyn Fn() -> bool) -> Result<LoopOut, String> {
    let sp = cfg.rules.sp;
    let mut out = LoopOut { tokens: Vec::new(), sum_logprob: 0.0, n_sampled: 0, no_speech: 0.0, has_ts: false, seek_delta: 3000, failed: false, completed: false, result_len: 0, result_sum: 0.0, unscored: false };
    let mut logits = src.feed(prompt);
    if logits.len() != sp.n_vocab {
        return Err("the decoder returned no logits".to_string());
    }
    // the no-speech probability is read from the RAW logits of the last prompt token, before any filter
    out.no_speech = prob_of(&logits, sp.nosp as usize);
    for i in 0..cfg.max_steps {
        if !plant(97) && cancel() {
            return Err("cancelled".to_string());
        }
        let ts_floor = if out.has_ts { out.seek_delta / 2 } else { 0 };
        let lp = process_logits(&cfg.rules, &mut logits, &out.tokens, ts_floor);
        if i == 0 && plant(19) {
            out.no_speech = prob_of(&logits, sp.nosp as usize); // planted: after the filters
        }
        let mut id = argmax(&logits).unwrap_or(sp.eot as usize);
        if cfg!(test) {
            if let Some(t) = std::env::var("BURITI_TEST_WHISPER_FORCE").ok().and_then(|f| forced_timestamp(&f, i, prompt, sp)) {
                eprintln!("[whisper]   step {i} FORCED {t} instead of {id}");
                id = t as usize;
            }
        }
        if cfg!(test) && std::env::var_os("BURITI_TEST_WHISPER_TRACE").is_some() {
            // how close this step was between a timestamp and the likeliest text token
            let text = lp[..sp.beg as usize].iter().cloned().fold(NEG, f32::max);
            let margin = logsumexp(&lp[sp.beg as usize..]) - text;
            if margin.abs() < 3.0 {
                eprintln!("[whisper]   step {i} id {id} timestamps minus best text {margin:.3}");
            }
            if id >= sp.beg as usize {
                // the likeliest timestamps (0.02 s units, log-probability, probability), to see a near-tie between two boundaries
                eprintln!("[whisper]   step {i} took {} of timestamps {:?}", id - sp.beg as usize, top_timestamps(&lp, sp.beg as usize, 8));
            }
        }
        out.sum_logprob += lp.get(id).copied().unwrap_or(NEG) as f64;
        out.n_sampled += 1;
        let id = id as u32;
        if id == sp.eot {
            if end_of_text(cfg.rules.timestamps, cfg.window_frames, out.tokens.len() + 1, out.sum_logprob, &mut out.seek_delta, &mut out.result_len, &mut out.result_sum) {
                out.failed = true;
                out.unscored = true;
            } else {
                out.completed = true;
            }
            break;
        }
        out.tokens.push(id);
        // `<|0.00|>` itself is not a closing timestamp (whisper.cpp: `token.id > token_beg`)
        if id > sp.beg || (plant27(8) && id == sp.beg) {
            let delta = 2 * (id - sp.beg) as usize;
            if out.has_ts && delta < out.seek_delta {
                out.failed = true; // a timestamp went backwards
                out.unscored = true;
                break;
            }
            out.seek_delta = delta;
            out.has_ts = true;
            out.result_len = out.tokens.len();
            out.result_sum = out.sum_logprob;
            if out.seek_delta + 10 >= cfg.window_frames {
                out.completed = true; // the end of the audio
                break;
            }
        }
        if i + 1 < cfg.max_steps {
            logits = src.feed(&[id]);
            if logits.len() != sp.n_vocab {
                return Err("the decoder ran out of context".to_string());
            }
        }
    }
    let scored = if out.result_len == 0 { out.tokens.clone() } else { result_ids(&out.tokens, out.result_len, sp.eot) };
    if !plant(94) && scored.len() > ENTROPY_WINDOW && tail_entropy(&scored) < ENTROPY_THOLD {
        out.failed = true; // a repetition loop
    }
    Ok(out)
}

/// Diagnostic of the real-file comparison, tests only: with `BURITI_TEST_WHISPER_TRACE` set, one line per attempt.
fn trace(t: f32, out: &LoopOut) {
    if cfg!(test) && std::env::var_os("BURITI_TEST_WHISPER_TRACE").is_some() {
        let avg = out.result_sum / out.result_len.max(1) as f64;
        eprintln!("[whisper] t={t:.1} failed={} unscored={} completed={} result_len={} avg={avg:.4}", out.failed, out.unscored, out.completed, out.result_len);
        eprintln!("[whisper]   no_speech={:.4} seek_delta={} tokens={:?}", out.no_speech, out.seek_delta, out.tokens);
    }
}

// ---------------------------------------------------------------- segments and the advance

/// Cuts the generated tokens into segments at the timestamp pairs (whisper.cpp: a segment is the text between a start
/// and the next timestamp after `<|0.00|>`; the following timestamps of the run are skipped and the next segment starts
/// at the LAST timestamp of that run). Text after the last timestamp ends at the last timestamp (or the window end).
pub fn build_segments(vocab: &[Vec<u8>], sp: &Specials, toks: &[u32], has_ts: bool, seek_delta: usize, window_frames: usize) -> Vec<Segment> {
    let full = window_frames.min(3000);
    let end_frames = if has_ts { seek_delta.min(full) } else { full };
    let ts_s = |id: u32| (id - sp.beg) as f32 * TS_STEP_S;
    let mut segs = Vec::new();
    let mut st = TextStream::new();
    let mut text = String::new();
    let mut seg_toks: Vec<u32> = Vec::new();
    let mut t0 = match toks.first() {
        Some(&f) if f >= sp.beg => ts_s(f),
        _ => 0.0,
    };
    let mut i = 0;
    while i < toks.len() {
        let id = toks[i];
        if id > sp.beg {
            let t1 = ts_s(id);
            text.push_str(&st.finish());
            if !text.is_empty() {
                segs.push(Segment { start_s: t0, end_s: t1.max(t0), text: std::mem::take(&mut text), tokens: std::mem::take(&mut seg_toks), words: Vec::new() });
            }
            t0 = t1;
            while i + 1 < toks.len() && toks[i + 1] > sp.beg {
                i += 1;
                if !plant27(12) {
                    t0 = ts_s(toks[i]);
                }
            }
        } else if id < sp.eot {
            text.push_str(&st.push(token_bytes(vocab, sp, id)));
            seg_toks.push(id);
        }
        i += 1;
    }
    text.push_str(&st.finish());
    if !text.is_empty() {
        let end = (end_frames as f32 * 0.01).max(t0);
        segs.push(Segment { start_s: t0, end_s: end, text, tokens: seg_toks, words: Vec::new() });
    }
    segs
}

/// Frames (10 ms) the next window starts after this one: the last timestamp, except when the output ends in a
/// single timestamp after text (whisper.cpp: the last token is after `<|0.00|>` and the one before it is text; then
/// the whole window is consumed) or has no timestamp at all. `window_frames` is the audio left, at most 3000.
pub fn advance_frames(toks: &[u32], sp: &Specials, has_ts: bool, seek_delta: usize, window_frames: usize) -> usize {
    let full = window_frames.min(3000);
    let n = toks.len();
    let single_ending = n > 1 && toks[n - 2] < sp.beg && toks[n - 1] > sp.beg;
    let a = if has_ts && (!single_ending || plant(91)) { seek_delta.min(full) } else { full };
    if a == 0 {
        full
    } else {
        a
    }
}

// ---------------------------------------------------------------- one window with the temperature ladder

pub(crate) struct Core<'a> {
    pub vocab: &'a [Vec<u8>],
    pub sp: &'a Specials,
    pub space_id: Option<u32>,
    pub timestamps: bool,
    pub temps: Vec<f32>,
    pub max_tokens: usize,
    pub n_text_ctx: usize,
    pub window_frames: usize,
    pub base_prompt: Vec<u32>,
    pub past: Vec<u32>,
    pub beam_size: usize,
    /// decoders that sample at a temperature above 0 (the server's `best_of`)
    pub best_of: usize,
    pub samplers: Samplers,
}

/// whisper-server's default `best_of`.
const BEST_OF: usize = 2;

pub(crate) fn temperature_ladder(t0: f32) -> Vec<f32> {
    let t0 = if t0.is_finite() { t0.max(0.0) } else { 0.0 };
    let mut v = vec![t0];
    let mut k = 1;
    while t0 + 0.2 * (k as f32) < 1.0 + 1e-6 {
        v.push(t0 + 0.2 * k as f32);
        k += 1;
    }
    v
}

pub(crate) fn decode_core(core: &Core, src: &mut dyn LogitSource, cancel: &dyn Fn() -> bool) -> Result<WindowResult, String> {
    let sp = core.sp;
    let default_steps = (core.n_text_ctx / 2).saturating_sub(4).max(1);
    let mut last: Option<(LoopOut, f32, f32)> = None;
    // the history a prompt may use: at most half the text context minus the `<|startofprev|>` marker
    let cap = if plant27(4) { core.past.len() } else { (core.n_text_ctx / 2).saturating_sub(1).min(223) };
    let tail = &core.past[core.past.len().saturating_sub(cap)..];
    let mut used_past: Vec<u32> = Vec::new();
    for (k, &t) in core.temps.iter().enumerate() {
        if k > 0 {
            src.restart();
        }
        let mut prompt: Vec<u32> = Vec::new();
        used_past = if t < 0.5 { tail.to_vec() } else { Vec::new() };
        if !used_past.is_empty() {
            prompt.push(sp.prev);
            prompt.extend_from_slice(&used_past);
        }
        prompt.extend_from_slice(&core.base_prompt);
        if prompt.len() + 2 > core.n_text_ctx {
            return Err("the prompt does not fit the decoder context".to_string());
        }
        let max_steps = (if core.max_tokens == 0 { default_steps } else { core.max_tokens.min(default_steps) }).min(core.n_text_ctx - prompt.len()).max(1);
        let cfg = LoopCfg {
            rules: Rules { sp, space_id: core.space_id, timestamps: core.timestamps, temperature: t },
            max_steps,
            window_frames: core.window_frames,
        };
        let beam = (core.beam_size > 1).then(|| core.beam_size.min(MAX_BEAM));
        let best_of = if plant28(8) { 1 } else { core.best_of };
        let mut out = if t == 0.0 && beam.is_none() {
            run_loop(src, &prompt, &cfg, cancel)?
        } else {
            let n = match beam {
                Some(width) if t == 0.0 => width,
                _ => best_of,
            };
            // planted: every attempt starts the generators again
            let fresh = plant28(3).then(Samplers::default);
            let mut rngs = fresh.as_ref().unwrap_or(&core.samplers).lock();
            run_decoders(src, &prompt, &cfg, n, beam, &mut rngs, cancel)?
        };
        trace(t, &out);
        // all the steps used without reaching half of the window: a repetition loop (whisper.cpp)
        if !plant27(11) && !out.completed && out.n_sampled >= default_steps && (out.result_len == 0 || out.seek_delta < 1500) {
            out.failed = true;
            out.unscored = true;
        }
        let avg = if out.unscored {
            NEG
        } else if out.result_len == 0 {
            (out.sum_logprob / out.n_sampled.max(1) as f64) as f32
        } else {
            (out.result_sum / out.result_len as f64) as f32
        };
        let is_last = k + 1 == core.temps.len();
        let retry = !is_last && (out.failed || (avg < LOGPROB_THOLD && out.no_speech < NO_SPEECH_THOLD));
        last = Some((out, avg, t));
        if !retry {
            break;
        }
    }
    let (out, avg, t) = last.ok_or_else(|| "no temperature to try".to_string())?;
    let no_speech = out.no_speech > NO_SPEECH_THOLD && avg < LOGPROB_THOLD;
    let ids = result_ids(&out.tokens, out.result_len, sp.eot);
    // the text after the last timestamp is left for the next window; a result that failed unscored is not cut
    // (whisper.cpp resizes only the sequences it scores)
    let tokens = if out.unscored || out.result_len == 0 || plant26(11) {
        out.tokens.clone()
    } else {
        out.tokens[..out.result_len.min(out.tokens.len())].to_vec()
    };
    let adv = advance_frames(&tokens, sp, out.has_ts, out.seek_delta, core.window_frames);
    let segments = if no_speech { Vec::new() } else { build_segments(core.vocab, sp, &tokens, out.has_ts, out.seek_delta, core.window_frames) };
    let text_tokens: Vec<u32> = tokens.iter().copied().filter(|&x| x < sp.eot).collect();
    // whisper.cpp's `prompt_past1` after a window
    let mut history = if plant27(1) { Vec::new() } else { used_past };
    if !no_speech || plant27(3) {
        let new: Vec<u32> = if plant27(7) { out.tokens.clone() } else { ids };
        history.extend(new.into_iter().filter(|&x| !plant27(2) || x < sp.eot));
    }
    Ok(WindowResult {
        segments,
        advance_s: adv as f32 * 0.01,
        advance_frames: adv,
        no_speech,
        no_speech_prob: out.no_speech,
        avg_logprob: avg,
        language: String::new(),
        temperature: t,
        text_tokens,
        history,
    })
}

/// Decodes one window of encoder output. See the module header for what the caller does around it.
pub fn decode_window_ex(
    dec: &WhisperDecoder,
    bin: &WhisperBin,
    enc_out: &[f32],
    opt: &DecodeOptions,
    wp: &WindowParams,
    cancel: &dyn Fn() -> bool,
) -> Result<WindowResult, String> {
    let sp = Specials::new(bin.hp.n_vocab)?;
    if dec.n_vocab() != bin.hp.n_vocab {
        return Err("the decoder does not belong to this model file".to_string());
    }
    let mut sess = dec.new_session(enc_out);
    let lang_idx = match opt.language.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(l) if l.eq_ignore_ascii_case("auto") => None,
        Some(l) => Some(sp.lang_id(l).ok_or_else(|| format!("unknown language code {l}"))?),
    };
    let lang_idx = match lang_idx {
        Some(i) => i,
        None => {
            let logits = sess.step(&[sp.sot]);
            if logits.len() != sp.n_vocab {
                return Err("the decoder returned no logits".to_string());
            }
            sess.reset();
            language_from_logits(&logits, &sp).0
        }
    };
    let task = if opt.translate { sp.translate } else { sp.transcribe };
    let mut base = vec![sp.sot, sp.lang_token(lang_idx), task];
    if !opt.timestamps {
        base.push(sp.not);
    }
    let past = match opt.prompt.as_deref() {
        _ if !wp.past.is_empty() => wp.past.clone(),
        Some(p) if !p.trim().is_empty() => encode_prompt(&bin.vocab, &sp, p),
        _ => Vec::new(),
    };
    let core = Core {
        vocab: &bin.vocab,
        sp: &sp,
        space_id: space_token(&bin.vocab, &sp),
        timestamps: opt.timestamps,
        temps: temperature_ladder(opt.temperature),
        max_tokens: opt.max_tokens,
        n_text_ctx: bin.hp.n_text_ctx,
        window_frames: wp.audio_frames.max(1),
        base_prompt: base,
        past,
        beam_size: opt.beam_size,
        best_of: BEST_OF,
        samplers: wp.samplers.clone(),
    };
    let mut r = decode_core(&core, &mut sess, cancel)?;
    if opt.word_timestamps && !r.segments.is_empty() {
        if cancel() {
            return Err("cancelled".to_string());
        }
        let text: Vec<u32> = r.segments.iter().flat_map(|s| s.tokens.iter().copied()).collect();
        let mut seq = vec![sp.sot, sp.lang_token(lang_idx), task, sp.not];
        seq.extend_from_slice(&text);
        seq.push(sp.eot);
        sess.reset();
        let heads = alignment_heads(bin.hp.n_audio_layer, bin.hp.n_text_layer, bin.hp.n_text_head);
        let att = sess.cross_probs(&seq, &heads).ok_or_else(|| "the window does not fit the decoder for word times".to_string())?;
        let words = words_from_attention(&att, &bin.vocab, &sp, &text, LANG_CODES[lang_idx], wp.audio_frames.clamp(1, 3000));
        let counts: Vec<usize> = r.segments.iter().map(|s| s.tokens.len()).collect();
        for (s, w) in r.segments.iter_mut().zip(words_per_segment(words, &counts)) {
            s.words = w;
        }
    }
    r.language = LANG_CODES[lang_idx].to_string();
    Ok(r)
}

/// The contract function: the segments of one window (times relative to the window start). The caller advances by
/// the end of the last segment, or by the whole window when there is none or the window ended in a single timestamp;
/// `decode_window_ex` returns that number directly.
pub fn decode_window(dec: &WhisperDecoder, bin: &WhisperBin, enc_out: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<Vec<Segment>, String> {
    Ok(decode_window_ex(dec, bin, enc_out, opt, &WindowParams::default(), cancel)?.segments)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::whisper::decoder::tests::{rand_vec, with_synth};
    use std::cell::Cell;

    fn sp() -> Specials {
        Specials::new(51865).unwrap()
    }
    fn rules<'a>(sp: &'a Specials, timestamps: bool, t: f32) -> Rules<'a> {
        Rules { sp, space_id: Some(220), timestamps, temperature: t }
    }
    /// logits of the whole vocabulary, all `-inf` except the given entries
    fn lg(sets: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![NEG; 51865];
        for &(i, x) in sets {
            v[i] = x;
        }
        v
    }
    fn dense(fill: f32, sets: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![fill; 51865];
        for &(i, x) in sets {
            v[i] = x;
        }
        v
    }
    fn near(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    // ---------------- the rule functions on hand-made logits

    #[test]
    fn blank_and_eot_only_at_the_first_token() {
        let s = sp();
        let r = rules(&s, true, 0.0);
        // a dominant text token keeps the timestamp-versus-text rule out of the way
        let mut a = dense(0.0, &[(999, 100.0)]);
        process_logits(&r, &mut a, &[], 0);
        assert_eq!(a[s.eot as usize], NEG);
        assert_eq!(a[220], NEG);
        assert_eq!(a[221], 0.0);
        let mut b = dense(0.0, &[(999, 100.0)]);
        process_logits(&r, &mut b, &[1000], 0);
        assert_eq!(b[s.eot as usize], 0.0, "end of text is allowed later");
        assert_eq!(b[220], 0.0, "a space is allowed later");
    }

    #[test]
    fn special_tokens_are_never_predicted() {
        let s = sp();
        let r = rules(&s, true, 0.0);
        let mut a = dense(0.0, &[(1000, 100.0)]);
        process_logits(&r, &mut a, &[1000], 0);
        for id in [s.not, s.sot, s.nosp, s.solm, s.translate, s.transcribe, s.prev, s.lang_token(0), s.lang_token(98)] {
            assert_eq!(a[id as usize], NEG, "id {id}");
        }
        assert_eq!(a[1000], 100.0);
        // without timestamps every timestamp id is out
        let r2 = rules(&s, false, 0.0);
        let mut b = dense(0.0, &[(1000, 100.0)]);
        process_logits(&r2, &mut b, &[1000], 0);
        assert!(b[s.beg as usize..].iter().all(|&v| v == NEG));
    }

    #[test]
    fn temperature_divides_the_logits() {
        let s = sp();
        let mut a = dense(0.0, &[(1000, 20.0)]);
        process_logits(&rules(&s, true, 0.5), &mut a, &[1000], 0);
        // text wins over timestamps here, so it is not masked
        assert!((a[1000] - 40.0).abs() < 1e-4);
    }

    #[test]
    fn timestamp_pairing_three_cases() {
        let s = sp();
        let r = rules(&s, true, 0.0);
        let beg = s.beg as usize;
        // no timestamp before: text and timestamps are both open
        let mut a = lg(&[(1000, 1.0), (beg + 5, 0.5), (s.eot as usize, 1.0)]);
        process_logits(&r, &mut a, &[1000], 0);
        assert!(a[1000].is_finite() && a[beg + 5].is_finite() && a[s.eot as usize].is_finite());
        // one lone timestamp (after text): only a timestamp or the end of text may follow
        let mut b = lg(&[(1000, 9.0), (beg + 5, 0.5), (s.eot as usize, 1.0)]);
        process_logits(&r, &mut b, &[1000, (beg + 4) as u32], 0);
        assert_eq!(b[1000], NEG, "text is masked after a lone timestamp");
        assert!(b[beg + 5].is_finite() && b[s.eot as usize].is_finite());
        // a pair: timestamps are masked, text is open again
        let mut c = lg(&[(1000, 1.0), (beg + 5, 9.0), (s.eot as usize, 0.5)]);
        process_logits(&r, &mut c, &[1000, (beg + 4) as u32, (beg + 4) as u32], 0);
        assert_eq!(c[beg + 5], NEG, "no timestamp after a pair");
        assert!(c[1000].is_finite());
        // the very first token being a timestamp counts as a pair-closer: text must follow
        let mut d = lg(&[(1000, 1.0), (beg + 5, 9.0)]);
        process_logits(&r, &mut d, &[beg as u32], 0);
        assert_eq!(d[beg + 5], NEG);
    }

    #[test]
    fn initial_timestamp_is_capped_at_one_second() {
        let s = sp();
        let r = rules(&s, true, 0.0);
        let beg = s.beg as usize;
        let mut a = lg(&[(beg + 50, 1.0), (beg + 51, 5.0), (beg + 700, 5.0), (1000, 0.0)]);
        process_logits(&r, &mut a, &[], 0);
        assert!(a[beg + 50].is_finite());
        assert_eq!(a[beg + 51], NEG);
        assert_eq!(a[beg + 700], NEG);
        // the cap is only for the first token
        let mut b = lg(&[(beg + 51, 5.0), (1000, 0.0)]);
        process_logits(&r, &mut b, &[1000], 0);
        assert!(b[beg + 51].is_finite());
    }

    #[test]
    fn timestamps_never_go_back() {
        let s = sp();
        let r = rules(&s, true, 0.0);
        let beg = s.beg as usize;
        let mut a = lg(&[(beg + 9, 5.0), (beg + 10, 5.0), (beg + 11, 5.0), (1000, 0.0)]);
        process_logits(&r, &mut a, &[1000], 10);
        assert_eq!(a[beg + 9], NEG);
        assert!(a[beg + 10].is_finite(), "the same timestamp is allowed (the pair)");
        assert!(a[beg + 11].is_finite());
    }

    #[test]
    fn timestamp_beats_text_by_probability_mass() {
        let s = sp();
        let r = rules(&s, true, 0.0);
        let beg = s.beg as usize;
        // one text token at 1.0; two timestamps at 0.5 each: ln(2 e^0.5) = 1.193 > 1.0 -> text is masked
        let mut a = lg(&[(1000, 1.0), (beg + 100, 0.5), (beg + 101, 0.5)]);
        let lp = process_logits(&r, &mut a, &[1000], 0);
        assert_eq!(a[1000], NEG);
        assert!(a[beg + 100].is_finite());
        // the recorded log-probabilities are the ones BEFORE the last rule (the text token still has its share)
        assert!(lp[1000].is_finite());
        // at 0.2 each: ln(2 e^0.2) = 0.893 < 1.0 -> text stays
        let mut b = lg(&[(1000, 1.0), (beg + 100, 0.2), (beg + 101, 0.2)]);
        process_logits(&r, &mut b, &[1000], 0);
        assert!(b[1000].is_finite());
    }

    #[test]
    fn log_softmax_and_logsumexp() {
        let v = [0.0f32, 0.0, NEG];
        assert!((logsumexp(&v) - 2f32.ln()).abs() < 1e-6);
        let l = log_softmax(&v);
        assert!((l[0] + 2f32.ln()).abs() < 1e-6 && l[2] == NEG);
        assert_eq!(logsumexp(&[NEG, NEG]), NEG);
        assert!(log_softmax(&[NEG]).iter().all(|x| *x == NEG));
        assert!((prob_of(&[0.0, 0.0], 1) - 0.5).abs() < 1e-6);
    }

    // ---------------- language detection

    #[test]
    fn language_is_a_softmax_over_the_language_tokens_only() {
        let s = sp();
        // `pt` (index 8) 3.0, `en` (0) 2.0; a text token at 50.0 must not matter
        let l = lg(&[(s.lang_token(8) as usize, 3.0), (s.lang_token(0) as usize, 2.0), (1000, 50.0)]);
        let (i, p) = language_from_logits(&l, &s);
        assert_eq!(LANG_CODES[i], "pt");
        let want = (3f32.exp() / (3f32.exp() + 2f32.exp())) as f32;
        assert!((p - want).abs() < 1e-5, "p = {p}, want {want}");
        // tie: the first language wins
        let t = lg(&[(s.lang_token(3) as usize, 1.0), (s.lang_token(4) as usize, 1.0)]);
        assert_eq!(language_from_logits(&t, &s).0, 3);
        assert_eq!(language_from_logits(&[], &s), (0, 0.0));
    }

    // ---------------- segments and advance

    fn vocab() -> Vec<Vec<u8>> {
        let mut v = vec![Vec::new(); 1100];
        v[220] = b" ".to_vec();
        v[1000] = b" hello".to_vec();
        v[1001] = b" world".to_vec();
        v[1002] = b" again".to_vec();
        v[1003] = vec![0xc3]; // first byte of a character
        v[1004] = vec![0xa9]; // second byte (e-acute)
        v
    }

    #[test]
    fn segments_are_cut_at_timestamp_pairs() {
        let s = sp();
        let b = s.beg;
        let v = vocab();
        // <0.00> hello world <2.00><2.00> again <5.00>
        let t = [b, 1000, 1001, b + 100, b + 100, 1002, b + 250];
        let segs = build_segments(&v, &s, &t, true, 500, 3000);
        assert_eq!(segs.len(), 2);
        assert!(near(segs[0].start_s, 0.0) && near(segs[0].end_s, 2.0) && segs[0].text == " hello world");
        assert_eq!(segs[0].tokens, vec![1000, 1001]);
        assert!(near(segs[1].start_s, 2.0) && near(segs[1].end_s, 5.0) && segs[1].text == " again");
        // trailing text without a closing timestamp ends at the last timestamp
        let t2 = [b, 1000, b + 100, b + 100, 1002];
        let segs2 = build_segments(&v, &s, &t2, true, 200, 3000);
        assert_eq!(segs2.len(), 2);
        assert!(near(segs2[1].start_s, 2.0) && near(segs2[1].end_s, 2.0));
        // no timestamps at all: one segment over the (real) window
        let segs3 = build_segments(&v, &s, &[1000, 1001], false, 3000, 1234);
        assert_eq!(segs3.len(), 1);
        assert!(near(segs3[0].start_s, 0.0) && near(segs3[0].end_s, 12.34));
        // empty output
        assert!(build_segments(&v, &s, &[], false, 3000, 3000).is_empty());
        assert!(build_segments(&v, &s, &[b, b + 10], true, 20, 3000).is_empty(), "timestamps with no text give no segment");
    }

    #[test]
    fn utf8_character_split_over_two_tokens_is_kept_whole() {
        let s = sp();
        let v = vocab();
        let segs = build_segments(&v, &s, &[s.beg, 1000, 1003, 1004, s.beg + 100], true, 200, 3000);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, " hello\u{e9}");
    }

    #[test]
    fn advance_rules() {
        let s = sp();
        let b = s.beg;
        // a pair at the end: advance to the last timestamp
        assert_eq!(advance_frames(&[b, 1000, b + 100, b + 100], &s, true, 200, 3000), 200);
        // a single timestamp after text: the whole window is consumed
        assert_eq!(advance_frames(&[b, 1000, b + 100], &s, true, 200, 3000), 3000);
        assert_eq!(advance_frames(&[b, 1000, b + 100], &s, true, 200, 500), 500, "a short last window");
        // no timestamp at all
        assert_eq!(advance_frames(&[1000, 1001], &s, false, 3000, 3000), 3000);
        // a zero advance would loop forever: the whole window instead
        assert_eq!(advance_frames(&[b, 1000, b, b], &s, true, 0, 3000), 3000);
    }

    // ---------------- the loop on scripted logits

    /// Logits chosen by the number of tokens fed so far (the prompt counts as step 0).
    struct Script {
        steps: Vec<Vec<f32>>,
        fed: usize,
        restarts: usize,
        log: Vec<Vec<u32>>,
    }
    impl Script {
        fn new(steps: Vec<Vec<f32>>) -> Script {
            Script { steps, fed: 0, restarts: 0, log: Vec::new() }
        }
    }
    impl LogitSource for Script {
        fn feed(&mut self, toks: &[u32]) -> Vec<f32> {
            self.log.push(toks.to_vec());
            let i = self.fed.min(self.steps.len() - 1);
            self.fed += 1;
            self.steps[i].clone()
        }
        fn restart(&mut self) {
            self.restarts += 1;
            self.fed = 0;
        }
    }

    fn cfg<'a>(s: &'a Specials, timestamps: bool, steps: usize, frames: usize) -> LoopCfg<'a> {
        LoopCfg { rules: rules(s, timestamps, 0.0), max_steps: steps, window_frames: frames }
    }
    fn never() -> bool {
        false
    }

    /// background logits low enough that the scripted tokens decide
    fn step(sets: &[(usize, f32)]) -> Vec<f32> {
        dense(-5.0, sets)
    }

    fn timestamped_script(s: &Specials) -> Script {
        let b = s.beg as usize;
        Script::new(vec![
            step(&[(b, 10.0)]),            // from the prompt: <0.00>
            step(&[(1000, 10.0)]),         // hello
            step(&[(1001, 10.0)]),         // world
            step(&[(b + 100, 10.0)]),      // <2.00>
            step(&[(b + 100, 10.0)]),      // <2.00> (the pair)
            step(&[(1002, 10.0)]),         // again
            step(&[(b + 250, 10.0)]),      // <5.00>
            step(&[(s.eot as usize, 10.0)]),
        ])
    }

    #[test]
    fn loop_produces_timestamped_tokens_and_a_single_ending_consumes_the_window() {
        let s = sp();
        let mut src = timestamped_script(&s);
        let out = run_loop(&mut src, &[s.sot, s.lang_token(8), s.transcribe], &cfg(&s, true, 40, 3000), &never).unwrap();
        let b = s.beg;
        assert_eq!(out.tokens, vec![b, 1000, 1001, b + 100, b + 100, 1002, b + 250]);
        assert!(out.completed && out.has_ts && !out.failed);
        assert_eq!(out.seek_delta, 500);
        assert_eq!(src.log[0], vec![s.sot, s.lang_token(8), s.transcribe], "the prompt goes in one call");
        assert_eq!(src.log[1], vec![b], "then one token at a time");
        assert_eq!(advance_frames(&out.tokens, &s, out.has_ts, out.seek_delta, 3000), 3000);
    }

    // ---------------- diagnostics of the segment ends (A27_WH3)

    #[test]
    fn the_first_of_two_equal_timestamps_wins() {
        let s = sp();
        let b = s.beg as usize;
        assert_eq!(argmax(&lg(&[(b + 181, -3.0), (b + 207, -3.0)])), Some(b + 181));
        assert_eq!(argmax(&lg(&[(b + 181, -3.5), (b + 207, -3.0)])), Some(b + 207));
    }

    #[test]
    fn a_forced_timestamp_applies_to_its_step_of_a_window_without_history() {
        let s = sp();
        let plain = [s.sot, s.lang_token(8), s.transcribe];
        assert_eq!(forced_timestamp("14:181", 14, &plain, &s), Some(s.beg + 181));
        assert_eq!(forced_timestamp("3:5, 14:181", 14, &plain, &s), Some(s.beg + 181));
        assert_eq!(forced_timestamp("14:181", 15, &plain, &s), None);
        assert_eq!(forced_timestamp("nonsense", 14, &plain, &s), None);
        let with_history = [s.prev, 1000, s.sot, s.lang_token(8), s.transcribe];
        assert_eq!(forced_timestamp("14:181", 14, &with_history, &s), None);
    }

    #[test]
    fn top_timestamps_are_sorted_and_text_is_left_out() {
        let s = sp();
        let b = s.beg as usize;
        let t = top_timestamps(&lg(&[(1000, 0.0), (b + 5, -3.0), (b + 7, -1.0), (b + 9, -2.0)]), b, 2);
        assert_eq!(t.iter().map(|x| x.0).collect::<Vec<_>>(), vec![7, 9]);
        assert!((t[0].2 - (-1.0f32).exp()).abs() < 1e-6);
    }

    #[test]
    fn loop_respects_max_steps() {
        let s = sp();
        let mut src = Script::new(vec![step(&[(1000, 10.0)])]);
        let out = run_loop(&mut src, &[s.sot], &cfg(&s, false, 7, 3000), &never).unwrap();
        assert_eq!(out.tokens.len(), 7);
        assert!(!out.completed);
    }

    #[test]
    fn loop_ends_at_the_end_of_the_audio_without_an_end_of_text() {
        let s = sp();
        let b = s.beg as usize;
        // 5 s of audio (500 frames): a timestamp at 4.90 s ends the window
        let mut src = Script::new(vec![step(&[(b, 10.0)]), step(&[(1000, 10.0)]), step(&[(b + 245, 10.0)]), step(&[(1001, 10.0)])]);
        let out = run_loop(&mut src, &[s.sot], &cfg(&s, true, 40, 500), &never).unwrap();
        assert_eq!(out.tokens, vec![s.beg, 1000, s.beg + 245]);
        assert!(out.completed);
        assert_eq!(src.log.len(), 3, "nothing is fed after the closing timestamp");
        assert_eq!(advance_frames(&out.tokens, &s, true, out.seek_delta, 500), 500);
    }

    #[test]
    fn no_speech_probability_is_read_from_the_raw_logits() {
        let s = sp();
        // raw: nosp and one text token at 2.0, everything else -inf: probability exactly 0.5.
        // The filters would mask nosp, so a value taken after them would be 0.
        let mut src = Script::new(vec![lg(&[(s.nosp as usize, 2.0), (1000, 2.0)]), step(&[(s.eot as usize, 10.0)])]);
        let out = run_loop(&mut src, &[s.sot], &cfg(&s, false, 5, 3000), &never).unwrap();
        assert!((out.no_speech - 0.5).abs() < 1e-6, "no_speech = {}", out.no_speech);
    }

    #[test]
    fn repetition_loop_fails_the_attempt() {
        let s = sp();
        let mut src = Script::new(vec![step(&[(1000, 10.0)])]);
        let out = run_loop(&mut src, &[s.sot], &cfg(&s, false, 60, 3000), &never).unwrap();
        assert_eq!(out.tokens.len(), 60);
        assert!(out.failed, "40 identical tokens have zero entropy");
        // varied text of the same length is fine
        assert!(tail_entropy(&(0..40).collect::<Vec<u32>>()) > 3.0);
        assert!(tail_entropy(&[7u32; 40]) < 1e-9);
        let steps: Vec<Vec<f32>> = (0..40).map(|i| step(&[(1000 + i, 10.0)])).collect();
        let mut src2 = Script::new(steps);
        let out2 = run_loop(&mut src2, &[s.sot], &cfg(&s, false, 38, 3000), &never).unwrap();
        assert!(!out2.failed);
    }

    #[test]
    fn cancel_is_checked_once_per_token() {
        let s = sp();
        let n = Cell::new(0usize);
        let cancel = || {
            n.set(n.get() + 1);
            n.get() > 3
        };
        let mut src = Script::new(vec![step(&[(1000, 10.0)])]);
        let r = run_loop(&mut src, &[s.sot], &cfg(&s, false, 50, 3000), &cancel);
        assert_eq!(r.err().as_deref(), Some("cancelled"));
        assert_eq!(n.get(), 4);
    }

    fn core<'a>(s: &'a Specials, v: &'a [Vec<u8>], temps: Vec<f32>, timestamps: bool) -> Core<'a> {
        Core {
            vocab: v,
            sp: s,
            space_id: Some(220),
            timestamps,
            temps,
            max_tokens: 0,
            n_text_ctx: 448,
            window_frames: 3000,
            base_prompt: vec![s.sot, s.lang_token(8), s.transcribe],
            past: Vec::new(),
            beam_size: 0,
            best_of: 1,
            samplers: Samplers::default(),
        }
    }

    #[test]
    fn a_warm_temperature_runs_best_of_decoders_with_the_clip_generators() {
        #[derive(Clone)]
        struct Flip {
            forks: std::rc::Rc<Cell<usize>>,
            fed: usize,
            eot: usize,
        }
        impl LogitSource for Flip {
            fn feed(&mut self, _t: &[u32]) -> Vec<f32> {
                self.fed += 1;
                if self.fed > 8 {
                    return dense(-30.0, &[(self.eot, 30.0)]);
                }
                let k = 2 * self.fed;
                dense(-30.0, &[(1000 + k, 0.0), (1001 + k, 0.0)])
            }
            fn restart(&mut self) {
                self.fed = 0;
            }
            fn fork(&self) -> Option<Box<dyn LogitSource>> {
                self.forks.set(self.forks.get() + 1);
                Some(Box::new(self.clone()))
            }
        }
        let s = sp();
        let v = vocab();
        let mut c = core(&s, &v, vec![0.6], false);
        c.best_of = 2;
        let forks = std::rc::Rc::new(Cell::new(0));
        let src = || Flip { forks: forks.clone(), fed: 0, eot: s.eot as usize };
        let a = decode_core(&c, &mut src(), &never).unwrap();
        assert_eq!(forks.get(), 2, "two decoders");
        let b = decode_core(&c, &mut src(), &never).unwrap();
        assert_ne!(a.history, b.history, "the next window goes on with the same generators");
    }

    #[test]
    fn fallback_goes_to_the_next_temperature_when_the_first_is_unsure() {
        let s = sp();
        let v = vocab();
        // attempt 0: five equally likely tokens -> logprob ln(1/5) = -1.61 < -1.0 and no-speech tiny -> retry
        // attempt 1: one dominant token then the end of text
        // the script is chosen by the restart count
        struct ByAttempt {
            fed: usize,
            restarts: usize,
            eot: usize,
        }
        impl LogitSource for ByAttempt {
            fn feed(&mut self, _t: &[u32]) -> Vec<f32> {
                let i = self.fed;
                self.fed += 1;
                if self.restarts == 0 {
                    if i < 3 {
                        dense(-30.0, &[(1000, 0.0), (1001, 0.0), (1002, 0.0), (1003, 0.0), (1004, 0.0)])
                    } else {
                        dense(-30.0, &[(self.eot, 0.0)])
                    }
                } else if i == 0 {
                    dense(-30.0, &[(1001, 60.0)])
                } else {
                    dense(-30.0, &[(self.eot, 60.0)])
                }
            }
            fn restart(&mut self) {
                self.restarts += 1;
                self.fed = 0;
            }
        }
        let mut src = ByAttempt { fed: 0, restarts: 0, eot: s.eot as usize };
        let r = decode_core(&core(&s, &v, vec![0.0, 0.2, 0.4], false), &mut src, &never).unwrap();
        assert_eq!(src.restarts, 1, "exactly one retry");
        assert_eq!(r.temperature, 0.2);
        assert_eq!(r.segments.len(), 1);
        assert_eq!(r.segments[0].text, " world");
        assert!(r.avg_logprob > -0.1);
        // with a single temperature there is nothing to fall back to: the first result is kept
        let mut src2 = ByAttempt { fed: 0, restarts: 0, eot: s.eot as usize };
        let r2 = decode_core(&core(&s, &v, vec![0.0], false), &mut src2, &never).unwrap();
        assert_eq!(src2.restarts, 0);
        assert!(r2.avg_logprob < -1.0);
    }

    #[test]
    fn no_speech_window_gives_no_segments_and_a_full_advance() {
        let s = sp();
        let v = vocab();
        // raw logits: no-speech very likely; text uncertain (low average log-probability)
        let mut sets: Vec<(usize, f32)> = (1000..1008).map(|i| (i, 4.0)).collect();
        sets.push((s.nosp as usize, 8.0));
        let first = dense(-30.0, &sets);
        let mut src = Script::new(vec![first, dense(-30.0, &[(s.eot as usize, 0.0), (1001, -0.001)])]);
        let r = decode_core(&core(&s, &v, vec![0.0], false), &mut src, &never).unwrap();
        assert!(r.no_speech_prob > 0.6, "{}", r.no_speech_prob);
        assert!(r.avg_logprob < -1.0, "{}", r.avg_logprob);
        assert!(r.no_speech);
        assert!(r.segments.is_empty());
        assert!(near(r.advance_s, 30.0));
    }

    #[test]
    fn history_prompt_is_used_only_below_half_a_degree() {
        let s = sp();
        let v = vocab();
        let mut c = core(&s, &v, vec![0.0, 0.6], false);
        c.past = vec![1000, 1001];
        // attempt 0 fails (repetition), attempt 1 (t = 0.6) must be fed WITHOUT the history
        struct Rep {
            log: Vec<Vec<u32>>,
        }
        impl LogitSource for Rep {
            fn feed(&mut self, t: &[u32]) -> Vec<f32> {
                self.log.push(t.to_vec());
                dense(-5.0, &[(1000, 80.0)])
            }
            fn restart(&mut self) {}
        }
        let mut src = Rep { log: Vec::new() };
        let _ = decode_core(&c, &mut src, &never).unwrap();
        let prompts: Vec<&Vec<u32>> = src.log.iter().filter(|l| l.len() > 1).collect();
        assert_eq!(prompts.len(), 2, "two attempts");
        assert_eq!(prompts[0][0], s.prev);
        assert_eq!(&prompts[0][1..3], &[1000, 1001]);
        assert_eq!(prompts[1][0], s.sot, "no history after a fallback");
    }

    #[test]
    fn the_history_is_rolled_as_token_ids_with_their_timestamps() {
        let s = sp();
        let v = vocab();
        let b = s.beg;
        // <0.00> hello <2.00><2.00> world <eot>: the text after the last timestamp is not history
        let mut c = core(&s, &v, vec![0.0], true);
        c.past = vec![1002];
        let steps = [b, 1000, b + 100, b + 100, 1001, s.eot].iter().map(|&t| step(&[(t as usize, 10.0)])).collect();
        let mut src = Script::new(steps);
        let r = decode_core(&c, &mut src, &never).unwrap();
        assert_eq!(src.log[0][..2], [s.prev, 1002]);
        assert_eq!(r.history, vec![1002, b, 1000, b + 100, b + 100]);
        // without timestamps the end of text is part of the result
        let mut c = core(&s, &v, vec![0.0], false);
        c.past = vec![1002];
        let mut src = Script::new(vec![step(&[(1000, 10.0)]), step(&[(s.eot as usize, 10.0)])]);
        assert_eq!(decode_core(&c, &mut src, &never).unwrap().history, vec![1002, 1000, s.eot]);
    }

    #[test]
    fn a_silent_window_adds_nothing_to_the_history_and_the_prompt_is_capped() {
        let s = sp();
        let v = vocab();
        let mut sets: Vec<(usize, f32)> = (1000..1008).map(|i| (i, 4.0)).collect();
        sets.push((s.nosp as usize, 8.0));
        let mut c = core(&s, &v, vec![0.0], false);
        c.past = vec![1002];
        let mut src = Script::new(vec![dense(-30.0, &sets), dense(-30.0, &[(s.eot as usize, 0.0)])]);
        let r = decode_core(&c, &mut src, &never).unwrap();
        assert!(r.no_speech);
        assert_eq!(r.history, vec![1002]);
        // 300 ids of history: the last 223 are used and kept
        let mut c = core(&s, &v, vec![0.0], false);
        c.past = (2000..2300).collect();
        let mut src = Script::new(vec![step(&[(1000, 10.0)]), step(&[(s.eot as usize, 10.0)])]);
        let r = decode_core(&c, &mut src, &never).unwrap();
        assert_eq!(src.log[0].len(), 1 + 223 + 3);
        assert_eq!(src.log[0][1], 2077);
        assert_eq!(r.history.len(), 223 + 2);
        // a warm first temperature does not use the history, so it is lost
        let mut c = core(&s, &v, vec![0.6], false);
        c.past = vec![1002];
        let mut src = Script::new(vec![step(&[(1000, 80.0)]), step(&[(s.eot as usize, 80.0)])]);
        assert_eq!(decode_core(&c, &mut src, &never).unwrap().history, vec![1000, s.eot]);
    }

    #[test]
    fn text_with_no_closing_timestamp_fails_unless_the_audio_ends() {
        let s = sp();
        let b = s.beg;
        // <0.00> hello <eot>
        let steps = || Script::new(vec![step(&[(b as usize, 10.0)]), step(&[(1000, 10.0)]), step(&[(s.eot as usize, 10.0)])]);
        let out = run_loop(&mut steps(), &[s.sot], &cfg(&s, true, 40, 6000), &never).unwrap();
        assert!(out.failed && out.unscored && !out.has_ts);
        assert_eq!(out.result_len, 0);
        let out = run_loop(&mut steps(), &[s.sot], &cfg(&s, true, 40, 500), &never).unwrap();
        assert!(out.completed && !out.failed);
        assert_eq!(out.result_len, 3);
        // with more than 30 s left, a timestamp near the end of the window is not the end of the audio
        let mut src = Script::new([b, 1000, b + 1495, b + 1495, s.eot].iter().map(|&t| step(&[(t as usize, 10.0)])).collect());
        let out = run_loop(&mut src, &[s.sot], &cfg(&s, true, 40, 3500), &never).unwrap();
        assert_eq!(out.tokens.len(), 4);
    }

    #[test]
    fn using_every_step_without_timestamps_is_a_repetition_loop() {
        let s = sp();
        let v = vocab();
        // 220 different tokens, so the entropy rule does not apply
        let steps: Vec<Vec<f32>> = (0..220).map(|i| step(&[(300 + i, 10.0)])).collect();
        let mut src = Script::new(steps);
        let _ = decode_core(&core(&s, &v, vec![0.0, 0.2], false), &mut src, &never).unwrap();
        assert_eq!(src.restarts, 1);
    }

    #[test]
    fn a_segment_starts_at_the_last_timestamp_of_the_run() {
        let s = sp();
        let b = s.beg;
        let segs = build_segments(&vocab(), &s, &[b, 1000, b + 100, b + 150, 1002, b + 250], true, 500, 3000);
        assert_eq!(segs.len(), 2);
        assert!(near(segs[0].end_s, 2.0) && near(segs[1].start_s, 3.0), "{} {}", segs[0].end_s, segs[1].start_s);
    }

    #[test]
    fn text_after_the_last_timestamp_is_left_for_the_next_window() {
        let s = sp();
        let v = vocab();
        let b = s.beg as usize;
        let steps = |tail: Vec<Vec<f32>>| {
            let mut all = vec![step(&[(b, 10.0)]), step(&[(1000, 10.0)]), step(&[(b + 100, 10.0)])];
            all.extend(tail);
            Script::new(all)
        };
        // <0.00> hello <2.00><2.00> world <eot>
        let mut src = steps(vec![step(&[(b + 100, 10.0)]), step(&[(1001, 10.0)]), step(&[(s.eot as usize, 10.0)])]);
        let r = decode_core(&core(&s, &v, vec![0.0], true), &mut src, &never).unwrap();
        assert_eq!(r.advance_frames, 200);
        assert_eq!(r.text_tokens, vec![1000]);
        assert_eq!(r.segments.len(), 1);
        // a single timestamp ending consumes the window and keeps everything
        let mut src = steps(vec![step(&[(s.eot as usize, 10.0)])]);
        let r = decode_core(&core(&s, &v, vec![0.0], true), &mut src, &never).unwrap();
        assert_eq!(r.advance_frames, 3000);
        assert_eq!(r.text_tokens, vec![1000]);
    }

    #[test]
    fn word_times_and_beam_search_run_on_the_synthetic_model() {
        with_synth(1, 29, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let enc = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 4);
            for beam_size in [0, 3] {
                let o = DecodeOptions { word_timestamps: true, beam_size, ..opts(Some("pt"), false) };
                let a = decode_window_ex(&dec, bin, &enc, &o, &WindowParams::default(), &never).unwrap();
                let b = decode_window_ex(&dec, bin, &enc, &o, &WindowParams::default(), &never).unwrap();
                assert_eq!(a.segments, b.segments, "deterministic");
                for sgm in &a.segments {
                    assert!(!sgm.words.is_empty() || sgm.tokens.is_empty());
                    assert!(sgm.words.iter().all(|w| w.start_s >= 0.0 && w.end_s <= 30.0));
                }
            }
        });
    }

    #[test]
    fn temperature_ladder_values() {
        assert_eq!(temperature_ladder(0.0).len(), 6);
        let l = temperature_ladder(0.0);
        assert!((l[1] - 0.2).abs() < 1e-6 && (l[5] - 1.0).abs() < 1e-5);
        assert_eq!(temperature_ladder(0.6).len(), 3);
        assert_eq!(temperature_ladder(1.5), vec![1.5]);
        assert_eq!(temperature_ladder(f32::NAN), temperature_ladder(0.0));
    }

    // ---------------- the real decoder on the synthetic model

    fn opts(lang: Option<&str>, ts: bool) -> DecodeOptions {
        DecodeOptions { language: lang.map(String::from), translate: false, timestamps: ts, temperature: 0.0, prompt: None, max_tokens: 10, ..Default::default() }
    }

    #[test]
    fn decode_window_on_the_synthetic_model_is_deterministic_and_sane() {
        with_synth(1, 29, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let enc = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 4);
            let a = decode_window_ex(&dec, bin, &enc, &opts(Some("pt"), true), &WindowParams::default(), &never).unwrap();
            let b = decode_window_ex(&dec, bin, &enc, &opts(Some("pt"), true), &WindowParams::default(), &never).unwrap();
            assert_eq!(a.text_tokens, b.text_tokens);
            assert_eq!(a.language, "pt");
            assert!(a.advance_s > 0.0 && a.advance_s <= 30.001);
            for sgm in &a.segments {
                assert!(sgm.start_s >= 0.0 && sgm.start_s <= sgm.end_s && sgm.end_s <= 30.001, "{} {}", sgm.start_s, sgm.end_s);
            }
            // the contract wrapper returns the same segments
            let c = decode_window(&dec, bin, &enc, &opts(Some("pt"), true), &never).unwrap();
            assert_eq!(c.len(), a.segments.len());
            // auto detection picks some language of the table
            let r = decode_window_ex(&dec, bin, &enc, &opts(None, false), &WindowParams::default(), &never).unwrap();
            assert!(LANG_CODES.contains(&r.language.as_str()));
            let (code, p) = detect_language(&dec, &enc, bin);
            assert!(LANG_CODES.contains(&code.as_str()) && p > 0.0 && p <= 1.0);
            assert_eq!(code, r.language);
            // unknown language and immediate cancel are errors, not panics
            assert!(decode_window_ex(&dec, bin, &enc, &opts(Some("xx"), true), &WindowParams::default(), &never).is_err());
            assert!(decode_window(&dec, bin, &enc, &opts(Some("pt"), true), &|| true).is_err());
        });
    }

    #[test]
    fn cancel_stops_the_real_decoder_loop() {
        with_synth(0, 31, |bin| {
            let dec = WhisperDecoder::new(bin).unwrap();
            let enc = rand_vec(bin.hp.n_audio_ctx * bin.hp.n_text_state, 6);
            let n = Cell::new(0);
            let r = decode_window(&dec, bin, &enc, &opts(Some("en"), false), &|| {
                n.set(n.get() + 1);
                n.get() > 2
            });
            // either the model ended on its own before the third check, or it was cancelled; never more checks than tokens
            if r.is_err() {
                assert_eq!(n.get(), 3);
            }
        });
    }
}
