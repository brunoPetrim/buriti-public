//! `POST /v1/audio/transcriptions` (D103), in the shape of the OpenAI API: a `multipart/form-data` body with `file`,
//! `model` and optionally `language`, `temperature` and `response_format` (`json`, the default, `text`, `srt`, `vtt` or
//! `verbose_json`). With the Whisper engine also `prompt`, `beam_size` (1 to 8, a Buriti extension), `vad_filter` (`true` or
//! `false`, a Buriti extension of the built-in Whisper: skip the silent parts; without it the setting `whisper_vad` decides) and
//! `POST /v1/audio/translations` (into English). Anything else is refused rather than ignored.
//!
//! `response_format=diarized_json` (a70, Whisper engine only) also says who spoke, see `src/diar/`; with it `chunking_strategy` may be `auto` and
//! `num_speakers` (a Buriti extension) may say how many people talk.
//!
//! The model gives no timestamps. For `srt`, `vtt` and `verbose_json` the audio is cut into blocks of at most 30 s at the
//! quietest moment near the end of each block, every block is transcribed on its own, and the times are those of the
//! blocks: coarse, and a word at a cut may suffer.
//!
//! The audio goes to the active engine (`Engine::audio`, D99/D100) through `Engine::transcribe`. By default that is an
//! ordinary chat request with a transcription instruction (`TranscribeJob::into_chat`): a chat answer of an audio model,
//! not a dedicated speech-to-text decoder, so the text may differ from what was said.
//!
//! The multipart reader is deliberately small: the body is already in memory (capped by the route), field names are
//! matched exactly, and a malformed body is an error.

use axum::{
    body::Bytes,
    extract::State,
    http::{header, HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    Json,
};
use futures_util::StreamExt;
use serde_json::{json, Value};

use crate::{
    audio::{self, ChatAudio, SAMPLE_RATE},
    engine::{sse_events, Engine, TranscribeJob},
    openai::{engine_failure, oai_err, ready_engine},
    server::Shared,
};

/// The largest request body (OpenAI's own file limit). 5 minutes of 16 kHz mono 16-bit audio are 9.6 MB; stereo or
/// higher rates reach this limit sooner.
pub const MAX_BODY: usize = 25 * 1024 * 1024;
const MAX_PARTS: usize = 16;

#[derive(Debug)]
pub struct Part<'a> {
    pub name: String,
    /// the `filename` of the part, as the client wrote it (never used as a path)
    pub filename: Option<String>,
    pub data: &'a [u8],
}

/// The boundary of a `multipart/form-data` content type.
pub fn boundary(content_type: &str) -> Option<String> {
    let mut parts = content_type.split(';');
    if !parts.next()?.trim().eq_ignore_ascii_case("multipart/form-data") {
        return None;
    }
    let b = parts.find_map(|p| {
        let (k, v) = p.trim().split_once('=')?;
        k.eq_ignore_ascii_case("boundary").then(|| v.trim().trim_matches('"').to_string())
    })?;
    (!b.is_empty() && b.len() <= 200).then_some(b)
}

fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    let first = *needle.first()?;
    let mut at = 0;
    while at + needle.len() <= hay.len() {
        let p = at + hay[at..=hay.len() - needle.len()].iter().position(|&c| c == first)?;
        if &hay[p..p + needle.len()] == needle {
            return Some(p);
        }
        at = p + 1;
    }
    None
}

/// The value of a quoted (or bare) parameter of a `Content-Disposition` header.
fn disposition_param(header: &str, key: &str) -> Option<String> {
    let mut rest = header.split_once(';')?.1;
    loop {
        let (k, after) = rest.split_once('=')?;
        let (value, next) = match after.strip_prefix('"') {
            Some(q) => {
                let end = q.find('"')?;
                (&q[..end], q[end + 1..].split_once(';').map_or("", |x| x.1))
            }
            None => match after.split_once(';') {
                Some((v, n)) => (v.trim(), n),
                None => (after.trim(), ""),
            },
        };
        if k.trim().eq_ignore_ascii_case(key) {
            return Some(value.to_string());
        }
        rest = next;
    }
}

/// Splits a `multipart/form-data` body into its parts.
pub fn parse_multipart<'a>(body: &'a [u8], boundary: &str) -> Result<Vec<Part<'a>>, String> {
    let bad = |w: &str| format!("Malformed multipart body: {w}.");
    let open = format!("--{boundary}").into_bytes();
    let delim = format!("\r\n--{boundary}").into_bytes();
    let start = find(body, &open).ok_or_else(|| bad("the boundary was not found"))?;
    let mut rest = &body[start + open.len()..];
    let mut out: Vec<Part> = Vec::new();
    loop {
        if rest.starts_with(b"--") {
            return Ok(out);
        }
        rest = rest.strip_prefix(b"\r\n").ok_or_else(|| bad("a boundary line is not followed by a line break"))?;
        let head_end = find(rest, b"\r\n\r\n").ok_or_else(|| bad("a part has no headers"))?;
        if head_end > 4096 {
            return Err(bad("the headers of a part are too long"));
        }
        let headers = String::from_utf8_lossy(&rest[..head_end]);
        let param = |key: &str| {
            headers.lines().find_map(|l| {
                let (k, v) = l.split_once(':')?;
                k.trim().eq_ignore_ascii_case("content-disposition").then(|| disposition_param(v, key))?
            })
        };
        let name = param("name").ok_or_else(|| bad("a part has no name"))?;
        let filename = param("filename");
        let data = &rest[head_end + 4..];
        let end = find(data, &delim).ok_or_else(|| bad("a part is not closed (truncated upload?)"))?;
        if out.len() >= MAX_PARTS {
            return Err(bad("too many parts"));
        }
        out.push(Part { name, filename, data: &data[..end] });
        rest = &data[end + delim.len()..];
    }
}

#[derive(Debug)]
pub struct Fields<'a> {
    pub file: &'a [u8],
    pub language: Option<String>,
    pub temperature: f32,
    pub format: Format,
    /// `timestamp_granularities[]=word` (A21-S26): word times in `verbose_json`, Whisper engine only
    pub words: bool,
    /// only `word` was asked for: the `verbose_json` answer then carries `words` and no `segments` (as the OpenAI API does)
    pub words_only: bool,
    /// `keep_alive` (a Buriti extension, same values as the chat routes): how long the model that serves stays loaded afterwards
    pub keep: Option<crate::idle::KeepAlive>,
    /// Whisper only: text that conditions the transcription
    pub prompt: Option<String>,
    /// Whisper only: beam width, 0 when not given
    pub beam_size: usize,
    /// built-in Whisper only: skip the silent parts; `None` = the setting decides
    pub vad_filter: Option<bool>,
    /// `diarized_json` only: how many people talk, when the client knows
    pub speakers: Option<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Json,
    Text,
    Srt,
    Vtt,
    Verbose,
    /// who spoke (`src/diar/`)
    Diarized,
}

/// Checks the fields of the form. Unknown or unsupported fields are errors.
pub fn parse_fields<'a>(parts: &[Part<'a>]) -> Result<Fields<'a>, String> {
    let (mut file, mut model, mut language, mut temperature, mut format, mut keep) = (None, None, None, None, None, None);
    let mut granularity: Vec<&str> = Vec::new();
    let (mut prompt, mut beam, mut vad) = (None, None, None);
    let (mut chunking, mut speakers) = (None, None);
    for p in parts {
        let text = || std::str::from_utf8(p.data).map(str::trim).map_err(|_| format!("The field `{}` is not text.", p.name));
        let seen = match p.name.as_str() {
            "file" => file.replace(p.data).is_some(),
            "model" => model.replace(text()?).is_some(),
            "language" => language.replace(text()?).is_some(),
            "temperature" => temperature.replace(text()?).is_some(),
            "response_format" => format.replace(text()?).is_some(),
            // the field is a list: a client may send `word` and `segment` together
            "timestamp_granularities[]" => {
                let g = text()?;
                let dup = granularity.contains(&g);
                granularity.push(g);
                dup
            }
            "keep_alive" => keep.replace(text()?).is_some(),
            "prompt" => prompt.replace(text()?).is_some(),
            "beam_size" => beam.replace(text()?).is_some(),
            "vad_filter" => vad.replace(text()?).is_some(),
            "chunking_strategy" => chunking.replace(text()?).is_some(),
            "num_speakers" => speakers.replace(text()?).is_some(),
            // a client may say explicitly that it does not want streaming
            "stream" if text()?.eq_ignore_ascii_case("false") => false,
            other => return Err(format!("The field `{}` is not supported (accepted: file, model, language, temperature, response_format, timestamp_granularities[], keep_alive, prompt, beam_size, vad_filter, chunking_strategy, num_speakers).", other.chars().take(40).collect::<String>())),
        };
        if seen {
            return Err(format!("The field `{}` is repeated.", p.name));
        }
    }
    let file = file.ok_or("The field `file` is required.")?;
    if model.is_none_or(str::is_empty) {
        return Err("The field `model` is required.".into());
    }
    let language = match language.filter(|l| !l.is_empty()) {
        None => None,
        Some(l) if l.len() == 2 && l.bytes().all(|b| b.is_ascii_alphabetic()) => Some(l.to_ascii_lowercase()),
        Some(_) => return Err("`language` must be a two-letter ISO 639-1 code (for example `en` or `pt`).".into()),
    };
    let temperature = match temperature.filter(|t| !t.is_empty()) {
        None => 0.0,
        Some(t) => t.parse::<f32>().ok().filter(|t| (0.0..=1.0).contains(t)).ok_or("`temperature` must be a number from 0 to 1.")?,
    };
    let format = match format.filter(|f| !f.is_empty()) {
        None | Some("json") => Format::Json,
        Some("text") => Format::Text,
        Some("srt") => Format::Srt,
        Some("vtt") => Format::Vtt,
        Some("verbose_json") => Format::Verbose,
        Some("diarized_json") => Format::Diarized,
        Some(_) => return Err("`response_format` must be `json`, `text`, `srt`, `vtt`, `verbose_json` or `diarized_json`.".into()),
    };
    let (chunking, speakers) = (chunking.filter(|c: &&str| !c.is_empty()), speakers.filter(|s: &&str| !s.is_empty()));
    if (chunking.is_some() || speakers.is_some()) && format != Format::Diarized {
        return Err("`chunking_strategy` and `num_speakers` need `response_format` = `diarized_json`.".into());
    }
    if chunking.is_some_and(|c| c != "auto") {
        return Err("`chunking_strategy` accepts only `auto`.".into());
    }
    let speakers = speakers.map(crate::diar::api::parse_speakers).transpose()?;
    if let Some(g) = granularity.iter().find(|g| !matches!(**g, "segment" | "word")) {
        return Err(format!("`timestamp_granularities[]` accepts `segment` or `word`, not `{}`.", g.chars().take(20).collect::<String>()));
    }
    if !granularity.is_empty() && format != Format::Verbose {
        return Err("`timestamp_granularities[]` needs `response_format` = `verbose_json`.".into());
    }
    let words = granularity.contains(&"word");
    let words_only = words && !granularity.contains(&"segment");
    // the form carries text only: "300", "5m", "-1" and "0" are read with the same parser as the JSON routes
    let keep = match keep.filter(|k: &&str| !k.is_empty()) {
        None => None,
        Some(k) => crate::idle::parse_keep_alive(&json!({ "keep_alive": k }))?,
    };
    let prompt = prompt.filter(|p| !p.is_empty()).map(str::to_string);
    if prompt.as_ref().is_some_and(|p| p.len() > 4000) {
        return Err("`prompt` is too long (limit of 4000 bytes; only about the last 220 tokens are used).".into());
    }
    let beam_size = match beam.filter(|b: &&str| !b.is_empty()) {
        None => 0,
        Some(b) => b.parse::<usize>().ok().filter(|b| (1..=crate::native::whisper::beam::MAX_BEAM).contains(b)).ok_or("`beam_size` must be a number from 1 to 8.")?,
    };
    let vad_filter = match vad.map(|v: &str| v.to_ascii_lowercase()).as_deref() {
        None | Some("") => None,
        Some("true" | "1") => Some(true),
        Some("false" | "0") => Some(false),
        Some(_) => return Err("`vad_filter` must be `true` or `false`.".into()),
    };
    Ok(Fields { file, language, temperature, format, words, words_only, keep, prompt, beam_size, vad_filter, speakers })
}

/// The output budget of a transcription: generous for speech (about 3 to 5 tokens per second) and inside the context.
pub fn output_budget(ctx: usize, audio_tokens: usize, seconds: usize) -> Option<u32> {
    let free = ctx.saturating_sub(audio_tokens + 64);
    let n = (seconds * 8 + 64).min(free).min(ctx / 2);
    (n >= 32).then_some(n as u32)
}

fn bad(msg: impl Into<String>) -> Response {
    oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", msg)
}

/// Blocks of at most 30 s (start, end, in samples), each cut at the quietest 200 ms near its end. The last block keeps at
/// least 10 s: given a few seconds alone, Voxtral tends to answer them instead of transcribing.
fn blocks(s: &[i16]) -> Vec<(usize, usize)> {
    let rate = SAMPLE_RATE as usize;
    let (max, window) = (30 * rate, rate / 5);
    let mut out = Vec::new();
    let mut at = 0;
    while s.len() - at > max {
        let hi = (at + max).min(s.len() - 10 * rate);
        let lo = (at + 20 * rate).min(hi - 5 * rate);
        let loud = |p: usize| s[p..p + window].iter().map(|&v| i64::from(v).abs()).sum::<i64>();
        // the last of the equally quiet windows keeps the block long
        let best = (lo..=hi - window).step_by(window / 2).min_by_key(|&p| (loud(p), usize::MAX - p)).unwrap_or(hi - window);
        let cut = best + window / 2;
        out.push((at, cut));
        at = cut;
    }
    out.push((at, s.len()));
    out
}

/// SubRip (`vtt` = false) or WebVTT text from (start, end, text) in seconds.
pub(crate) fn subtitles(segments: &[(f64, f64, String)], vtt: bool) -> String {
    let time = |t: f64| {
        let ms = (t * 1000.0).round() as u64;
        format!("{:02}:{:02}:{:02}{}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, if vtt { '.' } else { ',' }, ms % 1000)
    };
    let mut out = String::from(if vtt { "WEBVTT\n\n" } else { "" });
    for (i, (start, end, text)) in segments.iter().enumerate() {
        if !vtt {
            out.push_str(&format!("{}\n", i + 1));
        }
        out.push_str(&format!("{} --> {}\n{text}\n\n", time(*start), time(*end)));
    }
    out
}

/// Clips shorter than this (16 kHz samples, 1.5 s) are refused on the chat-model route: with about 1 s of audio the
/// model answered instead of transcribing in both engines (D135). Not a measured limit; a safety margin above 1 s.
pub const MIN_SAMPLES: usize = SAMPLE_RATE as usize * 3 / 2;

/// The coded error `err_audio_too_short` for a clip of `samples` (16 kHz mono) under `MIN_SAMPLES`, else `None`.
pub fn too_short(samples: usize) -> Option<String> {
    if samples >= MIN_SAMPLES {
        return None;
    }
    let secs = format!("{:.1}", samples as f64 / f64::from(SAMPLE_RATE));
    Some(crate::errcode::coded(
        "err_audio_too_short",
        &[&secs],
        format!("The audio is too short ({secs} s). A clip under 1.5 s may be answered instead of transcribed: send a longer clip, or choose Whisper as the transcription engine in Settings."),
    ))
}

/// One pass of the model over one piece of audio.
async fn transcribe_one(engine: &dyn Engine, samples: &[i16], language: Option<String>, temperature: f32, ctx: usize, audio_tokens: usize) -> Result<String, Response> {
    let Some(max_tokens) = output_budget(ctx, audio_tokens, samples.len().div_ceil(SAMPLE_RATE as usize)) else {
        return Err(bad(format!("The audio does not fit in the configured context (about {audio_tokens} tokens of audio, context of {ctx}). Send a shorter clip or raise the context in Settings.")));
    };
    let floats = samples.iter().map(|&s| s as f32 / 32768.0).collect();
    let job = TranscribeJob { audio: ChatAudio { msg: 0, wav: wav_of(samples), samples: floats }, language, temperature, max_tokens };
    let upstream = engine.transcribe(job).await.map_err(|e| engine_failure(crate::errcode::english(&e)))?;
    let (mut text, mut finish) = (String::new(), None);
    let mut events = Box::pin(sse_events(upstream));
    while let Some(v) = events.next().await {
        if let Some(e) = engine_error(&v) {
            return Err(oai_err(StatusCode::BAD_GATEWAY, "engine_error", e));
        }
        let choice = &v["choices"][0];
        text.push_str(choice["delta"]["content"].as_str().or_else(|| choice["text"].as_str()).unwrap_or(""));
        if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
            finish = Some(f.to_string());
        }
    }
    match finish.as_deref() {
        Some("stop") => Ok(text.trim().to_string()),
        // a cut transcription looks complete to the client, so it is an error
        Some("length") => Err(bad("The transcription did not finish within the output limit (context too small for this clip, or the model kept repeating). Raise the context or send a shorter clip.")),
        _ => Err(oai_err(StatusCode::BAD_GATEWAY, "engine_error", "The engine stopped before finishing the transcription.")),
    }
}

pub async fn handler(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    serve(st, headers, raw, false).await
}

/// `POST /v1/audio/translations`: the same form, the answer in English (Whisper engine only).
pub async fn translations_handler(State(st): State<Shared>, headers: HeaderMap, raw: Bytes) -> Response {
    serve(st, headers, raw, true).await
}

async fn serve(st: Shared, headers: HeaderMap, raw: Bytes, translate: bool) -> Response {
    // the run log (A36-RUNLOG): `None` while it is off; dropped before the end (the client left) it is written as `cancelled`
    let mut pend = crate::runlog::Pending::begin("transcribe", "", "other");
    let r = serve_inner(st, headers, raw, translate, &mut pend).await;
    let status = r.status().as_u16();
    match pend {
        // refused before any model work: not a run
        Some(p) if status >= 400 && p.run.model.is_empty() => p.discard(),
        Some(p) if status >= 400 => p.finish("error", &crate::runlog::http_code(status)),
        Some(p) => p.finish("ok", ""),
        None => {}
    }
    r
}

async fn serve_inner(st: Shared, headers: HeaderMap, raw: Bytes, translate: bool, pend: &mut Option<crate::runlog::Pending>) -> Response {
    // `X-Buriti-Keep-Alive` (D223 note): read first, so a bad header is refused before the audio is touched; the form field wins
    let header_keep = match crate::idle::keep_alive_from_headers(&headers) {
        Ok(k) => k,
        Err(e) => return bad(e),
    };
    let Some(b) = headers.get(header::CONTENT_TYPE).and_then(|h| h.to_str().ok()).and_then(boundary) else {
        return bad("The body must be multipart/form-data with the fields `file` and `model`.");
    };
    // parsing and resampling up to 25 MB: off the async threads
    let prepared = tokio::task::spawn_blocking(move || {
        let parts = parse_multipart(&raw, &b)?;
        let f = parse_fields(&parts)?;
        let samples = crate::wavconv::to_16k_mono(f.file)?;
        Ok::<_, String>((samples, f.language, f.temperature, f.format, f.keep, (f.words, f.words_only), (f.prompt, f.beam_size, f.vad_filter, f.speakers)))
    })
    .await;
    let (samples, language, temperature, format, keep, words, (prompt, beam_size, vad_filter, speakers)) = match prepared {
        Ok(Ok(p)) => p,
        Ok(Err(e)) => return bad(e),
        Err(_) => return oai_err(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "Could not process the audio file."),
    };
    let keep = if crate::idle::plant_s2(2) { header_keep.or(keep) } else { keep.or(header_keep) };
    let settings = st.settings.read().await.clone();
    if let Some(p) = pend.as_mut() {
        // the length of the audio only: a number, never the content
        p.run.extra.push(("audio_seconds", (samples.len() as f64 / f64::from(SAMPLE_RATE) * 10.0).round() / 10.0));
    }
    if translate && words.0 {
        return bad("Word timestamps are not available for translations.");
    }
    if format == Format::Diarized && (translate || settings.transcribe_engine != "whisper") {
        return bad("`diarized_json` is available for transcriptions with the Whisper engine only: choose Whisper as the transcription engine in Settings.");
    }
    // asked for explicitly where it cannot be done: refused, never ignored
    if vad_filter == Some(true) && (!built_in(&settings.transcribe_engine) || settings.transcribe_engine == "whisper" && settings.whisper_engine == "server") && !crate::vad::plant_vad(33) {
        return bad("`vad_filter` works with the built-in Whisper engine only: choose Whisper as the transcription engine in Settings, and not the whisper.cpp server.");
    }
    let cohere = settings.transcribe_engine == crate::whisper::cohere::ENGINE;
    if cohere {
        if let Err(e) = crate::whisper::cohere::check(language.as_deref(), translate, prompt.is_some(), beam_size) {
            return bad(crate::whisper::api_text(&e));
        }
    }
    let qwen = crate::whisper::qwen_asr::find(&settings.transcribe_engine);
    if qwen.is_some() {
        if let Err(e) = crate::whisper::qwen_asr::check(language.as_deref(), translate, words.0, beam_size) {
            return bad(crate::whisper::api_text(&e));
        }
    }
    // TinyASR does not detect the language: the request's own, else the one chosen in Settings
    let tiny = settings.transcribe_engine == crate::whisper::tinyasr::ENGINE;
    let language = if tiny { crate::whisper::tinyasr::language_of(language, &settings) } else { language };
    if tiny {
        if let Err(e) = crate::whisper::tinyasr::check(language.as_deref(), translate, prompt.is_some(), words.0, beam_size) {
            return bad(crate::whisper::api_text(&e));
        }
    }
    let other = cohere || qwen.is_some() || tiny;
    if built_in(&settings.transcribe_engine) {
        if let Some(p) = pend.as_mut() {
            let engine = if !other && settings.whisper_engine == "server" { "whisper.cpp" } else { "own" };
            p.run.model = if cohere { crate::whisper::cohere::ID.to_string() } else if tiny { crate::whisper::tinyasr::ID.to_string() } else if let Some(m) = qwen { m.id.to_string() } else if settings.whisper_model.is_empty() { "default".to_string() } else { settings.whisper_model.clone() };
            p.run.engine = engine.to_string();
            p.run.processor = "cpu".to_string();
        }
        let extra = WhisperExtra { prompt, translate, beam_size, vad: wants_vad(vad_filter, settings.whisper_vad && !other), speakers };
        return whisper_response(&st, &settings, samples, language, temperature, format, keep, words, extra).await;
    }
    if translate || prompt.is_some() || beam_size > 1 {
        return bad("Translation, `prompt` and `beam_size` need the Whisper engine: choose Whisper as the transcription engine in Settings.");
    }
    if words.0 && !crate::whisper::plant_words(5) {
        return bad("Word timestamps (`timestamp_granularities[]=word`) need the Whisper engine: choose Whisper as the transcription engine in Settings. The audio models give no word times.");
    }
    // D135/D138: a chat model may answer a clip this short instead of transcribing it (Whisper does not, and returned above)
    if let Some(e) = too_short(samples.len()) {
        return bad(crate::errcode::english(&e));
    }
    let engine = match ready_engine(&st).await {
        Ok(e) => e,
        Err(r) => return r,
    };
    let Some(caps) = engine.audio() else {
        return bad("The active model or engine does not accept audio. Load an audio model (Voxtral Mini) with its audio projector.");
    };
    if let Some(p) = pend.as_mut() {
        p.run.model = crate::openai::model_id(&settings);
        p.run.engine = crate::runlog::engine_word(engine.name()).to_string();
        p.run.processor = "cpu".to_string();
    }
    let ctx = st.settings.read().await.ctx_size as usize;
    let timed = matches!(format, Format::Srt | Format::Vtt | Format::Verbose);
    let pieces = if timed { blocks(&samples) } else { vec![(0, samples.len())] };
    let rate = f64::from(SAMPLE_RATE);
    let mut segments = Vec::new();
    let last = pieces.len().saturating_sub(1);
    for (i, (a, z)) in pieces.into_iter().enumerate() {
        let piece = &samples[a..z];
        // each piece is one request of the engine: a `keep_alive` of 0 only counts after the last one (it would reload the model per piece)
        engine.set_keep_alive(if i < last && keep == Some(crate::idle::KeepAlive::For(std::time::Duration::ZERO)) { Some(crate::idle::KeepAlive::Forever) } else { keep });
        match transcribe_one(&*engine, piece, language.clone(), temperature, ctx, caps.tokens(piece.len())).await {
            Ok(text) if timed && text.is_empty() => {}
            Ok(text) => segments.push((a as f64 / rate, z as f64 / rate, text)),
            Err(r) => {
                engine.apply_keep_alive(keep).await; // a failed piece must not leave the temporary "keep" of the earlier ones in force
                return r;
            }
        }
    }
    let text = segments.iter().map(|s| s.2.as_str()).collect::<Vec<_>>().join(" ");
    render(format, &segments, text, samples.len() as f64 / rate, language, None, "transcribe")
}

/// Are the silent parts skipped? The field of the request wins over the setting.
pub(crate) fn wants_vad(field: Option<bool>, setting: bool) -> bool {
    field.filter(|_| !crate::vad::plant_vad(32)).unwrap_or(setting)
}

/// What only the Whisper engine takes.
struct WhisperExtra {
    prompt: Option<String>,
    translate: bool,
    beam_size: usize,
    vad: bool,
    speakers: Option<usize>,
}

/// The answer in the format asked for, from (start, end, text) segments; shared by every engine.
/// `words`: (start, end, word) for `verbose_json`, with `true` when the segments are left out (only `word` was asked).
fn render(format: Format, segments: &[(f64, f64, String)], text: String, duration: f64, language: Option<String>, words: Option<(&[(f64, f64, String)], bool)>, task: &str) -> Response {
    match format {
        Format::Json => Json(json!({ "text": text })).into_response(),
        // not reached with an audio model: only Whisper takes this format, and `Voices::answer` writes it
        Format::Diarized => Json(crate::diar::api::body(&[], &text, duration)).into_response(),
        Format::Text => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], format!("{text}\n")).into_response(),
        Format::Srt => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], subtitles(segments, false)).into_response(),
        Format::Vtt => ([(header::CONTENT_TYPE, "text/vtt; charset=utf-8")], subtitles(segments, true)).into_response(),
        Format::Verbose => {
            let list: Vec<Value> = segments.iter().enumerate().map(|(i, (a, z, t))| json!({ "id": i, "start": a, "end": z, "text": t })).collect();
            let mut out = json!({ "task": task, "duration": duration, "text": text });
            if words.is_none_or(|w| !w.1 || crate::whisper::plant_words(4)) {
                out["segments"] = json!(list);
            }
            if let Some((w, _)) = words {
                out["words"] = json!(w.iter().map(|(a, z, t)| json!({ "word": t, "start": a, "end": z })).collect::<Vec<Value>>());
            }
            if let Some(l) = language {
                out["language"] = json!(l);
            }
            Json(out).into_response()
        }
    }
}

/// The engines of the `Whisper` front: they have their own model and need no chat model.
fn built_in(engine: &str) -> bool {
    engine == "whisper" || engine == crate::whisper::cohere::ENGINE || engine == crate::whisper::tinyasr::ENGINE || crate::whisper::qwen_asr::find(engine).is_some()
}

/// Transcription by whisper.cpp (D122): no chat model is needed, the segments carry the server's own times and the
/// 30 s blocks of the other engines are not used.
#[allow(clippy::too_many_arguments)]
async fn whisper_response(st: &Shared, settings: &crate::config::Settings, samples: Vec<i16>, language: Option<String>, temperature: f32, format: Format, keep: Option<crate::idle::KeepAlive>, words: (bool, bool), extra: WhisperExtra) -> Response {
    let timed = matches!(format, Format::Srt | Format::Vtt | Format::Verbose | Format::Diarized);
    let voices = match format {
        Format::Diarized => match crate::diar::api::prepare(st, &samples, extra.speakers) {
            Ok(v) => Some(v),
            Err(r) => return r,
        },
        _ => None,
    };
    let duration = samples.len() as f64 / f64::from(SAMPLE_RATE);
    let job = crate::whisper::Job { wav: wav_of(&samples), language: language.clone(), temperature, timed, words: words.0 || voices.is_some(), prompt: extra.prompt, translate: extra.translate, beam_size: extra.beam_size, vad: extra.vad };
    let task = if extra.translate { "translate" } else { "transcribe" };
    drop(samples);
    let t = match st.whisper.transcribe_keep(settings, job, keep).await {
        Ok(t) => t,
        Err(e) => {
            let msg = crate::whisper::api_text(&e);
            return if crate::whisper::is_setup_error(&e) { oai_err(StatusCode::CONFLICT, "model_not_ready", msg) } else { oai_err(StatusCode::BAD_GATEWAY, "engine_error", msg) };
        }
    };
    if let Some(note) = t.note {
        return no_speech(format, note, duration, language, words, task);
    }
    let segments = if timed { t.segments } else if t.text.is_empty() { vec![] } else { vec![(0.0, duration, t.text.clone())] };
    // Cohere Transcribe and Qwen3-ASR join their own text: Chinese and Japanese take no space between segments
    let text = if timed && settings.transcribe_engine == "whisper" { segments.iter().map(|s| s.2.as_str()).collect::<Vec<_>>().join(" ") } else { t.text };
    if let Some(v) = voices {
        return v.answer(segments, t.words, text, duration).await;
    }
    if words.0 && t.words.is_empty() && !segments.is_empty() {
        return oai_err(StatusCode::BAD_GATEWAY, "engine_error", "The transcription engine gave no word times for this audio (an older whisper-server without token timestamps?).");
    }
    let word_list = t.words;
    render(format, &segments, text, duration, t.language.or(language), words.0.then_some((&word_list[..], words.1)), task)
}

/// The answer when voice detection found no speech: the empty transcript of the format, with the reason in `note` (JSON) and in the header
/// `X-Buriti-Note` (every format).
fn no_speech(format: Format, note: &'static str, duration: f64, language: Option<String>, words: (bool, bool), task: &str) -> Response {
    let mut r = match format {
        Format::Json => Json(json!({ "text": "", "note": note })).into_response(),
        Format::Diarized => {
            let mut out = crate::diar::api::body(&[], "", duration);
            out["note"] = json!(note);
            Json(out).into_response()
        }
        Format::Verbose => {
            let mut out = json!({ "task": task, "duration": duration, "text": "", "note": note });
            if !words.1 {
                out["segments"] = json!([]);
            }
            if words.0 {
                out["words"] = json!([]);
            }
            if let Some(l) = language {
                out["language"] = json!(l);
            }
            Json(out).into_response()
        }
        Format::Text | Format::Srt | Format::Vtt => render(format, &[], String::new(), duration, None, None, task),
    };
    r.headers_mut().insert("x-buriti-note", header::HeaderValue::from_static(note));
    r
}

/// An error the engine reports inside the stream (the own engine's `buriti_error`, or llama-server's `error`).
pub fn engine_error(v: &Value) -> Option<String> {
    if let Some(en) = v["buriti_error"]["en"].as_str() {
        return Some(en.to_string());
    }
    let e = v.get("error").filter(|e| !e.is_null())?;
    Some(e["message"].as_str().map(str::to_string).unwrap_or_else(|| e.to_string()))
}

/// The WAV shape the engines take (the one `audio::parse_wav` accepts).
pub fn wav_of(samples: &[i16]) -> Vec<u8> {
    let data = samples.len() as u32 * 2;
    let mut w = Vec::with_capacity(audio::HEADER_LEN + data as usize);
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + data).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    w.extend_from_slice(&16u32.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&1u16.to_le_bytes());
    w.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    w.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    w.extend_from_slice(&2u16.to_le_bytes());
    w.extend_from_slice(&16u16.to_le_bytes());
    w.extend_from_slice(b"data");
    w.extend_from_slice(&data.to_le_bytes());
    for s in samples {
        w.extend_from_slice(&s.to_le_bytes());
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A multipart body: `(name, value)` parts.
    pub fn body(b: &str, parts: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for (n, v) in parts {
            out.extend(format!("--{b}\r\nContent-Disposition: form-data; name=\"{n}\"{}\r\n\r\n", if *n == "file" { "; filename=\"a;b.wav\"\r\nContent-Type: audio/wav" } else { "" }).bytes());
            out.extend_from_slice(v);
            out.extend_from_slice(b"\r\n");
        }
        out.extend(format!("--{b}--\r\n").bytes());
        out
    }

    #[test]
    fn clips_under_one_and_a_half_seconds_are_too_short() {
        assert_eq!(MIN_SAMPLES, 24_000);
        assert!(too_short(MIN_SAMPLES).is_none(), "exactly 1.5 s is accepted");
        assert!(too_short(16_000 * 30).is_none());
        let e = too_short(MIN_SAMPLES - 1).expect("one sample under");
        let (code, args, en) = crate::errcode::parse(&e).unwrap();
        assert_eq!((code.as_str(), args.as_slice()), ("err_audio_too_short", &["1.5".to_string()][..]));
        assert!(en.contains("too short") && en.contains("Whisper"), "{en}");
        assert_eq!(crate::errcode::code_of(&too_short(0).unwrap()).as_deref(), Some("err_audio_too_short"), "empty audio too");
        assert!(crate::errcode::parse(&too_short(16_000).unwrap()).unwrap().1[0] == "1.0", "the length is shown with one decimal");
    }

    #[test]
    fn boundary_of_content_types() {
        assert_eq!(boundary("multipart/form-data; boundary=abc").as_deref(), Some("abc"));
        assert_eq!(boundary("Multipart/Form-Data; charset=utf-8; boundary=\"a b\"").as_deref(), Some("a b"));
        for bad in ["application/json", "multipart/form-data", "multipart/form-data; boundary=", "multipart/mixed; boundary=a"] {
            assert!(boundary(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn parts_keep_their_bytes_exactly() {
        // binary data with line breaks, dashes and a partial boundary inside
        let data = b"RIFF\r\n--XY\r\n\r\n--X\0\xff\r\n".to_vec();
        let b = body("XYZ", &[("model", b"m"), ("file", &data)]);
        let p = parse_multipart(&b, "XYZ").unwrap();
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].name.as_str(), p[0].data), ("model", &b"m"[..]));
        assert_eq!((p[1].name.as_str(), p[1].data), ("file", &data[..]));
        // the name is not taken from `filename`
        let odd = b"--q\r\nContent-Disposition: form-data; filename=\"name=model\"; name=\"file\"\r\n\r\nx\r\n--q--\r\n";
        let odd = parse_multipart(odd, "q").unwrap();
        assert_eq!((odd[0].name.as_str(), odd[0].filename.as_deref()), ("file", Some("name=model")));
    }

    #[test]
    fn broken_multipart_is_refused() {
        let good = body("q", &[("model", b"m")]);
        for bad in [&good[..good.len() - 12], &b"no boundary"[..], b"--q\r\nX: y\r\n\r\nv\r\n--q--\r\n", b"--qjunk"] {
            assert!(parse_multipart(bad, "q").is_err(), "{:?}", String::from_utf8_lossy(bad));
        }
        let many = body("q", &vec![("a", &b"1"[..]); MAX_PARTS + 1]);
        assert!(parse_multipart(&many, "q").unwrap_err().contains("too many"));
    }

    fn fields(parts: &[(&str, &[u8])]) -> Result<(Option<String>, f32, bool), String> {
        let b = body("q", parts);
        let p = parse_multipart(&b, "q").unwrap();
        parse_fields(&p).map(|f| (f.language, f.temperature, f.format == Format::Text))
    }

    /// A21-S26: `timestamp_granularities[]` is a list; `word` needs `verbose_json`; (words, words_only) comes out.
    #[test]
    fn granularities_are_a_list_and_word_needs_verbose_json() {
        let g = |list: &[&'static [u8]], fmt: &'static [u8]| {
            let mut parts: Vec<(&str, &[u8])> = vec![("file", b"x"), ("model", b"m"), ("response_format", fmt)];
            parts.extend(list.iter().map(|v| ("timestamp_granularities[]", *v)));
            let b = body("q", &parts);
            let p = parse_multipart(&b, "q").unwrap();
            parse_fields(&p).map(|f| (f.words, f.words_only))
        };
        assert_eq!(g(&[b"word"], b"verbose_json"), Ok((true, true)));
        assert_eq!(g(&[b"word", b"segment"], b"verbose_json"), Ok((true, false)));
        assert_eq!(g(&[b"segment", b"word"], b"verbose_json"), Ok((true, false)));
        assert_eq!(g(&[b"segment"], b"verbose_json"), Ok((false, false)));
        assert_eq!(g(&[], b"verbose_json"), Ok((false, false)));
        for (list, fmt, word) in [(&[&b"word"[..]][..], &b"json"[..], "verbose_json"), (&[b"word", b"word"], b"verbose_json", "repeated"), (&[b"char"], b"verbose_json", "accepts")] {
            let e = g(list, fmt).unwrap_err();
            assert!(e.contains(word), "{e}");
        }
    }

    #[test]
    fn fields_are_checked_and_unknown_ones_refused() {
        let base: [(&str, &[u8]); 2] = [("file", b"x"), ("model", b"whisper-1")];
        assert_eq!(fields(&base).unwrap(), (None, 0.0, false));
        let with = |extra: (&str, &'static [u8])| fields(&[base[0], base[1], extra]);
        assert_eq!(with(("language", b"PT")).unwrap().0.as_deref(), Some("pt"));
        assert_eq!(with(("temperature", b"0.4")).unwrap().1, 0.4);
        assert!(with(("response_format", b"text")).unwrap().2);
        assert!(!with(("response_format", b"json")).unwrap().2);
        assert!(with(("stream", b"false")).is_ok());
        for (extra, word) in [
            (("response_format", &b"xml"[..]), "json"),
            (("num_speakers", b"2"), "diarized_json"),
            (("chunking_strategy", b"auto"), "diarized_json"),
            (("language", b"english"), "ISO"),
            (("temperature", b"2"), "0 to 1"),
            (("temperature", b"nan"), "0 to 1"),
            (("stream", b"true"), "stream"),
            (("beam_size", b"9"), "beam_size"),
            (("timestamp_granularities[]", b"word"), "timestamp"),
            (("model", b"again"), "repeated"),
        ] {
            let e = with(extra).unwrap_err();
            assert!(e.contains(word), "{extra:?}: {e}");
        }
        assert!(fields(&[base[1]]).unwrap_err().contains("file"));
        assert!(fields(&[base[0]]).unwrap_err().contains("model"));
        assert!(fields(&[base[0], ("model", b" ")]).unwrap_err().contains("model"));
    }

    #[test]
    fn keep_alive_is_a_form_field_read_like_the_json_routes() {
        use crate::idle::KeepAlive;
        let keep = |v: &'static [u8]| {
            let b = body("q", &[("file", b"x"), ("model", b"whisper-1"), ("keep_alive", v)]);
            let p = parse_multipart(&b, "q").unwrap();
            parse_fields(&p).map(|f| f.keep)
        };
        assert_eq!(keep(b"5m").unwrap(), Some(KeepAlive::For(std::time::Duration::from_secs(300))));
        assert_eq!(keep(b"300").unwrap(), Some(KeepAlive::For(std::time::Duration::from_secs(300))), "a bare number is seconds");
        assert_eq!(keep(b"-1").unwrap(), Some(KeepAlive::Forever));
        assert_eq!(keep(b"0").unwrap(), Some(KeepAlive::For(std::time::Duration::ZERO)));
        assert_eq!(keep(b"").unwrap(), None, "an empty field is no value");
        assert!(keep(b"soon").unwrap_err().contains("keep_alive"));
        let none = body("q", &[("file", b"x"), ("model", b"m")]);
        assert_eq!(parse_fields(&parse_multipart(&none, "q").unwrap()).unwrap().keep, None);
        let twice = body("q", &[("file", b"x"), ("model", b"m"), ("keep_alive", b"1m"), ("keep_alive", b"2m")]);
        assert!(parse_fields(&parse_multipart(&twice, "q").unwrap()).unwrap_err().contains("repeated"));
    }

    #[test]
    fn long_audio_is_cut_at_a_quiet_moment_and_loses_nothing() {
        let rate = SAMPLE_RATE as usize;
        // 70 s of tone with a pause at 27 s
        let mut s = vec![1000i16; 70 * rate];
        s[27 * rate..27 * rate + rate / 2].fill(0);
        let cuts = blocks(&s);
        assert_eq!(cuts[0].0, 0);
        assert!((27 * rate..=27 * rate + rate / 2).contains(&cuts[0].1), "{cuts:?}");
        assert!(cuts.windows(2).all(|w| w[0].1 == w[1].0));
        assert_eq!(cuts.last().unwrap().1, s.len());
        assert!(cuts.iter().all(|&(a, b)| b - a <= 30 * rate && b - a >= 10 * rate), "{cuts:?}");
        let short = blocks(&s[..31 * rate]);
        assert!(short.len() == 2 && short[1].1 - short[1].0 >= 10 * rate, "{short:?}");
        assert_eq!(blocks(&s[..rate]), vec![(0, rate)]);
        assert_eq!(blocks(&s[..30 * rate + 1]).len(), 2);
        let seg = [(0.0, 27.25, "a".to_string()), (27.25, 3661.5, "b".to_string())];
        assert_eq!(subtitles(&seg, false), "1\n00:00:00,000 --> 00:00:27,250\na\n\n2\n00:00:27,250 --> 01:01:01,500\nb\n\n");
        assert!(subtitles(&seg, true).starts_with("WEBVTT\n\n00:00:00.000 --> 00:00:27.250\na\n"));
    }

    #[test]
    fn output_budget_stays_inside_the_context() {
        assert_eq!(output_budget(4096, 375, 30), Some(304));
        assert_eq!(output_budget(2048, 1875, 150), Some(109)); // what is left
        assert_eq!(output_budget(2048, 1875 + 100, 150), None);
        assert_eq!(output_budget(32768, 3750, 300), Some(2464));
        assert_eq!(output_budget(512, 187, 300), Some(256)); // never above half the context
    }

    #[test]
    fn the_wav_built_here_is_the_one_the_engines_accept() {
        let s: Vec<i16> = (0..2000).map(|i| (i * 31) as i16).collect();
        let back = audio::parse_wav(&wav_of(&s)).unwrap();
        assert_eq!(back, s.iter().map(|&v| v as f32 / 32768.0).collect::<Vec<_>>());
    }
}
