//! Cohere Transcribe 2 Nano in the own engine (ROADMAP item 149): `CohereLabs/cohere-transcribe-2.0-nano`, Apache 2.0, a
//! FastConformer encoder and a small decoder, 14 languages, with word times. EXPERIMENTAL.
//!
//! The folder of the Hugging Face repository is read as it is: `config.json`, `model.safetensors` (bf16) and `tokenizer.json`;
//! `alignment_tokenizer.json` (the file `alignment_tokenizer/tokenizer.json` of the repository) is needed for word times only.
//!
//! The reference is `CohereAsrV2ForConditionalGeneration` of Hugging Face transformers (Apache 2.0; commit
//! dd59f2d81565e947553c77d5ab2b17a4bfaf2068) and the model repository at revision d99838e261282b5198596c33d7a106ca66230ff0.
//!
//! What it does not do, and refuses: translation, a text prompt, beam search, telling the language it heard.

use std::path::Path;

use serde_json::Value;

use crate::{
    errcode::coded,
    hfmodel::safetensors::StDir,
    native::whisper::rng::{Discrete, Mt19937},
};

use super::whisper::{align::Word as TimedWord, decode::Segment, Transcript, MAX_SAMPLES};

mod align;
mod decoder;
mod encoder;
mod mel;
mod text;
mod weights;

pub use text::no_space;

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

/// The languages of the model card (`LANGUAGES`).
pub const LANGUAGES: [&str; 14] = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"];
/// Our name of `alignment_tokenizer/tokenizer.json`.
pub const ALIGN_FILE: &str = "alignment_tokenizer.json";
/// `max_length` of `generation_config.json`, the prompt included.
const MAX_LENGTH: usize = 512;
/// Seconds of one frame of the spectrogram.
const FRAME_S: f64 = 0.01;
/// `word_boundary_window_frames`, `word_boundary_penalty` and `word_boundary_min_duration_frames` of `processor_config.json`.
const LIMIT_WINDOW: usize = 48;
const LIMIT_PENALTY: f64 = 0.05;
const LIMIT_MIN: usize = 6;
/// A segment of the timed formats ends at the end of a sentence, at a pause this long, or after this many characters.
const PAUSE_S: f64 = 1.0;
const SEGMENT_CHARS: usize = 160;

/// Planted defects (`BURITI_PLANT_A70_ASR=<n>`, test builds only, read once per process): 1 the window is periodic, 2 the
/// variance divides by n, 3 the feed-forwards are not halved, 4 the rotation comes before the norm of Q and K, 5 the halves of the
/// GLU are swapped, 6 the batch norm forgets its mean, 7 the time heads read the block before theirs, 8 every query group reads the
/// first key head, 9 the keys of the audio are not normalised, 10 the pieces of a long clip all start at 0, 11 a long clip is cut at
/// the loudest point, 12 equal labels need no blank between them, 13 a word may have no length, 14 the German ß is not folded,
/// 15 the decimal point is dropped, 16 Chinese pieces are joined with a space, 17 the clean mode is ignored, 18 no dither, 19 the
/// 8-bit path drops the bias, 20 the parts of a frame are in the wrong order, 21 an unknown language is accepted, 22 words the time
/// head cannot label are lost from the segments.
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A70_ASR").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == _n
    }
    #[cfg(not(test))]
    {
        false
    }
}

pub(crate) fn bad_file(why: &str) -> String {
    format!("Cohere Transcribe folder: {why}")
}

pub(crate) fn cancelled() -> String {
    super::whisper::cancelled()
}

#[derive(Debug, Clone)]
pub struct EncoderConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub ff: usize,
    pub eps: f32,
    pub theta: f32,
    pub conv_kernel: usize,
    pub factor: usize,
    pub sub_channels: usize,
    pub n_mel: usize,
}

impl EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
    /// Convolutions of stride 2.
    pub fn sub_layers(&self) -> usize {
        self.factor.trailing_zeros() as usize
    }
    /// Mel bands left after them.
    pub fn sub_bands(&self) -> usize {
        self.n_mel / self.factor
    }
}

#[derive(Debug, Clone)]
pub struct DecoderConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ff: usize,
    pub eps: f32,
    pub theta: f32,
}

#[derive(Debug, Clone)]
pub struct AlignConfig {
    pub ctc_layer: usize,
    pub limit_layer: usize,
    pub vocab: usize,
    pub hidden: usize,
    pub kernel: usize,
    pub dilations: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub enc: EncoderConfig,
    pub dec: DecoderConfig,
    pub align: AlignConfig,
    pub eos: u32,
}

/// The whole number `key` of a section, from 1 to `max`.
fn num(v: &Value, key: &str, max: usize) -> Result<usize, String> {
    v[key].as_u64().map(|n| n as usize).filter(|n| (1..=max).contains(n)).ok_or_else(|| bad_file(&format!("config.json: {key} is missing or out of range")))
}

fn eps_theta(v: &Value) -> Result<(f32, f32), String> {
    let get = |x: &Value, key: &str| x.as_f64().filter(|e| e.is_finite() && *e > 0.0).map(|e| e as f32).ok_or_else(|| bad_file(&format!("config.json: {key} is missing")));
    if v["rope_parameters"]["rope_type"] != "default" || v["hidden_act"] != "silu" {
        return Err(bad_file("config.json: another activation or position scheme than the one this version knows"));
    }
    Ok((get(&v["rms_norm_eps"], "rms_norm_eps")?, get(&v["rope_parameters"]["rope_theta"], "rope_theta")?))
}

impl Config {
    pub fn parse(json: &str) -> Result<Config, String> {
        let v: Value = serde_json::from_str(json).map_err(|e| bad_file(&format!("config.json: {e}")))?;
        if v["model_type"] != "cohere_asr_v2" {
            return Err(bad_file("config.json: this is not a Cohere Transcribe 2 model"));
        }
        let (e, d, a) = (&v["encoder_config"], &v["decoder_config"], &v["alignment_head_config"]);
        let (eps, theta) = eps_theta(e)?;
        let enc = EncoderConfig {
            hidden: num(e, "hidden_size", 8192)?,
            layers: num(e, "num_hidden_layers", 256)?,
            heads: num(e, "num_attention_heads", 256)?,
            ff: num(e, "intermediate_size", 1 << 16)?,
            eps,
            theta,
            conv_kernel: num(e, "conv_kernel_size", 255)?,
            factor: num(e, "subsampling_factor", 64)?,
            sub_channels: num(e, "subsampling_conv_channels", 4096)?,
            n_mel: num(e, "num_mel_bins", 256)?,
        };
        let shapes = enc.hidden % enc.heads == 0 && enc.head_dim() % 2 == 0 && enc.conv_kernel % 2 == 1 && enc.factor.is_power_of_two() && enc.factor > 1 && enc.n_mel % enc.factor == 0;
        if !shapes || e["subsampling_conv_kernel_size"] != 3 || e["subsampling_conv_stride"] != 2 || e["attention_bias"] != false || e["mlp_bias"] != true || e["convolution_bias"] != true {
            return Err(bad_file("config.json: an encoder of another shape than the one this version knows"));
        }
        let (eps, theta) = eps_theta(d)?;
        let dec = DecoderConfig {
            vocab: num(d, "vocab_size", 1 << 20)?,
            hidden: num(d, "hidden_size", 8192)?,
            layers: num(d, "num_hidden_layers", 256)?,
            heads: num(d, "num_attention_heads", 256)?,
            kv_heads: num(d, "num_key_value_heads", 256)?,
            head_dim: num(d, "head_dim", 4096)?,
            ff: num(d, "intermediate_size", 1 << 16)?,
            eps,
            theta,
        };
        if dec.heads % dec.kv_heads != 0 || dec.head_dim % 2 != 0 || d["attention_bias"] != false || d["mlp_bias"] != false || v["tie_word_embeddings"] != true {
            return Err(bad_file("config.json: a decoder of another shape than the one this version knows"));
        }
        let align = AlignConfig {
            // counted from 0: layer 0 is a valid answer
            ctc_layer: a["word_timestamp_layer"].as_u64().unwrap_or(u64::MAX) as usize,
            limit_layer: a["word_boundary_layer"].as_u64().unwrap_or(u64::MAX) as usize,
            vocab: num(a, "vocab_size", 1 << 20)?,
            hidden: num(a, "hidden_size", 8192)?,
            kernel: num(a, "kernel_size", 255)?,
            dilations: a["word_boundary_dilations"].as_array().map(|l| l.iter().filter_map(|d| d.as_u64()).filter(|d| (1..=1024).contains(d)).map(|d| d as usize).collect()).unwrap_or_default(),
        };
        if align.ctc_layer >= enc.layers || align.limit_layer >= enc.layers || align.kernel % 2 == 0 || align.dilations.len() != a["word_boundary_dilations"].as_array().map_or(0, |l| l.len()) {
            return Err(bad_file("config.json: a time head of another shape than the one this version knows"));
        }
        let eos = v["eos_token_id"].as_u64().filter(|e| (*e as usize) < dec.vocab).ok_or_else(|| bad_file("config.json: eos_token_id is missing"))? as u32;
        Ok(Config { enc, dec, align, eos })
    }
}

/// What the caller asks of one transcription.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// one of `LANGUAGES`; `None` = the model decides (and does not tell)
    pub language: Option<String>,
    /// leave out fillers and repeated words (`<|clean|>` instead of `<|verbatim|>`)
    pub clean: bool,
    /// times of segments and words
    pub times: bool,
    /// 0 = always the most likely token
    pub temperature: f32,
}

/// A loaded model.
pub struct CohereAsr {
    cfg: Config,
    front: mel::FrontEnd,
    enc: encoder::Encoder,
    dec: decoder::Decoder,
    heads: align::Heads,
    words: text::Words,
    aligner: Option<text::Aligner>,
}

/// A word of a transcript.
#[derive(Debug, Clone, PartialEq)]
struct Placed {
    text: String,
    /// written after a space
    space: bool,
    /// start and end in seconds; none when the time head has no label for it, such as a lone dash
    time: Option<(f64, f64)>,
}

pub fn is_language(code: &str) -> bool {
    LANGUAGES.contains(&code) || plant(21)
}

pub fn language_error(code: &str) -> String {
    coded("err_cohere_language", &[code], format!("Cohere Transcribe does not know the language \"{code}\". It works with: {}.", LANGUAGES.join(", ")))
}

impl CohereAsr {
    /// Opens a model folder. The weights stay in the mapped file; `BURITI_COHERE_INT8=1` (experiment, environment only) makes 8-bit
    /// copies of the large matrices.
    pub fn load(dir: &Path) -> Result<CohereAsr, String> {
        Self::load_with(dir, std::env::var("BURITI_COHERE_INT8").is_ok_and(|v| v == "1"))
    }

    pub fn load_with(dir: &Path, int8: bool) -> Result<CohereAsr, String> {
        let read = |name: &str| std::fs::read_to_string(dir.join(name)).map_err(|e| bad_file(&format!("{name}: {e}")));
        let cfg = Config::parse(&read("config.json")?)?;
        let words = text::Words::load(&read("tokenizer.json")?)?;
        let store = weights::Store::new(StDir::open(dir)?, int8);
        // without its tokenizer the model still transcribes: only the times are missing
        let aligner = if dir.join(ALIGN_FILE).is_file() { Some(text::Aligner::load(&read(ALIGN_FILE)?)?) } else { None };
        let m = CohereAsr {
            front: mel::FrontEnd::new(cfg.enc.n_mel),
            enc: encoder::Encoder::load(&store, &cfg.enc)?,
            dec: decoder::Decoder::load(&store, &cfg.dec, cfg.enc.hidden)?,
            heads: align::Heads::load(&store, &cfg.align, &cfg.enc)?,
            words,
            aligner,
            cfg,
        };
        m.prompt(None, false)?;
        if m.aligner.as_ref().is_some_and(|a| a.blank as usize >= m.cfg.align.vocab) {
            return Err(bad_file("the alignment tokenizer does not belong to this model"));
        }
        Ok(m)
    }

    /// The tokens the decoder starts with (`prompt_template` of `processor_config.json`).
    fn prompt(&self, language: Option<&str>, clean: bool) -> Result<Vec<u32>, String> {
        let mode = if clean && !plant(17) { "<|clean|>" } else { "<|verbatim|>" };
        let language = format!("<|{}|>", language.unwrap_or("unklang"));
        [text::WORD_START, "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>", mode, &language]
            .iter()
            .map(|t| self.words.tok.token_to_id(t).filter(|i| (*i as usize) < self.cfg.dec.vocab).ok_or_else(|| bad_file(&format!("the tokenizer has no {t}"))))
            .collect()
    }

    /// The tokens written for one piece, up to the end of text or the longest answer.
    fn write(&self, enc: &encoder::Encoded, opt: &Options, rng: &mut Mt19937, cancel: &dyn Fn() -> bool) -> Result<Vec<u32>, String> {
        let prompt = self.prompt(opt.language.as_deref(), opt.clean)?;
        let mut s = self.dec.session(&enc.states, enc.n);
        let mut scores = s.step(&prompt);
        let mut out = Vec::new();
        while s.len() < MAX_LENGTH {
            if cancel() {
                return Err(cancelled());
            }
            let next = pick(&mut scores, opt.temperature, rng);
            if next == self.cfg.eos {
                break;
            }
            out.push(next);
            scores = s.step(&[next]);
        }
        Ok(out)
    }

    /// The words of `text` with their times from the start of the piece. Without times that fit (more labels than frames), every
    /// word comes back without one.
    fn place(&self, a: &text::Aligner, text: &str, no_space: bool, enc: &encoder::Encoded, mel: &[f32], frames: usize) -> Result<Vec<Placed>, String> {
        let mut words = Vec::new();
        let mut at = 0;
        for w in self.words.split(text, no_space)? {
            // tokens lose the space before them: looked up in the text (Latin words inside a Japanese sentence)
            let found = text[at..].find(&w).map(|i| (text[at..at + i].ends_with(' '), at + i + w.len()));
            let space = !no_space || found.is_some_and(|f| f.0);
            at = found.map_or(at, |f| f.1);
            let labels = a.labels(&w)?;
            words.push(text::Word { text: w, space, labels });
        }
        let labels: Vec<u32> = words.iter().flat_map(|w| w.labels.iter().copied()).collect();
        let untimed = |words: Vec<text::Word>| words.into_iter().map(|w| Placed { text: w.text, space: w.space, time: None }).collect::<Vec<Placed>>();
        let need = labels.len() + align::repeats(&labels);
        // for fast speech each frame of the head counts as two
        let split = if enc.n >= need { 1 } else { 2 };
        if labels.is_empty() || enc.n * split < need {
            return Ok(untimed(words));
        }
        let scores = self.heads.labels(&enc.taps[0], enc.n);
        let Some(spans) = align::force_align(&scores, self.cfg.align.vocab, &labels, a.blank, split) else { return Ok(untimed(words)) };
        let step = self.cfg.enc.factor / split;
        let mut at = 0;
        let mut anchors = Vec::new();
        for w in words.iter().filter(|w| !w.labels.is_empty()) {
            anchors.push((spans[at].0 * step, spans[at + w.labels.len() - 1].1 * step));
            at += w.labels.len();
        }
        let limits = self.heads.limits(&enc.taps[1], enc.n, mel, frames);
        // the last word may end after the last frame: its scores count once more
        let column = |c: usize| (0..=frames).map(|t| align::log_sigmoid(limits[t.min(frames - 1) * 2 + c])).collect::<Vec<f64>>();
        let placed = align::place(&column(0), &column(1), &anchors, LIMIT_WINDOW, LIMIT_PENALTY, LIMIT_MIN)
            .unwrap_or_else(|| anchors.iter().map(|(s, e)| (*s, (*e).min(frames))).collect());
        let mut placed = placed.into_iter();
        Ok(words
            .into_iter()
            .map(|w| {
                let t = if w.labels.is_empty() { None } else { placed.next() };
                Placed { text: w.text, space: w.space, time: t.map(|(s, e)| (s as f64 * FRAME_S, e as f64 * FRAME_S)) }
            })
            .collect())
    }

    /// Transcribes a clip of 16 kHz mono samples. A long clip is cut at quiet points; `cancel` is looked at between blocks and
    /// tokens.
    pub fn transcribe(&self, samples: &[f32], opt: &Options, cancel: &dyn Fn() -> bool) -> Result<Transcript, String> {
        if let Some(l) = opt.language.as_deref().filter(|l| !is_language(l)) {
            return Err(language_error(l));
        }
        if samples.len() > MAX_SAMPLES {
            let min = (crate::audio::MAX_SECONDS / 60).to_string();
            return Err(coded("err_audio_long", &[&min], format!("The audio is too long (limit of {min} minutes).")));
        }
        if samples.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
            return Err("the audio has invalid sample values".into());
        }
        if opt.times && self.aligner.is_none() {
            return Err(coded("err_cohere_align", &[ALIGN_FILE], format!("Cohere Transcribe needs the file {ALIGN_FILE} for times. Download the model again in Settings.")));
        }
        let taps: Vec<usize> = if opt.times { vec![self.cfg.align.ctc_layer, self.cfg.align.limit_layer] } else { Vec::new() };
        let mut rng = Mt19937::new(0);
        let mut pieces: Vec<(f64, f64, String, Vec<Placed>)> = Vec::new();
        let mut start_s = 0.0;
        for (from, to) in mel::split(samples) {
            let (mel, frames) = self.front.features(&samples[from..to]);
            if frames < 2 {
                continue;
            }
            let end_s = start_s + frames as f64 * FRAME_S;
            let enc = self.enc.encode(&mel, frames, &taps, cancel)?;
            let text = self.words.text(&self.write(&enc, opt, &mut rng, cancel)?)?;
            if !text.is_empty() {
                let words = match &self.aligner {
                    Some(a) if opt.times => self.place(a, &text, text::no_space(opt.language.as_deref(), &text), &enc, &mel, frames)?,
                    _ => Vec::new(),
                };
                pieces.push((start_s, end_s, text, words));
            }
            // as the reference counts it: whole frames, not samples
            start_s = if plant(10) { 0.0 } else { end_s };
        }
        let all: String = pieces.iter().map(|p| p.2.as_str()).collect();
        let sep = if text::no_space(opt.language.as_deref(), &all) && !plant(16) { "" } else { " " };
        let text = pieces.iter().map(|p| p.2.as_str()).collect::<Vec<_>>().join(sep);
        let segments = pieces.into_iter().flat_map(|(a, z, t, w)| segments(a, z, t, w)).collect();
        Ok(Transcript { text, language: opt.language.clone(), segments })
    }
}

/// The next token: the most likely one or, above temperature 0, a draw.
pub(super) fn pick(scores: &mut [f32], temperature: f32, rng: &mut Mt19937) -> u32 {
    if temperature <= 0.0 {
        let mut best = 0;
        for (i, v) in scores.iter().enumerate() {
            if *v > scores[best] {
                best = i;
            }
        }
        return best as u32;
    }
    scores.iter_mut().for_each(|v| *v /= temperature);
    super::vmath::softmax(scores);
    Discrete::new(scores).draw(rng) as u32
}

/// One piece as segments. Without word times it is one segment over the whole piece.
fn segments(from: f64, to: f64, text: String, words: Vec<Placed>) -> Vec<Segment> {
    let segment = |a: f64, z: f64, text: String| Segment { start_s: a as f32, end_s: z as f32, text, tokens: Vec::new(), words: Vec::new() };
    if words.iter().all(|w| w.time.is_none()) {
        return vec![segment(from, to, text)];
    }
    let mut out: Vec<Segment> = Vec::new();
    let mut open = false;
    for w in words {
        let time = w.time.map(|(a, z)| (from + a, from + z));
        // a word without times (a dash, a lone sign) stays in the text next to the word before it
        let join = match (out.last(), time) {
            (None, _) => false,
            (Some(_), None) => true,
            (Some(last), Some((a, _))) => open && a - f64::from(last.end_s) < PAUSE_S && last.text.chars().count() < SEGMENT_CHARS,
        };
        open = !ends_sentence(&w.text);
        if !join {
            let (a, z) = time.unwrap_or((from, from));
            out.push(segment(a, z, String::new()));
        }
        let Some(last) = out.last_mut() else { continue };
        if time.is_some() || !plant(22) {
            if join && w.space {
                last.text.push(' ');
            }
            last.text.push_str(&w.text);
        }
        if let Some((a, z)) = time {
            last.end_s = z as f32;
            last.words.push(TimedWord { start_s: a as f32, end_s: z as f32, text: w.text });
        }
    }
    out
}

fn ends_sentence(word: &str) -> bool {
    word.trim_end_matches(['"', '\'', ')', ']', '\u{201d}', '\u{2019}', '\u{bb}', '\u{300d}']).ends_with(['.', '!', '?', '\u{2026}', '\u{3002}', '\u{ff01}', '\u{ff1f}', '\u{61f}'])
}
