//! TinyASR in the own engine: the speech recogniser of `TelegramMessenger/TinyASR` (Apache 2.0), a small transducer with a
//! Zipformer2 encoder. First slice: the pack `en-es-it-pt` (English, Spanish, Italian, Portuguese). EXPERIMENTAL.
//!
//! The file is the pack as published, `models/en-es-it-pt.tzf.gz` (`tzf.rs`). The reference is the library `dkaraush/tinyasr`
//! (Apache 2.0, commit c2e03f26442ab2e4b9e14c3919a85eede2f86d84) and the exporter of the model repository; each file here says
//! what it follows. The code is ours; nothing of the library is linked or copied as a file.
//!
//! One piece of audio goes through: the filterbank (`fbank.rs`), the convolutional front and the six stacks of the encoder
//! (`encoder.rs`), then a search over the frames of the encoder with the decoder and the joiner (`search.rs`), and the tokens
//! become words (`text.rs`). The language is given, never detected: the model adds a vector of the language to every frame and
//! writes only the tokens of that language.
//!
//! A recording is first cut where it is silent for 3 seconds or more (the detector without a model of `crate::vad`), and what is
//! longer than 20 seconds is cut again at its quietest point; each piece is transcribed by itself. The library cuts with the
//! Silero network and with an end-of-turn head of the model, so its pieces are not ours and the text can differ at the cuts.
//!
//! What this slice does not do: streaming, the end-of-turn head, the times of single words, biasing towards given words, the
//! language detector (tinylid), the paragraph model (tinypar), and the packs with a Zapformer encoder, a duration head (TDT) or
//! an LSTM in the decoder (refused by name when loaded). Every weight is expanded to f32 when the file is loaded (about 250 MB
//! of memory for this pack) and every product is plain Rust: correct first, not yet fast.

use std::path::Path;

use crate::errcode::coded;

use super::whisper::{decode::Segment, Transcript, MAX_SAMPLES};

mod encoder;
mod fbank;
mod search;
mod text;
mod tzf;

#[cfg(test)]
mod reference;
#[cfg(test)]
mod tests;

/// Our name of the model file in the folder of the pack.
pub const FILE: &str = "model.tzf.gz";
/// The languages of the pack `en-es-it-pt`, in the order of the file. A loaded model answers for its own list.
pub const LANGUAGES: [&str; 4] = ["en", "es", "it", "pt"];
/// The widest beam a request may ask for.
pub const MAX_BEAM: usize = 16;

const RATE: usize = fbank::RATE;
/// The longest piece transcribed at once (the library's own limit).
const MAX_PIECE: usize = 20 * RATE;
/// Silence added after every piece: the model writes the last word only after hearing some (0.8 s, as the library adds).
const TAIL: usize = 12_800;
/// A silence of this length after a piece ends its sentence (the library's 75 frames).
const LONG_PAUSE: usize = 3 * RATE;

/// Planted defects (`BURITI_PLANT_A74_TASR=<n>`, test builds only, read once per process). File: 1 the two halves of a byte are read
/// in the wrong order, 2 a 4-bit code is taken as code + 7, 3 every group of a row uses the row's first scale, 4 the padding of
/// the rows is not skipped, 5 bytes after the vocabulary are accepted. Front end: 6 no pre-emphasis, 7 a Hann window, 8 zeros
/// outside the clip instead of its mirror image, 9 the filters go up to 8000 Hz. Encoder: 10 SwooshL and SwooshR swapped,
/// 11 BiasNorm removes the bias from its output, 12 the bypass mixes the wrong way round, 13 the relative position has the wrong
/// sign, 14 the nonlinear attention uses the last head, 15 the two edge tables of the convolution are swapped, 16 the causal
/// convolution reads the frames after, 17 the downsampling does not repeat the last frame, 18 the upsampling is shifted by a
/// frame, 19 the output loses the channels of the wider stacks, 28 the projection of the front reads (band, channel), 29 the
/// vector of the language is not added. Search: 20 the decoder reads its tokens in the wrong order, 21 greedy writes one token a
/// frame, 22 every language may write every token, 23 equal hypotheses are not merged, 24 the beam keeps the first candidates,
/// not the best. Text: 25 a piece never starts a word, 26 no capital and no full stop. Pieces: 27 a long piece is not cut,
/// 30 no silence is added after a piece.
#[inline]
pub(crate) fn plant(_n: u32) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A74_TASR").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == _n
    }
    #[cfg(not(test))]
    {
        false
    }
}

pub(crate) fn cancelled() -> String {
    super::whisper::cancelled()
}

/// What the caller asks of one transcription.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// a language of the pack: needed, the model does not detect it
    pub language: Option<String>,
    /// width of the beam search; 0 = the default (4), 1 = greedy
    pub beam: usize,
}

/// A loaded pack.
pub struct TinyAsr {
    fbank: fbank::Fbank,
    enc: encoder::Encoder,
    dec: search::Decoder,
    joiner: search::Joiner,
    pieces: Vec<String>,
    langs: Vec<text::Lang>,
}

/// Is `code` a language of the pack this slice offers?
pub fn is_language(code: &str) -> bool {
    place_of(&LANGUAGES, code).is_some()
}

pub fn language_needed() -> String {
    let known = LANGUAGES.join(", ");
    coded("err_tasr_language_needed", &[&known], format!("TinyASR needs the language of the audio, which it does not detect: choose it in Settings, or send `language` with the request. It works with: {known}."))
}

pub fn language_error(code: &str, known: &[&str]) -> String {
    let known = known.join(", ");
    coded("err_tasr_language", &[code, &known], format!("This TinyASR pack does not know the language \"{code}\". It works with: {known}."))
}

/// The place of `code` among `codes`: the same code (any case, `-` or `_`), or the first whose first part is `code` ("pt" finds
/// "pt-BR").
fn place_of(codes: &[&str], code: &str) -> Option<usize> {
    let code = code.trim();
    let same = |a: &str, b: &str| a.len() == b.len() && a.bytes().zip(b.bytes()).all(|(a, b)| a.eq_ignore_ascii_case(&b) || (matches!(a, b'-' | b'_') && matches!(b, b'-' | b'_')));
    if code.is_empty() {
        return None;
    }
    codes.iter().position(|c| same(c, code)).or_else(|| codes.iter().position(|c| c.split(['-', '_']).next().is_some_and(|first| same(first, code))))
}

/// A stretch of the clip that is transcribed at once (samples).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Piece {
    from: usize,
    to: usize,
    /// a long silence (or the end of the clip after one) follows: the sentence is over
    closed: bool,
}

/// The middle of the quietest stretch of `win` samples of `x` (the first one among equals).
fn quietest(x: &[f32], win: usize) -> usize {
    let win = win.clamp(1, x.len().max(1));
    if x.len() <= win {
        return x.len() / 2;
    }
    let level = |i: usize| f64::from(x[i].abs());
    let mut sum: f64 = (0..win).map(level).sum();
    let (mut best, mut at) = (sum, 0);
    for i in 1..=x.len() - win {
        sum += level(i + win - 1) - level(i - 1);
        if sum < best {
            (best, at) = (sum, i);
        }
    }
    at + win / 2
}

/// `n` samples in stretches of at most `max`: each cut is at the quietest point of the last quarter of the stretch.
fn split(x: &[f32], max: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0;
    while x.len() - at > max && !plant(27) {
        let (lo, hi) = (at + max - max / 4, at + max);
        let to = (lo + quietest(&x[lo..hi], RATE / 5)).clamp(at + 1, hi);
        out.push((at, to));
        at = to;
    }
    out.push((at, x.len()));
    out
}

/// A piece as the model hears it: with the silence it needs after the last word.
fn with_tail(piece: &[f32]) -> Vec<f32> {
    let mut audio = piece.to_vec();
    if !plant(30) {
        audio.resize(audio.len() + TAIL, 0.0);
    }
    audio
}

/// The pieces of a clip: what is not silence for 3 seconds or more, each cut again when longer than `MAX_PIECE`.
fn pieces_of(samples: &[f32], cancel: &dyn Fn() -> bool) -> Result<Vec<Piece>, String> {
    let n = samples.len();
    let scores = crate::vad::energy::scores(samples, cancel).ok_or_else(cancelled)?;
    let found = crate::vad::pieces_of(&scores, n, &crate::vad::ENERGY_PARAMS);
    let mut out = Vec::new();
    for (i, p) in found.iter().enumerate() {
        let closed = i + 1 < found.len() || n - p.speech_end >= LONG_PAUSE;
        let cuts = split(&samples[p.start..p.end], MAX_PIECE);
        let last = cuts.len() - 1;
        for (j, (a, b)) in cuts.into_iter().enumerate() {
            out.push(Piece { from: p.start + a, to: p.start + b, closed: closed && j == last });
        }
    }
    Ok(out)
}

impl TinyAsr {
    /// Opens the folder that holds `FILE`.
    pub fn load(dir: &Path) -> Result<TinyAsr, String> {
        Self::from_file(&dir.join(FILE))
    }

    /// Opens a `.tzf.gz` (or `.tzf`) file.
    pub fn from_file(path: &Path) -> Result<TinyAsr, String> {
        Self::from_bytes(&tzf::read_file(path)?)
    }

    /// The model from the bytes of a `.tzf` file. Every shape is checked here against the settings and the other tensors.
    pub(crate) fn from_bytes(b: &[u8]) -> Result<TinyAsr, String> {
        let mut f = tzf::Tzf::parse(b)?;
        if f.text.get("arch").map(String::as_str) == Some("zapformer") || f.cfg.get("arch") == Some(&1) {
            return Err("this pack has a Zapformer encoder, which this version does not run".to_string());
        }
        let n = f.setting("n_langs", 1, 256)?;
        let langs = text::langs(&f, n)?;
        let enc = encoder::Encoder::load(&mut f, n)?;
        let dec = search::Decoder::load(&mut f)?;
        let pieces = std::mem::take(&mut f.pieces);
        let own: Vec<String> = langs.iter().map(|l| l.own.clone()).collect();
        let joiner = search::Joiner::load(&mut f, enc.dim, &dec, n, &own, &pieces)?;
        Ok(TinyAsr { fbank: fbank::Fbank::new(), enc, dec, joiner, pieces, langs })
    }

    /// The languages of the loaded pack, in its order.
    pub fn languages(&self) -> Vec<&str> {
        self.langs.iter().map(|l| l.code.as_str()).collect()
    }

    /// The output of the encoder for one piece of audio (rows of `enc.dim` values at 25 a second, and their number); `None` when
    /// the piece is too short to give any. `mark` is told the name of every phase before it starts.
    fn encode(&self, audio: &[f32], lang: usize, mark: &mut dyn FnMut(&str), cancel: &dyn Fn() -> bool) -> Result<Option<(Vec<f32>, usize)>, String> {
        mark("front end");
        let t = fbank::frames_of(audio.len());
        if t < encoder::MIN_FRAMES {
            return Ok(None);
        }
        let feats = self.fbank.features(audio);
        self.enc.run(&feats, t, lang, mark, cancel).map(Some)
    }

    /// The tokens of an encoder output: beam search of width `beam`, or greedy for 1.
    fn search(&self, enc: &[f32], frames: usize, lang: usize, beam: usize, cancel: &dyn Fn() -> bool) -> Result<Vec<search::Token>, String> {
        let mut sc = search::ModelScorer::new(&self.dec, &self.joiner, enc, frames, lang);
        if beam > 1 {
            search::beam(&mut sc, frames, beam, cancel)
        } else {
            search::greedy(&mut sc, frames, search::MAX_SYMBOLS, cancel)
        }
    }

    /// The tokens of one piece of audio, exactly as given (nothing added, nothing cut).
    fn tokens(&self, audio: &[f32], lang: usize, beam: usize, cancel: &dyn Fn() -> bool) -> Result<Vec<search::Token>, String> {
        match self.encode(audio, lang, &mut |_: &str| {}, cancel)? {
            Some((enc, frames)) => self.search(&enc, frames, lang, beam, cancel),
            None => Ok(Vec::new()),
        }
    }

    /// Transcribes a clip of 16 kHz mono samples. `cancel` is looked at between the phases of the encoder and the frames of the
    /// search.
    pub fn transcribe(&self, samples: &[f32], opt: &Options, cancel: &dyn Fn() -> bool) -> Result<Transcript, String> {
        let code = opt.language.as_deref().map(str::trim).filter(|l| !l.is_empty() && *l != "auto").ok_or_else(language_needed)?;
        let known = self.languages();
        let lang = place_of(&known, code).ok_or_else(|| language_error(code, &known))?;
        if samples.len() > MAX_SAMPLES {
            let min = (crate::audio::MAX_SECONDS / 60).to_string();
            return Err(coded("err_audio_long", &[&min], format!("The audio is too long (limit of {min} minutes).")));
        }
        if samples.iter().any(|v| !v.is_finite() || v.abs() > 1e6) {
            return Err("the audio has invalid sample values".into());
        }
        let language = Some(self.langs[lang].code.clone());
        let beam = if opt.beam == 0 { search::DEFAULT_BEAM } else { opt.beam.min(MAX_BEAM) };
        let mut segments = Vec::new();
        let mut sentence_start = true;
        for p in pieces_of(samples, cancel)? {
            let toks = self.tokens(&with_tail(&samples[p.from..p.to]), lang, beam, cancel)?;
            let (text, ended) = text::piece_text(&self.pieces, &toks, &self.langs[lang], sentence_start, p.closed);
            if text.is_empty() {
                continue;
            }
            sentence_start = ended;
            segments.push(Segment { start_s: p.from as f32 / RATE as f32, end_s: p.to as f32 / RATE as f32, text, ..Default::default() });
        }
        let text = segments.iter().map(|s| s.text.as_str()).collect::<Vec<_>>().join(" ");
        Ok(Transcript { text, language, segments })
    }
}
