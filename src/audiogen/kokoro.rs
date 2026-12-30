//! Kokoro-82M v1.0 (hexgrad, Apache 2.0): the parent of Canora, in the languages Buriti has a text front end for (a71).
//!
//! The graph is the `onnx/model_fp16.onnx` of `onnx-community/Kokoro-82M-v1.0-ONNX-timestamped` (the file and its revision are pinned in
//! `audiogen_catalog_kokoro.rs`). It takes the same three inputs as Canora and gives `waveform` and `durations`. Read node by node on 2026-12-28
//! against the reference (`kokoro/istftnet.py`, revision dfb907a02bba8152ca444717ca5d78747ccb4bec), it differs from it in two places, and both are put
//! right here:
//!
//! 1. **The overlap-add of the last step is not normalised.** The reference calls `torch.istft` (`TorchSTFT.inverse`), which divides by the sum of the
//!    squared windows. The export carries that sum as a constant of ONE frame (20 samples), so only the first samples are divided, by the wrong
//!    values: all the speech comes out 1.5 times too loud (it clips) and starts with a click. `fix_overlap` undoes the wrong division and does the
//!    right one.
//! 2. **The noise of the source is missing.** The reference adds noise to the sine source: `uv * 0.003 + (1 - uv) * 0.1 / 3` times a normal number
//!    (`SineGen.forward`, `noise_amp`); it is what the voiceless consonants are made of. The export has no random operator at all. `add_source_noise`
//!    adds the five nodes to the graph in memory; the file is not touched. (The random starting phase of the harmonics, the other random number of
//!    the reference, changes only the first sample of a signal that is read every 300 samples, from the 149th: it has no effect there either.)
//!
//! NOT PROVEN: nothing here has run on the real file. The two corrections come from reading the graph and the constants, and a check of the constants
//! in f64. `a71_kokoro_real_file_speaks` runs it.
//!
//! The voices are 510 x 256 float32 values (`voices/<id>.bin`), row `phonemes - 1` (`pack[len(ps) - 1]` in `kokoro/pipeline.py`), as in Canora. The
//! first letter of a voice id is the language and the second is `f` or `m`.
//!
//! **Mandarin (a72) is another model of the same maker, Kokoro-82M v1.1-zh** (`onnx-community/Kokoro-82M-v1.1-zh-ONNX`): same inputs and architecture, other
//! symbols (`tts/g2p/zh.rs`), read from the full-precision file (`GRAPH_ZH`). Its graph was read the same way: it already has the noise and no window constant, so neither correction applies; it calls the
//! second output `duration` and gives whole frames; and its inverse transform is the maker's `CustomSTFT`, which does not divide by the sum of the
//! windows. By arithmetic the speech should come out at about three quarters of the reference's level: NOT corrected and not measured.
//! The maker slows long texts down in the published samples (`samples/make_zh.py`, "rushing caused by lack of training data beyond ~100 tokens"):
//! `zh_pace` does the same.
//!
//! Not offered: the eight Mandarin voices of v1.0 (the maker grades all of them D), and British English (the dictionary is the American one).
//!
//! Planted defects (tests only, `BURITI_PLANT_A71_KOKORO=<n>`): 1 to 3 in `tts/g2p/ja_kokoro.rs`, 4 to 10 here.

use std::path::Path;
use std::sync::atomic::AtomicBool;

use super::engine::{capitalize, AudioModel, RunOut, Runner};
use super::front::FrontEnd;
use super::types::VoiceInfo;
use super::vocab::Vocab;
use super::voices::{Voice, VoiceSet};
use crate::onnx::proto::{AttrProto, AttrVal, GraphProto, NodeProto};
use crate::onnx::types::{Tensor, TensorData};
use crate::onnx::Session;

/// True when the planted defect `n` is on (read once per process). Outside the tests it is always false and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A71_KOKORO").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

pub(crate) const GRAPH: &str = "model_fp16.onnx";
/// The graph of the Mandarin model, in FULL precision (`onnx/model.onnx`, 339 MB). Its half-precision export is hoarse in every voice even when computed
/// in float32, as the v1.0 one is: heard by the owner on 2026-12-29 next to the maker's own sample, and measured (harmonics-to-noise of zf_001 on one
/// sentence: 6.4 dB with `model_fp16.onnx`, 14.4 dB with `model.onnx`; the maker's sample 12.3 dB). Why the constants of that export do not survive the
/// rounding was not looked for.
pub(crate) const GRAPH_ZH: &str = "model.onnx";

/// The file of the graph for a language.
pub(crate) fn graph_name(code: &str) -> &'static str {
    if code == "zh" && !crate::tts::g2p::plant_kzh(19) {
        GRAPH_ZH // planted: the hoarse half-precision graph is read
    } else {
        GRAPH
    }
}

/// The voices offered for each language, the default first (the order of the maker's grades). The eight American voices the maker grades D or
/// lower are left out.
pub(crate) const VOICES: &[(&str, &[&str])] = &[
    ("pt", &["pf_dora", "pm_alex", "pm_santa"]),
    ("en", &["af_heart", "af_bella", "af_nicole", "af_aoede", "af_kore", "af_sarah", "af_alloy", "af_nova", "af_sky", "am_fenrir", "am_michael", "am_puck"]),
    ("es", &["ef_dora", "em_alex", "em_santa"]),
    ("fr", &["ff_siwis"]),
    ("hi", &["hf_alpha", "hf_beta", "hm_omega", "hm_psi"]),
    ("it", &["if_sara", "im_nicola"]),
    ("ja", &["jf_alpha", "jf_gongitsune", "jf_tebukuro", "jf_nezumi", "jm_kumo"]),
    // v1.1-zh: 100 numbered voices, no grades; zf_001 and zm_010 are the ones of the maker's own samples
    ("zh", &["zf_001", "zf_002", "zf_003", "zm_010", "zm_009", "zm_011"]),
];

/// The voices of a language that are in the folder.
fn voices_in(dir: &Path, code: &str) -> Vec<&'static str> {
    VOICES.iter().filter(|(c, _)| *c == code).flat_map(|(_, v)| v.iter().copied()).filter(|v| dir.join(format!("{v}.bin")).is_file()).collect()
}

/// A Kokoro folder: the graph and at least one of the voices above.
pub(crate) fn is_folder(dir: &Path) -> bool {
    VOICES.iter().any(|(c, _)| dir.join(graph_name(c)).is_file() && !voices_in(dir, c).is_empty())
}

/// Label and gender from the id (`pf_dora` is Dora, female).
pub(crate) fn info_of(id: &str) -> VoiceInfo {
    let name = id.split_once('_').map_or(id, |(_, n)| n);
    let gender = match id.as_bytes().get(1) {
        Some(b'f') => "female",
        Some(b'm') => "male",
        _ => "",
    };
    VoiceInfo { id: id.to_string(), label: capitalize(name), gender: gender.to_string() }
}

/// Japanese with the symbols of Kokoro (`tts/g2p/ja_kokoro.rs`); the other languages use the front ends of the Kitten voices, which write the same
/// symbols Kokoro was trained on.
struct JaKokoro;

impl FrontEnd for JaKokoro {
    fn langs(&self) -> &'static [&'static str] {
        &["ja", "ja-JP"]
    }
    fn phonemes(&self, sentence: &str, _lang: &str) -> Result<String, String> {
        Ok(crate::tts::g2p::to_model_symbols_ja_kokoro(&crate::tts::g2p::g2p_text_ja(sentence)?))
    }
}

/// Mandarin (`tts/g2p/zh.rs`), with the dictionaries of the folder.
struct ZhKokoro(crate::tts::g2p::ZhFront);

impl FrontEnd for ZhKokoro {
    fn langs(&self) -> &'static [&'static str] {
        &["zh", "zh-CN"]
    }
    fn phonemes(&self, sentence: &str, _lang: &str) -> Result<String, String> {
        self.0.phonemes(sentence)
    }
    /// The model was trained on short sentences: past about 183 symbols the maker's pace has nothing left to give.
    fn max_phonemes(&self) -> usize {
        180
    }
}

/// `speed_callable` of `samples/make_zh.py` (hexgrad/Kokoro-82M-v1.1-zh), without its last factor of 1.1, which is a taste of the sample.
pub(crate) fn zh_pace(symbols: usize) -> f32 {
    if crate::tts::g2p::plant_kzh(14) {
        return 1.0; // planted: a long sentence is not slowed down
    }
    match symbols {
        0..=83 => 1.0,
        84..=182 => 1.0 - (symbols - 83) as f32 / 500.0,
        _ => 0.8,
    }
}

fn front(code: &str, dir: &Path) -> Result<Box<dyn FrontEnd>, String> {
    if code == "ja" && !plant(4) {
        // planted: the Japanese of the Kitten voices, with symbols Kokoro does not know
        return Ok(Box::new(JaKokoro));
    }
    if code == "zh" {
        return Ok(Box::new(ZhKokoro(crate::tts::g2p::ZhFront::load(dir)?)));
    }
    super::front_langs::front_for(code, dir)
}

/// Loads the model for one language (`pt-BR`, `en` ...); an empty `lang` takes the first language the folder has a voice for.
pub(crate) fn load(dir: &Path, lang: &str) -> Result<AudioModel, String> {
    let mut code = lang.split(['-', '_']).next().unwrap_or("").trim().to_ascii_lowercase();
    if code.is_empty() {
        code = VOICES.iter().find(|(c, _)| !voices_in(dir, c).is_empty()).map(|(c, _)| c.to_string()).ok_or("this folder has no Kokoro voice")?;
    }
    let ids = voices_in(dir, &code);
    if ids.is_empty() {
        return Err(crate::errcode::coded("err_tts_lang_unsupported", &[lang], format!("this folder has no Kokoro voice for the language '{lang}'")));
    }
    let front = front(&code, dir)?;
    let mut list = Vec::with_capacity(ids.len());
    for id in &ids {
        let p = dir.join(format!("{id}.bin"));
        let meta = std::fs::metadata(&p).map_err(|e| format!("cannot open the voice {id}: {e}"))?;
        if meta.len() > (4 << 20) {
            return Err(format!("the voice {id} is larger than 4 MiB"));
        }
        let bytes = std::fs::read(&p).map_err(|e| format!("cannot read the voice {id}: {e}"))?;
        list.push(Voice::from_raw_f32_le(id, &bytes)?);
    }
    let cfg = std::fs::read_to_string(dir.join("config.json")).map_err(|e| format!("cannot read config.json: {e}"))?;
    let vocab = Vocab::from_config_json(&cfg)?;
    let runner = KokoroRunner::load(&dir.join(graph_name(&code)), code == "zh")?;
    let infos = ids.iter().map(|id| info_of(id)).collect();
    Ok(AudioModel::from_parts("Kokoro 82M".to_string(), Box::new(runner), vocab, VoiceSet::from_voices(list), infos, front, 24000).with_kokoro_rules())
}

// ------------------------------------------------------------------------------------------------ the graph

/// The sine source after its voiced mask, and the mask (1 = voiced), as the export names them.
const SINES: &str = "/decoder/decoder/generator/m_source/l_sin_gen/Mul_6_output_0";
const VOICED: &str = "/decoder/decoder/generator/m_source/l_sin_gen/Cast_output_0";
/// The sum of the squared windows of ONE frame that the export carries.
const WINDOW_SUM: &str = "decoder.decoder.generator.stft.istft.stft.window_sum";

/// `SineGen`: `noise_std` 0.003 for the voiced samples and `sine_amp / 3` (0.1 / 3) for the others.
const NOISE_VOICED: f32 = 0.003;
const NOISE_UNVOICED: f32 = 0.1 / 3.0;

fn node(op: &str, inputs: &[&str], output: &str, attrs: Vec<AttrProto>) -> NodeProto {
    NodeProto {
        op: op.to_string(),
        domain: String::new(),
        name: output.to_string(),
        inputs: inputs.iter().map(|s| s.to_string()).collect(),
        outputs: vec![output.to_string()],
        attrs,
    }
}

/// Puts the noise of the reference back between the sine source and what reads it. A graph that already has a random operator, or that does not
/// have the two values by these names (another export), stays as it is.
pub(crate) fn add_source_noise(g: &mut GraphProto) -> Result<(), String> {
    let random = g.nodes.iter().any(|n| n.op.starts_with("Random"));
    let has = |v: &str| g.nodes.iter().any(|n| n.outputs.iter().any(|o| o == v));
    if random || !has(SINES) || !has(VOICED) || plant(5) {
        // planted: the noise is left out, as in the export
        return Ok(());
    }
    // everything that read the sines reads the sum instead
    const SUM: &str = "buriti/source";
    for n in g.nodes.iter_mut() {
        for i in n.inputs.iter_mut().filter(|i| i.as_str() == SINES) {
            *i = SUM.to_string();
        }
    }
    let scalar = |v: f32| Tensor { shape: vec![1], data: TensorData::F32(vec![v]) };
    // amplitude = unvoiced + uv * (voiced - unvoiced)
    let slope = if plant(6) { 0.0 } else { NOISE_VOICED - NOISE_UNVOICED }; // planted: the vowels get the noise of the consonants
    g.initializers.push(("buriti/noise_slope".to_string(), scalar(slope)));
    g.initializers.push(("buriti/noise_base".to_string(), scalar(NOISE_UNVOICED)));
    g.nodes.push(node("RandomNormalLike", &[SINES], "buriti/noise_unit", vec![AttrProto { name: "dtype".to_string(), val: AttrVal::Int(1) }]));
    g.nodes.push(node("Mul", &[VOICED, "buriti/noise_slope"], "buriti/noise_step", Vec::new()));
    g.nodes.push(node("Add", &["buriti/noise_step", "buriti/noise_base"], "buriti/noise_amp", Vec::new()));
    g.nodes.push(node("Mul", &["buriti/noise_amp", "buriti/noise_unit"], "buriti/noise", Vec::new()));
    g.nodes.push(node("Add", &[SINES, "buriti/noise"], SUM, Vec::new()));
    Ok(())
}

const N_FFT: usize = 20;
const HOP: usize = 5;
/// The export divides only where its constant is above this (the smallest normal step of float32, as in the graph).
const TINY: f32 = 1.2e-7;

/// Corrects the overlap-add of the export. `one_frame` is its constant. A sample `i` of the audio is at `p = i + 10` of the untrimmed signal
/// (`center=True` cuts half a frame at each side); frame `f` starts at `5 f`, and `len = 5 (frames - 1)`.
pub(crate) fn fix_overlap(wave: &mut [f32], one_frame: &[f32]) {
    if one_frame.len() != N_FFT || wave.len() % HOP != 0 || wave.is_empty() {
        return;
    }
    let frames = wave.len() / HOP + 1;
    // the squared periodic Hann window of the reference (`torch.hann_window(n_fft, periodic=True)`)
    let mut sq = [0f64; N_FFT];
    for (n, s) in sq.iter_mut().enumerate() {
        let w = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * n as f64 / N_FFT as f64).cos();
        *s = w * w;
    }
    for (i, v) in wave.iter_mut().enumerate() {
        let p = i + N_FFT / 2;
        if p < N_FFT && one_frame[p] > TINY && !plant(7) {
            // planted: the wrong division of the first samples stays (a click)
            *v *= one_frame[p];
        }
        // the frames that cover p: 5 f <= p < 5 f + 20
        let last = (p / HOP).min(frames - 1);
        let first = (p + 1).saturating_sub(N_FFT).div_ceil(HOP);
        let mut env: f64 = (first..=last).map(|f| sq[p - HOP * f]).sum();
        if plant(8) {
            env = 1.0; // planted: no normalisation, 1.5 times too loud
        } else if plant(9) {
            env = 1.5; // planted: the ends are treated like the middle
        }
        *v = (f64::from(*v) / env) as f32;
    }
}

/// The number of frames of a symbol: the graph's `Round` (to even) and `Clip(min = 1)` of the value it also gives out unrounded.
fn frames_of(d: f32) -> i64 {
    if !d.is_finite() {
        return -1; // refused by the engine
    }
    let r = if plant(10) { d.floor() } else { d.round_ties_even() }; // planted: cut, not rounded
    (r as i64).max(1)
}

struct KokoroRunner {
    session: Session,
    window_sum: Vec<f32>,
    /// The pace of the Mandarin model (`zh_pace`).
    paced: bool,
}

impl KokoroRunner {
    fn load(path: &Path, paced: bool) -> Result<KokoroRunner, String> {
        // computed in float32, like Canora: the running phase of the sine source does not fit in float16
        let session = Session::load_edited(path, &add_source_noise)?.compute_in_f32();
        for need in ["input_ids", "style", "speed"] {
            if !session.inputs().iter().any(|s| s.name == need) {
                return Err(format!("this graph has no input '{need}': it is not the Kokoro graph"));
            }
        }
        // v1.1-zh calls the second one `duration`
        for need in [&["waveform"][..], &["durations", "duration"]] {
            if !session.outputs().iter().any(|s| need.contains(&s.name.as_str())) {
                return Err(format!("this graph has no output '{}': it is not the Kokoro graph with durations", need[0]));
            }
        }
        // an export without this constant normalises by itself: then nothing is corrected
        let window_sum = match session.initializer(WINDOW_SUM) {
            Some(t) => match &t.data {
                TensorData::F16(v) => v.iter().map(|&h| crate::onnx::ops_nn::f16_bits_to_f32(h)).collect(),
                TensorData::F32(v) => v.clone(),
                _ => Vec::new(),
            },
            None => Vec::new(),
        };
        Ok(KokoroRunner { session, window_sum, paced })
    }
}

impl Runner for KokoroRunner {
    fn run(&self, ids: &[i64], style: &[f32], speed: f32, seed: u64, cancel: &AtomicBool) -> Result<RunOut, String> {
        let speed = if self.paced { speed * zh_pace(ids.len().saturating_sub(2)) } else { speed };
        let inputs = [
            ("input_ids", Tensor { shape: vec![1, ids.len()], data: TensorData::I64(ids.to_vec()) }),
            ("style", Tensor { shape: vec![1, style.len()], data: TensorData::F32(style.to_vec()) }),
            ("speed", Tensor { shape: vec![1], data: TensorData::F32(vec![speed]) }),
        ];
        let (mut wave, mut durations) = (None, None);
        for (name, t) in self.session.run(&inputs, seed, cancel)? {
            match (name.as_str(), t.data) {
                ("waveform", TensorData::F32(v)) => wave = Some(v),
                ("durations" | "duration", TensorData::F32(v)) => durations = Some(v.into_iter().map(frames_of).collect()),
                ("durations" | "duration", TensorData::I64(v)) => durations = Some(v),
                _ => {}
            }
        }
        let mut wave = wave.ok_or("the graph returned no float 'waveform' output")?;
        fix_overlap(&mut wave, &self.window_sum);
        Ok(RunOut { wave, durations: durations.ok_or("the graph returned no 'durations' output")? })
    }
}
