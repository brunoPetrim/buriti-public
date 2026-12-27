//! The steps that are not a chat request (A63-RECIPES-3 to 5): draw a picture, read aloud, transcribe, look at a picture, search photos, rank.
//! `Tool` is what the runner asks for and `run` answers with the engines that are already in the program, called directly (not through their
//! jobs: a recipe keeps its own files, so nothing lands in the galleries). The tests use a fake instead (`Generator::tool`).
//!
//! Each engine loads its model for the call and frees it right after. The model of the chat leaves the memory before a picture (the runner asks
//! for it) and before the others only when memory is short. Every blocking call gets the `stop` flag and is waited for.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use crate::{
    audiogen_catalog::{self, AudEntry},
    engine::{ChatMsg, ChatRequest, SamplingOpts},
    errcode::{coded, english},
    imagegen::catalog::{self as img_catalog, ImgEntry},
    server::{active, Shared},
};

/// Longest text one `speak` step reads aloud (about ten minutes of speech).
pub const MAX_SPEAK_CHARS: usize = 8_000;

#[derive(Clone, Debug, PartialEq)]
pub enum Tool {
    /// `out` is the PNG to write; with `webp` the same picture goes next to it as `.webp` too
    Image { prompt: String, model: String, out: PathBuf, webp: bool },
    Speak { text: String, language: String, voice: String, speed: f32, out: PathBuf },
    Transcribe { file: PathBuf, language: String },
    Describe { file: PathBuf, prompt: String, max_tokens: u32 },
    FindPhotos { query: String, limit: usize },
    Rank { query: String, items: Vec<String> },
}

#[derive(Clone, Debug, PartialEq)]
pub enum ToolOut {
    /// the file named in the call was written
    Written,
    Text(String),
    Files(Vec<PathBuf>),
    /// positions of the items, the best first
    Order(Vec<usize>),
}

/// An error of an engine as an error of the screen: one that is already coded passes, plain English text is wrapped.
fn failed(e: String) -> String {
    if crate::errcode::code_of(&e).is_some() {
        return e;
    }
    coded("err_recipe_tool_failed", &[&e], format!("This step failed: {e}"))
}

fn no_memory(needed_mb: u64, usable_mb: u64) -> String {
    let (n, a) = (crate::fit::fmt_mb(needed_mb as f64), crate::fit::fmt_mb(usable_mb as f64));
    coded("err_recipe_memory", &[&n, &a], format!("This step needs about {n} of memory and {a} can be used now. Close other programs and try again."))
}

async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    match tokio::task::spawn_blocking(f).await {
        Ok(r) => r.map_err(failed),
        Err(_) => Err(failed("internal failure".to_string())),
    }
}

fn write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    crate::fsafe::write_atomic_private(path, bytes).map_err(|e| coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}")))
}

// ------------------------------------------------------------------------------------------------ which model

/// The picture model of a step: the one that was asked for when it is installed, else the first installed one (`true` = it is not the one asked for).
pub fn image_model(models: &Path, wanted: &str) -> Option<(&'static ImgEntry, bool)> {
    let here = |e: &&'static ImgEntry| img_catalog::is_installed(models, e);
    if let Some(e) = img_catalog::find(wanted).filter(|e| here(e)) {
        return Some((e, false));
    }
    img_catalog::all().into_iter().find(|e| here(e)).map(|e| (e, !wanted.is_empty()))
}

/// The voice model for a language: one that has the voice asked for, else the first one that speaks the language (Supertonic before the others:
/// it speaks the most languages). `true` = the voice is not the one asked for.
pub fn voice_model(models: &Path, language: &str, voice: &str) -> Option<(&'static AudEntry, &'static str, bool)> {
    let lang = audiogen_catalog::canonical_lang(language).unwrap_or_else(|| language.to_string());
    let mut c: Vec<&'static AudEntry> =
        audiogen_catalog::all().into_iter().filter(|e| e.available && audiogen_catalog::is_installed(models, e) && audiogen_catalog::speaks(e, &lang)).collect();
    c.sort_by_key(|e| !e.id.starts_with("supertonic"));
    if !voice.is_empty() {
        if let Some((e, v)) = c.iter().find_map(|e| e.voices.iter().find(|v| v.id == voice).map(|v| (*e, v.id))) {
            return Some((e, v, false));
        }
    }
    let e = *c.first()?;
    e.voices.first().map(|v| (e, v.id, !voice.is_empty()))
}

// ------------------------------------------------------------------------------------------------ the engines

/// Takes the chat models out of the memory (both engines and the extra ones); the next chat request loads the one of the settings again.
pub async fn unload_chat(st: &Shared) {
    st.engines.llama.release().await;
    st.engines.native.release().await;
    crate::resident::unload_all(st).await;
}

/// Frees the chat model when `verdict` says the memory is short (and says so in `left`); the second verdict decides.
async fn make_room(st: &Shared, left: &AtomicBool, verdict: &(dyn Fn() -> serde_json::Value + Send + Sync)) -> Result<(), String> {
    if matches!(verdict()["verdict"].as_str(), Some("tight" | "no_fit")) {
        unload_chat(st).await;
        left.store(true, Ordering::SeqCst);
    }
    let v = verdict();
    if v["verdict"] == "no_fit" {
        return Err(no_memory(v["needed_mb"].as_u64().unwrap_or(0), v["available_mb"].as_u64().unwrap_or(0)));
    }
    Ok(())
}

/// Runs one tool. `left` becomes true when the chat model had to leave the memory for it. For `Describe` the caller holds the lease of the model.
pub async fn run(st: &Shared, call: Tool, stop: Arc<AtomicBool>, left: &AtomicBool) -> Result<ToolOut, String> {
    match call {
        Tool::Image { prompt, model, out, webp } => image(st, prompt, model, out, webp, stop, left).await,
        Tool::Speak { text, language, voice, speed, out } => speak(st, text, language, voice, speed, out, stop, left).await,
        Tool::Transcribe { file, language } => transcribe(st, file, language, stop).await,
        Tool::Describe { file, prompt, max_tokens } => describe(st, file, prompt, max_tokens, stop).await,
        Tool::FindPhotos { query, limit } => {
            let st2 = st.clone();
            blocking(move || crate::photos::find_files(&st2, &query, limit)).await.map(ToolOut::Files)
        }
        Tool::Rank { query, items } => rank(st, query, items, left).await,
    }
}

async fn image(st: &Shared, prompt: String, model: String, out: PathBuf, webp: bool, stop: Arc<AtomicBool>, left: &AtomicBool) -> Result<ToolOut, String> {
    // the same rule as the Create image screen: some descriptions are refused before anything is drawn
    if crate::imagegen::blocklist::is_blocked(&prompt) {
        return Err(coded("err_img_blocked", &[], "This text asks for a kind of picture that Buriti does not draw. Change the text and try again."));
    }
    let port = st.port;
    let (e, _) = image_model(&st.paths.models, &model).ok_or_else(no_image_model)?;
    let backend = crate::imagegen::backend_for(port).ok_or_else(|| failed("the picture engine is not available".to_string()))?;
    make_room(st, left, &move || crate::imagegen::api::fit_json(e, port)).await?;
    let dir = img_catalog::folder_of(&st.paths.models, e.id);
    let req = crate::imagegen::GenRequest {
        prompt,
        negative_prompt: None,
        width: e.default_size,
        height: e.default_size,
        steps: e.default_steps,
        seed: crate::imagegen::api::random_seed(),
        guidance: e.guidance,
        fast_decode: true,
    };
    blocking(move || {
        let r = backend.generate(&dir, &req, &stop, &|_| {})?;
        // the description is not written into the file
        write(&out, &crate::imagegen::png::encode(&r.rgb, r.width, r.height, None)?)?;
        if webp {
            let frame = crate::video_out::Frame { width: r.width, height: r.height, rgb: r.rgb };
            write(&out.with_extension("webp"), &still_webp(&frame)?)?;
        }
        Ok(ToolOut::Written)
    })
    .await
}

/// A still, lossless WebP: a RIFF file with one `VP8L` chunk (the bitstream comes from the encoder of the video export).
pub fn still_webp(f: &crate::video_out::Frame) -> Result<Vec<u8>, String> {
    let data = crate::video_out::webp::encode_vp8l(f)?;
    let odd = data.len() % 2;
    let mut out = Vec::with_capacity(data.len() + 21);
    out.extend_from_slice(b"RIFF");
    // "WEBP" + the chunk header + the data and its pad byte
    out.extend_from_slice(&((4 + 8 + data.len() + odd) as u32).to_le_bytes());
    out.extend_from_slice(b"WEBPVP8L");
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    if odd == 1 {
        out.push(0);
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
async fn speak(st: &Shared, text: String, language: String, voice: String, speed: f32, out: PathBuf, stop: Arc<AtomicBool>, left: &AtomicBool) -> Result<ToolOut, String> {
    let port = st.port;
    let (e, voice, _) = voice_model(&st.paths.models, &language, &voice).ok_or_else(|| no_voice(&language))?;
    let speaker = crate::audiogen_api::speaker_for(port).ok_or_else(|| failed("the voice engine is not available".to_string()))?;
    make_room(st, left, &move || crate::audiogen_api::fit_json(e, port)).await?;
    let dir = audiogen_catalog::folder_of(&st.paths.models, e.id);
    let lang = audiogen_catalog::canonical_lang(&language).unwrap_or(language);
    let voice = voice.to_string();
    blocking(move || {
        // the engine takes a limited text at a time: whole paragraphs and sentences together, the recordings one after the other
        let mut all: Option<crate::audiogen::types::Audio> = None;
        for piece in super::runner::chunk_text(&text, crate::audiogen_api::TEXT_MAX_CHARS) {
            if stop.load(Ordering::SeqCst) {
                return Err("cancelled".to_string());
            }
            let req = crate::audiogen::types::SpeakRequest { text: piece, voice: voice.clone(), speed, lang: lang.clone() };
            let a = speaker.speak(&dir, &req, &stop, &|_, _| {})?;
            match &mut all {
                Some(x) => x.samples.extend_from_slice(&a.samples),
                None => all = Some(a),
            }
        }
        let a = all.ok_or_else(|| "there is no text to read aloud".to_string())?;
        write(&out, &crate::audiogen_api::wav_of(&a, e.id))?;
        Ok(ToolOut::Written)
    })
    .await
}

pub fn no_image_model() -> String {
    coded("err_recipe_need_image", &[], "This recipe draws a picture, and no picture model is installed. Download one in Models, Image generation.")
}

pub fn no_voice(language: &str) -> String {
    coded("err_recipe_need_voice", &[language], format!("This recipe reads a text aloud, and no installed voice speaks this language ({language}). Download one in Models, Speech generation."))
}

async fn transcribe(st: &Shared, file: PathBuf, language: String, stop: Arc<AtomicBool>) -> Result<ToolOut, String> {
    let wav = blocking(move || {
        let bytes = std::fs::read(&file).map_err(|e| e.to_string())?;
        crate::wavconv::to_16k_mono(&bytes).map(|s| crate::transcribe::wav_of(&s))
    })
    .await?;
    let s = st.settings.read().await.clone();
    let job = crate::whisper::Job { wav, language: (!language.is_empty()).then_some(language), temperature: 0.0, timed: false, words: false, prompt: None, translate: false, beam_size: 0, vad: crate::transcribe::wants_vad(None, s.whisper_vad) };
    let f = st.whisper.transcribe(&s, job);
    tokio::pin!(f);
    // the transcription stops when its request is dropped
    loop {
        if stop.load(Ordering::SeqCst) {
            return Err("cancelled".to_string());
        }
        if let Ok(r) = tokio::time::timeout(std::time::Duration::from_millis(200), &mut f).await {
            return r.map(|t| ToolOut::Text(t.text)).map_err(failed);
        }
    }
}

pub fn no_vision(step: &str) -> String {
    coded("err_recipe_no_vision", &[step], format!("Step {step} looks at a picture, and neither the loaded model nor another installed one that fits can see pictures. Download one in Models (for example Qwen3-VL)."))
}

/// The loaded chat model looks at the picture (the runner made the model of the step the loaded one).
async fn describe(st: &Shared, file: PathBuf, prompt: String, max_tokens: u32, stop: Arc<AtomicBool>) -> Result<ToolOut, String> {
    let engine = active(st).await;
    let caps = engine.vision().ok_or_else(|| coded("err_recipe_blind", &[], "The model that answers this step cannot see pictures."))?;
    let image = blocking(move || {
        let data = std::fs::read(&file).map_err(|e| e.to_string())?;
        crate::v1_images::to_chat_image(&crate::v1_images::RawImage { msg: 0, data, overview_only: false }, caps)
    })
    .await?;
    let req = ChatRequest {
        messages: vec![ChatMsg { role: "user".into(), content: prompt }],
        temperature: Some(0.2),
        max_tokens: Some(max_tokens),
        stop: vec![],
        sampling: SamplingOpts { enable_thinking: Some(false), ..Default::default() },
        images: vec![image],
        audios: vec![],
        constraint: None,
    };
    super::api::collect(engine.chat(req).await?, &stop).await.map(ToolOut::Text)
}

pub fn no_ranker() -> String {
    coded("err_recipe_need_ranker", &[], "This recipe sorts a list by a question, and no ranking model is installed. Download one in Models (for example Qwen 3 Reranker 0.6B).")
}

/// The same path as `POST /v1/rerank`: the memory plan, then one score per item.
async fn rank(st: &Shared, query: String, items: Vec<String>, left: &AtomicBool) -> Result<ToolOut, String> {
    use crate::{
        embeddings::{measure_ram, plan, Mode, PlanInput},
        rerank,
    };
    let (_, path) = rerank::resolve_model(&st.paths.models, None).map_err(|_| no_ranker())?;
    let p2 = path.clone();
    let backend = blocking(move || rerank::classify(&p2)).await?;
    let docs: Vec<String> = items.iter().map(|t| super::runner::cap_chars(t, rerank::MAX_DOC_CHARS).to_string()).collect();
    let look = || async {
        let chat = st.settings.read().await.model_file(&st.paths).ok();
        let status = active(st).await.status().await;
        let loaded = status.state == "ready";
        let chat_on_gpu = status.message.as_deref().is_some_and(crate::errcode::is_gpu_on);
        let (ram_total_mb, ram_available_mb) = measure_ram();
        let size = |p: &Path| std::fs::metadata(p).ok().map(|m| m.len());
        let chat_bytes = if loaded { chat.as_deref().and_then(size).unwrap_or(0) } else { 0 };
        plan(&PlanInput { ram_total_mb, ram_available_mb, vram_mb: None, chat_on_gpu, chat_bytes, embed_bytes: size(&path) })
    };
    let mut p = look().await;
    if p.mode == Mode::Shared {
        unload_chat(st).await;
        left.store(true, Ordering::SeqCst);
        p = look().await;
    }
    if p.mode == Mode::Shared {
        return Err(coded("err_recipe_tool_failed", &["the ranking model does not fit in memory right now"], "This step failed: the ranking model does not fit in memory right now"));
    }
    let sc = rerank::Scorer { models: st.paths.models.clone(), llama_bin: st.paths.engine_binary(), llama_log: st.paths.home.join("rerank-engine.log") };
    let (scores, _) = rerank::score(&sc, backend, &path, &query, &docs, None, p.mode == Mode::Dedicated, p.limits()).await.map_err(|e| failed(english(&e)))?;
    let n = scores.len();
    Ok(ToolOut::Order(rerank::rank(&scores, n).into_iter().map(|(i, _)| i).collect()))
}
