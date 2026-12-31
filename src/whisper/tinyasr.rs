//! TinyASR as the front of speech to text sees it: the file of the pack, the download, what a request may ask of it, and the
//! setting `transcribe_engine = "tinyasr"`. EXPERIMENTAL. The model itself is `native::tinyasr`.
//!
//! One pack for now: `en-es-it-pt` (English, Spanish, Italian, Portuguese) of `TelegramMessenger/TinyASR` on Hugging Face,
//! Apache 2.0, trained mostly on YODAS v3 (CC BY 3.0). The language is chosen, never detected: the request's `language`, or the
//! setting `tinyasr_language` when the request names none.
//!
//! It shares with the built-in Whisper the slot of the loaded model, the turn, the idle release and the voice detection, and with
//! Cohere Transcribe and Qwen3-ASR the folder `models/speech/` that the list of chat models never sees.

use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::{
    config::Settings,
    errcode::coded,
    native::tinyasr::{self, Options, TinyAsr, FILE, LANGUAGES, MAX_BEAM},
    native::whisper::{decode::DecodeOptions, Transcript as NativeTranscript},
};

use super::{
    cohere::{self, LICENSE, LICENSE_URL},
    native::SpeechBackend,
    Job, Transcript, Whisper,
};

/// The value of `transcribe_engine`, and what `/api/whisper/download` calls the model.
pub const ENGINE: &str = "tinyasr";
/// The folder under `models/speech/`.
pub const ID: &str = "tinyasr-en-es-it-pt";
pub const NAME: &str = "TinyASR (en, es, it, pt)";
/// The download as `/api/downloads` lists it.
pub const JOB_ID: &str = "speech:tinyasr-en-es-it-pt";
/// Who made it and what it was trained on, as the model card asks to be said.
pub const CREDIT: &str = "TinyASR by Telegram (Apache 2.0), trained mostly on YODAS v3 (ESPnet, CC BY 3.0)";

/// Name on disk, address (pinned to a revision of the repository), size and SHA-256 (`runtime_sha256` of `checkpoints/manifest.json`
/// of that repository).
pub const FILES: [(&str, &str, u64, &str); 1] = [(
    FILE,
    "https://huggingface.co/TelegramMessenger/TinyASR/resolve/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/models/en-es-it-pt.tzf.gz",
    32_201_841,
    "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
)];

pub fn installed(models: &Path) -> bool {
    cohere::has_files(models, ID, &FILES)
}

/// The state for the Settings screen.
pub fn info(models: &Path) -> Value {
    json!({ "id": ID, "name": NAME, "license": LICENSE, "license_url": LICENSE_URL, "credit": CREDIT, "experimental": true, "size": FILES.iter().map(|f| f.2).sum::<u64>(), "installed": installed(models), "job": JOB_ID, "languages": LANGUAGES })
}

/// Starts the download (the file is checked against its SHA-256).
pub fn start_download(st: &crate::server::Shared) -> Result<(), String> {
    cohere::download_files(st, ID, JOB_ID, &FILES)
}

/// The language of a request: its own, or the one chosen in Settings.
pub fn language_of(request: Option<String>, s: &Settings) -> Option<String> {
    request.filter(|l| !l.is_empty() && l != "auto").or_else(|| Some(s.tinyasr_language.clone()).filter(|l| !l.is_empty()))
}

/// A request for something the model does not do is refused, never ignored. `language`: after `language_of`.
pub fn check(language: Option<&str>, translate: bool, prompt: bool, words: bool, beam_size: usize) -> Result<(), String> {
    if translate || prompt || words || beam_size > MAX_BEAM {
        let max = MAX_BEAM.to_string();
        return Err(coded("err_tasr_option", &[&max], format!("TinyASR does not translate, takes no `prompt`, gives no times of single words and takes a `beam_size` of at most {max}: choose Whisper as the transcription engine in Settings for that.")));
    }
    match language {
        None | Some("") | Some("auto") => Err(tinyasr::language_needed()),
        Some(l) if !tinyasr::is_language(l) => Err(tinyasr::language_error(l, &LANGUAGES)),
        _ => Ok(()),
    }
}

pub fn load_error(why: &str) -> String {
    coded("err_tasr_load", &[why], format!("The TinyASR model could not be loaded: {why}. Download the model again in Settings."))
}

fn missing() -> String {
    coded("err_tasr_missing", &[], "The TinyASR model is not downloaded. Download it in Settings.")
}

impl SpeechBackend for TinyAsr {
    /// `beam_size` 0 = the default of the model (4), 1 = greedy. The temperature has no meaning here: the search is not random.
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        TinyAsr::transcribe(self, samples, &Options { language: opt.language.clone(), beam: opt.beam_size }, cancel)
    }
}

impl Whisper {
    /// One transcription by TinyASR.
    pub(super) async fn transcribe_tinyasr(self: &Arc<Self>, s: &Settings, mut job: Job) -> Result<Transcript, String> {
        job.language = language_of(job.language.take(), s);
        check(job.language.as_deref(), job.translate, job.prompt.is_some(), job.words, job.beam_size)?;
        if !installed(&self.paths.models) {
            return Err(missing());
        }
        let model = self.native_backend(ID, &cohere::folder(&self.paths.models, ID)).await?;
        self.transcribe_native(model, job, s.threads).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Paths, errcode::code_of, hfmodel::testkit::tmp_dir, native::whisper::decode::Segment};
    use std::sync::Mutex;

    /// Remembers the language and the beam it was asked for.
    #[derive(Default)]
    struct Fake(Mutex<Vec<(Option<String>, usize)>>);
    impl SpeechBackend for Fake {
        fn transcribe(&self, _: &[f32], opt: &DecodeOptions, _: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
            self.0.lock().unwrap().push((opt.language.clone(), opt.beam_size));
            let seg = |a: f32, b: f32, t: &str| Segment { start_s: a, end_s: b, text: t.into(), ..Default::default() };
            Ok(NativeTranscript { text: String::new(), language: opt.language.clone(), segments: vec![seg(0.0, 1.0, "Um"), seg(1.0, 2.0, "dois.")] })
        }
    }

    #[tokio::test]
    async fn a74_tasr_front_the_engine_runs_with_the_language_of_the_request_or_of_the_settings() {
        let dir = tmp_dir("tinyasr-front");
        let d = &dir.path;
        let p = Paths { home: d.clone(), models: d.join("models"), engine_dir: d.join("engine"), history: d.join("history"), settings_file: d.join("settings.json") };
        let w = Whisper::new(p.clone());
        let fake = Arc::new(Fake::default());
        let opened = Arc::new(Mutex::new(Vec::new()));
        let (f, o) = (fake.clone(), opened.clone());
        w.set_loader_for_test(Arc::new(move |p: &Path| {
            o.lock().unwrap().push(p.to_path_buf());
            Ok(f.clone() as Arc<dyn SpeechBackend>)
        }));
        let s = Settings { transcribe_engine: ENGINE.into(), ..Settings::default() };
        let job = |language: Option<&str>, beam_size: usize| Job { wav: crate::transcribe::wav_of(&vec![100i16; 32_000]), language: language.map(String::from), beam_size, ..Default::default() };
        // nothing is downloaded: said as something to fix in Settings, and the model is not opened
        let e = w.transcribe(&s, job(Some("pt"), 0)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_tasr_missing"));
        assert!(super::super::is_setup_error(&e) && w.ready_model(&s).is_none() && opened.lock().unwrap().is_empty() && info(&p.models)["installed"] == false);
        let folder = cohere::folder(&p.models, ID);
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join(FILE), b"not read: the loader is a fake").unwrap();
        assert!(w.ready_model(&s) == Some(ID) && info(&p.models)["installed"] == true);
        // the language of the request
        assert_eq!(w.transcribe(&s, job(Some("pt"), 1)).await.unwrap().text, "Um dois.");
        // none in the request and none in the settings: asked for, the model is not run
        let e = w.transcribe(&s, job(None, 0)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_tasr_language_needed"));
        // the one of the settings when the request names none; the request wins when it names one
        let chosen = Settings { tinyasr_language: "it".into(), ..s.clone() };
        assert_eq!(w.transcribe(&chosen, job(None, 0)).await.unwrap().language.as_deref(), Some("it"));
        assert_eq!(w.transcribe(&chosen, job(Some("es"), 4)).await.unwrap().language.as_deref(), Some("es"));
        let e = w.transcribe(&chosen, job(Some("fr"), 0)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_tasr_language"));
        let e = w.transcribe(&chosen, Job { words: true, ..job(None, 0) }).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_tasr_option"));
        assert_eq!(*opened.lock().unwrap(), [folder]);
        assert_eq!(*fake.0.lock().unwrap(), [(Some("pt".to_string()), 1), (Some("it".to_string()), 0), (Some("es".to_string()), 4)]);
    }

    #[test]
    fn a74_tasr_front_what_the_model_does_not_do_is_refused() {
        let code = |r: Result<(), String>| r.err().and_then(|e| code_of(&e)).unwrap_or_default();
        assert_eq!(code(check(Some("pt"), false, false, false, 0)), "");
        assert_eq!(code(check(Some("EN"), false, false, false, MAX_BEAM)), "");
        for (translate, prompt, words, beam) in [(true, false, false, 0), (false, true, false, 0), (false, false, true, 0), (false, false, false, MAX_BEAM + 1)] {
            assert_eq!(code(check(Some("pt"), translate, prompt, words, beam)), "err_tasr_option");
        }
        for none in [None, Some(""), Some("auto")] {
            assert_eq!(code(check(none, false, false, false, 0)), "err_tasr_language_needed");
        }
        assert_eq!(code(check(Some("fr"), false, false, false, 0)), "err_tasr_language");
        // the language: the request's own, else the setting, else none
        let s = |l: &str| Settings { tinyasr_language: l.into(), ..Settings::default() };
        assert_eq!(language_of(Some("es".into()), &s("pt")).as_deref(), Some("es"));
        assert_eq!(language_of(None, &s("pt")).as_deref(), Some("pt"));
        assert_eq!(language_of(Some("auto".into()), &s("pt")).as_deref(), Some("pt"));
        assert_eq!(language_of(Some(String::new()), &s("")), None);
    }

    #[test]
    fn a74_tasr_front_the_file_is_pinned_has_a_hash_and_the_credit_names_its_sources() {
        for (name, url, size, sha) in FILES {
            let (_, rev) = url.split_once("/resolve/").unwrap();
            assert!(url.starts_with("https://huggingface.co/TelegramMessenger/TinyASR/resolve/") && rev.split('/').next().unwrap().len() == 40 && url.ends_with("/models/en-es-it-pt.tzf.gz"), "{name}");
            assert!(size > 30_000_000 && sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
            assert_eq!(name, tinyasr::FILE);
        }
        assert_eq!(JOB_ID, format!("speech:{ID}"));
        assert!(CREDIT.contains("Telegram") && CREDIT.contains("YODAS v3") && CREDIT.contains("CC BY 3.0") && CREDIT.contains("Apache 2.0"));
        let i = info(Path::new("no-such-folder"));
        assert!(i["experimental"] == true && i["installed"] == false && i["languages"] == json!(["en", "es", "it", "pt"]) && i["license"] == "Apache 2.0");
        assert!(cohere::ID != ID && super::super::qwen_asr::find(ENGINE).is_none() && super::super::qwen_asr::find(ID).is_none());
    }
}
