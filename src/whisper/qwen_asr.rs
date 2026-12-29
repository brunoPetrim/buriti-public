//! Qwen3-ASR as the front of speech to text sees it: the files of its two sizes, the download, what a request may ask of it, and
//! the settings `transcribe_engine = "qwen3-asr-0.6b"` and `"qwen3-asr-1.7b"`. EXPERIMENTAL. The model itself is
//! `native::qwen3_asr`.
//!
//! It shares with the built-in Whisper the slot of the loaded model, the turn, the idle release and the voice detection, and with
//! Cohere Transcribe the folder `models/speech/` that the list of chat models never sees.

use std::path::Path;
use std::sync::Arc;

use serde_json::{json, Value};

use crate::{
    config::Settings,
    errcode::coded,
    native::qwen3_asr::{self, Options, Qwen3Asr, DECODER, PROJECTOR},
    native::whisper::{decode::DecodeOptions, Transcript as NativeTranscript},
};

use super::{
    cohere::{self, Style, Styled, LICENSE, LICENSE_URL},
    native::SpeechBackend,
    Job, Transcript, Whisper,
};

/// One size of the model. Its id is also the value of `transcribe_engine` and what `/api/whisper/download` calls it.
pub struct Size {
    pub id: &'static str,
    pub name: &'static str,
    /// the download as `/api/downloads` lists it
    pub job: &'static str,
    /// name on disk, address, size and the SHA-256 the Hub states
    pub files: [(&'static str, &'static str, u64, &'static str); 2],
}

pub static SIZES: [Size; 2] = [
    Size {
        id: "qwen3-asr-0.6b",
        name: "Qwen3-ASR 0.6B",
        job: "speech:qwen3-asr-0.6b",
        files: [
            (PROJECTOR, "https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/b98bf4381df3b400b929dcaff0dc83b6dafe221b/mmproj-Qwen3-ASR-0.6B-Q8_0.gguf", 214_392_544, "3b5e371a03e7d14bc1b5a66f38ff3c5eec3a99b3f96deb72b3814da9adafb16d"),
            (DECODER, "https://huggingface.co/ggml-org/Qwen3-ASR-0.6B-GGUF/resolve/b98bf4381df3b400b929dcaff0dc83b6dafe221b/Qwen3-ASR-0.6B-Q8_0.gguf", 804_749_536, "05c9e10cecb37f6fc0cac0e786195dba82f12c15021f0b8a09473dbf3b6f090d"),
        ],
    },
    Size {
        id: "qwen3-asr-1.7b",
        name: "Qwen3-ASR 1.7B",
        job: "speech:qwen3-asr-1.7b",
        files: [
            (PROJECTOR, "https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/3b2c29585c2180452ccb14d3b6b58127f352400d/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf", 355_709_376, "24eaf9a96fa94fe36ed0c1de68d44cccdb3f2229ee614e5b1b5bab951bc37883"),
            (DECODER, "https://huggingface.co/ggml-org/Qwen3-ASR-1.7B-GGUF/resolve/3b2c29585c2180452ccb14d3b6b58127f352400d/Qwen3-ASR-1.7B-Q8_0.gguf", 2_165_035_232, "cd5f5ce9d7c9c03ff47d54d7f2726e63a39e61e3001640c5d08b6e4d3aed1e6d"),
        ],
    },
];

pub fn find(id: &str) -> Option<&'static Size> {
    SIZES.iter().find(|m| m.id == id)
}

impl Size {
    pub fn installed(&self, models: &Path) -> bool {
        cohere::has_files(models, self.id, &self.files)
    }

    /// Starts the download (every file checked against its SHA-256).
    pub fn start_download(&self, st: &crate::server::Shared) -> Result<(), String> {
        cohere::download_files(st, self.id, self.job, &self.files)
    }
}

/// The state of both sizes for the Settings screen.
pub fn info(models: &Path) -> Value {
    let one = |m: &Size| json!({ "id": m.id, "name": m.name, "license": LICENSE, "license_url": LICENSE_URL, "experimental": true, "size": m.files.iter().map(|f| f.2).sum::<u64>(), "installed": m.installed(models), "job": m.job, "languages": qwen3_asr::LANGUAGES.map(|l| l.0) });
    SIZES.iter().map(one).collect()
}

impl SpeechBackend for Qwen3Asr {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        self.transcribe_styled(samples, opt, Style { clean: false, times: opt.timestamps }, cancel)
    }

    fn transcribe_styled(&self, samples: &[f32], opt: &DecodeOptions, style: Style, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        let o = Options { language: opt.language.clone().filter(|l| l != "auto"), context: opt.prompt.clone(), times: style.times, temperature: opt.temperature };
        Qwen3Asr::transcribe(self, samples, &o, cancel)
    }
}

/// A request for something the model does not do is refused, never ignored. Its `prompt` is the helping text of the model.
pub fn check(language: Option<&str>, translate: bool, words: bool, beam_size: usize) -> Result<(), String> {
    if translate || words || beam_size > 1 {
        return Err(coded("err_qasr_option", &[], "Qwen3-ASR does not translate, gives no times of single words and takes no `beam_size`: choose Whisper as the transcription engine in Settings for that."));
    }
    match language {
        Some(l) if l != "auto" && !qwen3_asr::is_language(l) => Err(qwen3_asr::language_error(l)),
        _ => Ok(()),
    }
}

pub fn load_error(why: &str) -> String {
    coded("err_qasr_load", &[why], format!("The Qwen3-ASR model could not be loaded: {why}. Download the model again in Settings."))
}

impl Whisper {
    /// One transcription by Qwen3-ASR.
    pub(super) async fn transcribe_qwen(self: &Arc<Self>, m: &'static Size, s: &Settings, job: Job) -> Result<Transcript, String> {
        check(job.language.as_deref(), job.translate, job.words, job.beam_size)?;
        if !m.installed(&self.paths.models) {
            return Err(coded("err_qasr_missing", &[m.name], format!("The {} model is not downloaded. Download it in Settings.", m.name)));
        }
        let model = self.native_backend(m.id, &cohere::folder(&self.paths.models, m.id)).await?;
        let style = Style { clean: false, times: job.timed };
        let mut t = self.transcribe_native(Arc::new(Styled { model, style }), job, s.threads).await?;
        // the front joins segments with a space; Chinese and Japanese are written without one
        if qwen3_asr::no_space(t.language.as_deref(), &t.text) {
            t.text = t.segments.iter().map(|s| s.2.as_str()).collect();
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Paths, errcode::code_of, hfmodel::testkit::tmp_dir, native::whisper::decode::Segment};
    use std::sync::Mutex;

    /// Remembers what it was asked: language, helping text, times.
    #[derive(Default)]
    struct Fake(Mutex<Vec<(Option<String>, Option<String>, bool)>>);
    impl SpeechBackend for Fake {
        fn transcribe(&self, _: &[f32], _: &DecodeOptions, _: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
            Err("the style was lost".into())
        }
        fn transcribe_styled(&self, _: &[f32], opt: &DecodeOptions, style: Style, _: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
            self.0.lock().unwrap().push((opt.language.clone(), opt.prompt.clone(), style.times));
            let seg = |a: f32, b: f32, t: &str| Segment { start_s: a, end_s: b, text: t.into(), ..Default::default() };
            // with no language in the request, the model tells the one it heard
            let (l, a, b) = if opt.language.is_none() { ("zh", "中", "文") } else { ("pt", "um", "dois") };
            Ok(NativeTranscript { text: String::new(), language: Some(l.into()), segments: vec![seg(0.0, 1.0, a), seg(1.0, 2.0, b)] })
        }
    }

    #[tokio::test]
    async fn a71_asr_front_the_chosen_size_runs_with_the_request_and_joins_the_text_by_language() {
        let dir = tmp_dir("qwen-asr-front");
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
        let m = &SIZES[1];
        let s = Settings { transcribe_engine: m.id.into(), ..Settings::default() };
        let job = |language: Option<&str>, timed: bool| Job { wav: crate::transcribe::wav_of(&vec![100i16; 32_000]), language: language.map(String::from), timed, prompt: Some("Buriti".into()), ..Default::default() };
        // nothing is downloaded: said as something to fix in Settings, and the model is not opened
        let e = w.transcribe(&s, job(Some("pt"), false)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_qasr_missing"));
        assert!(super::super::is_setup_error(&e) && w.ready_model(&s).is_none() && opened.lock().unwrap().is_empty());
        let folder = cohere::folder(&p.models, m.id);
        std::fs::create_dir_all(&folder).unwrap();
        for f in &m.files {
            std::fs::write(folder.join(f.0), b"not read: the loader is a fake").unwrap();
        }
        assert_eq!(w.ready_model(&s), Some(m.id));
        assert!(info(&p.models)[0]["installed"] == false && info(&p.models)[1]["installed"] == true);
        assert_eq!(w.transcribe(&s, job(Some("pt"), true)).await.unwrap().text, "um dois");
        let t = w.transcribe(&s, job(None, false)).await.unwrap();
        assert_eq!((t.text.as_str(), t.language.as_deref()), ("中文", Some("zh")));
        let e = w.transcribe(&s, job(Some("zu"), false)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_qasr_language"));
        let e = w.transcribe(&s, Job { words: true, ..job(None, false) }).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_qasr_option"));
        assert_eq!(*opened.lock().unwrap(), [folder]);
        assert_eq!(*fake.0.lock().unwrap(), [(Some("pt".to_string()), Some("Buriti".to_string()), true), (None, Some("Buriti".to_string()), false)]);
    }

    #[test]
    fn a71_asr_front_what_the_model_does_not_do_is_refused() {
        let code = |r: Result<(), String>| r.err().and_then(|e| code_of(&e)).unwrap_or_default();
        assert_eq!(code(check(Some("pt"), false, false, 1)), "");
        assert_eq!(code(check(Some("auto"), false, false, 0)), "");
        for (translate, words, beam) in [(true, false, 0), (false, true, 0), (false, false, 5)] {
            assert_eq!(code(check(None, translate, words, beam)), "err_qasr_option");
        }
        assert_eq!(code(check(Some("zu"), false, false, 0)), "err_qasr_language");
    }

    #[test]
    fn a71_asr_front_every_file_is_pinned_and_has_a_hash() {
        for m in &SIZES {
            assert_eq!(m.job, format!("speech:{}", m.id));
            assert_eq!(find(m.id).unwrap().name, m.name);
            for (name, url, size, sha) in m.files {
                let (_, rev) = url.split_once("/resolve/").unwrap();
                assert!(url.starts_with("https://huggingface.co/ggml-org/Qwen3-ASR-") && rev.split('/').next().unwrap().len() == 40, "{name}");
                assert!(size > 0 && sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()));
            }
        }
        assert!(find("cohere").is_none());
    }
}
