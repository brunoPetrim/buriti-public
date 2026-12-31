//! Cohere Transcribe 2 Nano as the front of speech to text sees it (ROADMAP item 149): the files of the model, the download, what a
//! request may ask of it, and the setting `transcribe_engine = "cohere"`. EXPERIMENTAL. The model itself is `native::cohere_asr`.
//!
//! It shares with the built-in Whisper the slot of the loaded model, the turn, the idle release and the voice detection.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{json, Value};

use crate::{
    config::Settings,
    download::PartSpec,
    errcode::coded,
    native::cohere_asr::{self, CohereAsr, Options},
    native::whisper::{decode::DecodeOptions, Transcript as NativeTranscript},
};

use super::{native::SpeechBackend, Job, Transcript, Whisper};

/// The value of `transcribe_engine`, and what `/api/whisper/download` calls the model.
pub const ENGINE: &str = "cohere";
pub const ID: &str = "cohere-transcribe-2-nano";
pub const NAME: &str = "Cohere Transcribe 2 Nano";
pub const LICENSE: &str = "Apache 2.0";
pub const LICENSE_URL: &str = "https://www.apache.org/licenses/LICENSE-2.0";
/// The download as `/api/downloads` lists it.
pub const JOB_ID: &str = "speech:cohere-transcribe-2-nano";
/// `models/<ROOT>/<ID>/`: a folder of its own, so that the list of chat models never sees it.
const ROOT: &str = "speech";

macro_rules! repo {
    ($file:literal) => {
        concat!("https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/d99838e261282b5198596c33d7a106ca66230ff0/", $file)
    };
}

/// Name on disk, address, size and SHA-256. The hash of the weights is the one the Hub states; those of the three text files (which
/// the Hub lists by git hash) were computed from the files of this revision.
pub const FILES: [(&str, &str, u64, &str); 4] = [
    ("model.safetensors", repo!("model.safetensors"), 912_147_414, "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"),
    ("tokenizer.json", repo!("tokenizer.json"), 1_816_684, "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5"),
    (cohere_asr::ALIGN_FILE, repo!("alignment_tokenizer/tokenizer.json"), 1_639_617, "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587"),
    ("config.json", repo!("config.json"), 1_936, "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95"),
];

/// What this engine takes beyond the options of Whisper.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Style {
    /// leave out fillers and repetitions
    pub clean: bool,
    /// the times of segments and words are wanted (they cost a few percent more work)
    pub times: bool,
}

impl SpeechBackend for CohereAsr {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        self.transcribe_styled(samples, opt, Style { clean: false, times: opt.timestamps || opt.word_timestamps }, cancel)
    }

    fn transcribe_styled(&self, samples: &[f32], opt: &DecodeOptions, style: Style, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        let o = Options { language: opt.language.clone().filter(|l| l != "auto"), clean: style.clean, times: style.times, temperature: opt.temperature };
        CohereAsr::transcribe(self, samples, &o, cancel)
    }
}

/// A loaded model with the style of one request.
pub(super) struct Styled {
    pub(super) model: Arc<dyn SpeechBackend>,
    pub(super) style: Style,
}

impl SpeechBackend for Styled {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        self.model.transcribe_styled(samples, opt, self.style, cancel)
    }
}

/// The folder of a speech model that is not a Whisper one.
pub(super) fn folder(models: &Path, id: &str) -> PathBuf {
    models.join(ROOT).join(id)
}

pub(super) fn has_files(models: &Path, id: &str, files: &[(&str, &str, u64, &str)]) -> bool {
    files.iter().all(|f| folder(models, id).join(f.0).is_file())
}

pub fn folder_of(models: &Path) -> PathBuf {
    folder(models, ID)
}

pub fn installed(models: &Path) -> bool {
    has_files(models, ID, &FILES)
}

/// The state for the Settings screen.
pub fn info(models: &Path) -> Value {
    json!({ "id": ID, "name": NAME, "license": LICENSE, "license_url": LICENSE_URL, "experimental": true, "size": FILES.iter().map(|f| f.2).sum::<u64>(), "installed": installed(models), "job": JOB_ID, "languages": cohere_asr::LANGUAGES })
}

/// Starts the download (every file checked against its SHA-256).
pub fn start_download(st: &crate::server::Shared) -> Result<(), String> {
    download_files(st, ID, JOB_ID, &FILES)
}

pub(super) fn download_files(st: &crate::server::Shared, id: &str, job: &str, files: &[(&str, &str, u64, &str)]) -> Result<(), String> {
    let models = &st.paths.models;
    if folder(models, id).exists() && !has_files(models, id, files) {
        let _ = std::fs::remove_dir_all(folder(models, id)); // an incomplete copy is not an installed model
    }
    let base = crate::hf::test_origin().map(|u| u.origin().ascii_serialization());
    let files = files
        .iter()
        .map(|&(name, url, size, sha)| {
            let url = match (&base, url.strip_prefix(crate::hf::PUBLIC_BASE)) {
                (Some(b), Some(rest)) => format!("{}{rest}", b.trim_end_matches('/')),
                _ => url.to_string(),
            };
            PartSpec { url, name: name.to_string(), size, sha256: sha.to_string() }
        })
        .collect();
    st.downloads.start_folder_root("speech", ROOT, st.paths.clone(), job.to_string(), id.to_string(), files, None)
}

/// A request for something the model does not do is refused, never ignored.
pub fn check(language: Option<&str>, translate: bool, prompt: bool, beam_size: usize) -> Result<(), String> {
    if translate || prompt || beam_size > 1 {
        return Err(coded("err_cohere_option", &[], "Cohere Transcribe does not translate and takes no `prompt` or `beam_size`: choose Whisper as the transcription engine in Settings for that."));
    }
    match language {
        Some(l) if l != "auto" && !cohere_asr::is_language(l) => Err(cohere_asr::language_error(l)),
        _ => Ok(()),
    }
}

pub fn load_error(why: &str) -> String {
    coded("err_cohere_load", &[why], format!("The Cohere Transcribe model could not be loaded: {why}. Download the model again in Settings."))
}

fn missing() -> String {
    coded("err_cohere_missing", &[], "The Cohere Transcribe model is not downloaded. Download it in Settings.")
}

impl Whisper {
    /// One transcription by Cohere Transcribe.
    pub(super) async fn transcribe_cohere(self: &Arc<Self>, s: &Settings, job: Job) -> Result<Transcript, String> {
        check(job.language.as_deref(), job.translate, job.prompt.is_some(), job.beam_size)?;
        if !installed(&self.paths.models) {
            return Err(missing());
        }
        let model = self.native_backend(ID, &folder_of(&self.paths.models)).await?;
        let style = Style { clean: s.cohere_clean, times: job.timed || job.words };
        let language = job.language.clone();
        let mut t = self.transcribe_native(Arc::new(Styled { model, style }), job, s.threads).await?;
        // the front joins segments with a space; Chinese and Japanese are written without one
        if cohere_asr::no_space(language.as_deref(), &t.text) {
            t.text = t.segments.iter().map(|s| s.2.as_str()).collect();
        }
        Ok(t)
    }

    /// The model the chosen engine would use now, if it is installed (`None`: something is missing, or the engine is another one).
    pub fn ready_model(&self, s: &Settings) -> Option<&'static str> {
        if s.transcribe_engine == ENGINE {
            return installed(&self.paths.models).then_some(ID);
        }
        if let Some(m) = super::qwen_asr::find(&s.transcribe_engine) {
            return m.installed(&self.paths.models).then_some(m.id);
        }
        if s.transcribe_engine == super::tinyasr::ENGINE {
            return super::tinyasr::installed(&self.paths.models).then_some(super::tinyasr::ID);
        }
        self.resolve_model(s).ok().map(|(m, _)| m.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::Paths, errcode::code_of, hfmodel::testkit::tmp_dir, native::whisper::decode::Segment};
    use std::sync::Mutex;

    struct Fake(Mutex<Vec<Style>>);
    impl SpeechBackend for Fake {
        fn transcribe(&self, _: &[f32], _: &DecodeOptions, _: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
            Err("the style was lost".into())
        }
        fn transcribe_styled(&self, _: &[f32], opt: &DecodeOptions, style: Style, _: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
            self.0.lock().unwrap().push(style);
            let seg = |a: f32, b: f32, t: &str| Segment { start_s: a, end_s: b, text: t.into(), ..Default::default() };
            let (a, b) = if opt.language.as_deref() == Some("zh") { ("中", "文") } else { ("one", "two") };
            Ok(NativeTranscript { text: String::new(), language: opt.language.clone(), segments: vec![seg(0.0, 1.0, a), seg(1.0, 2.0, b)] })
        }
    }

    fn paths(dir: &Path) -> Paths {
        Paths { home: dir.into(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
    }

    fn job(language: &str, timed: bool) -> Job {
        Job { wav: crate::transcribe::wav_of(&vec![100i16; 32_000]), language: Some(language.into()), timed, ..Default::default() }
    }

    #[tokio::test]
    async fn a70_front_the_chosen_engine_runs_with_its_style_and_joins_the_text_by_language() {
        let dir = tmp_dir("cohere-front");
        let p = paths(&dir.path);
        let w = Whisper::new(p.clone());
        let fake = Arc::new(Fake(Mutex::new(Vec::new())));
        let f = fake.clone();
        w.set_loader_for_test(Arc::new(move |_: &Path| Ok(f.clone() as Arc<dyn SpeechBackend>)));
        let s = Settings { transcribe_engine: ENGINE.into(), cohere_clean: true, ..Settings::default() };
        // nothing is downloaded: said as something to fix in Settings, and the model is not opened
        let e = w.transcribe(&s, job("en", false)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_cohere_missing"));
        assert!(super::super::is_setup_error(&e) && w.ready_model(&s).is_none() && info(&p.models)["installed"] == false);
        std::fs::create_dir_all(folder_of(&p.models)).unwrap();
        for f in FILES {
            std::fs::write(folder_of(&p.models).join(f.0), b"not read: the loader is a fake").unwrap();
        }
        assert!(w.ready_model(&s) == Some(ID) && info(&p.models)["installed"] == true);
        assert_eq!(w.transcribe(&s, job("en", true)).await.unwrap().text, "one two");
        assert_eq!(w.transcribe(&s, job("zh", false)).await.unwrap().text, "中文");
        let e = w.transcribe(&s, job("sv", false)).await.unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_cohere_language"));
        assert_eq!(*fake.0.lock().unwrap(), [Style { clean: true, times: true }, Style { clean: true, times: false }]);
    }

    #[test]
    fn a70_front_what_the_model_does_not_do_is_refused() {
        let code = |r: Result<(), String>| r.err().and_then(|e| code_of(&e)).unwrap_or_default();
        assert_eq!(code(check(Some("en"), false, false, 1)), "");
        assert_eq!(code(check(Some("auto"), false, false, 0)), "");
        for (translate, prompt, beam) in [(true, false, 0), (false, true, 0), (false, false, 5)] {
            assert_eq!(code(check(None, translate, prompt, beam)), "err_cohere_option");
        }
        assert_eq!(code(check(Some("ru"), false, false, 0)), "err_cohere_language");
    }

    #[test]
    fn a70_front_every_file_is_pinned_and_has_a_hash() {
        for (name, url, size, sha) in FILES {
            assert!(url.starts_with("https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/d99838e2"), "{name}");
            assert!(size > 0 && sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()));
        }
    }
}
