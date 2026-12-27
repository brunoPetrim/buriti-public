//! The built-in Whisper engine at the `Whisper` front (ROADMAP item 34): engine choice, a fake model behind the trait, the
//! WAV errors, cancel, one at a time, the idle release. No model file and no process is needed: the loader is a fake.
//! Planted defects 27 (silence tags kept), 28 (a dropped request does not cancel) and 29 (`auto` prefers the server)
//! (`BURITI_PLANT_A25_WHISPER`) are caught here; 20 to 26 are caught in `native/whisper/glue_tests.rs`.

use super::native::*;
use super::tests::fake_whisper;
use super::*;
use crate::native::whisper::{decode::{DecodeOptions, Segment}, Transcript as NativeTranscript};
use std::sync::atomic::AtomicUsize;

type Handler = Box<dyn Fn(&[f32], &DecodeOptions, &dyn Fn() -> bool) -> Result<NativeTranscript, String> + Send + Sync>;

/// A model that is a closure; records what it was asked (samples, language, temperature).
pub(crate) struct FakeModel {
    handler: Handler,
    pub asked: StdMutex<Vec<(usize, Option<String>, f32)>>,
}

impl SpeechBackend for FakeModel {
    fn transcribe(&self, samples: &[f32], opt: &DecodeOptions, cancel: &dyn Fn() -> bool) -> Result<NativeTranscript, String> {
        self.asked.lock().unwrap().push((samples.len(), opt.language.clone(), opt.temperature));
        (self.handler)(samples, opt, cancel)
    }
}

/// A loader that gives `model`, counts its calls and, when `fail` is set, fails like a file that is not a Whisper model.
pub(crate) fn fake_loader(handler: Handler, fail: bool) -> (Loader, Arc<AtomicUsize>, Arc<FakeModel>) {
    let model = Arc::new(FakeModel { handler, asked: StdMutex::new(vec![]) });
    let loads = Arc::new(AtomicUsize::new(0));
    let (m, l) = (model.clone(), loads.clone());
    let loader: Loader = Arc::new(move |_p: &std::path::Path| {
        l.fetch_add(1, Ordering::SeqCst);
        if fail {
            Err("bad magic".to_string())
        } else {
            Ok(m.clone() as Arc<dyn SpeechBackend>)
        }
    });
    (loader, loads, model)
}

fn seg(a: f32, b: f32, t: &str) -> Segment {
    Segment { start_s: a, end_s: b, text: t.to_string(), ..Default::default() }
}

/// What the fake model answers: Portuguese, so it cannot be mistaken for the fake server's English.
pub(crate) fn canned() -> NativeTranscript {
    NativeTranscript { text: "unused".into(), language: Some("pt".into()), segments: vec![seg(0.0, 2.5, " Ol\u{e1} mundo."), seg(2.5, 6.5, " Tudo bem? [BLANK_AUDIO]")] }
}

pub(crate) fn canned_handler() -> Handler {
    Box::new(|_, _, _| Ok(canned()))
}

fn temp_home(tag: &str) -> Paths {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-whisper-native-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn with_models(paths: &Paths, ids: &[&str]) {
    std::fs::create_dir_all(paths.whisper_models_dir()).unwrap();
    for id in ids {
        std::fs::write(paths.whisper_models_dir().join(models::find(id).unwrap().file), b"not read: the loader is a fake").unwrap();
    }
}

fn settings(engine: &str, model: &str) -> Settings {
    Settings { transcribe_engine: "whisper".into(), whisper_model: model.into(), whisper_engine: engine.into(), ..Settings::default() }
}

/// A valid 16 kHz mono 16-bit WAV of `seconds` seconds.
fn wav(seconds: f64) -> Vec<u8> {
    let n = (seconds * 16_000.0) as usize;
    let s: Vec<i16> = (0..n).map(|i| ((i % 100) as i16 - 50) * 20).collect();
    crate::transcribe::wav_of(&s)
}

fn njob(seconds: f64, timed: bool, words: bool) -> Job {
    Job { wav: wav(seconds), language: Some("pt".into()), temperature: 0.0, timed, words, ..Default::default() }
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_default()
}

// ---------------------------------------------------------------- pure pieces

#[test]
fn the_engine_choice_table() {
    use Pick::*;
    // (mode, native_ok, server_ready) -> pick
    let table = [
        ("server", true, false, Server),
        ("server", true, true, Server),
        ("native", false, true, Native),
        ("native", true, true, Native),
        ("auto", true, false, Native),
        ("auto", true, true, Native),   // the built-in engine first, even when the server is installed
        ("auto", false, true, Server),  // the fallback: the user already has it
        ("auto", false, false, Native), // nothing else: the built-in engine says why it cannot
        ("", true, true, Native),       // anything unknown is auto
    ];
    for (mode, ok, srv, want) in table {
        assert_eq!(choose_engine(mode, ok, srv), want, "{mode} native_ok={ok} server_ready={srv}");
    }
}

#[test]
fn the_setting_is_cleaned() {
    assert_eq!((clean_mode(" Native ").as_str(), clean_mode("SERVER").as_str(), clean_mode("auto").as_str()), ("native", "server", "auto"));
    for bad in ["", "whisper.cpp", "own", "native;", "../server"] {
        assert_eq!(clean_mode(bad), "auto", "{bad}");
    }
    assert_eq!(Settings::default().whisper_engine, "auto");
}

#[test]
fn the_decoding_options_come_from_the_job() {
    let j = Job { temperature: 0.4, ..Default::default() };
    let o = options_for(&j);
    assert_eq!((o.language, o.translate, o.timestamps, o.temperature, o.prompt, o.max_tokens), (None, false, true, 0.4, None, 220));
    let o = options_for(&Job { language: Some("pt".into()), words: true, translate: true, beam_size: 5, prompt: Some("names".into()), ..j.clone() });
    assert_eq!(o.language.as_deref(), Some("pt"));
    assert_eq!((o.word_timestamps, o.translate, o.beam_size, o.prompt.as_deref()), (true, true, 5, Some("names")));
    let fields = job_fields(&Job { translate: true, beam_size: 5, prompt: Some("names".into()), ..j.clone() });
    for want in [("prompt", "names"), ("translate", "true"), ("beam_size", "5")] {
        assert!(fields.contains(&(want.0, want.1.to_string())), "{want:?}");
    }
    assert!(job_fields(&j).iter().all(|f| !matches!(f.0, "prompt" | "translate" | "beam_size")));
}

#[test]
fn the_answer_loses_silence_tags_and_empty_segments_and_keeps_times_to_10_ms() {
    let nt = NativeTranscript {
        text: "x".into(),
        language: Some("pt".into()),
        segments: vec![seg(0.0, 2.5, " Hello there."), seg(2.5, 3.0, " [BLANK_AUDIO]"), seg(3.0, 6.123_4, " [ Silence ] General  Kenobi. [BLANK_AUDIO]"), seg(6.2, 6.3, " (laughs)")],
    };
    let t = to_transcript(nt);
    assert_eq!(t.segments, vec![(0.0, 2.5, "Hello there.".to_string()), (3.0, 6.12, "General Kenobi.".to_string()), (6.2, 6.3, "(laughs)".to_string())]);
    assert_eq!(t.text, "Hello there. General Kenobi. (laughs)");
    assert_eq!(t.language.as_deref(), Some("pt"));
    assert!(t.words.is_empty(), "no word times unless the decoder gave them");
    let word = |a: f32, w: &str| crate::native::whisper::align::Word { start_s: a, end_s: a + 0.5, text: w.to_string() };
    let mut kept = seg(1.0, 2.0, " Hi there");
    kept.words = vec![word(1.0, " Hi"), word(1.5, " there")];
    let mut dropped = seg(2.0, 3.0, " [BLANK_AUDIO]");
    dropped.words = vec![word(2.0, " [BLANK_AUDIO]")];
    let t = to_transcript(NativeTranscript { text: String::new(), language: None, segments: vec![kept, dropped] });
    assert_eq!(t.words, vec![(1.0, 1.5, "Hi".to_string()), (1.5, 2.0, "there".to_string())]);
}

#[tokio::test]
async fn the_threads_setting_bounds_the_built_in_engine() {
    let paths = temp_home("threads");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let seen = Arc::new(AtomicUsize::new(0));
    let k = seen.clone();
    let handler: Handler = Box::new(move |_, _, _| {
        k.store(rayon::current_num_threads(), Ordering::SeqCst);
        Ok(canned())
    });
    w.set_loader_for_test(fake_loader(handler, false).0);
    let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) as u32 + 1;
    w.transcribe(&Settings { threads: n, ..settings("native", "tiny") }, njob(2.0, false, false)).await.unwrap();
    assert_eq!(seen.load(Ordering::SeqCst), n as usize);
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[test]
fn subtitles_from_native_segments_are_exact() {
    let t = to_transcript(canned());
    assert_eq!(crate::transcribe::subtitles(&t.segments, false), "1\n00:00:00,000 --> 00:00:02,500\nOl\u{e1} mundo.\n\n2\n00:00:02,500 --> 00:00:06,500\nTudo bem?\n\n");
    assert_eq!(crate::transcribe::subtitles(&t.segments, true), "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nOl\u{e1} mundo.\n\n00:00:02.500 --> 00:00:06.500\nTudo bem?\n\n");
}

#[test]
fn the_new_errors_are_setup_or_request_errors_as_they_should() {
    assert!(is_setup_error(&load_error("bad magic")));
    assert!(!is_setup_error(&failed_error("x")) && !is_setup_error(&crate::errcode::coded("err_whisper_cancelled", &[], "c")));
}

// ---------------------------------------------------------------- the front, with a fake model

#[tokio::test]
async fn auto_runs_the_built_in_engine_and_starts_no_server_even_when_one_is_installed() {
    let (port, seen) = fake_whisper().await;
    let paths = temp_home("auto");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (loader, loads, model) = fake_loader(canned_handler(), false);
    w.set_loader_for_test(loader);
    // a whisper-server is running (as the user's own): `auto` still prefers the built-in engine
    w.attach_for_test(port, "/pfx", "tiny", 0).await;
    let s = settings("auto", "tiny");
    let t = w.transcribe(&s, njob(7.0, true, false)).await.unwrap();
    assert_eq!(t.text, "Ol\u{e1} mundo. Tudo bem?");
    assert_eq!(t.segments, vec![(0.0, 2.5, "Ol\u{e1} mundo.".to_string()), (2.5, 6.5, "Tudo bem?".to_string())]);
    assert_eq!(t.language.as_deref(), Some("pt"));
    assert!(seen.lock().unwrap().is_empty(), "the server was never asked");
    assert_eq!(model.asked.lock().unwrap()[0], (7 * 16_000, Some("pt".to_string()), 0.0));
    // the model stays loaded: the second request does not reload it
    w.transcribe(&s, njob(2.0, false, false)).await.unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert!(w.native_loaded());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn nothing_is_downloaded_or_started_for_the_built_in_engine() {
    // no package, no child: the answer comes with the model file alone (the stand-in binary location does not even exist)
    let paths = temp_home("nopkg");
    with_models(&paths, &["tiny"]);
    assert!(!paths.whisper_binary().is_file());
    let w = Whisper::new(paths.clone());
    w.set_loader_for_test(fake_loader(canned_handler(), false).0);
    let t = w.transcribe(&settings("native", "tiny"), njob(3.0, false, false)).await.unwrap();
    assert!(t.text.contains("mundo"));
    assert!(!paths.whisper_work_dir().exists() && !paths.whisper_public_dir().exists(), "no server work folders were made");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn auto_falls_back_to_the_server_only_when_the_model_does_not_load_and_it_is_there() {
    let (port, seen) = fake_whisper().await;
    let paths = temp_home("fallback");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (loader, loads, _m) = fake_loader(canned_handler(), true);
    w.set_loader_for_test(loader);
    // no server: the built-in engine's own error, a setup error (the file is bad), and the server is not asked
    let e = w.transcribe(&settings("auto", "tiny"), njob(3.0, false, false)).await.unwrap_err();
    assert_eq!(code(&e), "err_whisper_native_load");
    assert!(crate::errcode::english(&e).contains("bad magic") && is_setup_error(&e), "{e}");
    assert!(!w.native_loaded());
    // a server is running: the fallback answers
    w.attach_for_test(port, "/pfx", "tiny", 0).await;
    let t = w.transcribe(&settings("auto", "tiny"), Job { wav: tests_wav(), ..njob(3.0, false, false) }).await.unwrap();
    assert_eq!(t.text, "Hello there. General Kenobi.");
    assert_eq!(seen.lock().unwrap().len(), 1);
    assert_eq!(loads.load(Ordering::SeqCst), 2, "tried again on the second request");
    // `native` never falls back
    let e = w.transcribe(&settings("native", "tiny"), njob(3.0, false, false)).await.unwrap_err();
    assert_eq!(code(&e), "err_whisper_native_load");
    assert_eq!(seen.lock().unwrap().len(), 1);
    let _ = std::fs::remove_dir_all(&paths.home);
}

fn tests_wav() -> Vec<u8> {
    wav(3.0)
}

#[tokio::test]
async fn server_mode_never_loads_the_built_in_engine() {
    let (port, seen) = fake_whisper().await;
    let paths = temp_home("servermode");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (loader, loads, _m) = fake_loader(canned_handler(), false);
    w.set_loader_for_test(loader);
    w.attach_for_test(port, "/pfx", "tiny", 0).await;
    let t = w.transcribe(&settings("server", "tiny"), njob(3.0, false, false)).await.unwrap();
    assert_eq!(t.text, "Hello there. General Kenobi.");
    assert_eq!((loads.load(Ordering::SeqCst), seen.lock().unwrap().len(), w.native_loaded()), (0, 1, false));
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn word_times_come_from_the_built_in_engine_even_when_a_server_is_there() {
    let (port, seen) = fake_whisper().await;
    let paths = temp_home("words");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (loader, _loads, _m) = fake_loader(
        Box::new(|_: &[f32], opt: &DecodeOptions, _: &dyn Fn() -> bool| {
            let mut t = canned();
            if opt.word_timestamps {
                t.segments[0].words = vec![crate::native::whisper::align::Word { start_s: 0.0, end_s: 1.0, text: " Ola".into() }];
            }
            Ok(t)
        }),
        false,
    );
    w.set_loader_for_test(loader);
    w.attach_for_test(port, "/pfx", "tiny", 0).await;
    let t = w.transcribe(&settings("auto", "tiny"), njob(3.0, true, true)).await.unwrap();
    assert_eq!(t.words, vec![(0.0, 1.0, "Ola".to_string())]);
    assert!(seen.lock().unwrap().is_empty());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn model_errors_are_the_same_whichever_engine_would_run() {
    let paths = temp_home("model");
    let w = Whisper::new(paths.clone());
    w.set_loader_for_test(fake_loader(canned_handler(), false).0);
    for engine in ["auto", "native", "server"] {
        let e = w.transcribe(&settings(engine, ""), njob(3.0, false, false)).await.unwrap_err();
        assert_eq!(code(&e), "err_whisper_no_model", "{engine}");
        let e = w.transcribe(&settings(engine, "tiny"), njob(3.0, false, false)).await.unwrap_err();
        assert_eq!(code(&e), "err_whisper_model_missing", "{engine}");
        assert!(is_setup_error(&e));
    }
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn the_wav_must_be_the_one_shape_and_between_100_ms_and_5_minutes() {
    let paths = temp_home("wav");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (loader, _loads, model) = fake_loader(canned_handler(), false);
    w.set_loader_for_test(loader);
    let s = settings("native", "tiny");
    let job_of = |wav: Vec<u8>| Job { wav, ..Default::default() };
    // not 16 kHz mono: a 44.1 kHz header is refused by the strict reader the other engines use
    let mut bad = wav(1.0);
    bad[24..28].copy_from_slice(&44_100u32.to_le_bytes());
    assert_eq!(code(&w.transcribe(&s, job_of(bad)).await.unwrap_err()), "err_audio_invalid");
    // under 0.1 s
    let e = w.transcribe(&s, job_of(wav(0.05))).await.unwrap_err();
    assert_eq!(code(&e), "err_audio_short", "{e}");
    // over the 5 minute cap (the route refuses it first; this is the front's own check)
    let e = w.transcribe(&s, job_of(wav(301.0))).await.unwrap_err();
    assert_eq!(code(&e), "err_audio_long", "{e}");
    // exactly 5 minutes is accepted
    assert!(w.transcribe(&s, job_of(wav(300.0))).await.is_ok());
    assert_eq!(model.asked.lock().unwrap().len(), 1, "the model only saw the clip that passed");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a_failing_or_panicking_model_is_an_error_and_the_front_survives() {
    let paths = temp_home("fail");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let n = Arc::new(AtomicUsize::new(0));
    let k = n.clone();
    let handler: Handler = Box::new(move |_, _, _| match k.fetch_add(1, Ordering::SeqCst) {
        0 => Err(crate::errcode::coded("err_whisper_cancelled", &[], "x")),
        1 => panic!("the model panicked"),
        _ => Ok(canned()),
    });
    w.set_loader_for_test(fake_loader(handler, false).0);
    let s = settings("native", "tiny");
    assert_eq!(code(&w.transcribe(&s, njob(2.0, false, false)).await.unwrap_err()), "err_whisper_cancelled");
    let e = w.transcribe(&s, njob(2.0, false, false)).await.unwrap_err();
    assert_eq!(code(&e), "err_whisper_native", "{e}");
    assert!(w.transcribe(&s, njob(2.0, false, false)).await.is_ok(), "the next request works");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a_request_that_is_dropped_cancels_the_work() {
    let paths = temp_home("cancel");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let started = Arc::new(AtomicBool::new(false));
    let saw_cancel = Arc::new(AtomicBool::new(false));
    let (a, b) = (started.clone(), saw_cancel.clone());
    // spins until told to stop (at most 8 s, so a defect cannot hang the suite)
    let handler: Handler = Box::new(move |_, _, cancel| {
        a.store(true, Ordering::SeqCst);
        let t = Instant::now();
        while t.elapsed() < Duration::from_secs(8) {
            if cancel() {
                b.store(true, Ordering::SeqCst);
                return Err(crate::native::whisper::cancelled());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        Ok(canned())
    });
    w.set_loader_for_test(fake_loader(handler, false).0);
    let s = settings("native", "tiny");
    let r = tokio::time::timeout(Duration::from_millis(400), w.transcribe(&s, njob(2.0, false, false))).await;
    assert!(r.is_err(), "the request was still running when it was dropped");
    assert!(started.load(Ordering::SeqCst));
    // the worker thread sees the flag soon after the future is gone
    let t = Instant::now();
    while !saw_cancel.load(Ordering::SeqCst) && t.elapsed() < Duration::from_secs(5) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(saw_cancel.load(Ordering::SeqCst), "the work was cancelled when the request was dropped");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn two_requests_run_one_after_the_other() {
    let paths = temp_home("turn");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (active, most) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (a, m) = (active.clone(), most.clone());
    let handler: Handler = Box::new(move |_, _, _| {
        let now = a.fetch_add(1, Ordering::SeqCst) + 1;
        m.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(150));
        a.fetch_sub(1, Ordering::SeqCst);
        Ok(canned())
    });
    w.set_loader_for_test(fake_loader(handler, false).0);
    let s = settings("native", "tiny");
    let (r1, r2) = tokio::join!(w.transcribe(&s, njob(2.0, false, false)), w.transcribe(&s, njob(2.0, false, false)));
    assert!(r1.is_ok() && r2.is_ok());
    assert_eq!(most.load(Ordering::SeqCst), 1, "never two transcriptions at once");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn the_built_in_model_is_released_when_idle_and_by_keep_alive_zero() {
    let paths = temp_home("idle");
    with_models(&paths, &["tiny", "base"]);
    let w = Whisper::new(paths.clone());
    let (loader, loads, _m) = fake_loader(canned_handler(), false);
    w.set_loader_for_test(loader);
    let s = settings("native", "tiny");
    w.transcribe(&s, njob(2.0, false, false)).await.unwrap();
    assert!(w.native_loaded() && w.is_running());
    // idle: not while a request is running, not before the limit, then released
    w.set_limit_for_test(Some(Duration::from_secs(60)));
    assert!(!w.stop_if_idle().await, "used a moment ago");
    w.set_last_use_for_test(Instant::now() - Duration::from_secs(120));
    w.busy.fetch_add(1, Ordering::SeqCst);
    assert!(!w.stop_if_idle().await, "a request is running");
    w.busy.fetch_sub(1, Ordering::SeqCst);
    assert!(w.stop_if_idle().await);
    assert!(!w.native_loaded() && !w.is_running(), "the memory is released");
    // the next request loads it again
    w.transcribe(&s, njob(2.0, false, false)).await.unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 2);
    // keep_alive 0: released right after the answer
    w.transcribe_keep(&s, njob(2.0, false, false), Some(crate::idle::KeepAlive::For(Duration::ZERO))).await.unwrap();
    assert!(!w.native_loaded());
    // a different model replaces the loaded one
    w.transcribe(&s, njob(2.0, false, false)).await.unwrap();
    w.transcribe(&settings("native", "base"), njob(2.0, false, false)).await.unwrap();
    assert_eq!(loads.load(Ordering::SeqCst), 4);
    assert!(w.native_loaded());
    w.stop().await;
    assert!(!w.native_loaded(), "stop releases it too");
    let _ = std::fs::remove_dir_all(&paths.home);
}

// ---------------------------------------------------------------- voice detection in front of the model (a63, ROADMAP 93)

/// 200 Hz tones at 0 to 1 s and 9 to 10 s, digital silence between them.
fn two_tones() -> Vec<u8> {
    let s: Vec<i16> = (0..160_000usize)
        .map(|i| if (16_000..144_000).contains(&i) { 0 } else { ((i as f32 * std::f32::consts::TAU * 200.0 / 16_000.0).sin() * 6000.0) as i16 })
        .collect();
    crate::transcribe::wav_of(&s)
}

/// A model that keeps the samples it was given and says one segment (one word) from the start of the last sound to 0.5 s later.
fn listening() -> (Handler, Arc<StdMutex<Vec<Vec<f32>>>>) {
    let heard = Arc::new(StdMutex::new(vec![]));
    let h = heard.clone();
    let handler: Handler = Box::new(move |x: &[f32], _: &DecodeOptions, _: &dyn Fn() -> bool| {
        h.lock().unwrap().push(x.to_vec());
        let at = x.windows(50).rposition(|w| w.iter().all(|&v| v == 0.0)).map_or(0, |i| i + 50) as f32 / 16_000.0;
        let mut s = seg(at, at + 0.5, " tone");
        s.words = vec![crate::native::whisper::align::Word { start_s: at, end_s: at + 0.5, text: " tone".into() }];
        Ok(NativeTranscript { text: "tone".into(), language: None, segments: vec![s] })
    });
    (handler, heard)
}

#[tokio::test]
async fn a63_vad_off_changes_nothing_and_on_cuts_the_silence_and_keeps_the_clock() {
    let paths = temp_home("vad");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (handler, heard) = listening();
    w.set_loader_for_test(fake_loader(handler, false).0);
    let s = settings("native", "tiny");
    let job = |vad: bool| Job { wav: two_tones(), timed: true, words: true, vad, ..Default::default() };
    let whole = crate::audio::parse_wav(&two_tones()).unwrap();
    // off: the model gets the very same samples, and its answer is the answer
    let off = w.transcribe(&s, job(false)).await.unwrap();
    assert!(heard.lock().unwrap()[0] == whole, "bit for bit the clip");
    assert_eq!(off, Transcript { text: "tone".into(), language: None, segments: vec![(9.0, 9.5, "tone".into())], words: vec![(9.0, 9.5, "tone".into())], note: None });
    // on: most of the 8 s of silence never reach the model, and the times are still those of the clip
    let on = w.transcribe(&s, job(true)).await.unwrap();
    let got = heard.lock().unwrap()[1].len();
    assert!(got > 2 * 16_000 && got < 5 * 16_000, "{got} samples");
    assert!((on.segments[0].0 - 9.0).abs() < 0.02 && (on.segments[0].1 - 9.5).abs() < 0.02, "{on:?}");
    assert_eq!((on.words[0].0, on.words[0].1, on.note), (on.segments[0].0, on.segments[0].1, None));
    // a file that is not the network's: the detector without a model takes over
    std::fs::write(paths.whisper_models_dir().join(crate::vad::MODEL.file), b"not a network").unwrap();
    assert_eq!(w.transcribe(&s, job(true)).await.unwrap(), on);
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a63_vad_a_clip_without_speech_is_an_empty_text_with_a_note_and_no_work() {
    let paths = temp_home("vadnone");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let (loader, _loads, model) = fake_loader(canned_handler(), false);
    w.set_loader_for_test(loader);
    let quiet = crate::transcribe::wav_of(&vec![0i16; 48_000]);
    let s = settings("native", "tiny");
    let t = w.transcribe(&s, Job { wav: quiet.clone(), timed: true, vad: true, ..Default::default() }).await.unwrap();
    assert_eq!(t, Transcript { text: String::new(), language: None, segments: vec![], words: vec![], note: Some(crate::vad::NO_SPEECH_NOTE) });
    assert!(model.asked.lock().unwrap().is_empty(), "the model did not run");
    // without the option the same clip goes to the model
    assert!(w.transcribe(&s, Job { wav: quiet, timed: true, ..Default::default() }).await.unwrap().text.contains("mundo"));
    let _ = std::fs::remove_dir_all(&paths.home);
}

// ---------------------------------------------------------------- against the real thing (ignored; the lead runs them)

/// First window of `ggml-tiny.bin` against whisper.cpp: segments and text token ids. `tools/compare-whisper.ps1` writes the
/// reference JSON (`{"segments":[{"start","end","text","tokens":[ids below 50257]}]}`, from `whisper-cli -ojf`).
/// `BURITI_TEST_WHISPER=<ggml-tiny.bin> BURITI_TEST_WAV=<any WAV, at most 30 s for a one-window test> BURITI_TEST_WHISPER_REF=<ref.json>
///  cargo test real_tiny_matches -- --ignored --nocapture`
#[test]
#[ignore]
fn real_tiny_matches() {
    let (Ok(model), Ok(wav_path), Ok(ref_path)) = (std::env::var("BURITI_TEST_WHISPER"), std::env::var("BURITI_TEST_WAV"), std::env::var("BURITI_TEST_WHISPER_REF")) else {
        println!("BURITI_TEST_WHISPER, BURITI_TEST_WAV and BURITI_TEST_WHISPER_REF must be set: nothing to compare");
        return;
    };
    let w = crate::native::whisper::NativeWhisper::load(std::path::Path::new(&model)).expect("load the model");
    let file = std::fs::read(&wav_path).expect("read the WAV");
    let samples: Vec<f32> = crate::wavconv::to_16k_mono(&file).expect("decode the WAV").iter().map(|&v| f32::from(v) / 32768.0).collect();
    let lang = std::env::var("BURITI_TEST_LANG").ok().filter(|l| !l.is_empty());
    let opt = DecodeOptions { language: lang, translate: false, timestamps: true, temperature: 0.0, prompt: None, max_tokens: crate::native::whisper::MAX_WINDOW_TOKENS, ..Default::default() };
    let t = w.transcribe(&samples, &opt, &|| false).expect("transcribe");
    println!("language {:?}; text: {}", t.language, t.text);
    let reference: Value = serde_json::from_slice(&std::fs::read(&ref_path).expect("read the reference")).expect("reference JSON");
    let ref_segs = reference["segments"].as_array().expect("segments");
    // only the first window (the part that does not depend on history conditioning and the fallback RNG)
    let ours: Vec<&Segment> = t.segments.iter().filter(|s| s.end_s <= 30.0 + 1e-3).collect();
    let text_ids = |ids: &[u32]| ids.iter().copied().filter(|&i| i < 50257).collect::<Vec<u32>>();
    let mut bad = Vec::new();
    for (i, (a, b)) in ours.iter().zip(ref_segs.iter().filter(|s| s["end"].as_f64().unwrap_or(99.0) <= 30.0 + 1e-3)).enumerate() {
        let want: Vec<u32> = b["tokens"].as_array().map(|v| v.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect()).unwrap_or_default();
        let (s0, e0) = (b["start"].as_f64().unwrap_or(-1.0), b["end"].as_f64().unwrap_or(-1.0));
        println!("segment {i}: ours {:.2}-{:.2} {:?}  ref {s0:.2}-{e0:.2} {:?}", a.start_s, a.end_s, a.text, b["text"].as_str().unwrap_or(""));
        if text_ids(&a.tokens) != want {
            bad.push(format!("segment {i}: token ids differ\n ours {:?}\n ref  {:?}", text_ids(&a.tokens), want));
        }
        if (f64::from(a.start_s) - s0).abs() > 0.011 || (f64::from(a.end_s) - e0).abs() > 0.011 {
            bad.push(format!("segment {i}: times differ ({:.2}-{:.2} against {s0:.2}-{e0:.2})", a.start_s, a.end_s));
        }
    }
    let n_ref = ref_segs.iter().filter(|s| s["end"].as_f64().unwrap_or(99.0) <= 30.0 + 1e-3).count();
    if ours.len() != n_ref {
        bad.push(format!("{} segments in the first window, the reference has {n_ref}", ours.len()));
    }
    assert!(bad.is_empty(), "the first window differs from whisper.cpp:\n{}", bad.join("\n"));
}

/// Diagnostic of ROADMAP item 105: transcribes a clip with the options of the environment and writes the result as JSON in the shape
/// of whisper-server's `verbose_json` (segments with start, end, text, token ids and words), so that the two can be compared.
/// `BURITI_TEST_WHISPER=<ggml .bin> BURITI_TEST_WAV=<wav> BURITI_TEST_WHISPER_OUT=<out.json>`; optional `BURITI_TEST_LANG`,
/// `BURITI_TEST_PROMPT`, `BURITI_TEST_TRANSLATE=1`, `BURITI_TEST_BEAM=<n>`, `BURITI_TEST_WORDS=1`.
/// `cargo test whisper_real_dump -- --ignored --nocapture` (one heavy job at a time).
#[test]
#[ignore]
fn whisper_real_dump() {
    let (Ok(model), Ok(wav), Ok(out)) = (std::env::var("BURITI_TEST_WHISPER"), std::env::var("BURITI_TEST_WAV"), std::env::var("BURITI_TEST_WHISPER_OUT")) else {
        println!("BURITI_TEST_WHISPER, BURITI_TEST_WAV and BURITI_TEST_WHISPER_OUT must be set: nothing to do");
        return;
    };
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let w = crate::native::whisper::NativeWhisper::load(std::path::Path::new(&model)).expect("load the model");
    let file = std::fs::read(&wav).expect("read the WAV");
    let samples: Vec<f32> = crate::wavconv::to_16k_mono(&file).expect("decode the WAV").iter().map(|&v| f32::from(v) / 32768.0).collect();
    let opt = DecodeOptions {
        language: var("BURITI_TEST_LANG"),
        translate: var("BURITI_TEST_TRANSLATE").is_some_and(|v| v == "1"),
        timestamps: true,
        temperature: 0.0,
        prompt: var("BURITI_TEST_PROMPT"),
        max_tokens: crate::native::whisper::MAX_WINDOW_TOKENS,
        word_timestamps: var("BURITI_TEST_WORDS").is_some_and(|v| v == "1"),
        beam_size: var("BURITI_TEST_BEAM").and_then(|v| v.parse().ok()).unwrap_or(0),
    };
    let started = std::time::Instant::now();
    let t = w.transcribe(&samples, &opt, &|| false).expect("transcribe");
    let seconds = started.elapsed().as_secs_f64();
    let segments: Vec<serde_json::Value> = t
        .segments
        .iter()
        .map(|s| {
            let words: Vec<serde_json::Value> = s.words.iter().map(|w| serde_json::json!({ "word": w.text, "start": w.start_s, "end": w.end_s })).collect();
            let tokens: Vec<u32> = s.tokens.iter().copied().filter(|&i| i < 50257).collect();
            serde_json::json!({ "start": s.start_s, "end": s.end_s, "text": s.text, "tokens": tokens, "words": words })
        })
        .collect();
    let doc = serde_json::json!({ "language": t.language, "text": t.text, "segments": segments, "seconds": seconds, "audio_seconds": samples.len() as f64 / 16000.0 });
    std::fs::write(&out, serde_json::to_string_pretty(&doc).unwrap()).expect("write");
    println!("{} segments in {seconds:.1} s ({:.1} s of audio): {}", t.segments.len(), samples.len() as f64 / 16000.0, t.text);
}
