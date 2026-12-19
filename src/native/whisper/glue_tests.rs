//! Tests of the glue (`mod.rs`): the whole-clip window arithmetic, the window loop with a fake model, cancel. Planted defects 20 to 26
//! (`BURITI_PLANT_A25_WHISPER`); each one must make at least one test here fail.

use super::*;
use std::cell::{Cell, RefCell};

fn seg(a: f32, b: f32, t: &str) -> Segment {
    Segment { start_s: a, end_s: b, text: t.to_string(), tokens: vec![] }
}

/// A fake model: one scripted answer per `decode` call (segments relative to the window), and a record of what it was asked.
struct Fake {
    script: Vec<Vec<Segment>>,
    calls: Cell<usize>,
    detects: Cell<usize>,
    asked: RefCell<Vec<(Option<String>, Option<String>)>>,
    detected: String,
}

impl Fake {
    fn new(script: Vec<Vec<Segment>>) -> Self {
        Fake { script, calls: Cell::new(0), detects: Cell::new(0), asked: RefCell::new(vec![]), detected: "pt".into() }
    }
}

impl WindowEngine for Fake {
    fn encode(&self, mel_window: &[f32]) -> Vec<f32> {
        assert_eq!(mel_window.len() % WINDOW, 0);
        vec![mel_window[0]]
    }
    fn detect(&self, _enc: &[f32]) -> String {
        self.detects.set(self.detects.get() + 1);
        self.detected.clone()
    }
    fn decode(&self, _enc: &[f32], opt: &DecodeOptions, _cancel: &dyn Fn() -> bool) -> Result<Vec<Segment>, String> {
        let i = self.calls.get();
        self.calls.set(i + 1);
        self.asked.borrow_mut().push((opt.language.clone(), opt.prompt.clone()));
        Ok(self.script.get(i).cloned().unwrap_or_else(|| panic!("an unexpected decode call number {}", i + 1)))
    }
}

fn opts(language: Option<&str>, temperature: f32) -> DecodeOptions {
    DecodeOptions { language: language.map(str::to_string), translate: false, timestamps: true, temperature, prompt: None, max_tokens: 220 }
}

/// 70 s of a quiet tone: 6999 frames of clip (`clip_frames`).
fn tone(seconds: usize) -> Vec<f32> {
    (0..seconds * 16_000).map(|i| ((i as f32) * 0.05).sin() * 0.1).collect()
}

/// The script used by several tests: windows end at 12 s, 28 s, 25 s and 5 s of their own time; with the advance rule the seeks are
/// 0, 1200, 4000, 6500 frames and then 7000 (past the 6999 of the clip: the loop stops).
fn script() -> Vec<Vec<Segment>> {
    vec![
        vec![seg(0.0, 6.0, " a"), seg(6.0, 12.0, " b")],
        vec![seg(0.0, 14.0, " c"), seg(14.0, 28.0, " d")],
        vec![seg(0.0, 12.0, " e"), seg(12.0, 25.0, " f")],
        vec![seg(0.0, 5.0, " g")],
    ]
}

#[test]
fn frame_counts_follow_whisper_cpp() {
    assert_eq!(clip_frames(16_000), 1 + (16_000 + 200 - 400) / 160);
    assert_eq!(clip_frames(70 * 16_000), 6999);
    assert_eq!(clip_frames(10), 1, "a clip shorter than the reflection still has one frame");
    assert_eq!(padded_frames(16_000), (16_000 + 480_000) / 160);
    assert_eq!(padded_frames(10), (201 + 480_000) / 160, "at least 201 samples count");
}

#[test]
fn the_advance_is_the_end_of_the_last_segment_clamped() {
    assert_eq!(advance_frames(Some(12.0), true), 1200);
    assert_eq!(advance_frames(Some(12.004), true), 1200, "rounded to a 10 ms frame");
    assert_eq!(advance_frames(Some(29.999), true), 3000);
    assert_eq!(advance_frames(Some(40.0), true), 3000, "never more than a window");
    assert_eq!(advance_frames(Some(0.02), true), DELTA_MIN, "never less than 100 ms: the loop always moves");
    assert_eq!(advance_frames(None, true), 3000, "a window with no segment (silence)");
    assert_eq!(advance_frames(Some(f32::NAN), true), 3000);
    assert_eq!(advance_frames(Some(12.0), false), 3000, "without timestamps the end of a segment says nothing");
}

#[test]
fn the_window_is_real_frames_then_silence_then_zeros() {
    // 1 s of clip: one stored chunk of 3000 frames, the padded signal is 3100 frames long
    let s = tone(1);
    let mel = whole_mel(&s, 80, MelBug::None).unwrap();
    assert_eq!((mel.n_frames, mel.n_mel), (3000, 80));
    assert_eq!(mel.n_org, clip_frames(s.len()));
    // window at 0: exactly the stored frames
    let w0 = mel.window(0);
    assert_eq!(w0.len(), 80 * 3000);
    for (m, t) in [(0, 0), (5, 77), (79, 2999)] {
        assert_eq!(w0[m * 3000 + t], mel.raw(m, t));
    }
    // window at 1000: frames 1000..3000 real (2000), then 100 frames of silence (the padded signal ends at 3100), then zeros
    let w = mel.window(1000);
    for m in [0usize, 40, 79] {
        assert_eq!(w[m * 3000], mel.raw(m, 1000), "the window starts at seek, not at 0");
        assert_eq!(w[m * 3000 + 1999], mel.raw(m, 2999));
        assert!((w[m * 3000 + 2000] - mel.silence_value()).abs() < 1e-6, "silence right after the stored frames");
        assert!((w[m * 3000 + 2099] - mel.silence_value()).abs() < 1e-6);
        assert_eq!(w[m * 3000 + 2100], 0.0, "zeros past the padded signal");
        assert_eq!(w[m * 3000 + 2999], 0.0);
    }
    // the silence value is what the stored padding frames hold (the mel code floors them the same way)
    assert!((mel.silence_value() - mel.raw(3, 2999)).abs() < 1e-4, "{} vs {}", mel.silence_value(), mel.raw(3, 2999));
}

#[test]
fn a_long_clip_stores_several_chunks_as_one_array() {
    let s = tone(70);
    let mel = whole_mel(&s, 80, MelBug::None).unwrap();
    assert_eq!(mel.n_frames, 3 * 3000);
    let once = log_mel(&s, 80, MelBug::None).unwrap();
    // the frames of the second chunk follow the first in the same band row
    assert_eq!(mel.raw(7, 3000 + 5), once.chunks[1][7 * 3000 + 5]);
    assert_eq!(mel.raw(7, 2999), once.chunks[0][7 * 3000 + 2999]);
    let w = mel.window(2990);
    assert_eq!(w[7 * 3000 + 10], once.chunks[1][7 * 3000], "a window may straddle two chunks");
}

#[test]
fn windows_advance_to_the_end_of_the_last_segment_and_times_are_from_the_clip_start() {
    let s = tone(70);
    let mel = whole_mel(&s, 80, MelBug::None).unwrap();
    let f = Fake::new(script());
    let t = drive(&f, &mel, &opts(Some("pt"), 0.0), &|| false).unwrap();
    assert_eq!(f.calls.get(), 4, "seeks 0, 1200, 4000, 6500");
    let starts: Vec<f32> = t.segments.iter().map(|s| s.start_s).collect();
    // window starts at 0 s, 12 s, 40 s, 65 s plus each segment's own time
    assert_eq!(starts, vec![0.0, 6.0, 12.0, 26.0, 40.0, 52.0, 65.0]);
    assert_eq!(t.segments.last().unwrap().end_s, 70.0);
    assert_eq!(t.text, "a b c d e f g");
    assert_eq!(t.language.as_deref(), Some("pt"));
}

#[test]
fn the_language_is_detected_once_and_fixed_for_the_file() {
    let s = tone(70);
    let mel = whole_mel(&s, 80, MelBug::None).unwrap();
    let f = Fake::new(script());
    let t = drive(&f, &mel, &opts(None, 0.0), &|| false).unwrap();
    assert_eq!(f.detects.get(), 1, "detection runs on the first window only");
    assert!(f.asked.borrow().iter().all(|(l, _)| l.as_deref() == Some("pt")), "{:?}", f.asked.borrow());
    assert_eq!(t.language.as_deref(), Some("pt"));
    // a language given by the user is never detected; "auto" means none
    let f = Fake::new(script());
    drive(&f, &mel, &opts(Some("en"), 0.0), &|| false).unwrap();
    assert_eq!(f.detects.get(), 0);
    assert!(f.asked.borrow().iter().all(|(l, _)| l.as_deref() == Some("en")));
    let f = Fake::new(script());
    drive(&f, &mel, &opts(Some("auto"), 0.0), &|| false).unwrap();
    assert_eq!(f.detects.get(), 1);
}

#[test]
fn the_previous_text_is_the_prompt_only_when_cool_and_not_in_the_last_5_seconds() {
    let s = tone(70);
    let mel = whole_mel(&s, 80, MelBug::None).unwrap();
    let f = Fake::new(script());
    drive(&f, &mel, &opts(Some("pt"), 0.0), &|| false).unwrap();
    let prompts: Vec<Option<String>> = f.asked.borrow().iter().map(|(_, p)| p.clone()).collect();
    assert_eq!(prompts, vec![None, Some("a b".into()), Some("c d".into()), None], "the 4th window starts at 6500 + 500 >= 6999: no history");
    // a warm temperature drops the history
    let f = Fake::new(script());
    drive(&f, &mel, &opts(Some("pt"), 0.6), &|| false).unwrap();
    assert!(f.asked.borrow().iter().all(|(_, p)| p.is_none()));
    // the user's prompt is only for the first window
    let f = Fake::new(vec![vec![seg(0.0, 29.999, " x")], vec![seg(0.0, 29.999, " y")], vec![seg(0.0, 29.999, " z")]]);
    let mut o = opts(Some("pt"), 0.8);
    o.prompt = Some("names".into());
    drive(&f, &mel, &o, &|| false).unwrap();
    let prompts: Vec<Option<String>> = f.asked.borrow().iter().map(|(_, p)| p.clone()).collect();
    assert_eq!(prompts, vec![Some("names".into()), None, None]);
}

#[test]
fn a_silent_window_gives_no_segment_and_moves_a_whole_window() {
    // 40 s: 3999 frames of clip. Window 1 is silent (advance 3000), window 2 starts at 30 s and ends at 10 s of its own time (+1000: done)
    let mel = whole_mel(&tone(40), 80, MelBug::None).unwrap();
    assert_eq!(mel.n_org, 3999);
    let f = Fake::new(vec![vec![], vec![seg(0.0, 10.0, " end")]]);
    let t = drive(&f, &mel, &opts(Some("pt"), 0.0), &|| false).unwrap();
    assert_eq!(f.calls.get(), 2);
    assert_eq!(t.segments.len(), 1);
    assert_eq!((t.segments[0].start_s, t.segments[0].end_s), (30.0, 40.0), "the silent window is skipped, times continue from the clip start");
    assert!(f.asked.borrow()[1].1.is_none(), "no text before it: no history");
}

#[test]
fn cancel_is_looked_at_between_windows() {
    let s = tone(70);
    let mel = whole_mel(&s, 80, MelBug::None).unwrap();
    let f = Fake::new(script());
    let calls = &f.calls;
    let e = drive(&f, &mel, &opts(Some("pt"), 0.0), &|| calls.get() >= 1).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_whisper_cancelled"));
    assert_eq!(f.calls.get(), 1, "stopped before the second window");
    // cancelled before the first window: nothing decoded
    let f = Fake::new(script());
    assert!(drive(&f, &mel, &opts(Some("pt"), 0.0), &|| true).is_err());
    assert_eq!(f.calls.get(), 0);
}

#[test]
fn a_decoder_error_stops_the_loop_with_that_error() {
    struct Bad;
    impl WindowEngine for Bad {
        fn encode(&self, _m: &[f32]) -> Vec<f32> {
            vec![]
        }
        fn detect(&self, _e: &[f32]) -> String {
            "en".into()
        }
        fn decode(&self, _e: &[f32], _o: &DecodeOptions, _c: &dyn Fn() -> bool) -> Result<Vec<Segment>, String> {
            Err("boom".into())
        }
    }
    let mel = whole_mel(&tone(3), 80, MelBug::None).unwrap();
    assert_eq!(drive(&Bad, &mel, &opts(None, 0.0), &|| false).unwrap_err(), "boom");
}

#[test]
fn clips_under_100_ms_of_frames_decode_nothing() {
    // 0.1 s is 1 + (1600 + 200 - 400) / 160 = 9 frames: under DELTA_MIN, the loop never starts (the route refuses it earlier)
    let mel = whole_mel(&tone(1)[..1600], 80, MelBug::None).unwrap();
    assert_eq!(mel.n_org, 9);
    let f = Fake::new(vec![]);
    let t = drive(&f, &mel, &opts(Some("en"), 0.0), &|| false).unwrap();
    assert!(t.segments.is_empty() && t.text.is_empty());
    assert_eq!(f.calls.get(), 0);
}

/// The micro-benchmark of the lead: encoder and decoder time of one 30 s window of a real model. Prints numbers, asserts nothing.
/// `BURITI_TEST_WHISPER=<ggml .bin> cargo test whisper_bench_window -- --ignored --nocapture` (one heavy job at a time).
#[test]
#[ignore]
fn whisper_bench_window() {
    let Ok(path) = std::env::var("BURITI_TEST_WHISPER") else {
        println!("BURITI_TEST_WHISPER is not set: nothing to measure");
        return;
    };
    let t = std::time::Instant::now();
    let w = NativeWhisper::load(std::path::Path::new(&path)).expect("load");
    println!("load: {:.2} s ({} mel bands, vocabulary {})", t.elapsed().as_secs_f64(), w.hparams().n_mels, w.hparams().n_vocab);
    let samples = tone(30);
    let t = std::time::Instant::now();
    let mel = whole_mel(&samples, w.hparams().n_mels, MelBug::None).unwrap();
    println!("mel of 30 s: {:.3} s", t.elapsed().as_secs_f64());
    let window = mel.window(0);
    for round in 0..3 {
        let (enc, dec) = w.bench_window(&window, 20);
        println!("round {round}: encoder {:.2} s per 30 s window; decoder prompt of 3 tokens plus 20 steps {:.3} s", enc.as_secs_f64(), dec.as_secs_f64());
    }
}

/// Statistics of the mel window and of the encoder output of a real model, written as JSON for `tools/compare-whisper-stats.js`
/// (the reference numbers come from whisper.cpp; see REPORT). `real_tiny_matches` (token ids against whisper.cpp) is in
/// `src/whisper/native_tests.rs`.
/// `BURITI_TEST_WHISPER=<ggml .bin> BURITI_TEST_WAV=<wav> BURITI_TEST_WHISPER_OUT=<out.json> cargo test whisper_real_stats -- --ignored --nocapture`
#[test]
#[ignore]
fn whisper_real_stats() {
    let (Ok(model), Ok(wav), Ok(out)) = (std::env::var("BURITI_TEST_WHISPER"), std::env::var("BURITI_TEST_WAV"), std::env::var("BURITI_TEST_WHISPER_OUT")) else {
        println!("BURITI_TEST_WHISPER, BURITI_TEST_WAV and BURITI_TEST_WHISPER_OUT must be set: nothing to measure");
        return;
    };
    let w = NativeWhisper::load(std::path::Path::new(&model)).expect("load");
    let file = std::fs::read(&wav).expect("read the WAV");
    let samples: Vec<f32> = crate::wavconv::to_16k_mono(&file).expect("decode").iter().map(|&v| f32::from(v) / 32768.0).collect();
    let mel = whole_mel(&samples, w.hparams().n_mels, MelBug::None).unwrap();
    // the file's own filters against the ones the mel code builds (expected below 1e-6 like the 128-band case; not measured)
    let ours = super::super::audio::mel::mel_filters(w.hparams().n_mels, MelBug::None);
    let worst = ours.iter().zip(w.bin.mel_filters.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    println!("largest difference between the file's mel filters and the computed ones: {worst:.3e}");
    let window = mel.window(0);
    let enc = w.enc.encode(&window);
    let stats = |v: &[f32]| {
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = v.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / n;
        serde_json::json!({ "n": v.len(), "mean": mean, "std": var.sqrt(), "min": v.iter().copied().fold(f32::MAX, f32::min), "max": v.iter().copied().fold(f32::MIN, f32::max) })
    };
    let doc = serde_json::json!({ "mel": stats(&window), "encoder": stats(&enc), "filters_max_diff": worst });
    std::fs::write(&out, serde_json::to_string_pretty(&doc).unwrap()).expect("write");
    println!("{doc}");
}
