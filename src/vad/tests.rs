//! The rules, the times, the detector without a model, and the run on a real recording (ignored; the lead runs it). The network is in
//! `silero_tests.rs`, the way through the Whisper front in `whisper/native_tests.rs`, the route in `api_http_tests.rs`.

use super::{silero_tests::Rng, *};
use crate::native::whisper::{align::Word, decode::Segment};

const P: Params = Params { on: 0.5, off: 0.3, min_speech: 2 * FRAME, min_silence: 10 * FRAME, pad: 2 * FRAME };

fn f(a: usize, b: usize, sa: usize, sb: usize) -> Piece {
    Piece { start: a * FRAME, end: b * FRAME, speech_start: sa * FRAME, speech_end: sb * FRAME }
}

/// Scores from (frames, score) runs.
fn runs(list: &[(usize, f32)]) -> Vec<f32> {
    list.iter().flat_map(|&(n, s)| vec![s; n]).collect()
}

#[test]
fn a63_vad_only_long_silence_is_cut_and_the_margins_stay() {
    // a pause of 9 frames stays inside the piece, one of 12 ends it
    let s = runs(&[(20, 0.0), (5, 0.9), (9, 0.0), (5, 0.9), (12, 0.0), (4, 0.9), (30, 0.0)]);
    assert_eq!(pieces_of(&s, s.len() * FRAME, &P), vec![f(18, 41, 20, 39), f(49, 57, 51, 55)]);
    // speech up to the end of the clip, whose last frame is not whole
    let s = runs(&[(20, 0.0), (5, 0.9)]);
    let n = 24 * FRAME + 100;
    assert_eq!(pieces_of(&s, n, &P), vec![Piece { start: 18 * FRAME, end: n, speech_start: 20 * FRAME, speech_end: n }]);
    // speech from the first frame
    let s = runs(&[(5, 0.9), (30, 0.0)]);
    assert_eq!(pieces_of(&s, s.len() * FRAME, &P), vec![f(0, 7, 0, 5)]);
    assert!(pieces_of(&runs(&[(50, 0.1)]), 50 * FRAME, &P).is_empty());
    assert!(pieces_of(&[], 0, &P).is_empty());
}

#[test]
fn a63_vad_doubtful_frames_belong_to_the_speech_next_to_them() {
    // 0.4 is under `on` and over `off`: alone it is nothing, before and after speech it is part of it
    assert!(pieces_of(&runs(&[(50, 0.4)]), 50 * FRAME, &P).is_empty());
    let s = runs(&[(20, 0.0), (4, 0.4), (3, 0.9), (15, 0.4), (30, 0.0)]);
    assert_eq!(pieces_of(&s, s.len() * FRAME, &P), vec![f(18, 44, 20, 42)]);
    // one frame alone is a click for these rules, and speech for rules that drop nothing
    let s = runs(&[(20, 0.0), (1, 0.9), (20, 0.0)]);
    assert!(pieces_of(&s, s.len() * FRAME, &P).is_empty());
    assert_eq!(pieces_of(&s, s.len() * FRAME, &Params { min_speech: 0, ..P }), vec![f(18, 23, 20, 21)]);
    // a score that is not a number is kept
    let s = runs(&[(20, 0.0), (3, f32::NAN), (20, 0.0)]);
    assert_eq!(pieces_of(&s, s.len() * FRAME, &P).len(), 1);
    // margins that meet make one piece
    let wide = Params { pad: 6 * FRAME, ..P };
    let s = runs(&[(10, 0.0), (3, 0.9), (11, 0.0), (3, 0.9), (10, 0.0)]);
    assert_eq!(pieces_of(&s, s.len() * FRAME, &wide), vec![f(4, 33, 10, 27)]);
}

#[test]
fn a63_vad_no_frame_of_speech_is_ever_lost() {
    let mut rng = Rng(11);
    for round in 0..300 {
        let mut s: Vec<f32> = Vec::new();
        for _ in 0..12 {
            let level = [0.05, 0.2, 0.4, 0.95][((rng.next() + 1.0) * 2.0) as usize % 4];
            s.extend(vec![level; 1 + ((rng.next() + 1.0) * 12.0) as usize]);
        }
        let n = s.len() * FRAME - 37;
        let p = Params { min_speech: 0, ..P };
        let got = pieces_of(&s, n, &p);
        for (i, _) in s.iter().enumerate().filter(|(_, v)| **v >= p.on) {
            let (a, b) = (i * FRAME, ((i + 1) * FRAME).min(n));
            assert!(got.iter().any(|q| q.start <= a && b <= q.end), "round {round}: frame {i} of {s:?} is lost in {got:?}");
        }
        assert!(got.windows(2).all(|w| w[0].end < w[1].start) && got.iter().all(|q| q.start <= q.speech_start && q.speech_end <= q.end && q.end <= n));
    }
}

#[test]
fn a63_vad_a_small_saving_leaves_the_clip_alone() {
    let second = 16_000;
    let piece = |a: usize, b: usize| Piece { start: a, end: b, speech_start: a, speech_end: b };
    assert_eq!(plan(vec![], 5 * second), Plan::Silent);
    assert_eq!(plan(vec![piece(0, 5 * second)], 5 * second), Plan::Whole);
    assert_eq!(plan(vec![piece(0, 2 * second), piece(2 * second + 15_999, 5 * second)], 5 * second), Plan::Whole);
    assert!(matches!(plan(vec![piece(0, 2 * second), piece(3 * second, 5 * second)], 5 * second), Plan::Cut(_)));
}

/// Two pieces: 10 s to 14 s (speech 11 to 13) and 30 s to 35 s (speech 31 to 34). In the joined audio the joint is at 4 s.
fn two() -> TimeMap {
    let s = |v: usize| v * 16_000;
    TimeMap::new(vec![Piece { start: s(10), end: s(14), speech_start: s(11), speech_end: s(13) }, Piece { start: s(30), end: s(35), speech_start: s(31), speech_end: s(34) }])
}

#[test]
fn a63_vad_times_go_back_to_the_clip() {
    let m = two();
    let clip: Vec<f32> = (0..40 * 16_000).map(|i| i as f32).collect();
    let j = m.join(&clip);
    assert_eq!((j.len(), j[0], j[64_000 - 1], j[64_000]), (9 * 16_000, 160_000.0, 223_999.0, 480_000.0));
    // inside a piece: its own shift
    assert_eq!(m.range(1.0, 2.5), (11.0, 12.5));
    assert_eq!(m.range(5.5, 8.0), (31.5, 34.0));
    // speech on both sides of the joint covers the silence that was cut
    assert_eq!(m.range(2.0, 6.0), (12.0, 32.0));
    // it ends exactly at the joint, or a little after it (the margin before the next speech): it ended with the first piece
    assert_eq!(m.range(1.0, 4.0), (11.0, 14.0));
    assert_eq!(m.range(1.0, 4.6), (11.0, 14.0));
    // it starts at the joint, or a little before it (the margin after the speech): it starts with the second piece
    assert_eq!(m.range(4.0, 7.0), (30.0, 33.0));
    assert_eq!(m.range(3.5, 7.0), (30.0, 33.0));
    // a sliver of the speech before the joint, or after it, does not pull the stretch over the cut silence
    let (p, t) = (&m.pieces()[0], |s: usize| s as f64 / 16_000.0);
    let end = t(p.speech_end - p.start);
    assert_eq!(m.range(end - 0.1, 7.0), (30.0, 33.0));
    assert_eq!(m.range(end - 0.5, 7.0), (t(p.speech_end) - 0.5, 33.0));
    // only margins: it stays where it starts, never backwards
    assert_eq!(m.range(3.5, 4.5), (13.5, 14.0));
    assert_eq!(m.range(3.2, 3.6), (13.2, 13.6));
    // past the ends
    assert_eq!(m.range(8.0, 99.0), (33.0 + 1.0, 35.0));
    // stretches in order stay in order
    let mut rng = Rng(5);
    for _ in 0..500 {
        let mut t: Vec<f64> = (0..8).map(|_| f64::from(rng.next() + 1.0) * 4.5).collect();
        t.sort_by(f64::total_cmp);
        let got: Vec<(f64, f64)> = t.windows(2).map(|w| m.range(w[0], w[1])).collect();
        assert!(got.iter().all(|r| r.0 <= r.1) && got.windows(2).all(|w| w[0].1 <= w[1].0), "{t:?} -> {got:?}");
    }
}

#[test]
fn a63_vad_segments_and_words_are_moved_and_stay_inside() {
    let seg = |a: f32, b: f32, words: Vec<(f32, f32)>| Segment { start_s: a, end_s: b, text: " x".into(), words: words.into_iter().map(|(a, b)| Word { start_s: a, end_s: b, text: " w".into() }).collect(), ..Default::default() };
    let mut t = Transcript { text: " x".into(), language: Some("pt".into()), segments: vec![seg(1.0, 3.5, vec![(1.0, 1.5), (2.0, 3.25)]), seg(3.5, 9.0, vec![(3.5, 3.75), (5.0, 9.0)])] };
    two().remap(&mut t, 35 * 16_000 - 1600);
    let times: Vec<(f32, f32)> = t.segments.iter().map(|s| (s.start_s, s.end_s)).collect();
    assert_eq!(times, vec![(11.0, 13.5), (30.0, 34.9)], "and nothing ends after the clip");
    let words: Vec<(f32, f32)> = t.segments.iter().flat_map(|s| s.words.iter().map(|w| (w.start_s, w.end_s))).collect();
    // the first word of the second segment lies in the margin of the first piece: moved to the start of its segment
    assert_eq!(words, vec![(11.0, 11.5), (12.0, 13.25), (30.0, 30.0), (31.0, 34.9)]);
}

// ------------------------------------------------------------------ the detector without a model

fn noise(rng: &mut Rng, seconds: f64, amplitude: f32) -> Vec<f32> {
    (0..(seconds * 16_000.0) as usize).map(|_| rng.next() * amplitude).collect()
}

/// A stand-in for a voice: ten harmonics of 140 Hz, each of `amplitude`, with the slow swing of syllables (`swing` 0 = steady).
fn voice(seconds: f64, amplitude: f32, swing: f32) -> Vec<f32> {
    (0..(seconds * 16_000.0) as usize)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            let env = 1.0 - swing * (0.5 + 0.5 * (std::f32::consts::TAU * 4.0 * t).cos());
            env * amplitude * (1..=10).map(|k| (std::f32::consts::TAU * 140.0 * k as f32 * t + k as f32).sin()).sum::<f32>()
        })
        .collect()
}

fn add(a: &mut [f32], at: f64, b: &[f32]) {
    let at = (at * 16_000.0) as usize;
    for (x, y) in a[at..].iter_mut().zip(b) {
        *x += y;
    }
}

fn energy_pieces(x: &[f32]) -> Vec<Piece> {
    pieces_of(&energy::scores(x, &|| false).unwrap(), x.len(), &ENERGY_PARAMS)
}

/// Is the stretch (seconds) inside one kept piece?
fn kept(p: &[Piece], a: f64, b: f64) -> bool {
    p.iter().any(|q| q.start as f64 <= a * 16_000.0 && b * 16_000.0 <= q.end as f64)
}

#[test]
fn a63_vad_without_a_model_finds_speech_over_background_noise() {
    let mut x = noise(&mut Rng(1), 22.0, 0.002);
    add(&mut x, 5.0, &voice(3.0, 0.03, 0.9));
    add(&mut x, 16.0, &voice(2.0, 0.03, 0.9));
    let p = energy_pieces(&x);
    assert_eq!(p.len(), 2, "{p:?}");
    assert!(kept(&p, 5.0, 8.0) && kept(&p, 16.0, 18.0), "{p:?}");
    let total: usize = p.iter().map(|q| q.end - q.start).sum();
    assert!(total < 9 * 16_000, "the background is cut: {total} samples kept");
}

#[test]
fn a63_vad_without_a_model_keeps_a_voice_that_is_barely_louder_than_the_noise() {
    // noise of rms 0.00115 and a voice of rms 0.0016: together about 5 dB over the floor, under the margin; only the periodicity tells
    let mut x = noise(&mut Rng(2), 12.0, 0.002);
    add(&mut x, 4.0, &voice(3.0, 0.0016 / 2.236, 0.0));
    let p = energy_pieces(&x);
    assert!(kept(&p, 4.0, 7.0), "{p:?}");
    assert!(p.iter().map(|q| q.end - q.start).sum::<usize>() < 7 * 16_000, "{p:?}");
}

#[test]
fn a63_vad_without_a_model_follows_the_level_of_the_recording() {
    // unvoiced (whispered) speech near -50 dB in a very quiet recording (-70 dB)
    let mut rng = Rng(3);
    let mut x = noise(&mut rng, 13.0, 0.000_55);
    let whisper = noise(&mut rng, 3.0, 0.0055);
    add(&mut x, 5.0, &whisper);
    let p = energy_pieces(&x);
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(kept(&p, 5.0, 8.0), "{p:?}");
    // the same recording with a loud half: the loud half stays whole
    let mut x = noise(&mut rng, 20.0, 0.001);
    let loud = noise(&mut rng, 10.0, 0.05);
    add(&mut x, 10.0, &loud);
    assert!(kept(&energy_pieces(&x), 10.0, 20.0));
}

#[test]
fn a63_vad_without_a_model_silence_is_silence_and_a_tone_is_kept() {
    assert!(energy_pieces(&vec![0.0; 80_000]).is_empty());
    assert!(energy_pieces(&noise(&mut Rng(4), 6.0, 0.002)).is_empty(), "steady noise alone");
    // speech, digital silence, speech
    let mut x = vec![0f32; 20 * 16_000];
    add(&mut x, 1.0, &voice(2.0, 0.02, 0.9));
    add(&mut x, 15.0, &voice(2.0, 0.02, 0.9));
    let p = energy_pieces(&x);
    assert!(p.len() == 2 && kept(&p, 1.0, 3.0) && kept(&p, 15.0, 17.0), "{p:?}");
    // steady and periodic from end to end: all of it stays
    let x = voice(6.0, 0.01, 0.0);
    assert!(kept(&energy_pieces(&x), 0.0, 6.0));
    assert!(energy::scores(&x, &|| true).is_none(), "cancelled");
    assert!(energy::scores(&[], &|| false).unwrap().is_empty());
}

// ------------------------------------------------------------------ the glue and the data

#[test]
fn a63_vad_off_runs_the_same_samples_and_a_cancel_stops_it() {
    let x = vec![0f32; 48_000];
    let same = |s: &[f32]| {
        assert_eq!(s, &x[..]);
        Ok(Transcript { text: "t".into(), language: None, segments: vec![] })
    };
    let (t, none) = transcribe_with(&x, None, &|| false, &same).unwrap();
    assert_eq!((t.text.as_str(), none), ("t", false));
    let missing = Path::new("no-such-folder").join(MODEL.file);
    let (t, none) = transcribe_with(&x, Some(&missing), &|| false, &|_| panic!("nothing to transcribe")).unwrap();
    assert_eq!((t.text.as_str(), t.segments.len(), none), ("", 0, true));
    let e = transcribe_with(&x, Some(&missing), &|| true, &same).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_whisper_cancelled"));
}

#[test]
fn a63_vad_the_file_row_and_the_setting() {
    assert_eq!(MODEL.sha256.len(), 64);
    assert!(MODEL.sha256.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()));
    assert!(MODEL.url.starts_with("https://huggingface.co/ggml-org/whisper-vad/") && MODEL.url.ends_with(MODEL.file));
    assert!(crate::whisper::models::find(MODEL.id).is_none(), "never offered as a Whisper model");
    assert!(NO_SPEECH_NOTE.is_ascii(), "it goes in a header");
    let s: crate::config::Settings = serde_json::from_str("{}").unwrap();
    assert!(!s.whisper_vad, "off by default");
    use crate::transcribe::wants_vad;
    assert_eq!([wants_vad(None, false), wants_vad(None, true), wants_vad(Some(true), false), wants_vad(Some(false), true)], [false, true, true, false]);
}

/// A real recording: what each detector keeps and the transcripts without and with the filter.
/// `BURITI_TEST_WHISPER=<ggml .bin> BURITI_TEST_WAV=<any WAV up to 5 min> [BURITI_TEST_VAD=<ggml-silero-v6.2.0.bin>] [BURITI_TEST_LANG=pt]
///  cargo test a63_vad_real_recording -- --ignored --nocapture` (one heavy job at a time). Without BURITI_TEST_WHISPER only the pieces are printed.
#[test]
#[ignore]
fn a63_vad_real_recording() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(wav) = var("BURITI_TEST_WAV") else {
        println!("BURITI_TEST_WAV is not set: nothing to do");
        return;
    };
    let file = std::fs::read(&wav).expect("read the WAV");
    let x: Vec<f32> = crate::wavconv::to_16k_mono(&file).expect("decode the WAV").iter().map(|&v| f32::from(v) / 32768.0).collect();
    let sec = |n: usize| n as f64 / 16_000.0;
    let vad = var("BURITI_TEST_VAD").map(std::path::PathBuf::from);
    let mut detectors = vec![Detector::Energy];
    if let Some(p) = &vad {
        let d = Detector::open(p);
        assert_eq!(d.name(), "silero", "the file in BURITI_TEST_VAD was not read");
        detectors.push(d);
    }
    for d in &detectors {
        let started = std::time::Instant::now();
        let scores = d.scores(&x, &|| false).unwrap();
        let took = started.elapsed().as_secs_f64();
        let p = pieces_of(&scores, x.len(), &d.params());
        let kept: usize = p.iter().map(|q| q.end - q.start).sum();
        println!("[{}] {:.1} s of audio looked at in {took:.2} s: {} pieces, {:.1} s kept, {:.1} s cut", d.name(), sec(x.len()), p.len(), sec(kept), sec(x.len() - kept));
        for q in &p {
            println!("    {:8.2} - {:8.2}   (speech {:.2} - {:.2})", sec(q.start), sec(q.end), sec(q.speech_start), sec(q.speech_end));
        }
        if matches!(plan(p, x.len()), Plan::Whole) {
            println!("    (less than 1 s to cut: the clip would go to Whisper whole)");
        }
    }
    let Some(model) = var("BURITI_TEST_WHISPER") else { return };
    let w = crate::native::whisper::NativeWhisper::load(Path::new(&model)).expect("load the model");
    let opt = crate::native::whisper::decode::DecodeOptions { language: var("BURITI_TEST_LANG"), timestamps: true, max_tokens: crate::native::whisper::MAX_WINDOW_TOKENS, ..Default::default() };
    let missing = Path::new("no-such-folder").join(MODEL.file);
    let mut ways = vec![("without the filter", None), ("energy", Some(missing.as_path()))];
    if let Some(p) = &vad {
        ways.push(("silero", Some(p.as_path())));
    }
    for (name, file) in ways {
        let started = std::time::Instant::now();
        let (t, none) = transcribe_with(&x, file, &|| false, &|s| w.transcribe(s, &opt, &|| false)).expect("transcribe");
        println!("\n== {name}: {:.1} s of work, {} segments, language {:?}{}", started.elapsed().as_secs_f64(), t.segments.len(), t.language, if none { ", NO SPEECH" } else { "" });
        for s in &t.segments {
            println!("    {:8.2} - {:8.2} {}", s.start_s, s.end_s, s.text);
        }
        assert!(t.segments.iter().all(|s| s.start_s <= s.end_s && f64::from(s.end_s) <= sec(x.len()) + 0.01), "{name}: a time is outside the clip");
    }
}
