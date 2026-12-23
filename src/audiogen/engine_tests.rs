//! Tests of the synthesis engine with a FAKE graph (`FakeRunner`) and a fake front end (`FakeFront`), so everything around the
//! graph is tested without the interpreter: the padding of the ids, the style row, the chunking, the trimming and the fades,
//! the gaps, the speed, the cancel flag, the errors and the order of the pieces. The fake graph gives each token a duration
//! (`fake_dur`) and a flat wave of 0.5 with exactly 600 samples per frame, which is the contract of the real graph.
//!
//! Planted defects (`BURITI_PLANT_A40_TTS=<n>`; run with the filter `a40_tts_`): the table `PLANTS` below says what each one
//! breaks and which check catches it; the last test flips every one of them in its own thread and demands that the check fails.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::engine::{finish_chunk, fnv64, gender_of, pack_chunks, voice_infos, wrap_phonemes, AudioModel, RunOut, Runner, StreamEvent, GAP_SECONDS, MAX_PHON, MAX_TEXT_CHARS, PARAGRAPH_GAP_SECONDS, SAMPLES_PER_FRAME};
use super::front::FrontEnd;
use super::npy_tests::{tmp_dir, voice_with_rows};
use super::types::{Audio, SpeakRequest, VoiceInfo};
use super::vocab_tests::test_vocab;
use super::voices::VoiceSet;

// ------------------------------------------------------------------------------------------------ fakes

/// A front end that "phonemizes" a sentence into its own lower-case text (the test vocabulary knows a-z, the space and the
/// punctuation the splitter leaves in the text).
struct FakeFront;

impl FrontEnd for FakeFront {
    fn langs(&self) -> &'static [&'static str] {
        &["pt-BR", "pt"]
    }
    fn phonemes(&self, sentence: &str, _lang: &str) -> Result<String, String> {
        Ok(sentence.to_lowercase())
    }
}

#[derive(Clone, Debug)]
struct Call {
    ids: Vec<i64>,
    style0: f32,
    speed: f32,
    seed: u64,
}

struct FakeRunner {
    calls: Mutex<Vec<Call>>,
    /// Sets the cancel flag when this many calls have been made.
    cancel_after: Option<usize>,
    /// Added to the number of samples the graph returns (a graph that breaks the 600 samples per frame rule).
    wave_delta: i64,
    /// The first sample is not a number.
    nan: bool,
}

impl FakeRunner {
    fn new() -> Arc<FakeRunner> {
        FakeRunner::with(None, 0, false)
    }
    fn with(cancel_after: Option<usize>, wave_delta: i64, nan: bool) -> Arc<FakeRunner> {
        Arc::new(FakeRunner { calls: Mutex::new(Vec::new()), cancel_after, wave_delta, nan })
    }
    fn calls(&self) -> Vec<Call> {
        self.calls.lock().unwrap().clone()
    }
}

/// The duration in frames the fake graph gives to an input id.
fn fake_dur(id: i64) -> i64 {
    match id {
        0 => 3,
        10 => 2,
        t => 1 + (t % 2),
    }
}

impl Runner for Arc<FakeRunner> {
    fn run(&self, ids: &[i64], style: &[f32], speed: f32, seed: u64, cancel: &AtomicBool) -> Result<RunOut, String> {
        let n = {
            let mut c = self.calls.lock().unwrap();
            c.push(Call { ids: ids.to_vec(), style0: style[0], speed, seed });
            c.len()
        };
        if let Some(k) = self.cancel_after {
            if n >= k {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        let durations: Vec<i64> = ids.iter().map(|i| fake_dur(*i)).collect();
        let total: i64 = durations.iter().sum();
        let len = (total * SAMPLES_PER_FRAME as i64 + self.wave_delta).max(0) as usize;
        let mut wave = vec![0.5f32; len];
        if self.nan && !wave.is_empty() {
            wave[0] = f32::NAN;
        }
        Ok(RunOut { wave, durations })
    }
}

/// A model with two voices, `ana` (style values 1000 + row) and `bia` (2000 + row), `rows` rows each.
fn fake_model(runner: &Arc<FakeRunner>, rows: usize) -> AudioModel {
    let voices = VoiceSet::from_voices(vec![voice_with_rows("ana", rows, 1000.0), voice_with_rows("bia", rows, 2000.0)]);
    let infos = vec![
        VoiceInfo { id: "ana".into(), label: "Ana".into(), gender: "female".into() },
        VoiceInfo { id: "bia".into(), label: "Bia".into(), gender: "male".into() },
    ];
    AudioModel::from_parts("fake".into(), Box::new(runner.clone()), test_vocab(), voices, infos, Box::new(FakeFront), 24000)
}

fn req(text: &str) -> SpeakRequest {
    SpeakRequest { text: text.to_string(), voice: String::new(), speed: 1.0, lang: "pt-BR".to_string() }
}

fn quiet(_done: usize, _total: usize) {}

fn synth(m: &AudioModel, text: &str) -> Result<Audio, String> {
    m.synthesize(&req(text), &AtomicBool::new(false), &quiet)
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("(not a coded error: {e})"))
}

/// Samples of one chunk after trimming (no fades change the length): what the vendor recipe leaves of `call`.
fn chunk_len(call: &Call, first: bool) -> usize {
    let d: Vec<i64> = call.ids.iter().map(|x| fake_dur(*x)).collect();
    let total: i64 = d.iter().sum();
    let lead = if first { 0 } else { (d[0] - 1) as usize * SAMPLES_PER_FRAME };
    let trail = (d[d.len() - 1] - 1) as usize * SAMPLES_PER_FRAME;
    total as usize * SAMPLES_PER_FRAME - lead - trail
}

fn secs(s: f64) -> usize {
    (s * 24000.0).round() as usize
}

/// A sentence of 47 words of "abc" ending in a dot: 188 phoneme characters.
fn sentence188() -> String {
    format!("{}.", vec!["abc"; 47].join(" "))
}

// ------------------------------------------------------------------------------------------------ checks (also used by the plants)

/// The graph input is `[0] + phonemes + [10] + [0]` (plant 10 leaves the padding out).
fn check_engine_input_ids() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    synth(&m, "ab").unwrap();
    assert_eq!(r.calls()[0].ids, vec![0, 43, 44, 10, 0]);
}

/// The style row is `ids - 1` and stops at the last row (plant 1: `ids`).
fn check_style_row_end_to_end() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    synth(&m, "ab").unwrap();
    assert_eq!(r.calls()[0].style0, 1004.0, "5 ids use row 4 of the voice ana");
    let r2 = FakeRunner::new();
    let m2 = fake_model(&r2, 6);
    synth(&m2, "abcdefgh").unwrap();
    assert_eq!(r2.calls()[0].style0, 1005.0, "11 ids on a 6-row pack use the last row");
}

/// Chunks are at most 350 characters, small units are packed, a long unit is cut at spaces without losing a word (plant 15).
fn check_chunk_limit() {
    let u = |k: usize| vec!["ab"; k].join(" ");
    let units: Vec<(String, bool)> = (0..3).map(|_| (u(60), false)).collect();
    let chunks = pack_chunks(&units);
    assert_eq!(chunks.len(), 3, "179 + 1 + 179 characters do not fit in one chunk");
    for (c, g) in &chunks {
        assert!(c.chars().count() <= MAX_PHON, "a chunk of {} characters", c.chars().count());
        assert_eq!(*g, GAP_SECONDS);
    }
    let small = pack_chunks(&[(u(10), false), (u(10), false), (u(10), false)]);
    assert_eq!(small.len(), 1);
    assert_eq!(small[0].0, u(30));
    let long_text = vec!["abcdef"; 200].join(" ");
    let long = pack_chunks(&[(long_text.clone(), false)]);
    assert!(long.len() >= 4);
    for (c, _) in &long {
        assert!(c.chars().count() <= MAX_PHON && !c.starts_with(' ') && !c.ends_with(' '), "{c:?}");
    }
    let joined = long.iter().map(|(c, _)| c.as_str()).collect::<Vec<_>>().join(" ");
    assert_eq!(joined, long_text, "no word is lost or broken");
}

/// A paragraph end closes the chunk and has the longer gap (plant 16).
fn check_paragraph_gap() {
    let c = pack_chunks(&[("abc".to_string(), true), ("def".to_string(), false)]);
    assert_eq!(c, vec![("abc".to_string(), PARAGRAPH_GAP_SECONDS), ("def".to_string(), GAP_SECONDS)]);
    let d = pack_chunks(&[("abc".to_string(), false), ("def".to_string(), false)]);
    assert_eq!(d, vec![("abc def".to_string(), GAP_SECONDS)]);
}

/// The first chunk keeps its start, loses the end token's frames; the others also lose their start token (plant 11).
fn check_trim_lengths() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let a = synth(&m, "ab").unwrap();
    // ids [0, 43, 44, 10, 0] -> durations [3, 2, 1, 2, 3]: 11 frames, 1200 samples of end token cut
    assert_eq!(a.samples.len(), 11 * 600 - 2 * 600);
    assert_eq!(a.sample_rate, 24000);
    // the second chunk loses the start token too
    let r2 = FakeRunner::new();
    let m2 = fake_model(&r2, 510);
    let b = synth(&m2, "ab.\n\nab.").unwrap();
    let calls = r2.calls();
    assert_eq!(calls.len(), 2);
    assert_eq!(b.samples.len(), chunk_len(&calls[0], true) + secs(PARAGRAPH_GAP_SECONDS) + chunk_len(&calls[1], false));
    assert!(chunk_len(&calls[1], false) < chunk_len(&calls[0], true), "the second chunk is shorter by its start frames");
}

/// 5 ms fades at both ends, linear (plant 12).
fn check_fades() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let a = synth(&m, "ab").unwrap();
    let w = &a.samples;
    let n = w.len();
    assert_eq!(w[0], 0.0, "the audio starts from silence");
    assert_eq!(w[n - 1], 0.0, "and ends in silence");
    assert!((w[60] - 0.5 * 60.0 / 119.0).abs() < 1e-5, "{}", w[60]);
    assert!((w[119] - 0.5).abs() < 1e-6, "the fade-in is 120 samples long");
    assert!((w[n - 120] - 0.5).abs() < 1e-6, "the fade-out is 120 samples long");
    assert_eq!(w[1000], 0.5, "nothing happens in the middle");
}

/// Silence between chunks, none after the last (plant 6: one after the last too).
fn check_gap_arithmetic() {
    // three paragraphs: the long paragraph gap between chunks
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let a = synth(&m, "ab.\n\nab.\n\nab.").unwrap();
    let calls = r.calls();
    assert_eq!(calls.len(), 3, "each paragraph is a chunk");
    let g = secs(PARAGRAPH_GAP_SECONDS);
    assert_eq!(a.samples.len(), chunk_len(&calls[0], true) + g + chunk_len(&calls[1], false) + g + chunk_len(&calls[2], false));
    // three sentences of one paragraph that do not fit one chunk: the short gap of 0.15 s (3600 samples)
    let r2 = FakeRunner::new();
    let m2 = fake_model(&r2, 510);
    let text = format!("{} {} {}", sentence188(), sentence188(), sentence188());
    let b = synth(&m2, &text).unwrap();
    let c2 = r2.calls();
    assert_eq!(c2.len(), 3);
    assert_eq!(secs(GAP_SECONDS), 3600);
    assert_eq!(b.samples.len(), chunk_len(&c2[0], true) + 3600 + chunk_len(&c2[1], false) + 3600 + chunk_len(&c2[2], false));
}

/// The speed reaches the graph once, as given (plant 7: squared) and is checked against its range.
fn check_speed_passed_once() {
    for sp in [0.5f32, 1.0, 1.5, 2.0] {
        let r = FakeRunner::new();
        let m = fake_model(&r, 510);
        let mut q = req("ab");
        q.speed = sp;
        m.synthesize(&q, &AtomicBool::new(false), &quiet).unwrap();
        assert_eq!(r.calls()[0].speed, sp, "speed {sp}");
    }
    for bad in [0.49f32, 2.01, 0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let r = FakeRunner::new();
        let m = fake_model(&r, 510);
        let mut q = req("ab");
        q.speed = bad;
        let e = m.synthesize(&q, &AtomicBool::new(false), &quiet).err().expect("a speed out of range is refused");
        assert_eq!(code(&e), "err_tts_speed_range", "speed {bad}");
        assert!(r.calls().is_empty(), "the graph is not run for a refused request");
    }
}

/// A graph that breaks `len(wave) == 600 * sum(durations)` is an error (plant 8: the check is skipped).
fn check_duration_mismatch_is_error() {
    for delta in [-1i64, 1, 600, -600] {
        let r = FakeRunner::with(None, delta, false);
        let m = fake_model(&r, 510);
        let e = synth(&m, "ab").err().unwrap_or_else(|| panic!("a graph with {delta} samples of difference must be refused"));
        assert_eq!(code(&e), "err_tts_duration_mismatch", "delta {delta}");
    }
    let ok = FakeRunner::new();
    assert!(synth(&fake_model(&ok, 510), "ab").is_ok());
}

/// Every chunk of one request is spoken with the same voice (plant 9: every second chunk with another one).
fn check_same_voice_all_chunks() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    synth(&m, "ab.\n\nab.\n\nab.\n\nab.").unwrap();
    let calls = r.calls();
    assert_eq!(calls.len(), 4);
    for (i, c) in calls.iter().enumerate() {
        assert!((1000.0..2000.0).contains(&c.style0), "chunk {i} used the voice with style {}", c.style0);
    }
}

/// Unknown voices are refused; ids and labels work in any case; empty means the first (plant 18: unknown means the first).
fn check_unknown_voice() {
    let run = |voice: &str| -> Result<f32, String> {
        let r = FakeRunner::new();
        let m = fake_model(&r, 510);
        let mut q = req("ab");
        q.voice = voice.to_string();
        m.synthesize(&q, &AtomicBool::new(false), &quiet)?;
        let s = r.calls()[0].style0;
        Ok(s)
    };
    assert_eq!(code(&run("zzz").err().expect("an unknown voice is refused")), "err_tts_voice_unknown");
    assert!(run("BIA").unwrap() >= 2000.0, "an id in capitals");
    assert!(run("Bia").unwrap() >= 2000.0, "a label");
    assert!(run("  bia ").unwrap() >= 2000.0, "spaces around are ignored");
    assert!(run("").unwrap() < 2000.0, "no voice is the first one");
    assert!(run("ANA").unwrap() < 2000.0);
}

/// A cancel flag stops the work before the graph runs and between chunks (plant 19: it is ignored).
fn check_cancel() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let stop = AtomicBool::new(true);
    let e = m.synthesize(&req("ab.\n\nab."), &stop, &quiet).err().expect("a flag that is already set stops the work");
    assert_eq!(code(&e), "err_tts_cancelled");
    assert!(r.calls().is_empty(), "no graph run after a cancel");
    // the flag is set while the first chunk runs: the others do not run
    let r2 = FakeRunner::with(Some(1), 0, false);
    let m2 = fake_model(&r2, 510);
    let e2 = synth(&m2, "ab.\n\nab.\n\nab.").err().expect("cancelled in the middle");
    assert_eq!(code(&e2), "err_tts_cancelled");
    assert_eq!(r2.calls().len(), 1, "one chunk ran, then the work stopped");
}

/// Text with nothing to say is an error (plant 20: an empty result).
fn check_empty_text() {
    for t in ["", "   ", "...", "?!", "\u{1F600}", "\n\n", "123"] {
        let r = FakeRunner::new();
        let m = fake_model(&r, 510);
        let e = synth(&m, t).err().unwrap_or_else(|| panic!("{t:?} has nothing to say and must be an error"));
        assert_eq!(code(&e), "err_tts_empty_text", "{t:?}");
        assert!(r.calls().is_empty());
    }
}

// ------------------------------------------------------------------------------------------------ the tests

#[test]
fn a40_tts_the_graph_receives_the_padded_ids() {
    check_engine_input_ids();
}

#[test]
fn a40_tts_the_style_row_is_picked_by_the_id_count_end_to_end() {
    check_style_row_end_to_end();
}

#[test]
fn a40_tts_chunks_are_packed_to_350_phonemes_and_long_text_is_cut_at_spaces() {
    check_chunk_limit();
    assert_eq!(MAX_PHON, 350);
}

#[test]
fn a40_tts_wrap_cuts_at_the_last_space_before_the_limit_or_at_the_limit() {
    let t = "a".repeat(800);
    let pieces = wrap_phonemes(&t, 350);
    assert_eq!(pieces.iter().map(|p| p.chars().count()).collect::<Vec<_>>(), vec![350, 350, 100]);
    assert_eq!(wrap_phonemes("short text", 350), vec!["short text".to_string()]);
    assert!(wrap_phonemes("   ", 350).is_empty());
    // a space at index 0 of the window is not a cut (the vendor's `cut > 0`)
    let p = wrap_phonemes(&format!(" {}", "b".repeat(400)), 350);
    assert!(p.iter().all(|x| x.chars().count() <= 350));
}

#[test]
fn a40_tts_a_paragraph_end_closes_the_chunk_and_has_the_longer_gap() {
    check_paragraph_gap();
}

#[test]
fn a40_tts_the_first_chunk_keeps_its_start_and_the_end_token_is_cut() {
    check_trim_lengths();
}

#[test]
fn a40_tts_a_chunk_fades_in_and_out_over_120_samples() {
    check_fades();
    // the fade arithmetic on its own: a short chunk fades over a eighth of its length
    let w = finish_chunk(vec![1.0; 400], &[3, 1, 3], true);
    assert_eq!(w.len(), 400, "a chunk shorter than its end frames plus one frame is not trimmed");
    assert_eq!(w[0], 0.0);
    assert_eq!(w[49], 1.0, "a 400-sample chunk fades over 50 samples");
    let one = finish_chunk(vec![1.0; 8], &[1, 1, 1], true);
    assert_eq!(one[0], 0.0, "a fade of one sample is the start of the ramp");
    assert_eq!(one[7], 1.0, "and the end of the fade-out is its start");
}

#[test]
fn a40_tts_the_silence_between_chunks_is_015_seconds_and_none_follows_the_last() {
    check_gap_arithmetic();
}

#[test]
fn a40_tts_the_speed_is_given_to_the_graph_once_and_kept_in_range() {
    check_speed_passed_once();
}

#[test]
fn a40_tts_a_graph_that_breaks_the_600_samples_per_frame_rule_is_refused() {
    check_duration_mismatch_is_error();
}

#[test]
fn a40_tts_one_request_is_spoken_with_one_voice() {
    check_same_voice_all_chunks();
}

#[test]
fn a40_tts_voices_are_found_by_id_or_label_in_any_case() {
    check_unknown_voice();
}

#[test]
fn a40_tts_the_cancel_flag_stops_the_work() {
    check_cancel();
}

#[test]
fn a40_tts_text_with_nothing_to_say_is_an_error() {
    check_empty_text();
}

#[test]
fn a40_tts_a_graph_that_returns_values_that_are_not_numbers_is_refused() {
    let r = FakeRunner::with(None, 0, true);
    let m = fake_model(&r, 510);
    let e = synth(&m, "ab").err().expect("not a number in the audio");
    assert_eq!(code(&e), "err_tts_bad_audio");
}

#[test]
fn a40_tts_the_language_and_the_size_of_the_text_are_checked_first() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let mut q = req("ab");
    q.lang = "en".to_string();
    assert_eq!(code(&m.synthesize(&q, &AtomicBool::new(false), &quiet).err().unwrap()), "err_tts_lang_unsupported");
    for ok in ["pt-BR", "pt", "PT_br", " pt-br "] {
        q.lang = ok.to_string();
        assert!(m.synthesize(&q, &AtomicBool::new(false), &quiet).is_ok(), "{ok}");
    }
    let long = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(code(&synth(&m, &long).err().unwrap()), "err_tts_text_too_long");
    assert_eq!(m.supported_langs()[0], "pt-BR");
    assert_eq!(m.sample_rate(), 24000);
    assert_eq!(m.name(), "fake");
}

#[test]
fn a40_tts_symbols_the_vocabulary_does_not_know_are_counted_in_the_report() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let mut seen = Vec::new();
    let report = m.synthesize_stream(&req("ola \u{436}"), None, &AtomicBool::new(false), &mut |e| seen.push(e)).unwrap();
    assert_eq!(report.dropped_count, 1);
    assert_eq!(report.dropped, vec!['\u{436}']);
    assert_eq!((report.sentences, report.chunks), (1, 1));
}

#[test]
fn a40_tts_the_noise_seed_comes_from_the_text_unless_it_is_given() {
    let text = "ab.\n\nab.";
    let seeds = |t: &str| {
        let r = FakeRunner::new();
        let m = fake_model(&r, 510);
        synth(&m, t).unwrap();
        r.calls().iter().map(|c| c.seed).collect::<Vec<u64>>()
    };
    let a = seeds(text);
    assert_eq!(a, seeds(text), "the same request gives the same seeds");
    assert_ne!(a[0], a[1], "each chunk has its own seed");
    assert_ne!(a, seeds("cd.\n\ncd."), "another text gives other seeds");
    // a given seed: seed + the index of the chunk
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    m.synthesize_stream(&req(text), Some(7), &AtomicBool::new(false), &mut |_| {}).unwrap();
    assert_eq!(r.calls().iter().map(|c| c.seed).collect::<Vec<_>>(), vec![7, 8]);
    assert_ne!(fnv64(&[b"a", b"b"]), fnv64(&[b"ab"]), "the parts of the hash are separated");
}

#[test]
fn a40_tts_the_stream_announces_the_plan_and_its_pieces_join_into_the_whole_audio() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let text = "ab.\n\nab.\n\nab.";
    let mut events = Vec::new();
    m.synthesize_stream(&req(text), None, &AtomicBool::new(false), &mut |e| events.push(e)).unwrap();
    assert_eq!(events[0], StreamEvent::Planned { total: 3 });
    let mut joined: Vec<f32> = Vec::new();
    for (i, e) in events[1..].iter().enumerate() {
        match e {
            StreamEvent::Piece(p) => {
                assert_eq!((p.index, p.total), (i, 3));
                assert_eq!(p.audio.sample_rate, 24000);
                joined.extend_from_slice(&p.audio.samples);
            }
            other => panic!("unexpected event {other:?}"),
        }
    }
    assert_eq!(events.len(), 4);
    let whole = synth(&m, text).unwrap();
    assert_eq!(joined, whole.samples, "the pieces joined in order are the whole audio");
}

#[test]
fn a40_tts_the_progress_counts_chunks_from_zero_to_the_total() {
    let r = FakeRunner::new();
    let m = fake_model(&r, 510);
    let seen: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let progress = |d: usize, t: usize| seen.lock().unwrap().push((d, t));
    m.synthesize(&req("ab.\n\nab.\n\nab."), &AtomicBool::new(false), &progress).unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![(0, 3), (1, 3), (2, 3), (3, 3)]);
}

#[test]
fn a40_tts_voices_have_the_gender_the_model_says_and_the_list_follows_the_config() {
    assert_eq!(gender_of("Female 1"), "female");
    assert_eq!(gender_of("Male 2"), "male");
    assert_eq!(gender_of("Somber historian (female)"), "female");
    assert_eq!(gender_of("Weathered radio journalist (male)"), "male");
    assert_eq!(gender_of("A voice"), "");
    let set = VoiceSet::from_voices(vec![voice_with_rows("beatriz", 2, 0.0), voice_with_rows("camila", 2, 0.0), voice_with_rows("extra", 2, 0.0)]);
    let listed: Vec<serde_json::Value> = serde_json::from_str(
        r#"[{"key":"beatriz","name":"Beatriz","description":"Female 1"},{"key":"ghost","name":"Ghost","description":"Male 9"},{"key":"camila","name":"","description":"Male 2"}]"#,
    )
    .unwrap();
    let infos = voice_infos(&set, &listed);
    let ids: Vec<&str> = infos.iter().map(|i| i.id.as_str()).collect();
    assert_eq!(ids, vec!["beatriz", "camila", "extra"], "a listed voice that is not in the file is skipped, an unlisted one is added");
    let labels: Vec<&str> = infos.iter().map(|i| i.label.as_str()).collect();
    assert_eq!(labels, vec!["Beatriz", "Camila", "Extra"]);
    let genders: Vec<&str> = infos.iter().map(|i| i.gender.as_str()).collect();
    assert_eq!(genders, vec!["female", "male", ""]);
}

#[test]
fn a40_tts_a_model_folder_must_hold_one_graph_and_one_voices_file() {
    let dir = tmp_dir("find");
    let e = AudioModel::load(&dir).err().expect("an empty folder");
    assert!(e.contains("exactly one .onnx"), "{e}");
    std::fs::write(dir.join("a.onnx"), b"x").unwrap();
    std::fs::write(dir.join("b.onnx"), b"x").unwrap();
    let e = AudioModel::load(&dir).err().expect("two graphs");
    assert!(e.contains("exactly one .onnx"), "{e}");
    std::fs::remove_file(dir.join("b.onnx")).unwrap();
    let e = AudioModel::load(&dir).err().expect("no voices file");
    assert!(e.contains("voices_<language>.npz"), "{e}");
    // a voices file of a language that has no front end (Mandarin: the Kitten models have no Mandarin voices): refused before the graph is opened
    std::fs::write(dir.join("voices_zh.npz"), b"x").unwrap();
    let e = AudioModel::load(&dir).err().expect("Mandarin has no front end");
    assert_eq!(code(&e), "err_tts_lang_unsupported");
    // file names are looked up in the folder only
    assert!(AudioModel::load_files(&dir, "../a.onnx", "pt").is_err());
    assert!(AudioModel::load_files(&dir, "a:b.onnx", "pt").is_err());
    assert!(AudioModel::load_files(&dir, "a.onnx", "p t").is_err());
    assert!(AudioModel::load_files(&dir, "a.onnx", "").is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// The real Kitten 2 Nano on a real Portuguese sentence: needs the downloaded files (`BURITI_TEST_TTS_DIR=<folder holding
/// kitten2nano/>`), the interpreter and the Portuguese front end. Writes nothing.
#[test]
#[ignore = "needs the real Kitten 2 Nano files: set BURITI_TEST_TTS_DIR to the folder that holds kitten2nano/"]
fn a40_tts_real_kitten_nano_speaks_portuguese() {
    let Ok(dir) = std::env::var("BURITI_TEST_TTS_DIR") else {
        return;
    };
    let folder = std::path::Path::new(&dir).join("kitten2nano");
    let m = AudioModel::load_files(&folder, "kitten_tts_2_nano_pt.onnx", "pt").unwrap();
    assert_eq!(m.voices().len(), 4);
    assert_eq!(m.voices()[0].gender, "female", "the config calls the first voice Female 1");
    let mut q = req("Ol\u{e1}, mundo. Isto \u{e9} um teste.");
    q.voice = m.voices()[0].id.clone();
    let a = m.synthesize(&q, &AtomicBool::new(false), &quiet).unwrap();
    assert_eq!(a.sample_rate, 24000);
    assert!(a.samples.len() > 24000, "more than a second of audio for two short sentences, got {} samples", a.samples.len());
    assert!(a.samples.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    assert!(a.samples.iter().any(|v| v.abs() > 0.01), "not silence");
}

// ------------------------------------------------------------------------------------------------ the planted defects

/// `(id, what it breaks, the check that must fail when it is planted)`.
const PLANTS: &[(u32, &str, fn())] = &[
    (1, "the style row is the id count, not the id count minus one", super::npy_tests::check_row_index),
    (2, "dropped symbols are not counted", super::vocab_tests::check_dropped_counted),
    (3, "the data length field of the WAV is two bytes short", super::wav_tests::check_wav_lengths),
    (4, "the samples are written big-endian", super::wav_tests::check_wav_pcm_little_endian),
    (5, "samples above 1 wrap around instead of being clipped", super::wav_tests::check_wav_clipping),
    (6, "a gap of silence after the last chunk", check_gap_arithmetic),
    (7, "the speed is applied twice (squared)", check_speed_passed_once),
    (8, "the 600 samples per frame check is skipped", check_duration_mismatch_is_error),
    (9, "every second chunk is spoken with another voice", check_same_voice_all_chunks),
    (10, "the padding ids are left out", super::vocab_tests::check_token_padding),
    (11, "the first chunk loses its start like the others", check_trim_lengths),
    (12, "no fades", check_fades),
    (13, "an abbreviation such as Sr. ends a sentence", super::split_tests::check_splitter_abbreviations),
    (14, "a dot inside a number or an address ends a sentence", super::split_tests::check_splitter_dots_inside_tokens),
    (15, "chunks may be 50 characters over the limit", check_chunk_limit),
    (16, "a paragraph end does not close the chunk", check_paragraph_gap),
    (17, "an .npy with more data than its shape says is accepted", super::npy_tests::check_npy_length_checked),
    (18, "an unknown voice becomes the first voice", check_unknown_voice),
    (19, "the cancel flag is ignored", check_cancel),
    (20, "an empty text is accepted and gives an empty result", check_empty_text),
];

/// Every planted defect makes its check fail, and with none planted every check passes. The switch is per thread, so no other
/// test of the program sees a defect. Skipped when the environment variable plants one for the whole process.
#[test]
fn a40_tts_every_planted_defect_is_caught_by_its_check() {
    if std::env::var("BURITI_PLANT_A40_TTS").is_ok() {
        return;
    }
    let set = |n: u32| super::PLANT_TEST.with(|c| c.set(n));
    set(0);
    for (n, what, check) in PLANTS {
        check(); // the checks pass on the real code
        set(*n);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| check()));
        set(0);
        assert!(r.is_err(), "the planted defect {n} ({what}) was NOT caught by its check");
    }
    assert_eq!(PLANTS.len(), 20);
    let ids: Vec<u32> = PLANTS.iter().map(|p| p.0).collect();
    assert_eq!(ids, (1..=20).collect::<Vec<u32>>());
}
