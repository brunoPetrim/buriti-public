//! Tests of the Supertonic 3 pipeline (`supertonic.rs`) on a fake set of graphs and synthetic files: the text rules of the maker, the chunks, the ids, the
//! files, the noise, the flow loop, the cut and the gap of the audio, the errors. NOTHING here proves that the four real graphs give speech: the ignored
//! test at the end runs them on the real files (`BURITI_TEST_SUPERTONIC=<model folder>`).
//!
//! Planted defects of the family A43_SUPER (`BURITI_PLANT_A43_SUPER=<n>`, read once per process); each one breaks at least the tests named:
//!  1 no NFKD normalization of the text: supertonic_preprocess_follows_the_maker_rules
//!  2 no final period when the text ends without punctuation: supertonic_preprocess_follows_the_maker_rules, supertonic_one_chunk_runs_the_four_graphs_in_order
//!  3 the chunk length is not respected: supertonic_chunks_paragraphs_sentences_and_abbreviations
//!  4 the duration is MULTIPLIED by the speed: supertonic_speed_divides_the_duration
//!  5 the flow always gets step 0: supertonic_one_chunk_runs_the_four_graphs_in_order
//!  6 the audio is not cut to the duration: supertonic_one_chunk_runs_the_four_graphs_in_order, supertonic_speed_divides_the_duration
//!  7 no silence between two chunks: supertonic_two_chunks_are_joined_with_a_gap
//!  8 an unknown voice becomes the first voice: supertonic_voices_and_languages_are_checked
//!  9 Korean and Japanese use the long chunk length: supertonic_korean_and_japanese_use_short_chunks
//! 10 a cancel is ignored: supertonic_cancel_stops_between_chunks
//! 11 the seed ignores the text: supertonic_same_request_same_audio

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use super::supertonic::*;
use super::types::SpeakRequest;
use crate::onnx::types::{Tensor, TensorData};

// ------------------------------------------------------------------------------------------------ the fake graphs

#[derive(Clone, Debug)]
struct Call {
    g: Graph,
    names: Vec<String>,
    shapes: Vec<Vec<usize>>,
    /// current_step and total_step of a flow call; the first number of style_ttl
    step: Option<f32>,
    total: Option<f32>,
    style0: Option<f32>,
}

struct Fake {
    log: Mutex<Vec<Call>>,
    dur: Mutex<f32>,
    wave_nan: AtomicBool,
}

impl Fake {
    fn new(dur: f32) -> Arc<Fake> {
        Arc::new(Fake { log: Mutex::new(Vec::new()), dur: Mutex::new(dur), wave_nan: AtomicBool::new(false) })
    }
    fn calls(&self, g: Graph) -> Vec<Call> {
        self.log.lock().unwrap().iter().filter(|c| c.g == g).cloned().collect()
    }
}

struct Shared(Arc<Fake>);

impl Graphs for Shared {
    fn run(&self, g: Graph, inputs: &[(&str, Tensor)], _seed: u64, _cancel: &AtomicBool) -> Result<Vec<(String, Tensor)>, String> {
        let f = &self.0;
        let get = |n: &str| inputs.iter().find(|(k, _)| *k == n).map(|(_, t)| t);
        let scalar = |n: &str| get(n).and_then(|t| t.f32s().ok()).and_then(|v| v.first().copied());
        f.log.lock().unwrap().push(Call {
            g,
            names: inputs.iter().map(|(k, _)| k.to_string()).collect(),
            shapes: inputs.iter().map(|(_, t)| t.shape.clone()).collect(),
            step: scalar("current_step"),
            total: scalar("total_step"),
            style0: get("style_ttl").and_then(|t| t.f32s().ok()).and_then(|v| v.first().copied()),
        });
        match g {
            Graph::Duration => Ok(vec![("duration".to_string(), Tensor::of_f32(vec![1], vec![*f.dur.lock().unwrap()]))]),
            Graph::TextEncoder => {
                let t = get("text_ids").map(|t| t.shape[1]).unwrap_or(1);
                Ok(vec![("text_emb".to_string(), Tensor::of_f32(vec![1, 4, t], vec![0.5; 4 * t]))])
            }
            Graph::VectorEstimator => Ok(vec![("denoised_latent".to_string(), get("noisy_latent").unwrap().clone())]),
            Graph::Vocoder => {
                let l = get("latent").unwrap();
                let (c, n) = (l.shape[1], l.shape[2]);
                let v = l.f32s().unwrap();
                let mut w = Vec::with_capacity(n * 3072);
                for i in 0..n * 3072 {
                    w.push(if f.wave_nan.load(Ordering::Relaxed) { f32::NAN } else { v[(i / 3072).min(n - 1)] * 0.1 + 0.05 });
                }
                let _ = c;
                Ok(vec![("wav_tts".to_string(), Tensor { shape: vec![1, w.len()], data: TensorData::F32(w) })])
            }
        }
    }
}

static N: AtomicU64 = AtomicU64::new(0);

/// A model folder with the synthetic files: the config, an indexer (printable ASCII has ids, the rest is -1) and two voices (F1 starts with 1.0, M1 with 7.0).
fn folder(voices: &[&str]) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-supertonic-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    // a folder left by an earlier run with the same process id (ids are reused) may hold the graph files a test wrote: start from an empty one
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("tts.json"), r#"{"ae":{"sample_rate":44100,"base_chunk_size":512},"ttl":{"chunk_compress_factor":6,"latent_dim":24}}"#).unwrap();
    let idx: Vec<String> = (0..65536u32).map(|i| if (32..127).contains(&i) { (i - 31).to_string() } else { "-1".to_string() }).collect();
    std::fs::write(d.join("unicode_indexer.json"), format!("[{}]", idx.join(","))).unwrap();
    for v in voices {
        let first = if v.starts_with('F') { 1.0 } else { 7.0 };
        std::fs::write(
            d.join(format!("{v}.json")),
            format!(r#"{{"style_ttl":{{"dims":[1,2,3],"data":[[[{first},2,3],[4,5,6]]],"type":"float32"}},"style_dp":{{"dims":[1,2,2],"data":[[[1,2],[3,4]]],"type":"float32"}}}}"#),
        )
        .unwrap();
    }
    d
}

fn model(fake: &Arc<Fake>) -> (Supertonic, PathBuf) {
    let d = folder(&["F1", "M1"]);
    (Supertonic::from_dir_with(&d, Box::new(Shared(fake.clone()))).unwrap(), d)
}

fn req(text: &str, voice: &str, lang: &str, speed: f32) -> SpeakRequest {
    SpeakRequest { text: text.to_string(), voice: voice.to_string(), speed, lang: lang.to_string() }
}

fn speak(m: &Supertonic, r: &SpeakRequest) -> Result<super::types::Audio, String> {
    m.synthesize(r, &AtomicBool::new(false), &|_, _| {})
}

fn code_of(e: &str) -> String {
    serde_json::from_str::<serde_json::Value>(e).ok().and_then(|v| v.get("code").and_then(|c| c.as_str().map(str::to_string))).unwrap_or_default()
}

// ------------------------------------------------------------------------------------------------ the text

#[test]
fn supertonic_preprocess_follows_the_maker_rules() {
    assert_eq!(preprocess("Hello world", "en").unwrap(), "<en>Hello world.</en>");
    assert_eq!(preprocess("Hello world!", "en").unwrap(), "<en>Hello world!</en>");
    assert_eq!(preprocess("  Hello   world  ", "en").unwrap(), "<en>Hello world.</en>");
    assert_eq!(preprocess("A \u{2014} B", "en").unwrap(), "<en>A - B.</en>");
    assert_eq!(preprocess("He said \u{201c}hi\u{201d}", "en").unwrap(), "<en>He said \"hi\"</en>");
    assert_eq!(preprocess("it\u{2019}s", "en").unwrap(), "<en>it's.</en>");
    assert_eq!(preprocess("Hi \u{1F600} there \u{2665}", "en").unwrap(), "<en>Hi there.</en>");
    assert_eq!(preprocess("a_b/c|d[e]f#g", "en").unwrap(), "<en>a b c d e f g.</en>");
    assert_eq!(preprocess("mail me @ home", "en").unwrap(), "<en>mail me at home.</en>");
    assert_eq!(preprocess("e.g., this", "en").unwrap(), "<en>for example, this.</en>");
    assert_eq!(preprocess("i.e., that", "en").unwrap(), "<en>that is, that.</en>");
    assert_eq!(preprocess("Hello , world !", "en").unwrap(), "<en>Hello, world!</en>");
    assert_eq!(preprocess("say \"\"hi\"\"", "en").unwrap(), "<en>say \"hi\"</en>");
    assert_eq!(preprocess("back\\slash", "en").unwrap(), "<en>backslash.</en>");
    // a text that ends in a closing character or an ellipsis gets no period
    assert_eq!(preprocess("(see below)", "en").unwrap(), "<en>(see below)</en>");
    // NFKD turns the ellipsis character into three periods first (the maker's code does the same), so no period is added
    assert_eq!(preprocess("wait\u{2026}", "en").unwrap(), "<en>wait...</en>");
    assert_eq!(preprocess("wait...", "en").unwrap(), "<en>wait...</en>");
    assert_eq!(preprocess("\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{3002}", "ja").unwrap(), "<ja>\u{3053}\u{3093}\u{306b}\u{3061}\u{306f}\u{3002}</ja>");
    // NFKD: the accent is split off the letter (the model's indexer has the combining marks)
    assert_eq!(preprocess("caf\u{e9}", "fr").unwrap(), "<fr>cafe\u{301}.</fr>");
    // the full-width forms become the plain ones
    assert_eq!(preprocess("\u{ff21}\u{ff22}", "en").unwrap(), "<en>AB.</en>");
    // the language must be one of the 31 codes
    let e = preprocess("x", "xx").unwrap_err();
    assert_eq!(code_of(&e), "err_tts_lang_unsupported");
    assert!(preprocess("x", "na").is_err());
    assert!(preprocess("x", "EN").is_err());
}

#[test]
fn supertonic_chunks_paragraphs_sentences_and_abbreviations() {
    assert_eq!(chunk_text("One. Two. Three.", 300), vec!["One. Two. Three."]);
    assert_eq!(chunk_text("One. Two. Three.", 10), vec!["One. Two.", "Three."]);
    assert_eq!(chunk_text("A para.\n\nSecond para.", 300), vec!["A para.", "Second para."]);
    assert_eq!(chunk_text("A para.\n  \n\nSecond para.", 300), vec!["A para.", "Second para."]);
    assert_eq!(chunk_text("line one\nline two.", 300), vec!["line one\nline two."]);
    // an abbreviation does not end a sentence
    assert_eq!(chunk_text("Dr. Smith went home. He slept.", 20), vec!["Dr. Smith went home.", "He slept."]);
    assert_eq!(chunk_text("Mr. Brown and Mrs. Green left. Bye.", 31), vec!["Mr. Brown and Mrs. Green left.", "Bye."]);
    // a lone capital letter with a period does not end one either, but a word that ends in a capital does
    assert_eq!(chunk_text("F. Scott Fitzgerald wrote it. Yes.", 30), vec!["F. Scott Fitzgerald wrote it.", "Yes."]);
    assert_eq!(chunk_text("See also the CD. Then go.", 17), vec!["See also the CD.", "Then go."]);
    // question and exclamation marks end sentences
    assert_eq!(chunk_text("Really? Yes! Ok.", 8), vec!["Really?", "Yes! Ok."]);
    // a very long sentence is cut at spaces into pieces of at most 4 times the limit, no word is lost
    let words: Vec<String> = (0..80).map(|i| format!("w{i:02}")).collect();
    let long = words.join(" ");
    let cut = chunk_text(&long, 20);
    assert!(cut.len() > 1 && cut.iter().all(|c| c.chars().count() <= 80), "{cut:?}");
    assert_eq!(cut.join(" ").split_whitespace().collect::<Vec<_>>(), words.iter().map(String::as_str).collect::<Vec<_>>());
    assert!(chunk_text("   \n  ", 300).is_empty());
    assert!(chunk_text("", 300).is_empty());
    // a text that does not fit one chunk is never given whole (a sentence longer than the limit stays one chunk only up to 4 times the limit)
    let many = "Sentence number one is here. ".repeat(30);
    let packed = chunk_text(&many, 300);
    assert!(packed.len() >= 3 && packed.iter().all(|c| c.chars().count() <= 300), "{} chunks", packed.len());
}

#[test]
fn supertonic_ids_map_characters_and_mark_unknown() {
    let mut idx = vec![-1i64; 65536];
    for i in 32..127usize {
        idx[i] = i as i64 - 31;
    }
    assert_eq!(text_ids(&idx, "Ab "), vec![34, 67, 1]);
    assert_eq!(text_ids(&idx, "a\u{e9}"), vec![66, -1]);
    assert_eq!(text_ids(&idx, "\u{1F600}"), vec![-1]);
    assert!(text_ids(&idx, "").is_empty());
    assert_eq!(text_ids(&idx[..100], "a\u{3042}"), vec![66, -1]);
}

// ------------------------------------------------------------------------------------------------ the files

#[test]
fn supertonic_cfg_and_voice_files_are_checked() {
    let ok = r#"{"ae":{"sample_rate":44100,"base_chunk_size":512},"ttl":{"chunk_compress_factor":6,"latent_dim":24},"extra":1}"#;
    let c = Cfg::parse(ok).unwrap();
    assert_eq!((c.sample_rate, c.base_chunk_size, c.chunk_compress_factor, c.latent_dim), (44100, 512, 6, 24));
    assert!(Cfg::parse("{").is_err());
    assert!(Cfg::parse(r#"{"ae":{"sample_rate":44100}}"#).is_err());
    assert!(Cfg::parse(&ok.replace("44100", "5")).is_err(), "a sample rate outside the sensible range");
    assert!(Cfg::parse(&ok.replace("512", "0")).is_err());
    assert!(Cfg::parse(&ok.replace("\"latent_dim\":24", "\"latent_dim\":\"x\"")).is_err());

    let v = r#"{"style_ttl":{"dims":[1,2,3],"data":[[[1,2,3],[4,5,6]]]},"style_dp":{"dims":[1,1,2],"data":[[[7,8]]]}}"#;
    let s = Style::parse(v).unwrap();
    assert_eq!(s.ttl, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(s.dp_dims, vec![1, 1, 2]);
    assert!(Style::parse(&v.replace("[1,2,3],\"data\"", "[1,2,4],\"data\"")).is_err(), "the dims must match the numbers");
    assert!(Style::parse(&v.replace("\"dims\":[1,1,2]", "\"dims\":[2,1,1]")).is_err(), "the first dim must be 1");
    assert!(Style::parse(&v.replace("[7,8]", "[7,\"x\"]")).is_err());
    assert!(Style::parse(&v.replace("\"style_dp\"", "\"style_xx\"")).is_err());
    assert!(Style::parse("[[[[[[[1]]]]]]]").is_err());
    assert!(Style::parse(&v.replace("[[[7,8]]]", "[[[[[[7,8]]]]]]")).is_err(), "nested too deep");
}

#[test]
fn supertonic_loads_a_folder_and_lists_its_voices_in_order() {
    let fake = Fake::new(1.0);
    let d = folder(&["M1", "F1", "F3"]);
    let m = Supertonic::from_dir_with(&d, Box::new(Shared(fake.clone()))).unwrap();
    assert_eq!(m.voice_ids(), vec!["F1", "F3", "M1"], "the order of the maker's list, not the order of the files");
    assert_eq!(m.sample_rate(), 44100);
    assert!(!Supertonic::is_folder(&d), "no graph files yet");
    for f in ["duration_predictor.onnx", "vector_estimator.onnx"] {
        std::fs::write(d.join(f), b"x").unwrap();
    }
    assert!(Supertonic::is_folder(&d));
    // no voice at all, a damaged indexer, a missing config
    let none = folder(&[]);
    assert!(Supertonic::from_dir_with(&none, Box::new(Shared(fake.clone()))).is_err());
    let bad = folder(&["F1"]);
    std::fs::write(bad.join("unicode_indexer.json"), "[1,2,3]").unwrap();
    assert!(Supertonic::from_dir_with(&bad, Box::new(Shared(fake.clone()))).is_err());
    let nocfg = folder(&["F1"]);
    std::fs::remove_file(nocfg.join("tts.json")).unwrap();
    assert!(Supertonic::from_dir_with(&nocfg, Box::new(Shared(fake))).is_err());
}

#[test]
fn supertonic_noise_is_normal_and_seeded() {
    let a = normal_noise(20_000, 42);
    assert_eq!(a.len(), 20_000);
    let mean = a.iter().map(|&v| v as f64).sum::<f64>() / a.len() as f64;
    let var = a.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
    assert!(mean.abs() < 0.03, "mean {mean}");
    assert!((var - 1.0).abs() < 0.05, "variance {var}");
    assert!(a.iter().all(|v| v.is_finite()));
    assert_eq!(a, normal_noise(20_000, 42));
    assert_ne!(a, normal_noise(20_000, 43));
    assert_eq!(normal_noise(3, 1).len(), 3, "an odd count");
    assert!(normal_noise(0, 1).is_empty());
}

// ------------------------------------------------------------------------------------------------ the pipeline

#[test]
fn supertonic_one_chunk_runs_the_four_graphs_in_order() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    let a = speak(&m, &req("Hello there", "F1", "en", 1.0)).unwrap();
    // 1.0 s at 44.1 kHz, cut exactly to the duration (the vocoder returns whole frames of 3072 samples)
    assert_eq!(a.sample_rate, 44100);
    assert_eq!(a.samples.len(), 44100);
    let log = fake.log.lock().unwrap().clone();
    let order: Vec<Graph> = log.iter().map(|c| c.g).collect();
    let mut want = vec![Graph::Duration, Graph::TextEncoder];
    want.extend(std::iter::repeat(Graph::VectorEstimator).take(8));
    want.push(Graph::Vocoder);
    assert_eq!(order, want);
    // the text is wrapped and ends with a period: "<en>Hello there.</en>" is 21 characters
    assert_eq!(log[0].shapes[0], vec![1, 21]);
    assert_eq!(log[0].names, vec!["text_ids", "style_dp", "text_mask"]);
    assert_eq!(log[0].shapes[2], vec![1, 1, 21]);
    assert_eq!(log[1].names, vec!["text_ids", "style_ttl", "text_mask"]);
    // the flow: step 0 to 7, total 8, the latent of 24 * 6 channels and ceil(44100 / 3072) = 15 frames, a mask of the same length
    let flow = fake.calls(Graph::VectorEstimator);
    assert_eq!(flow[0].names, vec!["noisy_latent", "text_emb", "style_ttl", "text_mask", "latent_mask", "current_step", "total_step"]);
    assert_eq!(flow.iter().map(|c| c.step.unwrap()).collect::<Vec<_>>(), (0..8).map(|i| i as f32).collect::<Vec<_>>());
    assert!(flow.iter().all(|c| c.total == Some(8.0)));
    assert_eq!(flow[0].shapes[0], vec![1, 144, 15]);
    assert_eq!(flow[0].shapes[4], vec![1, 1, 15]);
    assert_eq!(fake.calls(Graph::Vocoder)[0].shapes[0], vec![1, 144, 15]);
}

#[test]
fn supertonic_speed_divides_the_duration() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    assert_eq!(speak(&m, &req("Hello there", "F1", "en", 2.0)).unwrap().samples.len(), 22050);
    assert_eq!(speak(&m, &req("Hello there", "F1", "en", 0.5)).unwrap().samples.len(), 88200);
    // the latent follows the shortened duration: ceil(22050 / 3072) = 8 frames
    assert_eq!(fake.calls(Graph::Vocoder)[0].shapes[0], vec![1, 144, 8]);
}

#[test]
fn supertonic_two_chunks_are_joined_with_a_gap() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    let seen = Mutex::new(Vec::new());
    let a = m.synthesize(&req("One.\n\nTwo.", "F1", "en", 1.0), &AtomicBool::new(false), &|d, t| seen.lock().unwrap().push((d, t))).unwrap();
    // 44100 + 0.3 s of silence (13230 samples) + 44100
    assert_eq!(a.samples.len(), 44100 + 13230 + 44100);
    assert!(a.samples[44100..44100 + 13230].iter().all(|&v| v == 0.0));
    assert!(a.samples[..44100].iter().all(|&v| v != 0.0));
    assert!(a.samples[44100 + 13230..].iter().all(|&v| v != 0.0));
    assert_eq!(*seen.lock().unwrap(), vec![(0, 2), (1, 2), (2, 2)]);
    assert_eq!(fake.calls(Graph::Duration).len(), 2);
}

#[test]
fn supertonic_same_request_same_audio() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    let a = speak(&m, &req("Hello there", "F1", "en", 1.0)).unwrap();
    let b = speak(&m, &req("Hello there", "F1", "en", 1.0)).unwrap();
    assert_eq!(a.samples, b.samples);
    let c = speak(&m, &req("Another text", "F1", "en", 1.0)).unwrap();
    assert_ne!(a.samples, c.samples, "another text must not give the same noise");
    let d = speak(&m, &req("Hello there", "M1", "en", 1.0)).unwrap();
    assert_ne!(a.samples, d.samples, "another voice must not give the same noise");
}

#[test]
fn supertonic_voices_and_languages_are_checked() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    // the voice: any letter case, empty = the first of the list, unknown = an error with its code
    speak(&m, &req("Hello there", "m1", "en", 1.0)).unwrap();
    assert_eq!(fake.calls(Graph::TextEncoder).last().unwrap().style0, Some(7.0), "M1 starts with 7");
    speak(&m, &req("Hello there", "", "en", 1.0)).unwrap();
    assert_eq!(fake.calls(Graph::TextEncoder).last().unwrap().style0, Some(1.0), "F1 starts with 1");
    let e = speak(&m, &req("Hello there", "Z9", "en", 1.0)).unwrap_err();
    assert_eq!(code_of(&e), "err_tts_voice_unknown");
    // languages: the code or a region of it, any case
    for l in ["en", "EN", "en-US", "pt-BR", "pt_br", "fr-CA", "vi", "uk"] {
        speak(&m, &req("Hello there", "F1", l, 1.0)).unwrap_or_else(|e| panic!("{l}: {e}"));
    }
    for l in ["zh", "xx", "", "na", "e"] {
        let e = speak(&m, &req("Hello there", "F1", l, 1.0)).unwrap_err();
        assert_eq!(code_of(&e), "err_tts_lang_unsupported", "{l}");
    }
    // the text and the speed
    assert_eq!(code_of(&speak(&m, &req("...", "F1", "en", 1.0)).unwrap_err()), "err_tts_empty_text");
    assert_eq!(code_of(&speak(&m, &req("   ", "F1", "en", 1.0)).unwrap_err()), "err_tts_empty_text");
    assert_eq!(code_of(&speak(&m, &req("Hi", "F1", "en", 0.1)).unwrap_err()), "err_tts_speed_range");
    assert_eq!(code_of(&speak(&m, &req("Hi", "F1", "en", f32::NAN)).unwrap_err()), "err_tts_speed_range");
    assert_eq!(code_of(&speak(&m, &req(&"a".repeat(50_001), "F1", "en", 1.0)).unwrap_err()), "err_tts_text_too_long");
}

#[test]
fn supertonic_korean_and_japanese_use_short_chunks() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    // two sentences of 100 characters: one chunk of 201 characters for a language that allows 300, two chunks where the limit is 120
    let s = format!("{}. {}.", "a".repeat(99), "b".repeat(99));
    speak(&m, &req(&s, "F1", "en", 1.0)).unwrap();
    assert_eq!(fake.calls(Graph::Duration).len(), 1);
    speak(&m, &req(&s, "F1", "ko", 1.0)).unwrap();
    assert_eq!(fake.calls(Graph::Duration).len(), 1 + 2);
    speak(&m, &req(&s, "F1", "ja", 1.0)).unwrap();
    assert_eq!(fake.calls(Graph::Duration).len(), 1 + 2 + 2);
}

#[test]
fn supertonic_cancel_stops_between_chunks() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    let cancel = AtomicBool::new(true);
    let e = m.synthesize(&req("One.\n\nTwo.", "F1", "en", 1.0), &cancel, &|_, _| {}).unwrap_err();
    assert_eq!(code_of(&e), "err_tts_cancelled");
    assert!(fake.calls(Graph::Vocoder).is_empty(), "nothing ran after the cancel");
}

#[test]
fn supertonic_a_wrong_graph_answer_is_an_error_not_a_panic() {
    let fake = Fake::new(1.0);
    let (m, _d) = model(&fake);
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY, 500.0] {
        *fake.dur.lock().unwrap() = bad;
        let e = speak(&m, &req("Hello there", "F1", "en", 1.0)).unwrap_err();
        assert_eq!(code_of(&e), "err_tts_duration_mismatch", "duration {bad}");
    }
    *fake.dur.lock().unwrap() = 1.0;
    fake.wave_nan.store(true, Ordering::Relaxed);
    assert_eq!(code_of(&speak(&m, &req("Hello there", "F1", "en", 1.0)).unwrap_err()), "err_tts_bad_audio");
}

// ------------------------------------------------------------------------------------------------ the real files

/// The real graphs on a sentence. Run with `BURITI_TEST_SUPERTONIC=<folder of the model, flat>` and, to keep the audio, `BURITI_TEST_SUPERTONIC_OUT=<file.wav>`:
/// `cargo test supertonic_real -- --ignored --nocapture`. It proves that the graphs run to the end and give audio that is not silent, not clipped and about as long
/// as the words need; it does NOT prove that the speech is intelligible: that is for a listener.
#[test]
#[ignore]
fn supertonic_real_graphs_speak_a_sentence() {
    let Ok(dir) = std::env::var("BURITI_TEST_SUPERTONIC") else {
        eprintln!("BURITI_TEST_SUPERTONIC is not set: skipped");
        return;
    };
    let t0 = std::time::Instant::now();
    let m = Supertonic::load(std::path::Path::new(&dir)).expect("the real model loads");
    eprintln!("loaded in {:.1} s, voices {:?}", t0.elapsed().as_secs_f32(), m.voice_ids());
    let lang = std::env::var("BURITI_TEST_SUPERTONIC_LANG").unwrap_or_else(|_| "en".to_string());
    let text = std::env::var("BURITI_TEST_SUPERTONIC_TEXT").unwrap_or_else(|_| "Hello, this is a test of the voice.".to_string());
    let t1 = std::time::Instant::now();
    let a = m.synthesize(&req(&text, "F1", &lang, 1.0), &AtomicBool::new(false), &|d, t| eprintln!("chunk {d}/{t} at {:.1} s", t1.elapsed().as_secs_f32())).expect("the real model speaks");
    let secs = a.samples.len() as f32 / a.sample_rate as f32;
    let peak = a.samples.iter().fold(0f32, |p, v| p.max(v.abs()));
    let rms = (a.samples.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.samples.len() as f64).sqrt();
    eprintln!("{secs:.2} s of audio in {:.1} s, peak {peak:.3}, rms {rms:.4}", t1.elapsed().as_secs_f32());
    assert!(a.samples.iter().all(|v| v.is_finite()));
    assert!(peak > 0.02 && peak <= 1.5, "peak {peak}");
    assert!(rms > 0.005, "rms {rms}: the audio is silent");
    assert!((0.8..30.0).contains(&secs), "{secs} s");
    if let Ok(out) = std::env::var("BURITI_TEST_SUPERTONIC_OUT") {
        std::fs::write(&out, crate::audiogen::wav::wav_bytes(&a, "supertonic test")).unwrap();
        eprintln!("wrote {out}");
    }
}
