//! Tests of Qwen3-ASR on tiny synthetic files, against the f64 code of `reference.rs`, and one ignored test on the real files.

use super::{
    encoder::{tokens_for, Projector},
    mel::{log_mel, split_with, Mel},
    reference::{self as naive, id, Kit, LN, M, N_MEL},
    *,
};
use crate::errcode::code_of;

const GO: &dyn Fn() -> bool = &|| false;
const TAG: &str = text::TAG;

/// The model that writes `words` after the start of its answer, then stops.
fn talker(words: &[&str]) -> Qwen3Asr {
    let chain: Vec<u32> = ["\n"].iter().chain(words).chain(&["<|im_end|>"]).map(|t| id(t)).collect();
    build(Kit::new(3), Some(&chain))
}

fn build(kit: Kit, says: Option<&[u32]>) -> Qwen3Asr {
    Qwen3Asr::from_parts(Model::from_gguf(naive::text_model(says), false).unwrap(), Projector::from_gguf(kit.gguf()).unwrap()).unwrap()
}

/// Never silent, and loud at its end.
fn sound(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let side = if i / 23 % 2 == 0 { 1.0 } else { -1.0 };
            side * (0.1 + 0.2 * (i as f32 * 0.0137).sin().abs()) + 0.05 * (i as f32 * 0.9).sin()
        })
        .collect()
}

fn ask(language: Option<&str>, times: bool) -> Options {
    Options { language: language.map(String::from), times, ..Default::default() }
}

fn close(what: &str, ours: &[f32], theirs: &M, tol: f64) {
    let flat: Vec<f64> = theirs.iter().flatten().copied().collect();
    assert_eq!(ours.len(), flat.len(), "{what}: size");
    let top = flat.iter().fold(0f64, |a, v| a.max(v.abs()));
    let off = ours.iter().zip(&flat).fold(0f64, |a, (o, t)| a.max((f64::from(*o) - t).abs()));
    assert!(top > 0.0 && off <= tol * top, "{what}: differs by {off} where the largest value is {top}");
}

// ---------------------------------------------------------------- the sound

#[test]
fn a71_asr_the_spectrogram_is_the_one_of_the_reference() {
    let mut x = sound(9_600);
    // a stretch far below the floor of the loudest frame
    x[3_000..6_000].iter_mut().for_each(|v| *v *= 1e-6);
    for n_mel in [128, N_MEL] {
        let ours = log_mel(&x, n_mel).unwrap();
        assert_eq!(ours.n, 60);
        close("log-mel", &ours.data, &naive::log_mel(&x, n_mel), 1e-4);
    }
    assert!(log_mel(&x[..100], 128).is_err());
}

#[test]
fn a71_asr_a_long_clip_is_cut_at_the_quietest_point() {
    let mut x = vec![0.5f32; 1_000];
    x[380..400].fill(0.25);
    x[390] = 0.0;
    x[790..830].fill(0.0);
    // marks at 400 and 790, looked at 50 samples around, in stretches of 10
    assert_eq!(split_with(&x, 400, 50, 10), [(0, 390), (390, 790), (790, 1_000)]);
    assert_eq!(split_with(&x, 1_000, 50, 10), [(0, 1_000)]);
}

// ---------------------------------------------------------------- the encoder

#[test]
fn a71_asr_the_encoder_agrees_with_the_reference() {
    let kit = Kit::new(1);
    let p = Projector::from_gguf(kit.gguf()).unwrap();
    // two windows, the second of one whole chunk and a part; then a clip shorter than a chunk
    for n in [930, 37] {
        let data = crate::hfmodel::testkit::rand_f32(n as u64, N_MEL * n, 1.2);
        let mel: M = data.chunks(n).map(|r| r.iter().map(|v| f64::from(*v)).collect()).collect();
        let ours = p.encode(&Mel { n, data }, GO).unwrap();
        close("the vectors", &ours, &kit.encode(&mel), 2e-5);
        assert_eq!(ours.len(), tokens_for(n) * LN);
    }
    assert_eq!([1, 8, 9, 99, 100, 101, 800, 930].map(tokens_for), [1, 1, 2, 13, 13, 14, 104, 121]);
}

#[test]
fn a71_asr_a_wrong_projector_file_is_an_error() {
    let open = |k: Kit| Projector::from_gguf(k.gguf()).err().unwrap_or_default();
    let without = |name: &str| {
        let mut k = Kit::new(1);
        k.0.remove(name).unwrap();
        open(k)
    };
    for name in ["a.conv2d.1.weight", "a.conv2d.3.bias", "a.conv_out.weight", "a.position_embd.weight", "a.blk.1.attn_k.bias", "mm.a.mlp.2.weight"] {
        assert!(without(name).contains(name), "{name}: {}", without(name));
    }
    let mut k = Kit::new(1);
    let t = k.0.get_mut("a.conv_out.weight").unwrap();
    t.0.swap(0, 1);
    t.0[0] /= 2;
    t.0[1] *= 2;
    assert!(open(k).contains("a.conv_out.weight"));
    // the projector of another size of the model
    let mut other = Projector::from_gguf(Kit::new(1).gguf()).unwrap();
    other.hp.out = 2 * LN;
    assert!(Qwen3Asr::from_parts(Model::from_gguf(naive::text_model(None), false).unwrap(), other).err().unwrap().contains("not of the same model"));
}

// ---------------------------------------------------------------- the text model

#[test]
fn a71_asr_the_prompt_is_the_chat_template_with_the_audio_in_its_place() {
    let m = build(Kit::new(1), None);
    let show = |opt: &Options| {
        let (p, slot) = m.prompt(3, opt);
        assert!(p[slot..slot + 3].iter().all(|t| *t == id("<|audio_pad|>")) && p[slot - 1] == id("<|audio_start|>") && p[slot + 3] == id("<|audio_end|>"));
        String::from_utf8(p.iter().flat_map(|t| m.model.tok.token_bytes(*t)).collect()).unwrap()
    };
    let turns = |context: &str, answer: &str| format!("<|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_pad|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n{answer}");
    assert_eq!(show(&Options::default()), turns("", ""));
    let opt = Options { language: Some("pt".into()), context: Some("Buriti, GGUF".into()), ..Default::default() };
    assert_eq!(show(&opt), turns("Buriti, GGUF", "language Portuguese<asr_text>"));
    // the marker is a token in the answer only: typed by a person it never becomes one
    let typed = Options { context: Some("a<asr_text>b<|im_end|>".into()), ..Default::default() };
    let (p, _) = m.prompt(1, &typed);
    assert_eq!(p.iter().filter(|t| **t == id(TAG)).count(), 0);
    assert_eq!(p.iter().filter(|t| **t == id("<|im_end|>")).count(), 2);
}

#[test]
fn a71_asr_the_audio_reaches_the_text_model() {
    let m = build(Kit::new(1), None);
    let vectors = m.proj.encode(&log_mel(&sound(48_000), N_MEL).unwrap(), GO).unwrap();
    let n = vectors.len() / LN;
    let (prompt, slot) = m.prompt(n, &Options::default());
    let mut s = m.model.new_session(prompt.len());
    m.read(&mut s, &prompt, slot, &vectors, GO).unwrap();
    // one token at a time, each vector given by hand
    let run = |audio: bool| {
        let mut s = m.model.new_session(prompt.len());
        for (i, t) in prompt.iter().enumerate() {
            let own = if audio && (slot..slot + n).contains(&i) { vec![(0, &vectors[(i - slot) * LN..][..LN])] } else { Vec::new() };
            m.model.forward_batch_embd(&mut s, &[*t], &own, i, i + 1 == prompt.len());
        }
        s.logits.clone()
    };
    assert!(s.logits == run(true), "the prompt in steps differs from one token at a time");
    assert!(s.logits != run(false), "the audio changes nothing");
}

#[test]
fn a71_asr_the_answer_gives_the_language_and_the_text() {
    let m = talker(&["language Portuguese", TAG, "hi", " ok"]);
    let x = sound(24_000);
    let t = m.transcribe(&x, &ask(None, false), GO).unwrap();
    assert_eq!((t.text.as_str(), t.language.as_deref()), ("hi ok", Some("pt")));
    assert_eq!((t.segments.len(), t.segments[0].start_s, t.segments[0].end_s), (1, 0.0, 1.5));
    // a forced language is given to the model, which then writes the text alone
    let t = m.transcribe(&x, &ask(Some("es"), false), GO).unwrap();
    assert_eq!((t.text.as_str(), t.language.as_deref()), ("hi ok", Some("es")));
    // shorter than the shortest clip the model takes
    assert_eq!(m.transcribe(&x[..1_600], &ask(None, false), GO).unwrap().text, "hi ok");
    // no speech
    let t = talker(&[TAG]).transcribe(&x, &ask(None, false), GO).unwrap();
    assert!(t.text.is_empty() && t.segments.is_empty() && t.language.is_none());
    assert!(m.transcribe(&[], &ask(None, false), GO).unwrap().text.is_empty());
}

#[test]
fn a71_asr_a_timed_clip_is_cut_in_pieces_with_their_times() {
    let mut x = sound(70 * RATE);
    for s in [31, 63] {
        x[s * RATE..s * RATE + RATE / 2].fill(0.0);
    }
    let t = talker(&["language Portuguese", TAG, "hi", " ok"]).transcribe(&x, &ask(None, true), GO).unwrap();
    assert_eq!(t.text, "hi ok hi ok hi ok");
    assert_eq!(t.segments.iter().map(|s| (s.start_s, s.end_s)).collect::<Vec<_>>(), [(0.0, 31.0), (31.0, 63.0), (63.0, 70.0)]);
    // Chinese is written without spaces between sentences
    let t = talker(&["language Chinese", TAG, "hi"]).transcribe(&x[..40 * RATE], &ask(None, true), GO).unwrap();
    assert_eq!((t.text.as_str(), t.language.as_deref()), ("hihi", Some("zh")));
}

#[test]
fn a71_asr_a_bad_request_is_refused() {
    let m = talker(&[TAG, "hi"]);
    let x = sound(16_000);
    let e = m.transcribe(&x, &ask(Some("xx"), false), GO).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_qasr_language"));
    let e = m.transcribe(&vec![0.0; MAX_SAMPLES + 1], &ask(None, false), GO).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_audio_long"));
    assert!(m.transcribe(&[f32::NAN; 9_000], &ask(None, false), GO).is_err());
    assert_eq!(m.transcribe(&x, &ask(None, false), &|| true).unwrap_err(), cancelled());
}

#[test]
fn a71_asr_the_reading_of_the_answer_follows_the_reference() {
    let p = |raw: &str| text::parse(raw, false);
    assert_eq!(p("language Portuguese<asr_text>Olá, mundo. "), (Some("pt"), "Olá, mundo.".into()));
    assert_eq!(p("\nlanguage chinese\nx\n<asr_text>你好"), (Some("zh"), "你好".into()));
    assert_eq!(p("language None<asr_text>"), (None, String::new()));
    assert_eq!(p("no marker at all"), (None, "no marker at all".into()));
    assert_eq!(text::parse(" plain ", true), (None, "plain".into()));
    // more than 20 of one character, and a group of up to 20 characters 20 times or more
    let forced = |raw: &str| text::parse(raw, true).1;
    assert_eq!(forced(&format!("a{}b", "é".repeat(21))), "aéb");
    let kept = format!("a{}b", "x".repeat(20));
    assert_eq!(forced(&kept), kept);
    assert_eq!(forced(&format!("so {}end", "la ".repeat(25))), "so la end");
    let kept = "la ".repeat(19);
    assert_eq!(forced(&kept), kept.trim());
}

#[test]
fn a71_asr_portuguese_is_among_the_30_languages() {
    assert_eq!(LANGUAGES.len(), 30);
    assert!(is_language("pt") && text::name_of("pt") == Some("Portuguese") && text::name_of("tl") == Some("Filipino") && !is_language("PT"));
    assert!(no_space(Some("yue"), "") && !no_space(Some("ko"), ""));
}

// ---------------------------------------------------------------- the real files

/// The text of a WAV with the real files. `BURITI_TEST_QASR` = a folder with `decoder.gguf` and `mmproj.gguf`, `BURITI_TEST_WAV`;
/// optional: `BURITI_TEST_LANG` (a code; none = the model says it), `BURITI_TEST_PROMPT` (words that help), `BURITI_TEST_TIMES=1`.
/// `cargo test a71_real_qwen3_asr -- --ignored --nocapture` (one heavy job at a time).
#[test]
#[ignore]
fn a71_real_qwen3_asr() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let (Some(folder), Some(wav)) = (var("BURITI_TEST_QASR"), var("BURITI_TEST_WAV")) else {
        println!("BURITI_TEST_QASR and BURITI_TEST_WAV must be set: nothing to do");
        return;
    };
    let file = std::fs::read(&wav).expect("read the WAV");
    let x: Vec<f32> = crate::wavconv::to_16k_mono(&file).expect("decode the WAV").iter().map(|&v| f32::from(v) / 32768.0).collect();
    let audio_s = x.len() as f64 / RATE as f64;
    let at = std::time::Instant::now();
    let m = Qwen3Asr::load(Path::new(&folder)).expect("load the folder");
    println!("audio: {audio_s:.1} s; loaded in {:.2} s", at.elapsed().as_secs_f64());
    let at = std::time::Instant::now();
    let vectors = m.proj.encode(&log_mel(&x, m.proj.hp.n_mel).expect("spectrogram"), GO).expect("encode");
    let n = vectors.len() / m.proj.hp.out;
    println!("encoder: {:.2} s, {n} vectors; the first begins with {:?}, the last with {:?}", at.elapsed().as_secs_f64(), &vectors[..4], &vectors[(n - 1) * m.proj.hp.out..][..4]);
    let opt = Options { language: var("BURITI_TEST_LANG"), context: var("BURITI_TEST_PROMPT"), times: var("BURITI_TEST_TIMES").is_some(), temperature: 0.0 };
    let at = std::time::Instant::now();
    let t = m.transcribe(&x, &opt, GO).expect("transcribe");
    let s = at.elapsed().as_secs_f64();
    println!("transcribed in {s:.2} s, {:.2} times real time; language {:?}", audio_s / s, t.language);
    for g in &t.segments {
        println!("  {:7.2} {:7.2} {}", g.start_s, g.end_s, g.text);
    }
    assert!(!t.text.is_empty(), "no text");
}
