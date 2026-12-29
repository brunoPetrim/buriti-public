//! Tests of Cohere Transcribe on a tiny synthetic model, against the f64 code of `reference.rs`, and one ignored test on the
//! real folder.

use super::{
    align::{force_align, place, repeats},
    mel::{seeded_noise, split_with, FrontEnd},
    reference::{self as naive, id, Kit, Rng, D, LABELS, M, N_MEL, VOCAB},
    text::{casefold, no_space, Aligner, Words},
    weights::Store,
    *,
};
use crate::{
    errcode::code_of,
    hfmodel::{
        safetensors::{write_safetensors, StDtype},
        testkit::{tmp_dir, TmpDir},
    },
};

const GO: &dyn Fn() -> bool = &|| false;

fn folder(k: &Kit) -> TmpDir {
    let d = tmp_dir("cohere-asr");
    k.write(&d.path);
    d
}

/// A model that writes "hi. ok" for English, "中文" for Chinese, "1" for German and "ab" when no language is given.
fn talker() -> TmpDir {
    let mut k = Kit::new(5);
    let chain = |t: &[&str]| t.iter().map(|t| id(t)).collect::<Vec<usize>>();
    let end = "<|endoftext|>";
    let (en, zh, de, un) = (chain(&["<|en|>", "h", "i", ".", "\u{2581}", "o", "k", end]), chain(&["<|zh|>", "中", "文", end]), chain(&["<|de|>", "1", end]), chain(&["<|unklang|>", "a", "b", end]));
    k.speak(&[&en, &zh, &de, &un]);
    folder(&k)
}

fn ask(language: Option<&str>, times: bool) -> Options {
    Options { language: language.map(String::from), clean: false, times, temperature: 0.0 }
}

fn sound(n: usize) -> Vec<f32> {
    let mut r = Rng(77);
    (0..n).map(|i| 0.2 * (i as f32 * 0.21).sin() + 0.1 * (i as f32 * 0.037).cos() * (i as f32 * 0.0009).sin() + 0.02 * r.next()).collect()
}

fn random(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    Rng(seed).vec(rows * cols, 3.0)
}

fn wide(x: &[f32], cols: usize) -> M {
    x.chunks(cols).map(|r| r.iter().map(|v| f64::from(*v)).collect()).collect()
}

/// The largest difference as a part of the largest value.
fn close(what: &str, ours: &[f32], theirs: &M, tol: f64) {
    let flat: Vec<f64> = theirs.iter().flatten().copied().collect();
    assert_eq!(ours.len(), flat.len(), "{what}: size");
    let top = flat.iter().fold(0f64, |a, v| a.max(v.abs()));
    let off = ours.iter().zip(&flat).fold(0f64, |a, (o, t)| a.max((f64::from(*o) - t).abs()));
    assert!(top > 0.0 && off <= tol * top, "{what}: differs by {off} where the largest value is {top}");
}

// ---------------------------------------------------------------- the sound

#[test]
fn a70_asr_the_log_mel_equals_the_definition() {
    let x = sound(4000 + 77);
    let noisy: Vec<f64> = x.iter().zip(seeded_noise(x.len())).map(|(x, n)| f64::from(*x) + 1e-5 * f64::from(n)).collect();
    for n_mel in [16, 128] {
        let (ours, frames) = FrontEnd::new(n_mel).features(&x);
        assert_eq!(frames, 25);
        close("log-mel", &ours, &naive::log_mel(&noisy, n_mel), 5e-4);
    }
}

#[test]
fn a70_asr_silence_carries_the_dither() {
    let (mel, frames) = FrontEnd::new(16).features(&vec![0.0; 3200]);
    assert_eq!((frames, mel.len()), (20, 320));
    assert!(mel.iter().any(|v| v.abs() > 0.1), "the noise is what is left to normalise");
    // the noise is a standard normal one and the same at every call
    let n = seeded_noise(10_007);
    assert_eq!(n, seeded_noise(10_007));
    let mean = n.iter().sum::<f32>() / n.len() as f32;
    let var = n.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n.len() as f32;
    assert!(mean.abs() < 0.05 && (var - 1.0).abs() < 0.06, "{mean} {var}");
    assert_eq!(FrontEnd::new(16).features(&[0.1; 319]).1, 0, "too short for a deviation");
}

#[test]
fn a70_asr_a_long_clip_is_cut_at_its_quietest_point() {
    let mut x = vec![1.0f32; 100];
    x[30..35].fill(0.1);
    x[25..30].fill(0.5);
    x[60..65].fill(0.2);
    // pieces of at most 40, a quiet point looked for in the last 20 in windows of 5
    assert_eq!(split_with(&x, 40, 20, 5), vec![(0, 30), (30, 60), (60, 100)]);
    assert_eq!(split_with(&x[..40], 40, 20, 5), vec![(0, 40)]);
    assert_eq!(split_with(&[], 40, 20, 5), vec![(0, 0)]);
}

// ---------------------------------------------------------------- the network

#[test]
fn a70_asr_the_encoder_equals_the_reference_in_f64() {
    let k = Kit::new(1);
    let dir = folder(&k);
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    for frames in [2, 37, 64] {
        let mel = random(frames, N_MEL, 9 + frames as u64);
        let ours = m.enc.encode(&mel, frames, &[0, 1], GO).unwrap();
        let (states, blocks) = k.encode(&wide(&mel, N_MEL));
        assert_eq!(ours.n, frames.div_ceil(8));
        close("states", &ours.states, &states, 1e-3);
        close("block 0", &ours.taps[0], &blocks[0], 1e-3);
        close("block 1", &ours.taps[1], &blocks[1], 1e-3);
    }
}

#[test]
fn a70_asr_every_cached_step_equals_the_whole_decoder_in_f64() {
    let k = Kit::new(2);
    let dir = folder(&k);
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    let audio = random(7, D, 4);
    let ids = [13u32, 7, 4, 5, 8, 10, 21, 22, 40, 21];
    let theirs = k.decode(&wide(&audio, D), &ids);
    let mut s = m.dec.session(&audio, 7);
    close("the prompt", &s.step(&ids[..6]), &theirs[5..6].to_vec(), 1e-3);
    for i in 6..ids.len() {
        close("a step", &s.step(&ids[i..i + 1]), &theirs[i..i + 1].to_vec(), 1e-3);
    }
    assert_eq!(s.len(), ids.len());
}

#[test]
fn a70_asr_the_time_heads_equal_the_reference_in_f64() {
    let k = Kit::new(3);
    let dir = folder(&k);
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    let (frames, n) = (43, 6);
    let (tap, mel) = (random(n, D, 6), random(frames, N_MEL, 7));
    close("labels", &m.heads.labels(&tap, n), &k.labels(&wide(&tap, D)), 1e-4);
    close("limits", &m.heads.limits(&tap, n, &mel, frames), &k.limits(&wide(&tap, D), &wide(&mel, N_MEL)), 1e-3);
}

#[test]
fn a70_asr_an_8_bit_matrix_keeps_its_bias_and_its_product() {
    let dir = tmp_dir("cohere-int8");
    let bytes = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let (w, b) = (bytes(&Rng(8).vec(40 * 64, 1.0)), bytes(&[1.0; 40]));
    write_safetensors(&dir.path.join("model.safetensors"), &[("a.weight", StDtype::F32, &[40, 64], &w), ("a.bias", StDtype::F32, &[40], &b)], None);
    let open = |int8: bool| Store::new(StDir::open(&dir.path).unwrap(), int8).mat("a", 40, 64, true, true).unwrap();
    let (float, small) = (open(false), open(true));
    let x = Rng(9).vec(35 * 64, 1.0);
    let exact = float.wide(&x, 35);
    close("8 bits", &small.wide(&x, 35), &wide(&exact, 40), 0.02);
    let mut one = vec![0f32; 40];
    float.one(&x[64..128], &mut one);
    close("one vector", &one, &wide(&exact[40..80], 40), 1e-5);
    small.one(&x[64..128], &mut one);
    close("one vector in 8 bits", &one, &wide(&exact[40..80], 40), 0.02);
}

// ---------------------------------------------------------------- the times

/// Every way of giving `frames` frames to the labels (blank = 0), the best sum of log-probabilities.
fn best_path(logp: &dyn Fn(usize, u32) -> f64, frames: usize, vocab: u32, labels: &[u32]) -> f64 {
    let mut best = f64::NEG_INFINITY;
    for code in 0..(vocab as usize).pow(frames as u32) {
        let path: Vec<u32> = (0..frames).map(|t| (code / (vocab as usize).pow(t as u32) % vocab as usize) as u32).collect();
        let mut said = path.clone();
        said.dedup();
        said.retain(|l| *l != 0);
        if said == labels {
            best = best.max(path.iter().enumerate().map(|(t, l)| logp(t, *l)).sum());
        }
    }
    best
}

#[test]
fn a70_asr_the_forced_alignment_is_the_best_of_all_alignments() {
    for (seed, labels) in [[1u32, 1].as_slice(), &[1, 2], &[2, 2, 1], &[1, 2, 1], &[3]].iter().enumerate() {
        for split in [1, 2] {
            let (n, vocab) = (6 / split, 4);
            let scores = random(n, vocab, 30 + seed as u64);
            let logp = |t: usize, l: u32| {
                let row = &scores[t / split * vocab..(t / split + 1) * vocab];
                f64::from(row[l as usize]) - row.iter().map(|v| f64::from(*v).exp()).sum::<f64>().ln()
            };
            let spans = force_align(&scores, vocab, labels, 0, split).unwrap();
            assert_eq!(spans.len(), labels.len());
            let mut path = vec![0u32; 6];
            for (i, (a, z)) in spans.iter().enumerate() {
                assert!(a < z && *z <= 6);
                if i > 0 {
                    assert!(*a >= spans[i - 1].1 + usize::from(labels[i] == labels[i - 1]), "{labels:?}: {spans:?}");
                }
                path[*a..*z].fill(labels[i]);
            }
            let sum: f64 = path.iter().enumerate().map(|(t, l)| logp(t, *l)).sum();
            assert!((sum - best_path(&logp, 6, 4, labels)).abs() < 1e-6, "{labels:?} split {split}: {spans:?}");
        }
    }
    // two equal labels need three frames
    assert_eq!(repeats(&[1, 1, 2, 2]), 2);
    assert_eq!(force_align(&[0.0; 8], 4, &[1, 1], 0, 1), None);
    // a loud label twice in a row must still leave a blank frame between
    let loud = [[0.0f32, 9.0, 0.0, 0.0]; 3].concat();
    assert_eq!(force_align(&loud, 4, &[1, 1], 0, 1), Some(vec![(0, 1), (2, 3)]));
}

#[test]
fn a70_asr_the_word_limits_are_the_best_of_all_placements() {
    for seed in 0..20 {
        let score = |s: u64| random(1, 15, s).iter().map(|v| f64::from(*v)).collect::<Vec<f64>>();
        let (starts, ends) = (score(100 + seed), score(200 + seed));
        let (anchors, window, min) = ([(2, 5), (6, 12)], 3, 2);
        let own = |s: usize, e: usize, a: (usize, usize)| starts[s] + ends[e] - 0.05 * (s.abs_diff(a.0) + e.abs_diff(a.1)) as f64;
        let ok = |p: &[(usize, usize)]| p.iter().zip(&anchors).all(|(p, a)| p.0 + min <= p.1 && p.0.abs_diff(a.0) <= window && p.1.abs_diff(a.1) <= window) && p[0].1 <= p[1].0;
        let sum = |p: &[(usize, usize)]| p.iter().zip(&anchors).map(|(p, a)| own(p.0, p.1, *a)).sum::<f64>();
        let mut best = f64::NEG_INFINITY;
        for i in 0..15usize.pow(4) {
            let p = [(i % 15, i / 15 % 15), (i / 225 % 15, i / 3375)];
            if ok(&p) {
                best = best.max(sum(&p));
            }
        }
        let ours = place(&starts, &ends, &anchors, window, 0.05, min).unwrap();
        assert!(ok(&ours), "seed {seed}: {ours:?}");
        assert!((sum(&ours) - best).abs() < 1e-9, "seed {seed}: {ours:?}");
    }
    assert_eq!(place(&[0.0; 5], &[0.0; 5], &[], 3, 0.05, 2), Some(Vec::new()));
    // no room for a word of 9 frames in 5 positions
    assert_eq!(place(&[0.0; 5], &[0.0; 5], &[(1, 3)], 3, 0.05, 9), None);
}

// ---------------------------------------------------------------- the text

#[test]
fn a70_asr_the_labels_of_a_word_follow_the_rules_of_its_tokenizer() {
    let a = Aligner::load(&naive::align_tokenizer().to_string()).unwrap();
    for (text, want) in [("1.2", "1.2"), ("hi.", "hi"), ("a.b", "ab"), ("1\u{66b}2", "1.2"), ("it's", "its"), (" a \u{1c} b ", "a b"), ("-", ""), (".5", "5")] {
        assert_eq!(a.strip_unlabelled(text), want, "{text:?}");
    }
    assert_eq!(a.labels("Hi.").unwrap(), vec![8, 9]);
    assert_eq!(a.labels("1.2").unwrap(), vec![28, 27, 29]);
    assert_eq!(a.labels("Gro\u{df}").unwrap(), vec![7, 18, 15, 19, 19]);
    assert_eq!(a.labels("\u{2014}").unwrap(), Vec::<u32>::new());
    assert_eq!(casefold("Stra\u{df}e \u{39f}\u{394}\u{39f}\u{3c2}"), "strasse \u{3bf}\u{3b4}\u{3bf}\u{3c3}");
    // another file is refused, never guessed
    let mut other = naive::align_tokenizer();
    other["normalizer"]["normalizers"][2]["pattern"]["Regex"] = r"\p{P}".into();
    assert!(Aligner::load(&other.to_string()).is_err());
}

#[test]
fn a70_asr_words_are_split_by_spaces_or_by_token() {
    let w = Words::load(&naive::tokenizer().to_string()).unwrap();
    assert_eq!(w.split("hi. ok", false).unwrap(), ["hi.", "ok"]);
    // a character outside the vocabulary is three byte tokens and one word
    assert_eq!(w.split("中捨文", true).unwrap(), ["中", "捨", "文"]);
    assert!(no_space(Some("ja"), "abc") && !no_space(Some("ko"), "中文") && no_space(None, "中文 a") && !no_space(None, "ab 中"));
}

#[test]
fn a70_asr_a_word_without_a_label_stays_in_its_segment() {
    let w = |t: &str, time: Option<(f64, f64)>| Placed { text: t.into(), space: true, time };
    let s = segments(10.0, 14.0, "hello - there. Yes".into(), vec![w("hello", Some((0.0, 0.5))), w("-", None), w("there.", Some((0.6, 1.0))), w("Yes", Some((1.1, 1.5)))]);
    let got: Vec<(f32, f32, &str, usize)> = s.iter().map(|s| (s.start_s, s.end_s, s.text.as_str(), s.words.len())).collect();
    assert_eq!(got, vec![(10.0, 11.0, "hello - there.", 2), (11.1, 11.5, "Yes", 1)]);
    // a long pause opens a segment too
    assert_eq!(segments(0.0, 9.0, "a b".into(), vec![w("a", Some((0.0, 0.5))), w("b", Some((3.0, 3.5)))]).len(), 2);
    // no times at all: one segment over the piece
    let s = segments(1.0, 9.0, "a b".into(), vec![w("a", None), w("b", None)]);
    assert_eq!((s.len(), s[0].start_s, s[0].end_s, s[0].text.as_str()), (1, 1.0, 9.0, "a b"));
}

// ---------------------------------------------------------------- the whole

#[test]
fn a70_asr_the_language_and_the_style_are_in_the_prompt() {
    let dir = talker();
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    assert_eq!(m.prompt(Some("en"), false).unwrap(), vec![13, 7, 4, 5, 8, 10]);
    assert_eq!(m.prompt(None, true).unwrap(), vec![13, 7, 4, 5, 6, 9]);
    let x = sound(16_000);
    for (language, text) in [(Some("en"), "hi. ok"), (Some("zh"), "中文"), (Some("de"), "1"), (None, "ab")] {
        let t = m.transcribe(&x, &ask(language, false), GO).unwrap();
        assert_eq!((t.text.as_str(), t.language.as_deref()), (text, language));
        assert_eq!((t.segments.len(), t.segments[0].start_s, t.segments[0].end_s), (1, 0.0, 1.0));
    }
    let e = m.transcribe(&x, &ask(Some("xx"), false), GO).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_cohere_language"), "{e}");
    assert_eq!(m.transcribe(&x, &ask(Some("en"), false), &|| true).unwrap_err(), cancelled());
    assert!(m.transcribe(&[f32::NAN; 16_000], &ask(None, false), GO).is_err());
    assert_eq!(m.transcribe(&x[..200], &ask(Some("en"), false), GO).unwrap().text, "", "too short to be speech");
    // the 8-bit copies write the same text
    let small = CohereAsr::load_with(&dir.path, true).unwrap();
    assert_eq!(small.transcribe(&x, &ask(Some("en"), false), GO).unwrap().text, "hi. ok");
}

#[test]
fn a70_asr_words_have_times_in_order_inside_the_clip() {
    let dir = talker();
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    let t = m.transcribe(&sound(16_000), &ask(Some("en"), true), GO).unwrap();
    let words: Vec<_> = t.segments.iter().flat_map(|s| s.words.iter()).collect();
    assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), ["hi.", "ok"]);
    assert!(words.iter().all(|w| w.end_s - w.start_s > 0.055 && w.end_s <= 1.0), "{words:?}");
    assert!(words[0].end_s <= words[1].start_s, "{words:?}");
    let t = m.transcribe(&sound(16_000), &ask(Some("zh"), true), GO).unwrap();
    assert_eq!(t.segments.iter().map(|s| s.text.as_str()).collect::<String>(), "中文");
    // without the file of the time head: text yes, times no
    std::fs::remove_file(dir.path.join(ALIGN_FILE)).unwrap();
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    assert!(m.transcribe(&sound(16_000), &ask(Some("en"), false), GO).is_ok());
    let e = m.transcribe(&sound(16_000), &ask(Some("en"), true), GO).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_cohere_align"));
}

#[test]
fn a70_asr_the_pieces_of_a_long_clip_follow_each_other() {
    let dir = talker();
    let m = CohereAsr::load_with(&dir.path, false).unwrap();
    let x = sound(40 * 16_000);
    let t = m.transcribe(&x, &ask(Some("zh"), false), GO).unwrap();
    assert_eq!((t.text.as_str(), t.segments.len()), ("中文中文", 2));
    let (a, b) = (&t.segments[0], &t.segments[1]);
    assert!(a.start_s == 0.0 && (29.9..=35.0).contains(&a.end_s), "{a:?}");
    assert!(b.start_s == a.end_s && (39.9..=40.0).contains(&b.end_s), "{b:?}");
    assert_eq!(m.transcribe(&x, &ask(Some("en"), false), GO).unwrap().text, "hi. ok hi. ok");
}

#[test]
fn a70_asr_another_kind_of_folder_is_refused() {
    let good = Kit::new(1).cfg;
    assert!(Config::parse(&good.to_string()).is_ok());
    let change = |path: &str, v: serde_json::Value| {
        let mut c = good.clone();
        *c.pointer_mut(path).unwrap() = v;
        Config::parse(&c.to_string()).is_err()
    };
    assert!(change("/model_type", "whisper".into()));
    assert!(change("/encoder_config/num_attention_heads", 5.into()));
    assert!(change("/encoder_config/subsampling_factor", 0.into()));
    assert!(change("/encoder_config/hidden_act", "gelu".into()));
    assert!(change("/decoder_config/num_key_value_heads", 3.into()));
    assert!(change("/decoder_config/vocab_size", serde_json::Value::Null));
    assert!(change("/alignment_head_config/word_timestamp_layer", 2.into()));
    assert!(change("/eos_token_id", (VOCAB as u64).into()));
    // a weight of another size is an error, not a panic
    let mut k = Kit::new(1);
    k.t.insert("aux_ctc.heads.0.net.1.bias".into(), (vec![LABELS - 1], vec![0.0; LABELS - 1]));
    let dir = folder(&k);
    assert!(CohereAsr::load_with(&dir.path, false).err().unwrap().contains("aux_ctc.heads.0.net.1.bias"));
}

// ---------------------------------------------------------------- the real model

/// The real folder on a real clip: the text, the words with their times and the speed, in the file's precision and with 8-bit
/// copies, next to our own Whisper when a model is given.
/// `BURITI_TEST_COHERE=<folder> BURITI_TEST_WAV=<wav>`; optional `BURITI_TEST_LANG` (default en), `BURITI_TEST_WHISPER=<ggml .bin>`,
/// `BURITI_TEST_ROUNDS=<n>` (default 1). `cargo test a70_real_cohere_asr -- --ignored --nocapture` (one heavy job at a time).
#[test]
#[ignore]
fn a70_real_cohere_asr() {
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let (Some(folder), Some(wav)) = (var("BURITI_TEST_COHERE"), var("BURITI_TEST_WAV")) else {
        println!("BURITI_TEST_COHERE and BURITI_TEST_WAV must be set: nothing to do");
        return;
    };
    let file = std::fs::read(&wav).expect("read the WAV");
    let x: Vec<f32> = crate::wavconv::to_16k_mono(&file).expect("decode the WAV").iter().map(|&v| f32::from(v) / 32768.0).collect();
    let audio_s = x.len() as f64 / 16_000.0;
    let language = var("BURITI_TEST_LANG").unwrap_or_else(|| "en".into());
    let rounds: usize = var("BURITI_TEST_ROUNDS").and_then(|v| v.parse().ok()).unwrap_or(1);
    println!("audio: {audio_s:.1} s, language {language}");
    let run = |what: &str, f: &dyn Fn() -> Transcript| {
        let mut out = None;
        for _ in 0..rounds {
            let at = std::time::Instant::now();
            let t = f();
            let s = at.elapsed().as_secs_f64();
            println!("{what}: {s:.2} s, {:.2} times real time", audio_s / s);
            out = Some(t);
        }
        out.unwrap()
    };
    let mut texts = Vec::new();
    for int8 in [false, true] {
        let what = if int8 { "Cohere, 8 bits" } else { "Cohere, the file's precision" };
        let at = std::time::Instant::now();
        let m = CohereAsr::load_with(Path::new(&folder), int8).expect("load the folder");
        println!("{what}: loaded in {:.2} s", at.elapsed().as_secs_f64());
        let t = run(what, &|| m.transcribe(&x, &ask(Some(&language), false), GO).expect("transcribe"));
        println!("  {}", t.text);
        if m.aligner.is_some() {
            let t = run(&format!("{what}, with word times"), &|| m.transcribe(&x, &ask(Some(&language), true), GO).expect("transcribe with times"));
            for w in t.segments.iter().flat_map(|s| s.words.iter()) {
                println!("  {:7.2} {:7.2} {}", w.start_s, w.end_s, w.text);
            }
        } else {
            println!("  no {ALIGN_FILE} in the folder: no word times");
        }
        texts.push(t.text);
    }
    println!("8 bits and the file's precision give the same text: {}", texts[0] == texts[1]);
    if let Some(bin) = var("BURITI_TEST_WHISPER") {
        let w = crate::native::whisper::NativeWhisper::load(Path::new(&bin)).expect("load Whisper");
        let opt = crate::native::whisper::decode::DecodeOptions { language: Some(language.clone()), timestamps: true, max_tokens: crate::native::whisper::MAX_WINDOW_TOKENS, ..Default::default() };
        let t = run("Whisper", &|| w.transcribe(&x, &opt, GO).expect("transcribe with Whisper"));
        println!("  {}", t.text);
    }
    assert!(!texts[0].is_empty(), "no text");
}
