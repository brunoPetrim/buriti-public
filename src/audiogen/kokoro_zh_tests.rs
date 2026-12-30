//! Tests of Kokoro v1.1-zh in the voice engine (a72): a folder made here (a tiny graph with the outputs of the real one, the small dictionaries of
//! `tts/g2p/zh_tests.rs`, the vocabulary of the real `config.json`). Planted defects 13, 14 and 17 of `BURITI_PLANT_A72_KZH`.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

use super::engine::{pack_chunks_max, wrap_phonemes, AudioModel, Report};
use super::kokoro::{load, zh_pace};
use super::npy_tests::tmp_dir;
use super::split::split_sentences;
use super::types::{Audio, SpeakRequest};
use crate::onnx::testkit::{f32t, i64t, Mb, A};
use crate::tts::g2p::zh_tests::{CHARS, ENGLISH, PHRASES, VOCAB, WORDS};

/// The inputs of the real graph and its outputs `waveform` and `duration` (int64). Every symbol lasts 1.7 / speed frames, cut: 1 at the full pace, 2 when
/// the pace is below 0.85.
fn tiny_graph() -> Vec<u8> {
    Mb::new(20)
        .input("input_ids", 7, &[1, -1])
        .input("style", 1, &[1, 256])
        .input("speed", 1, &[1])
        .init("each", &f32t(&[1], &[1.7]))
        .init("samples", &i64t(&[1], &[600]))
        .init("level", &f32t(&[1], &[0.3]))
        .node("Div", &["each", "speed"], &["d"], &[])
        .node("Cast", &["d"], &["frames"], &[A::I("to", 7)])
        .node("Shape", &["input_ids"], &["t"], &[A::I("start", 1)])
        .node("Expand", &["frames", "t"], &["duration"], &[])
        .node("Mul", &["t", "samples"], &["n1"], &[])
        .node("Mul", &["n1", "frames"], &["n"], &[])
        .node("Expand", &["level", "n"], &["waveform"], &[])
        .output("waveform")
        .output("duration")
        .build()
}

fn folder(name: &str) -> PathBuf {
    let dir = tmp_dir(name);
    let vocab: serde_json::Map<String, serde_json::Value> = VOCAB.chars().enumerate().map(|(i, c)| (c.to_string(), (i + 1).into())).collect();
    std::fs::write(dir.join("model.onnx"), tiny_graph()).unwrap();
    std::fs::write(dir.join("config.json"), serde_json::json!({ "vocab": vocab }).to_string()).unwrap();
    for (file, text) in [("jieba_dict.txt", WORDS), ("pinyin_phrases.txt", PHRASES), ("pinyin_chars.txt", CHARS), ("cmu_misaki_us.json", ENGLISH)] {
        std::fs::write(dir.join(file), text).unwrap();
    }
    for v in ["zm_010", "zf_001"] {
        std::fs::write(dir.join(format!("{v}.bin")), vec![0u8; 510 * 256 * 4]).unwrap();
    }
    dir
}

fn speak(m: &AudioModel, voice: &str, text: &str) -> (Report, Vec<f32>) {
    let mut audio: Vec<f32> = Vec::new();
    let req = SpeakRequest { text: text.to_string(), voice: voice.to_string(), speed: 1.0, lang: "zh".to_string() };
    let r = m.synthesize_stream(&req, None, &AtomicBool::new(false), &mut |e| {
        if let super::StreamEvent::Piece(p) = e {
            audio.extend(p.audio.samples);
        }
    });
    (r.unwrap(), audio)
}

/// Fails with plant 14 (the pace) and with plant 17 (the length of a chunk).
#[test]
fn a72_kokorozh_a_folder_speaks_and_long_texts_go_slower() {
    let dir = folder("kokoro-zh");
    let m = load(&dir, "zh-CN").unwrap();
    assert_eq!(m.voices().iter().map(|v| (v.id.as_str(), v.gender.as_str())).collect::<Vec<_>>(), [("zf_001", "female"), ("zm_010", "male")]);
    assert_eq!(m.supported_langs(), ["zh", "zh-CN"]);
    // without a language: the one the folder has a voice for
    assert_eq!(AudioModel::load(&dir).unwrap().voices().len(), 2);
    // "ㄋㄧ2ㄏㄠ3, ㄕ十4ㄐㄝ4." = 15 symbols and the two paddings, one frame each
    let (r, audio) = speak(&m, "010", "你好，世界。");
    assert_eq!((r.chunks, r.dropped_count, audio.len()), (1, 0, 17 * 600), "{r:?}");
    assert!((audio[audio.len() / 2] - 0.3).abs() < 1e-6, "no window correction for this graph");
    // 80 words without punctuation, "阴2ㄏㄤ2/ㄋㄧ2ㄏㄠ3/" again and again (519 symbols): at most 180 symbols a chunk, cut between words, so 174, 175 and 168; two
    // frames for each symbol and each padding, and two gaps
    let (r, audio) = speak(&m, "", &"银行你好".repeat(40));
    assert_eq!((r.chunks, r.dropped_count), (3, 0), "{r:?}");
    assert_eq!(audio.len(), (174 + 175 + 168 + 6) * 2 * 600 + 2 * 3600);
    // a missing dictionary is an error with its name, not a silent gap
    std::fs::remove_file(dir.join("pinyin_phrases.txt")).unwrap();
    assert!(load(&dir, "zh").err().unwrap().contains("pinyin_phrases.txt"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// `speed_callable` of the maker without its factor of 1.1. Fails with plant 14.
#[test]
fn a72_kokorozh_the_pace_is_the_one_of_the_makers_sample() {
    for (n, want) in [(0usize, 1.0f32), (83, 1.0), (84, 0.998), (133, 0.9), (182, 0.802), (183, 0.8), (500, 0.8)] {
        assert!((zh_pace(n) - want).abs() < 1e-6, "{n}: {}", zh_pace(n));
    }
}

/// Fails with plant 13.
#[test]
fn a72_kokorozh_sentences_end_without_a_space_after_the_stop() {
    let s = |t: &str| split_sentences(t).into_iter().map(|s| s.text).collect::<Vec<_>>();
    assert_eq!(s("你好。世界！真的吗？好"), ["你好。", "世界！", "真的吗？", "好"]);
    // a stop inside a quotation does not end the sentence around it
    assert_eq!(s("他说「你好。」然后走了。好。"), ["他说「你好。」然后走了。", "好。"]);
    // the point of a number and of an address still does not
    assert_eq!(s("3.5元。a.b好"), ["3.5元。", "a.b好"]);
    // a very long sentence is cut after a wide comma
    let long = "好，".repeat(300);
    let cut = s(&long);
    assert!(cut.len() == 2 && cut[0].ends_with('，') && cut[0].chars().count() == 498, "{}", cut[0].chars().count());
}

#[test]
fn a72_kokorozh_long_phonemes_are_cut_between_words() {
    let words = vec!["ㄋㄧ2ㄏㄠ3"; 50].join("/");
    let pieces = wrap_phonemes(&words, 180);
    assert!(pieces.len() == 2 && pieces.iter().all(|p| p.chars().count() <= 180 && !p.starts_with('/') && !p.ends_with('/')), "{pieces:?}");
    assert_eq!(pieces.join("/"), words);
    // a space (after a punctuation mark) is a better place
    assert_eq!(wrap_phonemes("a/b, c/d", 7), ["a/b,", "c/d"]);
    assert!(pack_chunks_max(&[(words, false)], 180).iter().all(|(p, _)| p.chars().count() <= 180));
}

/// Plant 19: the Mandarin model is read from the full-precision graph, the other languages from the half-precision one, and the catalog offers that file.
#[test]
fn a72_kokorozh_the_full_precision_graph_is_the_one_read() {
    use super::kokoro::graph_name;
    assert_eq!(graph_name("zh"), "model.onnx");
    assert_eq!(graph_name("pt-BR"), "model_fp16.onnx");
    assert_eq!(graph_name("ja"), "model_fp16.onnx");
    let e = crate::audiogen_catalog::all().into_iter().find(|e| e.id == "kokoro-82m-zh").expect("the Chinese entry");
    let g = e.files.iter().find(|f| f.name == "model.onnx").expect("the full-precision graph is offered");
    assert!(g.url.ends_with("/onnx/model.onnx") && g.size == 339_369_442, "{} {}", g.url, g.size);
    assert!(!e.files.iter().any(|f| f.name == "model_fp16.onnx"), "the hoarse graph is not downloaded");
    // a folder with only the half-precision file is not a Chinese folder
    let dir = folder("a72-kzh-graph");
    assert!(super::kokoro::is_folder(&dir));
    std::fs::rename(dir.join("model.onnx"), dir.join("model_fp16.onnx")).unwrap();
    assert!(!super::kokoro::is_folder(&dir) && load(&dir, "zh").is_err());
}

/// How much of a voiced frame repeats at its pitch, in dB (the autocorrelation peak between 70 and 400 Hz of 40 ms frames, the median over the frames
/// that are loud and periodic): a hoarse voice is low. The same measure as the lead's `hnr.js` of round a72.
fn harmonics_to_noise(x: &[f32], rate: usize) -> f64 {
    let (w, hop, lo, hi) = (rate / 25, rate / 100, rate / 400, rate.div_ceil(70));
    let rms = (x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / x.len().max(1) as f64).sqrt();
    let mut all = Vec::new();
    let mut s = 0;
    while s + w + hi < x.len() {
        let e: f64 = x[s..s + w].iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if (e / w as f64).sqrt() >= 0.5 * rms {
            let mut best = 0f64;
            for lag in lo..=hi {
                let (mut a, mut e2) = (0f64, 0f64);
                for i in 0..w {
                    a += f64::from(x[s + i]) * f64::from(x[s + i + lag]);
                    e2 += f64::from(x[s + i + lag]) * f64::from(x[s + i + lag]);
                }
                best = best.max(a / (e * e2 + 1e-20).sqrt());
            }
            if best > 0.3 {
                all.push(10.0 * (best / (1.0 - best.min(0.9999))).log10());
            }
        }
        s += hop;
    }
    all.sort_by(f64::total_cmp);
    all.get(all.len() / 2).copied().unwrap_or(f64::NEG_INFINITY)
}

/// `BURITI_TEST_KOKORO_ZH_DIR` = the folder of `kokoro-82m-zh`; `BURITI_TEST_KOKORO_VOICE` = a voice; `BURITI_TEST_KOKORO_OUT` = a folder for the WAV file.
#[test]
#[ignore = "needs the real files of kokoro-82m-zh: set BURITI_TEST_KOKORO_ZH_DIR"]
fn a72_kokorozh_real_file_speaks() {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let Some(dir) = get("BURITI_TEST_KOKORO_ZH_DIR") else {
        return;
    };
    let started = std::time::Instant::now();
    let m = load(Path::new(&dir), "zh").unwrap();
    let loaded = started.elapsed().as_secs_f64();
    let voice = get("BURITI_TEST_KOKORO_VOICE").unwrap_or_else(|| m.voices()[0].id.clone());
    let (r, samples) = speak(&m, &voice, "清晨，一条小船驶过平静的河面。该模型从专业数据集中添加了100名中文使用者。");
    let all = started.elapsed().as_secs_f64();
    let secs = samples.len() as f64 / 24000.0;
    let peak = samples.iter().fold(0f32, |a, v| a.max(v.abs()));
    let rms = (samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / samples.len().max(1) as f64).sqrt();
    let hnr = harmonics_to_noise(&samples, 24000);
    println!("kokoro zh {voice}: {secs:.2} s of speech, load {loaded:.1} s, speak {:.1} s, peak {peak:.3}, level {rms:.4}, harmonics-to-noise {hnr:.1} dB, dropped {:?}", all - loaded, r.dropped);
    if let Some(out) = get("BURITI_TEST_KOKORO_OUT") {
        let p = Path::new(&out).join(format!("kokoro-zh-{voice}.wav"));
        std::fs::write(&p, super::wav::wav_bytes(&Audio { samples: samples.clone(), sample_rate: 24000 }, "Synthetic speech, Buriti test")).unwrap();
        println!("written: {}", p.display());
    }
    assert_eq!(r.dropped_count, 0, "every symbol is in the vocabulary");
    assert!((4.0..25.0).contains(&secs), "{secs} s for two sentences");
    assert!(samples.iter().all(|v| v.is_finite()) && rms > 0.003, "not silence");
    // the hoarse half-precision graph gave 6.4 dB for zf_001 and the full-precision one 14.4 dB (the maker's own sample 12.3 dB); male voices measure lower
    if voice.starts_with("zf_") {
        assert!(hnr >= 10.0, "the voice is hoarse: harmonics-to-noise {hnr:.1} dB");
    }
}
