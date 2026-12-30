//! Tests of `kokoro.rs` (a71): the two corrections of the published graph against the formulas of the reference written again in f64, the loader on
//! a folder made here (a tiny graph with the same inputs and outputs), and the symbols of every language against the vocabulary of the real
//! `config.json`. Planted defects 4 to 10 of `BURITI_PLANT_A71_KOKORO` (1 to 3 are caught in `tts/g2p/ja_kokoro.rs`).

use std::sync::atomic::AtomicBool;

use super::engine::AudioModel;
use super::kokoro::{add_source_noise, fix_overlap, info_of, is_folder, load, VOICES};
use super::npy_tests::tmp_dir;
use super::types::{Audio, SpeakRequest};
use crate::onnx::testkit::{f32t, i64t, Mb, A};
use crate::onnx::Session;

/// The 114 symbols of the `vocab` of `hexgrad/Kokoro-82M/config.json` (revision f3ff3571791e39611d31c381e3a41a3af07b4987).
const SYMBOLS: &str = ";:,.!?—…\"()“” \u{303}ʣʥʦʨᵝ\u{ab67}AIOQSTWYᵊabcdefhijklmnopqrstuvwxyzɑɐɒæβɔɕçɖðʤəɚɛɜɟɡɥɨɪʝɯɰŋɳɲɴøɸθœɹɾɻʁɽʂʃʈʧʊʋʌɣɤχʎʒʔˈˌːʰʲ↓→↗↘ᵻ";

fn config_json() -> String {
    let m: serde_json::Map<String, serde_json::Value> = SYMBOLS.chars().enumerate().map(|(i, c)| (c.to_string(), (i + 1).into())).collect();
    serde_json::json!({ "vocab": m }).to_string()
}

fn req(lang: &str, voice: &str, text: &str) -> SpeakRequest {
    SpeakRequest { text: text.to_string(), voice: voice.to_string(), speed: 1.0, lang: lang.to_string() }
}

// ------------------------------------------------------------------------------------------------ the overlap-add

/// Squared periodic Hann window of 20 (`TorchSTFT` in `kokoro/istftnet.py`: `get_window`, `periodic=True`).
fn sq(n: usize) -> f64 {
    let s = (std::f64::consts::PI * n as f64 / 20.0).sin();
    s.powi(4)
}

#[test]
fn a71_kokoro_the_overlap_add_becomes_the_one_of_the_reference() {
    // `torch.istft`: y[p] = sum over frames of (frame * window) / sum over frames of window^2, and half a frame cut at each side. The export leaves the
    // numerator as it is, except where its one-frame constant is not zero (p < 20), which it divides by that constant.
    let one: Vec<f32> = (0..20).map(|n| sq(n) as f32).collect();
    for frames in [2usize, 3, 25] {
        let len = 5 * (frames - 1);
        let signal = |p: usize| 0.4 * (p as f64 * 0.37).sin() + 0.1;
        let mut num = vec![0f64; 5 * (frames - 1) + 20];
        let mut env = vec![0f64; num.len()];
        for f in 0..frames {
            for n in 0..20 {
                // a frame of a real signal, windowed on analysis and on synthesis
                num[5 * f + n] += signal(5 * f + n) * sq(n);
                env[5 * f + n] += sq(n);
            }
        }
        let mut wave: Vec<f32> = (0..len).map(|i| i + 10).map(|p| if p < 20 && one[p] > 1.2e-7 { (num[p] / f64::from(one[p])) as f32 } else { num[p] as f32 }).collect();
        fix_overlap(&mut wave, &one);
        for (i, &v) in wave.iter().enumerate() {
            let want = num[i + 10] / env[i + 10];
            assert!((want - signal(i + 10)).abs() < 1e-9, "the reference gives the signal back");
            assert!((f64::from(v) - want).abs() < 1e-4, "{frames} frames, sample {i}: {v} instead of {want}");
        }
    }
    // an export without the constant is not touched
    let mut w = vec![0.5f32; 600];
    fix_overlap(&mut w, &[]);
    assert_eq!(w, vec![0.5f32; 600]);
}

// ------------------------------------------------------------------------------------------------ the noise

const PREFIX: &str = "/decoder/decoder/generator/m_source/l_sin_gen/";

/// A graph with the two values of the export by their names: `out = sines`, with `sines = x * uv`.
fn source_graph(random: bool) -> Vec<u8> {
    let (sines, uv) = (format!("{PREFIX}Mul_6_output_0"), format!("{PREFIX}Cast_output_0"));
    let mb = Mb::new(20).input("x", 1, &[1, -1, 9]).input("voiced", 9, &[1, -1, 1]);
    let mb = mb.node("Cast", &["voiced"], &[&uv], &[A::I("to", 1)]).node("Mul", &["x", &uv], &[&sines], &[]);
    let mb = if random { mb.node("RandomUniformLike", &["x"], &["r"], &[]).output("r") } else { mb };
    mb.node("Identity", &[&sines], &["out"], &[]).output("out").build()
}

fn run_source(bytes: &[u8], seed: u64) -> Vec<f32> {
    let dir = tmp_dir(&format!("kokoro-noise-{seed}-{}", bytes.len()));
    let p = dir.join("g.onnx");
    std::fs::write(&p, bytes).unwrap();
    let s = Session::load_edited(&p, &add_source_noise).unwrap().compute_in_f32();
    let t = 4000usize;
    let voiced: Vec<bool> = (0..t).map(|i| i < t / 2).collect();
    let outs = s.run(&[("x", f32t(&[1, t, 9], &vec![0.1; t * 9])), ("voiced", crate::onnx::testkit::boolt(&[1, t, 1], &voiced))], seed, &AtomicBool::new(false)).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    outs.into_iter().find(|(n, _)| n == "out").unwrap().1.f32s().unwrap().to_vec()
}

fn mean_std(v: &[f32]) -> (f64, f64) {
    let m = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    (m, (v.iter().map(|&x| (f64::from(x) - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt())
}

#[test]
fn a71_kokoro_the_noise_of_the_source_is_put_back() {
    // `SineGen.forward`: sines * uv + randn * (uv * 0.003 + (1 - uv) * 0.1 / 3); 18000 numbers on each side
    let g = source_graph(false);
    let out = run_source(&g, 7);
    let (voiced, unvoiced) = out.split_at(out.len() / 2);
    let ((mv, sv), (mu, su)) = (mean_std(voiced), mean_std(unvoiced));
    assert!((mv - 0.1).abs() < 3e-4 && (sv - 0.003).abs() < 2e-4, "voiced: mean {mv}, deviation {sv}");
    assert!(mu.abs() < 2e-3 && (su - 0.1 / 3.0).abs() < 2e-3, "unvoiced: mean {mu}, deviation {su}");
    // the nine harmonics get nine different numbers, and the seed decides them
    assert!(unvoiced[0] != unvoiced[1]);
    assert_eq!(run_source(&g, 7), out);
    assert_ne!(run_source(&g, 8), out);
    // a graph that makes its own random numbers is left alone
    let own = run_source(&source_graph(true), 7);
    assert!(own[own.len() / 2..].iter().all(|&v| v == 0.0));
}

// ------------------------------------------------------------------------------------------------ the folder

/// A graph with the inputs and outputs of the real one: every symbol lasts 1.6 frames (2 after the rounding of the reference) and the wave is flat.
fn tiny_graph() -> Vec<u8> {
    let one: Vec<f32> = (0..20).map(|n| sq(n) as f32).collect();
    Mb::new(20)
        .input("input_ids", 7, &[1, -1])
        .input("style", 1, &[1, 256])
        .input("speed", 1, &[1])
        .init("zero", &f32t(&[1], &[0.0]))
        .init("each", &f32t(&[1], &[1.6]))
        .init("samples", &i64t(&[1], &[1200]))
        .init("level", &f32t(&[1], &[0.3]))
        .init("decoder.decoder.generator.stft.istft.stft.window_sum", &f32t(&[20], &one))
        .node("Cast", &["input_ids"], &["f"], &[A::I("to", 1)])
        .node("Mul", &["f", "zero"], &["z"], &[])
        .node("Add", &["z", "each"], &["d"], &[])
        .node("Div", &["d", "speed"], &["durations"], &[])
        .node("Shape", &["input_ids"], &["t"], &[A::I("start", 1)])
        .node("Mul", &["t", "samples"], &["n"], &[])
        .node("Expand", &["level", "n"], &["waveform"], &[])
        .output("waveform")
        .output("durations")
        .build()
}

fn folder(name: &str, voices: &[&str]) -> std::path::PathBuf {
    let dir = tmp_dir(name);
    std::fs::write(dir.join("model_fp16.onnx"), tiny_graph()).unwrap();
    std::fs::write(dir.join("config.json"), config_json()).unwrap();
    for v in voices {
        std::fs::write(dir.join(format!("{v}.bin")), vec![0u8; 510 * 256 * 4]).unwrap();
    }
    dir
}

#[test]
fn a71_kokoro_loads_a_folder_and_speaks() {
    let dir = folder("kokoro-load", &["pf_dora", "pm_alex", "ef_dora"]);
    assert!(is_folder(&dir) && !AudioModel::is_canora_folder(&dir));
    let m = AudioModel::load_lang(&dir, "pt-BR").unwrap();
    // only the voices of the language, in the order of the list
    let seen: Vec<(&str, &str, &str)> = m.voices().iter().map(|v| (v.id.as_str(), v.label.as_str(), v.gender.as_str())).collect();
    assert_eq!(seen, [("pf_dora", "Dora", "female"), ("pm_alex", "Alex", "male")]);
    let mut audio: Vec<f32> = Vec::new();
    let r = m.synthesize_stream(&req("pt-BR", "alex", "Bom dia."), None, &AtomicBool::new(false), &mut |e| {
        if let super::StreamEvent::Piece(p) = e {
            audio.extend(p.audio.samples);
        }
    });
    let r = r.unwrap();
    assert_eq!((r.chunks, r.dropped_count), (1, 0), "{r:?}");
    // two frames for each symbol and for the two paddings, nothing trimmed; the middle is the level divided by 1.5
    assert!(audio.len() > 4 * 1200 && audio.len() % 1200 == 0, "{}", audio.len());
    assert!((audio[audio.len() / 2] - 0.2).abs() < 1e-5, "{}", audio[audio.len() / 2]);
    // without a language: the first one of the list that has a voice here; a language without a voice is refused
    assert_eq!(AudioModel::load(&dir).unwrap().voices().len(), 2);
    assert_eq!(load(&dir, "es-ES").unwrap().voices()[0].id, "ef_dora");
    let e = load(&dir, "fr").err().unwrap();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_tts_lang_unsupported"));
    let _ = std::fs::remove_dir_all(&dir);
    // a graph alone, or with a voice of another family, is not a Kokoro folder
    let dir = folder("kokoro-none", &["beatriz"]);
    assert!(!is_folder(&dir) && AudioModel::is_canora_folder(&dir));
    let _ = std::fs::remove_dir_all(&dir);
}

/// One sentence for each language, the ones of the "speech" step of the test battery.
const SAY: &[(&str, &str)] = &[
    ("pt-BR", "O pequeno barco atravessou o rio calmo de manhã cedo."),
    ("es-ES", "El barco pequeño cruzó el río tranquilo temprano por la mañana."),
    ("fr", "Le petit bateau a traversé la rivière calme tôt le matin."),
    ("hi", "छोटी नाव ने सुबह जल्दी शांत नदी पार की।"),
    ("it", "La piccola barca ha attraversato il fiume tranquillo la mattina presto."),
    ("ja", "小さな船が朝早く静かな川を渡りました。鈴木さんはかじを見た。"),
];

#[test]
fn a71_kokoro_knows_every_symbol_of_the_front_ends() {
    // English is not here: its front end needs the dictionary of the download (a71_kokoro_real_file_speaks checks it)
    let first: Vec<&str> = VOICES.iter().map(|(_, v)| v[0]).collect();
    let dir = folder("kokoro-symbols", &first);
    for (lang, text) in SAY {
        let m = load(&dir, lang).unwrap();
        let r = m.synthesize_stream(&req(lang, "", text), None, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert!(r.dropped_count == 0, "{lang}: dropped {:?}", r.dropped);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a71_kokoro_the_catalog_offers_what_the_loader_reads() {
    use crate::audiogen_catalog::{speaks, KOKORO_ENTRIES};
    assert_eq!(KOKORO_ENTRIES.len(), VOICES.len());
    for (e, (code, ids)) in KOKORO_ENTRIES.iter().zip(VOICES) {
        assert_eq!(e.id, format!("kokoro-82m-{code}"));
        let lang = crate::audiogen_catalog::canonical_lang(code).unwrap();
        assert!(speaks(e, &lang) || speaks(e, code), "{}: {:?}", e.id, e.langs);
        assert_eq!(e.voices.iter().map(|v| v.id).collect::<Vec<_>>(), ids.to_vec());
        for v in e.voices {
            let i = info_of(v.id);
            assert_eq!((i.label.as_str(), i.gender.as_str()), (v.label, v.gender), "{}", v.id);
            assert!(e.files.iter().any(|f| f.name == format!("{}.bin", v.id) && f.size == 522_240), "{}", v.id);
        }
        for need in [super::kokoro::graph_name(code), "config.json"] {
            assert!(e.files.iter().any(|f| f.name == need), "{}: {need}", e.id);
        }
        assert_eq!(e.files.iter().any(|f| f.name == "cmu_misaki_us.json"), matches!(*code, "en" | "zh"));
        for need in ["jieba_dict.txt", "pinyin_phrases.txt", "pinyin_chars.txt"] {
            assert_eq!(e.files.iter().any(|f| f.name == need), *code == "zh", "{}: {need}", e.id);
        }
        // the Creative Commons credits are shown with the voices that were made from those recordings
        let credits = e.credits.join("\n");
        assert!(credits.contains("SIWIS") && credits.contains("CC BY 4.0"), "{}", e.id);
        assert!(credits.contains("Koniwa") && credits.contains("CC BY 3.0"), "{}", e.id);
        assert!(e.experimental, "{}: nobody listened to it yet", e.id);
    }
}

// ------------------------------------------------------------------------------------------------ the real file

/// `BURITI_TEST_KOKORO_DIR` = a folder with the files of one or more `kokoro-82m-*` entries, flat. `BURITI_TEST_KOKORO_LANG` = the language (`pt-BR` without
/// it), `BURITI_TEST_KOKORO_VOICE` = a voice, `BURITI_TEST_KOKORO_OUT` = a folder for the WAV file (to listen to).
#[test]
#[ignore = "needs the real Kokoro files: set BURITI_TEST_KOKORO_DIR"]
fn a71_kokoro_real_file_speaks() {
    let Ok(dir) = std::env::var("BURITI_TEST_KOKORO_DIR") else {
        return;
    };
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let lang = get("BURITI_TEST_KOKORO_LANG").unwrap_or_else(|| "pt-BR".to_string());
    let text = SAY.iter().find(|(l, _)| *l == lang).map_or("The small boat crossed the quiet river early in the morning.", |(_, t)| *t);
    let started = std::time::Instant::now();
    let m = load(std::path::Path::new(&dir), &lang).unwrap();
    let loaded = started.elapsed().as_secs_f64();
    let voice = get("BURITI_TEST_KOKORO_VOICE").unwrap_or_else(|| m.voices()[0].id.clone());
    let mut samples: Vec<f32> = Vec::new();
    let r = m.synthesize_stream(&req(&lang, &voice, text), None, &AtomicBool::new(false), &mut |e| {
        if let super::StreamEvent::Piece(p) = e {
            samples.extend(p.audio.samples);
        }
    });
    let r = r.unwrap();
    let all = started.elapsed().as_secs_f64();
    let secs = samples.len() as f64 / 24000.0;
    let peak = samples.iter().fold(0f32, |a, v| a.max(v.abs()));
    let clipped = samples.iter().filter(|v| v.abs() >= 1.0).count();
    let (_, rms) = mean_std(&samples);
    println!("kokoro {lang} {voice}: {secs:.2} s of speech, load {loaded:.1} s, speak {:.1} s, peak {peak:.3}, level {rms:.4}, clipped {clipped}, dropped {:?}", all - loaded, r.dropped);
    if let Some(out) = get("BURITI_TEST_KOKORO_OUT") {
        let p = std::path::Path::new(&out).join(format!("kokoro-{lang}-{voice}.wav"));
        std::fs::write(&p, super::wav::wav_bytes(&Audio { samples: samples.clone(), sample_rate: 24000 }, "Synthetic speech, Buriti test")).unwrap();
        println!("written: {}", p.display());
    }
    assert_eq!(r.dropped_count, 0, "every symbol is in the vocabulary");
    assert!((1.5..15.0).contains(&secs), "{secs} s for one sentence");
    assert!(samples.iter().all(|v| v.is_finite()) && rms > 0.003, "not silence");
    assert!(clipped < samples.len() / 1000, "the volume is right: {clipped} samples at the limit");
}
