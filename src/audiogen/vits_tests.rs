//! Tests of `vits.rs` (a74): the text rules on synthetic configs, the chunks, the calls a synthesis makes to a fake graph, the folder
//! detection, the catalog entries, and one `#[ignore]` test for a real voice folder.
//!
//! Planted defects of `BURITI_PLANT_A74_VOICES` caught here: 10 no blank, 11 the blank only between the ids, 12 capital letters kept,
//! 13 a letter with an unknown mark is left out whole, 14 the scales in the wrong order, 15 the speed multiplies the length, 16 no silence
//! between chunks, 17 an unknown character becomes the id 0, 18 the chunk limit is not applied, 19 the same noise for every chunk, 20 a speed
//! on a fixed-speed graph is accepted, 21 another language is accepted, 22 audio that is not numbers is passed on, 23 a symbol of two
//! characters is not matched, 24 the name of a special symbol typed in a text is read as that symbol, 25 a mark the voice does not know
//! alone is not joined to its letter.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::types::SpeakRequest;
use super::vits::{chunk_text, Cfg, Cleaner, Graph, Vits, GAP_SECONDS, MAX_CHUNK_CHARS, PARAGRAPH_GAP_SECONDS};

/// A small config in the phoonnx layout: `<PAD>` 0, `! , .` 1 to 3, `a b e o` 4 to 7, e with a dot below 8, the combining acute 9, a with a
/// grave 10, the blank character 11, `<unk>` 12, the Bengali letter DDA with its dot as ONE symbol 13, DDA 14, the dot 15, `-` 16, `<BLNK>` 17,
/// o with a grave 18, o with a dot below 19, the combining grave 20, the dotted DDA written as one character (U+09DC) 21. NOT in it: e with an acute, the combining dot below, the circumflex.
const MINI: &str = r#"{
 "phoonnx_version": "1.0", "engine": "coqui", "phoneme_type": "graphemes", "alphabet": "unicode", "lang_code": "ha",
 "audio": {"sample_rate": 22050}, "num_symbols": 18, "num_speakers": 1, "num_langs": 1,
 "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
 "phoneme_id_map": {"<PAD>": 0, "!": 1, ",": 2, ".": 3, "a": 4, "b": 5, "e": 6, "o": 7, "\u1eb9": 8, "\u0301": 9, "\u00e0": 10, " ": 11,
   "<unk>": 12, "\u09a1\u09bc": 13, "\u09a1": 14, "\u09bc": 15, "-": 16, "<BLNK>": 17, "\u00f2": 18, "\u1ecd": 19, "\u0300": 20, "\u09dc": 21},
 "pad": "<PAD>", "blank": "<BLNK>", "bos": null, "eos": null, "add_blank_char": true, "add_blank_word": false, "use_eos_bos": false,
 "blank_at_start": true, "blank_at_end": true, "word_sep_token": " ", "blank_between": "tokens_and_words"
}"#;

/// The layout of the Khmer voice: the id is the position in `vocab`.
const META: &str = r#"{"vocab": ["_", "~", "^", "@", "a", "b", " "], "add_blank": true, "sample_rate": 22050, "pad": "_", "bos": "^", "eos": "~", "blank": "@", "input_names": ["x", "x_lengths"]}"#;

const B: i64 = 17;

fn mini() -> Cfg {
    Cfg::parse_phoonnx(MINI).expect("the small config parses")
}

fn ids(c: &Cfg, text: &str) -> Vec<i64> {
    c.encode(&c.clean(text)).0
}

fn code_of(e: &str) -> String {
    serde_json::from_str::<serde_json::Value>(e).ok().and_then(|v| v.get("code").and_then(|c| c.as_str().map(str::to_string))).unwrap_or_default()
}

type Calls = Arc<Mutex<Vec<(Vec<i64>, [f32; 3], u64)>>>;

/// A graph that records its calls and returns `per_id` samples of `value` for each id.
struct Fake {
    scales: bool,
    calls: Calls,
    per_id: usize,
    value: f32,
}

impl Graph for Fake {
    fn takes_scales(&self) -> bool {
        self.scales
    }
    fn run(&self, ids: &[i64], scales: [f32; 3], seed: u64, _cancel: &AtomicBool) -> Result<Vec<f32>, String> {
        self.calls.lock().unwrap().push((ids.to_vec(), scales, seed));
        Ok(vec![self.value; ids.len() * self.per_id])
    }
}

fn voice(cfg: Cfg, scales: bool, value: f32) -> (Vits, Calls) {
    let calls: Calls = Arc::new(Mutex::new(Vec::new()));
    (Vits::from_parts(cfg, Box::new(Fake { scales, calls: calls.clone(), per_id: 100, value })), calls)
}

fn req(text: &str, lang: &str, speed: f32) -> SpeakRequest {
    SpeakRequest { text: text.to_string(), voice: "openbible".to_string(), speed, lang: lang.to_string() }
}

// ------------------------------------------------------------------------------------------------ the text

/// Catches plants 10 and 11.
#[test]
fn a74_voices_ids_have_the_blank_before_between_and_after() {
    let c = mini();
    assert_eq!(ids(&c, "ab a"), vec![B, 4, B, 5, B, 11, B, 4, B]);
    assert_eq!(ids(&c, "a"), vec![B, 4, B]);
    // the Khmer layout: the blank is the character named by the file
    let k = Cfg::parse_meta(META).unwrap();
    assert_eq!(ids(&k, "ab"), vec![3, 4, 3, 5, 3]);
    assert_eq!((k.lang.as_str(), k.sample_rate, k.scales), ("km", 22050, None));
    // a config that asks for no blank gives the plain ids
    let plain = Cfg::parse_phoonnx(&MINI.replace("\"add_blank_char\": true", "\"add_blank_char\": false")).unwrap();
    assert_eq!(ids(&plain, "ab"), vec![4, 5]);
    // and one without the blank at the two ends
    let inner = Cfg::parse_phoonnx(&MINI.replace("\"blank_at_start\": true, \"blank_at_end\": true", "\"blank_at_start\": false, \"blank_at_end\": false")).unwrap();
    assert_eq!(ids(&inner, "ab"), vec![4, B, 5]);
}

/// Catches plant 12.
#[test]
fn a74_voices_text_is_lower_case_composed_and_single_spaced() {
    let c = mini();
    assert_eq!(c.clean("  AB\t\n a  "), "ab a");
    assert_eq!(ids(&c, "AB"), vec![B, 4, B, 5, B]);
    // the cleaner does not join marks (the ids do, see the test of the marks)
    assert_eq!(c.clean("A\u{0300}"), "a\u{0300}");
    assert_eq!(ids(&c, "\u{00c0}"), vec![B, 10, B]);
    // the basic cleaner keeps every mark; the other Coqui cleaner replaces some
    assert_eq!(c.cleaner, Cleaner::Basic);
    assert_eq!(c.clean("a; b: (a-b) - \"e\""), "a; b: (a-b) - \"e\"");
    let mut m = mini();
    m.cleaner = Cleaner::Multilingual;
    assert_eq!(m.clean("a; b: (a-b) - \"e\""), "a, b, a-b e");
}

/// Catches plants 13, 17 and 25.
#[test]
fn a74_voices_a_letter_with_an_unknown_mark_keeps_its_base() {
    let c = mini();
    // e + combining dot below: the voice knows the dot only joined to the letter; an acute after it is a symbol of its own
    assert_eq!(c.encode(&c.clean("E\u{0323}")), (vec![B, 8, B], vec![]));
    assert_eq!(ids(&c, "e\u{0323}\u{0301}"), vec![B, 8, B, 9, B]);
    // o with a grave + dot below is o with a dot below + grave, and the voice knows both of these
    assert_eq!(c.encode(&c.clean("\u{00f2}\u{0323}a")), (vec![B, 19, B, 20, B, 4, B], vec![]));
    // a + combining grave: the voice knows the letter, the mark AND the joined letter: the joined one, as composed text has it
    assert_eq!(ids(&c, "A\u{0300}b"), vec![B, 10, B, 5, B]);
    // what composing leaves alone is read as written: two letters, a mark after a blank, the Bengali letter and its dot apart
    assert_eq!(ids(&c, "ab"), vec![B, 4, B, 5, B]);
    assert_eq!(ids(&c, "a \u{0300}"), vec![B, 4, B, 11, B, 20, B]);
    // composing would take the one-character dotted letter apart: the voice knows it whole and reads it whole
    assert_eq!(ids(&c, "a\u{09dc}b"), vec![B, 4, B, 21, B, 5, B]);
    // e with an acute is not a symbol: its two parts are
    assert_eq!(c.encode(&c.clean("\u{00e9}")), (vec![B, 6, B, 9, B], vec![]));
    // o with a circumflex: the mark is unknown, the letter stays
    assert_eq!(c.encode(&c.clean("\u{00f4}")), (vec![B, 7, B], vec![]));
    // e with a dot below and an acute: both are symbols as written
    assert_eq!(ids(&c, "\u{1eb9}\u{0301}"), vec![B, 8, B, 9, B]);
    // nothing known: left out and reported, never the padding id
    let (got, dropped) = c.encode(&c.clean("axb7"));
    assert_eq!(got, vec![B, 4, B, 5, B]);
    assert_eq!(dropped, vec!['x', '7']);
    assert!(!got.contains(&0));
}

/// Catches plant 23.
#[test]
fn a74_voices_a_symbol_of_two_characters_is_one_id() {
    let c = mini();
    assert_eq!(ids(&c, "\u{09a1}\u{09bc}"), vec![B, 13, B]);
    assert_eq!(ids(&c, "\u{09a1}a\u{09bc}"), vec![B, 14, B, 4, B, 15, B]);
    assert_eq!(ids(&c, "a\u{09a1}\u{09bc}b"), vec![B, 4, B, 13, B, 5, B]);
}

/// Catches plant 24.
#[test]
fn a74_voices_special_names_in_a_text_are_not_symbols() {
    let c = mini();
    let (got, dropped) = c.encode(&c.clean("a<unk>b"));
    assert_eq!(got, vec![B, 4, B, 5, B]);
    assert_eq!(dropped, vec!['<', 'u', 'n', 'k', '>']);
    // the Khmer layout names its special symbols with single characters: typed, they are left out
    let k = Cfg::parse_meta(META).unwrap();
    let (got, dropped) = k.encode(&k.clean("a@b_"));
    assert_eq!(got, vec![3, 4, 3, 5, 3]);
    assert_eq!(dropped, vec!['@', '_']);
}

#[test]
fn a74_voices_a_config_the_engine_cannot_serve_is_refused() {
    let bad = |from: &str, to: &str| Cfg::parse_phoonnx(&MINI.replace(from, to)).unwrap_err();
    assert!(bad("\"phoneme_type\": \"graphemes\"", "\"phoneme_type\": \"espeak\"").contains("text-to-phoneme"));
    assert!(bad("\"num_speakers\": 1", "\"num_speakers\": 4").contains("several speakers"));
    assert!(bad("\"use_eos_bos\": false", "\"use_eos_bos\": true").contains("not supported"));
    assert!(bad("\"add_blank_word\": false", "\"add_blank_word\": true").contains("not supported"));
    assert!(bad("\"blank\": \"<BLNK>\"", "\"blank\": \"<NONE>\"").contains("blank symbol"));
    assert!(bad("\"sample_rate\": 22050", "\"sample_rate\": 7").contains("sample rate"));
    assert!(bad("\"length_scale\": 1.0", "\"length_scale\": 0.0").contains("length scale"));
    assert!(bad("\"a\": 4", "\"a\": \"x\"").contains("no single id"));
    assert!(Cfg::parse_phoonnx("{\"phoneme_type\": \"graphemes\", \"audio\": {\"sample_rate\": 22050}}").unwrap_err().contains("phoneme_id_map"));
    assert!(Cfg::parse_phoonnx("not json").unwrap_err().contains("not valid JSON"));
    assert!(Cfg::parse_meta("{\"vocab\": [], \"sample_rate\": 22050}").unwrap_err().contains("no symbol"));
    assert!(Cfg::parse_meta("{\"vocab\": [\"a\"], \"add_blank\": true, \"sample_rate\": 22050}").unwrap_err().contains("names no blank"));
    // the Piper way of writing one id (a list of one number) is read
    let piper = Cfg::parse_phoonnx(&MINI.replace("\"a\": 4", "\"a\": [4]")).unwrap();
    assert_eq!(ids(&piper, "a"), vec![B, 4, B]);
}

// ------------------------------------------------------------------------------------------------ chunks

/// Catches plant 18.
#[test]
fn a74_voices_chunks_follow_sentences_paragraphs_and_the_limit() {
    let text = "Aba baba aba. Baba aba! Aba?\n\nBa ba.\nAb ab";
    let got = chunk_text(text, 14);
    assert_eq!(
        got,
        vec![("Aba baba aba.".to_string(), false), ("Baba aba! Aba?".to_string(), true), ("Ba ba. Ab ab".to_string(), true)],
        "sentences are packed up to the limit, a paragraph closes its chunk, a single line break is a blank"
    );
    for (c, _) in chunk_text(text, 9) {
        assert!(c.chars().count() <= 9, "'{c}' is longer than the limit");
    }
    // a full stop inside a number does not end a sentence; the Khmer and the Bengali full stops end one without a blank after them
    assert_eq!(chunk_text("a 3.5 b. c", 100), vec![("a 3.5 b. c".to_string(), true)]);
    assert_eq!(chunk_text("\u{1780}\u{17d4}\u{1781}\u{17d4}", 2), vec![("\u{1780}\u{17d4}".to_string(), false), ("\u{1781}\u{17d4}".to_string(), true)]);
    assert_eq!(chunk_text("\u{0995}\u{0964}\u{0996}", 2), vec![("\u{0995}\u{0964}".to_string(), false), ("\u{0996}".to_string(), true)]);
    // a run without a blank is cut at the limit
    let long = "a".repeat(70);
    let lens: Vec<usize> = chunk_text(&long, 30).iter().map(|(c, _)| c.chars().count()).collect();
    assert_eq!(lens, vec![30, 30, 10]);
    assert!(chunk_text(" \n\n \r\n", 10).is_empty());
}

// ------------------------------------------------------------------------------------------------ a synthesis

/// Catches plants 14, 15, 16 and 19.
#[test]
fn a74_voices_a_synthesis_calls_the_graph_once_per_chunk() {
    let (v, calls) = voice(mini(), true, 0.25);
    let progress: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
    let (audio, report) = v.synthesize_report(&req("Aba. Aba baba!\n\nBa.", "ha", 2.0), &AtomicBool::new(false), &|d, t| progress.lock().unwrap().push((d, t))).unwrap();
    let calls = calls.lock().unwrap();
    assert_eq!(calls.len(), 2, "one call for each paragraph");
    assert_eq!(report.chunks, 2);
    assert_eq!(*progress.lock().unwrap(), vec![(0, 2), (1, 2), (2, 2)]);
    // "aba. aba baba!" is 14 characters: 14 ids and 15 blanks; "ba." is 3 and 4
    assert_eq!((calls[0].0.len(), calls[1].0.len()), (29, 7));
    assert_eq!(calls[1].0, vec![B, 5, B, 4, B, 3, B]);
    // noise, length divided by the speed, noise of the durations
    for c in calls.iter() {
        assert_eq!(c.1, [0.667, 0.5, 0.8]);
    }
    assert_ne!(calls[0].2, calls[1].2, "each chunk has its own noise");
    let gap = (PARAGRAPH_GAP_SECONDS * 22050f32).round() as usize;
    assert_eq!(audio.sample_rate, 22050);
    assert_eq!(audio.samples.len(), 29 * 100 + gap + 7 * 100);
    assert!(audio.samples[29 * 100..29 * 100 + gap].iter().all(|s| *s == 0.0), "silence between the paragraphs");
    assert_eq!(audio.samples[29 * 100 + gap + 350], 0.25);
    assert_eq!((audio.samples[0], audio.samples[1450]), (0.0, 0.25), "a short fade at the start of a chunk");
    // the same request gives the same noise, another text another
    let (v2, calls2) = voice(mini(), true, 0.25);
    v2.synthesize_report(&req("Aba. Aba baba!\n\nBa.", "ha", 2.0), &AtomicBool::new(false), &|_, _| {}).unwrap();
    v2.synthesize_report(&req("Aba. Aba baba!\n\nBa!", "ha", 2.0), &AtomicBool::new(false), &|_, _| {}).unwrap();
    let c2 = calls2.lock().unwrap();
    assert_eq!((c2[0].2, c2[1].2), (calls[0].2, calls[1].2));
    assert_ne!(c2[2].2, calls[0].2);
    // two sentences of one paragraph that do not fit one chunk are parted by the short gap
    let (v3, calls3) = voice(mini(), true, 0.25);
    let s = format!("{}. {}.", "ab ".repeat(50).trim(), "ba ".repeat(50).trim());
    assert!(s.chars().count() > MAX_CHUNK_CHARS);
    let (a3, _) = v3.synthesize_report(&req(&s, "ha", 1.0), &AtomicBool::new(false), &|_, _| {}).unwrap();
    let c3 = calls3.lock().unwrap();
    assert_eq!(c3.len(), 2);
    assert_eq!(c3[0].1, [0.667, 1.0, 0.8]);
    let short = (GAP_SECONDS * 22050f32).round() as usize;
    assert_eq!(a3.samples.len(), (c3[0].0.len() + c3[1].0.len()) * 100 + short);
}

/// Catches plants 20, 21 and 22.
#[test]
fn a74_voices_requests_the_voice_cannot_serve_are_refused() {
    let quiet = AtomicBool::new(false);
    let go = |v: &Vits, r: SpeakRequest| v.synthesize_report(&r, &quiet, &|_, _| {}).map(|(a, _)| a.samples.len());
    let (v, _) = voice(mini(), true, 0.25);
    assert_eq!(code_of(&go(&v, req("aba", "yo", 1.0)).unwrap_err()), "err_tts_lang_unsupported");
    assert!(go(&v, req("aba", "ha-NG", 1.0)).is_ok() && go(&v, req("aba", "HA", 1.0)).is_ok());
    assert_eq!(code_of(&go(&v, req("aba", "ha", 3.0)).unwrap_err()), "err_tts_speed_range");
    assert_eq!(code_of(&go(&v, req("aba", "ha", f32::NAN)).unwrap_err()), "err_tts_speed_range");
    assert_eq!(code_of(&go(&v, req("123 ... !", "ha", 1.0)).unwrap_err()), "err_tts_empty_text");
    assert_eq!(code_of(&go(&v, req("", "ha", 1.0)).unwrap_err()), "err_tts_empty_text");
    // a graph without the scales input has one speed
    let (fixed, calls) = voice(Cfg::parse_meta(META).unwrap(), false, 0.25);
    assert_eq!(code_of(&go(&fixed, req("ab", "km", 1.5)).unwrap_err()), "err_tts_speed_fixed");
    assert!(calls.lock().unwrap().is_empty(), "refused before the graph runs");
    assert!(go(&fixed, req("ab", "km", 1.0)).is_ok());
    // audio that is not numbers, or louder than full scale
    let (nan, _) = voice(mini(), true, f32::NAN);
    assert_eq!(code_of(&go(&nan, req("aba", "ha", 1.0)).unwrap_err()), "err_tts_bad_audio");
    let (loud, _) = voice(mini(), true, -3.0);
    let (a, _) = loud.synthesize_report(&req("aba", "ha", 1.0), &quiet, &|_, _| {}).unwrap();
    assert!(a.samples.iter().all(|s| (-1.0..=1.0).contains(s)) && a.samples[350] == -1.0);
    // a cancel stops before the next chunk
    let stop = AtomicBool::new(true);
    let (v, calls) = voice(mini(), true, 0.25);
    assert_eq!(code_of(&v.synthesize_report(&req("aba", "ha", 1.0), &stop, &|_, _| {}).unwrap_err()), "err_tts_cancelled");
    assert!(calls.lock().unwrap().is_empty());
}

/// Catches plant 17 (with the test of the marks above).
#[test]
fn a74_voices_what_the_voice_does_not_know_is_reported_and_not_spoken() {
    let (v, calls) = voice(mini(), true, 0.25);
    let (_, report) = v.synthesize_report(&req("ab x1x", "ha", 1.0), &AtomicBool::new(false), &|_, _| {}).unwrap();
    assert_eq!((report.dropped_count, report.dropped.clone()), (3, vec!['x', '1']));
    assert_eq!(calls.lock().unwrap()[0].0, vec![B, 4, B, 5, B, 11, B]);
}

// ------------------------------------------------------------------------------------------------ folders and the catalog

#[test]
fn a74_voices_a_folder_is_known_by_its_config() {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!("buriti-vits-test-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    assert!(!Vits::is_folder(&dir), "an empty folder");
    // the config of another family (Kokoro, Kitten) is not ours
    std::fs::write(dir.join("config.json"), "{\"vocab\": {\"a\": 1}, \"sample_rate\": 24000}").unwrap();
    assert!(!Vits::is_folder(&dir));
    std::fs::write(dir.join("config.json"), MINI).unwrap();
    assert!(Vits::is_folder(&dir));
    let c = Vits::config_of(&dir).unwrap();
    assert_eq!((c.lang.as_str(), c.sample_rate, c.scales), ("ha", 22050, Some([0.667, 1.0, 0.8])));
    // no graph in the folder: an error in English, not a panic
    assert!(Vits::load(&dir).err().unwrap().contains(".onnx"));
    std::fs::remove_file(dir.join("config.json")).unwrap();
    std::fs::write(dir.join("tts_meta.json"), META).unwrap();
    assert!(Vits::is_folder(&dir));
    assert_eq!(Vits::config_of(&dir).unwrap().lang, "km");
    let _ = std::fs::remove_dir_all(&dir);
}

fn is_hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

#[test]
fn a74_voices_the_catalog_entries_are_well_formed() {
    use crate::audiogen_catalog::{all, find, speaks, VITS_ENTRIES};
    assert_eq!(VITS_ENTRIES.iter().map(|e| e.langs[0]).collect::<Vec<_>>(), vec!["ha", "ig", "yo", "km", "bn"]);
    for e in VITS_ENTRIES {
        assert!(e.id.starts_with("vits-") && e.id.ends_with(&format!("-{}", e.langs[0])), "{}: the id ends with the language", e.id);
        assert_eq!(all().iter().filter(|x| x.id == e.id).count(), 1, "{}: the id is in the catalog once", e.id);
        assert!(find(e.id).is_some() && speaks(e, e.langs[0]) && !speaks(e, "pt-BR"));
        assert!(e.experimental && e.available && e.planned.is_empty() && e.langs.len() == 1, "{}: experimental until a person heard it", e.id);
        assert!(e.speed_note.contains("nobody has heard it"), "{}: the note says that nobody heard it", e.id);
        assert_eq!((e.sample_rate, e.voices.len()), (22_050, 1), "{}", e.id);
        assert!(matches!(e.voices[0].gender, "" | "female" | "male"));
        // one graph and one config, pinned to a full revision, with the hash of each
        assert_eq!(e.files.len(), 2, "{}", e.id);
        assert_eq!(e.files.iter().filter(|f| f.name.ends_with(".onnx")).count(), 1, "{}: exactly one graph (the loader asks for it)", e.id);
        assert!(e.files.iter().any(|f| f.name == "config.json" || f.name == "tts_meta.json"), "{}", e.id);
        for f in e.files {
            assert!(is_hex(f.sha256, 64), "{}: {}", e.id, f.name);
            let rest = f.url.strip_prefix("https://huggingface.co/").unwrap_or_else(|| panic!("{}: not on the Hub", f.url));
            let rev = rest.split("/resolve/").nth(1).and_then(|r| r.split('/').next()).unwrap_or("");
            assert!(is_hex(rev, 40), "{}: pinned to a full revision", f.url);
            assert!(f.url.ends_with(&format!("/{}", f.name)), "{}: the folder is flat with the names of the repository", f.url);
            assert!(f.size > 0 && f.size <= 120_000_000, "{}: {}", e.id, f.name);
        }
        // the licence and what it asks are shown
        assert!(!e.credits.is_empty() && e.credits.iter().any(|c| c.contains("https://huggingface.co/")), "{}: the credit names the makers", e.id);
        match e.license {
            "CC BY-SA 4.0" => {
                assert_eq!(e.license_url, "https://creativecommons.org/licenses/by-sa/4.0/");
                assert!(e.license_note.contains("give credit") && e.license_note.contains("changed version") && e.license_note.contains("same licence"), "{}: the share-alike term in plain words", e.id);
                assert!(e.credits.iter().any(|c| c.contains("CC BY-SA 4.0")) && e.credits.iter().any(|c| c.contains("legalcode")), "{}", e.id);
            }
            "Apache License 2.0" => assert!(e.license_note.contains("Apache License 2.0") && e.license_note.contains("does not say what recordings"), "{}", e.id),
            other => panic!("{}: the licence {other} was not accepted for a voice", e.id),
        }
    }
}

// ------------------------------------------------------------------------------------------------ the real files

/// A sentence for each voice (written by AI, never read by a native speaker).
fn sentence_for(lang: &str) -> &'static str {
    match lang {
        "ha" => "Ƙaramin jirgin ruwa ya ƙetare kogin da sassafe.",
        "ig" => "Obere ụgbọ mmiri ahụ gafere osimiri n'isi ụtụtụ.",
        "yo" => "Ọkọ̀ ojú omi kékeré náà kọjá odò ní kùtùkùtù òwúrọ̀.",
        "km" => "ទូកតូចបានឆ្លងទន្លេដ៏ស្ងប់ស្ងាត់នៅពេលព្រឹកព្រលឹម។",
        "bn" => "ছোট নৌকাটি ভোরবেলা শান্ত নদী পার হলো।",
        _ => "aba",
    }
}

/// The real files of ONE voice: set `BURITI_TEST_VITS` to its folder (the graph and its `config.json` or `tts_meta.json`), optionally
/// `BURITI_TEST_VITS_TEXT`, `BURITI_TEST_VITS_SPEED` and `BURITI_TEST_VITS_OUT` (a WAV to write; a file `<out>.stage.txt` gets one line BEFORE
/// each stage, so that a machine that stops says where). `cargo test a74_voices_real -- --ignored --nocapture`, or the test executable with
/// `a74_voices_real --ignored --nocapture`. It proves that the graph runs to the end and gives audio that is not silent, not broken and about as
/// long as the words need; it does NOT prove that the speech is intelligible or sounds right: that is for a listener and for the
/// harmonics-to-noise measure against the maker's sample.
#[test]
#[ignore]
fn a74_voices_real_voice_speaks_a_sentence() {
    let Ok(dir) = std::env::var("BURITI_TEST_VITS") else {
        eprintln!("BURITI_TEST_VITS is not set: skipped");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let out = std::env::var("BURITI_TEST_VITS_OUT").ok();
    let stage = |s: &str| {
        eprintln!("stage: {s}");
        if let Some(o) = &out {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(format!("{o}.stage.txt")) {
                let _ = writeln!(f, "{s}");
                let _ = f.sync_all();
            }
        }
    };
    stage("read the config");
    let cfg = Vits::config_of(&dir).expect("the config of the real voice parses");
    let text = std::env::var("BURITI_TEST_VITS_TEXT").unwrap_or_else(|_| sentence_for(&cfg.lang).to_string());
    let speed: f32 = std::env::var("BURITI_TEST_VITS_SPEED").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0);
    let cleaned = cfg.clean(&text);
    let (ids, dropped) = cfg.encode(&cleaned);
    eprintln!("language {:?}, {} Hz, scales {:?}, cleaner {:?}", cfg.lang, cfg.sample_rate, cfg.scales, cfg.cleaner);
    eprintln!("{} characters after cleaning, {} ids (blanks included), not known to the voice: {:?}", cleaned.chars().count(), ids.len(), dropped);
    eprintln!("ids: {ids:?}");
    stage("load the graph");
    let t0 = std::time::Instant::now();
    let m = Vits::load(&dir).expect("the real voice loads");
    eprintln!("loaded in {:.1} s", t0.elapsed().as_secs_f32());
    stage("speak");
    let t1 = std::time::Instant::now();
    let lang = cfg.lang.clone();
    let (a, report) = m.synthesize_report(&req(&text, &lang, speed), &AtomicBool::new(false), &|d, t| eprintln!("chunk {d}/{t} at {:.1} s", t1.elapsed().as_secs_f32())).expect("the real voice speaks");
    stage("measure");
    let secs = a.samples.len() as f32 / a.sample_rate as f32;
    let peak = a.samples.iter().fold(0f32, |p, v| p.max(v.abs()));
    let rms = (a.samples.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.samples.len().max(1) as f64).sqrt();
    eprintln!("{secs:.2} s of audio in {:.1} s ({} chunk(s)), peak {peak:.3}, rms {rms:.4}, left out {}", t1.elapsed().as_secs_f32(), report.chunks, report.dropped_count);
    if let Some(o) = &out {
        std::fs::write(o, crate::audiogen::wav::wav_bytes(&a, "a74 voices test")).unwrap();
        eprintln!("wrote {o}");
    }
    stage("done");
    assert!(a.samples.iter().all(|v| v.is_finite()));
    assert!(peak > 0.02 && peak <= 1.0, "peak {peak}");
    assert!(rms > 0.005, "rms {rms}: the audio is silent");
    assert!((0.8..40.0).contains(&secs), "{secs} s is not a plausible length");
    assert!(dropped.len() * 5 <= cleaned.chars().count(), "the voice does not know more than a fifth of the characters of its own language: {dropped:?}");
}
