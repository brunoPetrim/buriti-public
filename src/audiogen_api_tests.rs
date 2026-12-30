//! Tests of the audio generation shell (`audiogen_api.rs`, `audiogen_catalog.rs`, `audiogen_store.rs`) through REAL HTTP with a fake speaker
//! (no engine, no model): the catalog, the request checks, one job at a time, progress, stop, the WAV and its headers, the OpenAI route (key,
//! `response_format`, speed, the 429), the memory refusal, that the text is not logged and that nothing is kept unless asked, and the encrypted
//! list. `BURITI_PLANT_A40_TTSAPI=<n>` plants a defect in the real code (see `audiogen_api::plant`); the tests that must fail with it are named
//! in the comments. Every test name starts with `a40_ttsapi_`.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    audiogen::types::{Audio, SpeakRequest},
    audiogen_api::{self as api, Speaker, RAM_OVERRIDE, SPEAKERS},
    audiogen_catalog::{self as catalog, AudEntry},
    audiogen_store::{self as store, Recipe, Store},
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

const TOKEN: &str = "tok-audiogen-test";
const KEY: &str = "key-audiogen-test";
/// A text that must never be found in a log or (by default) on the disk.
const SECRET: &str = "SEGREDO-TTS-4471 ola mundo.";

// ------------------------------------------------------------------------------------------------ the rig

struct Idle;

#[async_trait]
impl Engine for Idle {
    fn name(&self) -> &'static str {
        "idle"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _r: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _r: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

/// A speaker that makes half a second of tone in `parts` parts of `part_ms` each, counts its calls and remembers the last request.
struct Fake {
    parts: usize,
    part_ms: u64,
    calls: AtomicUsize,
    last: Mutex<Option<SpeakRequest>>,
    last_dir: Mutex<Option<PathBuf>>,
}

fn nap(cancel: &AtomicBool, ms: u64) -> Result<(), String> {
    let mut left = ms;
    while left > 0 {
        if cancel.load(Ordering::SeqCst) {
            return Err("cancelled".into());
        }
        let s = left.min(5);
        std::thread::sleep(Duration::from_millis(s));
        left -= s;
    }
    if cancel.load(Ordering::SeqCst) {
        return Err("cancelled".into());
    }
    Ok(())
}

impl Speaker for Fake {
    fn speak(&self, model_dir: &std::path::Path, req: &SpeakRequest, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Audio, String> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        *self.last.lock().unwrap() = Some(req.clone());
        *self.last_dir.lock().unwrap() = Some(model_dir.to_path_buf());
        for i in 0..self.parts {
            progress(i, self.parts);
            nap(cancel, self.part_ms)?;
        }
        progress(self.parts, self.parts);
        let samples: Vec<f32> = (0..12_000).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        Ok(Audio { samples, sample_rate: 24_000 })
    }
}

struct Rig {
    port: u16,
    dir: PathBuf,
    models: PathBuf,
    state: Arc<AppState>,
    fake: Arc<Fake>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(60)).build().unwrap()
}

/// `with_speaker`: false = no engine in this build.
async fn rig_with(parts: usize, part_ms: u64, with_speaker: bool) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-audiogen-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Idle);
    let dl = crate::download::Downloads::new();
    dl.set_hf_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { processor: "cpu".into(), ..Default::default() }),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: dl,
        token: TOKEN.into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    let fake = Arc::new(Fake { parts, part_ms, calls: AtomicUsize::new(0), last: Mutex::new(None), last_dir: Mutex::new(None) });
    let sp: Option<Arc<dyn Speaker>> = if with_speaker { Some(fake.clone()) } else { None };
    SPEAKERS.lock().unwrap().push((port, sp));
    // plenty of memory unless a test says otherwise (the verdict must not depend on the machine running the tests)
    RAM_OVERRIDE.lock().unwrap().push((port, 64_000, Some(60_000)));
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, models: dir.join("models"), dir, state, fake }
}

async fn rig(part_ms: u64) -> Rig {
    rig_with(3, part_ms, true).await
}

/// What a response of the audio routes carries.
struct Reply {
    status: u16,
    ctype: String,
    synthetic: String,
    nosniff: String,
    retry_after: String,
    bytes: Vec<u8>,
}

impl Reply {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes).to_string()
    }
}

async fn reply_of(r: reqwest::Response) -> Reply {
    let h = |k: &str| r.headers().get(k).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let (ctype, synthetic, nosniff, retry_after) = (h("content-type"), h("x-buriti-synthetic"), h("x-content-type-options"), h("retry-after"));
    let status = r.status().as_u16();
    Reply { status, ctype, synthetic, nosniff, retry_after, bytes: r.bytes().await.unwrap().to_vec() }
}

impl Rig {
    /// Puts the files of a catalog model on disk (a byte each: the fake speaker reads nothing).
    fn install(&self, e: &AudEntry) {
        let d = catalog::folder_of(&self.models, e.id);
        std::fs::create_dir_all(&d).unwrap();
        for f in e.files {
            std::fs::write(d.join(f.name), b"x").unwrap();
        }
    }
    async fn get(&self, path: &str) -> (u16, String) {
        let r = client().get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn getj(&self, path: &str) -> Value {
        serde_json::from_str(&self.get(path).await.1).unwrap()
    }
    async fn post(&self, path: &str, body: &Value) -> (u16, String) {
        let r = client().post(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).json(body).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn file(&self, id: &str) -> Reply {
        reply_of(client().get(format!("http://127.0.0.1:{}/api/audiogen/file/{id}", self.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap()).await
    }
    /// `POST /v1/audio/speech` with the given key (None = no Authorization header).
    async fn v1(&self, key: Option<&str>, body: &Value) -> Reply {
        let mut r = client().post(format!("http://127.0.0.1:{}/v1/audio/speech", self.port)).json(body);
        if let Some(k) = key {
            r = r.header("Authorization", format!("Bearer {k}"));
        }
        reply_of(r.send().await.unwrap()).await
    }
    /// Starts a speech job and returns its id.
    async fn speak(&self, extra: Value) -> String {
        let (s, b) = self.post("/audiogen/speak", &req(extra)).await;
        assert_eq!(s, 200, "{b}");
        serde_json::from_str::<Value>(&b).unwrap()["id"].as_str().unwrap().to_string()
    }
    async fn wait_job(&self, id: &str, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let j = self.getj("/audiogen/jobs").await;
            if let Some(job) = j["jobs"].as_array().unwrap().iter().find(|x| x["id"] == id) {
                if want.contains(&job["state"].as_str().unwrap_or("")) {
                    return job.clone();
                }
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "the job did not reach {want:?} in {secs} s; jobs: {j}");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

fn code(body: &str) -> String {
    crate::errcode::code_of(body).unwrap_or_default()
}

fn tiny() -> &'static AudEntry {
    &catalog::TEST_ENTRY
}

fn req(extra: Value) -> Value {
    let mut b = json!({ "model": "test-voice", "text": "Ola, mundo. Isto e um teste.", "voice": "ana", "speed": 1.0 });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn v1req(extra: Value) -> Value {
    let mut b = json!({ "model": "test-voice", "input": "Ola, mundo.", "voice": "ana" });
    for (k, v) in extra.as_object().unwrap() {
        b[k] = v.clone();
    }
    b
}

fn tree(dir: &std::path::Path, out: &mut Vec<PathBuf>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                tree(&p, out);
            } else {
                out.push(p);
            }
        }
    }
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    needle.len() <= hay.len() && hay.windows(needle.len()).any(|w| w == needle)
}

// ------------------------------------------------------------------------------------------------ the catalog

/// Pure: every entry of the real catalog is well formed (a download needs a SHA-256 for every file, plain unique names and the Hub origin).
#[test]
fn a40_ttsapi_the_catalog_is_well_formed() {
    // Supertonic 3 has its own licence, languages and sample rate: its entry is checked by a43_supertonic_entry_matches_the_engine
    let real: Vec<&catalog::AudEntry> = catalog::CATALOG.iter().chain(catalog::LANG_ENTRIES.iter()).chain(catalog::KOKORO_ENTRIES.iter()).filter(|e| !e.id.starts_with("supertonic")).collect();
    assert!(real.len() >= 4, "three Kitten models and Canora");
    let mut ids = std::collections::HashSet::new();
    for e in &real {
        assert!(ids.insert(e.id), "an id twice: {}", e.id);
        assert!(!e.id.is_empty() && e.id.len() <= 100 && !e.id.contains("..") && e.id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-')), "{} is not a plain folder id", e.id);
        assert!(e.license.contains("Apache"), "{}: the four models of the first version are Apache 2.0", e.id);
        assert!(!e.license_url.is_empty() && !e.license_note.is_empty() && !e.credits.is_empty(), "{}: licence, note and credits", e.id);
        // a70: only the Portuguese voices were heard and accepted by a speaker of the language (a71: Kokoro was not heard in any language yet)
        let kokoro = e.id.starts_with("kokoro-82m-");
        assert_eq!(e.experimental, kokoro || e.langs != ["pt-BR"], "{}: experimental until a speaker of the language listened to it", e.id);
        assert_eq!(e.langs.len(), 1, "{}: one language per entry", e.id);
        let code = e.id.rsplit('-').next().unwrap_or("");
        let want = match code {
            "pt" | "portuguese" => "pt-BR",
            "en" => "en-US",
            "es" => "es-ES",
            other => other,
        };
        assert_eq!(e.langs[0], want, "{}: the language of the entry follows its id", e.id);
        assert!(!e.voices.is_empty() && e.sample_rate == 24_000);
        if e.available {
            assert!(!e.files.is_empty() && e.unavailable.is_empty(), "{}", e.id);
            let mut names = std::collections::HashSet::new();
            for f in e.files {
                assert!(names.insert(f.name.to_ascii_lowercase()), "{}: a file twice: {}", e.id, f.name);
                assert!(f.sha256.len() == 64 && f.sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)), "{}: {} needs a SHA-256", e.id, f.name);
                assert!(f.size > 0 && !f.name.contains(['/', '\\', ':']) && !f.name.starts_with('.'), "{}: {}", e.id, f.name);
                let own = kokoro && ["onnx-community/Kokoro-82M-v1.0-ONNX-timestamped/", "hexgrad/Kokoro-82M/", "onnx-community/Kokoro-82M-v1.1-zh-ONNX/", "hexgrad/Kokoro-82M-v1.1-zh/"].iter().any(|r| f.url.starts_with(&format!("https://huggingface.co/{r}")));
                // a72: the word lists of the Chinese voice are files of three GitHub repositories, pinned to a commit
                if let Some(rest) = f.url.strip_prefix("https://raw.githubusercontent.com/") {
                    let commit = rest.split('/').nth(2).unwrap_or("");
                    assert!(e.id == "kokoro-82m-zh" && f.name.ends_with(".txt") && commit.len() == 40 && commit.bytes().all(|c| c.is_ascii_hexdigit()), "{}: {}", e.id, f.url);
                    continue;
                }
                assert!(own || f.url.starts_with("https://huggingface.co/KittenML/") || f.url.starts_with("https://huggingface.co/empiriolabsai/canora-portuguese/"), "{}: {}", e.id, f.url);
                assert!(f.url.contains("/resolve/") && !f.url.contains("/resolve/main/"), "{}: the revision is pinned: {}", e.id, f.url);
            }
            let needs: Vec<String> = if e.id == "canora-portuguese" {
                ["model_fp16.onnx", "beatriz.bin", "rafael.bin", "config.json", "NOTICE", "LICENSE"].iter().map(|s| s.to_string()).collect()
            } else if kokoro {
                vec![crate::audiogen::kokoro::graph_name(code).into(), "config.json".into()] // the voices: a71_kokoro_the_catalog_offers_what_the_loader_reads
            } else {
                vec![format!("voices_{code}.npz"), "vocab.json".into(), "config.json".into()]
            };
            for need in &needs {
                assert!(e.files.iter().any(|f| f.name == need.as_str()), "{}: {need} is part of the folder", e.id);
            }
            if code == "en" {
                assert!(e.files.iter().any(|f| f.name == "cmu_misaki_us.json"), "{}: the English front end reads the maker dictionary", e.id);
            }
            assert!(e.files.iter().any(|f| f.name.ends_with(".onnx")), "{}: the graph", e.id);
        } else {
            assert!(e.files.is_empty() && !e.unavailable.is_empty() && e.approx_size > 0, "{}: a listed-only entry says why and shows a size", e.id);
        }
    }
    // the three Portuguese models, Canora and every language of the three Kitten models (Nano 7, Pico 7, Mini 15 besides Portuguese)
    for id in ["kitten-tts-2-nano-pt", "kitten-tts-2-pico-pt", "kitten-tts-2-mini-pt", "canora-portuguese"] {
        assert!(real.iter().any(|e| e.id == id && e.available), "{id}");
    }
    assert_eq!(real.iter().filter(|e| e.id.starts_with("kitten-tts-2-nano-")).count(), 8);
    assert_eq!(real.iter().filter(|e| e.id.starts_with("kitten-tts-2-pico-")).count(), 8);
    assert_eq!(real.iter().filter(|e| e.id.starts_with("kitten-tts-2-mini-")).count(), 16);
    assert_eq!(real.iter().filter(|e| e.id.starts_with("kokoro-82m-")).count(), 8);
    // Mandarin is offered by one voice only: the Kitten models have none
    assert_eq!(real.iter().filter(|e| e.langs.iter().any(|l| l.starts_with("zh"))).map(|e| e.id).collect::<Vec<_>>(), ["kokoro-82m-zh"]);
}

/// Supertonic 3: the catalog entry agrees with what the engine reads (languages, voices, sample rate, the files the loader opens) and carries its licence.
#[test]
fn a43_supertonic_entry_matches_the_engine() {
    let e = catalog::find("supertonic-3").expect("the entry exists");
    assert!(e.available && e.experimental, "downloadable, and experimental until it has run on real files");
    // the 31 languages and the 10 voices are exactly what the pipeline accepts
    assert_eq!(e.langs, &crate::audiogen::supertonic::LANGS[..]);
    assert_eq!(e.voices.iter().map(|v| v.id).collect::<Vec<_>>(), crate::audiogen::supertonic::VOICE_IDS.to_vec());
    assert!(e.voices.iter().all(|v| v.gender == if v.id.starts_with('F') { "female" } else { "male" }));
    assert_eq!(e.sample_rate, 44_100);
    // the licence is the BigScience OpenRAIL-M text: kept next to the model, its limits stated, its url pointing at the licence file
    assert_eq!(e.license, "BigScience OpenRAIL-M");
    assert!(e.license_url.ends_with("/LICENSE") && e.license_note.contains("forbids") && e.license_note.contains("imitating"), "{}", e.license_note);
    assert!(e.files.iter().any(|f| f.name == "LICENSE"), "the licence travels with the model");
    // every file the loader opens is in the download, with a hash, a plain unique name and the pinned revision
    let names: Vec<&str> = e.files.iter().map(|f| f.name).collect();
    for need in ["duration_predictor.onnx", "text_encoder.onnx", "vector_estimator.onnx", "vocoder.onnx", "tts.json", "unicode_indexer.json"] {
        assert!(names.contains(&need), "{need}");
    }
    for v in crate::audiogen::supertonic::VOICE_IDS {
        assert!(names.contains(&format!("{v}.json").as_str()), "{v}");
    }
    let mut seen = std::collections::HashSet::new();
    for f in e.files {
        assert!(seen.insert(f.name), "{} twice", f.name);
        assert!(crate::audiogen::engine::plain_name(f.name));
        assert_eq!(f.sha256.len(), 64, "{}", f.name);
        assert!(f.sha256.bytes().all(|c| c.is_ascii_hexdigit()), "{}", f.name);
        assert!(f.url.starts_with("https://huggingface.co/Supertone/supertonic-3/resolve/"), "{}", f.url);
        assert!(f.url.contains("/3cadd1ee6394adea1bd021217a0e650ede09a323/"), "pinned to a commit, not to main: {}", f.url);
        assert!(f.size > 0);
    }
    // the weights are about 400 MB in all
    assert!((390_000_000..410_000_000).contains(&e.total_size()), "{}", e.total_size());
    // a request for any region of a language it lists is accepted; one it does not list is not; the Kitten entries stay exact
    for l in ["pt", "pt-BR", "fr-CA", "en-US", "uk"] {
        assert!(catalog::speaks(e, l), "{l}");
    }
    for l in ["zh", "zh-CN", "sw", ""] {
        assert!(!catalog::speaks(e, l), "{l}");
    }
    let kitten = catalog::find("kitten-tts-2-nano-pt").unwrap();
    assert!(catalog::speaks(kitten, "pt-BR") && !catalog::speaks(kitten, "pt-PT") && !catalog::speaks(kitten, "fr"));
}

#[test]
fn a40_ttsapi_the_download_plan_has_a_hash_for_every_file_and_follows_the_fake_server() {
    for e in catalog::CATALOG.iter().chain(catalog::LANG_ENTRIES.iter()).chain(catalog::KOKORO_ENTRIES.iter()).filter(|e| e.available) {
        let specs = api::specs_of(e, None);
        assert_eq!(specs.len(), e.files.len());
        for s in &specs {
            assert_eq!(s.sha256.len(), 64, "{}: {}", e.id, s.name);
            assert!(s.url.starts_with("https://huggingface.co/") || (e.id == "kokoro-82m-zh" && s.url.starts_with("https://raw.githubusercontent.com/")), "{}", s.url);
        }
        let fake = api::specs_of(e, Some("http://127.0.0.1:9999/"));
        assert!(fake.iter().filter(|s| !s.url.starts_with("https://raw.githubusercontent.com/")).all(|s| s.url.starts_with("http://127.0.0.1:9999/KittenML/") || s.url.starts_with("http://127.0.0.1:9999/empiriolabsai/") || s.url.starts_with("http://127.0.0.1:9999/Supertone/") || s.url.starts_with("http://127.0.0.1:9999/onnx-community/") || s.url.starts_with("http://127.0.0.1:9999/hexgrad/")), "the test origin replaces the Hub: {:?}", fake.iter().map(|s| s.url.clone()).collect::<Vec<_>>());
    }
}

#[test]
fn a40_ttsapi_languages_are_matched_loosely_and_only_portuguese_is_spoken() {
    for l in ["pt", "pt-BR", "pt-br", "PT_BR", " pt-br "] {
        assert_eq!(catalog::canonical_lang(l).as_deref(), Some("pt-BR"), "{l}");
    }
    assert_eq!(catalog::canonical_lang("en-us").as_deref(), Some("en-US"));
    assert_eq!(catalog::canonical_lang("de").as_deref(), Some("de"));
    for bad in ["", "   ", "pt br", "../x", "pt-BR-and-a-very-long-tail"] {
        assert!(catalog::canonical_lang(bad).is_none(), "{bad:?}");
    }
    let e = tiny();
    assert!(catalog::speaks(e, "pt-BR") && catalog::speaks(e, "pt-br"));
    assert!(!catalog::speaks(e, "en") && !catalog::speaks(e, "pt-PT"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_models_route_says_installed_fit_licence_credits_voices_and_whether_it_can_be_downloaded() {
    let r = rig(0).await;
    let c = r.getj("/audiogen/models").await;
    assert_eq!(c["ready"], true);
    assert_eq!(c["text_max"], 4000);
    let e = c["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-voice").unwrap().clone();
    assert_eq!((e["installed"].clone(), e["native"].clone(), e["available"].clone()), (json!(false), json!(true), json!(true)));
    assert_eq!(e["license"], "Apache License 2.0");
    assert_eq!(e["voices"][0]["id"], "ana");
    assert_eq!(e["voices"][1]["gender"], "male");
    assert_eq!(e["fit"]["verdict"], "fits");
    assert_eq!(e["langs"], json!(["pt-BR"]));
    r.install(tiny());
    let e = r.getj("/audiogen/models").await["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-voice").unwrap().clone();
    assert_eq!(e["installed"], true);
    // a folder that lacks one file is not installed
    std::fs::remove_file(catalog::folder_of(&r.models, "test-voice").join("config.json")).unwrap();
    let e = r.getj("/audiogen/models").await["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-voice").unwrap().clone();
    assert_eq!(e["installed"], false, "an incomplete folder is not an installed model");
    // a listed-only entry (a test one: no real entry is in that state any more): not downloadable, with its reason and its credits
    let canora = r.getj("/audiogen/models").await["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-not-ready").unwrap().clone();
    assert_eq!((canora["available"].clone(), canora["installed"].clone()), (json!(false), json!(false)));
    // Canora itself is downloadable now
    let real = r.getj("/audiogen/models").await["entries"].as_array().unwrap().iter().find(|e| e["id"] == "canora-portuguese").unwrap().clone();
    assert_eq!((real["available"].clone(), real["installed"].clone()), (json!(true), json!(false)));
    assert!(canora["unavailable"].as_str().unwrap().len() > 20);
    assert!(canora["credits"].as_array().unwrap().iter().any(|c| c.as_str().unwrap().contains("CC BY 3.0")), "the Kokoro credits are listed");
    assert!(canora["maker_request"].as_str().unwrap().contains("impersonate"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_page_says_when_there_is_no_engine_in_this_build() {
    let r = rig_with(1, 0, false).await;
    assert_eq!(r.getj("/audiogen/models").await["ready"], false);
    r.install(tiny());
    let (s, b) = r.post("/audiogen/speak", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (503, "err_aud_not_ready"), "{b}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_a_model_that_cannot_be_downloaded_is_refused_and_an_unknown_one_is_not_found() {
    let r = rig(0).await;
    let (s, b) = r.post("/audiogen/download", &json!({ "id": "test-not-ready" })).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_aud_unavailable"), "{b}");
    let (s, b) = r.post("/audiogen/download", &json!({ "id": "no-such-model" })).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_dl_plan"), "{b}");
    let (s, b) = r.post("/audiogen/delete", &json!({ "id": "no-such-model" })).await;
    assert_eq!((s, code(&b).as_str()), (404, "err_dl_plan"), "{b}");
    // deleting removes the folder (and says whether there was one)
    r.install(tiny());
    assert!(catalog::folder_of(&r.models, "test-voice").is_dir());
    let (s, b) = r.post("/audiogen/delete", &json!({ "id": "test-voice" })).await;
    assert_eq!(s, 200, "{b}");
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["removed"], true);
    assert!(!catalog::folder_of(&r.models, "test-voice").exists());
}

// ------------------------------------------------------------------------------------------------ the job

/// A job: ends "done", the WAV is served with the right type and the synthetic mark. Fails with `BURITI_PLANT_A40_TTSAPI=1` (no
/// `X-Buriti-Synthetic`), `=6` (served as text/html) and `=18` (no INFO comment).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_a_speech_is_made_served_as_a_wav_and_marked_synthetic() {
    let r = rig(0).await;
    r.install(tiny());
    let id = r.speak(json!({})).await;
    let job = r.wait_job(&id, &["done"], 10).await;
    assert_eq!((job["model"].clone(), job["voice"].clone(), job["lang"].clone()), (json!("test-voice"), json!("ana"), json!("pt-BR")));
    assert!(job["has_result"].as_bool().unwrap() && job["seconds"].as_f64().unwrap() > 0.4, "{job}");
    assert!(!job.to_string().contains("Isto e um teste"), "the status never carries the text");
    let f = r.file(&id).await;
    assert_eq!(f.status, 200);
    assert_eq!(f.ctype, "audio/wav", "the WAV is served as audio");
    assert_eq!(f.synthetic, "1", "every audio response says it is synthetic");
    assert_eq!(f.nosniff, "nosniff");
    assert_eq!(&f.bytes[..4], b"RIFF");
    let comment = api::chunk_of(&f.bytes, b"LIST").map(|c| String::from_utf8_lossy(c).to_string()).unwrap_or_default();
    assert!(comment.contains("ICMT") && comment.contains("Synthetic speech, Buriti, model test-voice"), "the WAV itself says it is synthetic: {comment:?}");
    // the engine got what was asked, with the folder of the model
    let last = r.fake.last.lock().unwrap().clone().unwrap();
    assert_eq!((last.voice.as_str(), last.lang.as_str(), last.speed), ("ana", "pt-BR", 1.0));
    assert!(r.fake.last_dir.lock().unwrap().clone().unwrap().ends_with("audiogen/test-voice") || r.fake.last_dir.lock().unwrap().clone().unwrap().ends_with("audiogen\\test-voice"));
}

/// Progress, then a stop that ends the job as "stopped" with no audio. Fails with `BURITI_PLANT_A40_TTSAPI=10` (a stop does nothing).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_a_speech_shows_its_progress_and_a_stop_ends_it_without_audio() {
    let r = rig_with(40, 25, true).await; // about a second in 40 parts
    r.install(tiny());
    let id = r.speak(json!({})).await;
    let mid = r.wait_job(&id, &["running"], 5).await;
    assert!(mid["total"].as_u64().unwrap() <= 40);
    tokio::time::sleep(Duration::from_millis(150)).await;
    let (s, b) = r.post("/audiogen/stop", &json!({})).await;
    assert_eq!(s, 200);
    assert_eq!(serde_json::from_str::<Value>(&b).unwrap()["stopping"], true);
    let end = r.wait_job(&id, &["stopped", "done", "failed"], 10).await;
    assert_eq!(end["state"], "stopped", "{end}");
    assert_eq!(end["has_result"], false);
    let f = r.file(&id).await;
    assert_eq!((f.status, code(&f.text()).as_str()), (404, "err_aud_no_result"));
    // and the next job can start
    let again = r.speak(json!({})).await;
    r.wait_job(&again, &["done", "running"], 10).await;
}

/// One speech at a time: the second is refused (409 on /api, 429 with Retry-After on /v1). Fails with `BURITI_PLANT_A40_TTSAPI=9`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_only_one_speech_runs_at_a_time() {
    let r = rig_with(40, 25, true).await;
    r.install(tiny());
    let id = r.speak(json!({})).await;
    r.wait_job(&id, &["running"], 5).await;
    let (s, b) = r.post("/audiogen/speak", &req(json!({}))).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_aud_busy"), "{b}");
    let v = r.v1(Some(KEY), &v1req(json!({}))).await;
    assert_eq!(v.status, 429, "{}", v.text());
    assert_eq!(v.retry_after, "2");
    assert!(v.text().contains("already being made"));
    assert!(r.getj("/audiogen/models").await["busy"].as_bool().unwrap());
    // the model that speaks cannot be deleted
    let (s, b) = r.post("/audiogen/delete", &json!({ "id": "test-voice" })).await;
    assert_eq!((s, code(&b).as_str()), (409, "err_aud_in_use"), "{b}");
    r.post("/audiogen/stop", &json!({})).await;
    r.wait_job(&id, &["stopped", "done"], 10).await;
}

// ------------------------------------------------------------------------------------------------ refusals of the request

/// Fails with `=3` (the text cap is not enforced), `=4` (a missing model name picks the first installed model), `=16` (an unknown voice
/// is accepted), `=17` (no memory check).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_bad_requests_are_refused_before_anything_runs() {
    let r = rig(0).await;
    r.install(tiny());
    let calls = || r.fake.calls.load(Ordering::SeqCst);
    let refused = |s: u16, b: &str, want_status: u16, want_code: &str| {
        assert_eq!((s, code(b).as_str()), (want_status, want_code), "{b}");
    };
    // the model must be NAMED (no default), known, installed
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "model": "" }))).await;
    refused(s, &b, 400, "err_aud_model");
    let (s, b) = r.post("/audiogen/speak", &json!({ "text": "ola" })).await;
    refused(s, &b, 400, "err_aud_model");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "model": "no-such-model" }))).await;
    refused(s, &b, 404, "err_aud_unknown");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "model": "kitten-tts-2-nano-pt" }))).await;
    refused(s, &b, 404, "err_aud_not_installed");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "model": "test-not-ready" }))).await;
    refused(s, &b, 400, "err_aud_unavailable");
    // the text: 1 to 4000 characters
    for t in ["", "   ", "\n\t"] {
        let (s, b) = r.post("/audiogen/speak", &req(json!({ "text": t }))).await;
        refused(s, &b, 400, "err_aud_text");
    }
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "text": "a".repeat(4001) }))).await;
    refused(s, &b, 400, "err_aud_text");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "text": 42 }))).await;
    refused(s, &b, 400, "err_aud_text");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "text": "a\u{0}b" }))).await;
    refused(s, &b, 400, "err_aud_text");
    // the voice must be one of the model
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "voice": "darth" }))).await;
    refused(s, &b, 400, "err_aud_voice");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "voice": 5 }))).await;
    refused(s, &b, 400, "err_aud_param");
    // the language: only Brazilian Portuguese is spoken now
    for l in ["en", "pt-PT", "de-DE"] {
        let (s, b) = r.post("/audiogen/speak", &req(json!({ "lang": l }))).await;
        refused(s, &b, 400, "err_tts_lang_unsupported");
    }
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "lang": "not a code" }))).await;
    refused(s, &b, 400, "err_aud_param");
    // the speed: 0.5 to 2.0 on /api
    for sp in [json!(0.4), json!(2.01), json!("fast"), json!(-1)] {
        let (s, b) = r.post("/audiogen/speak", &req(json!({ "speed": sp }))).await;
        refused(s, &b, 400, "err_aud_param");
    }
    assert_eq!(calls(), 0, "no refused request reached the engine");
    // the edges are fine
    for (t, sp) in [("a", 0.5), ("b", 2.0)] {
        let id = r.speak(json!({ "text": t, "speed": sp })).await;
        r.wait_job(&id, &["done"], 10).await;
    }
    let id = r.speak(json!({ "text": "a".repeat(4000), "lang": "pt" })).await;
    r.wait_job(&id, &["done"], 10).await;
    assert_eq!(calls(), 3);
}

/// Fails with `BURITI_PLANT_A40_TTSAPI=17`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_a_model_that_does_not_fit_in_memory_is_refused() {
    let r = rig(0).await;
    r.install(&catalog::TEST_HUGE);
    let e = r.getj("/audiogen/models").await["entries"].as_array().unwrap().iter().find(|e| e["id"] == "test-huge-voice").unwrap().clone();
    assert_eq!(e["fit"]["verdict"], "no_fit");
    let (s, b) = r.post("/audiogen/speak", &req(json!({ "model": "test-huge-voice" }))).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_aud_ram"), "{b}");
    assert_eq!(r.fake.calls.load(Ordering::SeqCst), 0);
}

// ------------------------------------------------------------------------------------------------ /v1/audio/speech

/// The key, the formats, the speed, the extra fields. Fails with `=5` (mp3 accepted) and `=8` (the speed is not clamped).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_openai_route_needs_the_key_names_the_model_and_gives_wav_or_pcm() {
    let r = rig(0).await;
    r.install(tiny());
    // no key, a wrong key
    assert_eq!(r.v1(None, &v1req(json!({}))).await.status, 401);
    assert_eq!(r.v1(Some("wrong"), &v1req(json!({}))).await.status, 401);
    assert_eq!(r.fake.calls.load(Ordering::SeqCst), 0);
    // wav by default: the right type, marked synthetic
    let w = r.v1(Some(KEY), &v1req(json!({ "instructions": "speak slowly and sadly" }))).await;
    assert_eq!(w.status, 200, "{}", w.text());
    assert_eq!((w.ctype.as_str(), w.synthetic.as_str(), w.nosniff.as_str()), ("audio/wav", "1", "nosniff"));
    assert_eq!(&w.bytes[..4], b"RIFF");
    let last = r.fake.last.lock().unwrap().clone().unwrap();
    assert_eq!((last.text.as_str(), last.voice.as_str(), last.speed), ("Ola, mundo.", "ana", 1.0));
    // pcm: the samples only (16-bit, little endian, 12000 samples), no header
    let p = r.v1(Some(KEY), &v1req(json!({ "response_format": "pcm" }))).await;
    assert_eq!((p.status, p.ctype.as_str(), p.synthetic.as_str()), (200, "audio/pcm", "1"));
    assert_eq!(p.bytes.len(), 12_000 * 2);
    assert_ne!(&p.bytes[..4], b"RIFF");
    // the other formats are refused, not silently turned into wav
    for f in ["mp3", "opus", "aac", "flac", "WAV2", ""] {
        let v = r.v1(Some(KEY), &v1req(json!({ "response_format": f }))).await;
        assert_eq!(v.status, 400, "{f}: {}", v.text());
        assert!(v.text().contains("response_format"), "{}", v.text());
    }
    let calls_before = r.fake.calls.load(Ordering::SeqCst);
    // the model must be named; the field is `input`
    let v = r.v1(Some(KEY), &json!({ "input": "ola", "voice": "ana" })).await;
    assert_eq!(v.status, 400, "{}", v.text());
    assert!(v.text().contains("Name the model"));
    let v = r.v1(Some(KEY), &json!({ "model": "test-voice", "text": "ola" })).await;
    assert_eq!(v.status, 400, "the text of /v1 is `input`");
    // the speed of the OpenAI range is accepted and clamped to what the engine speaks
    for (given, used) in [(0.25, 0.5), (4.0, 2.0), (1.5, 1.5), (0.5, 0.5)] {
        let v = r.v1(Some(KEY), &v1req(json!({ "speed": given }))).await;
        assert_eq!(v.status, 200, "{}", v.text());
        assert_eq!(r.fake.last.lock().unwrap().clone().unwrap().speed, used, "speed {given}");
    }
    for s in [0.2, 4.5, -1.0] {
        let v = r.v1(Some(KEY), &v1req(json!({ "speed": s }))).await;
        assert_eq!(v.status, 400, "speed {s}");
    }
    // a field that is not implemented is refused, not ignored
    let v = r.v1(Some(KEY), &v1req(json!({ "stream": true }))).await;
    assert_eq!(v.status, 400);
    let v = r.v1(Some(KEY), &v1req(json!({ "stream_format": "sse" }))).await;
    assert_eq!(v.status, 400);
    assert!(r.fake.calls.load(Ordering::SeqCst) > calls_before);
}

// ------------------------------------------------------------------------------------------------ privacy

/// The text is never logged and nothing of it is readable on the disk; the audio is not kept unless asked. Fails with `=15` (the text is
/// logged) and `=11` (the audio is kept although the setting is off).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_text_is_never_logged_and_the_audio_is_kept_only_when_asked() {
    let r = rig(0).await;
    r.install(tiny());
    let id = r.speak(json!({ "text": SECRET })).await;
    r.wait_job(&id, &["done"], 10).await;
    let v = r.v1(Some(KEY), &v1req(json!({ "input": SECRET }))).await;
    assert_eq!(v.status, 200);
    let log = r.get("/devlog").await.1;
    assert!(log.contains("[audiogen]"), "the job is logged (numbers only): {log}");
    assert!(!log.contains("SEGREDO"), "the text must not reach the log");
    let mut files = vec![];
    tree(&r.dir, &mut files);
    for f in &files {
        if f.starts_with(r.models.as_path()) {
            continue;
        }
        let bytes = std::fs::read(f).unwrap();
        assert!(!contains(&bytes, b"SEGREDO"), "the text is readable in {f:?}");
    }
    assert!(!files.iter().any(|f| f.extension().is_some_and(|e| e == "aud")), "no audio file is written unless the user asks: {files:?}");
    // nothing is saved unless it was asked for: not the audio and not the text either (plant 13 writes the text of an unkept speech to the list)
    let list = r.getj("/audiogen/jobs").await;
    let items = list["items"].as_array().unwrap();
    assert!(items.is_empty(), "an unkept speech leaves nothing in the list: {list}");
    // `keep: true` keeps the audio, encrypted, and the list says so
    let kid = r.speak(json!({ "text": "texto que fica", "keep": true })).await;
    r.wait_job(&kid, &["done"], 10).await;
    let mut files = vec![];
    tree(&r.dir.join("history"), &mut files);
    let aud: Vec<_> = files.iter().filter(|f| f.extension().is_some_and(|e| e == "aud")).collect();
    assert_eq!(aud.len(), 1, "{files:?}");
    assert!(!contains(&std::fs::read(aud[0]).unwrap(), b"RIFF"), "the kept audio is encrypted");
    let st = Store::of(&r.state.history);
    assert_eq!(&st.audio(&kid).unwrap()[..4], b"RIFF", "and it opens with the key of the history");
    assert!(st.audio(&id).is_err(), "the one that was not kept is gone with the server's memory");
}

/// An old job that is not in memory any more and was not kept: 404, with its own code.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_file_route_refuses_ids_that_are_not_ids() {
    let r = rig(0).await;
    for id in ["abc..def0123456", "0123456789abcdeg", "0123456789ABCDEF", "0123456789abcde", "0123456789abcdef0"] {
        let f = r.file(id).await;
        assert_eq!((f.status, code(&f.text()).as_str()), (404, "err_aud_item"), "{id}: {}", f.text());
    }
    let f = r.file("0123456789abcdef").await;
    assert_eq!((f.status, code(&f.text()).as_str()), (404, "err_aud_no_result"), "an id of the right shape that nobody made");
    let f = r.file("..%2F..%2Fkey.bin").await;
    assert_eq!(f.status, 404);
}

// ------------------------------------------------------------------------------------------------ the list (the store)

fn temp_history() -> (PathBuf, HistoryStore) {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-audiogen-store-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let h = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    (dir, h)
}

fn recipe(text: &str) -> Recipe {
    Recipe { id: HistoryStore::new_id(), created: 1, text: text.into(), model: "test-voice".into(), voice: "ana".into(), lang: "pt-BR".into(), speed: 1.0, seconds: 1.5, engine: "t".into(), has_audio: false, bytes: 0 }
}

/// Fails with `=13` (the text of an unkept speech is saved anyway), `=11` (kept although off), `=14` (a delete does nothing).
#[test]
fn a40_ttsapi_the_list_keeps_a_speech_only_when_it_was_asked_for() {
    let (dir, h) = temp_history();
    let s = Store::of(&h);
    let (a, b, c) = (recipe("um"), recipe("dois"), recipe("tres"));
    assert!(!s.record(a.clone(), b"RIFF-one", false).unwrap(), "the audio is not kept by default");
    assert!(s.load().unwrap().items.is_empty(), "and its text is not written either");
    assert!(s.record(b.clone(), b"RIFF-two", true).unwrap(), "unless this speech asked for it");
    let m = s.load().unwrap();
    assert_eq!(m.items.len(), 1, "only the speech that asked to be kept is in the list");
    assert_eq!(m.items[0].text, "dois");
    assert!(m.items[0].has_audio);
    assert_eq!(s.audio(&b.id).unwrap(), b"RIFF-two");
    assert_eq!(crate::errcode::code_of(&s.audio(&a.id).unwrap_err()).as_deref(), Some("err_aud_item"));
    // the setting keeps every audio from now on
    s.set_settings(Some(true), None).unwrap();
    assert!(s.record(c.clone(), b"RIFF-three", false).unwrap());
    // a delete takes the recipe and the file; a second one says it was not there
    assert!(s.delete(&b.id).unwrap());
    assert!(!s.delete(&b.id).unwrap());
    assert_eq!(s.load().unwrap().items.len(), 1);
    assert!(s.audio(&b.id).is_err());
    assert_eq!(s.delete_all().unwrap(), 1);
    assert!(s.load().unwrap().items.is_empty());
    let mut files = vec![];
    tree(&dir.join("history").join("audiogen"), &mut files);
    assert!(!files.iter().any(|f| f.extension().is_some_and(|e| e == "aud")), "no audio file is left: {files:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Fails with `BURITI_PLANT_A40_TTSAPI=12` (the cap is not enforced).
#[test]
fn a40_ttsapi_the_oldest_audio_goes_first_when_the_disk_cap_is_passed_and_the_recipes_stay() {
    let (dir, h) = temp_history();
    let s = Store::of(&h);
    s.set_settings(Some(true), Some(1)).unwrap(); // 1 MB
    let wav = vec![7u8; 600_000];
    let ids: Vec<String> = (0..3)
        .map(|i| {
            let r = recipe(&format!("t{i}"));
            let id = r.id.clone();
            s.record(r, &wav, false).unwrap();
            id
        })
        .collect();
    let m = s.load().unwrap();
    assert_eq!(m.items.len(), 3, "the recipes stay");
    assert!(m.used_bytes() <= 1024 * 1024, "the kept audio fits the cap: {}", m.used_bytes());
    assert_eq!((m.items[0].has_audio, m.items[1].has_audio, m.items[2].has_audio), (false, false, true), "the oldest go first");
    assert!(m.trimmed >= 2);
    assert!(s.audio(&ids[0]).is_err() && s.audio(&ids[2]).is_ok());
    // a smaller cap trims at once; a cap out of range is refused
    s.set_settings(None, Some(1)).unwrap();
    assert!(s.set_settings(None, Some(0)).is_err() && s.set_settings(None, Some(store::CAP_MB_MAX + 1)).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// Fails with `BURITI_PLANT_A40_TTSAPI=2` (an id is not checked: the file one level up is opened and the error is another one).
#[test]
fn a40_ttsapi_only_a_sixteen_hex_id_names_a_file() {
    let (dir, h) = temp_history();
    let s = Store::of(&h);
    // a file the attacker would like to read, one level up from the audio folder
    std::fs::create_dir_all(dir.join("history").join("audiogen")).unwrap();
    std::fs::write(dir.join("history").join("outside.aud"), b"not for you").unwrap();
    for id in ["../outside", "..\\outside", "/etc/passwd", "C:\\x", "", "0123456789abcdeg", "0123456789ABCDEF", "0123456789abcdef0", "0123456789abcde"] {
        assert!(!store::valid_id(id), "{id:?}");
        let e = s.audio(id).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_aud_item"), "{id:?}: {e}");
        assert!(s.delete(id).is_err(), "{id:?}");
    }
    assert!(store::valid_id("0123456789abcdef") && store::valid_id(&HistoryStore::new_id()));
    assert!(dir.join("history").join("outside.aud").exists(), "nothing outside was touched");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a40_ttsapi_the_list_is_encrypted_and_a_wrong_key_is_an_error_not_an_empty_list() {
    let (dir, h) = temp_history();
    let s = Store::of(&h);
    s.record(recipe(SECRET), b"RIFFxx", true).unwrap();
    let raw = std::fs::read(dir.join("history").join("audiogen").join("audio.bin")).unwrap();
    assert!(!contains(&raw, b"SEGREDO") && !contains(&raw, b"test-voice"), "the list is not readable on the disk");
    // another key cannot open it
    let other = HistoryStore::open(dir.join("history"), &dir.join("other-key.bin")).unwrap();
    let e = Store::of(&other).load().unwrap_err();
    assert!(crate::errcode::code_of(&e).is_some(), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_settings_and_the_list_are_routes_of_the_owner() {
    let r = rig(0).await;
    r.install(tiny());
    let id = r.speak(json!({ "text": "primeiro", "keep": true })).await;
    r.wait_job(&id, &["done"], 10).await;
    let l = r.getj("/audiogen/jobs").await;
    assert_eq!((l["keep_audio"].clone(), l["cap_mb"].clone()), (json!(false), json!(200)));
    assert_eq!(l["items"].as_array().unwrap().len(), 1, "a speech that asked to be kept is in the list: {l}");
    let (s, b) = r.post("/audiogen/settings", &json!({ "keep_audio": true, "cap_mb": 50 })).await;
    assert_eq!(s, 200, "{b}");
    let l = r.getj("/audiogen/jobs").await;
    assert_eq!((l["keep_audio"].clone(), l["cap_mb"].clone()), (json!(true), json!(50)));
    let (s, b) = r.post("/audiogen/settings", &json!({ "cap_mb": 0 })).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_aud_cap"), "{b}");
    let (s, b) = r.post("/audiogen/item/delete", &json!({ "id": "../x" })).await;
    assert_eq!((s, code(&b).as_str()), (400, "err_aud_item"), "{b}");
    let (s, _) = r.post("/audiogen/item/delete", &json!({ "id": id })).await;
    assert_eq!(s, 200);
    assert!(r.getj("/audiogen/jobs").await["items"].as_array().unwrap().is_empty());
    let (s, b) = r.post("/audiogen/items/delete-all", &json!({})).await;
    assert_eq!(s, 200, "{b}");
    // no token, no answer
    let nt = client().get(format!("http://127.0.0.1:{}/api/audiogen/jobs", r.port)).send().await.unwrap();
    assert_eq!(nt.status().as_u16(), 401);
}

// ------------------------------------------------------------------------------------------------ the WAV

#[test]
fn a40_ttsapi_the_wav_is_a_well_formed_mono_16_bit_file_with_the_synthetic_comment() {
    let audio = Audio { samples: vec![0.0, 0.5, -0.5, 2.0, -2.0, f32::NAN, 1.0], sample_rate: 24_000 };
    let wav = api::wav_of(&audio, "test-voice");
    assert_eq!((&wav[..4], &wav[8..12], &wav[12..16]), (&b"RIFF"[..], &b"WAVE"[..], &b"fmt "[..]));
    let riff = u32::from_le_bytes([wav[4], wav[5], wav[6], wav[7]]) as usize;
    assert_eq!(riff, wav.len() - 8, "the RIFF length is the file length minus the 8-byte header");
    let fmt = api::chunk_of(&wav, b"fmt ").unwrap();
    assert_eq!(u16::from_le_bytes([fmt[0], fmt[1]]), 1, "PCM");
    assert_eq!(u16::from_le_bytes([fmt[2], fmt[3]]), 1, "mono");
    assert_eq!(u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]), 24_000);
    assert_eq!(u16::from_le_bytes([fmt[14], fmt[15]]), 16, "16 bits");
    let data = api::chunk_of(&wav, b"data").unwrap();
    assert_eq!(data.len(), 14, "two bytes a sample");
    let s = |i: usize| i16::from_le_bytes([data[2 * i], data[2 * i + 1]]);
    assert_eq!((s(0), s(3), s(4), s(5), s(6)), (0, 32767, -32767, 0, 32767), "clipped to the range, NaN is silence");
    let list = api::chunk_of(&wav, b"LIST").unwrap();
    assert!(list.starts_with(b"INFO") && contains(list, b"Synthetic speech, Buriti, model test-voice"));
    assert_eq!(api::chunk_of(&wav, b"nope"), None);
    assert_eq!(api::chunk_of(b"", b"data"), None);
    assert_eq!(api::chunk_of(b"RIFFxxxxWAVEdata\xff\xff\xff\xff", b"data").map(|d| d.len()), Some(0), "a length past the end is cut, not a panic");
}

#[test]
fn a40_ttsapi_the_chunk_walker_never_panics_on_garbage() {
    let mut seed = 0x9E37_79B9u32;
    for n in 0..400usize {
        let mut v: Vec<u8> = (0..(n % 90)).map(|_| { seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223); (seed >> 24) as u8 }).collect();
        if n % 3 == 0 && v.len() >= 12 {
            v[..4].copy_from_slice(b"RIFF");
            v[8..12].copy_from_slice(b"WAVE");
        }
        let _ = api::chunk_of(&v, b"data");
        let _ = api::chunk_of(&v, b"LIST");
    }
}

// ------------------------------------------------------------------------------------------------ the request parser

/// Pure. Fails with `BURITI_PLANT_A40_TTSAPI=8` (the speed of `/v1` is not clamped) and `=3`.
#[test]
fn a40_ttsapi_the_parser_reads_both_shapes_and_clamps_only_the_openai_speed() {
    let ok = |v: Value, key: &str, v1: bool| api::parse(&v, key, v1).map_err(|e| (e.status.as_u16(), e.code));
    let p = ok(json!({ "model": " test-voice ", "text": "  ola  ", "speed": 1.25, "keep": true, "lang": "pt" }), "text", false).unwrap();
    assert_eq!((p.model_field.as_str(), p.text.as_str(), p.speed, p.keep, p.lang.as_deref(), p.format), ("test-voice", "ola", 1.25, true, Some("pt-BR"), "wav"));
    let p = ok(json!({ "model": "m", "input": "ola", "speed": 4.0, "response_format": "PCM" }), "input", true).unwrap();
    assert_eq!((p.speed, p.format), (2.0, "pcm"));
    let p = ok(json!({ "model": "m", "input": "ola", "speed": 0.25 }), "input", true).unwrap();
    assert_eq!(p.speed, 0.5);
    assert_eq!(ok(json!({ "model": "m", "input": "ola", "speed": 4.01 }), "input", true).err(), Some((400, "err_aud_param")));
    assert_eq!(ok(json!({ "model": "m", "text": "ola", "speed": 2.5 }), "text", false).err(), Some((400, "err_aud_param")));
    assert_eq!(ok(json!({ "model": "m", "text": "ola", "response_format": "mp3" }), "text", false).unwrap().format, "wav", "/api has no format field: it always answers wav");
    assert_eq!(ok(json!({ "model": "m", "input": "ola", "response_format": "mp3" }), "input", true).err(), Some((400, "err_aud_param")));
    assert_eq!(ok(json!([1, 2]), "text", false).err(), Some((400, "err_aud_param")));
    assert_eq!(ok(json!({ "model": "m", "text": "a".repeat(4001) }), "text", false).err(), Some((400, "err_aud_text")));
    assert!(ok(json!({ "model": "m", "text": "a".repeat(4000) }), "text", false).is_ok());
    // four thousand CHARACTERS, not bytes
    assert!(ok(json!({ "model": "m", "text": "é".repeat(4000) }), "text", false).is_ok());
    assert_eq!(ok(json!({ "model": "m", "text": "é".repeat(4001) }), "text", false).err(), Some((400, "err_aud_text")));
    assert_eq!(ok(json!({ "model": "m", "text": "ola", "voice": "v".repeat(101) }), "text", false).err(), Some((400, "err_aud_param")));
    assert_eq!(ok(json!({ "model": "m", "text": "ola", "voice": "" }), "text", false).unwrap().voice, None);
    assert_eq!(ok(json!({ "model": "m", "text": "ola", "speed": null, "voice": null, "lang": null }), "text", false).unwrap().speed, 1.0);
}

// ------------------------------------------------------------------------------------------------ other jobs and failures

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_an_engine_that_fails_or_panics_ends_the_job_as_failed_and_the_next_one_can_start() {
    for panics in [false, true] {
        let r = rig(0).await;
        r.install(tiny());
        struct Boom(bool);
        impl Speaker for Boom {
            fn speak(&self, _d: &std::path::Path, _r: &SpeakRequest, _c: &AtomicBool, _p: &dyn Fn(usize, usize)) -> Result<Audio, String> {
                if self.0 {
                    panic!("the voice file is damaged");
                }
                Err("the voice file is damaged".into())
            }
        }
        let boom: Arc<dyn Speaker> = Arc::new(Boom(panics));
        SPEAKERS.lock().unwrap().push((r.port, Some(boom)));
        let id = r.speak(json!({ "text": SECRET })).await;
        let j = r.wait_job(&id, &["failed"], 10).await;
        assert_eq!(code(j["error"].as_str().unwrap()), "err_aud_failed", "{j}");
        if !panics {
            assert!(j["error"].as_str().unwrap().contains("damaged"));
        }
        assert!(!j.to_string().contains("SEGREDO"), "the text is not in the error");
        assert!(!r.getj("/audiogen/models").await["busy"].as_bool().unwrap());
        let v = r.v1(Some(KEY), &v1req(json!({ "input": SECRET }))).await;
        assert_eq!(v.status, 500, "{}", v.text());
        assert!(!v.text().contains("SEGREDO"));
        assert!(v.bytes.windows(4).all(|w| w != b"RIFF"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_a_job_that_makes_no_sound_is_a_failure_not_an_empty_file() {
    let r = rig(0).await;
    r.install(tiny());
    struct Silent;
    impl Speaker for Silent {
        fn speak(&self, _d: &std::path::Path, _r: &SpeakRequest, _c: &AtomicBool, _p: &dyn Fn(usize, usize)) -> Result<Audio, String> {
            Ok(Audio { samples: vec![], sample_rate: 24_000 })
        }
    }
    let silent: Arc<dyn Speaker> = Arc::new(Silent);
    SPEAKERS.lock().unwrap().push((r.port, Some(silent)));
    let id = r.speak(json!({})).await;
    let j = r.wait_job(&id, &["failed", "done"], 10).await;
    assert_eq!(j["state"], "failed", "{j}");
    assert_eq!(r.file(&id).await.status, 404);
}

/// The jobs list is bounded and a finished job's audio is dropped when too many are held.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a40_ttsapi_the_list_of_jobs_of_this_run_is_bounded() {
    let r = rig_with(1, 0, true).await;
    r.install(tiny());
    let mut ids = vec![];
    for i in 0..13 {
        let id = r.speak(json!({ "text": format!("frase {i}") })).await;
        r.wait_job(&id, &["done"], 10).await;
        ids.push(id);
    }
    let l = r.getj("/audiogen/jobs").await;
    assert_eq!(l["jobs"].as_array().unwrap().len(), 10, "ten jobs are listed");
    let held = l["jobs"].as_array().unwrap().iter().filter(|j| j["has_result"] == true).count();
    assert!(held <= 5, "only the five newest keep their audio in memory: {held}");
    assert_eq!(l["jobs"][0]["id"], json!(ids[12]), "newest first");
    assert_eq!(r.file(&ids[12]).await.status, 200);
}
