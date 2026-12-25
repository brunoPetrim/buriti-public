//! The fall back rule (table), the messages, the engine start with scripted fake engines, and the status route over real HTTP.

use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::Value;

use super::*;
use crate::engine::{ByteStream, ChatRequest, CompletionRequest, EngineStatus};

// ------------------------------------------------------------------------------------------------ the rule

fn arch_err(arch: &str) -> String {
    errcode::coded("err_arch", &[arch], format!("Architecture '{arch}' is not supported by the own engine yet. Use the llama.cpp engine."))
}

fn f<'a>(engine_kind: &'a str, folder: bool, catalog_state: Option<&'a str>, llama_installed: bool, native_error: Option<&'a str>) -> Facts<'a> {
    Facts { engine_kind, folder, catalog_state, llama_installed, native_error }
}

#[test]
fn the_rule_table() {
    let arch = arch_err("mamba");
    let quant = errcode::coded("err_quant", &["blk.0.attn_q.weight", "39"], "tensor blk.0.attn_q.weight: quantization type 39 is not supported by the own engine yet");
    let oom = "out of memory while loading".to_string();
    let missing = errcode::coded("err_model_missing", &["x.gguf"], "Model not found: x.gguf");
    let a = Reason::Arch("mamba".into());
    // (facts, expected decision)
    let rows: Vec<(Facts, Decision)> = vec![
        // the saved engine is llama.cpp: never touched, whatever the model
        (f("llama", false, Some("no"), true, None), Decision::Configured),
        (f("llama", false, None, false, Some(&arch)), Decision::Configured),
        // the built-in engine and a model it runs: nothing to say
        (f("native", false, Some("verified"), true, None), Decision::Configured),
        (f("native", false, None, true, None), Decision::Configured),
        (f("native", false, Some("experimental"), true, None), Decision::Configured),
        // the catalog says the own engine does not run it
        (f("native", false, Some("no"), true, None), Decision::Llama(Reason::Catalog)),
        (f("native", false, Some("no"), false, None), Decision::NeedInstall(Reason::Catalog)),
        // an MLX / Hugging Face folder has no llama.cpp to go to
        (f("native", true, Some("no"), true, None), Decision::Configured),
        (f("native", true, None, true, Some(&arch)), Decision::Configured),
        // the own engine refuses the file
        (f("native", false, None, true, Some(&arch)), Decision::Llama(a.clone())),
        (f("native", false, None, false, Some(&arch)), Decision::NeedInstall(a.clone())),
        (f("native", false, Some("verified"), true, Some(&arch)), Decision::Llama(a.clone())),
        (f("native", false, None, true, Some(&quant)), Decision::Llama(Reason::Other("tensor blk.0.attn_q.weight: quantization type 39 is not supported by the own engine yet".into()))),
        // any other failure is NOT a reason to switch engines
        (f("native", false, None, true, Some(&oom)), Decision::Configured),
        (f("native", false, None, true, Some(&missing)), Decision::Configured),
        (f("native", false, Some("no"), true, Some(&oom)), Decision::Configured),
        (f("native", false, None, true, Some("")), Decision::Configured),
    ];
    for (i, (facts, want)) in rows.iter().enumerate() {
        assert_eq!(&decide(facts), want, "row {i}");
    }
}

#[test]
fn every_unsupported_code_is_a_reason_and_the_others_are_not() {
    for code in UNSUPPORTED_CODES {
        let e = errcode::coded(code, &["x"], "english text");
        assert!(unsupported_reason(&e).is_some(), "{code}");
    }
    for code in ["err_model_missing", "err_gguf_version", "err_open_model", "err_gpu_nofit", "err_engine_missing"] {
        assert!(unsupported_reason(&errcode::coded(code, &["x"], "t")).is_none(), "{code}");
    }
    assert_eq!(unsupported_reason(&arch_err("rwkv6")), Some(Reason::Arch("rwkv6".into())));
    assert_eq!(unsupported_reason(&errcode::coded("err_chat_template", &["llama"], "t")), Some(Reason::Arch("llama".into())));
    assert_eq!(unsupported_reason("plain text, not coded"), None);
    // the REAL refusal of the own engine for an architecture it does not know is recognized (not a copy of its text)
    let mut meta = std::collections::HashMap::new();
    meta.insert("general.architecture".to_string(), crate::native::gguf::Value::S("mamba".into()));
    let real = crate::native::model::Model::from_gguf(crate::native::gguf::Gguf::from_parts(meta, Default::default(), Vec::new()), false).err().expect("an unknown architecture is refused");
    assert_eq!(unsupported_reason(&real), Some(Reason::Arch("mamba".into())), "{real}");
}

/// The catalog flag drives the first case: there are catalog entries that are not native and others that are (a guard against the table
/// of the test being about nothing).
#[test]
fn the_catalog_has_both_kinds() {
    assert!(crate::catalog::CATALOG.iter().any(|e| crate::catalog::native_state(e) == "no"));
    assert!(crate::catalog::CATALOG.iter().any(|e| crate::catalog::native_state(e) == "verified"));
}

#[test]
fn the_messages_are_coded_and_name_the_model_and_the_reason() {
    let cases = [
        (false, Reason::Catalog, "err_fb_using_catalog", vec!["Some Model"]),
        (false, Reason::Arch("mamba".into()), "err_fb_using_arch", vec!["Some Model", "mamba"]),
        (false, Reason::Other("odd tensor".into()), "err_fb_using_other", vec!["Some Model", "odd tensor"]),
        (true, Reason::Catalog, "err_fb_install_catalog", vec!["Some Model"]),
        (true, Reason::Arch("mamba".into()), "err_fb_install_arch", vec!["Some Model", "mamba"]),
        (true, Reason::Other("odd tensor".into()), "err_fb_install_other", vec!["Some Model", "odd tensor"]),
    ];
    for (need, reason, code, args) in cases {
        let m = message(need, "Some Model", &reason);
        let (c, a, en) = errcode::parse(&m).expect("coded");
        assert_eq!((c.as_str(), a), (code, args.iter().map(|s| s.to_string()).collect::<Vec<_>>()));
        assert!(en.contains("Some Model") && en.contains("llama.cpp"), "{en}");
        assert_eq!(en.contains("not installed"), need);
        assert!(en.contains("unchanged") || en.contains("stays as it is"), "says the saved choice is kept: {en}");
    }
}

// ------------------------------------------------------------------------------------------------ the start, with scripted engines

struct Fake {
    label: &'static str,
    starts: AtomicUsize,
    stops: AtomicUsize,
    /// what `start` returns right away
    start_result: Mutex<Result<(), String>>,
    /// the state the load ends in, 150 ms after `start` (until then: `starting`)
    ends_in: Mutex<(&'static str, Option<String>)>,
    state: Mutex<(&'static str, Option<String>)>,
}

impl Fake {
    fn new(label: &'static str, ends_in: (&'static str, Option<String>)) -> Arc<Fake> {
        Arc::new(Fake { label, starts: AtomicUsize::new(0), stops: AtomicUsize::new(0), start_result: Mutex::new(Ok(())), ends_in: Mutex::new(ends_in), state: Mutex::new(("stopped", None)) })
    }
}

#[async_trait]
impl Engine for Arc<Fake> {
    fn name(&self) -> &'static str {
        self.label
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        self.starts.fetch_add(1, Ordering::SeqCst);
        self.start_result.lock().unwrap().clone()?;
        *self.state.lock().unwrap() = ("starting", None);
        let me = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(150)).await;
            let end = me.ends_in.lock().unwrap().clone();
            let mut st = me.state.lock().unwrap();
            if st.0 == "starting" {
                *st = end;
            }
        });
        Ok(())
    }
    async fn stop(&self) {
        self.stops.fetch_add(1, Ordering::SeqCst);
        *self.state.lock().unwrap() = ("stopped", None);
    }
    async fn status(&self) -> EngineStatus {
        let s = self.state.lock().unwrap().clone();
        EngineStatus { state: s.0, message: s.1 }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Lab {
    paths: Paths,
    native: Arc<Fake>,
    llama: Arc<Fake>,
    engines: Engines,
}

fn lab(tag: &str, llama_installed: bool, native_ends: (&'static str, Option<String>)) -> Lab {
    let dir = std::env::temp_dir().join(format!("buriti-fb-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    std::fs::create_dir_all(&paths.engine_dir).unwrap();
    if llama_installed {
        std::fs::write(paths.engine_binary(), b"not a real program, never run").unwrap();
    }
    let (native, llama) = (Fake::new("native", native_ends), Fake::new("llama", ("ready", None)));
    let engines = Engines { llama: Arc::new(llama.clone()), native: Arc::new(native.clone()) };
    Lab { paths, native, llama, engines }
}

fn settings_for(file: &str, kind: &str) -> Settings {
    Settings { engine_kind: kind.into(), model: file.into(), ..Settings::default() }
}

fn catalog_file(state: &str) -> &'static str {
    crate::catalog::CATALOG.iter().find(|e| crate::catalog::native_state(e) == state).expect("an entry").file
}

async fn settle() {
    tokio::time::sleep(Duration::from_millis(900)).await;
}

#[tokio::test]
async fn a_catalog_model_the_own_engine_does_not_run_goes_to_llama_cpp_visibly() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("cat", true, ("ready", None));
    let s = settings_for(catalog_file("no"), "native");
    start(&l.engines, &l.paths, &s).await.expect("started");
    assert_eq!((l.native.starts.load(Ordering::SeqCst), l.llama.starts.load(Ordering::SeqCst)), (0, 1), "the own engine is not even tried");
    assert_eq!(active_kind(&l.engines, "native", &s), "llama");
    let v = merge_status(&l.engines, &s, l.llama.status().await);
    assert_eq!(v["fallback"]["kind"], "using_llama");
    assert_eq!(errcode::code_of(v["fallback"]["message"].as_str().unwrap()).as_deref(), Some("err_fb_using_catalog"));
    // the saved choice is a setting of the caller: this module cannot change it, and a different model has no fall back
    let other = settings_for(catalog_file("verified"), "native");
    assert_eq!(active_kind(&l.engines, "native", &other), "native");
    assert!(merge_status(&l.engines, &other, l.llama.status().await).get("fallback").is_none());
    // stopping forgets it
    clear(&l.engines);
    assert_eq!(active_kind(&l.engines, "native", &s), "native");
}

#[tokio::test]
async fn without_the_llama_cpp_package_nothing_is_started_and_the_message_asks_for_the_install() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("noinst", false, ("ready", None));
    let s = settings_for(catalog_file("no"), "native");
    let e = start(&l.engines, &l.paths, &s).await.expect_err("must ask for the install");
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_fb_install_catalog"));
    assert_eq!((l.native.starts.load(Ordering::SeqCst), l.llama.starts.load(Ordering::SeqCst)), (0, 0), "no engine started, nothing downloaded");
    assert_eq!(active_kind(&l.engines, "native", &s), "native");
    let v = merge_status(&l.engines, &s, l.native.status().await);
    assert_eq!((v["state"].as_str(), v["fallback"]["kind"].as_str()), (Some("error"), Some("need_install")));
    assert_eq!(v["message"], v["fallback"]["message"]);
    // after the user installs the package, the same start works
    std::fs::write(l.paths.engine_binary(), b"x").unwrap();
    start(&l.engines, &l.paths, &s).await.expect("started now");
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 1);
    assert_eq!(merge_status(&l.engines, &s, l.llama.status().await)["fallback"]["kind"], "using_llama");
}

#[tokio::test]
async fn a_model_the_own_engine_refuses_at_load_falls_back_when_the_load_ends() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("arch", true, ("error", Some(arch_err("mamba"))));
    let s = settings_for(catalog_file("verified"), "native");
    start(&l.engines, &l.paths, &s).await.expect("the load is in the background");
    assert_eq!(l.native.starts.load(Ordering::SeqCst), 1, "the own engine is tried first");
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 0);
    settle().await;
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 1, "llama.cpp took over");
    assert!(l.native.stops.load(Ordering::SeqCst) >= 1);
    assert_eq!(active_kind(&l.engines, "native", &s), "llama");
    let v = merge_status(&l.engines, &s, l.llama.status().await);
    assert_eq!(v["state"], "ready");
    let (code, args, _) = errcode::parse(v["fallback"]["message"].as_str().unwrap()).unwrap();
    assert_eq!((code.as_str(), args[1].as_str()), ("err_fb_using_arch", "mamba"));
}

#[tokio::test]
async fn a_refusal_while_loading_without_the_package_ends_in_the_install_message() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("arch-noinst", false, ("error", Some(arch_err("mamba"))));
    let s = settings_for(catalog_file("verified"), "native");
    start(&l.engines, &l.paths, &s).await.expect("the load is in the background");
    settle().await;
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 0);
    let v = merge_status(&l.engines, &s, l.native.status().await);
    assert_eq!(v["fallback"]["kind"], "need_install");
    assert_eq!(errcode::code_of(v["message"].as_str().unwrap()).as_deref(), Some("err_fb_install_arch"));
}

#[tokio::test]
async fn an_ordinary_failure_is_not_a_fall_back() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("oom", true, ("error", Some("out of memory while loading".into())));
    let s = settings_for(catalog_file("verified"), "native");
    start(&l.engines, &l.paths, &s).await.expect("started");
    settle().await;
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 0, "a plain error stays an error");
    assert_eq!(active_kind(&l.engines, "native", &s), "native");
    let v = merge_status(&l.engines, &s, l.native.status().await);
    assert_eq!((v["state"].as_str(), v.get("fallback").is_none()), (Some("error"), true));
    // a synchronous refusal that is not about support comes back to the caller untouched
    *l.native.start_result.lock().unwrap() = Err(errcode::coded("err_model_missing", &["x.gguf"], "Model not found: x.gguf"));
    let e = start(&l.engines, &l.paths, &s).await.expect_err("fails");
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_model_missing"));
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 0);
    // a synchronous refusal that IS about support falls back (a split model)
    *l.native.start_result.lock().unwrap() = Err(errcode::coded("err_split_native", &["3"], "This model is split in 3 files; the own engine reads one file. Use the llama.cpp engine."));
    start(&l.engines, &l.paths, &s).await.expect("llama.cpp took over");
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_saved_llama_choice_and_a_model_that_loads_are_untouched() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    // llama.cpp saved: started as before, the own engine not touched
    let l = lab("llama-saved", true, ("ready", None));
    let s = settings_for(catalog_file("no"), "llama");
    start(&l.engines, &l.paths, &s).await.expect("started");
    assert_eq!((l.native.starts.load(Ordering::SeqCst), l.llama.starts.load(Ordering::SeqCst)), (0, 1));
    assert_eq!(active_kind(&l.engines, "llama", &s), "llama");
    assert!(merge_status(&l.engines, &s, l.llama.status().await).get("fallback").is_none());
    // the own engine and a model that loads: llama.cpp is never started
    let l = lab("native-ok", true, ("ready", None));
    let s = settings_for(catalog_file("verified"), "native");
    start(&l.engines, &l.paths, &s).await.expect("started");
    settle().await;
    assert_eq!((l.native.starts.load(Ordering::SeqCst), l.llama.starts.load(Ordering::SeqCst)), (1, 0));
    assert_eq!(l.native.status().await.state, "ready");
    assert!(merge_status(&l.engines, &s, l.native.status().await).get("fallback").is_none());
}

#[tokio::test]
async fn starting_again_for_another_model_releases_llama_cpp_and_forgets_the_note() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("again", true, ("ready", None));
    let s1 = settings_for(catalog_file("no"), "native");
    start(&l.engines, &l.paths, &s1).await.unwrap();
    assert_eq!(l.llama.status().await.state, "starting");
    let s2 = settings_for(catalog_file("verified"), "native");
    start(&l.engines, &l.paths, &s2).await.unwrap();
    assert_eq!(l.llama.status().await.state, "stopped", "the fall back engine is released when the own engine takes the next model");
    assert_eq!(l.native.starts.load(Ordering::SeqCst), 1);
    assert_eq!(active_kind(&l.engines, "native", &s1), "native");
}

#[tokio::test]
async fn a_watcher_of_an_older_start_gives_up() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("gen", true, ("error", Some(arch_err("mamba"))));
    let s = settings_for(catalog_file("verified"), "native");
    start(&l.engines, &l.paths, &s).await.unwrap();
    clear(&l.engines); // the user stopped before the load ended
    settle().await;
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 0, "nothing starts after a stop");
    assert_eq!(active_kind(&l.engines, "native", &s), "native");
}

#[test]
fn the_slot_of_engines_that_are_gone_is_removed() {
    // The fall back note lives in a slot per engine. It was keyed by the bare address, so a test whose engines were allocated where a
    // finished test's engines had been inherited that test's "using_llama" note (macOS CI of 0.9.4). Now the key is a Weak: while our
    // Weak lives no other engine can get this address, and a slot whose engine died must be swept on the next use.
    let mk = || Engines { llama: Arc::new(Fake::new("llama", ("ready", None))), native: Arc::new(Fake::new("native", ("ready", None))) };
    let a = mk();
    let wa = Arc::downgrade(&a.native);
    super::touch_slot_for_tests(&a);
    assert!(super::has_slot_for_tests(&wa), "a live engine has its slot");
    drop(a);
    let b = mk();
    super::touch_slot_for_tests(&b);
    assert!(!super::has_slot_for_tests(&wa), "the slot of an engine that is gone was kept");
}

// ------------------------------------------------------------------------------------------------ over HTTP

#[tokio::test]
async fn the_status_route_tells_the_screen_about_the_fall_back() {
    // The shared "projector note" (engine::mmproj_retry) is process-wide: serialise with the tests that set it (CI of 0.8.9 on macOS failed here).
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    // a test that left the note set (2026-12-23: seen once in the full suite, never alone) must not leak into this one
    crate::engine::mmproj_retry::set_note(false);
    use crate::{history::HistoryStore, server::{router, AppState}};
    let l = lab("http", false, ("ready", None));
    let dir = l.paths.home.clone();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let settings = settings_for(catalog_file("no"), "native");
    let st = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(l.paths.clone()),
        paths: l.paths.clone(),
        settings: tokio::sync::RwLock::new(settings),
        engines: Engines { llama: l.engines.llama.clone(), native: l.engines.native.clone() },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: tokio::sync::RwLock::new("k".into()),
        port,
    });
    let app = router(st.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let c = reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap();
    let url = |p: &str| format!("http://127.0.0.1:{port}/api{p}");
    let get = |p: &str| {
        let r = c.get(url(p)).header("X-Buriti-Token", "t");
        async move {
            let resp = r.send().await.unwrap();
            let code = resp.status().as_u16();
            (code, serde_json::from_str::<Value>(&resp.text().await.unwrap()).unwrap_or(Value::Null))
        }
    };
    let post = |p: &str| {
        let r = c.post(url(p)).header("X-Buriti-Token", "t");
        async move {
            let resp = r.send().await.unwrap();
            (resp.status().as_u16(), resp.text().await.unwrap())
        }
    };
    // nothing yet: the plain status of the engine, no fall back field
    // (the projector note is process-wide and a llama-server test that does not hold the lock may set it for a moment: wait up to 10 s for a clean status, macOS CI of 0.9.2)
    // What this line checks is that the status carries NO fall back to llama.cpp: the process-wide projector note ("no_mmproj") is not a fall back, so it is tolerated
    // (the macOS CI of 0.9.2 failed here twice at this line with the old strict check)
    let no_fb = |v: &Value| v.get("fallback").map_or(true, |f| f["kind"] == "no_mmproj");
    let (mut code, mut v) = get("/engine/status").await;
    for _ in 0..50 {
        if code == 200 && v["state"].as_str() == Some("stopped") && no_fb(&v) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
        crate::engine::mmproj_retry::set_note(false);
        let r = get("/engine/status").await;
        code = r.0;
        v = r.1;
    }
    assert_eq!((code, v["state"].as_str(), no_fb(&v)), (200, Some("stopped"), true), "{v}");
    assert_eq!(v["engine"], "native", "the status names the engine that serves: {v}");
    // start without llama.cpp: refused with the install message, and the status carries it for the screen
    let (code, body) = post("/engine/start").await;
    assert_eq!(code, 400);
    assert_eq!(errcode::code_of(&body).or_else(|| errcode::code_of(body.trim_matches('"'))).as_deref().map(|c| c.starts_with("err_fb_install")), Some(true), "{body}");
    let (_, v) = get("/engine/status").await;
    assert_eq!((v["state"].as_str(), v["fallback"]["kind"].as_str()), (Some("error"), Some("need_install")));
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 0);
    // install the package (a file; nothing is run) and start again: llama.cpp serves, the saved engine is still the built-in one
    std::fs::write(l.paths.engine_binary(), b"x").unwrap();
    let (code, _) = post("/engine/start").await;
    assert_eq!(code, 200);
    let (_, v) = get("/engine/status").await;
    assert_eq!(v["fallback"]["kind"], "using_llama");
    assert_eq!(v["engine"], "llama", "llama.cpp serves while it stands in: {v}");
    assert_eq!(l.llama.starts.load(Ordering::SeqCst), 1);
    let (_, s) = get("/settings").await;
    assert_eq!(s["engine_kind"], "native", "the saved engine is not changed");
    // `buriti ps` and the problem report name the engine that serves, not the saved one (ROADMAP item 46).
    // Fails with `BURITI_PLANT_A28_ENGINEKIND=1` (ps) or `=2` (report).
    let (code, ps) = get("/cli/ps").await;
    assert_eq!((code, ps["engine"].as_str()), (200, Some("llama")), "{ps}");
    let body = serde_json::json!({ "events": [{ "kind": "error", "msg": "x" }] }).to_string();
    let resp = c.post(url("/report/prepare")).header("X-Buriti-Token", "t").header("Content-Type", "application/json").body(body).send().await.unwrap();
    assert_eq!(resp.status().as_u16(), 200);
    let v: Value = serde_json::from_str(&resp.text().await.unwrap()).unwrap();
    let system = v["blocks"]["system"].as_str().unwrap_or("");
    assert!(system.contains("Engine: llama.cpp"), "{system}");
    // stop forgets it
    post("/engine/stop").await;
    let (_, v) = get("/engine/status").await;
    assert!(v.get("fallback").is_none(), "{v}");
}

/// Item 107: llama.cpp standing in for the own engine AND started without its projector: both facts reach the page.
/// Fails with `BURITI_PLANT_A26_MMPROJ=6`.
#[tokio::test]
async fn the_projector_note_is_not_lost_while_llama_cpp_stands_in() {
    let _g = crate::engine::mmproj_retry::TEST_SERIAL.lock().await;
    let l = lab("mmproj-also", true, ("ready", None));
    let s = settings_for(catalog_file("no"), "native");
    start(&l.engines, &l.paths, &s).await.expect("started");
    crate::engine::mmproj_retry::set_note(true);
    let v = merge_status(&l.engines, &s, EngineStatus { state: "ready", message: None });
    crate::engine::mmproj_retry::set_note(false);
    assert_eq!(v["fallback"]["kind"], "using_llama");
    assert_eq!(errcode::code_of(v["fallback"]["also"].as_str().expect("the projector note")).as_deref(), Some("err_mmproj_retry"));
}
