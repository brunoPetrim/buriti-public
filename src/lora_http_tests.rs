//! D127: the LoRA routes over real HTTP (axum, fake engine, tiny synthetic model and adapters written to a temporary folder):
//! token and loopback `Host`, path rules, adding, listing with the state of each adapter, changing the scale, removing,
//! refusing what does not fit the model (and leaving the settings untouched), the CPU fallback, the reload of a running
//! engine, and the settings rules. Each refusal is also checked against the saved settings: nothing half-written.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::LoraEntry,
    engine::{ByteStream, CompletionRequest, EngineStatus},
    native::model::lora_tests::*,
};

struct Fake {
    /// the `lora` list of the settings each `start` received
    starts: Mutex<Vec<Vec<(String, f32)>>>,
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.starts.lock().unwrap().push(s.lora.iter().map(|e| (e.path.clone(), e.scale)).collect());
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    st: Shared,
    files: Files,
    base: std::path::PathBuf,
    good: std::path::PathBuf,
}

async fn rig(arch: &str) -> Rig {
    let files = Files::new("lora-http");
    let dir = files.dir.clone();
    let base = files.path("base.gguf");
    write_base(&base_weights(arch, 7), F32, arch, &base);
    let good = files.path("good.gguf");
    write_adapter(&make_adapter(4, 8.0, 8, 0.3, &[F16, F32], false), arch, &good);
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake { starts: Mutex::new(vec![]) });
    let engine: Arc<dyn Engine> = fake.clone();
    let settings = Settings { engine_kind: "native".into(), model_path: base.display().to_string(), processor: "cpu".into(), ..Settings::default() };
    let st = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let app = router(st.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Rig { port, fake, st, files, base, good }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap()
}

impl Rig {
    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value, String) {
        let url = format!("http://127.0.0.1:{}/api{path}", self.port);
        let mut r = if method == "GET" { client().get(url) } else if method == "PUT" { client().put(url) } else { client().post(url) };
        r = r.header("X-Buriti-Token", "t");
        if let Some(b) = body {
            r = r.json(&b);
        }
        let resp = r.send().await.expect("request");
        let code = resp.status().as_u16();
        let text = resp.text().await.unwrap();
        (code, serde_json::from_str(&text).unwrap_or(Value::Null), text)
    }
    async fn saved(&self) -> Vec<(String, f32)> {
        self.st.settings.read().await.lora.iter().map(|e| (e.path.clone(), e.scale)).collect()
    }
    fn p(&self, name: &str) -> String {
        self.files.path(name).display().to_string()
    }
}

fn err_code(text: &str) -> String {
    crate::errcode::code_of(text).unwrap_or_else(|| format!("(not coded) {text}"))
}

#[tokio::test]
async fn the_routes_need_the_token_and_a_loopback_host() {
    let r = rig("llama").await;
    for (m, path) in [("GET", "/lora"), ("POST", "/lora/validate"), ("POST", "/lora/add"), ("POST", "/lora/remove"), ("POST", "/lora/scale")] {
        let url = format!("http://127.0.0.1:{}/api{path}", r.port);
        let req = |tok: Option<&str>, host: Option<&str>| {
            let mut b = if m == "GET" { client().get(&url) } else { client().post(&url).json(&json!({ "path": r.good.display().to_string() })) };
            if let Some(t) = tok {
                b = b.header("X-Buriti-Token", t);
            }
            if let Some(h) = host {
                b = b.header("Host", h);
            }
            b
        };
        assert_eq!(req(None, None).send().await.unwrap().status().as_u16(), 401, "{path}: no token");
        assert_eq!(req(Some("wrong"), None).send().await.unwrap().status().as_u16(), 401, "{path}: wrong token");
        assert_eq!(req(Some("t"), Some("evil.example")).send().await.unwrap().status().as_u16(), 401, "{path}: foreign Host");
    }
    assert!(r.fake.starts.lock().unwrap().is_empty() && r.saved().await.is_empty(), "a refused call changed something");
}

#[tokio::test]
async fn add_list_scale_and_remove() {
    let r = rig("llama").await;
    // empty list, with what the card needs to know
    let (c, j, _) = r.call("GET", "/lora", None).await;
    assert_eq!(c, 200);
    assert_eq!((j["adapters"].as_array().unwrap().len(), j["engine"].as_str(), j["arch"].as_str(), j["cpu_fallback"].as_bool()), (0, Some("native"), Some("llama"), Some(false)));
    assert_eq!((j["max_adapters"].as_u64(), j["max_file_mb"].as_u64()), (Some(8), Some(512)));
    assert_eq!(j["model"].as_str(), Some("base.gguf"));

    // validate does not change anything
    let good = r.good.display().to_string();
    let (c, j, _) = r.call("POST", "/lora/validate", Some(json!({ "path": good }))).await;
    assert_eq!(c, 200, "{j}");
    let info = &j["info"];
    assert_eq!((info["rank_max"].as_u64(), info["tensors"].as_u64(), info["layers"].as_u64(), info["alpha"].as_f64()), (Some(4), Some(14), Some(2), Some(8.0)));
    assert!(info["memory_bytes"].as_u64().unwrap() > 0 && info["file_bytes"].as_u64().unwrap() > 0);
    assert!(r.saved().await.is_empty() && r.fake.starts.lock().unwrap().is_empty());

    // add: saved, the running engine is restarted with the new list
    let (c, j, t) = r.call("POST", "/lora/add", Some(json!({ "path": good, "scale": 0.5 }))).await;
    assert_eq!(c, 200, "{t}");
    assert_eq!(j["restarted"], json!(true));
    assert_eq!(r.saved().await, vec![(good.clone(), 0.5)]);
    assert_eq!(r.fake.starts.lock().unwrap().last().unwrap(), &vec![(good.clone(), 0.5)]);
    assert!(std::fs::read_to_string(r.files.path("settings.json")).unwrap().contains("good.gguf"), "saved to disk");
    assert_eq!(j["info"]["rank_max"], json!(4));

    // the list: ready (the fake engine does not publish what it applied) with the numbers of the file
    let (_, j, _) = r.call("GET", "/lora", None).await;
    let a = &j["adapters"][0];
    assert_eq!((a["name"].as_str(), a["state"].as_str(), a["scale"].as_f64()), (Some("good.gguf"), Some("ready"), Some(0.5)));
    assert_eq!(a["info"]["layers"], json!(2));
    // once the engine reports it applied the adapter, the state is "active"
    crate::native::lora::set_live(Some(crate::native::lora::Live { engine: "native", applied: vec![good.clone()] }));
    let (_, j, _) = r.call("GET", "/lora", None).await;
    crate::native::lora::set_live(None);
    assert_eq!(j["adapters"][0]["state"].as_str(), Some("active"));

    // scale: clamped to 0..2, restarts
    for (sent, want) in [(1.25, 1.25), (7.0, 2.0), (-3.0, 0.0), (0.0, 0.0)] {
        let before = r.fake.starts.lock().unwrap().len();
        let (c, j, t) = r.call("POST", "/lora/scale", Some(json!({ "path": good, "scale": sent }))).await;
        assert_eq!(c, 200, "{t}");
        assert_eq!(j["scale"].as_f64(), Some(want as f64), "sent {sent}");
        assert_eq!(r.saved().await, vec![(good.clone(), want)]);
        assert_eq!(r.fake.starts.lock().unwrap().len(), before + 1, "a scale change reloads the engine");
    }
    // a second adapter: the order is kept
    let second = r.p("second.gguf");
    std::fs::copy(&r.good, &second).unwrap();
    let (c, _, t) = r.call("POST", "/lora/add", Some(json!({ "path": second }))).await;
    assert_eq!(c, 200, "{t}");
    assert_eq!(r.saved().await, vec![(good.clone(), 0.0), (second.clone(), 1.0)]);
    // remove the first
    let (c, j, _) = r.call("POST", "/lora/remove", Some(json!({ "path": good }))).await;
    assert_eq!((c, j["restarted"].clone()), (200, json!(true)));
    assert_eq!(r.saved().await, vec![(second.clone(), 1.0)]);
    assert_eq!(r.fake.starts.lock().unwrap().last().unwrap(), &vec![(second.clone(), 1.0)]);
    // removing what is not listed, and changing its scale
    for path in ["/lora/remove", "/lora/scale"] {
        let (c, _, t) = r.call("POST", path, Some(json!({ "path": good, "scale": 1 }))).await;
        assert_eq!((c, err_code(&t).as_str()), (404, "err_lora_notlisted"), "{path}");
    }
    let (_, j, _) = r.call("POST", "/lora/remove", Some(json!({ "path": second }))).await;
    assert_eq!(j["lora"], json!([]));
    assert!(r.saved().await.is_empty());
}

#[tokio::test]
async fn refusals_leave_the_settings_untouched() {
    let r = rig("llama").await;
    let good = r.good.display().to_string();
    assert_eq!(r.call("POST", "/lora/add", Some(json!({ "path": good }))).await.0, 200);
    let starts = r.fake.starts.lock().unwrap().len();
    let disk = std::fs::read_to_string(r.files.path("settings.json")).unwrap();

    // files that are not what they should be
    let (wrong_arch, garbage, truncated, not_adapter, text) = (r.p("wrong-arch.gguf"), r.p("garbage.gguf"), r.p("truncated.gguf"), r.p("not-adapter.gguf"), r.p("notes.txt"));
    write_adapter(&make_adapter(4, 8.0, 9, 0.3, &[F32], false), "qwen2", std::path::Path::new(&wrong_arch));
    std::fs::write(&garbage, b"this is not a gguf file at all").unwrap();
    let bytes = std::fs::read(&r.good).unwrap();
    std::fs::write(&truncated, &bytes[..bytes.len() / 2]).unwrap();
    std::fs::copy(&r.base, &not_adapter).unwrap(); // a real GGUF, but a model
    std::fs::write(&text, b"x").unwrap();
    let cases: Vec<(String, &str, &str)> = vec![
        (wrong_arch.clone(), "err_lora_arch", "adapter of another architecture"),
        (garbage.clone(), "err_not_gguf_file", "not a GGUF"),
        (truncated.clone(), "err_lora_truncated", "truncated"),
        (not_adapter.clone(), "err_lora_not_adapter", "a model, not an adapter"),
        (r.p("missing.gguf"), "err_lora_missing", "file that does not exist"),
        (text.clone(), "err_lora_path", "not a .gguf name"),
        ("relative/adapter.gguf".to_string(), "err_lora_path", "relative path"),
        (String::new(), "err_lora_path", "empty path"),
        (good.clone(), "err_lora_dup", "the same adapter twice"),
    ];
    for (path, want, what) in cases {
        for route in ["/lora/add", "/lora/validate"] {
            let (c, _, t) = r.call("POST", route, Some(json!({ "path": path }))).await;
            // "twice" only matters for add; validate of a listed adapter is fine
            if want == "err_lora_dup" && route == "/lora/validate" {
                assert_eq!(c, 200);
                continue;
            }
            assert_eq!((c, err_code(&t).as_str()), (400, want), "{route}: {what}: {t}");
        }
    }
    assert_eq!(r.saved().await, vec![(good.clone(), 1.0)], "the list is the same after every refusal");
    assert_eq!(std::fs::read_to_string(r.files.path("settings.json")).unwrap(), disk, "nothing was written to disk");
    assert_eq!(r.fake.starts.lock().unwrap().len(), starts, "the engine was not restarted by a refusal");

    // too many
    for i in 0..7 {
        let p = r.p(&format!("copy{i}.gguf"));
        std::fs::copy(&r.good, &p).unwrap();
        assert_eq!(r.call("POST", "/lora/add", Some(json!({ "path": p }))).await.0, 200, "adapter {i}");
    }
    assert_eq!(r.saved().await.len(), 8);
    let extra = r.p("one-more.gguf");
    std::fs::copy(&r.good, &extra).unwrap();
    let (c, _, t) = r.call("POST", "/lora/add", Some(json!({ "path": extra }))).await;
    assert_eq!((c, err_code(&t).as_str()), (400, "err_lora_too_many"));
    assert_eq!(r.saved().await.len(), 8);
}

#[tokio::test]
async fn the_settings_route_applies_the_same_rules() {
    let r = rig("llama").await;
    let base = r.st.settings.read().await.clone();
    let put = |lora: Value| {
        let mut s = serde_json::to_value(&base).unwrap();
        s["lora"] = lora;
        s
    };
    let good = r.good.display().to_string();
    for (lora, want, what) in [
        (json!([{ "path": "rel.gguf", "scale": 1 }]), "err_lora_path", "relative"),
        (json!([{ "path": "C:\\a\\b.txt", "scale": 1 }]), "err_lora_path", "not .gguf"),
        (json!([{ "path": good, "scale": 1 }, { "path": good.to_uppercase(), "scale": 1 }]), "", "same file in other case (Windows only)"),
        (json!([{ "path": good, "scale": 1 }, { "path": good, "scale": 1 }]), "err_lora_dup", "same file twice"),
    ] {
        let (c, _, t) = r.call("PUT", "/settings", Some(put(lora))).await;
        if want.is_empty() {
            assert!(c == 200 || c == 400, "{what}");
            if c == 200 {
                // on Windows the second spelling is the same file, so it would have been refused; elsewhere it is another path
                assert!(!cfg!(windows), "{what}: accepted on Windows");
            } else {
                assert_eq!(err_code(&t), "err_lora_dup");
            }
            // back to a clean list
            r.call("PUT", "/settings", Some(put(json!([])))).await;
        } else {
            assert_eq!((c, err_code(&t).as_str()), (400, want), "{what}");
        }
    }
    let nine: Vec<Value> = (0..9).map(|i| json!({ "path": r.p(&format!("n{i}.gguf")), "scale": 1 })).collect();
    let (c, _, t) = r.call("PUT", "/settings", Some(put(Value::Array(nine)))).await;
    assert_eq!((c, err_code(&t).as_str()), (400, "err_lora_too_many"));
    // scale is clamped; an old settings file without `lora` still loads
    let (c, j, _) = r.call("PUT", "/settings", Some(put(json!([{ "path": good, "scale": 9.5 }])))).await;
    assert_eq!(c, 200);
    assert_eq!(j["settings"]["lora"][0]["scale"].as_f64(), Some(2.0));
    let old: Settings = serde_json::from_str(r#"{"model":"a.gguf","engine_kind":"native"}"#).unwrap();
    assert!(old.lora.is_empty());
}

#[tokio::test]
async fn the_list_says_why_an_adapter_does_not_fit_and_when_the_gpu_is_set_aside() {
    let r = rig("llama").await;
    let good = r.good.display().to_string();
    // an adapter of another architecture and one for a model the own engine cannot adapt, put in the settings by hand
    let wrong = r.p("wrong.gguf");
    write_adapter(&make_adapter(4, 8.0, 9, 0.3, &[F32], false), "qwen2", std::path::Path::new(&wrong));
    {
        let mut s = r.st.settings.write().await;
        s.lora = vec![LoraEntry { path: good.clone(), scale: 1.0 }, LoraEntry { path: wrong.clone(), scale: 1.0 }, LoraEntry { path: r.p("gone.gguf"), scale: 1.0 }];
    }
    let (_, j, _) = r.call("GET", "/lora", None).await;
    let states: Vec<_> = j["adapters"].as_array().unwrap().iter().map(|a| (a["state"].as_str().unwrap().to_string(), a["reason"].as_str().map(err_code))).collect();
    assert_eq!(states, [("ready".to_string(), None), ("error".to_string(), Some("err_lora_arch".to_string())), ("error".to_string(), Some("err_lora_missing".to_string()))]);
    // the reason is a coded error with the English text, for the card
    assert!(crate::errcode::english(j["adapters"][1]["reason"].as_str().unwrap()).contains("qwen2"));

    // processor: the GPU is set aside while an adapter is usable (CPU only), and the list says so
    for (proc_, want) in [("cpu", false), ("auto", true), ("gpu", true)] {
        r.st.settings.write().await.processor = proc_.into();
        let (_, j, _) = r.call("GET", "/lora", None).await;
        assert_eq!(j["cpu_fallback"].as_bool(), Some(want), "processor {proc_}");
    }
    // with only unusable adapters (or scale 0) nothing is set aside
    r.st.settings.write().await.lora = vec![LoraEntry { path: wrong.clone(), scale: 1.0 }, LoraEntry { path: good.clone(), scale: 0.0 }];
    let (_, j, _) = r.call("GET", "/lora", None).await;
    assert_eq!(j["cpu_fallback"].as_bool(), Some(false));

    // a model the own engine does not adapt: the reason is err_lora_base_arch and the card offers the llama.cpp engine
    let other = r.p("gemma.gguf");
    write_base(&base_weights("llama", 3), F32, "gemma2", std::path::Path::new(&other));
    let g2 = r.p("gemma-adapter.gguf");
    write_adapter(&make_adapter(4, 8.0, 9, 0.3, &[F32], false), "gemma2", std::path::Path::new(&g2));
    {
        let mut s = r.st.settings.write().await;
        s.model_path = other.clone();
        s.lora = vec![LoraEntry { path: g2.clone(), scale: 1.0 }];
    }
    let (_, j, _) = r.call("GET", "/lora", None).await;
    assert_eq!((j["adapters"][0]["state"].as_str(), j["adapters"][0]["reason"].as_str().map(err_code)), (Some("error"), Some("err_lora_base_arch".to_string())));
    // ... which accepts it with the llama.cpp engine's rules
    r.st.settings.write().await.engine_kind = "llama".into();
    let (_, j, _) = r.call("GET", "/lora", None).await;
    assert_eq!(j["adapters"][0]["state"].as_str(), Some("ready"), "{j}");
    assert_eq!(j["cpu_fallback"].as_bool(), Some(false), "llama.cpp keeps its GPU");
    // add refuses with the reason for the own engine, accepts for llama.cpp
    r.st.settings.write().await.lora.clear();
    let (c, _, _) = r.call("POST", "/lora/add", Some(json!({ "path": g2 }))).await;
    assert_eq!(c, 200);
    // without a model chosen, an adapter is only checked by itself
    {
        let mut s = r.st.settings.write().await;
        s.lora.clear();
        s.model_path.clear();
        s.model.clear();
    }
    let (c, j, _) = r.call("GET", "/lora", None).await;
    assert_eq!((c, j["model"].is_null()), (200, true));
    let (c, _, _) = r.call("POST", "/lora/add", Some(json!({ "path": good }))).await;
    assert_eq!(c, 200);
    let _ = &r.base;
}

#[tokio::test]
async fn a_model_with_an_image_or_audio_companion_refuses_adapters_on_the_own_engine() {
    let r = rig("llama").await;
    // `<model>.mmproj.gguf` beside the model
    std::fs::write(r.files.path("base.mmproj.gguf"), b"GGUF").unwrap();
    let (c, _, t) = r.call("POST", "/lora/add", Some(json!({ "path": r.good.display().to_string() }))).await;
    assert_eq!((c, err_code(&t).as_str()), (400, "err_lora_multimodal"));
    assert!(r.saved().await.is_empty());
}
