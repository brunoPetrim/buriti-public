//! The catalog row and the routes through the real HTTP server, with a network that is one line long. No model file is read and nothing is downloaded.

use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    api::{Loader, Net, LOADERS},
    catalog,
    unit_tests::{day, table, Naive},
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

#[test]
fn a71_fore_the_catalog_row_is_complete() {
    let m = &catalog::MODEL;
    // a pinned revision, never a branch that can move
    let rev = m.url.split("/resolve/").nth(1).and_then(|r| r.split('/').next()).unwrap();
    assert!(rev.len() == 40 && rev.bytes().all(|c| c.is_ascii_hexdigit()), "{}", m.url);
    assert!(m.sha256.len() == 64 && m.sha256.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
    assert_eq!((m.size, m.license), (92_882_932, "Apache License 2.0"));
    let s = catalog::specs(Some("http://127.0.0.1:9/"));
    assert!(s.len() == 1 && s[0].url.starts_with("http://127.0.0.1:9/amazon/chronos-3-mini/resolve/") && s[0].name == "model.safetensors");
    assert_eq!(catalog::specs(None)[0].url, m.url);
}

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

struct Rig {
    port: u16,
    dir: PathBuf,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn rig() -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-forecast-api-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let net: Loader = Arc::new(|_: &Path| Ok(Box::new(Naive(50.0)) as Net));
    LOADERS.lock().unwrap().push((port, net));
    let idle: Arc<dyn Engine> = Arc::new(Idle);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings::default()),
        engines: Engines { llama: idle.clone(), native: idle },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, dir }
}

impl Rig {
    fn install(&self) {
        let d = catalog::folder(&self.dir.join("models"));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join(catalog::MODEL.file), b"not read: the network is a fake").unwrap();
    }

    async fn send(&self, path: &str, body: Option<Value>) -> (u16, Value) {
        let c = reqwest::Client::builder().no_proxy().timeout(std::time::Duration::from_secs(60)).build().unwrap();
        let url = format!("http://127.0.0.1:{}/api/forecast/{path}", self.port);
        let r = match body {
            Some(b) => c.post(url).json(&b),
            None => c.get(url),
        };
        let r = r.header("X-Buriti-Token", "t").send().await.expect("request");
        let status = r.status().as_u16();
        let text = r.text().await.expect("body");
        // an error comes as text, which may be the JSON of a coded error
        (status, serde_json::from_str(&text).unwrap_or(Value::String(text)))
    }

    /// The store of the tables and the turn are one for the whole process: another test may have pushed the table out, or may be working.
    async fn run(&self, extra: Value) -> (u16, Value) {
        let mut last = (0, Value::Null);
        for _ in 0..200 {
            let rows: Vec<_> = (0..28).map(|i| (Some(day(2024, 1, 1) + i), Some(["10.5", "12.5", "11", "14", "30", "44", "9"][i as usize % 7]))).collect();
            let mut b = json!({ "id": crate::sheets::store_put(table(&rows)), "date": 0, "value": 1, "steps": 7 });
            for (k, v) in extra.as_object().unwrap() {
                b[k.as_str()] = v.clone();
            }
            last = self.send("run", Some(b)).await;
            if last.1["code"] != "err_sheet_unknown" && last.1["code"] != "err_fc_busy" {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
        last
    }
}

#[tokio::test]
async fn a71_fore_a_forecast_through_the_route() {
    let r = rig().await;
    r.install();
    let (st, v) = r.run(json!({})).await;
    assert_eq!(st, 200, "{v}");
    assert_eq!((v["column"].as_str(), v["date_column"].as_str(), v["decimals"].as_u64()), (Some("Sold"), Some("When"), Some(1)));
    assert_eq!(v["step"], json!({ "unit": "day", "every": 1 }));
    assert_eq!((v["points"].as_u64(), v["gaps"].as_u64(), v["history"].as_array().map(Vec::len)), (Some(28), Some(0), Some(28)));
    assert_eq!(v["history"][0], json!(["2024-01-01", 10.5]));
    let f = v["forecast"].as_array().unwrap();
    assert_eq!((f.len(), f[0]["label"].as_str(), f[6]["label"].as_str()), (7, Some("2024-01-29"), Some("2024-02-04")));
    // the network says 59 (the last value and 50 more); the week repeats exactly, and the answer says that the simple rule wins
    assert!((f[0]["mid"].as_f64().unwrap() - 59.0).abs() < 1e-9 && f[0]["low"].as_f64().unwrap() < 59.0 && f[0]["high"].as_f64().unwrap() > 59.0, "{v}");
    assert_eq!((v["season"].as_u64(), v["season_from"].as_str(), v["rule"].as_str()), (Some(7), Some("calendar"), Some("season")));
    assert_eq!(f.iter().map(|x| x["simple"].as_f64().unwrap()).collect::<Vec<_>>(), [10.5, 12.5, 11.0, 14.0, 30.0, 44.0, 9.0]);
    let c = &v["check"];
    assert_eq!((c["verdict"].as_str(), c["season"].as_f64(), c["windows"].as_u64(), c["each"].as_u64(), c["hidden"].as_u64()), (Some("simple"), Some(0.0), Some(2), Some(7), Some(14)), "{c}");
}

#[tokio::test]
async fn a71_fore_what_cannot_be_forecast_is_refused() {
    let r = rig().await;
    let (st, v) = r.run(json!({})).await;
    assert_eq!((st, v["code"].as_str()), (409, Some("err_fc_not_installed")), "{v}");
    r.install();
    for (extra, code) in [
        (json!({ "steps": 0 }), "err_fc_steps"),
        (json!({ "steps": 366 }), "err_fc_steps"),
        (json!({ "season": 1 }), "err_fc_season"),
        (json!({ "season": 15 }), "err_fc_season"),
        (json!({ "value": 2 }), "err_fc_not_number"),
        (json!({ "date": 2 }), "err_fc_not_date"),
    ] {
        let (st, v) = r.run(extra.clone()).await;
        assert_eq!((st, v["code"].as_str()), (400, Some(code)), "{extra}: {v}");
    }
    let (st, _) = r.run(json!({ "repeat": "max" })).await;
    assert_eq!(st, 400);
    let (st, v) = r.send("run", Some(json!({ "id": "nothing", "value": 1, "steps": 3 }))).await;
    assert_eq!((st, v["code"].as_str()), (404, Some("err_sheet_unknown")), "{v}");
}

#[tokio::test]
async fn a71_fore_the_model_card_and_the_delete() {
    let r = rig().await;
    let (st, v) = r.send("model", None).await;
    assert_eq!((st, v["installed"].as_bool(), v["installing"].as_bool(), v["license"].as_str(), v["max_steps"].as_u64()), (200, Some(false), Some(false), Some("Apache License 2.0"), Some(365)), "{v}");
    r.install();
    assert_eq!(r.send("model", None).await.1["installed"], true);
    let mut last = (0, Value::Null);
    for _ in 0..600 {
        last = r.send("delete", Some(json!({}))).await;
        if last.0 != 409 {
            break;
        }
        assert_eq!(last.1["code"], "err_fc_busy", "{}", last.1);
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert_eq!((last.0, last.1["removed"].as_bool()), (200, Some(true)), "{}", last.1);
    assert!(!catalog::installed(&r.dir.join("models")));
}
