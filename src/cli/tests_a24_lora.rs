//! Tests of `buriti lora ...` (A24-LORAP1): the pure helpers, the argument parser, the completion and every action against a real
//! HTTP server with the FAKE trainer (no model weights). Planted bugs (`BURITI_PLANT_A24_LORAP1=<n>`) and the test that must fail:
//!   43 several adapters match a prefix and the first is taken -> adapters_are_picked_by_id_prefix_or_name_and_never_guessed
//!   44 a .csv file is read as jsonl                           -> the_kind_of_a_file_comes_from_its_extension
//!   45 a stopped training is reported as success              -> a_stopped_training_is_an_error_of_the_command

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    args::parse,
    complete::{complete, CompleteCtx, Kind},
    ctx::{CliError, Ctx, LineReader},
    dispatch,
    lora_cmd::{fmt_secs, kept_line, kind_of_extension, pick_adapter, progress_line, warning_text},
    registry,
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    lora_job::{self, tests::Fake},
    server::{router_with, AppState, Engines},
};

fn s(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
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
        EngineStatus { state: "ready", message: None }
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
    dir: std::path::PathBuf,
    fake: Arc<Fake>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn paths_in(dir: &std::path::Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

async fn rig(steps: u64, step_ms: u64) -> Rig {
    let dir = lora_job::tests::temp_home("cli");
    let paths = paths_in(&dir);
    std::fs::create_dir_all(&paths.models).unwrap();
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&[0u8; 60]);
    std::fs::write(paths.models.join("base-qwen.gguf"), &gguf).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Idle);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { engine_kind: "native".into(), ..Settings::default() }),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey-0123456789abcdef0123456789abcdef".into()),
        port,
    });
    let app = router_with(state, false);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    let fake = Fake::new(steps, step_ms);
    lora_job::OVERRIDES.lock().unwrap().push((port, fake.clone()));
    Rig { port, dir, fake }
}

async fn cmd(r: &Rig, argv: &[&str], input: &[&str]) -> (Result<(), CliError>, String) {
    let (mut ctx, buf) = Ctx::for_test(paths_in(&r.dir), r.port, "t");
    ctx.set_lines(LineReader::from_lines(input));
    let words = s(argv);
    let res = dispatch(&mut ctx, &words[0], &words[1..]).await;
    let out = buf.lock().unwrap().clone();
    (res, out)
}

fn write_jsonl(dir: &std::path::Path, name: &str, n: usize) -> String {
    let lines: Vec<String> = (0..n).map(|i| format!(r#"{{"prompt":"question {i}?","completion":"answer number {i}"}}"#)).collect();
    let p = dir.join(name);
    std::fs::write(&p, lines.join("\n")).unwrap();
    p.display().to_string()
}

// ------------------------------------------------------------------------------------------------ pure

#[test]
fn the_kind_of_a_file_comes_from_its_extension() {
    for (f, k) in [("a.jsonl", "jsonl"), ("A.JSON", "jsonl"), ("x.ndjson", "jsonl"), ("data.csv", "csv"), ("data.tsv", "csv"), ("notes.txt", "text"), ("README.md", "text")] {
        assert_eq!(kind_of_extension(f), Some(k), "{f}");
    }
    assert_eq!(kind_of_extension("archive.zip"), None);
    assert_eq!(kind_of_extension("noextension"), None);
}

#[test]
fn adapters_are_picked_by_id_prefix_or_name_and_never_guessed() {
    let list = vec![
        json!({ "id": "aaaa1111aaaa1111", "name": "Poet" }),
        json!({ "id": "aaaa2222aaaa2222", "name": "Lawyer" }),
        json!({ "id": "bbbb3333bbbb3333", "name": "poet" }),
    ];
    assert_eq!(pick_adapter(&list, "aaaa1111aaaa1111").unwrap(), "aaaa1111aaaa1111");
    assert_eq!(pick_adapter(&list, "bbbb").unwrap(), "bbbb3333bbbb3333");
    assert_eq!(pick_adapter(&list, "lawyer").unwrap(), "aaaa2222aaaa2222");
    let e = pick_adapter(&list, "aaaa").unwrap_err();
    assert_eq!(e.code, 2, "two ids start with aaaa: {}", e.msg);
    let e = pick_adapter(&list, "poet").unwrap_err();
    assert_eq!(e.code, 2, "two names match: {}", e.msg);
    assert_eq!(pick_adapter(&list, "zzzz").unwrap_err().code, 4);
    assert_eq!(pick_adapter(&list, "aa").unwrap_err().code, 4, "a prefix needs 4 characters");
    assert_eq!(pick_adapter(&list, " ").unwrap_err().code, 2);
}

#[test]
fn the_text_of_the_lines_is_readable() {
    assert_eq!(fmt_secs(45), "45s");
    assert_eq!(fmt_secs(750), "12m 30s");
    assert_eq!(fmt_secs(3900), "1h 05m");
    let st = json!({ "step": 12, "steps": 80, "epoch": 1, "epochs": 2, "loss_train": 1.23456, "loss_valid": 1.5, "tokens_per_s": 12.34, "eta_s": 600 });
    assert_eq!(progress_line(&st), "step 12/80 (epoch 1/2)  loss 1.235  valid 1.500  12.3 tok/s  about 10m 00s left");
    assert_eq!(progress_line(&json!({ "step": 0, "steps": 0 })), "step 0/0 (epoch 1/1)");
    let mut best = st.clone();
    best["best_epoch"] = json!(1);
    assert!(progress_line(&best).contains("valid 1.500 (best: epoch 1)"));
    let k = |v: Value| kept_line(&v);
    assert!(k(json!({ "kept_epoch": 2, "epochs_run": 5, "stopped_early": true })).is_some_and(|l| l.contains("epoch 2 of 5") && l.contains("stopped early")));
    assert!(k(json!({ "kept_epoch": 3, "epochs_run": 3, "stopped_early": false })).is_some_and(|l| l.contains("the last one") && !l.contains("early")));
    assert!(k(json!({ "kept_epoch": 0, "epochs_run": 3 })).is_some_and(|l| l.contains("last state")));
    assert_eq!(k(json!({ "name": "made by an older program" })), None);
    let w = |code: &str, vars: Value| warning_text(&json!({ "code": code, "vars": vars }));
    assert!(w("few_examples", json!({ "n": 7, "min": 50 })).contains("only 7 examples"));
    assert!(w("duplicates", json!({ "n": 3 })).contains("3 duplicate"));
    assert!(w("bad_rows", json!({ "n": 2, "first": 9 })).contains("first is row 9"));
    assert!(w("too_long", json!({ "n": 4, "ctx": 512 })).contains("512"));
    assert_eq!(w("something_new", json!({})), "something_new");
}

/// The help says the same families as the trainer (it used to stop at "Llama, Qwen2 and Qwen3").
#[test]
fn the_help_lists_every_family_the_trainer_covers() {
    let c = registry::find("lora").expect("the command is registered");
    let covered = crate::native::lora_p0::lora_p1::lora_train::product::COVERED_TEXT.trim_end_matches(" files");
    assert!(c.description.contains(covered), "description: {covered}");
    assert!(c.summary.contains(covered.trim_start_matches("dense ")), "summary: {covered}");
}

#[test]
fn the_parser_knows_the_flags_and_the_completion_helps() {
    let c = registry::find("lora").expect("the command is registered");
    assert!(c.usage.contains("buriti lora train") && c.usage.contains("buriti lora list") && c.usage.contains("buriti lora export") && c.usage.contains("buriti lora use") && c.usage.contains("buriti lora delete"));
    let a = parse(c, &s(&["train", "--model", "qwen", "--data", "x.jsonl", "--mode", "fast", "--epochs", "3", "--rank", "16", "--lr", "0.0005", "--resume", "abc", "--yes", "--json"])).unwrap();
    assert_eq!((a.pos.as_slice(), a.get("model"), a.get("mode"), a.has("yes"), a.json()), (&["train".to_string()][..], Some("qwen"), Some("fast"), true, true));
    assert_eq!(a.num::<u64>("epochs").unwrap(), Some(3));
    assert_eq!(a.num::<f64>("lr").unwrap(), Some(0.0005));
    assert!(a.num::<u64>("mode").is_err(), "a word is not a number");
    assert_eq!(parse(c, &s(&["train", "--bogus"])).unwrap_err().code, 2);
    assert_eq!(parse(c, &s(&["train", "--model"])).unwrap_err().code, 2, "a value is needed");
    // the completion: the actions, the values of --kind, --mode and --format
    let line = |t: &str| t.chars().collect::<Vec<char>>();
    let cc = CompleteCtx { kind: Kind::Command, models: &[] };
    let cands = |t: &str| complete(&line(t), t.chars().count(), &cc).candidates;
    assert_eq!(cands("lora "), vec!["delete", "export", "join", "list", "toolcheck", "train", "use"]);
    assert_eq!(cands("lora join --type "), vec!["F16", "Q8_0", "same"]);
    assert_eq!(cands("lora tr"), vec!["train"]);
    assert_eq!(cands("lora train --mode "), vec!["balanced", "fast", "quality"]);
    assert_eq!(cands("lora train --kind "), vec!["csv", "jsonl", "text"]);
    assert_eq!(cands("lora export x --format "), vec!["gguf", "peft"]);
    assert!(cands("lora train --").contains(&"--model".to_string()) && cands("lora train --").contains(&"--resume".to_string()));
}

// ------------------------------------------------------------------------------------------------ against a server

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn train_prints_the_estimate_follows_every_step_and_names_the_adapter() {
    let r = rig(25, 4).await;
    let data = write_jsonl(&r.dir, "answers.jsonl", 60);
    let (res, out) = cmd(&r, &["lora", "train", "--model", "base-qwen", "--data", &data, "--name", "cli adapter", "--mode", "fast", "--yes", "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    let lines: Vec<Value> = out.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|_| panic!("a JSON line: {l}"))).collect();
    assert_eq!(lines[0]["status"], "estimate", "{out}");
    assert_eq!(lines[0]["data"]["examples"], 60);
    assert_eq!(lines[0]["estimate"]["verdict"]["level"], "ok");
    let steps: Vec<&Value> = lines.iter().filter(|l| l["status"] == "training").collect();
    assert!(!steps.is_empty() && steps.iter().any(|l| l["step"].as_u64().unwrap_or(0) > 0), "{out}");
    let done = lines.last().unwrap();
    assert_eq!(done["status"], "done", "{out}");
    let id = done["adapter_id"].as_str().unwrap().to_string();
    assert!(lora_job::valid_id(&id));
    assert_eq!((done["kept_epoch"].as_u64(), done["stopped_early"].as_bool()), (Some(1), Some(false)), "{out}");
    // list shows it, by name and by id
    let (res, out) = cmd(&r, &["lora", "list"], &[]).await;
    res.unwrap();
    assert!(out.contains("cli adapter") && out.contains(&id) && out.contains("base-qwen.gguf"), "{out}");
    let (res, out) = cmd(&r, &["lora", "list", "--json"], &[]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!((v["adapters"][0]["id"].as_str(), v["adapters"][0]["name"].as_str()), (Some(id.as_str()), Some("cli adapter")));
    assert!(v["checkpoints"].as_array().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_human_output_has_the_summary_the_warnings_and_the_end() {
    let r = rig(8, 2).await;
    let data = write_jsonl(&r.dir, "few.jsonl", 12);
    let (res, out) = cmd(&r, &["lora", "train", "--model", "base-qwen.gguf", "--data", &data, "--yes"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert!(out.contains("Data: 12 examples"), "{out}");
    assert!(out.contains("Warning: only 12 examples"), "{out}");
    assert!(out.contains("Model base-qwen.gguf: rank 8") && out.contains("an estimate"), "{out}");
    assert!(out.contains("Done. Adapter ") && out.contains("buriti lora use"), "{out}");
    assert!(out.contains("Kept epoch 1"), "the end says which epoch is in the file: {out}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_folder_of_text_files_and_the_saved_chats_are_data_too() {
    let r = rig(5, 1).await;
    let folder = r.dir.join("notes");
    std::fs::create_dir_all(&folder).unwrap();
    let words: String = (0..300).map(|i| format!("word{i}")).collect::<Vec<_>>().join(" ");
    std::fs::write(folder.join("a.txt"), &words).unwrap();
    std::fs::write(folder.join("b.txt"), &words).unwrap();
    let (res, out) = cmd(&r, &["lora", "train", "--model", "base", "--data", &folder.display().to_string(), "--yes", "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    let first: Value = serde_json::from_str(out.lines().next().unwrap()).unwrap();
    // the two files are the same text: each of its two chunks appears twice, so two examples are kept and two are duplicates
    assert_eq!(first["data"]["examples"], 2, "{out}");
    assert!(first["data"]["warnings"].as_array().unwrap().iter().any(|w| w["code"] == "duplicates" && w["vars"]["n"] == 2), "{out}");
    // chats: none saved yet
    let (res, _) = cmd(&r, &["lora", "train", "--model", "base", "--data", "chats", "--yes"], &[]).await;
    let e = res.unwrap_err();
    assert!(e.msg.to_lowercase().contains("examples"), "{}", e.msg);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn usage_errors_and_not_found_have_the_exit_codes_of_the_registry() {
    let r = rig(3, 1).await;
    let data = write_jsonl(&r.dir, "d.jsonl", 10);
    let bad = |argv: &[&str], code: i32| {
        let argv: Vec<String> = argv.iter().map(|w| w.to_string()).collect();
        (argv, code)
    };
    for (argv, code) in [
        bad(&["lora"], 2),
        bad(&["lora", "frobnicate"], 2),
        bad(&["lora", "train"], 2),
        bad(&["lora", "train", "--model", "base"], 2),
        bad(&["lora", "train", "--model", "base", "--data", &data, "--mode", "turbo"], 2),
        bad(&["lora", "train", "--model", "base", "--data", &data, "--kind", "xml"], 2),
        bad(&["lora", "train", "--model", "base", "--data", &data, "--rank", "many"], 2),
        bad(&["lora", "train", "--model", "nothing-like-it", "--data", &data], 4),
        bad(&["lora", "train", "--model", "base", "--data", "C:/no/such/file.jsonl"], 4),
        bad(&["lora", "train", "--model", "base", "--data", &r.dir.join("noext").display().to_string()], 4),
        bad(&["lora", "export", "x"], 2),
        bad(&["lora", "export", "zzzz1234", "--out", "x.gguf"], 4),
        bad(&["lora", "use"], 2),
        bad(&["lora", "use", "zzzz1234"], 4),
        bad(&["lora", "delete", "zzzz1234", "--yes"], 4),
        // planted bug 46: the option is silently ignored and the unknown checkpoint answers something else
        bad(&["lora", "train", "--resume", "0000000000000000", "--epochs", "3"], 2),
    ] {
        let words: Vec<&str> = argv.iter().map(String::as_str).collect();
        let (res, _) = cmd(&r, &words, &[]).await;
        let e = res.err().unwrap_or_else(|| panic!("{words:?} should fail"));
        assert_eq!(e.code, code, "{words:?}: {}", e.msg);
    }
    assert!(lora_job::current(r.port).is_none(), "no job was started by a refused command");
    // an unknown extension needs --kind
    let odd = r.dir.join("data.bin");
    std::fs::write(&odd, std::fs::read(&data).unwrap()).unwrap();
    let (res, _) = cmd(&r, &["lora", "train", "--model", "base", "--data", &odd.display().to_string(), "--yes"], &[]).await;
    assert_eq!(res.unwrap_err().code, 2);
    let (res, out) = cmd(&r, &["lora", "train", "--model", "base", "--data", &odd.display().to_string(), "--kind", "jsonl", "--yes", "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_that_does_not_fit_is_a_failure_with_the_reason_and_starts_nothing() {
    let r = rig(3, 1).await;
    r.fake.huge_memory.store(true, std::sync::atomic::Ordering::SeqCst);
    let data = write_jsonl(&r.dir, "d.jsonl", 30);
    let (res, _) = cmd(&r, &["lora", "train", "--model", "base", "--data", &data, "--yes"], &[]).await;
    let e = res.unwrap_err();
    assert_eq!(e.code, 1);
    assert!(e.msg.contains("does not fit") && e.msg.contains("needs about"), "{}", e.msg);
    assert!(lora_job::current(r.port).is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn export_use_and_delete_work_on_the_adapter_by_a_part_of_its_id() {
    let r = rig(6, 1).await;
    let data = write_jsonl(&r.dir, "d.jsonl", 30);
    let (res, out) = cmd(&r, &["lora", "train", "--model", "base", "--data", &data, "--name", "Poet", "--yes", "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    let id = serde_json::from_str::<Value>(out.lines().last().unwrap()).unwrap()["adapter_id"].as_str().unwrap().to_string();
    // export gguf: the bytes of the adapter file; peft: what the trainer gives
    let g = r.dir.join("out.gguf");
    let (res, out) = cmd(&r, &["lora", "export", &id[..6], "--format", "gguf", "--out", &g.display().to_string()], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert_eq!(std::fs::read(&g).unwrap(), b"GGUF-fake-adapter");
    assert!(out.contains("Wrote"), "{out}");
    let p = r.dir.join("out.zip");
    let (res, out) = cmd(&r, &["lora", "export", "Poet", "--format", "peft", "--out", &p.display().to_string(), "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert_eq!(std::fs::read(&p).unwrap(), b"PK-fake-zip");
    let j: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!((j["format"].as_str(), j["bytes"].as_u64()), (Some("peft"), Some(11)));
    for argv in [vec!["lora", "export", "Poet"], vec!["lora", "export", "Poet", "--out", "x", "--format", "onnx"]] {
        let (res, _) = cmd(&r, &argv, &[]).await;
        assert_eq!(res.unwrap_err().code, 2, "{argv:?}");
    }
    // use none works; use of a file that does not fit the model is refused with the reason of the adapters card
    let (res, out) = cmd(&r, &["lora", "use", "none"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert!(out.contains("No trained adapter"), "{out}");
    let (res, _) = cmd(&r, &["lora", "use", "Poet"], &[]).await;
    assert_eq!(res.unwrap_err().code, 1, "the fake adapter file is not a real GGUF and does not fit");
    // delete asks, and "n" keeps it
    let (res, _) = cmd(&r, &["lora", "delete", "Poet"], &["n"]).await;
    assert_eq!(res.unwrap_err().msg, "not deleted");
    assert_eq!(lora_job::list_adapters(&r.dir).len(), 1);
    let (res, out) = cmd(&r, &["lora", "delete", "Poet"], &["y"]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert!(lora_job::list_adapters(&r.dir).is_empty());
}

#[test]
fn a70_join_words_and_texts() {
    use super::lora_join_cmd::{joined_text, plan_text, result_text, split_strength};
    assert_eq!(split_strength("poems"), ("poems", 1.0));
    assert_eq!(split_strength("poems:0.5"), ("poems", 0.5));
    assert_eq!(split_strength(r"C:\x\a.gguf"), (r"C:\x\a.gguf", 1.0));
    assert_eq!(split_strength(r"C:\x\a.gguf:1.5"), (r"C:\x\a.gguf", 1.5));
    let mut p = json!({ "base": "b.gguf", "output": "b-joined-poems.gguf", "output_bytes": 1_000_000u64, "changed": 14, "copied": 9, "types": ["Q4_K"], "lossy": true, "licence": { "license": "Some Licence", "catalog_id": "the-id" } });
    let t = plan_text(&p);
    assert!(t.contains("b.gguf -> b-joined-poems.gguf") && t.contains("14 tensors change (Q4_K)") && t.contains("--type Q8_0") && t.contains("Some Licence") && t.contains("the-id"), "{t}");
    p["lossy"] = json!(false);
    p["licence"] = json!({ "license": null, "catalog_id": null });
    let t = plan_text(&p);
    assert!(!t.contains("--type Q8_0") && t.contains("does not say its licence"), "{t}");
    let t = result_text(&json!({ "output": "x.gguf", "output_bytes": 5, "kept": 0.914, "noise": 0.33 }));
    assert!(t.contains("91%") && t.contains("33%"), "{t}");
    assert_eq!(joined_text(&json!({ "base": "b.gguf", "adapters": "poems x0.5" })).as_deref(), Some("b.gguf + poems x0.5"));
    assert_eq!(joined_text(&Value::Null), None);
}

/// The whole command on real (tiny, synthetic) files.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_join_writes_a_model_and_says_what_is_in_it() {
    use crate::native::model::lora_tests::{base_weights, make_adapter, write_adapter, write_base, F32};
    let r = rig(1, 1).await;
    let models = r.dir.join("models");
    write_base(&base_weights("qwen2", 7), F32, "qwen2", &models.join("base-qwen.gguf"));
    let d = lora_job::adapters_dir(&r.dir).join("00000000000000a1");
    std::fs::create_dir_all(&d).unwrap();
    write_adapter(&make_adapter(2, 4.0, 5, 0.4, &[F32], false), "qwen2", &d.join("adapter.gguf"));
    std::fs::write(d.join("meta.json"), json!({ "id": "00000000000000a1", "name": "Poet", "base_name": "base-qwen.gguf", "base_sha256": "" }).to_string()).unwrap();
    for (argv, code) in [
        (vec!["lora", "join"], 2),
        (vec!["lora", "join", "--adapter", "Poet", "--type", "Q3_K"], 2),
        (vec!["lora", "join", "--adapter", "nobody"], 4),
        (vec!["lora", "join", "--adapter", "Poet", "--base", "nothing-like-it"], 4),
        (vec!["lora", "join", "--adapter", "Poet", "--imatrix", "none"], 4),
    ] {
        let (res, _) = cmd(&r, &argv, &[]).await;
        assert_eq!(res.unwrap_err().code, code, "{argv:?}");
    }
    let (res, out) = cmd(&r, &["lora", "join", "--adapter", "poet:0.5", "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    let end: Value = serde_json::from_str(out.lines().last().unwrap()).unwrap();
    assert_eq!((end["status"].as_str(), end["output"].as_str()), (Some("done"), Some("base-qwen-joined-Poet.gguf")), "{out}");
    assert_eq!(crate::quantize::join::joined(&models.join("base-qwen-joined-Poet.gguf")).unwrap().adapters, "Poet x0.5");
    let (res, out) = cmd(&r, &["show", "base-qwen-joined-Poet.gguf"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert!(out.contains("base-qwen.gguf + Poet x0.5"), "{out}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stopped_training_is_an_error_of_the_command() {
    let r = rig(600, 5).await;
    let data = write_jsonl(&r.dir, "d.jsonl", 30);
    let (dir, port) = (r.dir.clone(), r.port);
    let handle = tokio::spawn(async move {
        let (mut ctx, buf) = Ctx::for_test(paths_in(&dir), port, "t");
        ctx.set_lines(LineReader::from_lines(&[]));
        let words = s(&["train", "--model", "base", "--data", &data, "--yes", "--json"]);
        let res = dispatch(&mut ctx, "lora", &words).await;
        let out = buf.lock().unwrap().clone();
        (res, out)
    });
    // wait for a few steps, then stop it from outside (what the screen's Stop button does)
    let t0 = std::time::Instant::now();
    while lora_job::current(r.port).map(|j| j.status_json()["step"].as_u64().unwrap_or(0)).unwrap_or(0) < 3 {
        assert!(t0.elapsed() < std::time::Duration::from_secs(20), "the training did not start");
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    lora_job::stop(r.port).unwrap();
    let (res, out) = handle.await.unwrap();
    let e = res.err().unwrap_or_else(|| panic!("a stopped training must not be reported as done: {out}"));
    assert_eq!(e.code, 1);
    assert!(e.msg.contains("stopped") && e.msg.contains("--resume"), "{}", e.msg);
    assert!(!out.contains("\"status\":\"done\""), "{out}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn resume_continues_a_checkpoint_from_its_step() {
    let r = rig(40, 4).await;
    // a job that was stopped after some steps, then the app "closed"
    let model = r.dir.join("models").join("base-qwen.gguf");
    let l = lora_job::Launch {
        name: "Half done".into(),
        model: "base-qwen.gguf".into(),
        model_path: model,
        params: lora_job::params_for("fast", &Default::default()).unwrap(),
        ckpt_layers: false,
        mem_mb: 100,
        train: lora_job::tests::examples(30),
        valid: lora_job::tests::examples(3),
        base_sha: Some("cd".repeat(32)),
    };
    let j = lora_job::launch(r.port, &r.dir, r.fake.clone(), l).unwrap();
    let t0 = std::time::Instant::now();
    while j.status_json()["step"].as_u64().unwrap_or(0) < 12 {
        assert!(t0.elapsed() < std::time::Duration::from_secs(20));
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    lora_job::stop(r.port).unwrap();
    lora_job::tests::wait_state(r.port, &["cancelled"], 10);
    lora_job::forget(r.port);
    let (res, out) = cmd(&r, &["lora", "list"], &[]).await;
    res.unwrap();
    assert!(out.contains("Checkpoints that can be resumed") && out.contains(&j.id) && out.contains("Half done"), "{out}");
    let (res, out) = cmd(&r, &["lora", "train", "--resume", &j.id, "--json"], &[]).await;
    res.unwrap_or_else(|e| panic!("{e}\n{out}"));
    assert!(out.contains("\"status\":\"done\""), "{out}");
    let starts = r.fake.starts.lock().unwrap().clone();
    assert!(starts.len() == 2 && starts[1] >= 5, "the second run began at a checkpoint, not at zero: {starts:?}");
    let (res, _) = cmd(&r, &["lora", "train", "--resume", "0000000000000000"], &[]).await;
    assert_eq!(res.unwrap_err().code, 4, "an unknown checkpoint is not found");
}
