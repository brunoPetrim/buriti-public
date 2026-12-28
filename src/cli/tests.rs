//! Tests of the CLI: the registry against the handlers, the argument parser, the exit codes, the `--json` shapes and a few commands
//! against a real HTTP server (axum) with a fake engine, as `api_http_tests.rs` does. No model, no network.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{
    args::{parse, split_line},
    ctx::{CliError, Ctx, LineReader},
    dispatch, handlers, models, pick_command, registry,
    talk::{ChatCmd, ChatState},
};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, router_with, AppState, Engines},
};

fn names(v: &[String]) -> Vec<String> {
    v.to_vec()
}

fn s(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

// ------------------------------------------------------------------------------------------------ registry

#[test]
fn every_handler_has_registry_docs_and_the_other_way_round() {
    let mut h: Vec<&str> = handlers().iter().map(|(n, _)| *n).collect();
    let mut r: Vec<&str> = registry::COMMANDS.iter().map(|c| c.name).collect();
    h.sort();
    r.sort();
    assert_eq!(h, r, "a command exists without registry docs, or the registry documents a command that cannot run");
    let mut dup = r.clone();
    dup.dedup();
    assert_eq!(dup.len(), r.len(), "a command is documented twice");
}

#[test]
fn the_docs_of_every_command_are_complete_and_consistent() {
    for c in registry::COMMANDS {
        for (what, text) in [("summary", c.summary), ("usage", c.usage), ("description", c.description), ("output", c.output), ("json", c.json)] {
            assert!(!text.trim().is_empty(), "{}: empty {what}", c.name);
        }
        assert!(!c.examples.is_empty(), "{}: no example", c.name);
        // every option appears in the usage line, so the usage never hides one
        for f in c.flags {
            assert!(c.usage.contains(&format!("--{}", f.name)), "{}: --{} is not in the usage line", c.name, f.name);
            assert!(!f.summary.is_empty());
        }
        // an example that starts with `buriti <word>` uses a command that exists
        for e in c.examples {
            let mut w = e.cmd.split_whitespace();
            if w.next() == Some("buriti") {
                if let Some(second) = w.next().filter(|x| !x.starts_with('-')) {
                    assert!(registry::find(second).is_some(), "{}: the example `{}` uses an unknown command", c.name, e.cmd);
                }
            }
        }
        for (code, text) in c.exit_codes {
            assert!((1..=4).contains(code) && !text.is_empty(), "{}: odd exit code {code}", c.name);
        }
    }
    // the prompt-only commands are exactly the ones that make no sense outside it
    let only: Vec<&str> = registry::COMMANDS.iter().filter(|c| c.prompt_only).map(|c| c.name).collect();
    assert_eq!(only, vec!["exit", "shutdown"]);
}

#[test]
fn help_text_comes_from_the_registry() {
    let all = registry::render_overview(false);
    for c in registry::COMMANDS.iter().filter(|c| !c.prompt_only) {
        assert!(all.contains(c.name) && all.contains(c.summary), "`help` does not list {}", c.name);
    }
    assert!(!all.contains("shutdown"), "a prompt-only command must not be listed outside the prompt");
    assert!(registry::render_overview(true).contains("shutdown"));
    let pull = registry::render_command(registry::find("pull").unwrap());
    assert!(pull.contains("--file") && pull.contains("buriti pull") && pull.contains("Exit codes"));
    // the screen's JSON is made from the same table
    let j = registry::reference_json();
    assert_eq!(j["commands"].as_array().unwrap().len(), registry::COMMANDS.len());
    assert!(j["env"].as_array().unwrap().iter().any(|e| e["name"] == "BURITI_HOME"));
    assert_eq!(j["exit_codes"].as_array().unwrap().len(), 5);
}

// ------------------------------------------------------------------------------------------------ arguments

#[test]
fn switches_do_not_swallow_the_next_word_and_values_do() {
    let c = registry::find("pull").unwrap();
    let a = parse(c, &s(&["--json", "qwen", "--file", "x.gguf", "--port=9000"])).unwrap();
    assert!(a.json());
    assert_eq!(a.pos, vec!["qwen"], "--json took the next word as its value");
    assert_eq!(a.get("file"), Some("x.gguf"));
    assert_eq!(a.port().unwrap(), Some(9000));
}

#[test]
fn bad_arguments_are_usage_errors() {
    let c = registry::find("list").unwrap();
    for bad in [s(&["--nope"]), s(&["-x"]), s(&["--json=1"]), s(&["--port"])] {
        let e = parse(c, &bad).unwrap_err();
        assert_eq!(e.code, 2, "{bad:?}: {}", e.msg);
    }
    assert_eq!(parse(c, &s(&["--port", "80"])).unwrap().port().unwrap_err().code, 2);
    assert_eq!(parse(c, &s(&["--port", "abc"])).unwrap().port().unwrap_err().code, 2);
    // a flag the command does not have is refused even when another command has it
    assert!(parse(c, &s(&["--file", "x"])).is_err());
}

#[test]
fn help_double_dash_and_negative_numbers() {
    let c = registry::find("run").unwrap();
    assert!(parse(c, &s(&["-h"])).unwrap().help);
    assert!(parse(c, &s(&["m", "--help"])).unwrap().help);
    let a = parse(c, &s(&["m", "--", "--not-a-flag", "-3"])).unwrap();
    assert_eq!(a.pos, vec!["m", "--not-a-flag", "-3"]);
    let a = parse(c, &s(&["m", "--temperature", "-0.5", "hi"])).unwrap();
    assert_eq!(a.get("temperature"), Some("-0.5"));
    assert_eq!(a.rest_from(1), "hi");
}

#[test]
fn a_line_of_the_prompt_is_split_like_a_shell_without_escapes() {
    assert_eq!(split_line("run m \"two words\" 'x y'").unwrap(), s(&["run", "m", "two words", "x y"]));
    assert_eq!(split_line("  a   b ").unwrap(), s(&["a", "b"]));
    assert_eq!(split_line("load C:\\models\\x.gguf").unwrap(), s(&["load", "C:\\models\\x.gguf"]));
    assert_eq!(split_line("say \"\"").unwrap(), s(&["say", ""]));
    assert!(split_line("a \"b").is_err());
}

#[test]
fn the_command_is_picked_from_the_words() {
    assert_eq!(pick_command(&[]).unwrap().0, "serve");
    assert_eq!(pick_command(&s(&["--cli"])).unwrap().0, "cli");
    assert_eq!(pick_command(&s(&["cli"])).unwrap().0, "cli");
    let (n, rest) = pick_command(&s(&["--no-cli", "--port", "9000"])).unwrap();
    assert_eq!((n.as_str(), rest.len()), ("serve", 3), "options without a command are the server's");
    assert_eq!(pick_command(&s(&["list", "--json"])).unwrap(), ("list".to_string(), s(&["--json"])));
    assert_eq!(pick_command(&s(&["--version"])).unwrap().0, "version");
    assert_eq!(pick_command(&s(&["frobnicate"])).unwrap_err().code, 2);
}

// ------------------------------------------------------------------------------------------------ pure helpers

#[test]
fn model_names_are_matched_the_way_a_person_types_them() {
    let l = names(&s(&["Qwen3-0.6B-Q4_K_M.gguf", "llama-3.2-1b-q8_0.gguf", "llama-3.2-3b-q8_0.gguf", "mlx/some-model"]));
    let ok = |w: &str| super::common::pick_model(&l, w).unwrap();
    assert_eq!(ok("Qwen3-0.6B-Q4_K_M.gguf"), "Qwen3-0.6B-Q4_K_M.gguf");
    assert_eq!(ok("qwen3-0.6b-q4_k_m"), "Qwen3-0.6B-Q4_K_M.gguf", "case and the missing .gguf must not matter");
    assert_eq!(ok("qwen"), "Qwen3-0.6B-Q4_K_M.gguf", "a unique part is enough");
    assert_eq!(ok("1b"), "llama-3.2-1b-q8_0.gguf");
    assert_eq!(ok("mlx/some-model"), "mlx/some-model");
    let amb = super::common::pick_model(&l, "llama").unwrap_err();
    assert_eq!(amb.code, 2);
    assert!(amb.msg.contains("1b") && amb.msg.contains("3b"));
    assert_eq!(super::common::pick_model(&l, "mistral").unwrap_err().code, 4);
}

#[test]
fn the_file_of_a_repository_is_chosen_or_the_choices_are_listed() {
    let c = |id: &str, q: &str| json!({ "id": id, "quant": q, "size": 1_000_000_000u64 });
    assert_eq!(models::choose_file(&[c("a.gguf", "Q8_0")], None).unwrap(), "a.gguf");
    assert_eq!(models::choose_file(&[c("a.gguf", "Q8_0"), c("b.gguf", "Q4_K_M")], None).unwrap(), "b.gguf", "Q4_K_M is the default");
    assert_eq!(models::choose_file(&[c("a.gguf", "Q8_0"), c("b.gguf", "Q4_K_M")], Some("a.gguf")).unwrap(), "a.gguf");
    let e = models::choose_file(&[c("a.gguf", "Q8_0"), c("b.gguf", "Q5_K_M")], None).unwrap_err();
    assert_eq!(e.code, 2);
    assert!(e.msg.contains("a.gguf") && e.msg.contains("b.gguf") && e.msg.contains("--file"));
    assert!(models::choose_file(&[], None).is_err());
    assert!(models::looks_like_hf("Qwen/Qwen3-0.6B-GGUF") && models::looks_like_hf("https://huggingface.co/x/y"));
    assert!(!models::looks_like_hf("qwen3-0.6b-q4_k_m"));
}

#[test]
fn the_catalog_search_needs_every_word() {
    let e = |id: &str, name: &str| json!({ "id": id, "name": name, "desc": "a small model", "provider": "Acme", "size": 1u64, "installed": false, "native": true });
    let all = vec![e("qwen-coder", "Qwen Coder"), e("qwen-chat", "Qwen Chat"), e("llama", "Llama")];
    assert_eq!(models::filter_catalog(&all, "qwen", 20).len(), 2);
    assert_eq!(models::filter_catalog(&all, "QWEN coder", 20).len(), 1);
    assert_eq!(models::filter_catalog(&all, "qwen nothing", 20).len(), 0);
    assert_eq!(models::filter_catalog(&all, "qwen", 1).len(), 1, "the limit applies");
    assert_eq!(models::filter_catalog(&all, "acme", 20).len(), 3, "the provider is searched too");
}

#[test]
fn settings_values_follow_the_type_of_the_setting() {
    use super::admin::{coerce, get_path, set_path};
    assert_eq!(coerce(&json!(2048u64), "4096").unwrap(), json!(4096u64));
    assert!(coerce(&json!(2048u64), "-1").is_err());
    assert!(coerce(&json!(2048u64), "abc").is_err());
    assert_eq!(coerce(&json!(true), "off").unwrap(), json!(false));
    assert!(coerce(&json!(true), "maybe").is_err());
    assert_eq!(coerce(&json!("auto"), "never").unwrap(), json!("never"));
    assert_eq!(coerce(&json!({}), "{\"a.gguf\":\"15\"}").unwrap(), json!({ "a.gguf": "15" }));
    assert!(coerce(&json!({}), "[1]").is_err(), "an object setting does not take a list");
    assert_eq!(coerce(&json!([]), "[1,2]").unwrap(), json!([1, 2]));
    let mut v = json!({ "ctx_size": 1, "llama_opts": { "flash_attn": "auto" } });
    assert_eq!(get_path(&v, "llama_opts.flash_attn"), Some(&json!("auto")));
    assert!(get_path(&v, "llama_opts.nope").is_none());
    assert!(set_path(&mut v, "llama_opts.flash_attn", json!("on")));
    assert_eq!(v["llama_opts"]["flash_attn"], "on");
    assert!(!set_path(&mut v, "nope", json!(1)), "an unknown key is not created");
}

#[test]
fn chat_commands_change_the_parameters_and_the_body_follows() {
    let mut st = ChatState::default();
    assert_eq!(st.command("hello"), ChatCmd::Text);
    assert_eq!(st.command("/bye"), ChatCmd::Bye);
    assert!(matches!(st.command("/set temperature 0.3"), ChatCmd::Said(_)));
    assert!(matches!(st.command("/set max_tokens 50"), ChatCmd::Said(_)));
    assert!(matches!(st.command("/set system be brief"), ChatCmd::Said(_)));
    st.history.push(("user".into(), "hi".into()));
    let b = st.body();
    assert_eq!(b["temperature"], json!(0.3));
    assert_eq!(b["max_tokens"], json!(50));
    assert_eq!(b["messages"][0], json!({ "role": "system", "content": "be brief" }));
    assert_eq!(b["messages"][1], json!({ "role": "user", "content": "hi" }));
    // a bad value changes nothing
    assert!(matches!(st.command("/set temperature 9"), ChatCmd::Said(m) if m.contains("0 to 2")));
    assert_eq!(st.temperature, Some(0.3));
    assert!(matches!(st.command("/clear"), ChatCmd::Said(_)));
    assert!(st.history.is_empty());
    assert!(matches!(st.command("/nope"), ChatCmd::Said(m) if m.contains("unknown")));
}

#[test]
fn the_multipart_body_is_read_back_by_the_server_reader() {
    let body = super::talk::multipart_body("bnd123", "a\"b\r\n.wav", &[1, 2, 3, 255], &[("model", "m"), ("response_format", "text")]);
    let parts = crate::transcribe::parse_multipart(&body, "bnd123").unwrap();
    let get = |n: &str| parts.iter().find(|p| p.name == n).map(|p| p.data.to_vec());
    assert_eq!(get("file"), Some(vec![1, 2, 3, 255]));
    assert_eq!(get("model"), Some(b"m".to_vec()));
    assert_eq!(get("response_format"), Some(b"text".to_vec()));
    assert!(crate::transcribe::boundary("multipart/form-data; boundary=bnd123").is_some());
}

#[test]
fn the_event_stream_gives_text_usage_and_errors() {
    use super::client::parse_sse_line;
    let (mut usage, mut done) = (None, false);
    let t = parse_sse_line("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}", &mut usage, &mut done).unwrap();
    assert_eq!(t.as_deref(), Some("hi"));
    let t = parse_sse_line("data: {\"choices\":[{\"text\":\"raw\"}]}", &mut usage, &mut done).unwrap();
    assert_eq!(t.as_deref(), Some("raw"));
    parse_sse_line("data: {\"choices\":[],\"usage\":{\"total_tokens\":9}}", &mut usage, &mut done).unwrap();
    assert_eq!(usage.unwrap()["total_tokens"], 9);
    assert!(parse_sse_line(": keep-alive", &mut None, &mut done).unwrap().is_none());
    assert!(!done);
    parse_sse_line("data: [DONE]", &mut None, &mut done).unwrap();
    assert!(done);
    let e = parse_sse_line("data: {\"error\":{\"message\":\"boom\"}}", &mut None, &mut false).unwrap_err();
    assert_eq!((e.code, e.msg.as_str()), (1, "boom"));
}

#[test]
fn errors_print_as_json_with_their_exit_code() {
    let e = CliError::not_found("no model");
    assert_eq!(e.to_json(), json!({ "error": "no model", "code": 4 }));
    assert_eq!([CliError::fail("x").code, CliError::usage("x").code, CliError::no_instance("x").code, CliError::not_found("x").code], [1, 2, 3, 4]);
}

// ------------------------------------------------------------------------------------------------ exit codes without an instance

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-cli-test-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn paths_in(dir: &std::path::Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

#[tokio::test]
async fn commands_have_meaningful_exit_codes_without_an_instance() {
    let dir = temp_dir("noinst");
    let port = free_port().to_string();
    let run = |argv: Vec<String>| {
        let paths = paths_in(&dir);
        async move {
            let mut ctx = Ctx::new(paths);
            let first = argv[0].clone();
            dispatch(&mut ctx, &first, &argv[1..]).await
        }
    };
    // an unknown command and a bad option are usage errors
    assert_eq!(run(s(&["frobnicate"])).await.unwrap_err().code, 2);
    assert_eq!(run(s(&["list", "--nope"])).await.unwrap_err().code, 2);
    // a missing argument is a usage error too, and it is found before any instance is looked for
    assert_eq!(run(s(&["pull", "--port", &port])).await.unwrap_err().code, 2);
    // the commands about the state of an instance say "no instance" (3) instead of starting one
    assert_eq!(run(s(&["ps", "--port", &port])).await.unwrap_err().code, 3);
    assert_eq!(run(s(&["stop", "--port", &port])).await.unwrap_err().code, 3);
    // help, version and doctor need no instance
    assert!(run(s(&["help"])).await.is_ok());
    assert!(run(s(&["help", "pull"])).await.is_ok());
    assert_eq!(run(s(&["help", "frobnicate"])).await.unwrap_err().code, 2);
    assert!(run(s(&["version", "--json"])).await.is_ok());
    assert!(run(s(&["doctor", "--json", "--port", &port])).await.is_ok());
    // `--help` of any command is answered without running it
    assert!(run(s(&["ps", "--help"])).await.is_ok());
    // the commands that only exist inside the prompt refuse to run outside it
    assert_eq!(run(s(&["exit"])).await.unwrap_err().code, 2);
    let _ = std::fs::remove_dir_all(dir);
}

// ------------------------------------------------------------------------------------------------ a real server, a fake engine

struct Fake {
    asked: Mutex<Vec<ChatRequest>>,
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.asked.lock().unwrap().push(req);
        let c = |t: &str, f: Option<&str>| json!({ "choices": [{ "index": 0, "delta": { "content": t }, "finish_reason": f }] });
        let mut last = c("", Some("stop"));
        last["usage"] = json!({ "prompt_tokens": 7, "completion_tokens": 2, "total_tokens": 9 });
        let chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> =
            vec![Ok(Bytes::from(format!("data: {}\n\n", c(" hello", None)))), Ok(Bytes::from(format!("data: {}\n\n", c(" world", None)))), Ok(Bytes::from(format!("data: {last}\n\n"))), Ok(Bytes::from_static(b"data: [DONE]\n\n"))];
        Ok(Box::pin(stream::iter(chunks)))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    fake: Arc<Fake>,
}

async fn rig(web: bool) -> Rig {
    let dir = temp_dir("http");
    let paths = paths_in(&dir);
    std::fs::create_dir_all(&paths.models).unwrap();
    let mut gguf = b"GGUF".to_vec();
    gguf.extend_from_slice(&[0u8; 60]);
    std::fs::write(paths.models.join("tiny-test-q4.gguf"), &gguf).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake { asked: Mutex::new(vec![]) });
    let engine: Arc<dyn Engine> = fake.clone();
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
    let app = if web { router(state) } else { router_with(state, false) };
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Rig { port, dir, fake }
}

fn out_of(buf: &Arc<Mutex<String>>) -> String {
    buf.lock().unwrap().clone()
}

async fn cmd(r: &Rig, argv: &[&str]) -> (Result<(), CliError>, String) {
    cmd_with(r, argv, &[]).await
}

async fn cmd_with(r: &Rig, argv: &[&str], input: &[&str]) -> (Result<(), CliError>, String) {
    let (mut ctx, buf) = Ctx::for_test(paths_in(&r.dir), r.port, "t");
    ctx.set_lines(LineReader::from_lines(input));
    let words = s(argv);
    let res = dispatch(&mut ctx, &words[0], &words[1..]).await;
    (res, out_of(&buf))
}

#[tokio::test]
async fn list_shows_the_models_and_json_has_the_documented_shape() {
    let r = rig(true).await;
    let (res, out) = cmd(&r, &["list"]).await;
    res.unwrap();
    assert!(out.contains("tiny-test-q4.gguf") && out.contains("NAME") && out.contains("SIZE"), "{out}");
    let (res, out) = cmd(&r, &["list", "--json"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["models"][0]["name"], "tiny-test-q4.gguf");
    assert!(v["dir"].is_string() && v["selected"].is_string() && v["models"][0]["size"].is_u64());
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn run_selects_the_model_streams_the_answer_and_json_has_the_text() {
    let r = rig(true).await;
    let (res, out) = cmd(&r, &["run", "tiny-test", "say", "hello"]).await;
    res.unwrap();
    assert_eq!(out, " hello world\n", "the streamed text, then a newline");
    {
        let asked = r.fake.asked.lock().unwrap();
        assert_eq!(asked.len(), 1);
        assert_eq!((asked[0].messages.len(), asked[0].messages[0].content.as_str()), (1, "say hello"));
    }
    let (res, out) = cmd(&r, &["run", "tiny-test-q4.gguf", "hi", "--json", "--system", "be brief", "--temperature", "0.2", "--max-tokens", "9"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["text"], " hello world");
    assert_eq!(v["model"], "tiny-test-q4.gguf");
    assert_eq!(v["usage"]["total_tokens"], 9);
    {
        let asked = r.fake.asked.lock().unwrap();
        let q = &asked[1];
        assert_eq!((q.messages[0].role.as_str(), q.messages[0].content.as_str()), ("system", "be brief"));
        assert_eq!((q.temperature, q.max_tokens), (Some(0.2), Some(9)));
    }
    // the model stays selected, as on the web screen
    let (_, out) = cmd(&r, &["config", "get", "model"]).await;
    assert_eq!(out.trim(), "tiny-test-q4.gguf");
    // an unknown model is "not found" (4) and nothing is asked
    let n = r.fake.asked.lock().unwrap().len();
    assert_eq!(cmd(&r, &["run", "nonexistent-model", "hi"]).await.0.unwrap_err().code, 4);
    assert_eq!(r.fake.asked.lock().unwrap().len(), n);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn chat_keeps_the_conversation_and_leaves_with_bye() {
    let r = rig(true).await;
    let (res, out) = cmd_with(&r, &["chat", "tiny-test"], &["first", "/set temperature 0.1", "second", "/clear", "third", "/bye", "never read"]).await;
    res.unwrap();
    assert!(out.contains("temperature = 0.1") && out.contains("Conversation cleared."), "{out}");
    let asked = r.fake.asked.lock().unwrap();
    assert_eq!(asked.len(), 3, "/bye ends the chat before the last line");
    // the second question carries the first answer; after /clear the third starts again
    let texts: Vec<Vec<String>> = asked.iter().map(|q| q.messages.iter().map(|m| m.content.clone()).collect()).collect();
    assert_eq!(texts[1], vec!["first", " hello world", "second"]);
    assert_eq!(texts[2], vec!["third"]);
    assert_eq!(asked[1].temperature, Some(0.1));
    drop(asked);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn ps_and_stop_report_the_instance() {
    let r = rig(true).await;
    let (res, out) = cmd(&r, &["ps", "--json"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!((v["engine"].as_str(), v["state"].as_str()), (Some("native"), Some("ready")));
    assert!(v["ram_total_mb"].as_u64().unwrap() > 0 && v["port"] == r.port && v.get("idle_left_seconds").is_some());
    let (res, out) = cmd(&r, &["ps"]).await;
    res.unwrap();
    assert!(out.contains("ENGINE") && out.contains("STATE") && out.contains("IDLE"), "{out}");
    let (res, out) = cmd(&r, &["stop"]).await;
    res.unwrap();
    assert!(out.contains("unloaded"));
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn config_set_is_validated_like_the_web_screen() {
    let r = rig(true).await;
    let (res, out) = cmd(&r, &["config", "set", "ctx_size", "4096"]).await;
    res.unwrap();
    assert_eq!(out.trim(), "ctx_size = 4096");
    assert_eq!(cmd(&r, &["config", "get", "ctx_size"]).await.1.trim(), "4096");
    // the server clamps what it does not accept: the CLI says what was really saved
    let (res, out) = cmd(&r, &["config", "set", "ctx_size", "10", "--json"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!((v["value"].as_u64(), v["adjusted"].as_bool()), (Some(256), Some(true)));
    // an unknown key and a value of the wrong type are usage errors, and nothing is saved
    let e = cmd(&r, &["config", "set", "nope", "1"]).await.0.unwrap_err();
    assert_eq!(e.code, 2);
    assert!(e.msg.contains("ctx_size"), "the error lists the real keys: {}", e.msg);
    assert_eq!(cmd(&r, &["config", "set", "ctx_size", "many"]).await.0.unwrap_err().code, 2);
    assert_eq!(cmd(&r, &["config", "set", "engine_kind", "banana"]).await.0.unwrap_err().code, 2);
    assert_eq!(cmd(&r, &["config", "get", "engine_kind"]).await.1.trim(), "native");
    let (_, all) = cmd(&r, &["config", "get", "--json"]).await;
    assert_eq!(serde_json::from_str::<Value>(all.trim()).unwrap()["engine_kind"], "native");
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn the_api_key_is_printed_only_when_asked() {
    let r = rig(true).await;
    let secret = "testkey-0123456789abcdef0123456789abcdef";
    let (res, out) = cmd(&r, &["key"]).await;
    res.unwrap();
    assert!(!out.contains(secret) && !out.contains("testkey"), "the key leaked without --show: {out}");
    assert!(out.contains(&secret.len().to_string()));
    let (_, out) = cmd(&r, &["key", "--json"]).await;
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert!(v.get("key").is_none() && v["length"] == secret.len());
    assert!(!out.contains(secret));
    let (_, out) = cmd(&r, &["key", "--show"]).await;
    assert_eq!(out.trim(), secret);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn rm_asks_first_and_deletes_with_yes() {
    let r = rig(true).await;
    let file = r.dir.join("models").join("tiny-test-q4.gguf");
    // without a terminal and without --yes it refuses instead of deleting or hanging
    let mut ctx = Ctx::for_test(paths_in(&r.dir), r.port, "t").0;
    ctx.out = super::ctx::Out::Stdout; // as a script would run it
    ctx.tty = false;
    let e = dispatch(&mut ctx, "rm", &s(&["tiny-test"])).await.unwrap_err();
    assert_eq!(e.code, 2);
    assert!(file.is_file());
    // answering "n" keeps it, "y" deletes it
    let (res, _) = cmd_with(&r, &["rm", "tiny-test"], &["n"]).await;
    assert!(res.is_err() && file.is_file());
    let (res, out) = cmd_with(&r, &["rm", "tiny-test"], &["y"]).await;
    res.unwrap();
    assert!(out.contains("Deleted: tiny-test-q4.gguf") && !file.exists(), "{out}");
    assert_eq!(cmd(&r, &["rm", "tiny-test", "--yes"]).await.0.unwrap_err().code, 4);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn search_pull_and_transcribe_fail_cleanly_without_network() {
    let r = rig(true).await;
    let (res, out) = cmd(&r, &["search", "qwen", "--json", "--catalog", "--limit", "3"]).await;
    res.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["query"], "qwen");
    let n = v["results"].as_array().unwrap().len();
    assert!((1..=3).contains(&n), "the catalog has Qwen models: {n}");
    assert!(v["results"][0]["id"].is_string() && v["results"][0]["installed"].is_boolean());
    assert_eq!(cmd(&r, &["search", "zzzz-no-such-model-zzzz", "--catalog"]).await.0.is_ok(), true);
    // neither a catalog id nor an address: not found, and nothing is downloaded
    assert_eq!(cmd(&r, &["pull", "no-such-id"]).await.0.unwrap_err().code, 4);
    // transcribe: the checks that need no model
    let dir = r.dir.join("x.wav");
    assert_eq!(cmd(&r, &["transcribe", dir.to_str().unwrap()]).await.0.unwrap_err().code, 4);
    std::fs::write(&dir, b"RIFF").unwrap();
    assert_eq!(cmd(&r, &["transcribe", dir.to_str().unwrap(), "--format", "docx"]).await.0.unwrap_err().code, 2);
    assert_eq!(cmd(&r, &["transcribe", dir.to_str().unwrap(), "--language", "english"]).await.0.unwrap_err().code, 2);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn the_reference_route_serves_the_registry_behind_the_token() {
    let r = rig(true).await;
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/api/cli/commands", r.port);
    assert_eq!(http.get(&url).send().await.unwrap().status(), 401, "no token, no reference");
    let v: Value = http.get(&url).header("X-Buriti-Token", "t").send().await.unwrap().json().await.unwrap();
    assert_eq!(v["commands"].as_array().unwrap().len(), registry::COMMANDS.len());
    let pull = v["commands"].as_array().unwrap().iter().find(|c| c["name"] == "pull").unwrap();
    assert!(pull["flags"][0]["name"] == "--file" && pull["examples"].as_array().unwrap().len() >= 2);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn without_the_web_only_the_api_answers() {
    let (web, api) = (rig(true).await, rig(false).await);
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    for (rig, page) in [(&web, 200u16), (&api, 404)] {
        let base = format!("http://127.0.0.1:{}", rig.port);
        assert_eq!(http.get(format!("{base}/")).send().await.unwrap().status(), page, "the web screen");
        assert_eq!(http.get(format!("{base}/lang/en.js")).send().await.unwrap().status(), page);
        assert_eq!(http.get(format!("{base}/api/engine/status")).header("X-Buriti-Token", "t").send().await.unwrap().status(), 200, "the API always answers");
        let v1 = http.get(format!("{base}/v1/models")).header("Authorization", "Bearer testkey-0123456789abcdef0123456789abcdef").send().await.unwrap().status();
        assert_eq!(v1, 200, "/v1 always answers");
    }
    let _ = std::fs::remove_dir_all(&web.dir);
    let _ = std::fs::remove_dir_all(&api.dir);
}

#[tokio::test]
async fn the_session_file_lets_another_process_find_the_instance() {
    use super::client::{session_path, write_session_in, Client};
    let dir = temp_dir("session");
    let r = rig(true).await;
    assert!(Client::discover_in(&dir, vec![r.port]).await.is_none(), "no session file, no instance");
    write_session_in(&dir, r.port, "wrong").unwrap();
    assert!(Client::discover_in(&dir, vec![r.port]).await.is_none(), "a token the instance refuses is not an instance");
    write_session_in(&dir, r.port, "t").unwrap();
    let f = session_path(&dir, r.port);
    assert!(f.is_file());
    assert!(std::fs::read_to_string(&f).unwrap().contains("\"token\":\"t\""));
    let c = Client::discover_in(&dir, vec![free_port(), r.port]).await.expect("found");
    assert_eq!(c.port, r.port);
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[test]
fn the_model_in_use_is_found_by_its_file_name() {
    use super::common::current_by_name;
    for (path, wanted) in [("D:\\m\\Tiny-Q4.gguf", "tiny-q4.gguf"), ("/srv/m/Tiny-Q4.gguf", "Tiny-Q4"), ("/m/a.gguf", " a.gguf ")] {
        assert_eq!(current_by_name(path, wanted).as_deref(), Some(path), "{wanted}");
    }
    for (path, wanted) in [("", ""), ("", "x"), ("/m/a.gguf", ""), ("/m/a.gguf", "b"), ("/m/a.gguf", "m"), ("/m/aa.gguf", "a")] {
        assert_eq!(current_by_name(path, wanted), None, "{path} {wanted}");
    }
}
