//! D143. Every private thing is PLANTED in a text and must be gone from the result; the link builder is checked by decoding it; the
//! field ids and option labels are compared with `.github/ISSUE_TEMPLATE/problem.yml`. Strings that look like paths or e-mails are built
//! from pieces so that the public-export leak scan does not take the test data for a real leak.

use super::*;

const TOKEN: &str = "3f9a1c0be47d52a8c6e1b0d9f4a37c25e8b1d6409a7f3c52";
fn api_key() -> String {
    format!("buriti-{}", "ab12".repeat(16))
}
fn win(user: &str, rest: &str) -> String {
    format!("{}:{b}Users{b}{user}{b}{rest}", "C", b = "\\")
}
fn nix(root: &str, user: &str, rest: &str) -> String {
    format!("/{root}/{user}/{rest}")
}
fn mail() -> String {
    format!("{}@{}", "jane.doe", "example.com")
}

fn private() -> Private {
    Private {
        secrets: vec![TOKEN.to_string(), api_key()],
        dirs: vec![win("Jane Doe", "").trim_end_matches('\\').to_string(), "D:\\app-data-home".to_string()],
        names: vec!["janedoe".into(), "JANES-PC".into()],
    }
}

fn gone(input: &str, forbidden: &[&str]) {
    let out = redact(input, &private());
    for f in forbidden {
        assert!(!out.contains(f), "`{f}` survived in `{out}` (input `{input}`)");
    }
    // cleaning twice changes nothing
    assert_eq!(redact(&out, &private()), out, "not idempotent for `{input}`");
}

#[test]
fn the_session_token_and_the_api_key_are_removed() {
    gone(&format!("GET /api/x X-Buriti-Token: {TOKEN}"), &[TOKEN]);
    gone(&format!("open http://127.0.0.1:8421/#token={TOKEN}"), &[TOKEN]);
    gone(&format!("Authorization: Bearer {}", api_key()), &[&api_key(), &"ab12".repeat(16)]);
    gone(&format!("the key {} is wrong", api_key()), &["ab12ab12"]);
    // a token that was NOT given to the redactor is still caught by its shape (long opaque string)
    gone("token leaked 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 end", &["9f86d081884c7d65"]);
    gone("id 123e4567-e89b-12d3-a456-426614174000 here", &["123e4567"]);
}

#[test]
fn paths_of_every_system_are_removed() {
    gone(&format!("failed to read {}", win("Jane Doe", "AppData\\Local\\buriti\\settings.json")), &["Jane", "AppData", "settings"]);
    gone(&format!("failed to read {}", win("jane", "Documents\\my-private-notes.txt")), &["jane", "Documents", "private", "notes"]);
    gone("at D:/projects/secret-client/src/lib.rs", &["secret-client", "D:/"]);
    gone(&format!("open {}", nix("home", "jane", ".cache/buriti/x")), &["jane", ".cache"]);
    gone(&format!("open {}", nix("Users", "jane", "Library/Application Support/x.db")), &["jane", "Library"]);
    gone(&format!("open {}", nix("root", "a", "b")), &["/root/a"]);
    gone("open ~/Documents/taxes-2025.pdf now", &["taxes", "Documents"]);
    gone(&format!("share {}", format!("{b}{b}fileserver{b}finance{b}q3.xlsx", b = "\\")), &["fileserver", "finance", "q3"]);
    gone("file:///some/where/private.txt", &["private.txt", "where"]);
    // the data folder given to the redactor
    gone("cannot open D:\\app-data-home\\history\\a.bin", &["app-data-home", "history"]);
    // the home folder written with the other separator
    gone(&format!("{}", win("Jane Doe", "x").replace('\\', "/")), &["Jane", "Doe"]);
}

#[test]
fn useful_facts_about_files_stay_where_they_help() {
    let o = redact(&format!("panicked at {}:120:9", win("jane", "buriti\\src\\server.rs")), &private());
    assert_eq!(o, "panicked at <path>/server.rs:120:9");
    let o = redact(&format!("model {}", nix("mnt", "d", "models/qwen2.5-1.5b-q4_k_m.gguf")), &private());
    assert!(o.contains("<path>/qwen2.5-1.5b-q4_k_m.gguf"), "{o}");
    // a relative source path, a version, an error code and a public domain are not private
    let o = redact("src/server.rs:100 v0.3.0 err_sha https://huggingface.co/x/y/resolve/main/m.gguf", &private());
    assert_eq!(o, "src/server.rs:100 v0.3.0 err_sha https://huggingface.co/x/y/resolve/main/m.gguf");
    // API routes are not paths of the machine
    assert_eq!(redact("GET /api/chats failed", &private()), "GET /api/chats failed");
}

#[test]
fn emails_names_hosts_and_addresses_are_removed() {
    gone(&format!("contact {} please", mail()), &["jane.doe", "example.com"]);
    gone(&format!("{}: invalid", mail()), &["jane.doe"]);
    gone("user JaneDoe logged in", &["JaneDoe"]);
    gone("machine janes-pc refused", &["janes-pc", "JANES-PC"]);
    gone("connect to 192.168.1.77:8080 failed", &["192.168"]);
    gone("peer 10.0.0.5 and 127.0.0.1", &["10.0.0.5", "127.0.0.1"]);
    gone("peer fe80::1ff:fe23:4567:890a lost", &["fe80"]);
    gone("peer 2001:db8:85a3:0:0:8a2e:370:7334 lost", &["2001:db8"]);
    gone("url http://fileserver.local:9000/x", &["fileserver"]);
    gone("url https://user:hunter2{40}host.example.org/a", &["hunter2", "user:"]);
    // times and versions are not addresses
    assert_eq!(redact("at 12:34:56 version 1.2.3", &private()), "at 12:34:56 version 1.2.3");
}

#[test]
fn url_queries_and_fragments_are_cut() {
    let o = redact("GET http://127.0.0.1:8421/api/search?q=my+secret+query&k=3#frag failed", &private());
    assert!(!o.contains("secret") && !o.contains("frag") && !o.contains("127.0.0.1"), "{o}");
    assert!(o.contains("/api/search?<query>"), "{o}");
    let o = redact("password=hunter2 and token=abc123 and api_key=zz", &private());
    assert!(!o.contains("hunter2") && !o.contains("abc123"), "{o}");
}

#[test]
fn quoted_text_of_messages_is_replaced() {
    // the browser quotes the text it failed to parse: that can be a chat message
    let m = r#"Unexpected token 'h', "hello this is my private chat" is not valid JSON"#;
    let o = scrub_quotes(m);
    assert!(!o.contains("private chat") && !o.contains("hello"), "{o}");
    assert_eq!(scrub_quotes("Cannot read properties of undefined (reading 'foo')"), "Cannot read properties of undefined (reading 'foo')");
    assert_eq!(scrub_quotes("it doesn't work, can't open"), "it doesn't work, can't open");
    assert!(scrub_quotes("bad `some long text with spaces`").contains("<text>"));
}

fn ev(kind: &str, code: &str, msg: &str, stack: &str) -> Event {
    Event { kind: kind.into(), code: code.into(), msg: msg.into(), stack: stack.into(), ..Event::default() }
}

fn sys() -> Sys {
    Sys::from_parts("windows", 8, "native", "auto", &win("Jane Doe", "models\\Qwen2.5 1.5B.gguf"), &private())
}

#[test]
fn a_prepared_report_has_no_private_data_and_no_content() {
    let stack = format!(
        "TypeError: x is undefined\n    at render ({}:10:5)\n    at http://127.0.0.1:8421/:99:1\n    at {}:3:3",
        win("Jane Doe", "web\\index.html"),
        nix("home", "janedoe", "app.js")
    );
    let mut main = ev("error", "", &format!("Unexpected token 'h', \"my chat text {TOKEN}\" in {}", mail()), &stack);
    main.path = format!("/api/chats/0123456789abcdef0123?q=private+search+words&token={TOKEN}");
    main.method = "GET".into();
    let events = vec![ev("http", "err_sha", "SHA mismatch for model", ""), main];
    let r = prepare(&events, &sys(), &private());
    let all = format!("{}\n{}\n{}\n{}\n{}", r.title, r.blocks.system, r.blocks.error, r.blocks.stack, r.blocks.events);
    for bad in [TOKEN, "Jane", "janedoe", "my chat text", "private+search", "search+words", "0123456789abcdef0123", "jane.doe", "example.com", "127.0.0.1", "C:\\"] {
        assert!(!all.contains(bad), "`{bad}` in the report:\n{all}");
    }
    assert!(r.blocks.system.contains("System: Windows") && r.blocks.system.contains("RAM: 8 GB") && r.blocks.system.contains("Engine: Buriti's own engine"));
    assert!(r.blocks.system.contains("Model: <path>/Qwen2.5 1.5B.gguf") || r.blocks.system.contains("Model: Qwen2.5 1.5B.gguf"), "{}", r.blocks.system);
    assert!(r.blocks.error.contains("/api/chats/:id"), "{}", r.blocks.error);
    assert!(r.title.starts_with(&format!("[Buriti {}] Problem: ", env!("CARGO_PKG_VERSION"))) && r.title.contains(&r.fingerprint), "{}", r.title);
    assert!(r.search_url.ends_with(&format!("q={}", r.fingerprint)));
    assert_eq!(r.blocks.events.lines().count(), 2);
}

#[test]
fn the_model_is_a_file_name_never_a_path() {
    let s = Sys::from_parts("linux", 16, "llama", "gpu", &nix("home", "jane", "models/m.gguf"), &private());
    assert_eq!(s.model, "m.gguf");
    assert_eq!((s.system.as_str(), s.engine.as_str(), s.processor.as_str()), ("Linux", "llama.cpp", "GPU"));
    let s = Sys::from_parts("freebsd", 4, "?", "?", "", &private());
    assert_eq!((s.system.as_str(), s.engine.as_str(), s.processor.as_str()), ("Other", "Do not know", "Do not know"));
}

#[test]
fn only_the_last_twenty_events_are_kept() {
    let events: Vec<Event> = (0..50).map(|i| ev("http", "err_x", &format!("m{i}"), "")).collect();
    let r = prepare(&events, &sys(), &private());
    assert_eq!(r.blocks.events.lines().count(), 20);
    assert!(r.blocks.events.contains("m49") && !r.blocks.events.contains("m29:") && r.blocks.events.contains("m30"));
}

#[test]
fn the_fingerprint_is_stable_across_lines_machines_and_versions() {
    let a = ev("error", "", "boom 123", "Error: boom\n    at render (http://127.0.0.1:8421/:10:5)\n    at x (http://127.0.0.1:8421/:1:1)");
    let b = ev("error", "", "boom 987", "Error: boom\n    at render (http://127.0.0.1:9999/:210:7)\n    at y (http://127.0.0.1:9999/:5:5)");
    assert_eq!(fingerprint(&a), fingerprint(&b));
    let c = ev("error", "", "boom 123", "Error: boom\n    at other (http://127.0.0.1:8421/:10:5)");
    assert_ne!(fingerprint(&a), fingerprint(&c), "another top frame");
    let d = ev("error", "", "different 123", "Error: boom\n    at render (http://127.0.0.1:8421/:10:5)");
    assert_ne!(fingerprint(&a), fingerprint(&d), "another message");
    let e1 = ev("http", "err_sha", "one", "");
    let e2 = ev("http", "err_sha", "two", "");
    assert_eq!(fingerprint(&e1), fingerprint(&e2), "the code decides when there is one");
    assert_eq!(fingerprint(&a).len(), 8);
}

// ---- the link

fn fields_for(log: &str) -> Vec<(&'static str, String)> {
    vec![
        ("what", "Ao baixar o modelo apareceu um erro ação ✓ 日本語 & more = ? # %".into()),
        ("system", "Windows".into()),
        ("ram", "8 GB".into()),
        ("version", "0.3.0".into()),
        ("engine", "llama.cpp".into()),
        ("processor", "Automatic".into()),
        ("model", "m.gguf".into()),
        ("log", log.into()),
    ]
}

/// Reads the query of a produced link back: `(id, decoded value)`.
fn parse_link(url: &str) -> Vec<(String, String)> {
    let q = url.split_once('?').unwrap().1;
    q.split('&').map(|kv| {
        let (k, v) = kv.split_once('=').unwrap();
        (k.to_string(), pct_decode(v))
    })
    .collect()
}

#[test]
fn percent_encoding_round_trips_unicode_and_reserved_characters() {
    for s in ["plain", "a b&c=d?e#f%g+h", "ação ✓ 日本語 😀", "line1\nline2\r\n", "~-._ok", ""] {
        let e = pct_encode(s);
        assert!(e.bytes().all(|b| b.is_ascii_alphanumeric() || b"-._~%".contains(&b)), "{e}");
        assert_eq!(pct_decode(&e), s);
    }
    assert_eq!(pct_encode("é"), "%C3%A9");
    assert_eq!(pct_encode("a b\n"), "a%20b%0A");
    assert_eq!(pct_encode("+"), "%2B");
}

#[test]
fn a_short_report_becomes_a_link_that_decodes_to_the_same_text() {
    let f = fields_for("Code: err_sha\nMessage: SHA-256 does not match");
    let l = build_link("Problem: err_sha (1a2b3c4d)", &f, URL_LIMIT);
    assert!(!l.clipboard);
    assert!(l.url.starts_with("https://github.com/brunoPetrim/buriti-public/issues/new?template=problem.yml&title="));
    let q = parse_link(&l.url);
    assert_eq!(q[0], ("template".into(), "problem.yml".into()));
    assert_eq!(q[1], ("title".into(), "Problem: err_sha (1a2b3c4d)".into()));
    for (id, v) in &f {
        let got = q.iter().find(|(k, _)| k == id).unwrap_or_else(|| panic!("{id} missing"));
        assert_eq!(&got.1, v, "{id}");
    }
    assert!(l.text.contains("### What happened?") && l.text.contains("SHA-256 does not match"));
}

#[test]
fn a_huge_stack_is_shortened_to_fit_and_the_clipboard_gets_everything() {
    let big: String = (0..2000).map(|i| format!("    at frame{i} (<path>/x.rs:{i}:1)\n")).collect();
    let f = fields_for(&format!("Code: err_x\n{big}"));
    let l = build_link("Problem: err_x (aabbccdd)", &f, URL_LIMIT);
    assert!(l.clipboard);
    assert!(l.url.len() <= URL_LIMIT, "{}", l.url.len());
    assert!(l.text.contains("frame1999"), "the clipboard text is complete");
    let q = parse_link(&l.url);
    let log = &q.iter().find(|(k, _)| k == "log").unwrap().1;
    assert!(log.starts_with("Code: err_x") && log.ends_with("[...]") && !log.contains("frame1999"), "{}", &log[log.len().saturating_sub(80)..]);
    // the short fields survive
    assert!(q.iter().any(|(k, v)| k == "ram" && v == "8 GB"));
    // a multi-byte character is never cut in half
    let uni: String = "日本語".repeat(5000);
    let l = build_link("Problem: u", &fields_for(&uni), URL_LIMIT);
    assert!(l.url.len() <= URL_LIMIT);
    let log = &parse_link(&l.url).into_iter().find(|(k, _)| k == "log").unwrap().1.clone();
    assert!(!log.contains('\u{FFFD}'));
}

#[test]
fn a_description_too_big_even_after_the_log_falls_back_to_a_paste_note() {
    let mut f = fields_for("x");
    f[0].1 = "é".repeat(20000);
    let l = build_link("Problem: z", &f, URL_LIMIT);
    assert!(l.clipboard && l.url.len() <= URL_LIMIT, "{}", l.url.len());
    assert!(l.text.contains(&"é".repeat(100)));
    // and with a limit so small that only the paste note and the short fields can go
    let mut f = fields_for("log");
    f[0].1 = "é".repeat(200);
    let l = build_link("Problem: z", &f, 700);
    assert!(l.clipboard && l.url.len() <= 700, "{}", l.url.len());
    assert!(pct_decode(&l.url).contains("Paste it here"));
}

// ---- the template

fn yml() -> String {
    std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/.github/ISSUE_TEMPLATE/problem.yml")).expect("problem.yml")
}

/// `id:` values of the body elements, as text (no YAML parser).
fn yml_ids(y: &str) -> Vec<String> {
    y.lines().filter_map(|l| l.trim().strip_prefix("id:")).map(|v| v.trim().to_string()).collect()
}

/// The `- option` lines under the dropdown with this id.
fn yml_options(y: &str, id: &str) -> Vec<String> {
    let mut out = vec![];
    let mut on = false;
    let mut in_opts = false;
    for l in y.lines() {
        let t = l.trim();
        if let Some(v) = t.strip_prefix("id:") {
            on = v.trim() == id;
            in_opts = false;
        }
        if on && t == "options:" {
            in_opts = true;
            continue;
        }
        if on && in_opts {
            match t.strip_prefix("- ") {
                Some(o) => out.push(o.to_string()),
                None => in_opts = false,
            }
        }
    }
    out
}

#[test]
fn the_field_ids_of_the_code_are_the_ids_of_problem_yml() {
    let y = yml();
    let mut file_ids = yml_ids(&y);
    file_ids.retain(|i| i != "checked"); // the "Before you send" checkboxes cannot be prefilled
    let mut code_ids: Vec<String> = FIELD_IDS.iter().map(|s| s.to_string()).collect();
    file_ids.sort();
    code_ids.sort();
    assert_eq!(code_ids, file_ids, "problem.yml and report.rs disagree: change both");
    assert!(y.contains(&format!("name: Problem report")) && y.contains("title: \"Problem: \""));
    // the labels used by the text version
    for (id, label) in form_labels() {
        assert!(y.contains(&format!("label: {label}")), "label of {id}");
    }
    assert_eq!(TEMPLATE, "problem.yml");
}

#[test]
fn the_values_of_the_dropdowns_are_options_of_the_form() {
    let y = yml();
    let p = private();
    let cases = [("windows", "native", "auto"), ("linux", "llama", "cpu"), ("macos", "native", "gpu"), ("plan9", "?", "?")];
    for (os, eng, proc_) in cases {
        let s = Sys::from_parts(os, 8, eng, proc_, "m.gguf", &p);
        assert!(yml_options(&y, "system").contains(&s.system), "system {}", s.system);
        assert!(yml_options(&y, "engine").contains(&s.engine), "engine {}", s.engine);
        assert!(yml_options(&y, "processor").contains(&s.processor), "processor {}", s.processor);
    }
    assert_eq!(yml_options(&y, "engine").len(), 3);
}

// ---- the request of the dialog

#[test]
fn the_dialog_text_is_cleaned_again_and_blocks_can_be_left_out() {
    let r = LinkRequest {
        title: format!("Problem: x {TOKEN}"),
        what: format!("I pasted {} by mistake, my mail is {}", api_key(), mail()),
        system: sys().block(),
        error: "Code: err_x".into(),
        stack: format!("at {}:1:1", win("Jane Doe", "a.js")),
        events: "-1s http".into(),
        include_system: true,
        include_stack: false,
        include_events: true,
    };
    let l = link_from_request(&r, &private());
    let d = pct_decode(&l.url);
    for bad in [TOKEN, "ab12ab12", "jane.doe", "Jane"] {
        assert!(!d.contains(bad) && !l.text.contains(bad), "{bad}");
    }
    let q = parse_link(&l.url);
    assert!(q.iter().any(|(k, v)| k == "system" && v == "Windows"));
    let log = &q.iter().find(|(k, _)| k == "log").unwrap().1;
    assert!(log.contains("Recent events:") && !log.contains("Stack:"));
    // without the system block the machine fields are not in the link
    let l = link_from_request(&LinkRequest { include_system: false, ..r }, &private());
    assert!(!parse_link(&l.url).iter().any(|(k, _)| k == "ram" || k == "model" || k == "version"));
}

#[test]
fn an_empty_description_gets_a_placeholder() {
    let l = link_from_request(&LinkRequest { error: "Code: e".into(), ..LinkRequest::default() }, &private());
    assert!(parse_link(&l.url).iter().any(|(k, v)| k == "what" && !v.is_empty()));
}

// ---- crash records

fn tmp(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-report-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    d
}

#[test]
fn a_crash_record_is_redacted_small_and_the_folder_is_capped() {
    let dir = tmp("crash");
    let p = private();
    let rec = crash_record(
        &format!("called unwrap on Err: \"my chat text\" at {} for {}", win("Jane Doe", "m.gguf"), mail()),
        &format!("{}:10:5", win("Jane Doe", "buriti\\src\\x.rs")),
        "tokio-runtime-worker",
        1_700_000_000,
        &p,
    );
    let s = rec.to_string();
    for bad in ["my chat text", "Jane", "jane.doe"] {
        assert!(!s.contains(bad), "{bad} in {s}");
    }
    assert!(s.contains("<path>/x.rs:10:5"));
    for i in 0..9 {
        let mut r = rec.clone();
        r["time"] = json!(1_700_000_000u64 + i);
        write_crash(&dir, &r).unwrap();
    }
    let files = crash_files(&dir);
    assert_eq!(files.len(), CRASH_KEEP, "oldest files are deleted");
    assert!(files.last().unwrap().to_string_lossy().contains("1700000008"));
    assert!(files.iter().all(|f| std::fs::metadata(f).unwrap().len() as usize <= CRASH_FILE_MAX));
    // two in the same second do not overwrite each other
    write_crash(&dir, &rec).unwrap();
    write_crash(&dir, &rec).unwrap();
    assert_eq!(crash_files(&dir).len(), CRASH_KEEP);
    // an enormous record is replaced by a stub, never written whole
    let huge = json!({"time": 1_800_000_000u64, "version": "x", "message": "m".repeat(100_000)});
    write_crash(&dir, &huge).unwrap();
    assert!(std::fs::metadata(crash_files(&dir).last().unwrap()).unwrap().len() as usize <= CRASH_FILE_MAX);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_last_crash_is_offered_cleaned_again_and_can_be_dismissed() {
    let dir = tmp("last");
    assert!(last_crash(&dir, &private()).is_none(), "no folder, no crash");
    std::fs::create_dir_all(&dir).unwrap();
    // an old file that holds private data (written by hand): it is cleaned on the way out
    let raw = json!({"time": 5, "version": "0.3.0", "message": format!("boom {TOKEN} {}", mail()), "location": win("Jane Doe", "x.rs")});
    std::fs::write(dir.join("crash-000000000005-0.json"), raw.to_string()).unwrap();
    std::fs::write(dir.join("other.txt"), "ignored").unwrap();
    let v = last_crash(&dir, &private()).unwrap();
    assert_eq!(v["kind"], "crash");
    let s = v.to_string();
    assert!(!s.contains(TOKEN) && !s.contains("jane.doe") && !s.contains("Jane"), "{s}");
    // a file over the size cap is ignored
    std::fs::write(dir.join("crash-000000000006-0.json"), "x".repeat(CRASH_FILE_MAX + 1)).unwrap();
    assert!(last_crash(&dir, &private()).is_none());
    dismiss_crashes(&dir);
    assert!(crash_files(&dir).is_empty());
    assert!(dir.join("other.txt").exists(), "only crash files are removed");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_panic_hook_writes_a_record_and_keeps_the_default_behaviour() {
    let dir = tmp("hook");
    std::fs::create_dir_all(&dir).unwrap();
    // nothing in the test process installed the hook before: a test panic never wrote into any folder
    assert!(CRASH_DIR.get().is_none() || CRASH_DIR.get().unwrap().starts_with(std::env::temp_dir()));
    install_panic_hook(&dir, vec![TOKEN.to_string()]);
    let r = std::panic::catch_unwind(|| {
        panic!("planted failure with {TOKEN}");
    });
    // restore the default hook before anything else can fail
    let _ = std::panic::take_hook();
    assert!(r.is_err(), "the panic still unwinds as before");
    let files = crash_files(&crash_dir(&dir));
    assert!(!files.is_empty(), "a record was written");
    let text = std::fs::read_to_string(files.last().unwrap()).unwrap();
    assert!(!text.contains(TOKEN), "{text}");
    assert!(text.contains("planted failure"), "{text}");
    let _ = std::fs::remove_dir_all(&dir);
}

// ---- over HTTP

mod http {
    use super::super::*;
    use crate::{
        config::{Paths, Settings},
        engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
        history::HistoryStore,
        server::{router, AppState, Engines},
    };
    use async_trait::async_trait;
    use std::{sync::Arc, time::Duration};
    use tokio::sync::RwLock;

    struct Fake;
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
            EngineStatus { state: "stopped", message: None }
        }
        async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
            Err("not used".into())
        }
        async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
            Err("not used".into())
        }
    }

    async fn rig(tag: &str) -> (u16, PathBuf) {
        let dir = super::tmp(tag);
        std::fs::create_dir_all(dir.join("models")).unwrap();
        let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
        let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let engine: Arc<dyn Engine> = Arc::new(Fake);
        let settings = Settings { engine_kind: "native".into(), processor: "cpu".into(), model_path: format!("{}", dir.join("models").join("tiny-model.gguf").display()), ..Settings::default() };
        let st = Arc::new(AppState {
            whisper: crate::whisper::Whisper::new(paths.clone()),
            paths,
            settings: RwLock::new(settings),
            engines: Engines { llama: engine.clone(), native: engine },
            history,
            downloads: crate::download::Downloads::new(),
            token: "t0k3n-for-the-test-1234".into(),
            api_key: RwLock::new("key-for-the-test-98765".into()),
            port,
        });
        let app = router(st);
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (port, dir)
    }

    fn client() -> reqwest::Client {
        reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap()
    }

    #[tokio::test]
    async fn the_report_routes_need_the_token_and_work_with_it() {
        let (port, dir) = rig("http").await;
        let base = format!("http://127.0.0.1:{port}/api/report");
        let c = client();
        for (m, p) in [("GET", "/last-crash"), ("POST", "/prepare"), ("POST", "/link"), ("POST", "/dismiss")] {
            let r = if m == "GET" { c.get(format!("{base}{p}")) } else { c.post(format!("{base}{p}")).json(&json!({})) };
            let s = r.send().await.unwrap().status().as_u16();
            assert!(s == 401 || s == 403, "{p}: {s}");
        }
        let tok = "t0k3n-for-the-test-1234";
        // an empty report is refused with a coded error
        let r = c.post(format!("{base}/prepare")).header("X-Buriti-Token", tok).json(&json!({"events": []})).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 400);
        assert_eq!(crate::errcode::code_of(&r.text().await.unwrap()).as_deref(), Some("err_report_bad"));
        // a report that carries the token and the key inside its own texts comes back without them
        let body = json!({"events": [{"kind": "http", "code": "err_x", "msg": "failed t0k3n-for-the-test-1234 key-for-the-test-98765", "status": 500, "method": "GET", "path": "/api/x?q=secret"}]});
        let r = c.post(format!("{base}/prepare")).header("X-Buriti-Token", tok).json(&body).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 200);
        let text = r.text().await.unwrap();
        let shown = text.replace("<secret>", "");
        assert!(!shown.contains("t0k3n-for") && !shown.contains("key-for-the-test") && !shown.contains("secret"), "{text}");
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["blocks"]["system"].as_str().unwrap().contains("Model: tiny-model.gguf"), true, "{text}");
        assert!(!text.contains(&dir.display().to_string().replace('\\', "\\\\")), "the data folder is not in the text");
        // link
        let l = c.post(format!("{base}/link")).header("X-Buriti-Token", tok).json(&json!({"title": "Problem: x", "what": "w", "error": "Code: x", "include_system": true, "system": v["blocks"]["system"]})).send().await.unwrap();
        let lv: Value = l.json().await.unwrap();
        assert!(lv["url"].as_str().unwrap().starts_with("https://github.com/brunoPetrim/buriti-public/issues/new?template=problem.yml"));
        // crash record: none, then one written by the hook's function, then dismissed
        let g = c.get(format!("{base}/last-crash")).header("X-Buriti-Token", tok).send().await.unwrap().json::<Value>().await.unwrap();
        assert!(g.is_null());
        write_crash(&crash_dir(&dir), &crash_record("boom", "src/x.rs:1:1", "main", 1_700_000_000, &Private::default())).unwrap();
        let g = c.get(format!("{base}/last-crash")).header("X-Buriti-Token", tok).send().await.unwrap().json::<Value>().await.unwrap();
        assert_eq!(g["kind"], "crash");
        c.post(format!("{base}/dismiss")).header("X-Buriti-Token", tok).json(&json!({})).send().await.unwrap();
        let g = c.get(format!("{base}/last-crash")).header("X-Buriti-Token", tok).send().await.unwrap().json::<Value>().await.unwrap();
        assert!(g.is_null());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
