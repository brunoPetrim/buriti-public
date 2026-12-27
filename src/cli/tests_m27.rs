//! Tests of the night round of 2026-12-09 (m27): `pull` of model folders, `buriti search` on Hugging Face, and the line editor with its
//! history. No network: the fake instance and the fake Hugging Face are local axum servers, the editor reads scripted bytes.

use std::sync::{Arc, Mutex};

use axum::{
    extract::{RawQuery, State},
    http::StatusCode,
    routing::get,
    Json, Router,
};
use serde_json::{json, Value};

use super::{
    ctx::{CliError, Ctx, LineReader},
    dispatch, hfsearch,
    lineedit::{self, Act, Decoder, Editor, Hist, Key, KeyReader, Outcome, PLANTED},
};
use crate::config::Paths;

fn s(words: &[&str]) -> Vec<String> {
    words.iter().map(|w| w.to_string()).collect()
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-cli-m27-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn paths_in(dir: &std::path::Path) -> Paths {
    Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn out_of(buf: &Arc<Mutex<String>>) -> String {
    buf.lock().unwrap().clone()
}

// ------------------------------------------------------------------------------------------------ keys and the editor

fn keys_of(chunks: &[&[u8]]) -> Vec<Key> {
    let mut d = Decoder::default();
    chunks.iter().flat_map(|c| d.feed(c)).collect()
}

#[test]
fn the_decoder_reads_arrows_editing_keys_and_utf8_even_when_cut_in_pieces() {
    assert_eq!(keys_of(&[b"\x1b[A\x1b[B\x1b[C\x1b[D"]), vec![Key::Up, Key::Down, Key::Right, Key::Left]);
    assert_eq!(keys_of(&[b"\x1bOA\x1bOH\x1bOF"]), vec![Key::Up, Key::Home, Key::End]);
    assert_eq!(keys_of(&[b"\x1b[H\x1b[F\x1b[1~\x1b[4~\x1b[3~"]), vec![Key::Home, Key::End, Key::Home, Key::End, Key::Delete]);
    // an escape code that arrives in two reads, and a character that does
    assert_eq!(keys_of(&[b"\x1b", b"[", b"A"]), vec![Key::Up]);
    let e = "é".as_bytes();
    assert_eq!(keys_of(&[&e[..1], &e[1..]]), vec![Key::Char('é')]);
    assert_eq!(keys_of(&["a日b".as_bytes()]), vec![Key::Char('a'), Key::Char('日'), Key::Char('b')]);
    // Enter in the three ways a terminal sends it; CR LF counts once
    assert_eq!(keys_of(&[b"a\rb\nc\r\nd"]), vec![Key::Char('a'), Key::Enter, Key::Char('b'), Key::Enter, Key::Char('c'), Key::Enter, Key::Char('d')]);
    assert_eq!(keys_of(&[b"\x7f\x08\x03\x04"]), vec![Key::Backspace, Key::Backspace, Key::Interrupt, Key::Eof]);
    // Ctrl+Right is a word move since A19; a modified Up and an unknown code are not keys of ours; garbage never hangs the decoder
    assert_eq!(keys_of(&[b"\x1b[1;5Cx"]), vec![Key::WordRight, Key::Char('x')]);
    assert_eq!(keys_of(&[b"\x1b[1;5Ax"]), vec![Key::Other, Key::Char('x')]);
    let mut d = Decoder::default();
    let mut never_ending = vec![0x1b, b'['];
    never_ending.extend(std::iter::repeat(b'1').take(40));
    assert!(d.feed(&never_ending).is_empty());
    assert_eq!(d.feed(b"a"), vec![Key::Char('a')], "a sequence that never ends is dropped");
    assert_eq!(keys_of(&[&[0xff, b'z']]), vec![Key::Other, Key::Char('z')], "an invalid byte is skipped");
}

fn type_keys(ed: &mut Editor, keys: &[Key]) -> Vec<Act> {
    keys.iter().cloned().map(|k| ed.apply(k)).collect()
}

fn chars(t: &str) -> Vec<Key> {
    t.chars().map(Key::Char).collect()
}

#[test]
fn the_line_is_edited_where_the_cursor_is() {
    let mut ed = Editor::new(vec![]);
    type_keys(&mut ed, &chars("helo wrld"));
    // go back to "wrld", put the missing o in, then fix "helo" with Home and Delete
    type_keys(&mut ed, &[Key::Left, Key::Left, Key::Left, Key::Char('o')]);
    assert_eq!(ed.text(), "helo world");
    type_keys(&mut ed, &[Key::Home, Key::Right, Key::Right, Key::Char('l')]);
    assert_eq!(ed.text(), "hello world");
    type_keys(&mut ed, &[Key::Delete]);
    assert_eq!(ed.text(), "helo world", "Delete removes the character under the cursor (the l that was just inserted before it stays)");
    type_keys(&mut ed, &[Key::End, Key::Backspace, Key::Backspace]);
    assert_eq!(ed.text(), "helo wor");
    // Backspace at the start and Delete at the end do nothing
    let mut e2 = Editor::new(vec![]);
    assert_eq!(e2.apply(Key::Backspace), Act::Nothing);
    assert_eq!(e2.apply(Key::Delete), Act::Nothing);
    assert_eq!(e2.apply(Key::Left), Act::Nothing);
    assert_eq!(e2.apply(Key::Right), Act::Nothing);
    // kill keys
    let mut e3 = Editor::new(vec![]);
    type_keys(&mut e3, &chars("one two  three"));
    type_keys(&mut e3, &[Key::KillWord]);
    assert_eq!(e3.text(), "one two  ");
    type_keys(&mut e3, &[Key::KillWord]);
    assert_eq!(e3.text(), "one ");
    type_keys(&mut e3, &[Key::Left, Key::KillToEnd]);
    assert_eq!(e3.text(), "one");
    type_keys(&mut e3, &[Key::Left, Key::KillToStart]);
    assert_eq!(e3.text(), "e");
    // Ctrl+D closes the input only on an empty line; on a line it deletes
    assert_eq!(Editor::new(vec![]).apply(Key::Eof), Act::Eof);
    let mut e4 = Editor::new(vec![]);
    type_keys(&mut e4, &chars("ab"));
    type_keys(&mut e4, &[Key::Home]);
    assert_eq!(e4.apply(Key::Eof), Act::Redraw);
    assert_eq!(e4.text(), "b");
    // control characters are never inserted
    assert_eq!(e4.apply(Key::Char('\u{7}')), Act::Nothing);
    assert_eq!(e4.apply(Key::Other), Act::Nothing);
}

#[test]
fn up_and_down_walk_the_history_and_bring_the_unfinished_line_back() {
    let mut ed = Editor::new(s(&["list", "pull x", "ps"]));
    type_keys(&mut ed, &chars("dra"));
    ed.apply(Key::Up);
    assert_eq!(ed.text(), "ps");
    ed.apply(Key::Up);
    ed.apply(Key::Up);
    assert_eq!(ed.text(), "list");
    assert_eq!(ed.apply(Key::Up), Act::Nothing, "the oldest entry stays");
    ed.apply(Key::Down);
    assert_eq!(ed.text(), "pull x");
    // the cursor is at the end of what was brought back, so typing extends it
    type_keys(&mut ed, &chars("yz"));
    assert_eq!(ed.text(), "pull xyz");
    ed.apply(Key::Down);
    ed.apply(Key::Down);
    assert_eq!(ed.text(), "dra", "past the newest entry the line that was being typed comes back");
    assert_eq!(ed.apply(Key::Down), Act::Nothing);
    // no history: Up does nothing
    assert_eq!(Editor::new(vec![]).apply(Key::Up), Act::Nothing);
}

#[test]
fn planted_bug_the_draft_is_lost_and_the_test_above_would_fail() {
    PLANTED.with(|p| p.set(2));
    let mut ed = Editor::new(s(&["list"]));
    type_keys(&mut ed, &chars("dra"));
    ed.apply(Key::Up);
    ed.apply(Key::Down);
    let lost = ed.text() != "dra";
    PLANTED.with(|p| p.set(0));
    assert!(lost, "with the draft not saved the unfinished line does not come back: the real test catches this");
}

#[test]
fn the_line_is_repainted_with_the_cursor_where_it_was() {
    let r = lineedit::render("buriti> ", &['l', 's'], 1);
    assert_eq!(r, "\rburiti> ls\x1b[K\x1b[1D");
    assert_eq!(lineedit::render("> ", &[], 0), "\r> \x1b[K");
    assert_eq!(lineedit::render("> ", &['a'], 1), "\r> a\x1b[K", "no move when the cursor is at the end");
}

fn edit_script(prompt: &str, hist: &[&str], input: &[u8]) -> (Outcome, String) {
    let mut keys = KeyReader::new(std::io::Cursor::new(input.to_vec()));
    let mut out: Vec<u8> = Vec::new();
    let r = lineedit::run_edit(prompt, hist.iter().map(|h| h.to_string()).collect(), &mut keys, &mut out).unwrap();
    (r, String::from_utf8(out).unwrap())
}

#[test]
fn a_scripted_session_of_keys_gives_the_line_the_user_sees() {
    // Up, Up (list), Backspace x2, x, Enter
    let (r, shown) = edit_script("buriti> ", &["list", "ps"], b"\x1b[A\x1b[A\x7f\x7fx\r");
    assert_eq!(r, Outcome::Line("lix".into()));
    assert!(shown.starts_with("\r"), "the prompt is drawn first: {shown:?}");
    assert!(shown.contains("buriti> ps") && shown.contains("buriti> list") && shown.ends_with("\r\n"), "{shown:?}");
    // typed text, a cursor move in the middle, Delete
    let (r, _) = edit_script("> ", &[], b"abd\x1b[D\x1b[Dc\x1b[C\x1b[3~\r");
    assert_eq!(r, Outcome::Line("acb".into()), "a b d; two Left; c goes between a and b; Right; Delete removes the d");
    // Ctrl+D on an empty line, Ctrl+C, a closed input
    assert_eq!(edit_script("> ", &[], b"\x04").0, Outcome::Eof);
    assert_eq!(edit_script("> ", &[], b"abc\x03").0, Outcome::Eof, "Ctrl+C drops the line and the prompt stays (D222); here the script then ends");
    assert_eq!(edit_script("> ", &[], b"").0, Outcome::Eof);
}

#[test]
fn a_paste_with_several_lines_gives_one_line_per_call_and_nothing_is_lost() {
    let mut keys = KeyReader::new(std::io::Cursor::new(b"one\rtwo\r\nth\x1b[Dree\n".to_vec()));
    let mut out: Vec<u8> = Vec::new();
    let mut got = Vec::new();
    for _ in 0..3 {
        got.push(lineedit::run_edit("", vec![], &mut keys, &mut out).unwrap());
    }
    assert_eq!(got, vec![Outcome::Line("one".into()), Outcome::Line("two".into()), Outcome::Line("treeh".into())]);
    assert_eq!(lineedit::run_edit("", vec![], &mut keys, &mut out).unwrap(), Outcome::Eof);
}

// ------------------------------------------------------------------------------------------------ the history file

#[test]
fn lines_are_stored_once_in_order_and_never_a_secret() {
    let dir = temp_dir("hist");
    let key = "buriti-0123456789abcdef0123456789abcdef";
    assert!(lineedit::remember(&dir, "list", Some(key)));
    assert!(lineedit::remember(&dir, "pull qwen3-0.6b-q4_k_m", Some(key)));
    assert!(!lineedit::remember(&dir, "pull qwen3-0.6b-q4_k_m", Some(key)), "the same line twice in a row is stored once");
    assert!(lineedit::remember(&dir, "list", Some(key)), "the same line later is a new entry");
    assert_eq!(lineedit::load(&dir), s(&["list", "pull qwen3-0.6b-q4_k_m", "list"]));
    // what must never reach the file
    for bad in [
        format!("config set something {key}"),
        format!("run m Authorization: Bearer {key}"),
        "key".to_string(),
        "key --show".to_string(),
        "KEY --rotate".to_string(),
        "config set proxy_password hunter2".to_string(),
        "config set proxy_url http://user:pw@proxy:8080".to_string(),
        "run m use Bearer abcdef".to_string(),
        " a line that starts with a space".to_string(),
        "".to_string(),
        "x".repeat(lineedit::MAX_LEN + 1),
    ] {
        assert!(!lineedit::remember(&dir, &bad, Some(key)), "must not be stored: {bad:?}");
    }
    let file = lineedit::load(&dir).join("\n");
    assert!(!file.contains(key) && !file.contains("hunter2") && !file.contains("Bearer"), "{file}");
    // a harmless config line is fine
    assert!(lineedit::remember(&dir, "config set threads 4", Some(key)));
    let _ = std::fs::remove_dir_all(dir);
}

/// Plants `BURITI_PLANT_A63_SEC`: 9 the lines are written as plain text, 10 the plain-text file of an earlier version stays on the disk.
#[test]
fn a63_the_history_of_the_prompt_is_encrypted_and_the_old_text_file_goes_away() {
    let dir = temp_dir("sealed");
    std::fs::write(lineedit::legacy_path(&dir), "old one\nold two\n").unwrap();
    assert_eq!(lineedit::load(&dir), s(&["old one", "old two"]), "the lines of the old file are kept");
    assert!(!lineedit::legacy_path(&dir).exists(), "and the readable file is gone");
    assert!(lineedit::remember(&dir, "run a-very-private-prompt", None));
    assert_eq!(lineedit::load(&dir), s(&["old one", "old two", "run a-very-private-prompt"]));
    let raw = std::fs::read(lineedit::history_path(&dir)).unwrap();
    let text = String::from_utf8_lossy(&raw);
    assert!(!text.contains("private") && !text.contains("old one"), "nothing can be read in the file");
    // another key reads nothing (and does not fail)
    std::fs::write(dir.join("cli-test-key.bin"), [7u8; 32]).unwrap();
    assert!(lineedit::load(&dir).is_empty());
    // clearing removes both files
    std::fs::write(lineedit::legacy_path(&dir), "x\n").unwrap();
    lineedit::clear(&dir).unwrap();
    assert!(!lineedit::legacy_path(&dir).exists() && !lineedit::history_path(&dir).exists());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn planted_bug_without_the_secret_check_the_key_would_be_stored() {
    let key = "buriti-0123456789abcdef0123456789abcdef";
    let line = format!("run m {key}");
    assert!(!lineedit::storable(&line, Some(key)));
    PLANTED.with(|p| p.set(1));
    let stored = lineedit::storable(&line, Some(key));
    PLANTED.with(|p| p.set(0));
    assert!(stored, "the planted bug removes the check, so the test above is the one that stops it");
}

#[test]
fn the_history_is_bounded_and_can_be_turned_off_and_cleared() {
    let dir = temp_dir("bound");
    for i in 0..(lineedit::MAX_ENTRIES + 25) {
        lineedit::remember(&dir, &format!("cmd {i}"), None);
    }
    let all = lineedit::load(&dir);
    assert_eq!(all.len(), lineedit::MAX_ENTRIES);
    assert_eq!(all.last().unwrap(), &format!("cmd {}", lineedit::MAX_ENTRIES + 24), "the newest is kept");
    assert_eq!(all[0], "cmd 25", "the oldest are dropped");
    // off: nothing more is written, what is there stays
    lineedit::set_enabled(&dir, false).unwrap();
    assert!(!lineedit::enabled(&dir));
    assert!(!lineedit::remember(&dir, "after off", None));
    assert!(!lineedit::load(&dir).contains(&"after off".to_string()));
    lineedit::set_enabled(&dir, true).unwrap();
    assert!(lineedit::remember(&dir, "after on", None));
    lineedit::clear(&dir).unwrap();
    assert!(lineedit::load(&dir).is_empty());
    lineedit::clear(&dir).unwrap(); // clearing nothing is fine
    // a plain-text file of an earlier version, with too many lines, is read bounded
    std::fs::write(lineedit::legacy_path(&dir), (0..900).map(|i| format!("l{i}\n")).collect::<String>()).unwrap();
    assert_eq!(lineedit::load(&dir).len(), lineedit::MAX_ENTRIES);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn the_history_command_shows_clears_and_switches() {
    let dir = temp_dir("histcmd");
    lineedit::remember(&dir, "list", None);
    lineedit::remember(&dir, "ps", None);
    let run = |argv: &[&str]| {
        let (mut ctx, buf) = Ctx::for_test(paths_in(&dir), 1, "t");
        let words = s(argv);
        async move {
            let r = dispatch(&mut ctx, &words[0], &words[1..]).await;
            (r, out_of(&buf))
        }
    };
    let (r, out) = run(&["history"]).await;
    r.unwrap();
    assert!(out.contains("   1  list") && out.contains("   2  ps") && out.contains("History is on."), "{out}");
    let (r, out) = run(&["history", "--json"]).await;
    r.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!((v["enabled"].as_bool(), v["entries"].as_array().unwrap().len()), (Some(true), 2));
    run(&["history", "--off"]).await.0.unwrap();
    assert!(!lineedit::remember(&dir, "while off", None));
    assert!(run(&["history"]).await.1.contains("History is off."));
    run(&["history", "--on"]).await.0.unwrap();
    run(&["history", "--clear"]).await.0.unwrap();
    assert!(run(&["history"]).await.1.contains("No commands stored yet."));
    assert_eq!(run(&["history", "--on", "--off"]).await.0.unwrap_err().code, 2);
    assert_eq!(run(&["history", "extra"]).await.0.unwrap_err().code, 2);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn ask_prints_the_prompt_itself_when_the_lines_are_fixed() {
    let dir = temp_dir("ask");
    let (mut ctx, buf) = Ctx::for_test(paths_in(&dir), 1, "t");
    ctx.set_lines(LineReader::from_lines(&["first", "second"]));
    assert_eq!(ctx.ask("buriti> ", Hist::Disk).await.as_deref(), Some("first"));
    assert_eq!(ctx.ask(">>> ", Hist::Session).await.as_deref(), Some("second"));
    assert_eq!(ctx.ask("", Hist::Off).await, None, "the input is closed");
    assert_eq!(out_of(&buf), "buriti> >>> ");
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn the_reader_thread_reads_plain_lines_when_the_input_is_not_a_terminal_and_keeps_the_history_rules() {
    let dir = temp_dir("reader");
    let key_file = dir.join("api-key.txt");
    let key = "buriti-0123456789abcdef0123456789abcdef";
    std::fs::write(&key_file, format!("{key}\n")).unwrap();
    let input = format!("list\r\nrun m {key}\nkey --show\n é ünï \npull x\nlast-without-newline");
    let (req_tx, req_rx) = std::sync::mpsc::channel();
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let (home, kf) = (dir.clone(), key_file.clone());
    let th = std::thread::spawn(move || lineedit::reader_loop(req_rx, tx, home, kf, false, std::io::Cursor::new(input.into_bytes())));
    let mut got: Vec<Option<String>> = Vec::new();
    for hist in [Hist::Disk, Hist::Disk, Hist::Disk, Hist::Disk, Hist::Session, Hist::Off, Hist::Off] {
        req_tx.send(lineedit::Request { prompt: String::new(), hist }).unwrap();
        got.push(rx.recv().await.unwrap());
    }
    drop(req_tx);
    th.join().unwrap();
    assert_eq!(got[0].as_deref(), Some("list"), "CR LF is not part of the line");
    assert_eq!(got[1].as_deref(), Some(format!("run m {key}").as_str()), "the command still gets the line, only the file refuses it");
    assert_eq!(got[3].as_deref(), Some(" é ünï "), "UTF-8 survives");
    assert_eq!(got[4].as_deref(), Some("pull x"));
    assert_eq!(got[5].as_deref(), Some("last-without-newline"), "a last line without a newline is still a line");
    assert_eq!(got[6], None, "then the input is closed");
    // only the safe command lines of the Disk prompts were written (the key, the key command and the leading-space line were not)
    assert_eq!(lineedit::load(&dir), s(&["list"]));
    let _ = std::fs::remove_dir_all(dir);
}

// ------------------------------------------------------------------------------------------------ Hugging Face search

type Seen = Arc<Mutex<Vec<String>>>;

fn hf_listing() -> Value {
    json!([
        { "id": "unsloth/Qwen3-0.6B-GGUF", "gated": false, "likes": 5, "downloads": 2_500_000u64, "gguf": { "total": 751_632_384u64, "architecture": "qwen3" }, "tags": ["gguf", "license:apache-2.0", "region:us"], "library_name": "gguf" },
        { "id": "mlx-community/Qwen3-0.6B-4bit", "downloads": 1000, "likes": 1, "tags": ["mlx", "safetensors", "license:apache-2.0"], "library_name": "mlx" },
        { "id": "Qwen/Qwen3-0.6B", "gated": false, "downloads": 12_150_089u64, "likes": 1854, "safetensors": { "total": 751_632_384u64 }, "tags": ["transformers", "safetensors", "license:apache-2.0"] },
        { "id": "meta/gated-one", "gated": "manual", "downloads": 3, "tags": ["safetensors", "license:llama3"] },
        { "id": "someone/private-one", "private": true, "tags": ["safetensors"] },
        { "id": "no-slash-name", "tags": [] },
        { "id": "../escape/x", "tags": [] }
    ])
}

async fn fake_hf(listing: Value, status: u16) -> (String, Seen) {
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let st = (seen.clone(), Arc::new(listing), status);
    async fn models(State((seen, listing, status)): State<(Seen, Arc<Value>, u16)>, RawQuery(q): RawQuery) -> (StatusCode, Json<Value>) {
        seen.lock().unwrap().push(q.unwrap_or_default());
        (StatusCode::from_u16(status).unwrap(), Json((*listing).clone()))
    }
    let app = Router::new().route("/api/models", get(models)).with_state(st);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://127.0.0.1:{}", listener.local_addr().unwrap().port());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (base, seen)
}

#[tokio::test]
async fn the_search_reads_the_listing_and_keeps_only_what_can_be_shown() {
    let (base, seen) = fake_hf(hf_listing(), 200).await;
    let hits = hfsearch::search(&base, "qwen 0.6b", None, 20).await.unwrap();
    let repos: Vec<&str> = hits.iter().map(|h| h.repo.as_str()).collect();
    assert_eq!(repos, vec!["unsloth/Qwen3-0.6B-GGUF", "mlx-community/Qwen3-0.6B-4bit", "Qwen/Qwen3-0.6B", "meta/gated-one"], "a private repository, a name without owner and a path that leaves the folder are dropped");
    assert_eq!(hits[0].formats, vec!["gguf"]);
    assert_eq!(hits[1].formats, vec!["mlx"], "an MLX repository is not also listed as Safetensors");
    assert_eq!(hits[2].formats, vec!["safetensors"]);
    assert_eq!((hits[0].params, hits[0].license.as_deref(), hits[0].downloads), (Some(751_632_384), Some("apache-2.0"), 2_500_000));
    assert_eq!(hits[1].params, None);
    assert!(hits[3].gated && !hits[0].gated, "\"manual\" means gated");
    // what was asked: the words, a limit, most downloaded first, the fields that give size, tags and licence
    let q = seen.lock().unwrap()[0].clone();
    for part in ["search=qwen+0.6b", "limit=20", "sort=downloads", "direction=-1", "expand%5B%5D=gguf", "expand%5B%5D=safetensors", "expand%5B%5D=tags"] {
        assert!(q.contains(part), "{part} is not in {q}");
    }
    assert!(!q.contains("filter="));
    // the format narrows the question and, if the server ignores it, the answer
    let hits = hfsearch::search(&base, "qwen", Some("gguf"), 20).await.unwrap();
    assert!(seen.lock().unwrap()[1].contains("filter=gguf"));
    assert_eq!(hits.len(), 1);
    assert_eq!(hfsearch::search(&base, "qwen", None, 2).await.unwrap().len(), 2, "the limit applies to what is shown");
    assert_eq!(hfsearch::params_text(751_632_384), "752M");
    assert_eq!(hfsearch::params_text(7_615_616_512), "7.6B");
    assert_eq!(hfsearch::params_text(70_553_706_496), "71B");
    assert_eq!(hfsearch::count_text(12_150_089), "12.2M");
}

#[tokio::test]
async fn a_failing_or_strange_answer_is_an_error_and_never_a_panic() {
    let (base, _) = fake_hf(json!({ "error": "rate limited" }), 200).await;
    let e = hfsearch::search(&base, "x", None, 5).await.unwrap_err();
    assert!(e.msg.contains("rate limited"), "{}", e.msg);
    let (base, _) = fake_hf(json!([]), 500).await;
    assert!(hfsearch::search(&base, "x", None, 5).await.unwrap_err().msg.contains("500"));
    let (base, _) = fake_hf(json!([]), 200).await;
    assert!(hfsearch::search(&base, "x", None, 5).await.unwrap().is_empty());
    // nothing listens there
    let dead = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://127.0.0.1:{}", dead.local_addr().unwrap().port());
    drop(dead);
    assert_eq!(hfsearch::search(&base, "x", None, 5).await.unwrap_err().code, 1);
}

#[tokio::test]
async fn the_search_command_prints_both_tables_json_and_survives_a_dead_site() {
    let dir = temp_dir("search");
    let (base, _) = fake_hf(hf_listing(), 200).await;
    let words = |a: &[&str]| s(a);
    let go = |a: Vec<String>, base: String| {
        let (mut ctx, buf) = Ctx::for_test(paths_in(&dir), 1, "t");
        async move {
            let a = super::args::parse(super::registry::find("search").unwrap(), &a).unwrap();
            ctx.json = a.json();
            let r = super::models::search_with(&mut ctx, a, base).await;
            (r, out_of(&buf))
        }
    };
    // only Hugging Face (needs no instance: the context points to a port where nothing answers)
    let (r, out) = go(words(&["qwen", "--hf"]), base.clone()).await;
    r.unwrap();
    assert!(out.contains("REPO") && out.contains("Qwen/Qwen3-0.6B") && out.contains("752M") && out.contains("apache-2.0") && out.contains("12.2M") && out.contains("gated: cannot be pulled"), "{out}");
    assert!(!out.contains("Catalog"), "--hf does not show the catalog: {out}");
    let (r, out) = go(words(&["qwen", "--hf", "--json", "--format", "mlx"]), base.clone()).await;
    r.unwrap();
    let v: Value = serde_json::from_str(out.trim()).unwrap();
    assert_eq!(v["huggingface"].as_array().unwrap().len(), 1);
    assert_eq!(v["huggingface"][0]["repo"], "mlx-community/Qwen3-0.6B-4bit");
    assert_eq!((v["huggingface"][0]["formats"][0].as_str(), v["huggingface_error"].is_null(), v["results"].as_array().unwrap().len()), (Some("mlx"), true, 0));
    // a dead site: --hf alone is an error, with the catalog it is a note (here the catalog needs an instance, so use --catalog + dead site separately)
    let dead = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let dead_base = format!("http://127.0.0.1:{}", dead.local_addr().unwrap().port());
    drop(dead);
    assert_eq!(go(words(&["qwen", "--hf"]), dead_base).await.0.unwrap_err().code, 1);
    // the flags that exclude each other and a format that does not exist are usage errors, found before any request
    assert_eq!(go(words(&["qwen", "--hf", "--catalog"]), base.clone()).await.0.unwrap_err().code, 2);
    assert_eq!(go(words(&["qwen", "--format", "onnx"]), base).await.0.unwrap_err().code, 2);
    let _ = std::fs::remove_dir_all(dir);
}

// ------------------------------------------------------------------------------------------------ pull against a fake instance

/// A stand-in for the instance: the catalogs, the Hugging Face lookups and the download routes answer from tables and every request is
/// logged, so the tests see which routes the CLI used. The real routes (and their SHA-256 rules) are tested where they live
/// (`hf_tests.rs`, `mlx_api/tests.rs`, `st_api/tests.rs`); the CLI only has to call the right one.
async fn fake_instance() -> (u16, Seen) {
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    async fn answer(State(seen): State<Seen>, req: axum::extract::Request) -> axum::response::Response {
        use axum::response::IntoResponse;
        let (parts, body) = req.into_parts();
        let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap_or_default();
        seen.lock().unwrap().push(format!("{} {} {}", parts.method, parts.uri.path(), String::from_utf8_lossy(&bytes)));
        let path = parts.uri.path().to_string();
        let body: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        let input = body["input"].as_str().unwrap_or("").to_string();
        let ok = |v: Value| Json(v).into_response();
        let bad = |m: &str| (StatusCode::BAD_REQUEST, m.to_string()).into_response();
    match path.as_str() {
            "/api/catalog" => ok(json!({ "entries": [ { "id": "g1", "file": "g1.gguf", "installed": false }, { "id": "g2", "file": "g2.gguf", "installed": true } ] })),
            "/api/mlx/catalog" => ok(json!({ "entries": [ { "id": "m4", "installed": false }, { "id": "m5", "installed": true } ] })),
            "/api/st/catalog" => ok(json!({ "entries": [ { "id": "s1", "installed": false } ] })),
            "/api/catalog/download" => ok(json!({ "ok": true })),
            "/api/mlx/download" => ok(json!({ "job": "mlx:m4" })),
            "/api/st/download" => ok(json!({ "job": "st:s1" })),
            "/api/hf/lookup" => match input.as_str() {
                "o/gguf" => ok(json!({ "repo": "o/gguf", "choices": [ { "id": "a.gguf", "quant": "Q4_K_M", "size": 5 } ] })),
                "o/folder" | "o/mlx" | "o/had" => ok(json!({ "repo": input, "choices": [] })),
                _ => bad("Repository not found on Hugging Face"),
            },
            "/api/mlx/hf/lookup" => match input.as_str() {
                "o/folder" => ok(json!({ "repo": "o/folder", "id": "o--folder", "quant": "float", "arch": "qwen3", "files": 3, "size": 100, "license": "mit", "installed": false })),
                "o/mlx" => ok(json!({ "repo": "o/mlx", "id": "o--mlx", "quant": "4bit", "arch": "qwen3", "files": 3, "size": 100, "license": "mit", "installed": false })),
                "o/had" => ok(json!({ "repo": "o/had", "id": "o--had", "quant": "float", "installed": true })),
                _ => bad("Repository not found on Hugging Face"),
            },
            "/api/hf/download" => ok(json!({ "ok": true, "id": "hfid", "name": "a.gguf" })),
            "/api/mlx/hf/download" => ok(json!({ "ok": true, "job": "mlx:o--mlx", "id": "o--mlx" })),
            "/api/st/hf/download" => ok(json!({ "ok": true, "job": "st:o--folder", "id": "o--folder" })),
            "/api/downloads" => {
                let all = ["g1", "mlx:m4", "st:s1", "hfid", "mlx:o--mlx", "st:o--folder"];
                ok(json!(all.iter().map(|id| json!({ "id": id, "state": "done", "done": 100, "total": 100 })).collect::<Vec<_>>()))
            }
            _ => (StatusCode::NOT_FOUND, "no such route".to_string()).into_response(),
        }
    }
    let app = Router::new().fallback(answer).with_state(seen.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, seen)
}

async fn pull(port: u16, dir: &std::path::Path, argv: &[&str]) -> (Result<(), CliError>, String) {
    let (mut ctx, buf) = Ctx::for_test(paths_in(dir), port, "t");
    let words = s(argv);
    let r = dispatch(&mut ctx, "pull", &words).await;
    (r, out_of(&buf))
}

fn calls(seen: &Seen) -> Vec<String> {
    let c = seen.lock().unwrap().iter().filter(|l| !l.contains("/api/downloads") && !l.contains("/catalog ") && !l.starts_with("GET")).cloned().collect();
    seen.lock().unwrap().clear();
    c
}

#[tokio::test]
async fn pull_uses_the_route_of_each_kind_of_model() {
    let dir = temp_dir("pull");
    let (port, seen) = fake_instance().await;
    // the GGUF catalog, as before
    let (r, out) = pull(port, &dir, &["g1"]).await;
    r.unwrap();
    assert!(out.contains("Done: g1.gguf"), "{out}");
    assert_eq!(calls(&seen), vec!["POST /api/catalog/download {\"id\":\"g1\"}"]);
    let (r, out) = pull(port, &dir, &["g2"]).await;
    r.unwrap();
    assert!(out.contains("Already installed: g2.gguf") && calls(&seen).is_empty(), "{out}");
    // the MLX and Safetensors catalogs (the same ids as in the web screens), with the progress of the job `mlx:<id>` / `st:<id>`
    let (r, out) = pull(port, &dir, &["m4"]).await;
    r.unwrap();
    assert!(out.contains("Done: mlx/m4"), "{out}");
    assert_eq!(calls(&seen), vec!["POST /api/mlx/download {\"id\":\"m4\"}"]);
    let (r, out) = pull(port, &dir, &["M5"]).await;
    r.unwrap();
    assert!(out.contains("Already installed: mlx/m5") && calls(&seen).is_empty(), "{out}");
    let (r, out) = pull(port, &dir, &["s1"]).await;
    r.unwrap();
    assert!(out.contains("Done: mlx/s1"), "{out}");
    assert_eq!(calls(&seen), vec!["POST /api/st/download {\"id\":\"s1\"}"]);
    // a Hugging Face address: a repository with .gguf files, a float folder, a quantized MLX folder
    let (r, out) = pull(port, &dir, &["o/gguf"]).await;
    r.unwrap();
    assert!(out.contains("Done: a.gguf"), "{out}");
    assert_eq!(calls(&seen), vec!["POST /api/hf/lookup {\"input\":\"o/gguf\"}", "POST /api/hf/download {\"file\":\"a.gguf\",\"input\":\"o/gguf\",\"mmproj\":\"\"}"]);
    let (r, out) = pull(port, &dir, &["o/folder"]).await;
    r.unwrap();
    assert!(out.contains("Done: mlx/o--folder"), "{out}");
    let c = calls(&seen);
    assert!(c.iter().any(|l| l.starts_with("POST /api/st/hf/download")) && !c.iter().any(|l| l.contains("/api/mlx/hf/download")), "a float folder goes to the Safetensors route: {c:?}");
    let (r, out) = pull(port, &dir, &["o/mlx"]).await;
    r.unwrap();
    assert!(out.contains("Done: mlx/o--mlx"), "{out}");
    let c = calls(&seen);
    assert!(c.iter().any(|l| l.starts_with("POST /api/mlx/hf/download")) && !c.iter().any(|l| l.contains("/api/st/hf/download")), "{c:?}");
    // --format decides without guessing, and refuses what cannot be
    let (r, _) = pull(port, &dir, &["o/folder", "--format", "mlx"]).await;
    r.unwrap();
    assert!(calls(&seen).iter().any(|l| l.starts_with("POST /api/mlx/hf/download")));
    let e = pull(port, &dir, &["o/mlx", "--format", "safetensors"]).await.0.unwrap_err();
    assert_eq!(e.code, 2, "{}", e.msg);
    assert!(!calls(&seen).iter().any(|l| l.contains("download")), "nothing is downloaded when the kind is refused");
    let (r, out) = pull(port, &dir, &["o/had"]).await;
    r.unwrap();
    assert!(out.contains("Already installed: mlx/o--had") && !calls(&seen).iter().any(|l| l.contains("download")), "{out}");
    // JSON: the same progress objects as for a GGUF
    let (r, out) = pull(port, &dir, &["o/folder", "--json"]).await;
    r.unwrap();
    let last: Value = serde_json::from_str(out.trim().lines().last().unwrap()).unwrap();
    assert_eq!((last["status"].as_str(), last["name"].as_str()), (Some("done"), Some("mlx/o--folder")));
    seen.lock().unwrap().clear();
    // errors
    let e = pull(port, &dir, &["o/folder", "--file", "x.gguf"]).await.0.unwrap_err();
    assert_eq!(e.code, 2);
    let e = pull(port, &dir, &["o/missing"]).await.0.unwrap_err();
    assert!(e.msg.contains("not found"), "the message of the lookup is kept: {}", e.msg);
    assert!(!calls(&seen).iter().any(|l| l.contains("download")));
    assert_eq!(pull(port, &dir, &["no-such-id"]).await.0.unwrap_err().code, 4);
    assert_eq!(pull(port, &dir, &["g1", "--format", "zip"]).await.0.unwrap_err().code, 2);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn planted_bug_a_float_folder_sent_to_the_mlx_route_is_caught_by_the_route_test() {
    let dir = temp_dir("pullbug");
    let (port, seen) = fake_instance().await;
    PLANTED.with(|p| p.set(3));
    let (r, _) = pull(port, &dir, &["o/folder"]).await;
    PLANTED.with(|p| p.set(0));
    r.unwrap();
    let c = calls(&seen);
    assert!(c.iter().any(|l| l.starts_with("POST /api/mlx/hf/download")), "the planted bug really changes the route: {c:?}");
    assert!(!c.iter().any(|l| l.contains("/api/st/hf/download")));
    let _ = std::fs::remove_dir_all(dir);
}
