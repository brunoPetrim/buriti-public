//! Tests of Ctrl+C in the prompt (m32, D222): the line editor with scripted keys, what the reading thread stores, and the answer
//! that is cancelled in the middle. Each behaviour has a planted bug that the checks must catch (CLAUDE.md rule 3).

use std::sync::atomic::{AtomicBool, Ordering};

use axum::{body::Body, body::Bytes, response::Response, routing::post, Router};
use futures_util::StreamExt;
use serde_json::json;

use super::{
    client::Client,
    lineedit::{self, Hist, KeyReader, Outcome, Step, EXIT_HINT, PLANTED},
};

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-cli-m32-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs `run_edit` once per entry of `n` over the same script and returns the outcomes and everything that was drawn.
fn edit_many(hist: &[&str], input: &[u8], n: usize) -> (Vec<Outcome>, String) {
    let mut keys = KeyReader::new(std::io::Cursor::new(input.to_vec()));
    let mut out: Vec<u8> = Vec::new();
    let mut got = Vec::new();
    for _ in 0..n {
        got.push(lineedit::run_edit("> ", hist.iter().map(|h| h.to_string()).collect(), &mut keys, &mut out).unwrap());
    }
    (got, String::from_utf8(out).unwrap())
}

fn hints(shown: &str) -> usize {
    shown.matches(EXIT_HINT).count()
}

/// Every Ctrl+C and Ctrl+D rule of the prompt. Panics when one is broken; the planted-bug tests below call it with a bug on.
fn ctrl_c_checks() {
    // 1. Ctrl+C on a line with text: `^C`, a fresh prompt, the text is gone, no hint, the next line is only what is typed after it
    let (r, shown) = edit_many(&[], b"abc\x03def\r", 1);
    assert_eq!(r, vec![Outcome::Line("def".into())], "the dropped text must not come back");
    assert!(shown.contains("> abc\x1b[K") && shown.contains("^C\r\n\r> \x1b[K"), "{shown:?}");
    assert_eq!(hints(&shown), 0, "a line with text gets no hint: {shown:?}");
    // a line recalled from the history is text too, and the history position goes back to the end
    let (r, _) = edit_many(&["old"], b"\x1b[A\x03\r", 1);
    assert_eq!(r, vec![Outcome::Line(String::new())], "the recalled line is dropped");
    let (r, _) = edit_many(&["old"], b"x\x03\x1b[A\x1b[B\r", 1);
    assert_eq!(r, vec![Outcome::Line(String::new())], "the draft of a dropped line is not restored by Up then Down");

    // 2. Ctrl+C on an empty line: one hint line (exactly this text), a fresh prompt, and the program lives (the line is still read)
    let (r, shown) = edit_many(&[], b"\x03a\r", 1);
    assert_eq!(r, vec![Outcome::Line("a".into())]);
    assert!(shown.contains("^C\r\n(press Ctrl+C again, or Ctrl+D, to exit)\r\n\r> \x1b[K"), "{shown:?}");
    assert_eq!(hints(&shown), 1);

    // 3. a second Ctrl+C in a row: the editor asks to leave; what was typed after it is still in the input
    let (r, shown) = edit_many(&[], b"\x03\x03zzz\r", 2);
    assert_eq!(r, vec![Outcome::Quit, Outcome::Line("zzz".into())]);
    assert_eq!(hints(&shown), 1, "the hint comes once, the second Ctrl+C leaves: {shown:?}");
    // a dropped line does not count as the first of the two
    let (r, shown) = edit_many(&[], b"ab\x03\x03\x03", 1);
    assert_eq!(r, vec![Outcome::Quit], "text, then empty (hint), then empty again (leave)");
    assert_eq!(hints(&shown), 1);

    // 4. Ctrl+C, another key, Ctrl+C: two separate hints, nobody leaves (any key resets, even one that changes nothing)
    let (r, shown) = edit_many(&[], b"\x03a\x7f\x03\x04", 1);
    assert_eq!(r, vec![Outcome::Eof], "Ctrl+D ends it, not a second Ctrl+C");
    assert_eq!(hints(&shown), 2, "{shown:?}");
    let (r, shown) = edit_many(&[], b"\x03\x1b[D\x03\x04", 1);
    assert_eq!(r, vec![Outcome::Eof]);
    assert_eq!(hints(&shown), 2, "a Left arrow on an empty line is a key too: {shown:?}");
    // a line that is submitted resets it as well (the next call starts clean)
    let (r, shown) = edit_many(&[], b"\x03\r\x03\x04", 2);
    assert_eq!(r, vec![Outcome::Line(String::new()), Outcome::Eof]);
    assert_eq!(hints(&shown), 2, "{shown:?}");

    // 5. Ctrl+D: empty line leaves with the input closed; with text it deletes the character under the cursor (nothing at the end)
    assert_eq!(edit_many(&[], b"\x04", 1).0, vec![Outcome::Eof]);
    assert_eq!(edit_many(&[], b"ab\x01\x04\r", 1).0, vec![Outcome::Line("b".into())], "Home, then Ctrl+D deletes the a");
    assert_eq!(edit_many(&[], b"ab\x04\r", 1).0, vec![Outcome::Line("ab".into())], "at the end of the line Ctrl+D does nothing");

    // 6. nothing that was dropped reaches the history file, and a quit stores nothing
    let dir = temp_dir("hist");
    let (r, _) = edit_many(&[], b"secretdraft\x03list\r", 1);
    let mut session = Vec::new();
    for o in r {
        assert_eq!(lineedit::settle(o, Hist::Disk, &dir, None, &mut session), Step::Reply(Some("list".into())));
    }
    assert_eq!(lineedit::load(&dir), vec!["list".to_string()], "only the line that was submitted is stored");
    assert_eq!(lineedit::settle(Outcome::Quit, Hist::Disk, &dir, None, &mut session), Step::Quit);
    assert_eq!(lineedit::settle(Outcome::Eof, Hist::Disk, &dir, None, &mut session), Step::Reply(None));
    assert_eq!(lineedit::load(&dir), vec!["list".to_string()]);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn ctrl_c_drops_the_line_hints_on_an_empty_one_and_leaves_on_the_second_in_a_row() {
    ctrl_c_checks();
}

#[test]
fn planted_bugs_in_the_ctrl_c_rules_are_caught() {
    for (n, what) in [(3u8, "Ctrl+C keeps the typed text"), (4, "another key does not reset the second-Ctrl+C state"), (5, "a second Ctrl+C does not leave"), (6, "no hint on an empty line")] {
        PLANTED.with(|p| p.set(n));
        let r = std::panic::catch_unwind(ctrl_c_checks);
        PLANTED.with(|p| p.set(0));
        assert!(r.is_err(), "planted bug {n} ({what}) must make the checks fail");
    }
    ctrl_c_checks(); // and with no bug planted they pass again
}

/// A server that sends one piece of an answer and then never finishes (a model that keeps thinking).
async fn hanging_chat_server() -> u16 {
    let app = Router::new().route(
        "/api/chat",
        post(|| async {
            let piece = Bytes::from(format!("data: {}\n\n", json!({ "choices": [{ "index": 0, "delta": { "content": "partial" }, "finish_reason": null }] })));
            let body = futures_util::stream::once(async move { Ok::<Bytes, std::io::Error>(piece) }).chain(futures_util::stream::pending());
            Response::new(Body::from_stream(body))
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    port
}

async fn cancel_after_the_first_piece() -> (String, bool) {
    let port = hanging_chat_server().await;
    let c = Client::new(port, "t".into());
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let (seen, stop2) = (std::sync::Arc::new(std::sync::Mutex::new(String::new())), stop.clone());
    let seen2 = seen.clone();
    // the "Ctrl+C": 250 ms later, long after the first piece arrived and while the stream waits for more
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        stop2.store(true, Ordering::SeqCst);
    });
    let r = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        c.stream_chat_cancellable(&json!({ "messages": [] }), move |t| seen2.lock().unwrap().push_str(t), || stop.load(Ordering::SeqCst)),
    )
    .await
    .expect("the answer was not cancelled: the call is still waiting")
    .unwrap();
    assert_eq!(*seen.lock().unwrap(), "partial", "what arrived was shown");
    (r.text, r.cancelled)
}

#[tokio::test]
async fn ctrl_c_stops_an_answer_that_is_still_coming_and_keeps_what_arrived() {
    let (text, cancelled) = cancel_after_the_first_piece().await;
    assert_eq!((text.as_str(), cancelled), ("partial", true));
}

#[tokio::test]
async fn planted_bug_an_ignored_cancel_makes_the_call_wait_forever() {
    PLANTED.with(|p| p.set(7));
    // the plant is per thread and this test runs on one thread (current-thread runtime), so the client sees it
    let port = hanging_chat_server().await;
    let c = Client::new(port, "t".into());
    let res = tokio::time::timeout(std::time::Duration::from_millis(900), c.stream_chat_cancellable(&json!({ "messages": [] }), |_| {}, || true)).await;
    PLANTED.with(|p| p.set(0));
    assert!(res.is_err(), "with the cancel ignored the call must still be waiting after 900 ms");
    // and without the bug the same call returns at once
    let res = tokio::time::timeout(std::time::Duration::from_secs(5), c.stream_chat_cancellable(&json!({ "messages": [] }), |_| {}, || true)).await;
    let o = res.expect("returns").unwrap();
    assert!(o.cancelled);
}

#[test]
fn a_chat_with_nothing_cancelled_is_not_marked_cancelled() {
    // the plain `stream_chat` never cancels (it is what `run` uses)
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    rt.block_on(async {
        let port = {
            let app = Router::new().route("/api/chat", post(|| async { Response::new(Body::from("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\ndata: [DONE]\n\n")) }));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let port = listener.local_addr().unwrap().port();
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            port
        };
        let o = Client::new(port, "t".into()).stream_chat(&json!({ "messages": [] }), |_| {}).await.unwrap();
        assert_eq!((o.text.as_str(), o.cancelled), ("hi", false));
    });
}
