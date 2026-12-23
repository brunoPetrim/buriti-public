//! NET-12: a download stops, and its partial file is deleted, when the body goes past the size it is known to have (or past the length the server
//! announced). Against a loopback server that answers in chunks, with no `Content-Length`, as a hostile one would.
//! Planted bug (`BURITI_PLANT_A40_NET=1`): the check is skipped -> `a40_net_a_body_past_the_known_size_stops_and_leaves_no_file` fails
//! (the long body then ends at the hash check, with `err_sha`, after all of it was written).
//!
//! Not covered: a real redirect chain over TLS (the redirect rule is the pure function `redirect_allowed`, tested in `pin_tests`).

use tokio::{io::AsyncReadExt, io::AsyncWriteExt, net::TcpListener};

use super::*;
use crate::errcode::code_of;

/// Answers every connection with `total` bytes of `b'a'` in chunks of 1000 and no announced length.
async fn endless(total: usize) -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else { return };
            tokio::spawn(async move {
                let mut buf = [0u8; 4096];
                let _ = s.read(&mut buf).await;
                if s.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n").await.is_err() {
                    return;
                }
                let mut sent = 0;
                while sent < total {
                    let n = 1000.min(total - sent);
                    let chunk = format!("{n:x}\r\n{}\r\n", "a".repeat(n));
                    if s.write_all(chunk.as_bytes()).await.is_err() {
                        return; // the client stopped reading: it did what it should
                    }
                    sent += n;
                }
                let _ = s.write_all(b"0\r\n\r\n").await;
                let _ = s.shutdown().await;
            });
        }
    });
    port
}

fn sha_of_a(n: usize) -> String {
    hex(&Sha256::digest("a".repeat(n).as_bytes()))
}

#[tokio::test]
async fn a40_net_a_body_past_the_known_size_stops_and_leaves_no_file() {
    let _g = crate::netcfg::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    crate::netcfg::reset_for_test();
    let dir = std::env::temp_dir().join(format!("buriti-a40dl-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = Downloads::new();
    let cancel = AtomicBool::new(false);
    let url = |port: u16| format!("http://127.0.0.1:{port}/m.gguf");
    let part = dir.join("m.gguf.part");

    // 300 000 bytes arrive, 5 000 are expected: stopped, the partial file is gone, and the error is the size one
    let long = endless(300_000).await;
    let e = d.fetch_max("t", &url(long), &part, &sha_of_a(5000), &cancel, 0, 0, 5000).await.expect_err("a body past the size must stop");
    assert_eq!(code_of(&e).as_deref(), Some("err_dl_size"), "{e}");
    assert!(!part.exists(), "the partial file must be deleted");

    // exactly the expected size, with the right hash: accepted
    let exact = endless(5000).await;
    d.fetch_max("t", &url(exact), &part, &sha_of_a(5000), &cancel, 0, 0, 5000).await.expect("the exact size is fine");
    assert_eq!(std::fs::metadata(&part).unwrap().len(), 5000);
    let _ = std::fs::remove_file(&part);

    // size not known (0) and not announced: no limit is invented, the hash decides
    let unknown = endless(5000).await;
    d.fetch_max("t", &url(unknown), &part, &sha_of_a(5000), &cancel, 0, 0, 0).await.expect("without a known size the hash decides");
    // the plain `fetch` is the same thing
    let _ = std::fs::remove_file(&part);
    let plain = endless(5000).await;
    d.fetch("t", &url(plain), &part, &sha_of_a(5000), &cancel, 0, 0).await.expect("fetch without a size");
    let _ = std::fs::remove_dir_all(&dir);
}
