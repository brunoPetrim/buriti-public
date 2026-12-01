//! Tests of the isolated DOCX reader (D99): they run the real BINARY (`buriti --docx-extract`), like `pdf_child.rs`,
//! because only a real process proves that a bad file cannot take the parent down. Every process started here has a time
//! limit and is killed by its own PID only.

use std::{
    io::{Cursor, Read, Write},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

use zip::write::SimpleFileOptions;

const EXE: &str = env!("CARGO_BIN_EXE_buriti");

fn docx(document_xml: &str) -> Vec<u8> {
    let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
    z.start_file("word/document.xml", SimpleFileOptions::default()).unwrap();
    z.write_all(document_xml.as_bytes()).unwrap();
    z.finish().unwrap().into_inner()
}

fn paragraph(text: &str) -> String {
    format!("<w:document xmlns:w=\"x\"><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>")
}

/// Runs the child with `input` on stdin; (exit code, or None if the watchdog of the test killed it; stdout).
fn run_child(input: &[u8], env: &[(&str, &str)], limit: Duration) -> (Option<i32>, Vec<u8>) {
    let mut cmd = Command::new(EXE);
    cmd.arg("--docx-extract").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    for (k, v) in env {
        cmd.env(k, v);
    }
    let start = Instant::now();
    let mut child = cmd.spawn().expect("spawn");
    let mut stdin = child.stdin.take().unwrap();
    let data = input.to_vec();
    let w = thread::spawn(move || {
        let _ = stdin.write_all(&data);
    });
    let mut so = child.stdout.take().unwrap();
    let r = thread::spawn(move || {
        let mut v = Vec::new();
        let _ = so.by_ref().take(16 << 20).read_to_end(&mut v);
        v
    });
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break Some(s);
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        thread::sleep(Duration::from_millis(10));
    };
    let _ = w.join();
    (status.and_then(|s| s.code()), r.join().unwrap())
}

#[test]
fn the_child_extracts_the_text() {
    let (code, out) = run_child(&docx(&paragraph("Hello from Word &amp; friends")), &[], Duration::from_secs(30));
    assert_eq!(code, Some(0));
    assert_eq!(String::from_utf8_lossy(&out), "Hello from Word & friends");
}

#[test]
fn the_child_refuses_bombs_and_junk() {
    // 100 MB of text in a file of a few hundred KB; the cap is 32 MB
    let bomb = docx(&paragraph(&"a".repeat(100 << 20)));
    assert!(bomb.len() < 5 * 1024 * 1024, "{}", bomb.len());
    let (code, out) = run_child(&bomb, &[], Duration::from_secs(30));
    assert_eq!(code, Some(21), "too much data");
    assert!(out.is_empty());
    assert_eq!(run_child(&[0xD0, 0xCF, 0x11, 0xE0, 0, 0], &[], Duration::from_secs(30)).0, Some(20));
    for junk in [&b"PK\x03\x04garbage"[..], &b"not a zip"[..], &docx("<w:body><w:p>")[..]] {
        let (code, out) = run_child(junk, &[], Duration::from_secs(30));
        assert_eq!(code, Some(22), "{junk:?}");
        assert!(out.is_empty());
    }
    assert_eq!(run_child(b"", &[], Duration::from_secs(30)).0, Some(23));
}

#[test]
fn the_child_never_outlives_its_deadline() {
    let (code, _) = run_child(&docx(&paragraph("x")), &[("BURITI_TEST_PDF_CHILD", "hang"), ("BURITI_TEST_PDF_CHILD_DEADLINE_MS", "1500")], Duration::from_secs(10));
    assert_eq!(code, Some(24), "the child's own watchdog");
}
