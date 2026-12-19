//! Tests of the isolated spreadsheet reader (A25-SHEETCHILD): they run the real BINARY (`buriti --sheet-read`), like `docx_child.rs`, because only a
//! real process proves that a bad file cannot take the parent down and that the exit codes and the stdout protocol are what the server expects.
//! Every process started here has a time limit and is killed by its own PID only. The planted bugs of the child side
//! (`BURITI_PLANT_A25_SHEETCHILD=6|7`) are read by the child itself (debug builds), so the whole test process can be started with the variable.

use std::{
    io::{Read, Write},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const EXE: &str = env!("CARGO_BIN_EXE_buriti");

/// The input of the child: the header line, a newline, the file.
fn input(label: &str, sheet: Option<&str>, header: Option<bool>, file: &[u8]) -> Vec<u8> {
    let mut v = serde_json::json!({ "label": label, "sheet": sheet, "header": header }).to_string().into_bytes();
    v.push(b'\n');
    v.extend_from_slice(file);
    v
}

/// Runs the child with `input` on stdin; (exit code, or None if the watchdog of the test killed it; stdout).
fn run_child(input: &[u8], env: &[(&str, &str)], limit: Duration) -> (Option<i32>, Vec<u8>) {
    let mut cmd = Command::new(EXE);
    cmd.arg("--sheet-read").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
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
        let _ = so.by_ref().take(64 << 20).read_to_end(&mut v);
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

fn text(out: &[u8]) -> String {
    String::from_utf8_lossy(out).into_owned()
}

#[test]
fn the_child_reads_a_csv_into_a_table() {
    let (code, out) = run_child(&input("sales.csv", None, None, b"city,count,price\nRio,3,1.50\nSao Paulo,5,2.25\n"), &[], Duration::from_secs(30));
    assert_eq!(code, Some(0), "{}", text(&out));
    let v: serde_json::Value = serde_json::from_slice(&out).expect("the answer is JSON");
    assert_eq!(v["label"], "sales.csv");
    assert_eq!(v["rows"], 2);
    assert_eq!(v["header"], true);
    assert_eq!(v["cols"][0][0], "city");
    assert_eq!(v["cols"][1][1], "integer");
    assert_eq!(v["cols"][2][1], "decimal");
    assert_eq!(v["data"][0][1], "Sao Paulo");
    assert_eq!(v["data"][1][1], serde_json::json!(["5:0"]));
    assert_eq!(v["data"][2][1], serde_json::json!(["225:2"]));
}

#[test]
fn the_child_says_why_it_failed_with_the_coded_message_and_code_30() {
    // not a workbook, a damaged workbook, the old binary format, an open quote, no data
    for (name, file, want) in [
        ("junk.xlsx", &b"PK\x03\x04garbage"[..], "err_sheet_bad"),
        ("old.xls", &[0xD0, 0xCF, 0x11, 0xE0, 0, 0][..], "err_sheet_xls"),
        ("q.csv", &b"a,b\n\"never closed,1\n"[..], "err_sheet_bad"),
        ("e.csv", &b"only,a,header\n"[..], "err_sheet_empty"),
    ] {
        let (code, out) = run_child(&input(name, None, None, file), &[], Duration::from_secs(30));
        assert_eq!(code, Some(30), "{name}: {}", text(&out));
        assert!(text(&out).contains(want), "{name}: {}", text(&out));
    }
}

#[test]
fn the_row_cap_of_the_reader_holds_in_the_child() {
    let mut csv = String::from("a,b\n");
    for _ in 0..100_001 {
        csv.push_str("1,2\n");
    }
    let (code, out) = run_child(&input("big.csv", None, None, csv.as_bytes()), &[], Duration::from_secs(60));
    assert_eq!(code, Some(30), "{}", text(&out).chars().take(200).collect::<String>());
    assert!(text(&out).contains("err_sheet_limits"), "{}", text(&out).chars().take(200).collect::<String>());
}

#[test]
fn the_child_refuses_a_bad_input_and_never_outlives_its_deadline() {
    assert_eq!(run_child(b"", &[], Duration::from_secs(30)).0, Some(31), "empty input");
    assert_eq!(run_child(b"no header line, no newline", &[], Duration::from_secs(30)).0, Some(31), "no header line");
    assert_eq!(run_child(b"{not json}\na,b\n1,2\n", &[], Duration::from_secs(30)).0, Some(31), "bad header line");
    let (code, _) = run_child(&input("x.csv", None, None, b"a\n1\n"), &[("BURITI_TEST_PDF_CHILD", "hang"), ("BURITI_TEST_PDF_CHILD_DEADLINE_MS", "1500")], Duration::from_secs(10));
    assert_eq!(code, Some(24), "the child's own watchdog");
}

#[test]
fn a_crash_of_the_reader_is_not_a_success() {
    let (code, out) = run_child(&input("x.csv", None, None, b"a\n1\n"), &[("BURITI_TEST_PDF_CHILD", "abort")], Duration::from_secs(30));
    assert_ne!(code, Some(0));
    assert_ne!(code, Some(30));
    assert!(out.is_empty());
}
