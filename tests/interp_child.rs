//! Tests of the isolated program runner (A55-INTERP): they run the real BINARY (`buriti --interp-run`), like `sheet_child.rs`, because only a real
//! process proves that a runaway program ends only the child and that the exit codes and the stdout protocol are what the server expects.
//! Every process started here has a time limit and is killed by its own PID only. The planted bugs of the interpreter
//! (`BURITI_PLANT_A55_INTERP=1..6|9`) are read by the child itself (dev builds), so the whole test process can be started with the variable.

use std::{
    io::{Read, Write},
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};

const EXE: &str = env!("CARGO_BIN_EXE_buriti");

/// The input of the child: the header line, a newline, the table (if any).
fn input(code: &str, limits: serde_json::Value, table: Option<&str>) -> Vec<u8> {
    let mut v = serde_json::json!({ "code": code, "limits": limits, "has_table": table.is_some() }).to_string().into_bytes();
    v.push(b'\n');
    if let Some(t) = table {
        v.extend_from_slice(t.as_bytes());
    }
    v
}

/// Runs the child with `input` on stdin; (exit code, or None if the watchdog of the test killed it; stdout).
fn run_child(input: &[u8], env: &[(&str, &str)], limit: Duration) -> (Option<i32>, Vec<u8>) {
    let mut cmd = Command::new(EXE);
    cmd.arg("--interp-run").stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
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

/// `(code, args)` of the coded error the child wrote.
fn coded(out: &[u8]) -> (String, Vec<String>) {
    let v: serde_json::Value = serde_json::from_slice(out).unwrap_or_else(|_| panic!("not a coded error: {}", text(out)));
    let code = v["code"].as_str().unwrap_or("").to_string();
    let args = v["args"].as_array().map(|a| a.iter().map(|x| x.as_str().unwrap_or("").to_string()).collect()).unwrap_or_default();
    (code, args)
}

#[test]
fn interp_child_runs_a_program_and_returns_the_output_and_the_result() {
    let (code, out) = run_child(&input("print(1 + 2);\n3 * 4;", serde_json::json!({}), None), &[], Duration::from_secs(30));
    assert_eq!(code, Some(0), "{}", text(&out));
    let v: serde_json::Value = serde_json::from_slice(&out).expect("the answer is JSON");
    assert_eq!(v["output"], "3\n");
    assert_eq!(v["result"], "12");
    assert!(v["steps"].as_u64().unwrap() > 0);
}

#[test]
fn interp_child_reads_the_table_it_is_given() {
    let table = r#"{"label":"t.csv","sheet":"","sheets":[],"header":true,"rows":2,"first_row":0,"cols":[["a","integer"]],"data":[[["1:0"],["2:0"]]]}"#;
    let (code, out) = run_child(&input("print(sum(col(\"a\")), nrows());", serde_json::json!({}), Some(table)), &[], Duration::from_secs(30));
    assert_eq!(code, Some(0), "{}", text(&out));
    let v: serde_json::Value = serde_json::from_slice(&out).unwrap();
    assert_eq!(v["output"], "3 2\n");
    // a table that cannot be used is refused with a coded error, not a crash
    let bad = r#"{"label":"t.csv","sheet":"","sheets":[],"header":true,"rows":0,"first_row":0,"cols":[["a","integer"]],"data":[[]]}"#;
    let (code, out) = run_child(&input("print(1);", serde_json::json!({}), Some(bad)), &[], Duration::from_secs(30));
    assert_eq!(code, Some(40), "{}", text(&out));
    assert_eq!(coded(&out).0, "err_sheet_bad");
}

#[test]
fn interp_child_stops_a_loop_at_the_step_limit() {
    let t = Instant::now();
    let (code, out) = run_child(&input("while true { }", serde_json::json!({ "max_steps": 20000, "max_wall_ms": 300 }), None), &[], Duration::from_secs(30));
    assert_eq!(code, Some(40), "{}", text(&out));
    assert_eq!(coded(&out), ("err_interp_steps".to_string(), vec!["20000".to_string()]));
    assert!(t.elapsed() < Duration::from_secs(20));
}

#[test]
fn interp_child_stops_a_doubling_string_at_the_memory_limit() {
    let (code, out) = run_child(&input("let s = \"ab\"; while true { s = s + s; }", serde_json::json!({}), None), &[], Duration::from_secs(60));
    assert_eq!(code, Some(40), "{}", text(&out));
    let (c, a) = coded(&out);
    assert_eq!((c.as_str(), a[0].as_str()), ("err_interp_memory", "value"));
}

#[test]
fn interp_child_stops_endless_printing_at_the_output_limit() {
    let (code, out) = run_child(&input("while true { print(\"xxxxxxxx\"); }", serde_json::json!({ "max_output_bytes": 1000, "max_steps": 50000 }), None), &[], Duration::from_secs(30));
    assert_eq!(code, Some(40), "{}", text(&out));
    assert_eq!(coded(&out), ("err_interp_output".to_string(), vec!["1000".to_string()]));
}

#[test]
fn interp_child_stops_deep_recursion() {
    let (code, out) = run_child(&input("fn f(n) { return f(n + 1); }\nf(1);", serde_json::json!({}), None), &[], Duration::from_secs(30));
    assert_eq!(code, Some(40), "{}", text(&out));
    assert_eq!(coded(&out), ("err_interp_depth".to_string(), vec!["64".to_string()]));
}

#[test]
fn interp_child_refuses_a_program_outside_the_language_without_running_it() {
    let (code, out) = run_child(&input("print(1);\nopen(\"/etc/passwd\");", serde_json::json!({}), None), &[], Duration::from_secs(30));
    assert_eq!(code, Some(40), "{}", text(&out));
    assert_eq!(coded(&out).0, "err_interp_refused");
    assert!(!text(&out).contains("\"output\""), "nothing ran: {}", text(&out));
}

#[test]
fn interp_child_never_raises_its_limits_above_the_hard_ceilings() {
    // the header asks for a code size far above the ceiling; the child clamps it to 16 KiB and refuses the 20 KB program
    let long = format!("# {}\nprint(1);", "x".repeat(20_000));
    let (code, out) = run_child(&input(&long, serde_json::json!({ "max_code_bytes": 99_999_999u64 }), None), &[], Duration::from_secs(30));
    assert_eq!(code, Some(40), "{}", text(&out));
    assert_eq!(coded(&out).0, "err_interp_refused");
}

#[test]
fn interp_child_bad_input_gives_exit_code_41() {
    for junk in [&b"not json\n"[..], &b"{\"code\": 5}\n"[..], &b""[..], &b"no newline at all"[..]] {
        let (code, _) = run_child(junk, &[], Duration::from_secs(30));
        assert_eq!(code, Some(41), "{}", text(junk));
    }
}

#[test]
fn interp_child_the_watchdog_ends_a_runner_that_ignores_every_limit() {
    // limits as large as the child accepts, and a watchdog of 300 ms: only the process watchdog can end this one quickly
    let t = Instant::now();
    let lim = serde_json::json!({ "max_steps": 100_000_000u64, "max_wall_ms": 30_000u64 });
    let (code, _) = run_child(&input("while true { }", lim, None), &[("BURITI_TEST_PDF_CHILD_DEADLINE_MS", "300")], Duration::from_secs(30));
    assert_eq!(code, Some(24));
    assert!(t.elapsed() < Duration::from_secs(20), "{:?}", t.elapsed());
}

#[test]
fn interp_child_a_hung_child_is_killed_by_the_test_watchdog_only_by_pid() {
    // the shared test hook of the reader children: the child hangs before reading anything; the 1500 ms watchdog of the child ends it
    let (code, _) = run_child(&input("print(1);", serde_json::json!({}), None), &[("BURITI_TEST_PDF_CHILD", "hang"), ("BURITI_TEST_PDF_CHILD_DEADLINE_MS", "1500")], Duration::from_secs(10));
    assert_eq!(code, Some(24));
}
