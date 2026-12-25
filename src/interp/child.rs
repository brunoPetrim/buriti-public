//! The program runner as a CHILD PROCESS of Buriti (`buriti --interp-run`), the same pattern as the spreadsheet reader (`crate::sheets::child`, D376):
//! the server never evaluates a program itself. It checks the program (`verify.rs`: a refused program never starts a process), hands the code and the
//! table to the child on stdin, reads the result from stdout, kills the child at the time limit and kills it too when it holds more memory than its cap
//! (`crate::hardening::MemWatch` through `crate::pdf::run_isolated_mem`). A runaway loop, a huge allocation, a panic or an abort in the interpreter
//! ends only the child.
//!
//! Protocol. stdin = ONE JSON line `{"code": text, "limits": {..}, "has_table": bool}` (at most `HEADER_MAX` bytes), a newline, then, when `has_table`, the
//! table in the format of `crate::sheets::child::encode_table`. stdout = `{"output": text, "result": null|text, "steps": n}` with exit code 0, or the
//! coded error text with exit code `EXIT_ERR` (40). `EXIT_BAD_INPUT` (41) = the input could not be read. 24 = the watchdog (`crate::pdf`); anything else
//! (abort, panic, signal, killed for memory) = the runner crashed.
//!
//! The child clamps the limits of the header to `HARD` (a caller can lower them, never raise them) and checks the program again: the check is
//! cheap and the child does not trust its parent either.
//!
//! What this does NOT do: the child has no operating-system sandbox (no seccomp, no job-object restrictions): it is the SAME executable and the
//! language has no way to name a file, a socket or a process, but a bug of the interpreter would run with the rights of Buriti. Memory in the
//! child is bounded by the interpreter's own accounting AND by the parent's watchdog (200 ms poll: a very fast allocation can overshoot the cap
//! for a moment, `CHILD_MEM` leaves room for that).

use std::{
    io::{Read, Write},
    path::Path,
    time::Duration,
};

use serde::{Deserialize, Serialize};

use super::{err_crash, err_memory, err_output, err_refused, err_table_big, err_timeout, verify, Limits, RunOutput};
use crate::{
    pdf::{self, ChildEnd},
    sheets::{
        child::{decode_table, encode_table},
        Table,
    },
};

/// Internal argument that turns the executable into a program runner (stdin to stdout).
pub const INTERP_CHILD_ARG: &str = "--interp-run";
/// Time the parent waits before it kills the child (`BURITI_TEST_INTERP_TIMEOUT_MS` lowers it, tests only).
pub const INTERP_TIMEOUT: Duration = Duration::from_secs(45);
/// Total life of the child, counted by its own watchdog (longer than the parent limit; the interpreter's own clock, at most `HARD.max_wall_ms` = 30 s, fires first).
pub const INTERP_CHILD_DEADLINE: Duration = Duration::from_secs(60);
/// Largest answer of the child (the output is capped at 1 MiB by `HARD`; the JSON adds escapes).
pub const OUT_CAP: usize = 8 * 1024 * 1024;
/// Memory cap of the child, in bytes.
pub const CHILD_MEM: u64 = 512 * 1024 * 1024;
/// Most cells (rows times columns) of a table handed to a program.
pub const MAX_TABLE_CELLS: usize = 1_000_000;
/// Largest encoded table handed to the child.
pub const TABLE_CAP: usize = 64 * 1024 * 1024;
/// Longest header line (the code, escaped).
pub const HEADER_MAX: usize = 256 * 1024;

const EXIT_ERR: i32 = 40;
const EXIT_BAD_INPUT: i32 = 41;

// (The planted bugs of the interpreter are read by `super::plant`, which also exists in dev builds, so the integration tests that run the real
// binary can plant them in the child too.)
#[derive(Serialize, Deserialize)]
struct Header {
    code: String,
    #[serde(default)]
    limits: Limits,
    #[serde(default)]
    has_table: bool,
}

// ------------------------------------------------------------------------------------------------ the child

/// Body of the child process (`buriti --interp-run`): returns the exit code.
pub fn child_main() -> i32 {
    if let Some(code) = pdf::reader_child_setup_with(INTERP_CHILD_DEADLINE) {
        return code;
    }
    let mut buf = Vec::new();
    let max = HEADER_MAX + TABLE_CAP + 1;
    if std::io::stdin().lock().take(max as u64).read_to_end(&mut buf).is_err() || buf.is_empty() {
        eprintln!("invalid input");
        return EXIT_BAD_INPUT;
    }
    let Some(nl) = buf.iter().position(|&b| b == b'\n').filter(|&p| p <= HEADER_MAX) else {
        eprintln!("invalid input: no header line");
        return EXIT_BAD_INPUT;
    };
    let Ok(h) = serde_json::from_slice::<Header>(&buf[..nl]) else {
        eprintln!("invalid input: bad header line");
        return EXIT_BAD_INPUT;
    };
    let lim = h.limits.clamp();
    let result = (|| -> Result<RunOutput, String> {
        let table = if h.has_table { Some(decode_table(&buf[nl + 1..])?) } else { None };
        super::run(&h.code, table, &lim)
    })();
    let mut out = std::io::stdout().lock();
    match result {
        Ok(o) => {
            let json = serde_json::json!({ "output": o.output, "result": o.result, "steps": o.steps }).to_string();
            if out.write_all(json.as_bytes()).and_then(|_| out.flush()).is_err() {
                return EXIT_BAD_INPUT;
            }
            0
        }
        Err(msg) => {
            let _ = out.write_all(msg.as_bytes());
            let _ = out.flush();
            EXIT_ERR
        }
    }
}

// ------------------------------------------------------------------------------------------------ the parent

/// The time limit of one run: `INTERP_TIMEOUT`, or `BURITI_TEST_INTERP_TIMEOUT_MS` (tests).
pub fn timeout_from_env() -> Duration {
    if super::plant(13) {
        return Duration::from_secs(3600); // planted: the limit is ignored
    }
    std::env::var("BURITI_TEST_INTERP_TIMEOUT_MS").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis).unwrap_or(INTERP_TIMEOUT)
}

/// `Err` when the table has more than `max` cells.
pub fn check_table(t: &Table, max: usize) -> Result<(), String> {
    let cells = t.rows.saturating_mul(t.cols.len());
    if cells > max {
        return Err(err_table_big(cells, max));
    }
    Ok(())
}

/// Checks and runs a program in a child process. Blocking (the server calls it inside `spawn_blocking`). `table` is what the program may read.
pub fn run_isolated(code: &str, table: Option<&Table>, lim: &Limits) -> Result<RunOutput, String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not locate the executable: {e}"))?;
    run_via(&exe, code, table, lim, timeout_from_env())
}

pub fn run_via(exe: &Path, code: &str, table: Option<&Table>, lim: &Limits, timeout: Duration) -> Result<RunOutput, String> {
    let lim = lim.clamp();
    // 1. the program is checked HERE, before anything starts
    if !super::plant(11) {
        verify::verify_source(code, &lim)?;
    }
    // 2. the table
    let table_bytes = match table {
        Some(t) => {
            check_table(t, MAX_TABLE_CELLS)?;
            Some(encode_table(t, TABLE_CAP)?)
        }
        None => None,
    };
    // 3. the input of the child
    let head = serde_json::to_string(&Header { code: code.to_string(), limits: lim, has_table: table_bytes.is_some() }).map_err(|_| err_crash())?;
    if head.len() > HEADER_MAX {
        return Err(err_refused("the program is too long"));
    }
    let mut input = Vec::with_capacity(head.len() + 1 + table_bytes.as_ref().map(|b| b.len()).unwrap_or(0));
    input.extend_from_slice(head.as_bytes());
    input.push(b'\n');
    if let Some(b) = &table_bytes {
        input.extend_from_slice(b);
    }
    // 4. run it
    outcome(pdf::run_isolated_mem(exe, &[INTERP_CHILD_ARG], &input, timeout, OUT_CAP, CHILD_MEM)?, timeout)
}

/// What the parent makes of the end of the child.
pub fn outcome(end: ChildEnd, timeout: Duration) -> Result<RunOutput, String> {
    match end {
        ChildEnd::TimedOut => Err(err_timeout(timeout)),
        ChildEnd::Capped(_) => Err(err_output(OUT_CAP)),
        ChildEnd::Exited { code: Some(0), out, .. } => {
            let v: serde_json::Value = serde_json::from_slice(&out).map_err(|_| err_crash())?;
            let output = v.get("output").and_then(|x| x.as_str()).ok_or_else(err_crash)?.to_string();
            let result = match v.get("result") {
                Some(serde_json::Value::String(s)) => Some(s.clone()),
                _ => None,
            };
            let steps = v.get("steps").and_then(|x| x.as_u64()).unwrap_or(0);
            Ok(RunOutput { output, result, steps })
        }
        ChildEnd::Exited { code: Some(EXIT_ERR), out, .. } => {
            let m = String::from_utf8_lossy(&out).trim().to_string();
            if m.is_empty() || super::plant(12) {
                Err(err_crash()) // (planted: the coded error of the runner is lost)
            } else {
                Err(m)
            }
        }
        ChildEnd::Exited { code: None, err, .. } if err.starts_with(b"memory limit exceeded") => Err(err_memory("process", CHILD_MEM as usize)),
        ChildEnd::Exited { .. } => Err(err_crash()),
    }
}
