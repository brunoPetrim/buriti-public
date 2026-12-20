//! Reading a spreadsheet file in a CHILD PROCESS of Buriti (A25-SHEETCHILD). The bytes of a CSV or XLSX file are untrusted: a workbook is a ZIP
//! with XML inside, a CSV can be hostile too. Like the PDF and DOCX readers (`crate::pdf`, `crate::docx`), the server never parses them itself:
//! it runs this executable again with the internal argument `--sheet-read`, hands the file over on stdin, reads the typed table from stdout and
//! kills the child at the time limit. A panic, an abort or a runaway loop in the reader only ends the child; the server answers with a clear error.
//!
//! Protocol of the child. stdin = ONE JSON line `{"label":..,"sheet":null|text,"header":null|bool}` (at most `HEADER_MAX` bytes), a newline, then the
//! file bytes (at most `MAX_FILE_BYTES`). stdout = the table as JSON (see `encode_table`), or, with exit code `EXIT_ERR`, the coded error text of
//! the reader (`err_sheet_*`, so the screen can translate it). Exit codes: 0 ok, 30 reader error (message on stdout), 31 invalid input,
//! 24 watchdog (the total life of the child ran out, `crate::pdf`); anything else (abort, panic, signal) = the reader crashed.
//!
//! The query itself still runs in the main process, over the table that crossed the boundary. The table crosses as bounded JSON: the readers
//! keep their caps (`Limits`: 100 000 rows, 200 columns, 3 000 000 cells, 64 MB per unpacked XML part, 160 MB all parts) and the encoded table may
//! not be larger than `SHEET_OUT_CAP` (128 MiB); a table that would be larger is refused with `err_sheet_limits` instead of being cut.
//!
//! What this does NOT protect against (same as the PDF child): there is no memory limit on the child process, because there is no portable way
//! to impose one without a new dependency (no `setrlimit` on Windows, no job memory limit is set here); what bounds the memory is the `Limits` above
//! and the output cap. A reader that allocates much before it reaches a limit can still use a lot of RAM for the seconds it lives, but it can no
//! longer take the server down with it. Time is bounded by the parent (`SHEET_TIMEOUT`, then kill) and by the watchdog thread in the child.
//! "The child cannot outlive the parent": the stdin EOF, the watchdog and, where the system allows, `crate::child_guard` (a Windows job object closed
//! with the server, the parent-death signal on Linux; on macOS and other systems only the first two apply).

use std::{
    io::{Read, Write},
    path::Path,
    time::Duration,
};

use serde::Deserialize;

use super::{err_bad, err_empty, err_limits, err_too_big, ColType, Column, Limits, Table, Value, MAX_COLS, MAX_FILE_BYTES, MAX_ROWS};
use crate::{
    errcode::coded,
    pdf::{self, ChildEnd},
};

/// Internal argument that turns the executable into a spreadsheet reader (stdin -> stdout).
pub const SHEET_CHILD_ARG: &str = "--sheet-read";
/// Time the parent waits before it kills the child. Reading is CPU work (a 10 MB workbook can unpack to 160 MB of XML); `BURITI_TEST_SHEET_TIMEOUT_MS` lowers it (tests only).
pub const SHEET_TIMEOUT: Duration = Duration::from_secs(60);
/// Total life of the child, counted by its own watchdog (longer than the parent limit, so the parent normally decides first).
pub const SHEET_CHILD_DEADLINE: Duration = Duration::from_secs(75);
/// Largest encoded table that is accepted (child side and parent side).
pub const SHEET_OUT_CAP: usize = 128 * 1024 * 1024;
/// Longest first line of the input (the label of the file and the name of the sheet).
pub const HEADER_MAX: usize = 64 * 1024;

const EXIT_ERR: i32 = 30;
const EXIT_BAD_INPUT: i32 = 31;

/// Test hook of the PARENT side: `BURITI_PLANT_A25_SHEETCHILD=<n>` (test builds only, list in the decision draft).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A25_SHEETCHILD").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Test hook of the CHILD side (the integration tests run the real binary, which is not a test build): compiled out of release builds (`build.rs`).
#[cfg(buriti_dev)]
fn child_plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A25_SHEETCHILD").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(buriti_dev))]
#[inline(always)]
fn child_plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ messages (codes of the web UI)

pub fn err_read_time(t: Duration) -> String {
    let secs = t.as_millis().div_ceil(1000).to_string();
    coded("err_sheet_readtime", &[&secs], format!("Reading the spreadsheet took too long (over {secs} s) and was cancelled."))
}
pub fn err_crash() -> String {
    coded("err_sheet_crash", &[], "The spreadsheet reader failed while processing this file (it may be corrupted or too complex).")
}

// ------------------------------------------------------------------------------------------------ the table as JSON

fn col_type_from(name: &str) -> Option<ColType> {
    Some(match name {
        "integer" => ColType::Int,
        "decimal" => ColType::Dec,
        "date" => ColType::Date,
        "text" => ColType::Text,
        "boolean" => ColType::Bool,
        _ => return None,
    })
}

fn write_value(out: &mut Vec<u8>, v: &Value) {
    match v {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Value::Text(s) => {
            let _ = serde_json::to_writer(&mut *out, s);
        }
        Value::Date(d) => out.extend_from_slice(d.to_string().as_bytes()),
        // an exact decimal travels as the unscaled integer and the scale, in a one-element array so it cannot be taken for text
        Value::Num(d) => out.extend_from_slice(format!("[\"{}:{}\"]", d.v, d.s).as_bytes()),
    }
}

/// The table as compact JSON: `{"label","sheet","sheets","header","rows","first_row","cols":[[name,type]..],"data":[[value..]..]}`, `data` by column.
/// Values: `null`, `true`/`false`, a JSON string (text), an integer (a date, days since 1970-01-01), `["<unscaled>:<scale>"]` (a decimal).
/// `Err` when the encoding would pass `cap` bytes.
pub fn encode_table(t: &Table, cap: usize) -> Result<Vec<u8>, String> {
    let too_big = || err_limits(&format!("the table is larger than {} MB once read", cap / (1024 * 1024)));
    let mut out: Vec<u8> = Vec::with_capacity(1 << 16);
    let head = serde_json::json!({
        "label": t.label, "sheet": t.sheet, "sheets": t.sheets, "header": t.header, "rows": t.rows, "first_row": t.first_row,
        "cols": t.cols.iter().map(|c| serde_json::json!([c.name, c.ty.name()])).collect::<Vec<_>>(),
    });
    let head = head.to_string();
    // reopen the object: everything but the closing brace, then the data
    out.extend_from_slice(&head.as_bytes()[..head.len() - 1]);
    out.extend_from_slice(b",\"data\":[");
    for (ci, col) in t.data.iter().enumerate() {
        if ci > 0 {
            out.push(b',');
        }
        out.push(b'[');
        for (ri, v) in col.iter().enumerate() {
            if ri > 0 {
                out.push(b',');
            }
            write_value(&mut out, v);
            if out.len() > cap {
                return Err(too_big());
            }
        }
        out.push(b']');
    }
    out.extend_from_slice(b"]}");
    if out.len() > cap {
        return Err(too_big());
    }
    Ok(out)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum WireVal {
    Null(()),
    Bool(bool),
    Int(i32),
    Str(String),
    Num((String,)),
}

#[derive(Deserialize)]
struct Wire {
    label: String,
    sheet: String,
    sheets: Vec<String>,
    header: bool,
    rows: usize,
    first_row: usize,
    cols: Vec<(String, String)>,
    data: Vec<Vec<WireVal>>,
}

/// Reads what `encode_table` wrote. The parent does not trust the child: the shape is checked (columns, rows, known types, the caps of the readers).
pub fn decode_table(bytes: &[u8]) -> Result<Table, String> {
    let bad = |why: &str| err_bad(&format!("the reader returned a table that cannot be used ({why})"));
    let w: Wire = serde_json::from_slice(bytes).map_err(|_| bad("not valid JSON"))?;
    if w.cols.is_empty() || w.cols.len() > MAX_COLS || w.rows == 0 || w.rows > MAX_ROWS || w.data.len() != w.cols.len() {
        return Err(bad("the number of columns or rows"));
    }
    let mut cols = Vec::with_capacity(w.cols.len());
    for (name, ty) in &w.cols {
        cols.push(Column { name: name.clone(), ty: col_type_from(ty).ok_or_else(|| bad("a column type"))? });
    }
    let mut data = Vec::with_capacity(w.data.len());
    for col in w.data {
        if col.len() != w.rows && !plant(4) {
            return Err(bad("a column has a different number of rows"));
        }
        let mut cells = Vec::with_capacity(col.len());
        for v in col {
            cells.push(match v {
                WireVal::Null(()) => Value::Null,
                WireVal::Bool(b) => Value::Bool(b),
                WireVal::Int(d) => Value::Date(d),
                WireVal::Str(s) => Value::Text(s),
                WireVal::Num((s,)) => {
                    let (v, sc) = s.split_once(':').ok_or_else(|| bad("a number"))?;
                    let (v, sc) = (v.parse::<i128>().map_err(|_| bad("a number"))?, sc.parse::<u8>().map_err(|_| bad("a number"))?);
                    Value::Num(super::dec::Dec { v, s: sc })
                }
            });
        }
        data.push(cells);
    }
    Ok(Table { label: w.label, sheet: w.sheet, sheets: w.sheets, header: w.header, cols, data, rows: w.rows, first_row: w.first_row })
}

// ------------------------------------------------------------------------------------------------ the child (runs in the child process)

#[derive(Deserialize)]
struct Header {
    label: String,
    sheet: Option<String>,
    header: Option<bool>,
}

/// Body of the child process (`buriti --sheet-read`): returns the exit code.
pub fn child_main() -> i32 {
    if let Some(code) = pdf::reader_child_setup_with(SHEET_CHILD_DEADLINE) {
        return code;
    }
    let mut buf = Vec::new();
    let max = MAX_FILE_BYTES + HEADER_MAX + 1;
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
    let mut lim = Limits::default();
    if child_plant(6) {
        lim.max_rows = 1 << 40; // planted: the row cap of the reader is gone
        lim.max_cells = 1 << 40;
    }
    let result = super::open(&buf[nl + 1..], &h.label, h.sheet.as_deref(), h.header, &lim).and_then(|t| encode_table(&t, SHEET_OUT_CAP));
    let mut out = std::io::stdout().lock();
    match result {
        Ok(json) => {
            if out.write_all(&json).and_then(|_| out.flush()).is_err() {
                return EXIT_BAD_INPUT;
            }
            0
        }
        Err(msg) => {
            let _ = out.write_all(msg.as_bytes());
            let _ = out.flush();
            if child_plant(7) {
                0 // planted: a failure that exits like a success
            } else {
                EXIT_ERR
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ the parent (runs in the server)

/// The time limit of one read: `SHEET_TIMEOUT`, or `BURITI_TEST_SHEET_TIMEOUT_MS` (tests).
pub fn timeout_from_env() -> Duration {
    if plant(5) {
        return Duration::from_secs(3600); // planted: the limit is ignored
    }
    std::env::var("BURITI_TEST_SHEET_TIMEOUT_MS").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis).unwrap_or(SHEET_TIMEOUT)
}

/// Reads a CSV or XLSX file in a child process and returns the typed table. Blocking (the server calls it inside `spawn_blocking`).
/// Same result and same errors as `super::open`, plus `err_sheet_readtime` and `err_sheet_crash`.
pub fn open_isolated(bytes: &[u8], label: &str, sheet: Option<&str>, header: Option<bool>) -> Result<Table, String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not locate the executable: {e}"))?;
    open_via(&exe, bytes, label, sheet, header, timeout_from_env())
}

pub fn open_via(exe: &Path, bytes: &[u8], label: &str, sheet: Option<&str>, header: Option<bool>, timeout: Duration) -> Result<Table, String> {
    if bytes.len() > MAX_FILE_BYTES {
        return Err(err_too_big());
    }
    if bytes.is_empty() {
        return Err(err_empty());
    }
    let label: String = label.chars().filter(|c| !c.is_control()).take(120).collect();
    let head = serde_json::json!({ "label": label, "sheet": sheet, "header": header }).to_string();
    if head.len() > HEADER_MAX {
        return Err(err_bad("the name of the sheet is too long"));
    }
    let mut input = Vec::with_capacity(head.len() + 1 + bytes.len());
    input.extend_from_slice(head.as_bytes());
    input.push(b'\n');
    input.extend_from_slice(bytes);
    outcome(pdf::run_isolated_capped(exe, SHEET_CHILD_ARG, &input, timeout, SHEET_OUT_CAP)?, timeout)
}

/// What the parent makes of the end of the child.
pub fn outcome(end: ChildEnd, timeout: Duration) -> Result<Table, String> {
    match end {
        ChildEnd::TimedOut if plant(1) => Err(err_crash()), // planted: a timeout is reported as a crash
        ChildEnd::TimedOut => Err(err_read_time(timeout)),
        // the encoded table reached the cap: it is cut, so it cannot be used (never read half a table)
        ChildEnd::Capped(_) if plant(3) => Err(err_crash()),
        ChildEnd::Capped(_) => Err(err_limits(&format!("the table is larger than {} MB once read", SHEET_OUT_CAP / (1024 * 1024)))),
        ChildEnd::Exited { code: Some(0), out, .. } => decode_table(&out),
        ChildEnd::Exited { code: Some(EXIT_ERR), out, .. } => {
            let m = String::from_utf8_lossy(&out).trim().to_string();
            if m.is_empty() || plant(2) {
                Err(err_crash()) // (planted: the error text of the reader is lost)
            } else {
                Err(m)
            }
        }
        ChildEnd::Exited { code: Some(EXIT_BAD_INPUT), err, .. } => {
            let m = String::from_utf8_lossy(&err).trim().to_string();
            Err(if m.is_empty() { "unknown failure".to_string() } else { m })
        }
        ChildEnd::Exited { .. } => Err(err_crash()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errcode::code_of;

    fn code(e: &str) -> String {
        code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
    }

    fn sample() -> Table {
        let csv = "id,name,amount,when,ok,note\n1,\"Ann \"\"A\"\" \u{e7}\",10.10,2024-01-05,true,\"two\nlines\"\n2,Bob,-0.20,2024-02-03,false,\n3,Cy,,2024-03-01,true,x\u{1F600}\n";
        super::super::open(csv.as_bytes(), "t.csv", None, None, &Limits::default()).unwrap()
    }

    #[test]
    fn the_table_survives_the_trip() {
        let t = sample();
        let back = decode_table(&encode_table(&t, SHEET_OUT_CAP).unwrap()).unwrap();
        assert_eq!((back.label.as_str(), back.sheet.as_str(), back.header, back.rows, back.first_row), (t.label.as_str(), t.sheet.as_str(), t.header, t.rows, t.first_row));
        assert_eq!(back.sheets, t.sheets);
        assert_eq!(back.cols.len(), t.cols.len());
        for (a, b) in back.cols.iter().zip(&t.cols) {
            assert_eq!((a.name.as_str(), a.ty), (b.name.as_str(), b.ty));
        }
        for c in 0..t.cols.len() {
            for r in 0..t.rows {
                let (x, y) = (back.cell(c, r), t.cell(c, r));
                assert_eq!(x, y, "cell {c},{r}");
                // the exact scale too (PartialEq on a decimal compares the value only)
                if let (Value::Num(a), Value::Num(b)) = (x, y) {
                    assert_eq!((a.v, a.s), (b.v, b.s), "scale of cell {c},{r}");
                }
                assert_eq!(x.show(), y.show());
            }
        }
        // the table has every kind of value, so the test cannot pass by accident
        let kinds: Vec<&str> = t.data.iter().flatten().map(|v| match v { Value::Null => "null", Value::Num(_) => "num", Value::Date(_) => "date", Value::Text(_) => "text", Value::Bool(_) => "bool" }).collect();
        for k in ["null", "num", "date", "text"] {
            assert!(kinds.contains(&k), "{k}");
        }
    }

    #[test]
    fn a_table_over_the_cap_is_refused_not_cut() {
        let t = sample();
        let e = encode_table(&t, 40).unwrap_err();
        assert_eq!(code(&e), "err_sheet_limits");
    }

    #[test]
    fn a_table_that_cannot_be_used_is_refused() {
        let good = String::from_utf8(encode_table(&sample(), SHEET_OUT_CAP).unwrap()).unwrap();
        assert!(decode_table(good.as_bytes()).is_ok());
        // a column with a missing row
        let mut long = serde_json::from_str::<serde_json::Value>(&good).unwrap();
        long["data"][1].as_array_mut().unwrap().push(serde_json::Value::Null);
        assert_eq!(code(&decode_table(long.to_string().as_bytes()).unwrap_err()), "err_sheet_bad", "long column");
        let mut short = serde_json::from_str::<serde_json::Value>(&good).unwrap();
        short["data"][0].as_array_mut().unwrap().pop();
        assert_eq!(code(&decode_table(short.to_string().as_bytes()).unwrap_err()), "err_sheet_bad", "short column");
        // not JSON, an unknown type, a bad decimal, zero rows
        assert_eq!(code(&decode_table(b"not json").unwrap_err()), "err_sheet_bad");
        let mut ty = serde_json::from_str::<serde_json::Value>(&good).unwrap();
        ty["cols"][0][1] = "blob".into();
        assert_eq!(code(&decode_table(ty.to_string().as_bytes()).unwrap_err()), "err_sheet_bad", "type");
        let mut dec = serde_json::from_str::<serde_json::Value>(&good).unwrap();
        dec["data"][2][0] = serde_json::json!(["12x:2"]);
        assert_eq!(code(&decode_table(dec.to_string().as_bytes()).unwrap_err()), "err_sheet_bad", "decimal");
        let mut zero = serde_json::from_str::<serde_json::Value>(&good).unwrap();
        zero["rows"] = 0.into();
        assert_eq!(code(&decode_table(zero.to_string().as_bytes()).unwrap_err()), "err_sheet_bad", "zero rows");
    }

    #[test]
    fn the_parent_tells_every_end_of_the_child_apart() {
        let t = Duration::from_millis(1500);
        let e = outcome(ChildEnd::TimedOut, t).unwrap_err();
        assert_eq!(code(&e), "err_sheet_readtime");
        assert_eq!(crate::errcode::parse(&e).unwrap().1, vec!["2"]);
        assert_eq!(crate::errcode::english(&e), "Reading the spreadsheet took too long (over 2 s) and was cancelled.");
        // the output cap: an error, never half a table
        assert_eq!(code(&outcome(ChildEnd::Capped(b"{\"label\":".to_vec()), t).unwrap_err()), "err_sheet_limits");
        // the text of a reader error arrives intact, with its code and arguments
        let msg = err_limits("more than 100000 rows");
        let e = outcome(ChildEnd::Exited { code: Some(EXIT_ERR), out: msg.clone().into_bytes(), err: vec![] }, t).unwrap_err();
        assert_eq!(e, msg);
        let e = outcome(ChildEnd::Exited { code: Some(EXIT_ERR), out: err_bad("x").into_bytes(), err: vec![] }, t).unwrap_err();
        assert_eq!(crate::errcode::parse(&e).unwrap().1, vec!["x"]);
        // crashes: abort, signal, the watchdog, a success with junk
        for code_ in [None, Some(24), Some(134), Some(-1073741819)] {
            assert_eq!(code(&outcome(ChildEnd::Exited { code: code_, out: vec![], err: vec![] }, t).unwrap_err()), "err_sheet_crash", "{code_:?}");
        }
        assert_eq!(code(&outcome(ChildEnd::Exited { code: Some(0), out: b"junk".to_vec(), err: vec![] }, t).unwrap_err()), "err_sheet_bad");
        // a good answer
        let ok = outcome(ChildEnd::Exited { code: Some(0), out: encode_table(&sample(), SHEET_OUT_CAP).unwrap(), err: vec![] }, t).unwrap();
        assert_eq!(ok.rows, 3);
    }

    #[test]
    fn the_time_limit_is_the_documented_one_unless_a_test_lowers_it() {
        // the variable is only set by tests of this module; when it is not set the limit is the constant
        if std::env::var_os("BURITI_TEST_SHEET_TIMEOUT_MS").is_none() {
            assert_eq!(timeout_from_env(), SHEET_TIMEOUT);
        }
        assert!(SHEET_TIMEOUT < SHEET_CHILD_DEADLINE, "the parent decides first");
        assert!(SHEET_TIMEOUT <= Duration::from_secs(120));
    }

    #[test]
    fn the_parent_checks_before_it_starts_a_child() {
        let nowhere = Path::new("no-such-executable-for-the-sheet-test");
        assert_eq!(code(&open_via(nowhere, b"", "e.csv", None, None, SHEET_TIMEOUT).unwrap_err()), "err_sheet_empty");
        let big = vec![b'a'; MAX_FILE_BYTES + 1];
        assert_eq!(code(&open_via(nowhere, &big, "b.csv", None, None, SHEET_TIMEOUT).unwrap_err()), "err_sheet_big");
        // with a good file the (missing) program is what fails, not the checks
        let e = open_via(nowhere, b"a,b\n1,2\n", "g.csv", None, None, SHEET_TIMEOUT).unwrap_err();
        assert!(e.contains("could not start the file reader"), "{e}");
    }
}
