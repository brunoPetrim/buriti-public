//! A small RESTRICTED language for data analysis on a table the user opened in the spreadsheet screen (ROADMAP 88, first slice; A55-INTERP).
//! It is written in Rust inside Buriti: no Python, no C, no crate. A model (or a person) writes a short program; the program is CHECKED
//! against the grammar before anything runs (`verify.rs`), then it runs in a CHILD PROCESS (`child.rs`, the same pattern as the spreadsheet
//! reader, `--interp-run`) with hard limits that the interpreter itself enforces, so a runaway loop or a huge allocation ends only the child.
//!
//! What the language has: variables (`let`, assignment, block scopes), `null`, booleans, integers (64 bit, overflow is an error), floats, strings,
//! lists, maps, `if / else if / else`, `while`, `for x in <list | string | map | range(n)>`, `break`, `continue`, functions (`fn`, top level only,
//! recursion with a depth limit, no access to the variables of the caller), `+ - * / // % == != < <= > >= and or not`, indexing `x[i]`,
//! fields `row.amount` or `row["amount"]`, and the builtin functions of `verify::BUILTINS` (aggregates over lists and columns: `sum mean min max count
//! distinct sort sort_desc sort_by group_by filter pluck join`; table access: `rows cols col columns nrows`; text and numbers).
//! What it does NOT have, on purpose: files, network, processes, environment, time, randomness, `eval`, imports, classes, closures, lambdas.
//! A program can only read the table that was handed to it and print text.
//!
//! Limits (`Limits`, all enforced by the interpreter; the child clamps them to `HARD`): steps (every evaluated node and every item processed by a
//! builtin), live memory in bytes (an estimate over the variables, checked every 4096 steps and whenever 1/4 of the budget was allocated), the size of
//! a single value, output bytes, wall time (a safety net: the program result of a step-limited run is deterministic, the wall limit is not),
//! call depth and code size. A stopped program gives a CODED error (`err_interp_*`) with the limit that was hit.
//!
//! Numbers: table decimals become floats (`f64`), so a long column of money can differ from the exact sum in the 15th digit; floats are printed
//! rounded to 10 decimals. The spreadsheet query language (`crate::sheetq`) keeps exact decimals; this language is for what that one cannot say.
//! Table decimals that are whole numbers become integers.
//!
//! Test hook: `BURITI_PLANT_A55_INTERP=<n>` (test and dev builds only; read ONCE per process). The ids are listed in `tests.rs`.

pub mod api;
pub mod ask;
pub mod child;
pub mod eval;
pub mod lex;
pub mod parse;
pub mod verify;
#[cfg(test)]
mod ask_tests;
#[cfg(test)]
mod tests;

use serde::{Deserialize, Serialize};

use crate::errcode::{coded, coded_owned};

// ------------------------------------------------------------------------------------------------ planted bugs (tests and dev builds only)

#[cfg(any(test, buriti_dev))]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A55_INTERP").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(any(test, buriti_dev)))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ limits

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Limits {
    /// Evaluated nodes plus items processed by builtins.
    pub max_steps: u64,
    /// Estimated live bytes of all variables.
    pub max_mem_bytes: usize,
    /// Estimated bytes of ONE string or list.
    pub max_value_bytes: usize,
    /// Bytes printed (and size of the final result).
    pub max_output_bytes: usize,
    /// Wall time in milliseconds (safety net).
    pub max_wall_ms: u64,
    /// Nested calls of user functions.
    pub max_depth: usize,
    /// Bytes of source code.
    pub max_code_bytes: usize,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_steps: 20_000_000, max_mem_bytes: 64 << 20, max_value_bytes: 8 << 20, max_output_bytes: 256 << 10, max_wall_ms: 10_000, max_depth: 64, max_code_bytes: 16 << 10 }
    }
}

/// The largest limits the child accepts, whatever the header asks for.
pub const HARD: Limits = Limits { max_steps: 100_000_000, max_mem_bytes: 256 << 20, max_value_bytes: 32 << 20, max_output_bytes: 1 << 20, max_wall_ms: 30_000, max_depth: 128, max_code_bytes: 16 << 10 };

impl Limits {
    /// Each limit lowered to the hard ceiling (never raised).
    pub fn clamp(&self) -> Limits {
        Limits {
            max_steps: self.max_steps.min(HARD.max_steps),
            max_mem_bytes: self.max_mem_bytes.min(HARD.max_mem_bytes),
            max_value_bytes: self.max_value_bytes.min(HARD.max_value_bytes),
            max_output_bytes: self.max_output_bytes.min(HARD.max_output_bytes),
            max_wall_ms: self.max_wall_ms.min(HARD.max_wall_ms),
            max_depth: self.max_depth.min(HARD.max_depth),
            max_code_bytes: self.max_code_bytes.min(HARD.max_code_bytes),
        }
    }
}

/// Nodes of one program (statements plus expressions); more is refused before running.
pub const MAX_NODES: usize = 4000;
/// Nesting of blocks, parentheses and lists in the source.
pub const MAX_PARSE_DEPTH: usize = 48;
/// Nesting of lists and maps inside a value.
pub const MAX_NEST: usize = 32;

/// What a program produced.
#[derive(Clone, Debug, PartialEq)]
pub struct RunOutput {
    /// Everything `print` wrote.
    pub output: String,
    /// The value of the last top-level expression statement (None when there is none or it is null).
    pub result: Option<String>,
    pub steps: u64,
}

// ------------------------------------------------------------------------------------------------ messages (codes of the web UI)

pub fn err_syntax(line: u32, why: &str) -> String {
    coded_owned("err_interp_syntax", vec![line.to_string(), why.to_string()], format!("Line {line}: {why}."))
}
pub fn err_refused(why: &str) -> String {
    coded_owned("err_interp_refused", vec![why.to_string()], format!("The program was refused before running: {why}."))
}
pub fn err_runtime(line: u32, why: &str) -> String {
    coded_owned("err_interp_runtime", vec![line.to_string(), why.to_string()], format!("Line {line}: {why}."))
}
pub fn err_steps(n: u64) -> String {
    let n = n.to_string();
    coded("err_interp_steps", &[&n], format!("The program was stopped after {n} steps (it may loop forever)."))
}
pub fn err_memory(kind: &str, bytes: usize) -> String {
    let b = bytes.to_string();
    coded("err_interp_memory", &[kind, &b], format!("The program was stopped: it used too much memory ({kind}, about {b} bytes)."))
}
pub fn err_output(max: usize) -> String {
    let m = max.to_string();
    coded("err_interp_output", &[&m], format!("The program was stopped: it printed more than {m} bytes."))
}
pub fn err_time(ms: u64) -> String {
    let m = ms.to_string();
    coded("err_interp_time", &[&m], format!("The program was stopped after {m} ms."))
}
pub fn err_depth(n: usize) -> String {
    let m = n.to_string();
    coded("err_interp_depth", &[&m], format!("The program was stopped: functions call each other more than {m} levels deep."))
}
pub fn err_crash() -> String {
    coded("err_interp_crash", &[], "The program runner failed while running this program.")
}
pub fn err_timeout(t: std::time::Duration) -> String {
    let secs = t.as_millis().div_ceil(1000).to_string();
    coded("err_interp_timeout", &[&secs], format!("The program took too long (over {secs} s) and was cancelled."))
}
pub fn err_table_big(cells: usize, max: usize) -> String {
    let (c, m) = (cells.to_string(), max.to_string());
    coded("err_interp_table", &[&c, &m], format!("The table has {c} cells; programs can use tables of up to {m} cells."))
}

// ------------------------------------------------------------------------------------------------ running

/// Checks the program (`verify::verify_source`), then runs it in THIS process, in a thread with a large stack. Used by the child and by the tests;
/// the server calls `child::run_isolated` instead. `table` is the data the program can read (`rows()`, `col(..)`, ...).
pub fn run(src: &str, table: Option<crate::sheets::Table>, lim: &Limits) -> Result<RunOutput, String> {
    let lim = lim.clone();
    let src = src.to_string();
    let handle = std::thread::Builder::new()
        .stack_size(48 << 20)
        .spawn(move || {
            // the check runs in the big-stack thread too (a deep tree is walked recursively); nothing is evaluated if it fails
            let prog = verify::verify_source(&src, &lim)?;
            let it = eval::Interp::new(&prog, table.map(std::rc::Rc::new), lim);
            it.run()
        })
        .map_err(|_| err_crash())?;
    handle.join().unwrap_or_else(|_| Err(err_crash()))
}
