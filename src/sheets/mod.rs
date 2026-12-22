//! Spreadsheet questions in plain language (A24-SHEETS, ROADMAP item 25). A CSV or XLSX file is read into a typed table; a question becomes ONE
//! read-only query in a small JSON language (`crate::sheetq`) that the model writes under a grammar, the program checks it, runs it ITSELF over
//! the table with exact decimals, and shows the answer together with the query in plain words and the rows it used. The model never sees the
//! whole file (the column names, the types and three sample rows only) and never computes anything: the numbers come from the program.
//!
//! - `csv.rs`, `xlsx.rs` (+ `xml.rs`): the readers. `table.rs`: the typed table. `dec.rs`: exact decimals and dates.
//! - `crate::sheetq`: the query language, its checker and its executor (pure, no model).
//! - `repair.rs`: meaning-preserving repairs of a refused query (a column read loosely, an `order_by` that points at the select item that was meant).
//! - `ask.rs`: the prompt, the schema of the language for the constrained decoding, the retry, the template answer (behind a `Model` trait so
//!   the tests use a scripted fake).
//! - `api.rs`: `POST /api/sheets/open`, `POST /api/sheets/ask`, `GET /api/sheets/table` (the tables live in memory, never on disk).
//!
//! Not supported (and said so): old `.xls`, password-protected workbooks, formulas that were not cached by the program that saved the file,
//! merged cells (only the top left cell holds the value), pivot tables, several tables on one sheet, a title above the table (the first non-empty row
//! is the header or the first record).

pub mod api;
pub mod ask;
pub mod child;
pub mod csv;
pub mod dec;
pub mod repair;
pub mod semantic;
pub mod table;
pub mod xlsx;
pub mod xml;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_a34;

use std::sync::{Arc, Mutex};

use crate::errcode::{coded, coded_owned};
pub use table::{Cell, ColType, Column, Table, Value};

/// Largest file that is opened.
pub const MAX_FILE_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_ROWS: usize = 100_000;
pub const MAX_COLS: usize = 200;
/// Rows times columns of the table.
pub const MAX_CELLS: usize = 3_000_000;
/// Tables kept in memory at the same time (the oldest goes first).
pub const MAX_TABLES: usize = 4;

/// Test hook: `BURITI_PLANT_A24_SHEETS=<n>` switches on planted bug `n` (only in test builds; list in the decision draft).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A24_SHEETS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Test hook of round a34: `BURITI_PLANT_A34_SHEETS=<n>` switches on planted bug `n` of `semantic.rs` and the flow in `ask.rs` (only in test builds).
#[cfg(test)]
pub(crate) fn plant34(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A34_SHEETS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant34(_n: u32) -> bool {
    false
}

#[derive(Clone, Debug)]
pub struct Limits {
    pub max_rows: usize,
    pub max_cols: usize,
    pub max_cells: usize,
    pub max_entries: usize,
    /// One unpacked part of the workbook.
    pub max_xml: u64,
    /// All unpacked parts together.
    pub max_xml_total: u64,
    pub max_strings: usize,
    /// Bytes of text held by the text cells of a workbook (a shared string is copied into every cell that uses it).
    pub max_text: u64,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { max_rows: MAX_ROWS, max_cols: MAX_COLS, max_cells: MAX_CELLS, max_entries: 10_000, max_xml: 64 * 1024 * 1024, max_xml_total: 160 * 1024 * 1024, max_strings: 2_000_000, max_text: 64 * 1024 * 1024 }
    }
}

// ------------------------------------------------------------------------------------------------ messages (codes of the web UI)

pub fn err_too_big() -> String {
    let mb = (MAX_FILE_BYTES / (1024 * 1024)).to_string();
    coded("err_sheet_big", &[&mb], format!("The file is larger than {mb} MB."))
}
pub fn err_xls() -> String {
    coded("err_sheet_xls", &[], "Old .xls files and password-protected workbooks are not supported; save the sheet as an unprotected .xlsx or as .csv.")
}
pub fn err_bad(why: &str) -> String {
    coded_owned("err_sheet_bad", vec![why.to_string()], format!("The spreadsheet could not be read: {why}."))
}
pub fn err_empty() -> String {
    coded("err_sheet_empty", &[], "The sheet has no data rows.")
}
pub fn err_limits(why: &str) -> String {
    coded_owned("err_sheet_limits", vec![why.to_string()], format!("The spreadsheet is too large to read: {why}."))
}
pub fn err_no_sheet(name: &str) -> String {
    coded_owned("err_sheet_nosheet", vec![name.to_string()], format!("There is no sheet called {name}."))
}
pub fn err_unknown_table() -> String {
    coded("err_sheet_unknown", &[], "That spreadsheet is no longer open; open the file again.")
}

// ------------------------------------------------------------------------------------------------ opening

/// Reads the bytes of a CSV or XLSX file into a typed table. The kind is found from the content (a zip is a workbook; the OLE signature of an
/// old `.xls` is refused; anything else is read as delimited text). `sheet` picks a sheet of a workbook; `header` forces the choice of a header row.
pub fn open(bytes: &[u8], label: &str, sheet: Option<&str>, header: Option<bool>, lim: &Limits) -> Result<Table, String> {
    if bytes.len() > MAX_FILE_BYTES {
        return Err(err_too_big());
    }
    if bytes.is_empty() {
        return Err(err_empty());
    }
    let label: String = label.chars().filter(|c| !c.is_control()).take(120).collect();
    if bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0]) && !plant(21) {
        return Err(err_xls());
    }
    if bytes.starts_with(b"PK") {
        let (grid, chosen, names) = xlsx::read(bytes, sheet, lim)?;
        return table::build(grid, header, &label, &chosen, names);
    }
    let grid = csv::read(bytes, lim.max_rows, lim.max_cols).map_err(|e| match e {
        csv::CsvErr::OpenQuote => err_bad("a quoted field is never closed"),
        csv::CsvErr::TooManyRows => err_limits(&format!("more than {} rows", lim.max_rows)),
        csv::CsvErr::TooWide => err_limits(&format!("more than {} columns", lim.max_cols)),
        csv::CsvErr::FieldTooLong => err_limits("a field is longer than 1 MB"),
    })?;
    table::build(grid, header, &label, "", Vec::new())
}

// ------------------------------------------------------------------------------------------------ the tables in memory

type Entry = (String, Arc<Table>);
static STORE: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// Keeps a table and returns its id (random, 32 hex digits). Only `MAX_TABLES` tables are kept; the oldest is dropped.
pub fn store_put(t: Table) -> String {
    let mut id = [0u8; 16];
    let _ = getrandom::fill(&mut id);
    let id: String = id.iter().map(|b| format!("{b:02x}")).collect();
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    s.push((id.clone(), Arc::new(t)));
    while s.len() > MAX_TABLES {
        s.remove(0);
    }
    id
}

pub fn store_get(id: &str) -> Option<Arc<Table>> {
    let s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    s.iter().find(|(k, _)| k == id).map(|(_, t)| t.clone())
}

pub fn store_drop(id: &str) {
    STORE.lock().unwrap_or_else(|e| e.into_inner()).retain(|(k, _)| k != id);
}
