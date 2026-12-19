//! Tests of the spreadsheet questions (A24-SHEETS): the readers, the typed table, exact decimals and dates, the query language (checker and
//! executor, hand-computed results), the caps and refusals, and the whole question flow with a scripted fake model.
//!
//! Planted bugs: `BURITI_PLANT_A24_SHEETS=<n>` (read only under `cfg(test)`); each one must make the test named next to it fail.
//!  1 sum goes through a float                      -> decimal_sum_is_exact
//!  2 average cut to the decimals of the data       -> average_keeps_four_decimals
//!  3 groups told apart by raw text                 -> groups_ignore_case
//!  4 order_by desc not reversed                    -> top_k_orders_descending
//!  5 `or` behaves like `and`                       -> or_and_not_conditions
//!  6 median of an even count takes the lower one   -> median_of_even_count
//!  7 scan cap not enforced                         -> scan_cap_refuses
//!  8 unknown keys of the query are accepted        -> checker_refuses_what_is_outside_the_language
//!  9 no second try after a refused query           -> flow_retries_once_with_the_refusal
//! 11 the prompt carries more than three sample rows -> prompt_has_the_schema_and_three_rows_only
//! 12 one used row lost                             -> flow_answers_with_the_query_the_rows_and_the_count
//! 13 a line break inside quotes ends the record    -> csv_quotes_embedded_newlines
//! 14 text comparison keeps the case                -> text_comparison_ignores_case
//! 15 `between` leaves the upper end out            -> between_is_inclusive
//! 16 the delimiter is always the comma             -> csv_sniffs_the_delimiter
//! 17 serial date one day late                      -> xlsx_reads_types_and_dates
//! 18 the first row is always a header              -> header_is_detected
//! 19 ids with a leading zero become numbers        -> typing_keeps_ids_and_reads_numbers_and_dates
//! 20 the unpacked size is not capped               -> xlsx_caps_the_unpacked_size
//! 21 the old .xls signature is not refused         -> old_xls_is_refused
//! 22 the row cap of the CSV is not enforced        -> csv_caps_rows
//! 23 rounding cuts the digit                       -> decimal_arithmetic
//! 24 weekday one off                               -> dates_calendar
//! 26 15 significant digits not applied             -> decimal_stored_numbers
//! 27 the grammar allows a function outside the language -> grammar_accepts_the_language_only
//! Not planted (equivalent or only a message): the texts of the plain-words lines, the eviction of old tables, `answer_text` wording.

use std::{
    io::{Cursor, Write},
    sync::{Arc, Mutex},
};

use async_trait::async_trait;
use serde_json::{json, Value as J};
use zip::write::SimpleFileOptions;

use super::{
    ask::{self, Model},
    dec,
    dec::Dec,
    open, store_drop, store_get, store_put,
    table::{self, ColType, DateOrder, NumMode, Table, Value},
    xlsx, Limits, MAX_FILE_BYTES, MAX_TABLES,
};
use crate::{
    errcode::code_of,
    grammar::Grammar,
    sheetq::{self, Output, RunLimits},
};

// ------------------------------------------------------------------------------------------------ helpers

fn lim() -> Limits {
    Limits::default()
}

fn csv_table(text: &str) -> Table {
    open(text.as_bytes(), "t.csv", None, None, &lim()).unwrap()
}

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

const SALES: &str = "Date,Region,Product,Amount,Qty\n2024-01-05,North,Apple,10.10,2\n2024-01-17,south,Pear,20.20,1\n2024-02-03,North,Pear,0.10,5\n2024-02-20,South,Apple,0.20,4\n2024-03-01,north,Apple,5.00,\n";

fn sales() -> Table {
    csv_table(SALES)
}

fn run_q(t: &Table, j: J) -> Output {
    let q = sheetq::check(&j, t).unwrap_or_else(|e| panic!("the query was refused: {e}"));
    sheetq::run(&q, t, &RunLimits::default()).unwrap_or_else(|e| panic!("the query failed: {e}"))
}

fn refused(t: &Table, j: J) -> String {
    match sheetq::check(&j, t) {
        Ok(_) => panic!("the query should have been refused: {j}"),
        Err(e) => e,
    }
}

fn cell(o: &Output, r: usize, c: usize) -> String {
    o.rows[r][c].show()
}

fn col(n: &str) -> J {
    json!({"col": n})
}

fn zip_of(entries: &[(&str, String)]) -> Vec<u8> {
    let mut z = zip::ZipWriter::new(Cursor::new(Vec::new()));
    for (name, data) in entries {
        z.start_file(*name, SimpleFileOptions::default()).unwrap();
        z.write_all(data.as_bytes()).unwrap();
    }
    z.finish().unwrap().into_inner()
}

const NS: &str = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const REL_NS: &str = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";

fn workbook_parts(sheet1: &str, sheet2: &str, date1904: bool) -> Vec<(&'static str, String)> {
    let wb = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><workbook xmlns=\"{NS}\" xmlns:r=\"{REL_NS}\"><workbookPr{}/><sheets><sheet name=\"Sales\" sheetId=\"1\" r:id=\"rId1\"/><sheet name=\"Hidden\" sheetId=\"2\" state=\"hidden\" r:id=\"rId2\"/></sheets></workbook>",
        if date1904 { " date1904=\"1\"" } else { "" }
    );
    let rels = format!(
        "<?xml version=\"1.0\"?><Relationships xmlns=\"http://schemas.openxmlformats.org/package/2006/relationships\"><Relationship Id=\"rId1\" Type=\"{REL_NS}/worksheet\" Target=\"worksheets/sheet1.xml\"/><Relationship Id=\"rId2\" Type=\"{REL_NS}/worksheet\" Target=\"/xl/worksheets/sheet2.xml\"/><Relationship Id=\"rId3\" Type=\"{REL_NS}/styles\" Target=\"styles.xml\"/></Relationships>"
    );
    // string 5 has an entity, string 6 has a phonetic part that must not be read
    let sst = format!(
        "<?xml version=\"1.0\"?><sst xmlns=\"{NS}\" count=\"7\" uniqueCount=\"7\"><si><t>Date</t></si><si><t>Item</t></si><si><t>Price</t></si><si><t>Done</t></si><si><t>Pen</t></si><si><t>Ink &amp; Co</t></si><si><r><t>Kana</t></r><rPh sb=\"0\" eb=\"1\"><t>PHONETIC</t></rPh></si></sst>"
    );
    // the cellStyleXfs entry (format 14) must not shift the cell styles: style 1 is format 14, style 2 is the custom date format
    let styles = format!(
        "<?xml version=\"1.0\"?><styleSheet xmlns=\"{NS}\"><numFmts count=\"1\"><numFmt numFmtId=\"164\" formatCode=\"yyyy\\-mm\\-dd\"/></numFmts><cellStyleXfs count=\"1\"><xf numFmtId=\"14\"/></cellStyleXfs><cellXfs count=\"3\"><xf numFmtId=\"0\"/><xf numFmtId=\"14\"/><xf numFmtId=\"164\"/></cellXfs></styleSheet>"
    );
    vec![
        ("[Content_Types].xml", "<Types/>".to_string()),
        ("xl/workbook.xml", wb),
        ("xl/_rels/workbook.xml.rels", rels),
        ("xl/sharedStrings.xml", sst),
        ("xl/styles.xml", styles),
        ("xl/worksheets/sheet1.xml", format!("<?xml version=\"1.0\"?><worksheet xmlns=\"{NS}\"><sheetData>{sheet1}</sheetData></worksheet>")),
        ("xl/worksheets/sheet2.xml", format!("<?xml version=\"1.0\"?><worksheet xmlns=\"{NS}\"><sheetData>{sheet2}</sheetData></worksheet>")),
    ]
}

const SHEET1: &str = "<row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c><c r=\"B1\" t=\"s\"><v>1</v></c><c r=\"C1\" t=\"s\"><v>2</v></c><c r=\"D1\" t=\"s\"><v>3</v></c></row>\
<row r=\"2\"><c r=\"A2\" s=\"1\"><v>45000</v></c><c r=\"B2\" t=\"s\"><v>4</v></c><c r=\"C2\"><v>0.30000000000000004</v></c><c r=\"D2\" t=\"b\"><v>1</v></c></row>\
<row r=\"3\"><c r=\"A3\" s=\"2\"><v>45001</v></c><c r=\"B3\" t=\"inlineStr\"><is><t>Cap</t></is></c><c r=\"C3\"><f>C2*2</f><v>0.6</v></c><c r=\"D3\" t=\"b\"><v>0</v></c></row>\
<row r=\"4\"><c r=\"A4\" s=\"1\"><v>45002</v></c><c r=\"B4\" t=\"s\"><v>5</v></c><c r=\"C4\"><v>1.5E-1</v></c><c r=\"D4\" t=\"b\"><v>1</v></c></row>\
<row r=\"6\"><c r=\"A6\" t=\"e\"><v>#DIV/0!</v></c><c r=\"B6\" t=\"str\"><v>formula text</v></c></row>";

const SHEET2: &str = "<row r=\"1\"><c r=\"A1\" t=\"s\"><v>1</v></c><c r=\"B1\" t=\"s\"><v>2</v></c></row><row r=\"2\"><c r=\"A2\" t=\"s\"><v>4</v></c><c r=\"B2\"><v>7</v></c></row><row r=\"3\"><c r=\"A3\" t=\"s\"><v>6</v></c></row>";

fn xlsx_bytes() -> Vec<u8> {
    zip_of(&workbook_parts(SHEET1, SHEET2, false))
}

// ------------------------------------------------------------------------------------------------ decimals and dates

#[test]
fn decimal_arithmetic() {
    let d = |s: &str| Dec::parse(s).unwrap();
    assert_eq!(d("12.50").to_string(), "12.50");
    assert_eq!(d("-0.05").to_string(), "-0.05");
    assert_eq!(d(".5").to_string(), "0.5");
    assert_eq!(d("5.").to_string(), "5");
    assert!(Dec::parse("1e3").is_none() && Dec::parse("abc").is_none() && Dec::parse("").is_none() && Dec::parse("1.2.3").is_none());
    assert_eq!(d("0.1").add(d("0.2")).unwrap().to_string(), "0.3");
    assert_eq!(d("1.10").add(Dec::int(2)).unwrap().to_string(), "3.10");
    assert_eq!(d("1.5").mul(d("1.5")).unwrap().to_string(), "2.25");
    assert_eq!(Dec::int(1).div(Dec::int(3)).unwrap().to_string(), "0.333333");
    assert_eq!(Dec::int(10).div(Dec::int(4)).unwrap().to_string(), "2.5");
    assert!(Dec::int(1).div(Dec::int(0)).is_none());
    assert_eq!(d("2.345").round_to(2).unwrap().to_string(), "2.35");
    assert_eq!(d("-2.345").round_to(2).unwrap().to_string(), "-2.35");
    assert_eq!(d("2.5").round_to(0).unwrap().to_string(), "3");
    assert!(Dec { v: i128::MAX, s: 0 }.add(Dec::int(1)).is_none(), "an overflow is an error, never a wrong number");
    assert!(d("1.50") == d("1.5") && d("2") != d("2.01"));
    assert_eq!(d("1.50").canon(), "1.5");
}

#[test]
fn decimal_stored_numbers() {
    // what a spreadsheet stores is shown with 15 significant digits
    assert_eq!(Dec::parse_stored("0.30000000000000004").unwrap().to_string(), "0.3");
    assert_eq!(Dec::parse_stored("1.5E-1").unwrap().to_string(), "0.15");
    assert_eq!(Dec::parse_stored("1E3").unwrap().to_string(), "1000");
    assert_eq!(Dec::parse_stored("-2.5e0").unwrap().to_string(), "-2.5");
    assert_eq!(Dec::parse_stored("12345678901234567890").unwrap().to_string(), "12345678901234600000");
    assert_eq!(Dec::parse_stored("0").unwrap().to_string(), "0");
    assert_eq!(Dec::parse_stored("45000").unwrap().to_string(), "45000");
    assert!(Dec::parse_stored("NaN").is_none() && Dec::parse_stored("1e999").is_none());
}

#[test]
fn dates_calendar() {
    assert_eq!(dec::days_from_civil(1970, 1, 1), Some(0));
    assert_eq!(dec::days_from_civil(2000, 3, 1), Some(11017));
    assert_eq!(dec::civil_from_days(11017), (2000, 3, 1));
    assert_eq!(dec::civil_from_days(-1), (1969, 12, 31));
    assert!(dec::days_from_civil(2023, 2, 29).is_none() && dec::days_from_civil(2024, 2, 29).is_some() && dec::days_from_civil(2023, 13, 1).is_none());
    assert!(dec::days_from_civil(1900, 2, 29).is_none(), "1900 is not a leap year");
    assert_eq!(dec::iso(0), "1970-01-01");
    assert_eq!(dec::weekday(0), 4, "1970-01-01 was a Thursday");
    assert_eq!(dec::weekday(dec::days_from_civil(2024, 3, 31).unwrap()), 7, "2024-03-31 was a Sunday");
    for y in [1600, 1900, 1999, 2000, 2024, 9999] {
        for (m, d) in [(1, 1), (2, 28), (3, 1), (12, 31)] {
            let n = dec::days_from_civil(y, m, d).unwrap();
            assert_eq!(dec::civil_from_days(n), (y, m, d));
        }
    }
}

// ------------------------------------------------------------------------------------------------ csv

#[test]
fn csv_quotes_embedded_newlines() {
    let t = csv_table("a,b\r\n\"x,y\",\"line1\nline2\"\r\n\"he said \"\"hi\"\"\",3\r\n");
    assert_eq!(t.rows, 2);
    assert_eq!(t.cols.len(), 2);
    assert_eq!(t.data[0][0], Value::Text("x,y".into()));
    assert_eq!(t.data[1][0], Value::Text("line1\nline2".into()));
    assert_eq!(t.data[0][1], Value::Text("he said \"hi\"".into()));
    // CR alone, blank lines and a last line without a line break
    let t2 = csv_table("n,m\r1,2\r\r3,4");
    assert_eq!((t2.rows, t2.cols.len()), (2, 2));
    // an open quote is an error
    let e = open(b"a,b\n\"never closed,1\n", "x.csv", None, None, &lim()).unwrap_err();
    assert_eq!(code(&e), "err_sheet_bad");
    // short and long records
    let t3 = csv_table("a,b,c\n1,2\n3,4,5\n");
    assert_eq!((t3.rows, t3.cols.len()), (2, 3));
    assert!(t3.data[2][0].is_null());
}

#[test]
fn csv_sniffs_the_delimiter() {
    let t = csv_table("name;price\nA;1,50\nB;2,25\n");
    assert_eq!(t.cols.len(), 2, "the semicolon is the delimiter");
    assert_eq!(t.cols[0].name, "name");
    // decimal comma: the column is a decimal and sums exactly
    assert_eq!(t.cols[1].ty, ColType::Dec);
    let o = run_q(&t, json!({"select": [{"agg": "sum", "expr": col("price")}]}));
    assert_eq!(cell(&o, 0, 0), "3.75");
    let tabs = csv_table("a\tb\n1\t2\n3\t4\n");
    assert_eq!(tabs.cols.len(), 2);
    let bars = csv_table("a|b|c\n1|2|3\n");
    assert_eq!(bars.cols.len(), 3);
    // one column: no delimiter at all (a comma inside the words of one column of text is still a delimiter by the mode of the first lines)
    let one = csv_table("word\nhello\nworld\n");
    assert_eq!(one.cols.len(), 1);
}

#[test]
fn csv_decodes_bom_utf16_and_windows_1252() {
    let mut with_bom = vec![0xEF, 0xBB, 0xBF];
    with_bom.extend_from_slice(b"name,n\nx,1\n");
    let t = open(&with_bom, "b.csv", None, None, &lim()).unwrap();
    assert_eq!(t.cols[0].name, "name", "the byte order mark is not part of the first name");
    let t = open(b"name;n\ncaf\xe9;1\nna\xefve;2\n\x80;3\n", "w.csv", None, None, &lim()).unwrap();
    assert_eq!(t.data[0][0], Value::Text("caf\u{e9}".into()));
    assert_eq!(t.data[0][1], Value::Text("na\u{ef}ve".into()));
    assert_eq!(t.data[0][2], Value::Text("\u{20ac}".into()), "0x80 is the euro sign in Windows-1252");
    let mut u16le = vec![0xFF, 0xFE];
    for c in "a,b\n1,2\n".encode_utf16() {
        u16le.extend_from_slice(&c.to_le_bytes());
    }
    let t = open(&u16le, "u.csv", None, None, &lim()).unwrap();
    assert_eq!((t.rows, t.cols.len()), (1, 2));
}

#[test]
fn csv_caps_rows() {
    let mut text = String::from("n\n");
    for i in 0..10 {
        text.push_str(&format!("{i}\n"));
    }
    let small = Limits { max_rows: 5, ..Limits::default() };
    let e = open(text.as_bytes(), "r.csv", None, None, &small).unwrap_err();
    assert_eq!(code(&e), "err_sheet_limits");
    let wide = Limits { max_cols: 2, ..Limits::default() };
    assert_eq!(code(&open(b"a,b,c\n1,2,3\n", "w.csv", None, None, &wide).unwrap_err()), "err_sheet_limits");
    assert!(open(text.as_bytes(), "r.csv", None, None, &Limits { max_rows: 11, ..Limits::default() }).is_ok());
}

// ------------------------------------------------------------------------------------------------ typing

#[test]
fn typing_keeps_ids_and_reads_numbers_and_dates() {
    // an id with a leading zero stays text; a column with a word stays text
    let t = csv_table("id,qty,mixed\n007,1,5\n012,2,x\n100,3,7\n");
    assert_eq!(t.cols[0].ty, ColType::Text);
    assert_eq!(t.data[0][0], Value::Text("007".into()));
    assert_eq!(t.cols[1].ty, ColType::Int);
    assert_eq!(t.cols[2].ty, ColType::Text);
    // thousands separators, currency, accounting brackets
    let m = csv_table("v\n\"1,234.50\"\n$2.00\n(5.00)\n");
    assert_eq!(m.cols[0].ty, ColType::Dec);
    let o = run_q(&m, json!({"select": [{"agg": "sum", "expr": col("v")}]}));
    assert_eq!(cell(&o, 0, 0), "1231.50");
    // dates: day first when a first number is above 12, month first when a second one is
    let d1 = csv_table("d\n31/01/2024\n05/02/2024\n");
    assert_eq!(d1.cols[0].ty, ColType::Date);
    assert_eq!(d1.data[0][1].show(), "2024-02-05", "05/02 is the 5th of February when the file is day first");
    let d2 = csv_table("d\n01/31/2024\n02/05/2024\n");
    assert_eq!(d2.data[0][1].show(), "2024-02-05", "02/05 is the 5th of February when the file is month first");
    let both = csv_table("d\n31/01/2024\n01/31/2024\n");
    assert_eq!(both.cols[0].ty, ColType::Text, "a column that is both is not a date column");
    // booleans and an all-empty column
    let b = csv_table("ok,none\ntrue,\nFALSE,\n");
    assert_eq!(b.cols[0].ty, ColType::Bool);
    assert_eq!(b.data[0][1], Value::Bool(false));
    assert_eq!(b.cols[1].ty, ColType::Text);
}

#[test]
fn number_text_forms() {
    let p = |s: &str, m: NumMode| table::parse_number_text(s, m).map(|d| d.to_string());
    assert_eq!(p("1,234.50", NumMode::DotDecimal).as_deref(), Some("1234.50"));
    assert_eq!(p("1.234,50", NumMode::CommaDecimal).as_deref(), Some("1234.50"));
    assert_eq!(p("1.234,50", NumMode::DotDecimal), None);
    assert_eq!(p("$1,000", NumMode::DotDecimal).as_deref(), Some("1000"));
    assert_eq!(p("R$ 12,30", NumMode::CommaDecimal).as_deref(), Some("12.30"));
    assert_eq!(p("(5.00)", NumMode::DotDecimal).as_deref(), Some("-5.00"));
    assert_eq!(p("-3", NumMode::DotDecimal).as_deref(), Some("-3"));
    assert_eq!(p("0", NumMode::DotDecimal).as_deref(), Some("0"));
    assert_eq!(p("0.5", NumMode::DotDecimal).as_deref(), Some("0.5"));
    for bad in ["007", "12abc", "1,5", "1,23,456", "", "--3", "1.2.3", "abc"] {
        assert_eq!(p(bad, NumMode::DotDecimal), None, "{bad}");
    }
    assert_eq!(p("1,5", NumMode::CommaDecimal).as_deref(), Some("1.5"));
    assert_eq!(table::parse_date_text("2024-03-05 10:30:00", DateOrder::DayFirst), dec::days_from_civil(2024, 3, 5));
    assert_eq!(table::parse_date_text("2024-13-05", DateOrder::DayFirst), None);
}

#[test]
fn header_is_detected() {
    let t = csv_table("1,2\n3,4\n");
    assert!(!t.header, "a first row of numbers is data");
    assert_eq!(t.cols[0].name, "Column 1");
    assert_eq!(t.rows, 2);
    let h = csv_table("city,count\nRio,3\n");
    assert!(h.header);
    assert_eq!(h.cols[1].name, "count");
    // a header that repeats a name is not taken for one, but can be forced; the repeats get a number
    let forced = open(b"a,a\n1,2\n", "f.csv", None, Some(true), &lim()).unwrap();
    assert_eq!((forced.cols[0].name.as_str(), forced.cols[1].name.as_str()), ("a", "a (2)"));
    // forced off: the words are a row
    let nohead = open(b"city,count\nRio,3\n", "f.csv", None, Some(false), &lim()).unwrap();
    assert_eq!(nohead.rows, 2);
    // case-insensitive column lookup
    assert_eq!(h.find(" COUNT "), Some(1));
    // empty file and a file of blanks
    assert_eq!(code(&open(b"", "e.csv", None, None, &lim()).unwrap_err()), "err_sheet_empty");
    assert_eq!(code(&open(b"\n\n,\n", "e.csv", None, None, &lim()).unwrap_err()), "err_sheet_empty");
    assert_eq!(code(&open(b"only,a,header\n", "e.csv", None, None, &lim()).unwrap_err()), "err_sheet_empty");
}

// ------------------------------------------------------------------------------------------------ xlsx

#[test]
fn xlsx_reads_types_and_dates() {
    let t = open(&xlsx_bytes(), "book.xlsx", None, None, &lim()).unwrap();
    assert_eq!(t.sheet, "Sales");
    assert_eq!(t.sheets, vec!["Sales".to_string(), "Hidden".to_string()]);
    assert!(t.header);
    assert_eq!(t.cols.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), vec!["Date", "Item", "Price", "Done"]);
    assert_eq!(t.cols.iter().map(|c| c.ty).collect::<Vec<_>>(), vec![ColType::Date, ColType::Text, ColType::Dec, ColType::Bool]);
    assert_eq!(t.rows, 4, "the blank row 5 is not a record, the row with only an error and a text is");
    // serial 45000 is 2023-03-15 (14 days after the start of March); the custom yyyy-mm-dd format is a date too
    assert_eq!(t.data[0][0].show(), "2023-03-15");
    assert_eq!(t.data[0][1].show(), "2023-03-16");
    assert_eq!(t.data[0][2].show(), "2023-03-17");
    assert!(t.data[0][3].is_null(), "an error cell is empty");
    // shared string with an entity, inline string, formula result as text
    assert_eq!(t.data[1][2], Value::Text("Ink & Co".into()));
    assert_eq!(t.data[1][1], Value::Text("Cap".into()));
    assert_eq!(t.data[1][3], Value::Text("formula text".into()));
    // numbers keep 15 digits and the same decimals: 0.3, 0.6 (a formula, its cached value) and 0.15 become 0.30, 0.60, 0.15
    assert_eq!(t.data[2][0].show(), "0.30");
    let o = run_q(&t, json!({"select": [{"agg": "sum", "expr": col("Price")}]}));
    assert_eq!(cell(&o, 0, 0), "1.05");
    assert_eq!(t.data[3][0], Value::Bool(true));
    // another sheet, by name (a hidden one too), and an unknown one
    let h = open(&xlsx_bytes(), "book.xlsx", Some("hidden"), None, &lim()).unwrap();
    assert_eq!(h.sheet, "Hidden");
    assert_eq!(h.rows, 2);
    assert_eq!(h.data[0][1], Value::Text("Kana".into()), "the phonetic part of a shared string is not read");
    assert_eq!(code(&open(&xlsx_bytes(), "book.xlsx", Some("Nope"), None, &lim()).unwrap_err()), "err_sheet_nosheet");
    // the serial rules
    assert_eq!(xlsx::serial_to_days(61.0, false), dec::days_from_civil(1900, 3, 1));
    assert_eq!(xlsx::serial_to_days(59.0, false), dec::days_from_civil(1900, 2, 28));
    assert_eq!(xlsx::serial_to_days(1.0, false), dec::days_from_civil(1900, 1, 1));
    assert_eq!(xlsx::serial_to_days(60.0, false), None, "the day that only the 1900 bug has");
    assert_eq!(xlsx::serial_to_days(1461.0, true), dec::days_from_civil(1908, 1, 1));
    assert_eq!(xlsx::serial_to_days(45000.0, false), dec::days_from_civil(2023, 3, 15));
    assert_eq!(xlsx::code_kind("yyyy-mm-dd"), xlsx::Kind::Date);
    assert_eq!(xlsx::code_kind("d/m/yy h:mm"), xlsx::Kind::Date);
    assert_eq!(xlsx::code_kind("h:mm:ss"), xlsx::Kind::Time);
    assert_eq!(xlsx::code_kind("[h]:mm"), xlsx::Kind::Time);
    assert_eq!(xlsx::code_kind("0.00 \"days\""), xlsx::Kind::Plain);
    assert_eq!(xlsx::code_kind("#,##0.00 [$USD-409]"), xlsx::Kind::Plain);
    assert_eq!(xlsx::code_kind("General"), xlsx::Kind::Plain);
    // the 1904 system
    let bytes = zip_of(&workbook_parts("<row r=\"1\"><c r=\"A1\" t=\"s\"><v>0</v></c></row><row r=\"2\"><c r=\"A2\" s=\"1\"><v>1461</v></c></row>", "", true));
    let t4 = open(&bytes, "b.xlsx", None, None, &lim()).unwrap();
    assert_eq!(t4.data[0][0].show(), "1908-01-01");
}

#[test]
fn old_xls_is_refused() {
    let mut ole = vec![0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
    ole.extend_from_slice(&[0u8; 64]);
    let e = open(&ole, "old.xls", None, None, &lim()).unwrap_err();
    assert_eq!(code(&e), "err_sheet_xls");
    assert!(crate::errcode::english(&e).contains(".xls"));
    // a zip that is not a workbook, and bytes that start like a zip but are not one
    let not_wb = zip_of(&[("hello.txt", "hi".to_string())]);
    assert_eq!(code(&open(&not_wb, "x.xlsx", None, None, &lim()).unwrap_err()), "err_sheet_bad");
    assert_eq!(code(&open(b"PK\x03\x04garbage", "x.xlsx", None, None, &lim()).unwrap_err()), "err_sheet_bad");
}

#[test]
fn xlsx_caps_the_unpacked_size() {
    // one sheet that unpacks to more than the cap of one part (the sizes of the zip are real, but the read is capped by the bytes read)
    let mut rows = String::new();
    for i in 1..=300 {
        rows.push_str(&format!("<row r=\"{i}\"><c r=\"A{i}\"><v>{i}</v></c></row>"));
    }
    let bytes = zip_of(&workbook_parts(&rows, "", false));
    let tight = Limits { max_xml: 2000, ..Limits::default() };
    assert_eq!(code(&xlsx::read(&bytes, None, &tight).unwrap_err()), "err_sheet_limits");
    // the whole budget of one workbook
    let budget = Limits { max_xml_total: 3000, ..Limits::default() };
    assert_eq!(code(&xlsx::read(&bytes, None, &budget).unwrap_err()), "err_sheet_limits");
    // the number of parts, rows, columns and cells
    let few = Limits { max_entries: 3, ..Limits::default() };
    assert_eq!(code(&xlsx::read(&bytes, None, &few).unwrap_err()), "err_sheet_limits");
    let rows_cap = Limits { max_rows: 100, ..Limits::default() };
    assert_eq!(code(&xlsx::read(&bytes, None, &rows_cap).unwrap_err()), "err_sheet_limits");
    let cells_cap = Limits { max_cells: 10, ..Limits::default() };
    assert_eq!(code(&xlsx::read(&bytes, None, &cells_cap).unwrap_err()), "err_sheet_limits");
    let wide = zip_of(&workbook_parts("<row r=\"1\"><c r=\"ZZ1\"><v>1</v></c></row>", "", false));
    assert_eq!(code(&xlsx::read(&wide, None, &Limits::default()).unwrap_err()), "err_sheet_limits", "column ZZ is the 702nd, above the 200 columns");
    // and the same file is fine with the normal limits
    assert!(xlsx::read(&bytes, None, &Limits::default()).is_ok());
}

#[test]
fn file_size_is_capped() {
    let big = vec![b'a'; MAX_FILE_BYTES + 1];
    assert_eq!(code(&open(&big, "big.csv", None, None, &lim()).unwrap_err()), "err_sheet_big");
}

// ------------------------------------------------------------------------------------------------ the query language

#[test]
fn decimal_sum_is_exact() {
    let t = csv_table("v\n0.1\n0.2\n");
    let o = run_q(&t, json!({"select": [{"agg": "sum", "expr": col("v")}]}));
    assert_eq!(cell(&o, 0, 0), "0.3", "0.1 + 0.2 is exactly 0.3 (a float gives 0.30000000000000004)");
    // money: many small amounts
    let mut text = String::from("amount\n");
    for _ in 0..1000 {
        text.push_str("0.10\n");
    }
    let m = csv_table(&text);
    let o = run_q(&m, json!({"select": [{"agg": "sum", "expr": col("amount")}]}));
    assert_eq!(cell(&o, 0, 0), "100.00");
    let o = run_q(&sales(), json!({"select": [{"agg": "sum", "expr": col("Amount")}]}));
    assert_eq!(cell(&o, 0, 0), "35.60");
}

#[test]
fn average_keeps_four_decimals() {
    let o = run_q(&sales(), json!({"select": [{"agg": "avg", "expr": col("Qty")}], "where": {"cmp": "le", "l": col("Qty"), "r": {"lit": 2}}}));
    // Qty 2 and 1: the average is 1.5, not 2
    assert_eq!(cell(&o, 0, 0), "1.5");
    let o = run_q(&sales(), json!({"select": [{"agg": "avg", "expr": col("Amount")}]}));
    assert_eq!(cell(&o, 0, 0), "7.12", "35.60 / 5, with the decimals of the data");
    let t = csv_table("v\n1\n1\n2\n");
    let o = run_q(&t, json!({"select": [{"agg": "avg", "expr": col("v")}]}));
    assert_eq!(cell(&o, 0, 0), "1.3333", "four decimals when the data has none");
}

#[test]
fn groups_ignore_case() {
    let o = run_q(&sales(), json!({"select": [{"expr": col("Region")}, {"agg": "sum", "expr": col("Amount"), "as": "total"}, {"agg": "count"}], "group_by": [col("Region")]}));
    assert_eq!(o.rows.len(), 2, "North and north are one group, South and south too");
    assert_eq!(o.columns[1].name, "total");
    assert_eq!(cell(&o, 0, 0).to_lowercase(), "north");
    assert_eq!(cell(&o, 0, 1), "15.20");
    assert_eq!(cell(&o, 0, 2), "3");
    assert_eq!(cell(&o, 1, 1), "20.40");
    assert_eq!(cell(&o, 1, 2), "2");
}

#[test]
fn top_k_orders_descending() {
    let o = run_q(
        &sales(),
        json!({"select": [{"expr": col("Product")}, {"agg": "sum", "expr": col("Amount"), "as": "total"}], "group_by": [col("Product")], "order_by": [{"by": "total", "desc": true}], "limit": 1}),
    );
    // Apple 10.10 + 0.20 + 5.00 = 15.30, Pear 20.20 + 0.10 = 20.30
    assert_eq!(o.rows.len(), 1);
    assert_eq!(o.total_rows, 2);
    assert_eq!(cell(&o, 0, 0), "Pear");
    assert_eq!(cell(&o, 0, 1), "20.30");
    // ascending, and a tie broken by the second key; empty values go last either way
    let o = run_q(&sales(), json!({"select": [{"expr": col("Qty")}, {"expr": col("Amount")}], "order_by": [{"by": "Qty"}]}));
    let qty: Vec<String> = (0..o.rows.len()).map(|r| cell(&o, r, 0)).collect();
    assert_eq!(qty, vec!["1", "2", "4", "5", ""]);
    let o = run_q(&sales(), json!({"select": [{"expr": col("Qty")}], "order_by": [{"by": "Qty", "desc": true}]}));
    let qty: Vec<String> = (0..o.rows.len()).map(|r| cell(&o, r, 0)).collect();
    assert_eq!(qty, vec!["5", "4", "2", "1", ""]);
}

#[test]
fn or_and_not_conditions() {
    let t = sales();
    let north = json!({"cmp": "eq", "l": col("Region"), "r": {"lit": "north"}});
    let pear = json!({"cmp": "eq", "l": col("Product"), "r": {"lit": "Pear"}});
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"or": [north.clone(), pear.clone()]}}));
    assert_eq!(cell(&o, 0, 0), "4", "rows 1, 2, 3 and 5");
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"and": [north.clone(), pear.clone()]}}));
    assert_eq!(cell(&o, 0, 0), "1");
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"not": north.clone()}}));
    assert_eq!(cell(&o, 0, 0), "2");
    // an empty value: comparisons with it are false, `not` of that is true, `empty` finds it
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"empty": col("Qty")}}));
    assert_eq!(cell(&o, 0, 0), "1");
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"cmp": "ge", "l": col("Qty"), "r": {"lit": 0}}}));
    assert_eq!(cell(&o, 0, 0), "4");
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"not": {"cmp": "ge", "l": col("Qty"), "r": {"lit": 0}}}}));
    assert_eq!(cell(&o, 0, 0), "1");
}

#[test]
fn text_comparison_ignores_case() {
    let t = sales();
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"cmp": "eq", "l": col("Region"), "r": {"lit": "NORTH"}}}));
    assert_eq!(cell(&o, 0, 0), "3");
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"in": col("Region"), "values": ["north", "SOUTH"]}}));
    assert_eq!(cell(&o, 0, 0), "5");
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"contains": col("Product"), "text": "EA"}}));
    assert_eq!(cell(&o, 0, 0), "2", "Pear, Pear");
    let o = run_q(&t, json!({"select": [{"expr": {"fn": "upper", "of": col("Region")}}], "limit": 1}));
    assert_eq!(cell(&o, 0, 0), "NORTH");
}

#[test]
fn between_is_inclusive() {
    let o = run_q(&sales(), json!({"select": [{"agg": "count"}], "where": {"between": col("Amount"), "lo": {"lit": 0.15}, "hi": {"lit": 10.1}}}));
    // 10.10 (the upper end), 0.20 and 5.00
    assert_eq!(cell(&o, 0, 0), "3");
    let o = run_q(&sales(), json!({"select": [{"agg": "count"}], "where": {"between": col("Date"), "lo": {"lit": "2024-01-17"}, "hi": {"lit": "2024-02-03"}}}));
    assert_eq!(cell(&o, 0, 0), "2", "both ends are in, text becomes a date");
}

#[test]
fn median_of_even_count() {
    // Qty without the empty one: 1, 2, 4, 5 -> (2 + 4) / 2
    let o = run_q(&sales(), json!({"select": [{"agg": "median", "expr": col("Qty")}]}));
    assert_eq!(cell(&o, 0, 0), "3");
    let o = run_q(&sales(), json!({"select": [{"agg": "median", "expr": col("Amount")}]}));
    assert_eq!(cell(&o, 0, 0), "5.00", "five values: the middle one");
    let t = csv_table("v\n1\n2\n");
    let o = run_q(&t, json!({"select": [{"agg": "median", "expr": col("v")}]}));
    assert_eq!(cell(&o, 0, 0), "1.5");
    let o = run_q(&sales(), json!({"select": [{"agg": "median", "expr": col("Qty")}], "where": {"cmp": "gt", "l": col("Qty"), "r": {"lit": 100}}}));
    assert!(o.rows[0][0].is_null(), "nothing to take the median of is empty, not zero");
}

#[test]
fn derived_columns_dates_and_arithmetic() {
    let t = sales();
    // sum per month of the date
    let o = run_q(&t, json!({"select": [{"expr": {"fn": "month", "of": col("Date")}, "as": "month"}, {"agg": "sum", "expr": col("Amount")}], "group_by": [{"fn": "month", "of": col("Date")}]}));
    assert_eq!(o.rows.len(), 3);
    assert_eq!((cell(&o, 0, 0), cell(&o, 0, 1)), ("1".to_string(), "30.30".to_string()));
    assert_eq!((cell(&o, 1, 0), cell(&o, 1, 1)), ("2".to_string(), "0.30".to_string()));
    assert_eq!((cell(&o, 2, 0), cell(&o, 2, 1)), ("3".to_string(), "5.00".to_string()));
    // a literal text against a date column
    let o = run_q(&t, json!({"select": [{"agg": "count"}], "where": {"cmp": "ge", "l": col("Date"), "r": {"lit": "2024-02-01"}}}));
    assert_eq!(cell(&o, 0, 0), "3");
    // year, weekday (2024-01-05 was a Friday = 5), min and max of dates
    let o = run_q(&t, json!({"select": [{"agg": "min", "expr": col("Date")}, {"agg": "max", "expr": col("Date")}, {"agg": "min", "expr": {"fn": "weekday", "of": col("Date")}}, {"agg": "max", "expr": {"fn": "year", "of": col("Date")}}]}));
    assert_eq!((cell(&o, 0, 0), cell(&o, 0, 1), cell(&o, 0, 2), cell(&o, 0, 3)), ("2024-01-05".to_string(), "2024-03-01".to_string(), "2".to_string(), "2024".to_string()));
    // arithmetic: Amount * Qty is empty where Qty is empty: 20.20 + 20.20 + 0.50 + 0.80
    let o = run_q(&t, json!({"select": [{"agg": "sum", "expr": {"op": "mul", "l": col("Amount"), "r": col("Qty")}}]}));
    assert_eq!(cell(&o, 0, 0), "41.70");
    // date minus date is a number of days; division by zero is empty
    let o = run_q(&t, json!({"select": [{"agg": "max", "expr": {"op": "sub", "l": col("Date"), "r": {"lit": "2024-01-01"}}}]}));
    assert_eq!(cell(&o, 0, 0), "60", "2024-03-01 minus 2024-01-01 (leap year)");
    let o = run_q(&t, json!({"select": [{"expr": {"op": "div", "l": col("Amount"), "r": {"op": "sub", "l": col("Qty"), "r": col("Qty")}}}], "limit": 1}));
    assert!(o.rows[0][0].is_null());
    // abs and round
    let o = run_q(&t, json!({"select": [{"agg": "sum", "expr": {"fn": "round", "of": col("Amount")}}]}));
    assert_eq!(cell(&o, 0, 0), "35", "10 + 20 + 0 + 0 + 5");
    // count of a column counts the non-empty values
    let o = run_q(&t, json!({"select": [{"agg": "count", "expr": col("Qty")}, {"agg": "count"}]}));
    assert_eq!((cell(&o, 0, 0), cell(&o, 0, 1)), ("4".to_string(), "5".to_string()));
    assert_eq!(o.columns[0].name, "count of Qty");
}

#[test]
fn checker_refuses_what_is_outside_the_language() {
    let t = sales();
    assert!(refused(&t, json!({"select": [{"expr": col("Nope")}]})).contains("unknown column \"Nope\""));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "drop": 1})).contains("unknown key \"drop\""));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty"), "sql": "x"}]})).contains("unknown key \"sql\""));
    assert!(refused(&t, json!({"select": [{"expr": {"fn": "system", "of": col("Qty")}}]})).contains("unknown function"));
    assert!(refused(&t, json!({"select": [{"expr": {"lit": null}}]})).contains("literal"));
    assert!(refused(&t, json!({"select": []})).contains("1 to 8"));
    assert!(refused(&t, json!({"where": {"empty": col("Qty")}})).contains("select"));
    assert!(refused(&t, json!({"select": [{"agg": "sum", "expr": col("Region")}]})).contains("number column"));
    assert!(refused(&t, json!({"select": [{"agg": "sum"}]})).contains("needs \"expr\""));
    assert!(refused(&t, json!({"select": [{"agg": "total", "expr": col("Qty")}]})).contains("unknown aggregate"));
    assert!(refused(&t, json!({"select": [{"expr": col("Region")}, {"agg": "count"}]})).contains("group_by"), "a plain item next to an aggregate needs group_by");
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "limit": 0})).contains("limit"));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "limit": 100000})).contains("limit"));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "limit": 2.5})).contains("limit"));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "order_by": [{"by": "nothing"}]})).contains("not a select item"));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "where": {"cmp": "eq", "l": col("Date"), "r": col("Qty")}})).contains("cannot compare"));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "where": {"cmp": "eq", "l": col("Date"), "r": {"lit": "not a date"}}})).contains("not a date"));
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "where": {"contains": col("Qty"), "text": "1"}})).contains("text column"));
    assert!(refused(&t, json!({"select": [{"expr": {"op": "add", "l": col("Region"), "r": col("Qty")}}]})).contains("arithmetic needs numbers"));
    assert!(refused(&t, json!({"select": [{"expr": {"fn": "year", "of": col("Qty")}}]})).contains("needs a date"));
    assert!(refused(&t, json!("DROP TABLE x")).contains("JSON object"));
    // a query that is too deep or too big
    let mut deep = col("Qty");
    for _ in 0..12 {
        deep = json!({"fn": "abs", "of": deep});
    }
    assert!(refused(&t, json!({"select": [{"expr": deep}]})).contains("nested"));
    let many: Vec<J> = (0..60).map(|i| json!({"cmp": "eq", "l": col("Qty"), "r": {"lit": i}})).collect();
    let mut nested = json!({"or": many[..8].to_vec()});
    for i in 0..6 {
        nested = json!({"and": [nested, {"or": many[8 * (i + 1)..8 * (i + 1) + 8].to_vec()}]});
    }
    assert!(refused(&t, json!({"select": [{"expr": col("Qty")}], "where": nested})).contains("too big"));
    // the executor needs no help from the model to be safe: a good query still runs
    assert!(sheetq::check(&json!({"select": [{"expr": col("Qty")}]}), &t).is_ok());
}

#[test]
fn json_is_found_in_the_reply() {
    let j = sheetq::extract_json("Sure! ```json\n{\"select\": [{\"expr\": {\"col\": \"Qty\"}}], \"note\": \"a } brace\"}\n``` hope it helps").unwrap();
    assert!(j["select"].is_array());
    assert!(sheetq::extract_json("no object here").is_err());
    assert!(sheetq::extract_json("{\"select\": [").is_err());
    assert!(sheetq::extract_json("{not json}").is_err());
}

#[test]
fn scan_cap_refuses() {
    let t = sales();
    let q = sheetq::check(&json!({"select": [{"agg": "count"}]}), &t).unwrap();
    let e = sheetq::run(&q, &t, &RunLimits { max_scan: 3 }).unwrap_err();
    assert_eq!(code(&e), "err_sheet_scan");
    assert!(sheetq::run(&q, &t, &RunLimits { max_scan: 5 }).is_ok());
}

#[test]
fn used_rows_are_the_first_twenty() {
    let mut text = String::from("n\n");
    for i in 1..=30 {
        text.push_str(&format!("{i}\n"));
    }
    let t = csv_table(&text);
    let o = run_q(&t, json!({"select": [{"agg": "count"}]}));
    assert_eq!(o.matched, 30);
    assert_eq!(o.used.len(), 20);
    assert_eq!(o.used[0], 0);
    assert_eq!(o.scanned, 30);
    // 3 rows match: 3 are used
    let o = run_q(&t, json!({"select": [{"expr": col("n")}], "where": {"cmp": "le", "l": col("n"), "r": {"lit": 3}}}));
    assert_eq!((o.matched, o.used.len(), o.rows.len()), (3, 3, 3));
    // the limit cuts the rows shown, not the count of the rows that matched
    let o = run_q(&t, json!({"select": [{"expr": col("n")}], "limit": 5}));
    assert_eq!((o.rows.len(), o.total_rows, o.matched), (5, 30, 30));
}

#[test]
fn store_keeps_a_few_tables() {
    let ids: Vec<String> = (0..MAX_TABLES + 1).map(|_| store_put(csv_table("a\n1\n"))).collect();
    assert!(store_get(&ids[0]).is_none(), "the oldest table was dropped");
    assert!(store_get(&ids[MAX_TABLES]).is_some());
    assert_eq!(ids[0].len(), 32);
    store_drop(&ids[MAX_TABLES]);
    assert!(store_get(&ids[MAX_TABLES]).is_none());
    assert!(store_get("no such id").is_none());
}

// ------------------------------------------------------------------------------------------------ the flow with a scripted model

struct Script {
    replies: Mutex<Vec<String>>,
    seen: Mutex<Vec<Vec<(String, String)>>>,
    grammars: Mutex<Vec<bool>>,
}

impl Script {
    fn new(replies: &[&str]) -> Script {
        Script { replies: Mutex::new(replies.iter().map(|s| s.to_string()).collect()), seen: Mutex::new(vec![]), grammars: Mutex::new(vec![]) }
    }
}

#[async_trait]
impl Model for Script {
    async fn complete(&self, messages: &[(String, String)], grammar: Option<Arc<Grammar>>) -> Result<String, String> {
        self.seen.lock().unwrap().push(messages.to_vec());
        self.grammars.lock().unwrap().push(grammar.is_some());
        let mut r = self.replies.lock().unwrap();
        if r.is_empty() {
            return Err("the script has no more replies".to_string());
        }
        Ok(r.remove(0))
    }
}

const GOOD: &str = "{\"select\":[{\"expr\":{\"col\":\"Region\"}},{\"agg\":\"sum\",\"expr\":{\"col\":\"Amount\"},\"as\":\"total\"}],\"group_by\":[{\"col\":\"Region\"}],\"order_by\":[{\"by\":\"total\",\"desc\":true}]}";

#[tokio::test]
async fn flow_answers_with_the_query_the_rows_and_the_count() {
    let t = sales();
    let model = Script::new(&[GOOD]);
    let a = ask::ask(&t, "total amount per region, biggest first", &model, &RunLimits::default()).await.unwrap();
    assert!(!a.retried);
    assert_eq!(a.rows.len(), 2);
    assert_eq!(a.rows[0][1], "20.40");
    assert_eq!(a.columns[1], ("total".to_string(), "decimal".to_string()));
    assert!(a.plain.iter().any(|l| l.starts_with("Show:") && l.contains("the sum of \"Amount\"")), "{:?}", a.plain);
    assert!(a.plain.iter().any(|l| l.starts_with("One result per:") && l.contains("\"Region\"")));
    assert!(a.plain.iter().any(|l| l.starts_with("Sorted by:") && l.contains("largest first")));
    assert_eq!(a.matched, 5);
    assert_eq!(a.used.len(), 5);
    assert_eq!(a.used[0].row, 1);
    assert_eq!(a.used[0].cells, vec!["2024-01-05", "North", "Apple", "10.10", "2"]);
    assert!(a.text.contains("2 results") && a.text.contains("total = 20.40"), "{}", a.text);
    assert!(a.query_json.contains("\"group_by\""));
    // the model was given a grammar (the schema of the language compiles) and asked once
    assert_eq!(*model.grammars.lock().unwrap(), vec![true]);
    assert_eq!(model.seen.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn prompt_has_the_schema_and_three_rows_only() {
    let t = sales();
    let model = Script::new(&[GOOD]);
    ask::ask(&t, "anything", &model, &RunLimits::default()).await.unwrap();
    let msgs = model.seen.lock().unwrap()[0].clone();
    assert_eq!(msgs[0].0, "system");
    assert!(msgs[0].1.contains("ONE query"));
    let prompt = &msgs[1].1;
    for c in ["\"Date\" (date)", "\"Region\" (text)", "\"Amount\" (decimal)", "\"Qty\" (integer)"] {
        assert!(prompt.contains(c), "{c}\n{prompt}");
    }
    assert!(prompt.contains("2024-01-17") && prompt.contains("\"Pear\""), "the third row is there");
    assert!(!prompt.contains("2024-02-20") && !prompt.contains("2024-03-01"), "the 4th and 5th rows are not:\n{prompt}");
    assert!(prompt.contains("Rows: 5"));
    assert!(prompt.contains("Question: anything"));
    // no cell is longer than the clip
    let long = csv_table(&format!("a,b\n{},x\n", "z".repeat(500)));
    let p = ask::table_prompt(&long, "q");
    assert!(!p.contains(&"z".repeat(100)));
}

#[tokio::test]
async fn flow_retries_once_with_the_refusal() {
    let t = sales();
    let model = Script::new(&["{\"select\":[{\"expr\":{\"col\":\"Country\"}}]}", GOOD]);
    let a = ask::ask(&t, "per region", &model, &RunLimits::default()).await.unwrap();
    assert!(a.retried);
    assert_eq!(a.rows.len(), 2);
    let seen = model.seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let second = &seen[1];
    assert_eq!(second.len(), 4, "system, user, the refused reply, the refusal");
    assert_eq!(second[2].0, "assistant");
    assert!(second[3].1.contains("unknown column \"Country\""), "{}", second[3].1);
    // words around the JSON and a code fence are fine
    drop(seen);
    let fenced = format!("Here is the query:\n```json\n{GOOD}\n```");
    let model = Script::new(&[fenced.as_str()]);
    assert!(ask::ask(&t, "per region", &model, &RunLimits::default()).await.is_ok());
}

#[tokio::test]
async fn flow_gives_up_after_the_second_refusal() {
    let t = sales();
    let model = Script::new(&["not json at all", "{\"select\":[{\"expr\":{\"col\":\"Nope\"}}]}", GOOD]);
    let e = ask::ask(&t, "x", &model, &RunLimits::default()).await.unwrap_err();
    assert_eq!(code(&e), "err_sheet_query");
    assert!(crate::errcode::english(&e).contains("unknown column"));
    assert_eq!(model.seen.lock().unwrap().len(), 2, "one try and one retry, no more");
    // a model error passes through; an empty or long question is refused before the model is asked
    let model = Script::new(&[]);
    assert!(ask::ask(&t, "x", &model, &RunLimits::default()).await.unwrap_err().contains("no more replies"));
    let model = Script::new(&[GOOD]);
    assert_eq!(code(&ask::ask(&t, "   ", &model, &RunLimits::default()).await.unwrap_err()), "err_sheet_question");
    assert_eq!(code(&ask::ask(&t, &"q".repeat(1001), &model, &RunLimits::default()).await.unwrap_err()), "err_sheet_question");
    assert!(model.seen.lock().unwrap().is_empty());
    // a reply that is not a query at all because it is huge
    let big = "x".repeat(9000);
    let model = Script::new(&[big.as_str()]);
    assert_eq!(code(&ask::ask(&t, "x", &model, &RunLimits::default()).await.unwrap_err()), "err_sheet_model");
}

#[tokio::test]
async fn flow_runtime_errors_are_reported_not_retried() {
    let t = sales();
    let model = Script::new(&[GOOD, GOOD]);
    let e = ask::ask(&t, "x", &model, &RunLimits { max_scan: 2 }).await.unwrap_err();
    assert_eq!(code(&e), "err_sheet_scan");
    assert_eq!(model.seen.lock().unwrap().len(), 1);
}

#[test]
fn answer_text_wording() {
    let t = sales();
    let one = |j: J| {
        let q = sheetq::check(&j, &t).unwrap();
        let o = sheetq::run(&q, &t, &RunLimits::default()).unwrap();
        ask::answer_text(&q, &o)
    };
    assert_eq!(one(json!({"select": [{"agg": "sum", "expr": col("Amount"), "as": "total"}]})), "total is 35.60.");
    assert_eq!(one(json!({"select": [{"expr": col("Qty")}], "where": {"cmp": "gt", "l": col("Qty"), "r": {"lit": 99}}})), "No rows matched the question.");
    assert!(one(json!({"select": [{"agg": "sum", "expr": col("Amount"), "as": "total"}], "where": {"cmp": "gt", "l": col("Qty"), "r": {"lit": 99}}})).contains("no value"));
    assert!(one(json!({"select": [{"expr": col("Qty")}, {"expr": col("Product")}]})).starts_with("5 results: Qty = 2, Product = Apple; Qty = 1, Product = Pear"));
    assert!(one(json!({"select": [{"expr": col("Qty")}, {"expr": col("Product")}], "limit": 2})).starts_with("The result has 5 rows; the first is Qty = 2, Product = Apple"));
}

#[test]
fn grammar_accepts_the_language_only() {
    let g = crate::jsonschema::grammar_for_schema(&ask::query_schema()).expect("the schema of the language must compile to a grammar");
    let ok = |s: &str| assert!(g.matches(s.as_bytes()), "must match: {s}");
    let no = |s: &str| assert!(!g.matches(s.as_bytes()), "must NOT match: {s}");
    ok("{\"select\":[{\"expr\":{\"col\":\"Region\"}}]}");
    ok("{\"select\":[{\"agg\":\"sum\",\"as\":\"total\",\"expr\":{\"col\":\"Amount\"}}],\"group_by\":[{\"col\":\"Region\"}],\"order_by\":[{\"by\":\"total\",\"desc\":true}]}");
    ok("{\"select\":[{\"agg\":\"count\"}],\"where\":{\"and\":[{\"cmp\":\"eq\",\"l\":{\"fn\":\"year\",\"of\":{\"col\":\"Date\"}},\"r\":{\"lit\":2023}},{\"not\":{\"empty\":{\"col\":\"X\"}}}]}}");
    ok("{\"select\":[{\"expr\":{\"l\":{\"col\":\"A\"},\"op\":\"mul\",\"r\":{\"lit\":1.5}}}],\"limit\":5}");
    no("{\"select\":[]}");
    no("{\"select\":[{\"expr\":{\"fn\":\"system\",\"of\":{\"col\":\"a\"}}}]}");
    no("{\"select\":[{\"expr\":{\"col\":\"a\"}}],\"drop\":1}");
    no("{\"select\":[{\"agg\":\"exec\",\"expr\":{\"col\":\"a\"}}]}");
    no("{\"where\":{\"empty\":{\"col\":\"a\"}}}");
    no("DROP TABLE users");
    // what the grammar lets through is still checked
    let j: J = serde_json::from_str("{\"select\":[{\"expr\":{\"col\":\"Region\"}}]}").unwrap();
    assert!(sheetq::check(&j, &sales()).is_ok());
}

#[test]
fn route_texts_and_codes_exist() {
    // the codes that can reach the screen are all in the list of new interface texts of this item (checked by the node test too)
    for e in [
        super::err_too_big(),
        super::err_xls(),
        super::err_bad("x"),
        super::err_empty(),
        super::err_limits("x"),
        super::err_no_sheet("x"),
        super::err_unknown_table(),
    ] {
        let c = code(&e);
        assert!(c.starts_with("err_sheet_"), "{c}");
    }
}
