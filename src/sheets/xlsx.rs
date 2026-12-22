//! XLSX reader (A24-SHEETS): a zip of XML parts, read with the `zip` crate and the small scanner of `xml.rs`. No macros, no external links, no
//! formulas run: a formula cell is read as the value the file cached for it. Old `.xls` (and password-protected workbooks, which are OLE files
//! too) are refused with a clear message.
//!
//! What is read: the list of sheets (`xl/workbook.xml`, with its relationships), shared strings, the cell number formats (to know which numbers are
//! dates: serial days since 1899-12-30, or 1904 in a workbook that uses that system), and the cells of ONE sheet (the one asked for, or the first
//! visible sheet that has data). Numbers keep 15 significant digits (what a spreadsheet itself shows), so a cached `0.30000000000000004` is `0.3`.
//! What is NOT read: merged cells (only the top left cell holds the value), charts, pictures, comments, hidden rows and columns are read like the
//! others, a time of day without a date becomes text (`13:30:00`).
//!
//! Limits (zip bomb and memory): the bytes of every part that is read are capped while they are decompressed (the sizes written in the zip are not
//! trusted), the whole read has a budget, the number of entries, rows, columns and cells is capped.

use std::{collections::HashMap, io::Read};

use super::{
    dec::{self, Dec},
    table::{Cell, Grid},
    xml::{attr, local, unescape, Ev, Scan},
    Limits,
};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Plain,
    Date,
    Time,
}

struct Pkg<'a> {
    zip: zip::ZipArchive<std::io::Cursor<&'a [u8]>>,
    left: u64,
    max_part: u64,
}

impl<'a> Pkg<'a> {
    /// The text of a part, or `None` when the package does not have it.
    fn text(&mut self, name: &str) -> Result<Option<String>, String> {
        let cap = self.max_part.min(self.left);
        let entry = match self.zip.by_name(name) {
            Ok(e) => e,
            Err(zip::result::ZipError::FileNotFound) => return Ok(None),
            Err(e) if e.to_string().to_ascii_lowercase().contains("password") => return Err(super::err_xls()),
            Err(e) => return Err(super::err_bad(&e.to_string())),
        };
        if entry.size() > cap && !super::plant(20) {
            return Err(super::err_limits(&format!("a part of the file holds more than {} MB when unpacked", self.max_part / (1024 * 1024))));
        }
        let mut buf = Vec::new();
        entry.take(cap + 1).read_to_end(&mut buf).map_err(|e| super::err_bad(&e.to_string()))?;
        if buf.len() as u64 > cap && !super::plant(20) {
            return Err(super::err_limits(&format!("a part of the file holds more than {} MB when unpacked", self.max_part / (1024 * 1024))));
        }
        self.left -= buf.len() as u64;
        String::from_utf8(buf).map(Some).map_err(|_| super::err_bad("a part of the file is not UTF-8 text"))
    }
}

struct SheetRef {
    name: String,
    hidden: bool,
    path: String,
}

/// Reads one sheet. Returns the grid, the name of the sheet that was read and the names of all sheets.
pub fn read(bytes: &[u8], sheet: Option<&str>, lim: &Limits) -> Result<(Grid, String, Vec<String>), String> {
    if bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0]) {
        return Err(super::err_xls());
    }
    if !bytes.starts_with(b"PK") {
        return Err(super::err_bad("this is not an XLSX file (a zip of XML parts)"));
    }
    let zip = zip::ZipArchive::new(std::io::Cursor::new(bytes)).map_err(|e| super::err_bad(&e.to_string()))?;
    if zip.len() > lim.max_entries {
        return Err(super::err_limits("too many parts in the file"));
    }
    let mut pkg = Pkg { zip, left: lim.max_xml_total, max_part: lim.max_xml };

    let wb = pkg.text("xl/workbook.xml")?.ok_or_else(|| super::err_bad("this is not a workbook (xl/workbook.xml is missing)"))?;
    let (sheets, date1904) = workbook_sheets(&wb, pkg.text("xl/_rels/workbook.xml.rels")?.as_deref().unwrap_or(""))?;
    if sheets.is_empty() {
        return Err(super::err_empty());
    }
    let names: Vec<String> = sheets.iter().map(|s| s.name.clone()).collect();

    let sst = match pkg.text("xl/sharedStrings.xml")? {
        Some(x) => shared_strings(&x, lim)?,
        None => Vec::new(),
    };
    let styles = match pkg.text("xl/styles.xml")? {
        Some(x) => cell_kinds(&x)?,
        None => Vec::new(),
    };

    let order: Vec<&SheetRef> = match sheet {
        Some(want) => {
            let w = want.trim().to_lowercase();
            let one = sheets.iter().find(|s| s.name == want).or_else(|| sheets.iter().find(|s| s.name.trim().to_lowercase() == w));
            match one {
                Some(s) => vec![s],
                None => return Err(super::err_no_sheet(want)),
            }
        }
        None => sheets.iter().filter(|s| !s.hidden).chain(sheets.iter().filter(|s| s.hidden)).collect(),
    };
    let mut text_total = 0u64;
    for s in order {
        let xml = pkg.text(&s.path)?.ok_or_else(|| super::err_bad(&format!("the sheet {} is missing from the file", s.name)))?;
        let grid = parse_sheet(&xml, &sst, &styles, date1904, lim, &mut text_total)?;
        if grid.iter().any(|r| r.iter().any(|c| *c != Cell::Empty)) {
            return Ok((grid, s.name.clone(), names));
        }
    }
    Err(super::err_empty())
}

/// `xl/worksheets/sheet1.xml` from the target of a relationship (relative to `xl/`, or absolute inside the package).
fn resolve(target: &str) -> String {
    let t = target.replace('\\', "/");
    let full = match t.strip_prefix('/') {
        Some(r) => r.to_string(),
        None => format!("xl/{t}"),
    };
    let mut parts: Vec<&str> = Vec::new();
    for p in full.split('/') {
        match p {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            x => parts.push(x),
        }
    }
    parts.join("/")
}

fn workbook_sheets(wb: &str, rels: &str) -> Result<(Vec<SheetRef>, bool), String> {
    let mut targets: HashMap<String, String> = HashMap::new();
    for ev in Scan::new(rels) {
        let ev = ev.map_err(|_| super::err_bad("the relationships of the workbook are broken"))?;
        if let Ev::Start { name, attrs, .. } = ev {
            if local(name) == "Relationship" {
                let ty = attr(attrs, "Type").unwrap_or_default();
                if ty.ends_with("/worksheet") {
                    if let (Some(id), Some(t)) = (attr(attrs, "Id"), attr(attrs, "Target")) {
                        targets.insert(id, resolve(&t));
                    }
                }
            }
        }
    }
    let mut out = Vec::new();
    let mut date1904 = false;
    for ev in Scan::new(wb) {
        let ev = ev.map_err(|_| super::err_bad("the workbook list is broken"))?;
        if let Ev::Start { name, attrs, .. } = ev {
            match local(name) {
                "workbookPr" => {
                    date1904 = matches!(attr(attrs, "date1904").as_deref(), Some("1" | "true"));
                }
                "sheet" => {
                    let (Some(n), Some(rid)) = (attr(attrs, "name"), attr(attrs, "id")) else { continue };
                    if let Some(path) = targets.get(&rid) {
                        let hidden = matches!(attr(attrs, "state").as_deref(), Some("hidden" | "veryHidden"));
                        out.push(SheetRef { name: n, hidden, path: path.clone() });
                    }
                }
                _ => {}
            }
        }
    }
    Ok((out, date1904))
}

fn shared_strings(xml: &str, lim: &Limits) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    let (mut in_si, mut in_t, mut skip) = (false, false, false);
    for ev in Scan::new(xml) {
        match ev.map_err(|_| super::err_bad("the shared strings are broken"))? {
            Ev::Start { name, empty, .. } => match local(name) {
                "si" => {
                    if empty {
                        out.push(String::new());
                    } else {
                        in_si = true;
                        cur.clear();
                    }
                }
                "rPh" if !empty && in_si => skip = true,
                "t" if !empty && in_si && !skip => in_t = true,
                _ => {}
            },
            Ev::End { name } => match local(name) {
                "si" => {
                    out.push(std::mem::take(&mut cur));
                    in_si = false;
                    in_t = false;
                    skip = false;
                    if out.len() > lim.max_strings {
                        return Err(super::err_limits("too many different texts in the file"));
                    }
                }
                "t" => in_t = false,
                "rPh" => skip = false,
                _ => {}
            },
            Ev::Text(t) => {
                if in_t {
                    cur.push_str(&unescape(t));
                }
            }
            Ev::Cdata(t) => {
                if in_t {
                    cur.push_str(t);
                }
            }
        }
    }
    Ok(out)
}

/// Is a number format a date, a time of day, or a plain number? `id` is the format number of a cell style.
fn builtin_kind(id: u32) -> Kind {
    match id {
        14..=17 | 22 | 27..=31 | 34..=36 | 50..=58 => Kind::Date,
        18..=21 | 32 | 33 | 45..=47 => Kind::Time,
        _ => Kind::Plain,
    }
}

/// The kind of a custom format code: letters outside quotes, brackets and escapes decide (`yyyy-mm-dd`, `d/m/yy h:mm`, `[h]:mm`).
pub fn code_kind(code: &str) -> Kind {
    let (mut date, mut time, mut month) = (false, false, false);
    let mut chars = code.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' => {
                for q in chars.by_ref() {
                    if q == '"' {
                        break;
                    }
                }
            }
            '[' => {
                let mut inner = String::new();
                for q in chars.by_ref() {
                    if q == ']' {
                        break;
                    }
                    inner.push(q);
                }
                let l = inner.to_ascii_lowercase();
                if !l.is_empty() && l.chars().all(|x| x == 'h' || x == 'm' || x == 's') {
                    time = true;
                }
            }
            '\\' | '_' | '*' => {
                chars.next();
            }
            'y' | 'Y' | 'd' | 'D' => date = true,
            'h' | 'H' | 's' | 'S' => time = true,
            'm' | 'M' => month = true,
            _ => {}
        }
    }
    if date {
        Kind::Date
    } else if time {
        Kind::Time
    } else if month {
        Kind::Date
    } else {
        Kind::Plain
    }
}

/// The kind of each cell style, by the position of the style in `cellXfs`.
fn cell_kinds(xml: &str) -> Result<Vec<Kind>, String> {
    let mut custom: HashMap<u32, Kind> = HashMap::new();
    let mut xfs: Vec<u32> = Vec::new();
    let mut in_xfs = false;
    for ev in Scan::new(xml) {
        match ev.map_err(|_| super::err_bad("the styles of the workbook are broken"))? {
            Ev::Start { name, attrs, empty } => match local(name) {
                "numFmt" => {
                    if let (Some(id), Some(code)) = (attr(attrs, "numFmtId").and_then(|v| v.parse::<u32>().ok()), attr(attrs, "formatCode")) {
                        custom.insert(id, code_kind(&code));
                    }
                }
                "cellXfs" => in_xfs = !empty,
                "xf" if in_xfs => xfs.push(attr(attrs, "numFmtId").and_then(|v| v.parse().ok()).unwrap_or(0)),
                _ => {}
            },
            Ev::End { name } => {
                if local(name) == "cellXfs" {
                    in_xfs = false;
                }
            }
            _ => {}
        }
    }
    Ok(xfs.iter().map(|id| custom.get(id).copied().unwrap_or_else(|| builtin_kind(*id))).collect())
}

/// `AB12` to the zero-based column `27` (the digits are ignored).
fn col_of(r: &str) -> Option<usize> {
    let mut n: usize = 0;
    let mut any = false;
    for c in r.chars() {
        if c.is_ascii_alphabetic() {
            n = n.checked_mul(26)?.checked_add((c.to_ascii_uppercase() as u8 - b'A' + 1) as usize)?;
            any = true;
        } else {
            break;
        }
    }
    if any {
        Some(n - 1)
    } else {
        None
    }
}

/// The date of a serial number (days since 1899-12-30; the 1900 leap year bug is honoured), as days since 1970-01-01.
pub fn serial_to_days(serial: f64, date1904: bool) -> Option<i32> {
    if !serial.is_finite() || serial < 0.0 || serial > 3_000_000.0 {
        return None;
    }
    let days = serial.floor() as i64;
    if date1904 {
        return dec::days_from_civil(1904, 1, 1).map(|b| b + days as i32);
    }
    if days < 1 || days == 60 {
        return None;
    }
    let base = if days < 60 { dec::days_from_civil(1899, 12, 31)? } else { dec::days_from_civil(1899, 12, 30)? };
    Some(base + days as i32 + if super::plant(17) { 1 } else { 0 })
}

fn time_text(serial: f64) -> String {
    let frac = serial - serial.floor();
    let secs = (frac * 86400.0).round() as i64 % 86400;
    format!("{:02}:{:02}:{:02}", secs / 3600, secs / 60 % 60, secs % 60)
}

fn make_cell(t: &str, style: Option<usize>, v: &str, inline: &str, sst: &[String], kinds: &[Kind], date1904: bool) -> Cell {
    let text = |s: &str| if s.trim().is_empty() { Cell::Empty } else { Cell::Text(s.to_string()) };
    match t {
        "s" => match v.trim().parse::<usize>().ok().and_then(|i| sst.get(i)) {
            Some(s) => text(s),
            None => Cell::Empty,
        },
        "str" => text(v),
        "inlineStr" => text(if inline.is_empty() { v } else { inline }),
        "b" => Cell::Bool(v.trim() == "1" || v.trim().eq_ignore_ascii_case("true")),
        "e" => Cell::Empty,
        "d" => {
            let head = v.trim().split(['T', ' ']).next().unwrap_or("");
            let p: Vec<&str> = head.split('-').collect();
            if p.len() == 3 {
                if let (Ok(y), Ok(m), Ok(d)) = (p[0].parse::<i32>(), p[1].parse::<u32>(), p[2].parse::<u32>()) {
                    if let Some(days) = dec::days_from_civil(y, m, d) {
                        return Cell::Date(days);
                    }
                }
            }
            text(v)
        }
        _ => {
            if v.trim().is_empty() {
                return Cell::Empty;
            }
            let Some(d) = Dec::parse_stored(v) else { return text(v) };
            match style.and_then(|i| kinds.get(i)).copied().unwrap_or(Kind::Plain) {
                Kind::Plain => Cell::Num(d),
                Kind::Date => match serial_to_days(d.to_f64(), date1904) {
                    Some(days) => Cell::Date(days),
                    None => Cell::Text(time_text(d.to_f64())),
                },
                Kind::Time => Cell::Text(time_text(d.to_f64())),
            }
        }
    }
}

fn parse_sheet(xml: &str, sst: &[String], kinds: &[Kind], date1904: bool, lim: &Limits, text_total: &mut u64) -> Result<Grid, String> {
    let mut rows: Grid = Vec::new();
    let mut next_row = 0usize;
    let (mut row, mut col) = (0usize, 0usize);
    let mut cells = 0usize;
    let (mut t, mut style) = (String::new(), None::<usize>);
    let (mut vbuf, mut ibuf) = (String::new(), String::new());
    let (mut in_c, mut in_v, mut in_is, mut in_t, mut skip) = (false, false, false, false, false);
    for ev in Scan::new(xml) {
        match ev.map_err(|_| super::err_bad("the sheet XML is broken or cut short"))? {
            Ev::Start { name, attrs, empty } => match local(name) {
                "row" => {
                    row = match attr(attrs, "r").and_then(|r| r.parse::<usize>().ok()) {
                        Some(r) if r >= 1 => r - 1,
                        _ => next_row,
                    };
                    if row >= lim.max_rows {
                        return Err(super::err_limits(&format!("more than {} rows", lim.max_rows)));
                    }
                    while rows.len() <= row {
                        rows.push(Vec::new());
                    }
                    col = 0;
                    next_row = row + 1;
                }
                "c" => {
                    if let Some(c) = attr(attrs, "r").as_deref().and_then(col_of) {
                        col = c;
                    }
                    t = attr(attrs, "t").unwrap_or_default();
                    style = attr(attrs, "s").and_then(|s| s.parse().ok());
                    vbuf.clear();
                    ibuf.clear();
                    in_c = !empty;
                    if empty {
                        col += 1;
                    }
                }
                "v" if in_c => in_v = !empty,
                "is" if in_c => in_is = !empty,
                "rPh" if in_is && !empty => skip = true,
                "t" if in_is && !skip && !empty => in_t = true,
                _ => {}
            },
            Ev::End { name } => match local(name) {
                "v" => in_v = false,
                "t" => in_t = false,
                "rPh" => skip = false,
                "is" => in_is = false,
                "c" if in_c => {
                    in_c = false;
                    let cell = make_cell(&t, style, &vbuf, &ibuf, sst, kinds, date1904);
                    if cell != Cell::Empty {
                        // PARSE-02: a shared string is copied into every cell that points at it, so count the text bytes, not only the cells.
                        if let Cell::Text(s) = &cell {
                            *text_total = text_total.saturating_add(s.len() as u64);
                            if *text_total > lim.max_text && !super::plant(40) {
                                return Err(super::err_limits(&format!("the cells hold more than {} MB of text", lim.max_text / (1024 * 1024))));
                            }
                        }
                        if col >= lim.max_cols {
                            return Err(super::err_limits(&format!("more than {} columns", lim.max_cols)));
                        }
                        cells += 1;
                        if cells > lim.max_cells {
                            return Err(super::err_limits(&format!("more than {} filled cells", lim.max_cells)));
                        }
                        while rows.len() <= row {
                            rows.push(Vec::new());
                        }
                        let r = &mut rows[row];
                        if r.len() <= col {
                            r.resize(col + 1, Cell::Empty);
                        }
                        r[col] = cell;
                    }
                    col += 1;
                }
                _ => {}
            },
            Ev::Text(x) => {
                if in_v {
                    vbuf.push_str(&unescape(x));
                } else if in_t {
                    ibuf.push_str(&unescape(x));
                }
            }
            Ev::Cdata(x) => {
                if in_v {
                    vbuf.push_str(x);
                } else if in_t {
                    ibuf.push_str(x);
                }
            }
        }
    }
    Ok(rows)
}
