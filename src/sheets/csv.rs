//! CSV reader (RFC 4180 and the usual mess): quoted fields with embedded delimiters, quotes (`""`) and line breaks, CRLF, LF or CR line
//! ends, a byte order mark, UTF-8 first and Windows-1252 when the bytes are not UTF-8 (UTF-16 with a byte order mark too), and the delimiter
//! guessed from the first records (comma, semicolon, tab or bar). Empty lines are skipped. A quote that is never closed is an error.
//! The file is read into a grid of `Cell::Text` / `Cell::Empty`; typing is done later (`table.rs`).

use super::table::{Cell, Grid};

/// The text of the file. UTF-8 (with or without a BOM), UTF-16 with a BOM, or Windows-1252.
pub fn decode(bytes: &[u8]) -> String {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        return String::from_utf8_lossy(&bytes[3..]).into_owned();
    }
    if bytes.len() >= 2 && (bytes[..2] == [0xFF, 0xFE] || bytes[..2] == [0xFE, 0xFF]) {
        let le = bytes[0] == 0xFF;
        let units: Vec<u16> = bytes[2..].chunks_exact(2).map(|p| if le { u16::from_le_bytes([p[0], p[1]]) } else { u16::from_be_bytes([p[0], p[1]]) }).collect();
        return String::from_utf16_lossy(&units);
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => bytes.iter().map(|&b| cp1252(b)).collect(),
    }
}

/// Windows-1252: the 0x80 to 0x9F block differs from Latin-1.
fn cp1252(b: u8) -> char {
    const HIGH: [u16; 32] = [
        0x20AC, 0x81, 0x201A, 0x0192, 0x201E, 0x2026, 0x2020, 0x2021, 0x02C6, 0x2030, 0x0160, 0x2039, 0x0152, 0x8D, 0x017D, 0x8F, 0x90, 0x2018, 0x2019, 0x201C, 0x201D, 0x2022,
        0x2013, 0x2014, 0x02DC, 0x2122, 0x0161, 0x203A, 0x0153, 0x9D, 0x017E, 0x0178,
    ];
    if (0x80..0xA0).contains(&b) {
        char::from_u32(HIGH[(b - 0x80) as usize] as u32).unwrap_or('?')
    } else {
        b as char
    }
}

/// Why a parse stopped.
#[derive(Debug, PartialEq)]
pub enum CsvErr {
    OpenQuote,
    TooManyRows,
    TooWide,
    FieldTooLong,
}

/// Records of `text` split on `delim`. At most `max_records` records are read (`None` = all); a record wider than `max_cols` or a field
/// longer than `max_field` bytes is an error.
pub fn parse(text: &str, delim: char, max_records: Option<usize>, max_cols: usize, max_field: usize) -> Result<Vec<Vec<String>>, CsvErr> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut in_quotes = false;
    let mut quoted_field = false; // the field began with a quote
    let mut chars = text.chars().peekable();
    let mut pending = false; // something was read since the last record end
    let cap = max_records.unwrap_or(usize::MAX);
    while let Some(c) = chars.next() {
        // planted bug 13: a line break inside quotes ends the record
        if in_quotes && c == '\n' && super::plant(13) {
            in_quotes = false;
        }
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                field.push(c);
            }
            if field.len() > max_field {
                return Err(CsvErr::FieldTooLong);
            }
            continue;
        }
        match c {
            '"' if field.is_empty() && !quoted_field => {
                in_quotes = true;
                quoted_field = true;
                pending = true;
            }
            c if c == delim => {
                row.push(std::mem::take(&mut field));
                quoted_field = false;
                pending = true;
                if row.len() > max_cols {
                    return Err(CsvErr::TooWide);
                }
            }
            '\n' | '\r' => {
                if c == '\r' && chars.peek() == Some(&'\n') {
                    chars.next();
                }
                if pending || !field.is_empty() || !row.is_empty() {
                    row.push(std::mem::take(&mut field));
                    if row.len() > max_cols {
                        return Err(CsvErr::TooWide);
                    }
                    quoted_field = false;
                    // a line with one empty field is an empty line
                    if !(row.len() == 1 && row[0].is_empty()) {
                        rows.push(std::mem::take(&mut row));
                    } else {
                        row.clear();
                    }
                    pending = false;
                    if rows.len() >= cap {
                        return Ok(rows);
                    }
                }
            }
            c => {
                field.push(c);
                pending = true;
                if field.len() > max_field {
                    return Err(CsvErr::FieldTooLong);
                }
            }
        }
    }
    if in_quotes {
        return Err(CsvErr::OpenQuote);
    }
    if pending || !field.is_empty() || !row.is_empty() {
        row.push(field);
        if row.len() > max_cols {
            return Err(CsvErr::TooWide);
        }
        if !(row.len() == 1 && row[0].is_empty()) {
            rows.push(row);
        }
    }
    Ok(rows)
}

/// The delimiter that gives the most records of the same width (at least two columns), looking at the first records of a prefix.
pub fn sniff(text: &str) -> char {
    if super::plant(16) {
        return ',';
    }
    let mut end = text.len().min(256 * 1024);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let cut = end < text.len();
    let mut prefix = &text[..end];
    if cut {
        // drop the last (maybe half-read) line
        if let Some(p) = prefix.rfind('\n') {
            prefix = &prefix[..p];
        }
    }
    let mut best = (',', 0usize);
    for d in [',', ';', '\t', '|'] {
        let Ok(rows) = parse(prefix, d, Some(100), 1000, 1 << 20) else { continue };
        if rows.is_empty() {
            continue;
        }
        let mut counts: Vec<usize> = rows.iter().map(|r| r.len()).collect();
        counts.sort();
        let mode = counts[counts.len() / 2];
        if mode < 2 {
            continue;
        }
        let same = counts.iter().filter(|&&n| n == mode).count();
        let score = same * 1000 + mode;
        if score > best.1 {
            best = (d, score);
        }
    }
    best.0
}

/// The whole file as a grid of text cells (an empty or blank field is `Cell::Empty`).
pub fn read(bytes: &[u8], max_rows: usize, max_cols: usize) -> Result<Grid, CsvErr> {
    let text = decode(bytes);
    let delim = sniff(&text);
    let rows = parse(&text, delim, Some(max_rows + 1), max_cols, 1 << 20)?;
    if rows.len() > max_rows && !super::plant(22) {
        return Err(CsvErr::TooManyRows);
    }
    Ok(rows.into_iter().map(|r| r.into_iter().map(|f| if f.trim().is_empty() { Cell::Empty } else { Cell::Text(f) }).collect()).collect())
}
