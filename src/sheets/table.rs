//! The typed table of a spreadsheet question (A24-SHEETS): the raw grid that a reader produced (`csv.rs`, `xlsx.rs`) becomes columns with a
//! type (integer, decimal, date, text, boolean) and a header row when there is one.
//!
//! Numbers are `Dec` (exact), so a column of money sums without float drift. Text that looks like a number is a number only when EVERY
//! non-empty cell of the column reads as one (a column with one word in it stays text), and an id such as `007` stays text.

use std::cmp::Ordering;

use super::dec::{self, Dec};

/// One cell as a reader found it. A CSV cell is always `Text`; an XLSX cell keeps the type the file gave it.
#[derive(Clone, Debug, PartialEq)]
pub enum Cell {
    Empty,
    Text(String),
    Num(Dec),
    Bool(bool),
    Date(i32),
}

pub type Grid = Vec<Vec<Cell>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColType {
    Int,
    Dec,
    Date,
    Text,
    Bool,
}

impl ColType {
    pub fn name(self) -> &'static str {
        match self {
            ColType::Int => "integer",
            ColType::Dec => "decimal",
            ColType::Date => "date",
            ColType::Text => "text",
            ColType::Bool => "boolean",
        }
    }
    pub fn is_num(self) -> bool {
        matches!(self, ColType::Int | ColType::Dec)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Num(Dec),
    Date(i32),
    Text(String),
    Bool(bool),
}

impl Value {
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    /// How the value is written on the screen and in the template answer.
    pub fn show(&self) -> String {
        match self {
            Value::Null => String::new(),
            Value::Num(d) => d.to_string(),
            Value::Date(d) => dec::iso(*d),
            Value::Text(s) => s.clone(),
            Value::Bool(b) => b.to_string(),
        }
    }

    /// The key of a group: equal keys are equal values (numbers by value, text without case and edge spaces).
    pub fn key(&self) -> String {
        match self {
            Value::Null => "\u{0}null".to_string(),
            Value::Num(d) => format!("n{}", d.canon()),
            Value::Date(d) => format!("d{d}"),
            Value::Text(s) => format!("t{}", s.trim().to_lowercase()),
            Value::Bool(b) => format!("b{b}"),
        }
    }

    /// Order of two values of the same kind; `None` for different kinds (the executor refuses those before it gets here).
    pub fn order(&self, o: &Value) -> Option<Ordering> {
        match (self, o) {
            (Value::Num(a), Value::Num(b)) => Some(a.cmp_dec(b)),
            (Value::Date(a), Value::Date(b)) => Some(a.cmp(b)),
            (Value::Text(a), Value::Text(b)) => Some(a.trim().to_lowercase().cmp(&b.trim().to_lowercase())),
            (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Column {
    pub name: String,
    pub ty: ColType,
}

/// A typed table, stored by column.
#[derive(Clone, Debug)]
pub struct Table {
    pub label: String,
    pub sheet: String,
    pub sheets: Vec<String>,
    pub header: bool,
    pub cols: Vec<Column>,
    pub data: Vec<Vec<Value>>,
    pub rows: usize,
    /// Rows of the file above the first row that was read (empty rows are skipped).
    pub first_row: usize,
}

impl Table {
    pub fn cell(&self, c: usize, r: usize) -> &Value {
        &self.data[c][r]
    }

    /// The column called `name`: exact, then without case and edge spaces.
    pub fn find(&self, name: &str) -> Option<usize> {
        if let Some(i) = self.cols.iter().position(|c| c.name == name) {
            return Some(i);
        }
        let want = name.trim().to_lowercase();
        self.cols.iter().position(|c| c.name.trim().to_lowercase() == want)
    }

    /// Up to `n` first rows, as shown text.
    pub fn sample(&self, n: usize) -> Vec<Vec<String>> {
        (0..self.rows.min(n)).map(|r| (0..self.cols.len()).map(|c| self.data[c][r].show()).collect()).collect()
    }

    pub fn row_text(&self, r: usize) -> Vec<String> {
        (0..self.cols.len()).map(|c| self.data[c][r].show()).collect()
    }
}

// ------------------------------------------------------------------------------------------------ reading text as a value

#[derive(Clone, Copy, PartialEq)]
pub enum NumMode {
    /// `1,234.56`
    DotDecimal,
    /// `1.234,56`
    CommaDecimal,
}

fn groups_ok(int_part: &str, sep: char) -> bool {
    let parts: Vec<&str> = int_part.split(sep).collect();
    if parts.len() == 1 {
        return parts[0].bytes().all(|c| c.is_ascii_digit());
    }
    let first = parts[0];
    if first.is_empty() || first.len() > 3 || !first.bytes().all(|c| c.is_ascii_digit()) {
        return false;
    }
    parts[1..].iter().all(|p| p.len() == 3 && p.bytes().all(|c| c.is_ascii_digit()))
}

/// A number written as text: optional sign or accounting brackets, an optional currency sign, digits with thousands separators and one
/// decimal mark. Ids with leading zeros (`007`) and anything with letters are not numbers.
pub fn parse_number_text(text: &str, mode: NumMode) -> Option<Dec> {
    let mut s = text.trim().to_string();
    if s.is_empty() || s.len() > 60 {
        return None;
    }
    let mut neg = false;
    if s.starts_with('(') && s.ends_with(')') && s.len() > 2 {
        neg = true;
        s = s[1..s.len() - 1].trim().to_string();
    }
    s = s.replace('\u{2212}', "-").replace('\u{a0}', " ");
    for p in ["R$", "US$", "$", "\u{20ac}", "\u{a3}", "\u{a5}"] {
        if let Some(r) = s.strip_prefix(p) {
            s = r.trim().to_string();
        }
        if let Some(r) = s.strip_suffix(p) {
            s = r.trim().to_string();
        }
    }
    if let Some(r) = s.strip_prefix('-') {
        neg = !neg;
        s = r.trim().to_string();
    } else if let Some(r) = s.strip_prefix('+') {
        s = r.trim().to_string();
    }
    for p in ["R$", "US$", "$", "\u{20ac}", "\u{a3}", "\u{a5}"] {
        if let Some(r) = s.strip_prefix(p) {
            s = r.trim().to_string();
        }
    }
    if s.is_empty() {
        return None;
    }
    let (thousands, point) = match mode {
        NumMode::DotDecimal => (',', '.'),
        NumMode::CommaDecimal => ('.', ','),
    };
    if s.matches(point).count() > 1 {
        return None;
    }
    let (ip, fp) = match s.find(point) {
        Some(p) => (&s[..p], &s[p + point.len_utf8()..]),
        None => (s.as_str(), ""),
    };
    if !fp.bytes().all(|c| c.is_ascii_digit()) || !groups_ok(ip, thousands) {
        return None;
    }
    let int_digits: String = ip.chars().filter(|c| *c != thousands).collect();
    if int_digits.is_empty() && fp.is_empty() {
        return None;
    }
    // a leading zero is an id (007, 00123), except for 0 itself
    if int_digits.len() > 1 && int_digits.starts_with('0') && !super::plant(19) {
        return None;
    }
    let plain = if fp.is_empty() { int_digits } else { format!("{int_digits}.{fp}") };
    let d = Dec::parse(&plain)?;
    if neg {
        d.neg()
    } else {
        Some(d)
    }
}

/// `(a, b, year)` of a `a/b/yyyy`, `a-b-yyyy` or `a.b.yyyy` date, or `Iso(y, m, d)` for a year first. A time after the date is ignored.
enum DateShape {
    Iso(i32, u32, u32),
    Slash(u32, u32, i32),
}

fn date_shape(text: &str) -> Option<DateShape> {
    let t = text.trim();
    let head = t.split([' ', 'T']).next().unwrap_or("");
    if head.is_empty() || head.len() > 10 {
        return None;
    }
    let sep = ['-', '/', '.'].into_iter().find(|c| head.contains(*c))?;
    let parts: Vec<&str> = head.split(sep).collect();
    if parts.len() != 3 || parts.iter().any(|p| p.is_empty() || p.len() > 4 || !p.bytes().all(|c| c.is_ascii_digit())) {
        return None;
    }
    let n: Vec<i32> = parts.iter().map(|p| p.parse().unwrap_or(-1)).collect();
    if parts[0].len() == 4 {
        Some(DateShape::Iso(n[0], n[1] as u32, n[2] as u32))
    } else if parts[2].len() == 4 && parts[0].len() <= 2 && parts[1].len() <= 2 {
        Some(DateShape::Slash(n[0] as u32, n[1] as u32, n[2]))
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq)]
pub enum DateOrder {
    DayFirst,
    MonthFirst,
}

/// The order of `a/b/yyyy` dates in a column: a number above 12 in the first place means day first, in the second month first;
/// when the column does not tell, day first. `None` when it tells both (it is not a date column).
pub fn date_order(texts: &[&str]) -> Option<DateOrder> {
    let (mut day_first, mut month_first) = (false, false);
    for t in texts {
        if let Some(DateShape::Slash(a, b, _)) = date_shape(t) {
            if a > 12 {
                day_first = true;
            }
            if b > 12 {
                month_first = true;
            }
        }
    }
    match (day_first, month_first) {
        (true, true) => None,
        (false, true) => Some(DateOrder::MonthFirst),
        _ => Some(DateOrder::DayFirst),
    }
}

pub fn parse_date_text(text: &str, order: DateOrder) -> Option<i32> {
    match date_shape(text)? {
        DateShape::Iso(y, m, d) => dec::days_from_civil(y, m, d),
        DateShape::Slash(a, b, y) => match order {
            DateOrder::DayFirst => dec::days_from_civil(y, b, a),
            DateOrder::MonthFirst => dec::days_from_civil(y, a, b),
        },
    }
}

/// `true`/`false` in any case.
pub fn parse_bool_text(text: &str) -> Option<bool> {
    match text.trim().to_ascii_lowercase().as_str() {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

// ------------------------------------------------------------------------------------------------ typing

fn cell_text(c: &Cell) -> String {
    match c {
        Cell::Empty => String::new(),
        Cell::Text(s) => s.clone(),
        Cell::Num(d) => d.to_string(),
        Cell::Bool(b) => b.to_string(),
        Cell::Date(d) => dec::iso(*d),
    }
}

fn is_empty_cell(c: &Cell) -> bool {
    match c {
        Cell::Empty => true,
        Cell::Text(s) => s.trim().is_empty(),
        _ => false,
    }
}

/// Does a text cell look like something other than words (a number, a date, a boolean)? Used to tell a header row from data.
fn looks_typed(c: &Cell) -> bool {
    match c {
        Cell::Text(s) => parse_number_text(s, NumMode::DotDecimal).is_some() || parse_number_text(s, NumMode::CommaDecimal).is_some() || date_shape(s).is_some() && parse_date_text(s, DateOrder::DayFirst).is_some() || parse_bool_text(s).is_some(),
        Cell::Empty => false,
        _ => true,
    }
}

/// The first row is a header when every filled cell is words (not a number, a date or a boolean), at least one cell is filled, the names are
/// different from each other. A file of one row of words has a header and no data (an error).
pub fn looks_like_header(rows: &Grid) -> bool {
    let Some(first) = rows.first() else { return false };
    if super::plant(18) {
        return true;
    }
    let filled: Vec<&Cell> = first.iter().filter(|c| !is_empty_cell(c)).collect();
    if filled.is_empty() || filled.iter().any(|c| looks_typed(c)) {
        return false;
    }
    let mut names: Vec<String> = filled.iter().map(|c| cell_text(c).trim().to_lowercase()).collect();
    let n = names.len();
    names.sort();
    names.dedup();
    names.len() == n
}

enum Plan {
    Bool,
    Num(NumMode),
    Date(DateOrder),
    Text,
}

fn plan_for(cells: &[&Cell]) -> Plan {
    if cells.is_empty() {
        return Plan::Text;
    }
    if cells.iter().all(|c| matches!(c, Cell::Bool(_)) || matches!(c, Cell::Text(s) if parse_bool_text(s).is_some())) {
        return Plan::Bool;
    }
    for mode in [NumMode::DotDecimal, NumMode::CommaDecimal] {
        if cells.iter().all(|c| match c {
            Cell::Num(_) => true,
            Cell::Text(s) => parse_number_text(s, mode).is_some(),
            _ => false,
        }) {
            return Plan::Num(mode);
        }
    }
    let texts: Vec<&str> = cells.iter().filter_map(|c| if let Cell::Text(s) = c { Some(s.as_str()) } else { None }).collect();
    if let Some(order) = date_order(&texts) {
        if cells.iter().all(|c| match c {
            Cell::Date(_) => true,
            Cell::Text(s) => parse_date_text(s, order).is_some(),
            _ => false,
        }) {
            return Plan::Date(order);
        }
    }
    Plan::Text
}

/// Names for the columns: the header cells (empty ones become `Column N`, repeated ones get ` (2)`, ` (3)`), or `Column N`.
fn column_names(header: Option<&Vec<Cell>>, n: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(n);
    for i in 0..n {
        let base = match header.and_then(|h| h.get(i)) {
            Some(c) => cell_text(c).split_whitespace().collect::<Vec<_>>().join(" "),
            None => String::new(),
        };
        let base = if base.is_empty() { format!("Column {}", i + 1) } else { base };
        let mut name = base.clone();
        let mut k = 2;
        while out.iter().any(|o| o.to_lowercase() == name.to_lowercase()) {
            name = format!("{base} ({k})");
            k += 1;
        }
        out.push(name);
    }
    out
}

/// Builds the typed table from a grid. `header`: `Some(true/false)` forces the choice, `None` detects it. Leading empty rows are skipped.
pub fn build(mut grid: Grid, header: Option<bool>, label: &str, sheet: &str, sheets: Vec<String>) -> Result<Table, String> {
    let skipped = grid.iter().take_while(|r| r.iter().all(is_empty_cell)).count();
    grid.drain(..skipped);
    // blank lines between records are not records
    grid.retain(|r| !r.iter().all(is_empty_cell));
    if grid.is_empty() {
        return Err(super::err_empty());
    }
    let width = grid.iter().map(|r| r.iter().rposition(|c| !is_empty_cell(c)).map(|p| p + 1).unwrap_or(0)).max().unwrap_or(0);
    if width == 0 {
        return Err(super::err_empty());
    }
    let has_header = header.unwrap_or_else(|| looks_like_header(&grid));
    let names = column_names(if has_header { grid.first() } else { None }, width);
    let body = if has_header { &grid[1..] } else { &grid[..] };
    let rows = body.len();
    if rows == 0 {
        return Err(super::err_empty());
    }
    if rows.saturating_mul(width) > super::MAX_CELLS {
        return Err(super::err_limits(&format!("more than {} cells", super::MAX_CELLS)));
    }
    let empty = Cell::Empty;
    let mut cols = Vec::with_capacity(width);
    let mut data = Vec::with_capacity(width);
    for c in 0..width {
        let cells: Vec<&Cell> = body.iter().map(|r| r.get(c).unwrap_or(&empty)).collect();
        let filled: Vec<&Cell> = cells.iter().copied().filter(|x| !is_empty_cell(x)).collect();
        let plan = plan_for(&filled);
        let (ty, values) = convert(&cells, &plan);
        cols.push(Column { name: names[c].clone(), ty });
        data.push(values);
    }
    Ok(Table { label: label.to_string(), sheet: sheet.to_string(), sheets, header: has_header, cols, data, rows, first_row: skipped })
}

fn convert(cells: &[&Cell], plan: &Plan) -> (ColType, Vec<Value>) {
    match plan {
        Plan::Bool => (
            ColType::Bool,
            cells
                .iter()
                .map(|c| match c {
                    Cell::Bool(b) => Value::Bool(*b),
                    Cell::Text(s) => parse_bool_text(s).map(Value::Bool).unwrap_or(Value::Null),
                    _ => Value::Null,
                })
                .collect(),
        ),
        Plan::Num(mode) => {
            let mut vals: Vec<Option<Dec>> = cells
                .iter()
                .map(|c| match c {
                    Cell::Num(d) => Some(*d),
                    Cell::Text(s) => parse_number_text(s, *mode),
                    _ => None,
                })
                .collect();
            // every number of the column gets the same decimals (money shows as 12.50, not 12.5), as far as it fits
            let max_s = vals.iter().flatten().map(|d| d.s).max().unwrap_or(0);
            for v in vals.iter_mut().flatten() {
                if let Some(up) = v.rescale_up(max_s) {
                    *v = up;
                }
            }
            let ty = if max_s == 0 { ColType::Int } else { ColType::Dec };
            (ty, vals.into_iter().map(|v| v.map(Value::Num).unwrap_or(Value::Null)).collect())
        }
        Plan::Date(order) => (
            ColType::Date,
            cells
                .iter()
                .map(|c| match c {
                    Cell::Date(d) => Value::Date(*d),
                    Cell::Text(s) => parse_date_text(s, *order).map(Value::Date).unwrap_or(Value::Null),
                    _ => Value::Null,
                })
                .collect(),
        ),
        Plan::Text => (
            ColType::Text,
            cells
                .iter()
                .map(|c| {
                    if is_empty_cell(c) {
                        Value::Null
                    } else {
                        Value::Text(cell_text(c).trim().to_string())
                    }
                })
                .collect(),
        ),
    }
}
