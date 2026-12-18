//! Display columns and the repaint of a line that is wider than the terminal (A19, item 12). Pure functions, no terminal calls.
//!
//! * `char_cols`: how many columns a character takes (0 for combining marks and zero-width characters, 2 for CJK and other wide
//!   characters, 1 for the rest). A small table, not the whole Unicode one: it covers the East Asian wide ranges and the usual
//!   zero-width ones. A terminal that disagrees on a rare character repaints a little off, never loses text.
//! * `layout`: the row and column where the end of the line and the cursor land for a terminal of a given width. A wide character that
//!   does not fit in the last column goes to the next row (the last column stays empty, as xterm and Windows Terminal do). A line that
//!   exactly fills a row puts the next position at column 0 of the next row.
//! * `Painter`: the bytes that repaint the block (prompt + line) and remember where the terminal cursor is inside it, so the next
//!   repaint can go back up over the wrapped rows. A line that fits in one row is painted with exactly the bytes of the old editor
//!   (`\r`, prompt, line, `ESC [ K`, `ESC [ n D`), so everything that looked at those bytes keeps working.
//! * `columns_text`: the list printed by a second Tab.

use super::lineedit::planted_a19;

/// Columns taken by one character on the screen.
pub fn char_cols(c: char) -> usize {
    let u = c as u32;
    let zero = matches!(u, 0x0300..=0x036F | 0x200B..=0x200F | 0x2060 | 0xFE00..=0xFE0F | 0x20D0..=0x20FF | 0xFEFF);
    if zero {
        return 0;
    }
    let wide = matches!(u,
        0x1100..=0x115F | 0x2E80..=0x303E | 0x3041..=0x33FF | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xA000..=0xA4CF | 0xAC00..=0xD7A3
        | 0xF900..=0xFAFF | 0xFE30..=0xFE6F | 0xFF00..=0xFF60 | 0xFFE0..=0xFFE6 | 0x1F300..=0x1F64F | 0x1F900..=0x1F9FF | 0x20000..=0x3FFFD);
    if wide && !planted_a19(8) {
        2
    } else {
        1
    }
}

/// Columns of a whole text.
pub fn text_cols(s: &str) -> usize {
    s.chars().map(char_cols).sum()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pos {
    pub row: usize,
    pub col: usize,
}

/// Where the text ends and where the cursor is, counted from the first column of the first row of the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub end: Pos,
    pub cur: Pos,
}

/// The position after writing `c` at `p`. `width` `None` = never wrap.
pub fn advance(p: Pos, c: char, width: Option<usize>) -> Pos {
    let n = char_cols(c);
    if n == 0 {
        return p;
    }
    let Some(w) = width.map(|w| w.max(2)) else {
        return Pos { row: p.row, col: p.col + n };
    };
    let mut q = p;
    if q.col + n > w {
        q = Pos { row: q.row + 1, col: 0 };
    }
    q.col += n;
    if q.col >= w && !planted_a19(9) {
        q = Pos { row: q.row + 1, col: 0 };
    }
    q
}

/// The layout of `prompt` followed by `buf`, with the cursor before `buf[cur]`.
pub fn layout(prompt: &str, buf: &[char], cur: usize, width: Option<usize>) -> Layout {
    let mut p = Pos { row: 0, col: 0 };
    for c in prompt.chars() {
        p = advance(p, c, width);
    }
    let mut at_cur = p;
    for (i, c) in buf.iter().enumerate() {
        if i == cur {
            at_cur = p;
        }
        p = advance(p, *c, width);
    }
    if cur >= buf.len() {
        at_cur = p;
    }
    Layout { end: p, cur: at_cur }
}

/// The rows of text that a terminal of `width` columns shows for `prompt` + `buf` (for the tests and for the scenarios of the
/// pseudo-terminal: the same rows a terminal draws).
pub fn rows_of(prompt: &str, buf: &[char], width: usize) -> Vec<String> {
    let w = width.max(2);
    let mut rows: Vec<String> = vec![String::new()];
    let mut col = 0usize;
    for c in prompt.chars().chain(buf.iter().copied()) {
        let n = char_cols(c);
        if n == 0 {
            rows.last_mut().unwrap().push(c);
            continue;
        }
        if col + n > w {
            rows.push(String::new());
            col = 0;
        }
        rows.last_mut().unwrap().push(c);
        col += n;
        if col >= w {
            rows.push(String::new());
            col = 0;
        }
    }
    if rows.len() > 1 && rows.last().is_some_and(|r| r.is_empty()) {
        rows.pop();
    }
    rows
}

/// Remembers how many rows the last paint used and which row of them holds the terminal cursor.
pub struct Painter {
    rows: usize,
    cur_row: usize,
}

impl Default for Painter {
    fn default() -> Self {
        Self::new()
    }
}

impl Painter {
    pub fn new() -> Self {
        Painter { rows: 1, cur_row: 0 }
    }

    /// The text that repaints the block and leaves the cursor at `cur`.
    pub fn paint(&mut self, prompt: &str, buf: &[char], cur: usize, width: Option<usize>) -> String {
        let l = layout(prompt, buf, cur, width);
        let rows = l.end.row + 1;
        let line: String = buf.iter().collect();
        let mut s = String::new();
        if self.rows == 1 && rows == 1 {
            // one row before and after: the bytes of the old editor
            s.push_str(&format!("\r{prompt}{line}\x1b[K"));
            let back = l.end.col.saturating_sub(l.cur.col);
            if back > 0 {
                s.push_str(&format!("\x1b[{back}D"));
            }
        } else {
            if self.cur_row > 0 && !planted_a19(10) {
                s.push_str(&format!("\x1b[{}A", self.cur_row));
            }
            s.push('\r');
            s.push_str(prompt);
            s.push_str(&line);
            if l.end.row > 0 && l.end.col == 0 {
                // the text fills its last row exactly: write a blank so the terminal really moves to the next row (the clear below removes it)
                s.push_str(" \r");
            }
            s.push_str("\x1b[J");
            if l.end.row > l.cur.row {
                s.push_str(&format!("\x1b[{}A", l.end.row - l.cur.row));
            }
            s.push('\r');
            if l.cur.col > 0 {
                s.push_str(&format!("\x1b[{}C", l.cur.col));
            }
        }
        self.rows = rows;
        self.cur_row = l.cur.row;
        s
    }

    /// Moves the cursor down to the last row of the block (before a newline is printed, so the text is not overwritten).
    pub fn to_end(&mut self) -> String {
        let n = (self.rows - 1).saturating_sub(self.cur_row);
        self.cur_row = self.rows - 1;
        if n > 0 {
            format!("\x1b[{n}B")
        } else {
            String::new()
        }
    }

    /// The cursor is at the start of a fresh row (after a newline was printed).
    pub fn reset(&mut self) {
        self.rows = 1;
        self.cur_row = 0;
    }
}

/// The candidates of a Tab as rows of columns that fit in `width` (rows joined with `\r\n`, no newline at the end).
pub fn columns_text(items: &[String], width: Option<usize>) -> String {
    let w = width.unwrap_or(80).max(20);
    let cell = items.iter().map(|s| text_cols(s)).max().unwrap_or(0) + 2;
    let per = (w / cell).max(1);
    let mut lines: Vec<String> = Vec::new();
    for chunk in items.chunks(per) {
        let mut l = String::new();
        for (i, it) in chunk.iter().enumerate() {
            l.push_str(it);
            if i + 1 < chunk.len() {
                l.push_str(&" ".repeat(cell - text_cols(it)));
            }
        }
        lines.push(l);
    }
    lines.join("\r\n")
}
