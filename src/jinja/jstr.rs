//! A string that remembers which of its bytes came from DATA (the caller's messages, tool definitions, argument values) and which came
//! from the template itself. The project rule: text of a user never becomes a special token. The renderer's output is split by these
//! spans, so the tokenizer can parse special tokens only in the template's own text.
//!
//! The data spans are exact through concatenation, slicing, indexing, `trim`, `split` and `join`. Every other string operation is
//! CONSERVATIVE: when any input byte was data, the whole result counts as data (over-marking can only make a special token written by
//! the template be read as plain text; under-marking would let user text become a special token).

use super::plant;

#[derive(Clone, Debug, Default)]
pub struct JStr {
    pub text: String,
    /// Sorted, non-overlapping, non-adjacent byte ranges `[start, end)` of `text` that came from data.
    spans: Vec<(usize, usize)>,
}

impl PartialEq for JStr {
    fn eq(&self, other: &JStr) -> bool {
        self.text == other.text
    }
}

impl JStr {
    /// Text written by the template (or by the engine): special-token text in it is read as special.
    pub fn lit(s: impl Into<String>) -> JStr {
        JStr { text: s.into(), spans: Vec::new() }
    }

    /// Text that came from the caller's data: never read as a special token.
    pub fn data(s: impl Into<String>) -> JStr {
        let text: String = s.into();
        let spans = if text.is_empty() { Vec::new() } else { vec![(0, text.len())] };
        JStr { text, spans }
    }

    /// `data == true`: the whole string is data.
    pub fn from_flag(s: String, data: bool) -> JStr {
        if data {
            JStr::data(s)
        } else {
            JStr::lit(s)
        }
    }

    pub fn as_str(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn len(&self) -> usize {
        self.text.len()
    }

    pub fn char_len(&self) -> usize {
        self.text.chars().count()
    }

    /// True when at least one byte is data.
    pub fn has_data(&self) -> bool {
        !self.spans.is_empty()
    }

    fn add_span(&mut self, a: usize, b: usize) {
        if a >= b {
            return;
        }
        if let Some(last) = self.spans.last_mut() {
            if last.1 == a {
                last.1 = b;
                return;
            }
        }
        self.spans.push((a, b));
    }

    /// Appends `other`, keeping its data spans (shifted).
    pub fn push(&mut self, other: &JStr) {
        let off = self.text.len();
        self.text.push_str(&other.text);
        if plant(8) {
            return; // planted defect: the data tag of the right operand is lost through concatenation (`~`, `+`, output)
        }
        for &(a, b) in &other.spans {
            self.add_span(a + off, b + off);
        }
    }

    /// Appends template text (not data).
    pub fn push_lit(&mut self, s: &str) {
        self.text.push_str(s);
    }

    /// Appends text and marks it as data when `data` is true.
    pub fn push_flag(&mut self, s: &str, data: bool) {
        let off = self.text.len();
        self.text.push_str(s);
        if data {
            self.add_span(off, off + s.len());
        }
    }

    /// The bytes `[a, b)` (must lie on char boundaries) with the spans that overlap them.
    pub fn slice_bytes(&self, a: usize, b: usize) -> JStr {
        let b = b.min(self.text.len());
        if a >= b {
            return JStr::default();
        }
        let mut out = JStr { text: self.text[a..b].to_string(), spans: Vec::new() };
        for &(s, e) in &self.spans {
            let lo = s.max(a);
            let hi = e.min(b);
            if lo < hi {
                out.add_span(lo - a, hi - a);
            }
        }
        out
    }

    /// Byte offset of every char boundary, `chars + 1` entries (the last one is `len()`).
    pub fn boundaries(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.text.char_indices().map(|(i, _)| i).collect();
        v.push(self.text.len());
        v
    }

    /// The chars `[a, b)` (counted in chars, not bytes).
    pub fn slice_chars(&self, a: usize, b: usize) -> JStr {
        if self.text.is_ascii() {
            return self.slice_bytes(a.min(self.text.len()), b.min(self.text.len()));
        }
        let bd = self.boundaries();
        let n = bd.len() - 1;
        let a = a.min(n);
        let b = b.min(n);
        self.slice_bytes(bd[a], bd[b])
    }

    /// Splits into consecutive `(text, is_data)` pieces covering the whole string (empty pieces omitted).
    pub fn segments(&self) -> Vec<(String, bool)> {
        let mut out: Vec<(String, bool)> = Vec::new();
        let mut at = 0usize;
        for &(a, b) in &self.spans {
            if a > at {
                out.push((self.text[at..a].to_string(), false));
            }
            out.push((self.text[a..b].to_string(), true));
            at = b;
        }
        if at < self.text.len() {
            out.push((self.text[at..].to_string(), false));
        }
        out
    }

    /// The same text with every byte marked as data when any byte is data (the conservative result of a transforming operation).
    pub fn transformed(&self, new_text: String) -> JStr {
        JStr::from_flag(new_text, self.has_data())
    }

    /// Removes leading and trailing chars for which `pred` is true, keeping the spans exact.
    pub fn trim_matches(&self, left: bool, right: bool, pred: &dyn Fn(char) -> bool) -> JStr {
        let t = &self.text;
        let mut a = 0usize;
        let mut b = t.len();
        if left {
            for (i, c) in t.char_indices() {
                if pred(c) {
                    a = i + c.len_utf8();
                } else {
                    break;
                }
            }
        }
        if right && a < b {
            for (i, c) in t[a..].char_indices().rev() {
                if pred(c) {
                    b = a + i;
                } else {
                    break;
                }
            }
        }
        self.slice_bytes(a, b)
    }
}
