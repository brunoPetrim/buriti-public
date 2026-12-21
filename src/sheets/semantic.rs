//! A cheap SEMANTIC check of a query against the QUESTION (A34-SHEETS, ROADMAP item 92). The checker of `sheetq.rs` proves that a query is VALID; it cannot
//! know that it MEANS the question. With small models the common failure is a valid query that leaves out something the person named (the region filter,
//! the product). This file is pure and deterministic (no model, no I/O) and answers three questions:
//!
//! 1. `mentions`: which columns and which VALUES of the table does the question name? A column is named when its whole name is a phrase of the question;
//!    a value is named when the whole value of a text column is a phrase of the question. Matching ignores case, accents, punctuation and a final plural
//!    "s", and works on whole words (the value "Pear" is not found in "pearl").
//! 2. `uses` / `missing`: which columns (with their role) and which literals does the query use? Every named column and value that the query does not
//!    use is returned as one English sentence ("the question mentions ... but the query does not use it"). The flow in `ask.rs` asks the model once more
//!    with those sentences and, if they remain, ANSWERS WITH A WARNING instead of a confident number.
//! 3. `pick_ambiguity`: a word of the question that fits two columns ("date" for "Order Date" and "Ship Date", or a value found in two columns) when the
//!    query used one of them: the person is asked to pick, the program does not guess.
//!
//! Limits (said on purpose): only text columns are searched for values (at most `MAX_DISTINCT` distinct values per column); the language of the
//! question is read as written (no translation: a question in Portuguese names a column or value only when it uses the table's own words, and the stop-word
//! list is English); a column named by the question is not demanded when the query counts rows (`count` without a column), because "how many orders" is
//! an honest query with no column.

use std::collections::HashSet;

use serde_json::Value as J;

use super::{
    plant34,
    table::{ColType, Table, Value},
};

/// Longest phrase (in words) of the question that is looked up.
const MAX_NGRAM: usize = 6;
/// Distinct values per text column that are looked at.
const MAX_DISTINCT: usize = 5000;
/// Columns offered to the person when a word is ambiguous.
pub const MAX_OPTIONS: usize = 6;

/// Words that name no column (English question words and the words of an aggregate).
const STOP: &[&str] = &[
    "the", "and", "for", "per", "with", "from", "that", "this", "what", "which", "how", "many", "much", "are", "was", "were", "who", "whom", "when", "where",
    "show", "list", "give", "tell", "all", "any", "each", "every", "total", "sum", "average", "avg", "mean", "median", "number", "count", "most", "least",
    "top", "biggest", "largest", "smallest", "highest", "lowest", "first", "last", "than", "then", "has", "have", "had", "does", "did", "not", "its", "their",
    "our", "your", "about", "between", "sorted", "order", "rows", "row", "there", "can", "you", "please",
];

fn strip_accent(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'ç' => 'c',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'ñ' => 'n',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'ý' | 'ÿ' => 'y',
        other => other,
    }
}

/// Lower case, accents removed, every other character that is not a letter or a digit read as a space.
pub fn fold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let lowered: Vec<char> = if plant34(2) { vec![ch] } else { ch.to_lowercase().collect() };
        for lc in lowered {
            let c = if plant34(1) { lc } else { strip_accent(lc) };
            out.push(if c.is_alphanumeric() { c } else { ' ' });
        }
    }
    out
}

/// One word without a final plural "s" (words of 3 letters or fewer and "ss" endings stay).
fn stem(w: &str) -> String {
    if w.chars().count() > 3 && w.ends_with('s') && !w.ends_with("ss") {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}

/// The folded, stemmed words of a text.
pub fn words(s: &str) -> Vec<String> {
    fold(s).split_whitespace().map(stem).collect()
}

/// The words of a text joined by single spaces (the form that is compared).
pub fn phrase(s: &str) -> String {
    words(s).join(" ")
}

fn grams(ws: &[String]) -> HashSet<String> {
    let mut g = HashSet::new();
    for i in 0..ws.len() {
        for n in 1..=MAX_NGRAM.min(ws.len() - i) {
            g.insert(ws[i..i + n].join(" "));
        }
    }
    g
}

/// `needle` is a whole-word phrase of `hay` (both already folded and joined by single spaces).
fn has_phrase(hay: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    if plant34(6) {
        return hay.contains(needle);
    }
    format!(" {hay} ").contains(&format!(" {needle} "))
}

// ------------------------------------------------------------------------------------------------ what the question names

/// A word of the question that fits more than one column.
#[derive(Clone, Debug, PartialEq)]
pub struct Ambiguity {
    /// The word, or the value, as the question wrote it (folded).
    pub word: String,
    /// The candidate columns (indexes), at most `MAX_OPTIONS`.
    pub cols: Vec<usize>,
    /// For a value found in several columns: its phrase (to see whether the query used it).
    pub value: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Mentions {
    /// Columns whose whole name is a phrase of the question.
    pub columns: Vec<usize>,
    /// Values of text columns that are a phrase of the question: (column, the value as the table writes it, its phrase).
    pub values: Vec<(usize, String, String)>,
    pub ambiguous: Vec<Ambiguity>,
}

/// What the question names, read against the header and the distinct values of the text columns of the table.
pub fn mentions(question: &str, t: &Table) -> Mentions {
    let qw = words(question);
    let g = grams(&qw);
    let qjoined = qw.join(" ");
    let hit = |p: &str| if plant34(6) { qjoined.contains(p) } else { g.contains(p) };
    let mut m = Mentions::default();
    let col_words: Vec<Vec<String>> = t.cols.iter().map(|c| words(&c.name)).collect();
    for (i, cw) in col_words.iter().enumerate() {
        let p = cw.join(" ");
        if !p.is_empty() && hit(&p) {
            m.columns.push(i);
        }
    }
    if !plant34(3) {
        let mut done: HashSet<(usize, String)> = HashSet::new();
        for (ci, c) in t.cols.iter().enumerate() {
            if c.ty != ColType::Text {
                continue;
            }
            let mut seen: HashSet<&str> = HashSet::new();
            for v in &t.data[ci] {
                let Value::Text(s) = v else { continue };
                if !seen.insert(s.as_str()) {
                    continue;
                }
                if seen.len() > MAX_DISTINCT {
                    break;
                }
                let p = phrase(s);
                if p.chars().count() >= 2 && hit(&p) && done.insert((ci, p.clone())) {
                    m.values.push((ci, s.trim().to_string(), p));
                }
            }
        }
    }
    // ambiguity 1: one value found in several columns, none of which the question names
    let mut by_value: Vec<(String, String, Vec<usize>)> = Vec::new();
    for (ci, raw, p) in &m.values {
        match by_value.iter_mut().find(|(q, _, _)| q == p) {
            Some((_, _, cols)) => {
                if !cols.contains(ci) {
                    cols.push(*ci)
                }
            }
            None => by_value.push((p.clone(), raw.clone(), vec![*ci])),
        }
    }
    for (p, raw, cols) in &by_value {
        let named = !plant34(4) && cols.iter().any(|c| m.columns.contains(c));
        if cols.len() >= 2 && !named {
            m.ambiguous.push(Ambiguity { word: raw.clone(), cols: cols.iter().copied().take(MAX_OPTIONS).collect(), value: Some(p.clone()) });
        }
    }
    // ambiguity 2: one word of the question that is a word of the names of several columns, none of which the question names whole
    let covered: HashSet<String> = m.values.iter().flat_map(|(_, _, p)| p.split(' ').map(str::to_string).collect::<Vec<_>>()).collect();
    let mut seen_words: HashSet<&str> = HashSet::new();
    for w in &qw {
        if w.chars().count() < 3 || STOP.contains(&w.as_str()) || covered.contains(w.as_str()) || !seen_words.insert(w.as_str()) {
            continue;
        }
        let cands: Vec<usize> = (0..t.cols.len()).filter(|&i| col_words[i].iter().any(|x| x == w)).collect();
        let named = !plant34(4) && cands.iter().any(|c| m.columns.contains(c));
        if cands.len() >= 2 && !named {
            m.ambiguous.push(Ambiguity { word: w.clone(), cols: cands.into_iter().take(MAX_OPTIONS).collect(), value: None });
        }
    }
    m
}

// ------------------------------------------------------------------------------------------------ what the query uses

/// The columns (with the roles they play) and the literals of a query written as JSON.
#[derive(Clone, Debug, Default)]
pub struct Uses {
    /// (column index, roles in the order first seen): "shown", "aggregate", "filter", "group".
    pub cols: Vec<(usize, Vec<&'static str>)>,
    /// The phrases of every literal (`lit`, the `values` of an `in`, the `text` of a `contains`).
    pub lits: Vec<String>,
    /// The query counts rows (`count` without a column): it needs no column.
    pub counts_rows: bool,
}

impl Uses {
    fn add_col(&mut self, i: usize, role: &'static str) {
        match self.cols.iter_mut().find(|(c, _)| *c == i) {
            Some((_, roles)) => {
                if !roles.contains(&role) {
                    roles.push(role)
                }
            }
            None => self.cols.push((i, vec![role])),
        }
    }
    fn add_lit(&mut self, v: &J) {
        let p = match v {
            J::String(s) => phrase(s),
            J::Number(n) => phrase(&n.to_string()),
            _ => String::new(),
        };
        if !p.is_empty() {
            self.lits.push(p);
        }
    }
    pub fn has_col(&self, i: usize) -> bool {
        self.cols.iter().any(|(c, _)| *c == i)
    }
    /// Some literal of the query is the phrase `p` or contains it as whole words.
    pub fn has_lit(&self, p: &str) -> bool {
        self.lits.iter().any(|l| l == p || has_phrase(l, p))
    }
}

fn walk(j: &J, t: &Table, role: &'static str, u: &mut Uses) {
    match j {
        J::Object(m) => {
            if let Some(name) = m.get("col").and_then(J::as_str) {
                if let Some(i) = t.find(name) {
                    u.add_col(i, role);
                }
                return;
            }
            if let Some(l) = m.get("lit") {
                u.add_lit(l);
                return;
            }
            for (k, v) in m {
                match k.as_str() {
                    "text" => u.add_lit(v),
                    "values" => {
                        if let Some(a) = v.as_array() {
                            for x in a {
                                u.add_lit(x);
                            }
                        }
                    }
                    _ => walk(v, t, role, u),
                }
            }
        }
        J::Array(a) => {
            for v in a {
                walk(v, t, role, u);
            }
        }
        _ => {}
    }
}

/// What the (checked, repaired) query uses.
pub fn uses(j: &J, t: &Table) -> Uses {
    let mut u = Uses::default();
    if let Some(sel) = j.get("select").and_then(J::as_array) {
        for it in sel {
            let agg = it.get("agg").and_then(J::as_str);
            if agg == Some("count") && it.get("expr").is_none() {
                u.counts_rows = true;
            }
            if let Some(e) = it.get("expr") {
                walk(e, t, if agg.is_some() { "aggregate" } else { "shown" }, &mut u);
            }
        }
    }
    if !plant34(5) {
        if let Some(w) = j.get("where") {
            walk(w, t, "filter", &mut u);
        }
    }
    if let Some(g) = j.get("group_by") {
        walk(g, t, "group", &mut u);
    }
    u
}

/// The columns the query used, with their type and roles, for the screen.
pub fn col_uses(u: &Uses, t: &Table) -> Vec<(String, String, Vec<String>)> {
    u.cols.iter().map(|(i, roles)| (t.cols[*i].name.clone(), t.cols[*i].ty.name().to_string(), roles.iter().map(|r| r.to_string()).collect())).collect()
}

// ------------------------------------------------------------------------------------------------ the verdict

/// One sentence for everything the question names and the query leaves out (empty = the query uses all of it).
pub fn missing(m: &Mentions, u: &Uses, t: &Table) -> Vec<String> {
    let mut out = Vec::new();
    if !(u.counts_rows && !plant34(7)) {
        for &c in &m.columns {
            if !u.has_col(c) {
                out.push(format!("the question mentions the column \"{}\" but the query does not use it", t.cols[c].name));
            }
        }
    }
    for (ci, raw, p) in &m.values {
        if !u.has_lit(p) {
            out.push(format!("the question mentions \"{raw}\" (a value of the column \"{}\") but the query does not use it", t.cols[*ci].name));
        }
    }
    out
}

/// The first ambiguity the person has to settle: a word that fits several columns when the query used one of them (it guessed), or a value found in
/// several columns when the query used it. A word that no query part touches is not asked about (a count of rows needs no column).
pub fn pick_ambiguity(m: &Mentions, u: &Uses) -> Option<Ambiguity> {
    m.ambiguous.iter().find(|a| plant34(10) || a.cols.iter().any(|c| u.has_col(*c)) || a.value.as_ref().is_some_and(|p| u.has_lit(p))).cloned()
}

/// What the model is told when the query leaves out something the question names.
pub fn semantic_note(miss: &[String]) -> String {
    format!(
        "That query is valid but it does not match the question: {}. Write the corrected query as ONE JSON object that uses every column and value the question names (as a filter, a grouping or an aggregate), only the columns that exist and the language described.",
        miss.join("; ")
    )
}

/// The sentence of the "choose" answer.
pub fn choose_text(a: &Ambiguity, t: &Table) -> String {
    let names: Vec<String> = a.cols.iter().map(|&c| format!("\"{}\"", t.cols[c].name)).collect();
    format!("\"{}\" fits more than one column ({}); say which one you mean.", a.word, names.join(", "))
}
