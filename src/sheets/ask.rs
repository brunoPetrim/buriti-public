//! The question flow (A24-SHEETS): the schema of the table (column names, types and three sample rows, NEVER the whole file) goes to the model with a
//! description of the query language; the model writes ONE query as JSON under a grammar made from the schema of the language (`jsonschema.rs`; the
//! own engine applies it, the llama.cpp engine does not, so the checker is what really guards); the program checks the query (`crate::sheetq::check`),
//! retries ONCE with the refusal text, runs it itself and words the answer from the result rows with a fixed template (no second model call: the
//! numbers in the answer are the program's, a model could only get them wrong).
//!
//! The model sits behind the `Model` trait so the tests use a scripted fake.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Value as J};

use super::{
    semantic,
    table::{Table, Value},
};
use crate::{
    errcode::{coded, coded_owned},
    grammar::Grammar,
    sheetq::{self, Output, Query, RunLimits},
};

/// Longest question that is accepted (characters).
pub const MAX_QUESTION_CHARS: usize = 1000;
/// Longest reply of the model that is looked at (characters).
pub const MAX_REPLY_CHARS: usize = 8000;
/// Sample rows that go to the model.
pub const SAMPLE_ROWS: usize = 3;
/// Columns that are listed in the prompt (the rest is counted).
pub const MAX_PROMPT_COLS: usize = 60;
/// Characters of one sample cell and of a column name in the prompt.
const CELL_CHARS: usize = 40;
const NAME_CHARS: usize = 80;
/// Rows of the result that are sent to the screen.
pub const MAX_RESULT_ROWS: usize = 100;

/// Something that answers a chat with a grammar. The real one is the loaded engine (`api.rs`).
#[async_trait]
pub trait Model: Send + Sync {
    /// `messages` are `(role, content)`; the reply is the text of the answer.
    async fn complete(&self, messages: &[(String, String)], grammar: Option<Arc<Grammar>>) -> Result<String, String>;
}

// ------------------------------------------------------------------------------------------------ prompt and schema

pub fn system_prompt() -> String {
    r#"You turn a question about a spreadsheet into ONE query written in a small JSON language. You never compute anything: the program runs the query on the whole file and shows the result. Answer with the JSON object only, with the keys in the order written here.

The language:
- "select": a list of items. An item is {"expr": E} or {"agg": "count|sum|avg|min|max|median", "as": "name", "expr": E}. count may leave out "expr" to count rows.
- "where": a condition C (optional). "group_by": a list of expressions (optional). "order_by": [{"by": "name of a select item", "desc": true}] (optional). "limit": a whole number (optional).
- E (an expression) is {"col": "Column name"} or {"lit": "text" or a number or true or false} or {"fn": "year|month|day|weekday|abs|round|lower|upper", "of": E} or {"l": E, "op": "add|sub|mul|div", "r": E}.
- C (a condition) is {"cmp": "eq|ne|lt|le|gt|ge", "l": E, "r": E} or {"contains": E, "text": "words"} or {"between": E, "hi": E, "lo": E} or {"in": E, "values": [literals]} or {"empty": E} or {"and": [C, ...]} or {"or": [C, ...]} or {"not": C}.

Rules: use the column names exactly as they are listed. Write dates as 2024-03-31. A total, an average, a smallest or a largest value is an aggregate WITH "expr": sum, avg, min, max (never a bare column, never count). When a select item is an aggregate or "group_by" is used, every other select item must also be in "group_by". For a top N use "order_by" with "desc": true and "limit": N; "by" repeats the "as" name of a select item exactly. Text comparisons ignore upper and lower case. Only use the columns that exist.

Examples (made-up columns, only to show the shape):
Question: total amount per region, biggest first
{"select":[{"expr":{"col":"Region"}},{"agg":"sum","as":"total","expr":{"col":"Amount"}}],"group_by":[{"col":"Region"}],"order_by":[{"by":"total","desc":true}]}
Question: how many orders in 2023 from Brazil
{"select":[{"agg":"count","as":"orders"}],"where":{"and":[{"cmp":"eq","l":{"fn":"year","of":{"col":"Date"}},"r":{"lit":2023}},{"cmp":"eq","l":{"col":"Country"},"r":{"lit":"Brazil"}}]}}
Question: total amount in Peru
{"select":[{"agg":"sum","as":"total","expr":{"col":"Amount"}}],"where":{"cmp":"eq","l":{"col":"Country"},"r":{"lit":"Peru"}}}
Question: the largest amount in one row
{"select":[{"agg":"max","as":"largest","expr":{"col":"Amount"}}]}"#
        .to_string()
}

fn clip(s: &str, n: usize) -> String {
    let t: String = s.chars().take(n).collect();
    if s.chars().count() > n {
        format!("{t}...")
    } else {
        t
    }
}

/// What the model is told about the table: the name, the size, every column with its type, and `SAMPLE_ROWS` rows. Not a cell more.
pub fn table_prompt(t: &Table, question: &str) -> String {
    let mut s = String::new();
    let what = if t.sheet.is_empty() { t.label.clone() } else { format!("{} (sheet {})", t.label, t.sheet) };
    s.push_str(&format!("Spreadsheet: {what}\nRows: {}\nColumns:\n", t.rows));
    for (i, c) in t.cols.iter().enumerate().take(MAX_PROMPT_COLS) {
        s.push_str(&format!("{}. \"{}\" ({})\n", i + 1, clip(&c.name, NAME_CHARS), c.ty.name()));
    }
    if t.cols.len() > MAX_PROMPT_COLS {
        s.push_str(&format!("... and {} more columns\n", t.cols.len() - MAX_PROMPT_COLS));
    }
    s.push_str(&format!("The first {} rows, as lists in the order of the columns:\n", SAMPLE_ROWS.min(t.rows)));
    let n = if super::plant(11) { SAMPLE_ROWS + 5 } else { SAMPLE_ROWS };
    for r in 0..t.rows.min(n) {
        let cells: Vec<String> = (0..t.cols.len().min(MAX_PROMPT_COLS)).map(|c| clip(&t.data[c][r].show(), CELL_CHARS)).collect();
        s.push_str(&serde_json::to_string(&cells).unwrap_or_default());
        s.push('\n');
    }
    s.push_str(&format!("\nQuestion: {question}\n"));
    s
}

fn lit_schema() -> J {
    json!({"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}]})
}

/// The JSON Schema of the query language (the model's output is generated under the grammar made from it; `jsonschema.rs` supports every keyword used).
pub fn query_schema() -> J {
    // NOTE: the grammar writes the members of an object in the alphabetical order of their names (serde_json maps are sorted, required members first),
    // so the prompt above lists the keys in that order too.
    let mut fns = vec!["year", "month", "day", "weekday", "abs", "round", "lower", "upper"];
    // planted bug 27: a function outside the language is allowed by the grammar
    if super::plant(27) {
        fns.push("system");
    }
    let expr = json!({"$ref": "#/$defs/expr"});
    let cond = json!({"$ref": "#/$defs/cond"});
    let lit = json!({"$ref": "#/$defs/lit"});
    json!({
        "$defs": {
            "lit": lit_schema(),
            "expr": {"anyOf": [
                {"type": "object", "properties": {"col": {"type": "string"}}, "required": ["col"]},
                {"type": "object", "properties": {"lit": lit}, "required": ["lit"]},
                {"type": "object", "properties": {"fn": {"enum": fns}, "of": expr}, "required": ["fn", "of"]},
                {"type": "object", "properties": {"op": {"enum": ["add", "sub", "mul", "div"]}, "l": expr, "r": expr}, "required": ["op", "l", "r"]}
            ]},
            "cond": {"anyOf": [
                {"type": "object", "properties": {"and": {"type": "array", "items": cond, "minItems": 1, "maxItems": 8}}, "required": ["and"]},
                {"type": "object", "properties": {"or": {"type": "array", "items": cond, "minItems": 1, "maxItems": 8}}, "required": ["or"]},
                {"type": "object", "properties": {"not": cond}, "required": ["not"]},
                {"type": "object", "properties": {"cmp": {"enum": ["eq", "ne", "lt", "le", "gt", "ge"]}, "l": expr, "r": expr}, "required": ["cmp", "l", "r"]},
                {"type": "object", "properties": {"contains": expr, "text": {"type": "string"}}, "required": ["contains", "text"]},
                {"type": "object", "properties": {"between": expr, "lo": expr, "hi": expr}, "required": ["between", "lo", "hi"]},
                {"type": "object", "properties": {"in": expr, "values": {"type": "array", "items": lit, "minItems": 1, "maxItems": 50}}, "required": ["in", "values"]},
                {"type": "object", "properties": {"empty": expr}, "required": ["empty"]}
            ]}
        },
        "type": "object",
        "properties": {
            "select": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "object", "properties": {
                "agg": {"enum": ["count", "sum", "avg", "min", "max", "median"]},
                "expr": expr,
                "as": {"type": "string"}
            }}},
            "where": cond,
            "group_by": {"type": "array", "items": expr, "maxItems": 4},
            "order_by": {"type": "array", "maxItems": 3, "items": {"type": "object", "properties": {"by": {"type": "string"}, "desc": {"type": "boolean"}}, "required": ["by"]}},
            "limit": {"type": "integer"}
        },
        "required": ["select"]
    })
}

// ------------------------------------------------------------------------------------------------ the answer

/// One source row that was used, with its row number in the file.
#[derive(Clone, Debug)]
pub struct UsedRow {
    pub row: usize,
    pub cells: Vec<String>,
}

/// One column the query used: its name as in the file, its type and what the query did with it ("shown", "aggregate", "filter", "group").
#[derive(Clone, Debug, Default)]
pub struct ColUse {
    pub name: String,
    pub ty: String,
    pub roles: Vec<String>,
}

/// The answer to a word that fits several columns: the person picks (the program does not guess).
#[derive(Clone, Debug, Default)]
pub struct Choose {
    pub word: String,
    /// (column name, type)
    pub options: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
pub struct Answer {
    /// The checked query as the model wrote it (JSON, pretty).
    pub query_json: String,
    /// The query in plain words, one line per part.
    pub plain: Vec<String>,
    pub columns: Vec<(String, String)>,
    pub rows: Vec<Vec<String>>,
    pub total_rows: usize,
    pub matched: usize,
    pub scanned: usize,
    pub used: Vec<UsedRow>,
    /// The answer in a sentence, made by a template from the rows (never by the model).
    pub text: String,
    /// The model had to be asked a second time because the first query was refused.
    pub retried: bool,
    /// What the program changed in the query before running it (`repair.rs`), one sentence each; empty when nothing was changed.
    pub repairs: Vec<String>,
    /// What the question names and the query that ran leaves out (`semantic.rs`), one sentence each; empty when the query uses all of it.
    pub warnings: Vec<String>,
    /// The columns the query used, with their roles (never a number without them).
    pub cols_used: Vec<ColUse>,
    /// Rows of the table (`matched` of these passed the conditions).
    pub table_rows: usize,
    /// Set instead of a result when a word of the question fits several columns and the query guessed one.
    pub choose: Option<Choose>,
}

fn show(v: &Value) -> String {
    let s = v.show();
    if s.is_empty() {
        "(empty)".to_string()
    } else {
        s
    }
}

/// The sentence of the answer, from the result rows only.
pub fn answer_text(q: &Query, out: &Output) -> String {
    if out.rows.is_empty() {
        return if q.is_aggregate() { "There is nothing to show for this question.".to_string() } else { "No rows matched the question.".to_string() };
    }
    if out.rows.len() == 1 && out.columns.len() == 1 {
        let v = &out.rows[0][0];
        return if v.is_null() { format!("{}: there was no value to compute it from (the cells are empty or no row matched).", out.columns[0].name) } else { format!("{} is {}.", out.columns[0].name, show(v)) };
    }
    let line = |row: &Vec<Value>| -> String { out.columns.iter().zip(row.iter()).map(|(c, v)| format!("{} = {}", c.name, show(v))).collect::<Vec<_>>().join(", ") };
    if out.rows.len() <= 5 && out.total_rows == out.rows.len() {
        let n = out.rows.len();
        let body: Vec<String> = out.rows.iter().map(line).collect();
        return format!("{} result{}: {}.", n, if n == 1 { "" } else { "s" }, body.join("; "));
    }
    format!("The result has {} rows; the first is {}. All of them are in the table below.", out.total_rows, line(&out.rows[0]))
}

/// Builds what the screen shows from a checked query and its output.
pub fn build_answer(q: &Query, out: &Output, t: &Table, query_json: &J, retried: bool, repairs: Vec<String>) -> Answer {
    let used_n = if super::plant(12) { out.used.len().saturating_sub(1) } else { out.used.len() };
    let used: Vec<UsedRow> = out.used.iter().take(used_n).map(|&r| UsedRow { row: r + 1, cells: t.row_text(r) }).collect();
    Answer {
        query_json: serde_json::to_string_pretty(query_json).unwrap_or_default(),
        plain: sheetq::describe(q, t),
        columns: out.columns.iter().map(|c| (c.name.clone(), c.ty.name().to_string())).collect(),
        rows: out.rows.iter().take(MAX_RESULT_ROWS).map(|r| r.iter().map(|v| v.show()).collect()).collect(),
        total_rows: out.total_rows,
        matched: out.matched,
        scanned: out.scanned,
        used,
        text: answer_text(q, out),
        retried,
        repairs,
        warnings: Vec::new(),
        cols_used: if super::plant34(11) {
            Vec::new()
        } else {
            semantic::col_uses(&semantic::uses(query_json, t), t).into_iter().map(|(name, ty, roles)| ColUse { name, ty, roles }).collect()
        },
        table_rows: t.rows,
        choose: None,
    }
}

/// The answer that asks the person to pick a column (no query ran, no number is shown).
pub fn choose_answer(a: &semantic::Ambiguity, t: &Table, retried: bool) -> Answer {
    Answer {
        text: semantic::choose_text(a, t),
        retried,
        table_rows: t.rows,
        choose: Some(Choose { word: a.word.clone(), options: a.cols.iter().map(|&c| (t.cols[c].name.clone(), t.cols[c].ty.name().to_string())).collect() }),
        ..Default::default()
    }
}

/// Runs a checked query and builds the answer with its warnings (the sentences of `semantic::missing` that are still true).
fn finish(t: &Table, j: &J, q: &Query, reps: Vec<String>, retried: bool, warnings: Vec<String>, lim: &RunLimits) -> Result<Answer, String> {
    let out = sheetq::run(q, t, lim)?;
    let mut a = build_answer(q, &out, t, j, retried, reps);
    // planted bug 9 (A34): the warning is dropped and the answer looks confident
    if !super::plant34(9) {
        a.warnings = warnings;
    }
    Ok(a)
}

/// The names a query gives to its select items with "as".
fn aliases_of(j: &J) -> Vec<String> {
    j.get("select").and_then(J::as_array).map(|a| a.iter().filter_map(|it| it.get("as").and_then(J::as_str)).map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}

/// What the model is told when its query was refused: the refusal, the columns (unless the refusal already lists them), the names it gave with
/// "as", and the shape of a total. Short on purpose (a small model has a small context): about 150 tokens more than the bare refusal.
pub fn retry_note(err: &str, t: &Table, tried: Option<&J>) -> String {
    let mut s = format!("That query was refused: {err}.");
    if !err.contains("the columns are:") {
        let cols: Vec<String> = t.cols.iter().take(40).map(|c| format!("\"{}\" ({})", c.name, c.ty.name())).collect();
        s.push_str(&format!(" The columns are: {}.", cols.join(", ")));
    }
    if !super::plant(36) {
        let al = tried.map(aliases_of).unwrap_or_default();
        if !al.is_empty() {
            let names: Vec<String> = al.iter().map(|a| format!("\"{a}\"")).collect();
            s.push_str(&format!(" The names you gave with \"as\" are: {}; they are names of results, not columns, and \"order_by\" must repeat one of them exactly.", names.join(", ")));
        }
    }
    s.push_str(" Write the corrected query as ONE JSON object, using only these columns and the language described. A total is {\"agg\":\"sum\",\"as\":\"total\",\"expr\":{\"col\":\"Column\"}}; every aggregate except count needs \"expr\".");
    s
}

/// Checks a query; when it is refused, tries the repairs of `repair.rs` once and checks again. Returns the query that will run (the repaired JSON),
/// its typed form and what was changed. When nothing could be repaired, the refusal of the query as written.
pub fn check_repaired(j: J, t: &Table) -> Result<(J, Query, Vec<String>), String> {
    let (j, q, mut reps) = check_or_repair(j, t)?;
    if let Some((shown, said)) = super::repair::show_groups(&j) {
        if let Ok(q) = sheetq::check(&shown, t) {
            reps.push(said);
            return Ok((shown, q, reps));
        }
    }
    Ok((j, q, reps))
}

fn check_or_repair(j: J, t: &Table) -> Result<(J, Query, Vec<String>), String> {
    match sheetq::check(&j, t) {
        Ok(q) => Ok((j, q, Vec::new())),
        Err(e) => {
            let (fixed, reps) = super::repair::repair(&j, t);
            if fixed == j {
                return Err(e);
            }
            let q = sheetq::check(&fixed, t)?;
            // planted bug 35: the query that is shown is the one as written, not the one that ran
            Ok((if super::plant(35) { j } else { fixed }, q, reps))
        }
    }
}

/// The whole flow for one question: model, check, (one retry for a refusal), the semantic check against the question (one retry, then a warning),
/// the choice of a column when a word fits several, run, answer.
pub async fn ask(t: &Table, question: &str, model: &dyn Model, lim: &RunLimits) -> Result<Answer, String> {
    let question = question.trim();
    if question.is_empty() || question.chars().count() > MAX_QUESTION_CHARS {
        return Err(coded_owned("err_sheet_question", vec![MAX_QUESTION_CHARS.to_string()], format!("Write a question of 1 to {MAX_QUESTION_CHARS} characters.")));
    }
    let grammar = crate::jsonschema::grammar_for_schema(&query_schema()).ok().map(Arc::new);
    let mut messages: Vec<(String, String)> = vec![("system".into(), system_prompt()), ("user".into(), table_prompt(t, question))];
    let mentioned = semantic::mentions(question, t);
    // one retry for a refused query (before A34 the loop made two tries) and one for a query that leaves out what the question names
    let mut syntax_left: u32 = if super::plant(9) { 0 } else { 1 };
    // planted bug 8 (A34): the query is never sent back for what it leaves out
    let mut meaning_left: u32 = if super::plant34(8) { 0 } else { 1 };
    let mut retried = false;
    let mut last_err = String::new();
    // a query that ran the checks but leaves something out, kept in case the second try is worse
    let mut fallback: Option<(J, Query, Vec<String>, Vec<String>)> = None;
    loop {
        let reply = model.complete(&messages, grammar.clone()).await?;
        if reply.chars().count() > MAX_REPLY_CHARS {
            return Err(coded("err_sheet_model", &[], "The model's reply was too long to be a query."));
        }
        let parsed = sheetq::extract_json(&reply).and_then(|j| check_repaired(j, t));
        match parsed {
            Ok((j, q, reps)) => {
                let u = semantic::uses(&j, t);
                if let Some(amb) = semantic::pick_ambiguity(&mentioned, &u) {
                    return Ok(choose_answer(&amb, t, retried));
                }
                let miss = semantic::missing(&mentioned, &u, t);
                if !miss.is_empty() && meaning_left > 0 {
                    meaning_left -= 1;
                    retried = true;
                    messages.push(("assistant".into(), reply));
                    messages.push(("user".into(), semantic::semantic_note(&miss)));
                    fallback = Some((j, q, reps, miss));
                    continue;
                }
                return finish(t, &j, &q, reps, retried, miss, lim);
            }
            Err(e) => {
                if syntax_left == 0 {
                    last_err = e;
                    break;
                }
                syntax_left -= 1;
                retried = true;
                let note = retry_note(&e, t, sheetq::extract_json(&reply).ok().as_ref());
                messages.push(("assistant".into(), reply));
                messages.push(("user".into(), note));
                last_err = e;
            }
        }
    }
    // the second try was refused: the first query ran the checks, so it is answered, with its warning
    if let Some((j, q, reps, miss)) = fallback {
        return finish(t, &j, &q, reps, retried, miss, lim);
    }
    Err(coded_owned("err_sheet_query", vec![last_err.clone()], format!("The question could not be turned into a safe query: {last_err}.")))
}
