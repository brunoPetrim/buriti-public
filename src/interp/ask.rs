//! The question flow of the program screen (A63, ROADMAP 88): the loaded chat model gets the reference of the restricted language, the columns of the
//! table with three sample rows (the same that the spreadsheet questions send, NEVER the whole file) and the question, and writes ONE short program. The
//! program is taken out of the reply, checked (`verify.rs`) and run by the caller's runner (the child process of `child.rs`). A program that is
//! refused, fails, is stopped by a limit or prints nothing goes back to the model with the error at most `REPAIRS` times; the last program is
//! always returned, also when it never worked, so that the person can read it, correct it and run it again.
//!
//! What this can NOT tell: whether the program means what was asked. The checks prove that it is a valid program, the runner that it ended.
//!
//! The model sits behind `crate::sheets::ask::Model` and the run behind `Runner`, so the tests use a scripted fake and run in this process.
//! Planted bugs: `BURITI_PLANT_A63_INTERPASK=<n>` (listed in `ask_tests.rs`).

use std::sync::Arc;

use super::{child, err_crash, err_refused, eval, lex::{self, Tok}, verify, Limits, RunOutput};
use crate::{
    errcode::{self, coded, coded_owned},
    sheets::{
        ask::{table_prompt, Model, MAX_QUESTION_CHARS, MAX_REPLY_CHARS},
        Table, Value,
    },
};

/// How many times a program that did not work goes back to the model.
pub const REPAIRS: usize = 2;
/// Tokens one program may take (a truncated program is a syntax error, which goes back to the model).
pub const MAX_TOKENS: u32 = 1200;
/// Characters of the previous reply that are shown to the model again (a small model has a small context).
const ECHO_CHARS: usize = 4000;

/// Runs one checked program over the table. The server gives `child::run_isolated`.
pub type Runner = Arc<dyn Fn(&str, &Table) -> Result<RunOutput, String> + Send + Sync>;

#[cfg(test)]
pub(super) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A63_INTERPASK").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant(_n: u32) -> bool {
    false
}

/// A program that did not work, with its coded error.
#[derive(Clone, Debug, PartialEq)]
pub struct Attempt {
    pub code: String,
    pub error: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    /// The last program the model wrote.
    pub code: String,
    /// What it produced; `None` when it did not work (then `error` says why).
    pub run: Option<RunOutput>,
    pub error: Option<String>,
    /// The programs before it, oldest first.
    pub attempts: Vec<Attempt>,
}

pub fn err_silent() -> String {
    coded("err_interp_silent", &[], "The program ran but printed nothing.")
}
pub fn err_no_table() -> String {
    coded("err_interp_no_table", &[], "The program does not read the table, so what it prints would not come from the data.")
}
pub fn err_ask_timeout() -> String {
    coded("err_interp_ask_timeout", &[], "The model took too long to write the program and was stopped.")
}

// ------------------------------------------------------------------------------------------------ the prompt

/// The examples of the prompt: a question and the program for it (made-up columns: Date, Region, Status, Amount). The tests run every one of them.
pub const EXAMPLES: &[(&str, &str)] = &[
    (
        "total amount per region, biggest first",
        r#"let out = [];
for g in group_by(rows(), "Region") {
  append(out, {region: g.key, total: sum(pluck(g.rows, "Amount"))});
}
for x in sort_by_desc(out, "total") {
  print(x.region, round(x.total, 2));
}"#,
    ),
    (
        "the median amount of the paid orders",
        r#"let paid = filter(rows(), "Status", "==", "paid");
let v = sort(pluck(filter(paid, "Amount", "!=", null), "Amount"));
let n = len(v);
if n == 0 {
  print("no paid orders");
} else if n % 2 == 1 {
  print(v[n // 2]);
} else {
  print((v[n // 2 - 1] + v[n // 2]) / 2);
}"#,
    ),
    (
        "in which month did the total grow the most compared with the month before",
        r#"let totals = {};
for r in rows() {
  if r.Date != null and r.Amount != null {
    let m = slice(r.Date, 0, 7);
    totals[m] = get(totals, m, 0) + r.Amount;
  }
}
let previous = null;
let best = null;
let growth = null;
for m in sort(keys(totals)) {
  if previous != null {
    let d = totals[m] - previous;
    if growth == null or d > growth {
      best = m;
      growth = d;
    }
  }
  previous = totals[m];
}
print(best, growth);"#,
    ),
];

const REFERENCE: &str = r#"You answer a question about a table by writing ONE short program in the small language described here. You never compute anything yourself: the program runs on the whole table and what it prints is the answer. Reply with the program only, without any explanation.

The language (it looks like others, but ONLY what is listed here exists: no imports, no files, no classes, no lambdas, no list comprehensions and no f-strings):
- `let x = 1;` declares a variable and `x = x + 1;` or `x += 1;` changes it. Every statement ends with `;`. A comment starts with `#`.
- Values: null, true, false, 3, 2.5, "text", lists `[1, 2]`, maps `{name: "a", total: 3}`.
- `if a > 1 and not b { ... } else if c { ... } else { ... }`, `while c { ... }`, `for x in list { ... }`, `for i in range(10) { ... }`, `break;`, `continue;`. The braces are required.
- `fn f(a, b) { return a + b; }` only outside every block; a function sees only its own parameters.
- Operators: + - * / // % == != < <= > >= and or not, `x in l`, `x not in l`. `x[0]` is the first item of a list and `x[-1]` the last; `m.name` or `m["name"]` is a field of a map.
- `+` joins two texts, and a number becomes text with str(x). print(a, b) writes the values with a space between them.
- The table: rows() is the list of rows, `r.Amount` or `r["Unit price"]` is a cell of the row r, col("Amount") is the list of the cells of a column, nrows() counts the rows, columns() lists the names. Write column names exactly as they are listed.
- An empty cell is null. sum, mean, min, max and count skip null, but null with + - * / < > is an error: test `r.Amount != null` first.
- Dates are texts like "2024-03-31": slice(d, 0, 4) is the year and slice(d, 0, 7) the year and month. Text comparisons distinguish upper and lower case: compare lower(x).

The functions:
- of a list: sum(l) mean(l) min(l) max(l) count(l) sort(l) sort_desc(l) distinct(l) reverse(l) len(l) contains(l, x) join(l, ", ") slice(l, start, end) range(n); append(l, x) adds to the variable l.
- of a list of rows or maps: filter(l, "Column", "==", value) with == != < <= > >= or contains; sort_by(l, "Column"); sort_by_desc(l, "Column"); pluck(l, "Column") gives the list of its values; group_by(l, "Column") gives a list of {key, rows, count}.
- of a map: keys(m) values(m) has(m, "k") get(m, "k", 0).
- of a text: len(s) lower(s) upper(s) trim(s) split(s, ",") contains(s, "x") slice(s, start, end).
- of a number: round(x, 2) floor(x) ceil(x) abs(x) int(x) float(x) str(x); type(x) names the kind of a value.

Print the answer with a few words that say what each number is."#;

pub fn system_prompt() -> String {
    let mut s = String::from(REFERENCE);
    s.push_str("\n\nExamples (made-up columns, only to show the shape):");
    for (q, code) in EXAMPLES {
        s.push_str(&format!("\n\nQuestion: {q}\n{code}"));
    }
    s
}

/// The program inside a reply: without the thinking of a model that thinks aloud, without the fence and without the text around it.
pub fn extract_program(reply: &str) -> String {
    const END: &str = "</think>";
    let body = match reply.rfind(END) {
        Some(p) => &reply[p + END.len()..],
        None => reply,
    };
    let Some(open) = body.find("```") else { return body.trim().to_string() };
    let after = &body[open + 3..];
    let code = match (after.find('\n'), after.find("```")) {
        (Some(n), Some(c)) if c < n => &after[..c], // a fence on one line
        (Some(n), _) => {
            // the rest of the opening line is the name of a language, unless it is already code
            let word = after[..n].trim().chars().all(|c| c.is_ascii_alphanumeric() || "+#-_.".contains(c));
            let rest = if word { &after[n + 1..] } else { after };
            &rest[..rest.find("```").unwrap_or(rest.len())]
        }
        (None, Some(c)) => &after[..c],
        (None, None) => after,
    };
    code.trim().to_string()
}

// ------------------------------------------------------------------------------------------------ the errors that go back to the model

/// An error the model can do something about (the program was refused, failed or was stopped); a crash of the runner is not one.
fn is_program_error(e: &str) -> bool {
    matches!(
        errcode::code_of(e).as_deref(),
        Some("err_interp_syntax" | "err_interp_refused" | "err_interp_runtime" | "err_interp_steps" | "err_interp_memory" | "err_interp_output" | "err_interp_time" | "err_interp_depth" | "err_interp_timeout" | "err_interp_no_table")
    )
}

/// The line of the program an error points at (1-based), when it says one.
fn error_line(e: &str) -> Option<usize> {
    let (code, args, _) = errcode::parse(e)?;
    let a = args.first()?;
    match code.as_str() {
        "err_interp_syntax" | "err_interp_runtime" => a.parse().ok(),
        "err_interp_refused" => a.strip_prefix("line ")?.split(':').next()?.trim().parse().ok(),
        _ => None,
    }
}

/// What the model is told when its program did not work: the error, the line it points at and the order to write the whole program again.
pub fn repair_note(e: &str, code: &str) -> String {
    let mut s = format!("That program did not work. {}", errcode::english(e));
    if plant(2) {
        s = "That program did not work.".to_string();
    }
    if let Some(l) = error_line(e).and_then(|n| code.lines().nth(n.checked_sub(1)?).map(|l| (n, l.trim().to_string()))).filter(|(_, l)| !l.is_empty()) {
        s.push_str(&format!(" Line {} is: {}", l.0, l.1.chars().take(200).collect::<String>()));
    }
    if errcode::code_of(e).as_deref() == Some("err_interp_silent") {
        s.push_str(" The answer must be written with print(...).");
    }
    if errcode::code_of(e).as_deref() == Some("err_interp_no_table") {
        s.push_str(" Never write the answer yourself: compute it from rows() or col(\"Name\").");
    }
    s.push_str("\nWrite the whole corrected program again, using only the language described. Reply with the program only.");
    s
}

// ------------------------------------------------------------------------------------------------ the flow

/// The columns whose cells reach a program as binary floats: decimals, and whole numbers that do not fit in 64 bits. The spreadsheet questions keep
/// those exact; here a long sum can differ in the last digits, and the screen says so with the names of the columns.
pub fn float_columns(t: &Table) -> Vec<String> {
    if plant(6) {
        return Vec::new(); // planted: the screen never hears of it
    }
    t.cols
        .iter()
        .zip(&t.data)
        .filter(|(_, cells)| cells.iter().any(|v| matches!(v, Value::Num(_)) && matches!(eval::cell_to_v(v), eval::V::Float(_))))
        .map(|(c, _)| c.name.clone())
        .collect()
}

/// Whether the program calls one of the functions that read the table. A small model sometimes answers with a bare number ("1700", seen on a real
/// file); run as a program it "works", and the screen would show an invented value as a computed one.
fn reads_table(code: &str) -> bool {
    lex::lex(code).is_ok_and(|toks| {
        toks.windows(2).any(|w| matches!(&w[0].tok, Tok::Ident(n) if matches!(n.as_str(), "rows" | "nrows" | "col" | "columns")) && w[1].tok == Tok::LParen)
    })
}

fn printed_nothing(o: &RunOutput) -> bool {
    o.output.trim().is_empty() && o.result.as_deref().unwrap_or("").trim().is_empty()
}

/// Checks and runs one program off the async threads. A refused program never reaches the runner.
async fn attempt(t: &Arc<Table>, code: &str, too_long: bool, run: &Runner) -> Result<RunOutput, String> {
    if too_long && !plant(4) {
        return Err(err_refused(&format!("the answer is longer than {MAX_REPLY_CHARS} characters; write a shorter program")));
    }
    let (t, code, run) = (t.clone(), code.to_string(), run.clone());
    tokio::task::spawn_blocking(move || {
        if !plant(5) {
            verify::verify_source(&code, &Limits::default())?;
            if !reads_table(&code) && !plant(7) {
                return Err(err_no_table());
            }
        }
        run(&code, &t)
    })
    .await
    .unwrap_or_else(|_| Err(err_crash()))
}

/// The whole flow for one question. `Err` only when the model or the question cannot be used at all; a program that never worked is an `Answer`
/// with `error`.
pub async fn ask(t: Arc<Table>, question: &str, model: &dyn Model, run: Runner) -> Result<Answer, String> {
    let question = question.trim();
    if question.is_empty() || question.chars().count() > MAX_QUESTION_CHARS {
        return Err(coded_owned("err_sheet_question", vec![MAX_QUESTION_CHARS.to_string()], format!("Write a question of 1 to {MAX_QUESTION_CHARS} characters.")));
    }
    // a table no program can use: said before the model spends a minute on it
    child::check_table(&t, child::MAX_TABLE_CELLS)?;
    let base: Vec<(String, String)> = vec![("system".into(), system_prompt()), ("user".into(), table_prompt(&t, question))];
    let mut messages = base.clone();
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut left = if plant(1) { 0 } else { REPAIRS };
    if plant(3) {
        left = REPAIRS + 1;
    }
    loop {
        let reply = model.complete(&messages, None).await?;
        let code = extract_program(&reply);
        let result = attempt(&t, &code, reply.chars().count() > MAX_REPLY_CHARS, &run).await;
        let (error, worth_asking) = match result {
            Ok(o) if !printed_nothing(&o) || left == 0 => return Ok(Answer { code, run: Some(o), error: None, attempts }),
            Ok(_) => (err_silent(), true),
            Err(e) => {
                let again = is_program_error(&e);
                (e, again)
            }
        };
        if left == 0 || !worth_asking {
            return Ok(Answer { code, run: None, error: Some(error), attempts });
        }
        left -= 1;
        // only the last program goes back, not the whole history
        messages = base.clone();
        messages.push(("assistant".into(), reply.chars().take(ECHO_CHARS).collect()));
        messages.push(("user".into(), repair_note(&error, &code)));
        attempts.push(Attempt { code, error });
    }
}
