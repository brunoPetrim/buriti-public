//! The person's own questions with the answer they expect, asked to one or two installed models (ROADMAP 90, a69).
//!
//! The list is plain text, one question per line, kept in `my-questions.txt` in the data folder (`parse` says how a line is read). Each model is
//! loaded once and answers every question, temperature 0, one after the other; then the model that was loaded before is put back.
//!
//! `judge` compares words, not meaning, and never guesses: RIGHT when the expected answer is in the text, WRONG when nothing of it is, and CHECK
//! (the person decides, with two buttons) for everything between. It cannot see a text that names the right answer and denies it; the screen says so.
//!
//! Routes (loopback owner only, like the rest of `/api/compare`): `GET|PUT /compare/evals` (the text and how it was read),
//! `POST|GET /compare/evals/run`, `POST /compare/evals/cancel`, `POST /compare/evals/mark` (the person's own verdict on one answer).

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    api::{backend_for, loaded_name, offered, owner_only, ApiErr},
    Backend, Params, CANCELLED, LOAD_TIMEOUT, MAX_SYSTEM_CHARS,
};
use crate::{errcode::coded, server::Shared};

pub const MAX_QUESTIONS: usize = 200;
pub const MAX_LINE_CHARS: usize = 2000;
const MAX_LIST_CHARS: usize = 100_000;
const MAX_TOKENS: u32 = 300;
const ANSWER_TIMEOUT: Duration = Duration::from_secs(300);
const KEEP_ANSWER_CHARS: usize = 4000;
const FILE: &str = "my-questions.txt";

/// Planted defects (`BURITI_PLANT_A69_EVALS=n`, test build only): 1 part of the answer counts as all of it, 2 accents matter, 3 `1.500` is one and a
/// half, 4 an answer that only repeats the question is right, 5 the question is asked with the expected answer in it, 6 the first failure of a model
/// stops the other model too, 7 the model loaded before is not put back, 8 a network request is accepted.
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A69_EVALS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ the list

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Case {
    pub question: String,
    /// other accepted answers are separated by `|`
    pub expected: String,
}

/// One question per line: `question => answer`, or `question? answer` with an optional label before the answer (`Answer: x`, `Resposta: x`, in any
/// language). Returns the questions and the lines that have no answer. Empty lines and lines that start with `#` are skipped.
pub fn parse(text: &str) -> (Vec<Case>, Vec<String>) {
    let (mut cases, mut bad) = (Vec::new(), Vec::new());
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let cut = match line.split_once("=>") {
            Some((q, a)) => Some((q.trim(), a.trim())),
            None => line.char_indices().filter(|(_, c)| matches!(c, '?' | '？' | '؟' | '՞')).next_back().map(|(i, c)| {
                let (q, a) = line.split_at(i + c.len_utf8());
                (q.trim(), without_label(a.trim()))
            }),
        };
        match cut {
            Some((q, a)) if !q.is_empty() && !words(a).is_empty() && line.chars().count() <= MAX_LINE_CHARS => cases.push(Case { question: q.to_string(), expected: a.to_string() }),
            _ => bad.push(line.chars().take(120).collect()),
        }
    }
    (cases, bad)
}

/// A letter, or a sign that is written inside a word and that `is_alphabetic` leaves out (the virama of Hindi, Bengali or Khmer, the tone marks of Thai):
/// without them `उत्तर:` is not seen as a label and a word breaks in two.
fn letter(c: char) -> bool {
    c.is_alphabetic()
        || matches!(c, '\u{300}'..='\u{36f}' | '\u{200c}' | '\u{200d}' | '\u{93c}' | '\u{94d}' | '\u{9bc}' | '\u{9cd}' | '\u{a3c}' | '\u{a4d}' | '\u{abc}' | '\u{acd}'
            | '\u{b3c}' | '\u{b4d}' | '\u{bcd}' | '\u{c4d}' | '\u{cbc}' | '\u{ccd}' | '\u{d4d}' | '\u{dca}' | '\u{e3a}' | '\u{e47}'..='\u{e4e}' | '\u{ec8}'..='\u{ecd}'
            | '\u{1037}' | '\u{1039}' | '\u{103a}' | '\u{17c9}'..='\u{17d3}' | '\u{17dd}')
}

/// `Resposta: Recife` -> `Recife`. Without the colon only the words people type here are taken for a label.
fn without_label(a: &str) -> &str {
    if a.strip_suffix([':', '：']).is_some_and(|h| h.chars().all(|c| letter(c) || c == ' ')) {
        return ""; // a label with nothing after it
    }
    if let Some((head, rest)) = a.split_once([':', '：']) {
        if !head.is_empty() && head.chars().count() <= 24 && head.chars().all(|c| letter(c) || c == ' ') && !rest.trim().is_empty() {
            return rest.trim();
        }
    }
    match a.split_once(' ') {
        Some((w, rest)) if ["resposta", "answer", "respuesta", "reponse", "antwort", "risposta"].contains(&fold(w).as_str()) => rest.trim(),
        _ => a,
    }
}

// ------------------------------------------------------------------------------------------------ the verdict

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Right,
    Wrong,
    Check,
}

/// Lower case without the accents of the Latin letters; small raised digits become digits.
fn fold(s: &str) -> String {
    if plant(2) {
        return s.to_lowercase();
    }
    s.to_lowercase()
        .chars()
        .filter(|c| !('\u{300}'..='\u{36f}').contains(c))
        .map(|c| match c {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' | 'ā' | 'ă' | 'ą' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'ē' | 'ė' | 'ę' | 'ě' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'ī' | 'į' | 'ı' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'ø' | 'ō' | 'ő' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'ū' | 'ů' | 'ű' => 'u',
            'ç' | 'ć' | 'č' => 'c',
            'ñ' | 'ń' | 'ň' => 'n',
            'ý' | 'ÿ' => 'y',
            'ş' | 'š' | 'ś' | 'ș' => 's',
            'ž' | 'ź' | 'ż' => 'z',
            'ğ' => 'g',
            'ł' => 'l',
            'ț' | 'ť' => 't',
            'ř' => 'r',
            'đ' | 'ď' => 'd',
            '²' => '2',
            '³' => '3',
            c => c,
        })
        .collect()
}

/// The number written as `t` (digits with `.` and `,`), in one form: `180,00`, `180.00` and `180` are the same, and so are `1.500`, `1,500` and `1500`.
fn number(t: &str) -> String {
    let t = t.trim_end_matches(['.', ',']);
    let last = t.rfind(['.', ',']);
    let digits = |s: &str| s.chars().filter(char::is_ascii_digit).collect::<String>();
    let (whole, part) = match last {
        // one separator with exactly three digits after it groups thousands, unless the number starts with 0 or both signs are there
        Some(i) => {
            let sep = t.as_bytes()[i];
            let after = &t[i + 1..];
            let same = t.bytes().filter(|&b| b == sep).count();
            let other = t.bytes().any(|b| (b == b'.' || b == b',') && b != sep);
            let groups = same > 1 || (after.len() == 3 && !other && !t.starts_with('0') && !plant(3));
            if groups { (digits(t), String::new()) } else { (digits(&t[..i]), after.to_string()) }
        }
        None => (digits(t), String::new()),
    };
    let whole = whole.trim_start_matches('0');
    let part = part.trim_end_matches('0');
    let whole = if whole.is_empty() { "0" } else { whole };
    if part.is_empty() { whole.to_string() } else { format!("{whole}.{part}") }
}

fn is_number(w: &str) -> bool {
    w.starts_with(|c: char| c.is_ascii_digit())
}

/// The words of a text, folded; a number is one word in one form, apart from the unit written against it (`40cm²` = `40`, `cm2`).
fn words(s: &str) -> Vec<String> {
    let s: Vec<char> = fold(s).replace("^2", "2").replace("^3", "3").chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let c = s[i];
        if c.is_ascii_digit() {
            let from = i;
            while i < s.len() && (s[i].is_ascii_digit() || (matches!(s[i], '.' | ',') && s.get(i + 1).is_some_and(char::is_ascii_digit))) {
                i += 1;
            }
            out.push(number(&s[from..i].iter().collect::<String>()));
        } else if letter(c) || c.is_numeric() {
            let from = i;
            while i < s.len() && (letter(s[i]) || s[i].is_numeric()) {
                i += 1;
            }
            out.push(s[from..i].iter().collect());
        } else {
            i += 1;
        }
    }
    out
}

/// Is the expected word `a` the said word `b`? Also with one letter changed in a word of four letters or more (`Luis`, `Luiz`), never for numbers;
/// and inside `b` in the scripts that are written without spaces.
fn same(b: &str, a: &str) -> bool {
    let no_spaces = |c: char| matches!(c, '\u{e00}'..='\u{eff}' | '\u{1000}'..='\u{109f}' | '\u{1780}'..='\u{17ff}' | '\u{2e80}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' | '\u{20000}'..='\u{3ffff}');
    if a == b || (a.chars().any(no_spaces) && b.contains(a)) {
        return true;
    }
    let (x, y): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    x.len() == y.len() && x.len() >= 4 && !a.contains(|c: char| c.is_ascii_digit()) && !b.contains(|c: char| c.is_ascii_digit()) && x[0] == y[0] && x.iter().zip(&y).filter(|(p, q)| p != q).count() == 1
}

/// The words of an expected answer that carry it: short words (`R$`, `na`, `de`) are left out, unless nothing else is left.
fn weighty(w: &[String]) -> Vec<&String> {
    let v: Vec<&String> = w.iter().filter(|x| is_number(x) || x.chars().count() >= 3 || !x.is_ascii()).collect();
    if v.is_empty() { w.iter().collect() } else { v }
}

/// Is the expected answer in the text of the model?
pub fn judge(question: &str, expected: &str, answer: &str) -> Verdict {
    let answer = match answer.rfind("</think>") {
        Some(i) => &answer[i + "</think>".len()..],
        None => answer,
    };
    let (said, asked) = (words(answer), words(question));
    if said.is_empty() {
        return Verdict::Wrong;
    }
    let mut best = Verdict::Wrong;
    for one in expected.split('|').map(words).filter(|w| !w.is_empty()) {
        let need = weighty(&one);
        let have = need.iter().filter(|w| said.iter().any(|s| same(s, w))).count();
        // the question itself holds the answer (or the yes or no is too short to be told apart): the words prove nothing
        let given = need.iter().all(|w| asked.iter().any(|s| same(s, w)));
        if have == need.len() || (plant(1) && have > 0) {
            if !given || plant(4) {
                return Verdict::Right;
            }
            best = Verdict::Check;
        } else if have > 0 || (need.iter().any(|w| is_number(w)) && !said.iter().any(|s| is_number(s))) {
            best = Verdict::Check; // part of it, or a number written in words
        }
    }
    best
}

// ------------------------------------------------------------------------------------------------ the run

#[derive(Serialize, Clone, Debug, PartialEq)]
pub struct Row {
    /// `pending`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    pub text: String,
    pub verdict: Option<Verdict>,
    /// the verdict was given by the person
    pub by_person: bool,
    pub ms: Option<u64>,
    pub error: Option<String>,
}

#[derive(Serialize, Clone, Debug)]
pub struct Side {
    pub model: String,
    /// `pending`, `running`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    pub load_ms: Option<u64>,
    pub rows: Vec<Row>,
}

#[derive(Serialize, Clone, Debug)]
pub struct View {
    pub run: u64,
    /// `running`, `restoring`, `done`, `failed` or `cancelled`
    pub status: &'static str,
    pub current: usize,
    pub cases: Vec<Case>,
    pub sides: Vec<Side>,
    pub loaded_before: Option<String>,
    pub restore_error: Option<String>,
}

struct Active {
    view: Mutex<View>,
    cancel: AtomicBool,
    running: AtomicBool,
}

impl Active {
    fn edit<R>(&self, f: impl FnOnce(&mut View) -> R) -> R {
        f(&mut self.view.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

static ACTIVE: Mutex<Option<Arc<Active>>> = Mutex::new(None);
static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn active_run() -> Option<Arc<Active>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The questions are being asked now (the other jobs that move models wait).
pub fn any_running() -> bool {
    active_run().is_some_and(|a| a.running.load(Ordering::SeqCst))
}

/// One model, every question. `false` = stop here, nothing after it can work.
async fn run_side(a: &Active, be: &dyn Backend, i: usize, system: &str) -> bool {
    let (model, cases) = a.edit(|v| {
        v.current = i;
        v.sides[i].status = "running";
        (v.sides[i].model.clone(), v.cases.clone())
    });
    let mut end = "done";
    for (k, c) in cases.iter().enumerate() {
        let prompt = if plant(5) { format!("{} {}", c.question, c.expected) } else { c.question.clone() };
        let p = Params { models: [model.clone(), model.clone()], prompt, system: system.to_string(), temperature: 0.0, max_tokens: MAX_TOKENS, answer_timeout: ANSWER_TIMEOUT, load_timeout: LOAD_TIMEOUT };
        let on_loaded = |ms: u64| a.edit(|v| { v.sides[i].load_ms.get_or_insert(ms); });
        let res = if a.cancel.load(Ordering::SeqCst) {
            Err(CANCELLED.to_string())
        } else {
            tokio::time::timeout(LOAD_TIMEOUT + ANSWER_TIMEOUT, be.answer(&model, &p, &a.cancel, &on_loaded)).await.unwrap_or_else(|_| Err(coded("err_cmp_timeout", &[], "The model took too long to answer and was stopped.")))
        };
        // a slow answer is one lost question; any other failure would come back at every question
        let mut go_on = true;
        a.edit(|v| {
            let r = &mut v.sides[i].rows[k];
            match res {
                Ok(x) => {
                    r.verdict = Some(judge(&c.question, &c.expected, &x.text));
                    r.text = x.text.chars().take(KEEP_ANSWER_CHARS).collect();
                    r.ms = Some(x.total_ms);
                    r.status = "done";
                }
                Err(e) if e == CANCELLED => {
                    r.status = "cancelled";
                    (go_on, end) = (false, "cancelled");
                }
                Err(e) => {
                    go_on = crate::errcode::code_of(&e).as_deref() == Some("err_cmp_timeout");
                    r.status = "failed";
                    r.error = Some(e);
                    end = "failed";
                }
            }
        });
        if !go_on {
            break;
        }
    }
    a.edit(|v| {
        let s = &mut v.sides[i];
        s.status = end;
        s.rows.iter_mut().filter(|r| r.status == "pending").for_each(|r| r.status = "cancelled");
    });
    end != "cancelled" && !(plant(6) && end == "failed")
}

async fn run(a: Arc<Active>, be: Arc<dyn Backend>, system: String) {
    let before = be.loaded().await.filter(|m| !m.is_empty());
    let n = a.edit(|v| {
        v.loaded_before = before.clone();
        v.sides.len()
    });
    for i in 0..n {
        if !run_side(&a, be.as_ref(), i, &system).await {
            break;
        }
    }
    a.edit(|v| {
        for s in v.sides.iter_mut().filter(|s| s.status == "pending") {
            s.status = "cancelled";
            s.rows.iter_mut().for_each(|r| r.status = "cancelled");
        }
        v.status = "restoring";
    });
    if let Some(m) = before.filter(|_| !plant(7)) {
        if let Err(e) = be.restore(&m).await {
            a.edit(|v| v.restore_error = Some(e));
        }
    }
    a.edit(|v| {
        let any = |w: &str| v.sides.iter().any(|s| s.status == w);
        v.status = if any("cancelled") && a.cancel.load(Ordering::SeqCst) { "cancelled" } else if any("failed") || any("cancelled") { "failed" } else { "done" };
    });
}

// ------------------------------------------------------------------------------------------------ the routes

pub fn routes() -> Router<Shared> {
    Router::new()
        .route("/compare/evals", get(list).put(save))
        .route("/compare/evals/run", get(state).post(start))
        .route("/compare/evals/cancel", post(cancel))
        .route("/compare/evals/mark", post(mark))
}

fn own(headers: &HeaderMap) -> Result<(), ApiErr> {
    if plant(8) { Ok(()) } else { owner_only(headers) }
}

fn bad(e: String) -> ApiErr {
    (StatusCode::BAD_REQUEST, e)
}

fn err500(e: impl ToString) -> ApiErr {
    (StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}

fn list_json(text: &str) -> Value {
    let (cases, bad) = parse(text);
    json!({ "text": text, "cases": cases, "bad": bad, "max_questions": MAX_QUESTIONS, "max_system": MAX_SYSTEM_CHARS })
}

fn check_size(text: &str) -> Result<(), String> {
    if text.chars().count() > MAX_LIST_CHARS || parse(text).0.len() > MAX_QUESTIONS {
        let n = MAX_QUESTIONS.to_string();
        return Err(coded("err_ev_many", &[n.as_str()], format!("The list is too long (at most {MAX_QUESTIONS} questions).")));
    }
    Ok(())
}

async fn list(State(st): State<Shared>, headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    own(&headers)?;
    let text = match tokio::fs::read_to_string(st.paths.home.join(FILE)).await {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(err500(e)),
    };
    Ok(Json(list_json(&text)))
}

#[derive(Deserialize)]
struct SaveBody {
    #[serde(default)]
    text: String,
}

async fn save(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<SaveBody>) -> Result<Json<Value>, ApiErr> {
    own(&headers)?;
    check_size(&b.text).map_err(bad)?;
    crate::fsafe::write_atomic_private(&st.paths.home.join(FILE), b.text.as_bytes()).map_err(err500)?;
    Ok(Json(list_json(&b.text)))
}

#[derive(Deserialize)]
struct RunBody {
    #[serde(default)]
    models: Vec<String>,
    /// the list as it is on the screen
    #[serde(default)]
    text: String,
    #[serde(default)]
    system: String,
}

fn busy() -> ApiErr {
    (StatusCode::CONFLICT, coded("err_cmp_busy", &[], "A comparison is already running. Wait for it to finish or cancel it."))
}

fn view_json() -> Value {
    json!({ "run": active_run().map(|a| a.edit(|v| serde_json::to_value(&*v).unwrap_or(Value::Null))) })
}

async fn start(State(st): State<Shared>, headers: HeaderMap, Json(b): Json<RunBody>) -> Result<Json<Value>, ApiErr> {
    own(&headers)?;
    if super::api::any_running() || crate::lora_job::is_busy(st.port) || crate::lora_train_api::other_busy(st.port) || crate::recipes::api::any_running() || super::images::any_running_on(st.port) || super::video::any_running_on(st.port) {
        return Err(busy());
    }
    let mut models: Vec<String> = b.models.iter().map(|m| m.trim().to_string()).filter(|m| !m.is_empty()).collect();
    models.dedup();
    if models.is_empty() || models.len() > 2 {
        return Err(bad(coded("err_ev_pick", &[], "Choose one or two models.")));
    }
    let loaded = loaded_name(&st).await;
    let st2 = st.clone();
    let have = tokio::task::spawn_blocking(move || offered(&st2, loaded.as_deref())).await.map_err(err500)?;
    if let Some(m) = models.iter().find(|m| !have.contains(m)) {
        return Err(bad(coded("err_cmp_model", &[m.as_str()], format!("The model {m} is not installed."))));
    }
    check_size(&b.text).map_err(bad)?;
    let (cases, _) = parse(&b.text);
    if cases.is_empty() {
        return Err(bad(coded("err_ev_none", &[], "Write at least one question with its answer.")));
    }
    if b.system.chars().count() > MAX_SYSTEM_CHARS {
        let n = MAX_SYSTEM_CHARS.to_string();
        return Err(bad(coded("err_cmp_long_system", &[n.as_str()], format!("The instructions are too long (at most {MAX_SYSTEM_CHARS} characters)."))));
    }
    let row = Row { status: "pending", text: String::new(), verdict: None, by_person: false, ms: None, error: None };
    let sides = models.into_iter().map(|model| Side { model, status: "pending", load_ms: None, rows: vec![row.clone(); cases.len()] }).collect();
    let view = View { run: SEQ.fetch_add(1, Ordering::SeqCst), status: "running", current: 0, cases, sides, loaded_before: None, restore_error: None };
    let a = Arc::new(Active { view: Mutex::new(view), cancel: AtomicBool::new(false), running: AtomicBool::new(true) });
    {
        let mut slot = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        if slot.as_ref().is_some_and(|x| x.running.load(Ordering::SeqCst)) {
            return Err(busy()); // two starts at the same moment
        }
        *slot = Some(a.clone());
    }
    let be = backend_for(&st);
    struct Done(Arc<Active>);
    impl Drop for Done {
        fn drop(&mut self) {
            self.0.running.store(false, Ordering::SeqCst);
        }
    }
    tokio::spawn(crate::runlog::scoped_route("compare", async move {
        let _done = Done(a.clone());
        run(a, be, b.system).await;
    }));
    Ok(Json(view_json()))
}

async fn state(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    own(&headers)?;
    Ok(Json(view_json()))
}

async fn cancel(headers: HeaderMap) -> Result<Json<Value>, ApiErr> {
    own(&headers)?;
    if let Some(a) = active_run().filter(|a| a.running.load(Ordering::SeqCst)) {
        a.cancel.store(true, Ordering::SeqCst);
    }
    Ok(Json(view_json()))
}

#[derive(Deserialize)]
struct MarkBody {
    run: u64,
    side: usize,
    row: usize,
    verdict: Verdict,
}

async fn mark(headers: HeaderMap, Json(b): Json<MarkBody>) -> Result<Json<Value>, ApiErr> {
    own(&headers)?;
    let ok = active_run().is_some_and(|a| {
        a.edit(|v| {
            let Some(r) = (v.run == b.run).then(|| v.sides.get_mut(b.side).and_then(|s| s.rows.get_mut(b.row))).flatten().filter(|r| r.status == "done") else { return false };
            (r.verdict, r.by_person) = (Some(b.verdict), true);
            true
        })
    });
    if ok { Ok(Json(view_json())) } else { Err(bad(coded("err_ev_gone", &[], "This answer is not there any more."))) }
}

#[cfg(test)]
#[path = "evals_tests.rs"]
mod tests;
