//! Tests of the second slice of the recipes (A26-RECIPE): conditions, spreadsheet and search steps, import, schedules. Fake model only.
//! Planted bugs (`BURITI_PLANT_A26_RECIPE=<n>`) and the test that catches each:
//!   1 a condition never skips              -> a_false_condition_skips_only_the_next_step
//!   2 `contains` cares about case          -> the_tests_of_a_condition
//!   3 a spreadsheet step on a text input   -> the_new_steps_are_validated
//!   4 hidden characters are imported       -> an_import_is_checked
//!   5 an import keeps an id that is taken  -> an_import_never_takes_a_taken_id
//!   6 a daily time equal to now runs again -> times_of_a_schedule
//!   7 the main switch is ignored           -> only_enabled_schedules_run_when_the_switch_is_on
//!   8 missed times are made up             -> missed_times_are_not_made_up
//!   9 a spreadsheet of the program's data is read -> a_spreadsheet_is_picked_under_the_rules
//!  10 a paused schedule runs               -> only_enabled_schedules_run_when_the_switch_is_on
//!  11 `longer than` includes the length    -> the_tests_of_a_condition
//!  12 an interval under the minimum        -> times_of_a_schedule

use std::{
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;

use super::{api::read_table_file, portable, runner::*, schedule::*, *};

#[derive(Default)]
struct Tools {
    calls: Mutex<Vec<String>>,
}

#[async_trait]
impl Generator for Tools {
    async fn generate(&self, prompt: &str, _t: f32, _max: u32, _c: &AtomicBool) -> Result<String, String> {
        self.calls.lock().unwrap().push(format!("ask:{prompt}"));
        Ok("ANSWER".to_string())
    }
    async fn sheet(&self, bytes: Vec<u8>, name: String, question: &str) -> Result<String, String> {
        self.calls.lock().unwrap().push(format!("sheet:{name}:{}:{question}", bytes.len()));
        Ok("TOTAL 3".to_string())
    }
    async fn search(&self, index: &str, question: &str) -> Result<String, String> {
        self.calls.lock().unwrap().push(format!("search:{index}:{question}"));
        Ok(if question.contains("nothing") { String::new() } else { "PASSAGE".to_string() })
    }
}

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-rec26-{}-{}", std::process::id(), crate::history::HistoryStore::new_id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("not coded: {e}"))
}

fn input(source: InputKind) -> Step {
    Step::Input { source, label: String::new() }
}
fn ask(p: &str) -> Step {
    Step::Ask { prompt: p.to_string(), map: false, temperature: 0.2, model: models::loaded() }
}
fn cond(test: IfTest, text: &str, chars: u32) -> Step {
    Step::If { test, text: text.to_string(), chars }
}
fn rec(steps: Vec<Step>) -> Recipe {
    Recipe { version: VERSION, id: "t".into(), title: "T".into(), description: String::new(), steps }
}
fn env(input: RunInput, index: Option<&str>) -> Env {
    Env { input, out_dir: None, overwrite: false, deny: vec![], stamp: false, more: Extra::default(), index: index.map(str::to_string), read_file: Arc::new(|_p: &std::path::Path| Err("no files".to_string())) }
}
async fn run(r: Recipe, e: Env) -> (RunView, Vec<String>) {
    let tools = Tools::default();
    let budget = Budget { piece_chars: 1000, max_tokens: 100, call_timeout: Duration::from_secs(30) };
    let mut runner = Runner::new(r, budget, e, Arc::new(AtomicBool::new(false)));
    runner.run(&tools, 0).await;
    let v = runner.view_handle().lock().unwrap().clone();
    let calls = tools.calls.lock().unwrap().clone();
    (v, calls)
}

#[test]
fn the_tests_of_a_condition() {
    assert!(test_passes(IfTest::Contains, "Urgent", 0, "this is URGENT"));
    assert!(!test_passes(IfTest::Contains, "urgent", 0, "calm"));
    assert!(test_passes(IfTest::NotContains, "urgent", 0, "calm"));
    assert!(!test_passes(IfTest::NotContains, "urgent", 0, "Urgent!"));
    assert!(test_passes(IfTest::LongerThan, "", 3, "abcd"));
    assert!(!test_passes(IfTest::LongerThan, "", 3, "abc"));
    assert!(test_passes(IfTest::ShorterThan, "", 3, "\u{e7}\u{e3}"));
    assert!(!test_passes(IfTest::ShorterThan, "", 3, "abc"));
}

#[tokio::test]
async fn a_false_condition_skips_only_the_next_step() {
    let r = rec(vec![input(InputKind::Any), cond(IfTest::Contains, "invoice", 0), ask("A {previous}"), ask("B {previous}")]);
    validate(&r).unwrap();
    let (v, calls) = run(r.clone(), env(RunInput::Text("a letter".into()), None)).await;
    assert_eq!(v.status, "done");
    assert_eq!(v.steps.iter().map(|s| s.status).collect::<Vec<_>>(), ["done", "done", "skipped", "done"]);
    assert_eq!(calls, ["ask:B a letter"], "the text passes through the skipped step");
    let (v, calls) = run(r, env(RunInput::Text("an INVOICE".into()), None)).await;
    assert_eq!(v.steps[2].status, "done");
    assert_eq!(calls.len(), 2);
}

#[tokio::test]
async fn the_sheet_and_search_steps_use_what_was_chosen_for_the_run() {
    let dir = tmp();
    let csv = dir.join("sales.csv");
    std::fs::write(&csv, "a,b\n1,2\n").unwrap();
    let r = rec(vec![input(InputKind::Table), Step::Sheet { question: "total of b".into(), model: models::loaded() }, ask("Explain {previous} of {input}")]);
    validate(&r).unwrap();
    let (v, calls) = run(r, env(RunInput::File(csv), None)).await;
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(calls, ["sheet:sales.csv:8:total of b", "ask:Explain TOTAL 3 of Spreadsheet: sales.csv"]);

    let r = rec(vec![input(InputKind::Any), Step::Search { query: "{input}".into() }, ask("{previous} Q: {input}")]);
    validate(&r).unwrap();
    let (v, calls) = run(r.clone(), env(RunInput::Text("who".into()), Some("ix1"))).await;
    assert_eq!(v.status, "done");
    assert_eq!(calls, ["search:ix1:who", "ask:PASSAGE Q: who"]);
    let (v, calls) = run(r.clone(), env(RunInput::Text("who".into()), None)).await;
    assert_eq!((v.status, code(v.error.as_deref().unwrap())), ("failed", "err_recipe_no_index".to_string()));
    assert!(calls.is_empty());
    let (v, calls) = run(r, env(RunInput::Text("nothing here".into()), Some("ix1"))).await;
    assert_eq!((v.status, code(v.error.as_deref().unwrap())), ("failed", "err_recipe_no_hits".to_string()));
    assert_eq!(calls.len(), 1, "the model is not asked without passages");
}

#[test]
fn a_spreadsheet_is_picked_under_the_rules() {
    let dir = tmp().canonicalize().unwrap();
    std::fs::write(dir.join("a.csv"), "x\n1\n").unwrap();
    std::fs::write(dir.join("a.exe"), "x").unwrap();
    assert_eq!(read_table_file(&dir.join("a.csv"), &[]).unwrap().1, "a.csv");
    assert!(read_table_file(&dir.join("a.exe"), &[]).is_err());
    assert!(read_table_file(std::path::Path::new("a.csv"), &[]).is_err());
    assert!(read_table_file(&dir.join("a.csv"), &[dir.clone()]).is_err());
}

#[test]
fn the_new_steps_are_validated() {
    let sheet = || Step::Sheet { question: "q".into(), model: models::loaded() };
    validate(&rec(vec![input(InputKind::Table), sheet()])).unwrap();
    for bad in [
        rec(vec![input(InputKind::Any), sheet()]),
        rec(vec![input(InputKind::Table), ask("{input}")]),
        rec(vec![input(InputKind::Any), ask("{input}"), cond(IfTest::Contains, "x", 0)]),
        rec(vec![input(InputKind::Any), cond(IfTest::Contains, "x", 0), cond(IfTest::Contains, "y", 0), ask("{input}")]),
        rec(vec![input(InputKind::Any), cond(IfTest::Contains, " ", 0), ask("{input}")]),
        rec(vec![input(InputKind::Any), cond(IfTest::LongerThan, "", 0), ask("{input}")]),
        rec(vec![input(InputKind::Any), Step::Search { query: "".into() }]),
        rec(vec![input(InputKind::Table), Step::Sheet { question: "x".repeat(1001), model: models::loaded() }]),
    ] {
        assert!(validate(&bad).is_err(), "{bad:?}");
    }
}

fn file(steps: &str) -> String {
    format!(r#"{{"format":"buriti-recipe","version":1,"recipe":{{"version":1,"title":"My Recipe","description":"d","steps":[{{"kind":"input","source":"any"}},{steps}]}}}}"#)
}

#[test]
fn an_import_is_checked() {
    let ok = file(r#"{"kind":"ask","prompt":"Do {input}"}"#);
    let r = portable::import(&ok, &[]).unwrap();
    assert_eq!(r.id, "my-recipe");
    assert_eq!(r.steps.len(), 2);
    for bad in [
        "not json".to_string(),
        ok.replace("buriti-recipe", "other"),
        ok.replace(r#""version":1,"recipe""#, r#""version":2,"recipe""#),
        ok.replace(r#""description":"d""#, r#""description":"d","run":"cmd""#),
        file(r#"{"kind":"shell","command":"x"}"#),
        file(r#"{"kind":"save","name":"../x.txt"}"#),
        file(r#"{"kind":"save","name":"a.txt","dir":"/tmp"}"#),
        file("{\"kind\":\"ask\",\"prompt\":\"Do {input} \u{202E}evil\"}"),
        format!("{ok}{}", " ".repeat(MAX_RECIPE_BYTES as usize)),
    ] {
        assert!(portable::import(&bad, &[]).is_err(), "{}", bad.chars().take(200).collect::<String>());
    }
}

#[test]
fn an_import_never_takes_a_taken_id() {
    let ok = file(r#"{"kind":"ask","prompt":"Do {input}"}"#);
    let taken = vec!["my-recipe".to_string(), "my-recipe-2".to_string()];
    assert_eq!(portable::import(&ok, &taken).unwrap().id, "my-recipe-3");
    assert_eq!(portable::free_id("Summarize document", &[]), "summarize-document-2", "a ready-made id");
    assert_eq!(portable::free_id("run", &[]), "recipe");
}

#[test]
fn times_of_a_schedule() {
    assert_eq!(parse_at("00:00"), Some(0));
    assert_eq!(parse_at("9:30"), Some(9 * 3600 + 30 * 60));
    for bad in ["24:00", "12:60", "12", "12:5", "-1:00", "a:bb", ""] {
        assert_eq!(parse_at(bad), None, "{bad}");
    }
    assert!(valid_timing(15, "") && valid_timing(0, "07:00") && valid_timing(MAX_EVERY_MINUTES, ""));
    assert!(!valid_timing(14, "") && !valid_timing(0, "") && !valid_timing(60, "07:00") && !valid_timing(MAX_EVERY_MINUTES + 1, ""));
    let every = Item { every_minutes: 60, ..Item::default() };
    assert_eq!(next_after(&every, 1000, 0), 4600);
    let daily = Item { at: "12:00".into(), ..Item::default() };
    assert_eq!(next_after(&daily, 1000, 11 * 3600), 1000 + 3600);
    assert_eq!(next_after(&daily, 1000, 13 * 3600), 1000 + 23 * 3600);
    assert_eq!(next_after(&daily, 1000, 12 * 3600), 1000 + 86_400, "at the time itself: tomorrow");
}

fn item(id: &str, enabled: bool, next: u64) -> Item {
    Item { id: id.into(), every_minutes: 60, enabled, next_run: next, ..Item::default() }
}

#[test]
fn only_enabled_schedules_run_when_the_switch_is_on() {
    let mut s = Schedules { on: false, items: vec![item("a", true, 10)] };
    assert_eq!(due(&s, 100), None);
    s.on = true;
    s.items = vec![item("paused", false, 1), item("later", true, 200), item("b", true, 50), item("a", true, 10)];
    assert_eq!(due(&s, 100), Some(3));
    assert_eq!(due(&s, 5), None);
}

#[test]
fn missed_times_are_not_made_up() {
    let mut s = Schedules { on: true, items: vec![item("a", true, 10), item("b", true, 5000)] };
    skip_missed(&mut s, 1000, 0);
    assert_eq!((s.items[0].next_run, s.items[1].next_run), (4600, 5000));
}

#[test]
fn the_schedule_file_is_kept_and_a_damaged_one_is_off() {
    let home = tmp();
    assert_eq!(load(&home), Schedules::default());
    change(&home, |s| {
        s.on = true;
        s.items.push(item("a", true, 1));
        Ok(())
    })
    .unwrap();
    assert_eq!(load(&home).items.len(), 1);
    std::fs::write(home.join("recipe-schedules.json"), "{").unwrap();
    assert!(!load(&home).on);
}
