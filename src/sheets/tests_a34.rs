//! Tests of the semantic check against the question (A34-SHEETS, `semantic.rs`) and of the evidence that comes with every answer. The model is a script
//! (canned queries); nothing here runs a real model. Planted bugs (`BURITI_PLANT_A34_SHEETS=<n>`, test builds only; the table of ids is in `tools/plants.js`
//! notes of the decision draft) and the test that catches each:
//!
//! - 1 accents are not folded: `fold_ignores_case_accents_and_punctuation`, `question_names_columns_and_values`.
//! - 2 case is not folded: the same two tests.
//! - 3 values of text columns are never looked at: `question_names_columns_and_values`, `missing_says_what_the_query_leaves_out`.
//! - 4 a column the question names whole does not settle an ambiguity: `a_word_that_fits_two_columns_is_asked_not_guessed`, `a_value_in_two_columns_is_asked`.
//! - 5 the `where` of the query is not read: `missing_says_what_the_query_leaves_out`, `uses_say_which_columns_and_what_for`.
//! - 6 a value is found inside another word (`pear` in `pearl`): `matching_is_by_whole_words`.
//! - 7 a count of rows is asked for a column: `counting_rows_needs_no_column`.
//! - 8 the query is never sent back for what it leaves out: `flow_sends_the_query_back_once_for_what_it_leaves_out`.
//! - 9 the warning is dropped: `flow_still_missing_answers_with_a_warning`, `flow_second_try_refused_keeps_the_first_with_a_warning`.
//! - 10 a word that fits two columns is asked even when the query uses neither: `a_word_that_fits_two_columns_is_asked_not_guessed`.
//! - 11 the columns used are not listed: `the_answer_carries_its_evidence`.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{json, Value as J};

use super::{
    ask::{self, Model},
    open, semantic,
    table::Table,
    Limits,
};
use crate::{grammar::Grammar, sheetq::RunLimits};

const DATA: &str = "Order Date,Ship Date,Region,Product,Amount,Qty\n2024-01-05,2024-01-09,North,Apple,10.10,2\n2024-01-17,2024-01-20,South,Pear,20.20,1\n2024-02-03,2024-02-04,S\u{e3}o Paulo,Pear,0.10,5\n2024-02-20,2024-02-25,south,Apple,0.20,4\n";

fn table(csv: &str) -> Table {
    open(csv.as_bytes(), "t.csv", None, None, &Limits::default()).unwrap()
}

fn data() -> Table {
    table(DATA)
}

struct Script {
    replies: Mutex<Vec<String>>,
    seen: Mutex<Vec<Vec<(String, String)>>>,
}

impl Script {
    fn new(replies: &[J]) -> Script {
        Script { replies: Mutex::new(replies.iter().map(|j| if j.is_string() { j.as_str().unwrap().to_string() } else { j.to_string() }).collect()), seen: Mutex::new(vec![]) }
    }
    fn calls(&self) -> usize {
        self.seen.lock().unwrap().len()
    }
}

#[async_trait]
impl Model for Script {
    async fn complete(&self, messages: &[(String, String)], _grammar: Option<Arc<Grammar>>) -> Result<String, String> {
        self.seen.lock().unwrap().push(messages.to_vec());
        let mut r = self.replies.lock().unwrap();
        if r.is_empty() {
            return Err("the script has no more replies".to_string());
        }
        Ok(r.remove(0))
    }
}

fn col(n: &str) -> J {
    json!({"col": n})
}

/// total of Amount, with no condition
fn total_all() -> J {
    json!({"select": [{"agg": "sum", "as": "total", "expr": col("Amount")}]})
}

/// total of Amount where Region is South
fn total_south() -> J {
    json!({"select": [{"agg": "sum", "as": "total", "expr": col("Amount")}], "where": {"cmp": "eq", "l": col("Region"), "r": {"lit": "South"}}})
}

fn latest_order_date() -> J {
    json!({"select": [{"agg": "max", "as": "latest", "expr": col("Order Date")}]})
}

fn count_rows() -> J {
    json!({"select": [{"agg": "count", "as": "n"}]})
}

async fn run(t: &Table, q: &str, replies: &[J]) -> (Result<ask::Answer, String>, Script) {
    let m = Script::new(replies);
    let r = ask::ask(t, q, &m, &RunLimits::default()).await;
    (r, m)
}

// ------------------------------------------------------------------------------------------------ the pure part

#[test]
fn fold_ignores_case_accents_and_punctuation() {
    assert_eq!(semantic::phrase("S\u{e3}o-PAULO!"), "sao paulo");
    assert_eq!(semantic::phrase("  Caf\u{e9}  CR\u{c8}ME "), "cafe creme");
    assert_eq!(semantic::phrase("Pears"), "pear");
    assert_eq!(semantic::phrase("class"), "class", "a double s is not a plural");
    assert_eq!(semantic::phrase("Q1_2024"), "q1 2024");
}

#[test]
fn question_names_columns_and_values() {
    let t = data();
    let m = semantic::mentions("Total amount for PEARS in sao paulo", &t);
    assert_eq!(m.columns, vec![t.find("Amount").unwrap()]);
    let mut vals: Vec<(String, String)> = m.values.iter().map(|(c, raw, p)| (t.cols[*c].name.clone(), format!("{raw}={p}"))).collect();
    vals.sort();
    assert_eq!(vals, vec![("Product".to_string(), "Pear=pear".to_string()), ("Region".to_string(), "S\u{e3}o Paulo=sao paulo".to_string())]);
    // a question that names nothing names nothing
    let m = semantic::mentions("what is the grand figure", &t);
    assert!(m.columns.is_empty() && m.values.is_empty() && m.ambiguous.is_empty());
    // the column is named by its whole name only, with a plural
    let m = semantic::mentions("show the order dates", &t);
    assert_eq!(m.columns, vec![t.find("Order Date").unwrap()]);
}

#[test]
fn matching_is_by_whole_words() {
    let t = data();
    let m = semantic::mentions("pearl price", &t);
    assert!(m.values.is_empty(), "pear is not a word of that question: {:?}", m.values);
    // the same on the side of the query: the literal 'Pearl' does not use the value Pear
    let u = semantic::uses(&json!({"select": [{"expr": col("Product")}], "where": {"cmp": "eq", "l": col("Product"), "r": {"lit": "Pearl"}}}), &t);
    assert!(!u.has_lit("pear"));
    assert!(u.has_lit("pearl"));
    // a literal that holds the value as whole words does use it ('New York' uses York); an in-list and a contains are read too
    let u = semantic::uses(&json!({"select": [{"expr": col("Product")}], "where": {"or": [{"in": col("Region"), "values": ["North", "S\u{e3}o Paulo"]}, {"contains": col("Product"), "text": "red apple"}]}}), &t);
    assert!(u.has_lit("north") && u.has_lit("sao paulo") && u.has_lit("apple"));
    assert!(!u.has_lit("pear"));
}

#[test]
fn missing_says_what_the_query_leaves_out() {
    let t = data();
    let m = semantic::mentions("total amount in South", &t);
    let miss = semantic::missing(&m, &semantic::uses(&total_all(), &t), &t);
    assert_eq!(miss.len(), 1, "{miss:?}");
    assert_eq!(miss[0], "the question mentions \"South\" (a value of the column \"Region\") but the query does not use it");
    assert!(semantic::missing(&m, &semantic::uses(&total_south(), &t), &t).is_empty());
    // a named column that the query leaves out
    let m = semantic::mentions("total amount per product", &t);
    let miss = semantic::missing(&m, &semantic::uses(&total_all(), &t), &t);
    assert_eq!(miss, vec!["the question mentions the column \"Product\" but the query does not use it".to_string()]);
    let by_product = json!({"select": [{"expr": col("Product")}, {"agg": "sum", "as": "t", "expr": col("Amount")}], "group_by": [col("Product")]});
    assert!(semantic::missing(&m, &semantic::uses(&by_product, &t), &t).is_empty());
    // the case of the value and of the literal do not matter
    let m = semantic::mentions("amount for NORTH", &t);
    let north = json!({"select": [{"agg": "sum", "as": "t", "expr": col("Amount")}], "where": {"cmp": "eq", "l": col("Region"), "r": {"lit": "north"}}});
    assert!(semantic::missing(&m, &semantic::uses(&north, &t), &t).is_empty());
}

#[test]
fn counting_rows_needs_no_column() {
    let t = data();
    let m = semantic::mentions("how many products", &t);
    assert_eq!(m.columns, vec![t.find("Product").unwrap()]);
    assert!(semantic::missing(&m, &semantic::uses(&count_rows(), &t), &t).is_empty());
    // but a sum of a column that the question does not name is still left alone only when the named column is used
    let sum = json!({"select": [{"agg": "sum", "as": "t", "expr": col("Qty")}]});
    assert_eq!(semantic::missing(&m, &semantic::uses(&sum, &t), &t).len(), 1);
}

#[test]
fn uses_say_which_columns_and_what_for() {
    let t = data();
    let q = json!({"select": [{"expr": col("Product")}, {"agg": "sum", "as": "t", "expr": col("Amount")}], "where": {"cmp": "eq", "l": col("Region"), "r": {"lit": "South"}}, "group_by": [col("Product")]});
    let u = semantic::uses(&q, &t);
    let got: Vec<(String, Vec<String>)> = semantic::col_uses(&u, &t).into_iter().map(|(n, _, r)| (n, r)).collect();
    assert_eq!(
        got,
        vec![
            ("Product".to_string(), vec!["shown".to_string(), "group".to_string()]),
            ("Amount".to_string(), vec!["aggregate".to_string()]),
            ("Region".to_string(), vec!["filter".to_string()]),
        ]
    );
    assert!(u.lits.contains(&"south".to_string()));
    assert!(!u.counts_rows);
}

#[test]
fn a_word_that_fits_two_columns_is_asked_not_guessed() {
    let t = data();
    let m = semantic::mentions("what is the latest date", &t);
    assert_eq!(m.ambiguous.len(), 1, "{:?}", m.ambiguous);
    assert_eq!(m.ambiguous[0].word, "date");
    assert_eq!(m.ambiguous[0].cols, vec![0, 1]);
    // the query guessed one of the two: the person is asked
    let a = semantic::pick_ambiguity(&m, &semantic::uses(&latest_order_date(), &t)).expect("the query used one of the candidates");
    assert_eq!(a.word, "date");
    // a query that touches neither is not asked about (a count of rows needs no date)
    assert!(semantic::pick_ambiguity(&m, &semantic::uses(&count_rows(), &t)).is_none());
    // the question names one of them whole: nothing to ask
    let m = semantic::mentions("what is the latest order date", &t);
    assert!(m.ambiguous.is_empty(), "{:?}", m.ambiguous);
    assert!(semantic::pick_ambiguity(&m, &semantic::uses(&latest_order_date(), &t)).is_none());
}

#[test]
fn a_value_in_two_columns_is_asked() {
    let t = table("Origin,Dest,Qty\nLima,Quito,1\nQuito,Lima,2\nLima,Lima,4\n");
    let m = semantic::mentions("total qty for Lima", &t);
    assert_eq!(m.ambiguous.len(), 1, "{:?}", m.ambiguous);
    assert_eq!(m.ambiguous[0].cols, vec![0, 1]);
    assert_eq!(m.ambiguous[0].value.as_deref(), Some("lima"));
    let guess = json!({"select": [{"agg": "sum", "as": "t", "expr": col("Qty")}], "where": {"cmp": "eq", "l": col("Origin"), "r": {"lit": "Lima"}}});
    assert!(semantic::pick_ambiguity(&m, &semantic::uses(&guess, &t)).is_some());
    // the question names Origin: no ambiguity
    let m = semantic::mentions("total qty for origin Lima", &t);
    assert!(m.ambiguous.is_empty(), "{:?}", m.ambiguous);
}

// ------------------------------------------------------------------------------------------------ the flow

#[tokio::test]
async fn flow_sends_the_query_back_once_for_what_it_leaves_out() {
    let t = data();
    let (r, m) = run(&t, "total amount in South", &[total_all(), total_south()]).await;
    let a = r.unwrap();
    assert_eq!(m.calls(), 2, "the first query left out South");
    assert!(a.retried);
    assert!(a.warnings.is_empty(), "{:?}", a.warnings);
    assert_eq!(a.matched, 2);
    assert_eq!(a.rows[0][0], "20.40");
    let seen = m.seen.lock().unwrap();
    let note = &seen[1][3].1;
    assert!(note.contains("does not match the question") && note.contains("\"South\""), "{note}");
    assert_eq!(seen[1][2].0, "assistant");
    // a query that already uses everything is asked once
    drop(seen);
    let (r, m) = run(&t, "total amount in South", &[total_south()]).await;
    assert!(r.unwrap().warnings.is_empty());
    assert_eq!(m.calls(), 1);
}

#[tokio::test]
async fn flow_still_missing_answers_with_a_warning() {
    let t = data();
    let (r, m) = run(&t, "total amount in South", &[total_all(), total_all(), total_south()]).await;
    let a = r.unwrap();
    assert_eq!(m.calls(), 2, "one more try, not two");
    assert_eq!(a.warnings.len(), 1, "{:?}", a.warnings);
    assert!(a.warnings[0].contains("\"South\"") && a.warnings[0].contains("does not use it"));
    assert_eq!(a.matched, 4, "the number is still shown, with its warning and its evidence");
    assert_eq!(a.table_rows, 4);
}

#[tokio::test]
async fn flow_second_try_refused_keeps_the_first_with_a_warning() {
    let t = data();
    // the first query ran the checks but leaves out South; the second and third replies are not queries
    let (r, m) = run(&t, "total amount in South", &[total_all(), json!("not json"), json!("still not json")]).await;
    let a = r.unwrap();
    assert_eq!(m.calls(), 3);
    assert_eq!(a.warnings.len(), 1);
    assert_eq!(a.rows[0][0], "30.60");
    // a refusal on the first try still ends in the old error after one retry
    let (r, m) = run(&t, "total amount in South", &[json!("not json"), json!("not json")]).await;
    assert_eq!(crate::errcode::code_of(&r.unwrap_err()).as_deref(), Some("err_sheet_query"));
    assert_eq!(m.calls(), 2);
}

#[tokio::test]
async fn flow_asks_the_person_to_choose_a_column() {
    let t = data();
    let (r, m) = run(&t, "what is the latest date", &[latest_order_date(), latest_order_date()]).await;
    let a = r.unwrap();
    assert_eq!(m.calls(), 1, "no second call: the person decides");
    let c = a.choose.as_ref().expect("a choose answer");
    assert_eq!(c.word, "date");
    assert_eq!(c.options, vec![("Order Date".to_string(), "date".to_string()), ("Ship Date".to_string(), "date".to_string())]);
    assert!(a.rows.is_empty() && a.columns.is_empty() && a.query_json.is_empty(), "no number is shown for a guess");
    assert!(a.text.contains("fits more than one column"), "{}", a.text);
    // the same question with the column written in it is answered
    let (r, _) = run(&t, "what is the latest date (date: \"Order Date\")", &[latest_order_date()]).await;
    let a = r.unwrap();
    assert!(a.choose.is_none());
    assert_eq!(a.rows[0][0], "2024-02-20");
    // a count of rows is answered, nothing to choose
    let (r, _) = run(&t, "how many rows have a date", &[count_rows()]).await;
    assert!(r.unwrap().choose.is_none());
}

#[tokio::test]
async fn the_answer_carries_its_evidence() {
    let t = data();
    let (r, _) = run(&t, "total amount in South", &[total_south()]).await;
    let a = r.unwrap();
    let cols: Vec<(String, String, Vec<String>)> = a.cols_used.iter().map(|c| (c.name.clone(), c.ty.clone(), c.roles.clone())).collect();
    assert_eq!(
        cols,
        vec![
            ("Amount".to_string(), "decimal".to_string(), vec!["aggregate".to_string()]),
            ("Region".to_string(), "text".to_string(), vec!["filter".to_string()]),
        ]
    );
    assert_eq!((a.matched, a.table_rows), (2, 4));
    assert_eq!(a.used.len(), 2);
    assert!(a.plain.iter().any(|l| l.starts_with("Only rows where:") && l.contains("'South'")), "{:?}", a.plain);
    // what the route sends
    let j = super::api::answer_json(&a);
    assert_eq!(j["table_rows"], 4);
    assert_eq!(j["cols_used"][1]["roles"][0], "filter");
    assert_eq!(j["cols_used"][1]["type"], "text");
    assert!(j["choose"].is_null());
    assert_eq!(j["warnings"].as_array().unwrap().len(), 0);
    // a choose answer is sent as such
    let amb = semantic::Ambiguity { word: "date".into(), cols: vec![0, 1], value: None };
    let c = ask::choose_answer(&amb, &t, false);
    let j = super::api::answer_json(&c);
    assert_eq!(j["choose"]["word"], "date");
    assert_eq!(j["choose"]["options"][1]["name"], "Ship Date");
    // the recipe step shows the warning too
    let mut w = a.clone();
    w.warnings = vec!["the question mentions \"X\" but the query does not use it".to_string()];
    assert!(crate::recipes::api::sheet_text(&w).contains("Check this answer: the question mentions \"X\""));
}
