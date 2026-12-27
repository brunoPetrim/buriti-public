//! Tests of the restricted language (A55-INTERP). Planted bugs: `BURITI_PLANT_A55_INTERP=<n>` (read once per process; run the whole
//! filter `interp` with the variable set and every id below must fail at least one test; `tests/interp_child.rs` catches 1 to 6 and 9 in the real child too).
//!   1 the step limit is not enforced              -> a_loop_that_never_ends_stops_at_the_step_limit
//!   2 the size limit of one value is off          -> a_doubling_string_stops_at_the_value_limit, a_huge_repeat_is_refused
//!   3 the live-memory total is never checked      -> many_big_values_stop_at_the_total_limit
//!   4 the wall-time limit is never checked        -> a_slow_program_stops_at_the_wall_limit
//!   5 the output limit is off                     -> printing_too_much_stops_at_the_output_limit
//!   6 the call depth limit is four times larger   -> deep_recursion_stops_at_the_depth_limit
//!   7 the verifier lets an unknown function pass  -> the_verifier_refuses_what_is_outside_the_language, the_parent_refuses_before_it_starts_a_child
//!   8 break/continue/return outside their place   -> the_verifier_refuses_what_is_outside_the_language
//!   9 the node limit of the parser is off         -> a_program_with_too_many_parts_is_refused
//!  10 the lexer skips a character it does not know -> a_character_outside_the_grammar_is_refused
//!  11 the parent does not check before the child  -> the_parent_refuses_before_it_starts_a_child
//!  12 the parent loses the coded error            -> the_parent_tells_every_end_of_the_child_apart
//!  13 the parent time limit is ignored            -> the_time_limit_is_the_documented_one_unless_a_test_lowers_it
//!  14 floor division truncates                    -> every_operator_matches_a_naive_reference
//!  15 the sign of the remainder follows the dividend -> every_operator_matches_a_naive_reference
//!  16 and / or do not short-circuit               -> text_list_and_logic_operators
//!  17 sort_desc sorts ascending                   -> aggregates_and_sorting
//!  18 mean divides by the whole length            -> aggregates_and_sorting
//!  19 group_by loses the order of first appearance -> a_table_is_read_by_columns_rows_and_groups
//!  20 the nesting limit of values is off          -> values_cannot_nest_without_limit
//!  21 `-=` adds, 22 `not in` is read as `in`, 23 `x.sort();` is accepted and does nothing, 24 a field of a list is refused, 25 `sort_desc(l, "k")` sorts ascending -> a67_habits_of_other_languages_are_read_as_the_same_program

use std::{path::Path, time::Duration};

use super::{
    child::{check_table, outcome, run_via, timeout_from_env, INTERP_CHILD_DEADLINE, INTERP_TIMEOUT},
    verify::{builtin_arity, verify_source, BUILTINS},
    Limits, RunOutput, HARD,
};
use crate::{
    errcode::{code_of, english, parse},
    pdf::ChildEnd,
    sheets,
};

fn lim() -> Limits {
    Limits { max_steps: 300_000, max_mem_bytes: 8 << 20, max_value_bytes: 1 << 20, max_output_bytes: 4096, max_wall_ms: 5000, max_depth: 64, max_code_bytes: 16 << 10 }
}

fn run_with(src: &str, l: &Limits) -> Result<RunOutput, String> {
    super::run(src, None, l)
}

fn table() -> sheets::Table {
    let csv = "city,qty,price\nRio,3,1.50\nSao Paulo,5,2.25\nRio,2,4.00\nRecife,,1.00\n";
    sheets::open(csv.as_bytes(), "t.csv", None, None, &sheets::Limits::default()).expect("the sample table")
}

/// The printed text of a program (no table); a failure shows the program and the English text of the error.
fn out(src: &str) -> String {
    match run_with(src, &lim()) {
        Ok(o) => o.output,
        Err(e) => panic!("{src}\n=> {}", english(&e)),
    }
}

fn out_t(src: &str) -> String {
    match super::run(src, Some(table()), &lim()) {
        Ok(o) => o.output,
        Err(e) => panic!("{src}\n=> {}", english(&e)),
    }
}

/// Code and arguments of the coded error of a program that must fail.
fn fails(src: &str, l: &Limits) -> (String, Vec<String>) {
    let e = run_with(src, l).expect_err("the program was expected to fail");
    let (c, a, _) = parse(&e).unwrap_or_else(|| panic!("not a coded error: {e}"));
    (c, a)
}

fn code(e: &str) -> String {
    code_of(e).unwrap_or_else(|| format!("(not coded) {e}"))
}

// ------------------------------------------------------------------------------------------------ operators

/// The reference of the integer operators, written differently from the interpreter (floats and loops, no `div_euclid`).
fn reference(sym: &str, a: i64, b: i64) -> String {
    let floor_div = || -> i64 { (a as f64 / b as f64).floor() as i64 };
    match sym {
        "+" => (a + b).to_string(),
        "-" => (a - b).to_string(),
        "*" => (a * b).to_string(),
        "//" => floor_div().to_string(),
        "%" => (a - b * floor_div()).to_string(),
        "==" => (a == b).to_string(),
        "!=" => (a != b).to_string(),
        "<" => (a < b).to_string(),
        "<=" => (a <= b).to_string(),
        ">" => (a > b).to_string(),
        ">=" => (a >= b).to_string(),
        _ => unreachable!(),
    }
}

#[test]
fn every_operator_matches_a_naive_reference() {
    let big = Limits { max_output_bytes: 64 * 1024, ..lim() };
    let vals: Vec<i64> = (-7..=7).collect();
    for sym in ["+", "-", "*", "//", "%", "==", "!=", "<", "<=", ">", ">="] {
        let (mut src, mut want) = (String::new(), String::new());
        for &a in &vals {
            for &b in &vals {
                if (sym == "//" || sym == "%") && b == 0 {
                    continue;
                }
                src.push_str(&format!("print(({a}) {sym} ({b}));\n"));
                want.push_str(&reference(sym, a, b));
                want.push('\n');
            }
        }
        let got = run_with(&src, &big).unwrap_or_else(|e| panic!("{sym}: {}", english(&e))).output;
        assert_eq!(got, want, "operator {sym}");
    }
    // true division: a float, compared by value (the text rounds to 10 decimals)
    let mut src = String::new();
    let mut pairs = Vec::new();
    for &a in &vals {
        for &b in &vals {
            if b != 0 {
                src.push_str(&format!("print(({a}) / ({b}));\n"));
                pairs.push((a, b));
            }
        }
    }
    let got = run_with(&src, &big).expect("division").output;
    let lines: Vec<&str> = got.lines().collect();
    assert_eq!(lines.len(), pairs.len());
    for (line, (a, b)) in lines.iter().zip(&pairs) {
        let x: f64 = line.parse().unwrap_or_else(|_| panic!("{line}"));
        assert!((x - *a as f64 / *b as f64).abs() < 1e-9, "{a} / {b} gave {line}");
        assert!(line.contains('.'), "a division is a float: {line}");
    }
}

#[test]
fn floats_and_mixed_numbers() {
    let src = r#"
print(7.5 // 2);
print(-7.5 // 2);
print(7.5 % 2);
print(-7.5 % 2);
print(1.5 + 1);
print(2 * 0.5);
print(1 / 3);
print(10 / 4);
print(1 == 1.0, 1 != 1.0, 2 < 2.5, 3 >= 3.0);
print(0.1 + 0.2);
"#;
    assert_eq!(out(src), "3.0\n-4.0\n1.5\n0.5\n2.5\n1.0\n0.3333333333\n2.5\ntrue false true true\n0.3\n");
}

#[test]
fn text_list_and_logic_operators() {
    let src = r#"
print("a" + "b");
print("ab" * 3, 2 * "xy");
print("a" < "b", "b" <= "a");
print([1, 2] + [3]);
print([0] * 3);
print(-(3), -(2.5));
print(not 0, not 1, not "", not [], not null, not "x");
print(1 and 0, 0 or "x", 1 and 2, null or false);
print([1, 2] == [1, 2], {a: 1} == {a: 1}, null == null, null == 0, "1" == 1);
print(false and (1 / 0 > 1), true or (1 / 0 > 1));
"#;
    let want = "ab\nababab xyxy\ntrue false\n[1, 2, 3]\n[0, 0, 0]\n-3 -2.5\ntrue false true true true false\nfalse true true false\ntrue true true false false\nfalse true\n";
    assert_eq!(out(src), want);
}

#[test]
fn the_errors_of_the_operators_are_coded_runtime_errors() {
    for src in [
        "print(1 // 0);",
        "print(1 % 0);",
        "print(1 / 0);",
        "print(1.5 / 0);",
        "print(9223372036854775807 + 1);",
        "print(-9223372036854775807 - 2);",
        "print(4611686018427387904 * 2);",
        "print(\"a\" - 1);",
        "print(1 < \"a\");",
        "print(null + 1);",
        "print(-\"a\");",
        "print(\"ab\" * -1);",
        "print([1][3]);",
        "print(\"abc\"[5]);",
        "print({a: 1}.b);",
        "print(len(5));",
    ] {
        let (c, _) = fails(src, &lim());
        assert_eq!(c, "err_interp_runtime", "{src}");
    }
}

// ------------------------------------------------------------------------------------------------ statements

#[test]
fn control_flow_scopes_and_functions() {
    let src = r#"
let total = 0;
let i = 0;
while i < 10 {
    i = i + 1;
    if i % 2 == 0 { continue; }
    if i > 7 { break; }
    total = total + i;
}
print(total, i);
let s = "";
for c in "abc" { s = s + upper(c); }
print(s);
for k in range(3) { print(k); }
for k in range(2, 4) { print(k); }
for k in {a: 1, b: 2} { print(k); }
let x = 1;
if true { let x = 2; print(x); }
print(x);
let y = 0;
for n in range(4) { y = y + n; }
print(y);
fn fib(n) {
    if n < 2 { return n; }
    return fib(n - 1) + fib(n - 2);
}
print(fib(15));
fn grade(n) {
    if n >= 90 { return "A"; } else if n >= 80 { return "B"; } else { return "C"; }
}
print(grade(95), grade(85), grade(10));
fn nothing() { }
print(nothing());
"#;
    assert_eq!(out(src), "16 9\nABC\n0\n1\n2\n2\n3\na\nb\n2\n1\n6\n610\nA B C\nnull\n");
}

#[test]
fn lists_maps_and_copy_on_write() {
    let src = r#"
let xs = [1, 2, 3];
append(xs, 4);
xs[0] = 10;
print(xs, len(xs), xs[-1]);
let ys = xs;
ys[1] = 99;
print(xs[1], ys[1]);
let m = {a: 1};
m.b = 2;
m["c"] = 3;
print(m, m.a, keys(m), has(m, "b"), has(m, "z"), get(m, "z", 0));
fn bump(v) { v[0] = 99; return v; }
let a = [1, 2];
let b = bump(a);
print(a, b);
let words = ["x"];
append(words, "y");
print(words);
"#;
    let want = "[10, 2, 3, 4] 4 4\n2 99\n{\"a\": 1, \"b\": 2, \"c\": 3} 1 [\"a\", \"b\", \"c\"] true false 0\n[1, 2] [99, 2]\n[\"x\", \"y\"]\n";
    assert_eq!(out(src), want);
}

#[test]
fn text_and_number_builtins() {
    let src = format!(
        "print(split(\"a,b,c\", \",\"), join([\"x\", 1, 2.5], \"-\"), trim(\"  hi \"), upper(\"ab\"), lower(\"AB\"), contains(\"hello\", \"ell\"), contains([1, 2], 2), len(\"h\u{e9}llo\"));\n\
         print(slice([1, 2, 3, 4], 1, 3), slice(\"hello\", -3, 5), slice([1, 2, 3], 2, 1));\n\
         print(int(\"42\"), int(3.9), int(-3.9), float(\"2.5\"), round(2.5), round(-2.5), round(3.14159, 2), floor(-1.5), ceil(1.2), abs(-4), str(12) + \"x\");\n\
         print(type(1), type(1.5), type(\"a\"), type([]), type({{}}), type(null), type(true));\n\
         print(len(\"a\\tb\"));\n"
    );
    let want = "[\"a\", \"b\", \"c\"] x-1-2.5 hi AB ab true true 5\n[2, 3] llo []\n42 3 -3 2.5 3 -3 3.14 -2 2 4 12x\ninteger float text list map null boolean\n3\n";
    assert_eq!(out(&src), want);
}

#[test]
fn the_result_is_the_last_top_level_expression() {
    let o = run_with("1 + 2;", &lim()).unwrap();
    assert_eq!((o.output.as_str(), o.result.as_deref()), ("", Some("3")));
    let o = run_with("print(1);\n\"hi\";", &lim()).unwrap();
    assert_eq!((o.output.as_str(), o.result.as_deref()), ("1\n", Some("hi")));
    assert_eq!(run_with("let x = 1;", &lim()).unwrap().result, None);
    assert_eq!(run_with("null;", &lim()).unwrap().result, None);
    assert_eq!(run_with("[1, \"a\"];", &lim()).unwrap().result.as_deref(), Some("[1, \"a\"]"));
    assert!(run_with("1; let y = 2;", &lim()).unwrap().result.is_none(), "a later statement that is not an expression clears the result");
}

// ------------------------------------------------------------------------------------------------ columns and rows

#[test]
fn aggregates_and_sorting() {
    let src = r#"
print(sum([1, 2, 3]), sum([1, 2.5]), sum([]), mean([1, 2, 3, 4]), mean([]), mean([1, null, 3]));
print(min([3, 1, 2]), max(["b", "a"]), count([1, null, 2]), min([]));
print(distinct([1, 1.0, 2, "a", "a"]));
print(sort([3, 1, 2]), sort_desc([3, 1, 2]), sort(["b", "a"]));
print(sort([2, null, 1]), sort_desc([2, null, 1]), reverse([1, 2, 3]), reverse("abc"));
print(sort([2.5, 1, 3]));
"#;
    let want = "6 3.5 0 2.5 null 2.0\n1 b 2 null\n[1, 2, \"a\"]\n[1, 2, 3] [3, 2, 1] [\"a\", \"b\"]\n[1, 2, null] [2, 1, null] [3, 2, 1] cba\n[1, 2.5, 3]\n";
    assert_eq!(out(src), want);
    for bad in ["sort([1, \"a\"]);", "sum([1, \"a\"]);", "min([1, \"a\"]);", "sort([[1]]);"] {
        assert_eq!(fails(bad, &lim()).0, "err_interp_runtime", "{bad}");
    }
}

#[test]
fn a_table_is_read_by_columns_rows_and_groups() {
    let src = r#"
let total = 0;
for r in rows() { if r.qty != null { total = total + r.price * r.qty; } }
print(total);
print(nrows(), columns());
print(sum(col("qty")), count(col("qty")), mean(col("qty")), min(col("qty")), max(col("qty")));
print(sum(col("price")));
for g in group_by(rows(), "city") { print(g.key, g.count, sum(pluck(g.rows, "price"))); }
print(len(filter(rows(), "price", ">", 1.9)), len(filter(rows(), "city", "==", "Rio")), len(filter(rows(), "city", "contains", "o")));
for r in sort_by_desc(rows(), "price") { print(r.city); }
print(join(pluck(sort_by(rows(), "qty"), "city"), ","));
let r = rows()[1];
print(r.city, r["price"], has(r, "qty"), len(r), get(r, "nope", "none"));
print(rows()[0]);
print(col("city"));
"#;
    let want = "23.75\n4 [\"city\", \"qty\", \"price\"]\n10 3 3.3333333333 2 5\n8.75\nRio 2 5.5\nSao Paulo 1 2.25\nRecife 1 1\n2 2 3\nRio\nSao Paulo\nRio\nRecife\nRio,Rio,Sao Paulo,Recife\nSao Paulo 2.25 true 3 none\n{\"city\": \"Rio\", \"qty\": 3, \"price\": 1.5}\n[\"Rio\", \"Sao Paulo\", \"Rio\", \"Recife\"]\n";
    assert_eq!(out_t(src), want);
    // a wrong column, no table, a wrong field
    for (src, with_table) in [("col(\"nope\");", true), ("rows();", false), ("rows()[0].nope;", true), ("print(rows()[3].qty + 1);", true)] {
        let r = if with_table { super::run(src, Some(table()), &lim()) } else { run_with(src, &lim()) };
        let e = r.expect_err(src);
        assert_eq!(code(&e), "err_interp_runtime", "{src}");
    }
}

#[test]
fn a_program_reads_a_real_csv_end_to_end() {
    // the same path as the route: a table that came out of the spreadsheet reader
    let t = sheets::open(b"name,score\nAnn,10\nBob,7\nCy,\n", "s.csv", None, None, &sheets::Limits::default()).unwrap();
    let o = super::run("let best = max(col(\"score\")); for r in rows() { if r.score == best { print(r.name); } }", Some(t), &lim()).unwrap();
    assert_eq!(o.output, "Ann\n");
}

// ------------------------------------------------------------------------------------------------ the limits

#[test]
fn a_loop_that_never_ends_stops_at_the_step_limit() {
    let l = Limits { max_steps: 50_000, max_wall_ms: 400, ..lim() };
    let (c, a) = fails("while true { }", &l);
    assert_eq!((c.as_str(), a), ("err_interp_steps", vec!["50000".to_string()]));
    // the same with a body and with `for` over a long range
    assert_eq!(fails("let i = 0; while true { i = i + 1; }", &l).0, "err_interp_steps");
    assert_eq!(fails("for i in range(100000000) { }", &l).0, "err_interp_steps");
    // a run that stops by the limit is deterministic: same error, same steps
    assert_eq!(run_with("while true { }", &l).unwrap_err(), run_with("while true { }", &l).unwrap_err());
}

#[test]
fn a_slow_program_stops_at_the_wall_limit() {
    // the step limit is as far away as the interpreter allows (HARD.max_steps; 20 million was reached before 150 ms on an Apple M1 in the CI of 0.9.4, so the error came as steps); only the clock can stop this one in time
    let l = Limits { max_steps: HARD.max_steps, max_wall_ms: 50, ..lim() };
    let t = std::time::Instant::now();
    let (c, a) = fails("while true { }", &l);
    assert_eq!((c.as_str(), a), ("err_interp_time", vec!["50".to_string()]));
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
}

#[test]
fn a_doubling_string_stops_at_the_value_limit() {
    let (c, a) = fails("let s = \"ab\"; while true { s = s + s; }", &lim());
    assert_eq!(c, "err_interp_memory");
    assert_eq!(a[0], "value", "one value passed its own limit, not the total: {a:?}");
}

#[test]
fn a_huge_repeat_is_refused() {
    assert_eq!(fails("let a = \"ab\" * 10000000;", &lim()).1[0], "value");
    assert_eq!(fails("let a = [0] * 3000000;", &lim()).1[0], "value");
    assert_eq!(fails("let a = range(3000000);", &lim()).1[0], "value");
    // an empty text or list repeated a huge number of times is empty and instant
    assert_eq!(out("print(len(\"\" * 1000000000000), len([] * 1000000000000));"), "0 0\n");
}

#[test]
fn many_big_values_stop_at_the_total_limit() {
    // every concatenation costs one step per byte copied (about 65 000 here), so the step limit must be far above the 4 MiB the loop needs
    let l = Limits { max_mem_bytes: 4 << 20, max_value_bytes: 1 << 20, max_steps: 100_000_000, ..lim() };
    let (c, a) = fails("let blob = \"x\" * 65536;\nlet xs = [];\nwhile true { append(xs, blob + \"y\"); }", &l);
    assert_eq!(c, "err_interp_memory");
    assert_eq!(a[0], "total", "{a:?}");
}

#[test]
fn printing_too_much_stops_at_the_output_limit() {
    let l = Limits { max_output_bytes: 1000, max_steps: 50_000, ..lim() };
    let (c, a) = fails("while true { print(\"xxxxxxxx\"); }", &l);
    assert_eq!((c.as_str(), a), ("err_interp_output", vec!["1000".to_string()]));
    // one print larger than the limit
    assert_eq!(fails("print(\"a\" * 5000);", &l).0, "err_interp_output");
    // exactly at the limit is fine
    let ok = run_with("print(\"a\" * 9);", &Limits { max_output_bytes: 10, ..lim() }).unwrap();
    assert_eq!(ok.output.len(), 10);
}

#[test]
fn deep_recursion_stops_at_the_depth_limit() {
    let (c, a) = fails("fn f(n) { return f(n + 1); }\nf(1);", &lim());
    assert_eq!((c.as_str(), a), ("err_interp_depth", vec!["64".to_string()]));
    // a recursion that fits is fine
    assert_eq!(out("fn d(n) { if n == 0 { return 0; } return 1 + d(n - 1); }\nprint(d(60));"), "60\n");
}

#[test]
fn values_cannot_nest_without_limit() {
    let e = run_with("let x = [];\nfor i in range(40) { x = [x]; }", &lim()).unwrap_err();
    assert_eq!(code(&e), "err_interp_runtime");
    assert!(english(&e).contains("nested too deeply"), "{}", english(&e));
}

// ------------------------------------------------------------------------------------------------ the check before running

/// Forms that small models write out of habit (D524): each is read as the form of the language and gives the same result. Plants 21 to 23.
#[test]
fn a67_habits_of_other_languages_are_read_as_the_same_program() {
    for (habit, plain) in [
        ("let x = 5;\nx += 2;\nx -= 10;\nprint(x);", "let x = 5;\nx = x + 2;\nx = x - 10;\nprint(x);"),
        ("let x = 9;\nx -= 2 - 1;\nprint(x);", "let x = 9;\nx = x - (2 - 1);\nprint(x);"),
        ("let m = {a: 1};\nm[\"a\"] += 2;\nm.a += 3;\nprint(m);", "let m = {a: 6};\nprint(m);"),
        ("let l = [];\nl.append(3);\nl.append(1);\nprint(l, l.len(), l.sort(), \" A b \".trim().lower());", "print([3, 1], 2, [1, 3], \"a b\");"),
        ("let l = [1, 2];\nprint(1 in l, 3 in l, 3 not in l, 1 not in l, not 1 in l, \"b\" in \"abc\", \"k\" in {k: 0});", "print(true, false, true, false, false, true, true);"),
        ("let m = {a: 1, b: 4};\nprint(sum(m), mean(m), max(values(m)), m.values(), m.get(\"z\", 7));", "print(5, 2.5, 4, [1, 4], 7);"),
        ("for x in [1, 2, 3] { if x in [1, 3] { print(x); } }", "print(1);\nprint(3);"),
    ] {
        assert_eq!(out(habit), out(plain), "{habit}");
    }
    // a row by position, and `filter` without a comparison
    assert_eq!(out_t("print(rows()[0][0] == rows()[0][columns()[0]], rows()[0][-1] == rows()[0][columns()[len(columns()) - 1]]);"), "true true\n");
    assert_eq!(out_t("let c = columns()[0];\nlet v = rows()[0][c];\nprint(len(filter(rows(), c, v)) == len(filter(rows(), c, \"==\", v)), len(filter(rows(), c, v)) > 0);"), "true true\n");
    assert_eq!(out_t("let c = columns()[0];\nprint(rows().city == pluck(rows(), \"city\"), len(filter(rows(), c, rows()[0][c]).city) > 0);"), "true true\n");
    let l = "let l = [{k: 2}, {k: 3}, {k: 1}];\n";
    assert_eq!(out(&format!("{l}print(l.k, sort(l, \"k\").k, sort_desc(l, \"k\").k);")), "[2, 3, 1] [1, 2, 3] [3, 2, 1]\n");
    for bad in ["[1, 2].k;", "sort([1, 2], \"k\");"] {
        assert!(run_with(bad, &lim()).is_err(), "{bad}");
    }
    for bad in ["rows()[0][99];", "filter(rows(), columns()[0], \">=\");"] {
        assert!(super::run(bad, Some(table()), &lim()).is_err(), "{bad}");
    }
    // in other languages these change the list in place; here they would do nothing, so they are refused with the way to write it
    for bad in ["let l = [2, 1];\nl.sort();\nprint(l);", "let l = [2, 1];\nl.reverse();\nprint(l);"] {
        let e = verify_source(bad, &lim()).err().unwrap_or_else(|| panic!("not refused: {bad}"));
        assert!(code(&e) == "err_interp_syntax" && english(&e).contains("x = "), "{}", english(&e));
    }
    assert_eq!(out("let l = [2, 1];\nl.append(0);\nprint(sort(l));"), "[0, 1, 2]\n");
    // no new power: a method is a function of the language or nothing, and only a variable can be appended to
    for bad in ["\"x\".open();", "rows().system();", "[1].append(2);", "let m = {a: []};\nm.a.append(1);", "let x = 1;\nx += ;", "3 += 1;", "let x = 1;\nlet y = x in;", "y += 1;"] {
        assert!(verify_source(bad, &lim()).is_err(), "{bad}");
    }
    let (c, _) = fails("max({a: 1});", &lim());
    assert_eq!(c, "err_interp_runtime", "the largest of a map is its key in one language and its value in another: refused");
}

#[test]
fn the_verifier_refuses_what_is_outside_the_language() {
    let l = lim();
    let refused = |src: &str| -> String { code(&verify_source(src, &l).err().unwrap_or_else(|| panic!("not refused: {src}"))) };
    // names that are not part of the language: no file, network, process, environment or eval
    for src in ["foo(1);", "open(\"x\");", "eval(\"1\");", "system(\"ls\");", "import(\"os\");", "exec(\"x\");", "fetch(\"http://x\");", "read_file(\"a\");", "env(\"PATH\");", "sleep(1);"] {
        assert_eq!(refused(src), "err_interp_refused", "{src}");
    }
    // variables
    for src in ["x = 1;", "print(y);", "let x = x + 1;", "fn f() { return g; }\nlet g = 1;", "if true { let q = 1; }\nprint(q);", "for i in range(2) { }\nprint(i);", "print;", "let n = nrows;"] {
        assert_eq!(refused(src), "err_interp_refused", "{src}");
    }
    // control words in the wrong place
    for src in ["break;", "continue;", "return 1;", "fn f() { break; }", "while true { fn g() { return 1; } }", "fn f() { while true { } return 1; }\nbreak;"] {
        let c = refused(src);
        assert!(c == "err_interp_refused" || c == "err_interp_syntax", "{src}: {c}");
    }
    assert_eq!(refused("break;"), "err_interp_refused");
    assert_eq!(refused("return 1;"), "err_interp_refused");
    assert_eq!(refused("fn f() { break; }"), "err_interp_refused");
    // arity, names of functions, append
    for src in ["len();", "len(1, 2);", "fn f(a) { return a; }\nf();", "fn f() { }\nfn f() { }", "fn print() { }", "let x = [];\nappend(x);", "append(rows(), 1);", "sum();"] {
        assert_eq!(refused(src), "err_interp_refused", "{src}");
    }
    // size
    assert_eq!(refused(""), "err_interp_refused");
    assert_eq!(refused("   \n  "), "err_interp_refused");
    assert_eq!(refused(&"#".repeat(17_000)), "err_interp_refused");
    // good programs pass
    for src in ["let x = 1;", "fn f(a, b) { return a + b; }\nprint(f(1, 2));", "# only a comment\nprint(1);", "let xs = [];\nappend(xs, 1);", "for r in rows() { print(r.a); }"] {
        assert!(verify_source(src, &l).is_ok(), "{src}");
    }
}

#[test]
fn a_character_outside_the_grammar_is_refused() {
    // the last group is valid if the character were simply skipped: only the lexer can refuse it
    for src in [
        "let x = 1 & 2;",
        "let x = 1 | 2;",
        "let x = $y;",
        "let x = 1 \\ 2;",
        "let x = !true;",
        "let x = 1 && 2;",
        "let \u{e9} = 1;",
        "let x = 1 ? 2 : 3;",
        "let x = @;",
        "let x = 1 ^ 2;",
        "let x = ~1;",
        "let x = 1 &;",
        "let x = 1 $;",
        "let x = @ 1;",
        "let x = `1`;",
        "let x = 1; \\",
        "print(1 ~);",
    ] {
        let e = verify_source(src, &lim()).err().unwrap_or_else(|| panic!("not refused: {src}"));
        assert_eq!(code(&e), "err_interp_syntax", "{src}");
    }
}

#[test]
fn the_grammar_refuses_what_it_does_not_have() {
    for src in [
        "print(1, 2",
        "let = 5;",
        "let x 5;",
        "let x = ;",
        "if x { }",
        "f(1)(2);",
        "1 = 2;",
        "let a = [];\na.b.c = 1;",
        "let x = 1;\nif x < 3 < 4 { }",
        "while true print(1);",
        "for x of [1] { }",
        "let x = \"abc;",
        "let x = 'a\nb';",
        "let x = \"a\\qb\";",
        "let x = 99999999999999999999;",
        "let x = 12abc;",
        "{ print(1); }",
        "let m = {a: 1, a: 2};",
        "print(1)\nprint(2)",
        "fn f(a, a) { }",
        "class A { }",
        "lambda x: x",
    ] {
        let e = verify_source(src, &lim()).err().unwrap_or_else(|| panic!("not refused: {src}"));
        let c = code(&e);
        assert!(c == "err_interp_syntax" || c == "err_interp_refused", "{src}: {c}");
    }
    // deep nesting
    let deep = format!("print({}1{});", "(".repeat(60), ")".repeat(60));
    assert_eq!(code(&verify_source(&deep, &lim()).unwrap_err()), "err_interp_syntax");
    let blocks = format!("{}{}", "if true { ".repeat(60), "}".repeat(60));
    assert_eq!(code(&verify_source(&blocks, &lim()).unwrap_err()), "err_interp_syntax");
}

#[test]
fn a_program_with_too_many_parts_is_refused() {
    let src = format!("print({});", vec!["1"; 5000].join("+"));
    assert!(src.len() < lim().max_code_bytes);
    // (through `run_with`, which checks on the big-stack thread: a tree this deep is walked recursively)
    let e = run_with(&src, &lim()).expect_err("more than the limit of parts");
    assert_eq!(code(&e), "err_interp_syntax");
    // a program just under the limit still runs
    let ok = format!("print({});", vec!["1"; 1500].join("+"));
    assert_eq!(out(&ok), "1500\n");
}

#[test]
fn every_builtin_of_the_table_has_an_implementation() {
    for (name, lo, hi) in BUILTINS {
        assert!(lo <= hi, "{name}");
        assert_eq!(builtin_arity(name), Some((*lo, *hi)));
        let args = vec!["null"; *lo].join(", ");
        let src = if *name == "append" { "let x = [];\nappend(x, null);".to_string() } else { format!("{name}({args});") };
        if let Err(e) = super::run(&src, Some(table()), &lim()) {
            let en = english(&e);
            assert!(!en.contains("unknown function") && !en.contains("not a function") && !en.contains("wrong number"), "{name}: {en}");
        }
    }
    // no builtin gives access to the machine
    for bad in ["open", "read", "write", "file", "exec", "system", "eval", "import", "fetch", "http", "env", "sleep", "time", "random", "os", "net", "spawn", "read_file", "input"] {
        assert!(builtin_arity(bad).is_none(), "{bad}");
    }
}

// ------------------------------------------------------------------------------------------------ the parent

#[test]
fn the_parent_refuses_before_it_starts_a_child() {
    let nowhere = Path::new("no-such-executable-for-the-interp-test");
    let e = run_via(nowhere, "nothing_here(1);", None, &lim(), Duration::from_secs(5)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_interp_refused"), "{e}");
    let e = run_via(nowhere, "let x = 1 & 2;", None, &lim(), Duration::from_secs(5)).unwrap_err();
    assert_eq!(code_of(&e).as_deref(), Some("err_interp_syntax"), "{e}");
    // with a good program the (missing) executable is what fails
    let e = run_via(nowhere, "print(1);", None, &lim(), Duration::from_secs(5)).unwrap_err();
    assert!(e.contains("could not start the file reader"), "{e}");
}

#[test]
fn the_parent_tells_every_end_of_the_child_apart() {
    let t = Duration::from_millis(1500);
    let e = outcome(ChildEnd::TimedOut, t).unwrap_err();
    assert_eq!(code(&e), "err_interp_timeout");
    assert_eq!(parse(&e).unwrap().1, vec!["2"]);
    assert_eq!(code(&outcome(ChildEnd::Capped(b"{\"output\":".to_vec()), t).unwrap_err()), "err_interp_output");
    // the coded error of the runner arrives intact
    let msg = super::err_steps(10);
    let e = outcome(ChildEnd::Exited { code: Some(40), out: msg.clone().into_bytes(), err: vec![] }, t).unwrap_err();
    assert_eq!(e, msg);
    assert_eq!(code(&outcome(ChildEnd::Exited { code: Some(40), out: vec![], err: vec![] }, t).unwrap_err()), "err_interp_crash");
    // killed for memory by the parent's watchdog
    let e = outcome(ChildEnd::Exited { code: None, out: vec![], err: b"memory limit exceeded".to_vec() }, t).unwrap_err();
    assert_eq!((code(&e).as_str(), parse(&e).unwrap().1[0].as_str()), ("err_interp_memory", "process"));
    // crashes: abort, signal, the watchdog, bad input, a stray exit code
    for c in [None, Some(24), Some(41), Some(134), Some(-1073741819), Some(1)] {
        assert_eq!(code(&outcome(ChildEnd::Exited { code: c, out: vec![], err: vec![] }, t).unwrap_err()), "err_interp_crash", "{c:?}");
    }
    // a good answer, and junk with a success code
    let ok = outcome(ChildEnd::Exited { code: Some(0), out: br#"{"output":"hi\n","result":"3","steps":9}"#.to_vec(), err: vec![] }, t).unwrap();
    assert_eq!(ok, RunOutput { output: "hi\n".to_string(), result: Some("3".to_string()), steps: 9 });
    let ok = outcome(ChildEnd::Exited { code: Some(0), out: br#"{"output":"","result":null,"steps":0}"#.to_vec(), err: vec![] }, t).unwrap();
    assert_eq!(ok.result, None);
    assert_eq!(code(&outcome(ChildEnd::Exited { code: Some(0), out: b"junk".to_vec(), err: vec![] }, t).unwrap_err()), "err_interp_crash");
}

#[test]
fn the_time_limit_is_the_documented_one_unless_a_test_lowers_it() {
    if std::env::var_os("BURITI_TEST_INTERP_TIMEOUT_MS").is_none() {
        assert_eq!(timeout_from_env(), INTERP_TIMEOUT);
    }
    assert!(INTERP_TIMEOUT < INTERP_CHILD_DEADLINE, "the parent decides first");
    assert!(Duration::from_millis(HARD.max_wall_ms) < INTERP_TIMEOUT, "the interpreter's own clock stops a program before the parent does");
    assert!(INTERP_TIMEOUT <= Duration::from_secs(60));
}

#[test]
fn the_child_clamps_the_limits_it_is_given() {
    let huge = Limits { max_steps: u64::MAX, max_mem_bytes: usize::MAX, max_value_bytes: usize::MAX, max_output_bytes: usize::MAX, max_wall_ms: u64::MAX, max_depth: usize::MAX, max_code_bytes: usize::MAX };
    assert_eq!(huge.clamp(), HARD);
    let small = Limits { max_steps: 10, ..lim() };
    assert_eq!(small.clamp(), small);
    assert_eq!(Limits::default().clamp(), Limits::default(), "the defaults are inside the hard ceilings");
}

#[test]
fn a_table_that_is_too_large_is_refused_before_the_child_starts() {
    let t = table(); // 4 rows, 3 columns
    assert!(check_table(&t, 12).is_ok());
    let e = check_table(&t, 11).unwrap_err();
    assert_eq!(code(&e), "err_interp_table");
    assert_eq!(parse(&e).unwrap().1, vec!["12", "11"]);
}

#[test]
fn the_route_is_owner_only() {
    assert_eq!(crate::lan::route_row("/api/interp/run"), Some(crate::lan::RouteClass::Manage));
    assert_eq!(crate::lan::route_row("/api/interp"), Some(crate::lan::RouteClass::Manage));
}
