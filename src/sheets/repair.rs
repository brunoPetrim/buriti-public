//! Meaning-preserving repairs of a refused query (A32-SHEETS, ROADMAP item 92). A small model often writes a query that is nearly right: a column
//! written as `order_date` for `Order Date`, an `order_by` that names the column inside an aggregate instead of the `as` name of the select item.
//! The checker (`crate::sheetq::check`) refuses these. Before the person sees a refusal, the program tries the repairs below, ONE time, on the JSON
//! of the query. The rules of this file:
//!
//! - A repair only runs AFTER the checker refused the query as it was written (a query that passes is never touched).
//! - A repair only renames a REFERENCE to something that already exists in the table or in the query, and only when exactly ONE thing can be meant.
//!   Two candidates = no repair (the person gets the refusal and the model gets a second try). Nothing is added, removed or computed: no aggregate is
//!   guessed (a `sum` without `expr` is NOT given a column when the table has several number columns), no condition is changed, no literal is touched (text under `"lit"` is skipped).
//! - The rewritten query goes through the SAME checker again, so a repair can never open a power the language does not have.
//! - Every repair is returned as a sentence and the answer shows it (`Answer::repairs`): the person sees what was changed.
//!
//! What is repaired: (1) a `"col"` name that matches no column but equals exactly one column when case, spaces, `_` and `-` are ignored;
//! (2) an `order_by` `"by"` that matches no select item but (a) equals exactly one `as` name when `_`, `-`, spaces and case are ignored, or
//! (b) names a column that exactly one select item uses, and that item has an `as` name; (3) a `sum` or `avg` without `expr` when the table has exactly
//! one number column (a small model leaves it out again after being told, D524).

use serde_json::Value as J;

use super::{plant, table::Table};

/// Lower case, `_` and `-` read as spaces, runs of spaces as one.
fn norm(s: &str) -> String {
    let text = s.replace(['_', '-'], " ");
    let words: Vec<String> = text.split_whitespace().map(|w| if plant(31) { w.to_string() } else { w.to_lowercase() }).collect();
    words.join(" ")
}

/// The only column that `name` can mean, or `None` (no column, or several).
fn unique_column(t: &Table, name: &str) -> Option<usize> {
    if let Some(i) = t.find(name) {
        return Some(i);
    }
    let want = norm(name);
    if want.is_empty() {
        return None;
    }
    let hits: Vec<usize> = (0..t.cols.len()).filter(|&i| norm(&t.cols[i].name) == want).collect();
    if hits.len() == 1 || (plant(33) && !hits.is_empty()) {
        Some(hits[0])
    } else {
        None
    }
}

fn fix_cols(j: &mut J, t: &Table, reps: &mut Vec<String>) {
    match j {
        J::Object(m) => {
            let found = m.get("col").and_then(J::as_str).map(str::to_string);
            if let Some(name) = found {
                if t.find(&name).is_none() {
                    if let Some(i) = unique_column(t, &name) {
                        let real = t.cols[i].name.clone();
                        if !plant(34) {
                            reps.push(format!("the column \"{name}\" was read as \"{real}\""));
                        }
                        m.insert("col".to_string(), J::String(real));
                    }
                }
                return;
            }
            for (k, v) in m.iter_mut() {
                if k.as_str() != "lit" {
                    fix_cols(v, t, reps);
                }
            }
        }
        J::Array(a) => {
            for v in a.iter_mut() {
                fix_cols(v, t, reps);
            }
        }
        _ => {}
    }
}

/// The columns an expression uses (by index, once each).
fn cols_in(j: &J, t: &Table, out: &mut Vec<usize>) {
    match j {
        J::Object(m) => {
            if let Some(name) = m.get("col").and_then(J::as_str) {
                if let Some(i) = t.find(name) {
                    if !out.contains(&i) {
                        out.push(i);
                    }
                }
                return;
            }
            for (k, v) in m {
                if k.as_str() != "lit" {
                    cols_in(v, t, out);
                }
            }
        }
        J::Array(a) => {
            for v in a {
                cols_in(v, t, out);
            }
        }
        _ => {}
    }
}

fn fix_order_by(j: &mut J, t: &Table, reps: &mut Vec<String>) {
    let Some(sel) = j.get("select").and_then(J::as_array) else { return };
    // the `as` name as the checker reads it (trimmed, at most 60 characters)
    let aliases: Vec<Option<String>> = sel
        .iter()
        .map(|it| it.get("as").and_then(J::as_str).map(|s| s.trim().chars().take(60).collect::<String>()).filter(|s| !s.is_empty()))
        .collect();
    let used: Vec<Vec<usize>> = sel
        .iter()
        .map(|it| {
            let mut v = Vec::new();
            if let Some(e) = it.get("expr") {
                cols_in(e, t, &mut v);
            }
            v
        })
        .collect();
    let Some(order) = j.get("order_by").and_then(J::as_array) else { return };
    let mut changes: Vec<(usize, String, String)> = Vec::new();
    for (n, o) in order.iter().enumerate() {
        let Some(by) = o.get("by").and_then(J::as_str) else { continue };
        let want = by.trim().to_lowercase();
        if aliases.iter().flatten().any(|a| a.to_lowercase() == want) {
            continue; // it already names a select item
        }
        // (a) the same `as` name written with other case, spaces or underscores
        let nb = norm(by);
        let cands: Vec<&String> = if nb.is_empty() { vec![] } else { aliases.iter().flatten().filter(|a| norm(a) == nb).collect() };
        if cands.len() == 1 {
            changes.push((n, by.to_string(), cands[0].clone()));
            continue;
        }
        // (b) the column that exactly one select item uses (which has an `as` name to point at)
        if let Some(ci) = unique_column(t, by) {
            let refs: Vec<usize> = (0..sel.len()).filter(|&i| used[i].contains(&ci)).collect();
            let pick = if refs.len() == 1 || (plant(32) && !refs.is_empty()) { Some(refs[0]) } else { None };
            if let Some(Some(alias)) = pick.map(|i| aliases[i].clone()) {
                changes.push((n, by.to_string(), alias));
            }
        }
    }
    if changes.is_empty() {
        return;
    }
    if let Some(arr) = j.get_mut("order_by").and_then(J::as_array_mut) {
        for (n, by, alias) in changes {
            if let Some(m) = arr.get_mut(n).and_then(J::as_object_mut) {
                m.insert("by".to_string(), J::String(alias.clone()));
                if !plant(34) {
                    reps.push(format!("\"order_by\" \"{by}\" was read as the select item \"{alias}\""));
                }
            }
        }
    }
}

/// (3) A total or an average with no column, in a table where only one column holds numbers.
fn fix_missing_expr(j: &mut J, t: &Table, reps: &mut Vec<String>) {
    let nums: Vec<&str> = t.cols.iter().filter(|c| c.ty.is_num()).map(|c| c.name.as_str()).collect();
    if nums.is_empty() || (nums.len() != 1 && !plant(37)) {
        return; // several could be meant
    }
    let name = nums[0].to_string();
    let Some(sel) = j.get_mut("select").and_then(J::as_array_mut) else { return };
    for it in sel.iter_mut().filter_map(J::as_object_mut) {
        let agg = it.get("agg").and_then(J::as_str).unwrap_or("").to_string();
        if matches!(agg.as_str(), "sum" | "avg") && !it.contains_key("expr") {
            it.insert("expr".to_string(), serde_json::json!({ "col": name }));
            if !plant(38) {
                reps.push(format!("\"{agg}\" was given the only number column, \"{name}\""));
            }
        }
    }
}

/// A query that groups by something the answer does not show gives nameless results ("3 results: 360; 175; 40", seen with two real models, D524).
/// The groups are put in front of the select items. No number changes: the rows are the same, each one only says which group it is. This is the one
/// change made to a query the checker accepted; `None` = nothing to add.
pub fn show_groups(j: &J) -> Option<(J, String)> {
    if plant(39) {
        return None;
    }
    let same = |a: &J, b: &J| a.to_string().to_lowercase() == b.to_string().to_lowercase();
    let sel = j.get("select")?.as_array()?;
    let hidden: Vec<&J> = j.get("group_by")?.as_array()?.iter().filter(|k| !sel.iter().any(|it| it.get("agg").is_none() && it.get("expr").is_some_and(|e| same(e, k)))).collect();
    if hidden.is_empty() || hidden.len() + sel.len() > crate::sheetq::MAX_SELECT {
        return None;
    }
    let names: Vec<String> = hidden.iter().map(|k| k.get("col").and_then(J::as_str).map(|c| format!("\"{c}\"")).unwrap_or_else(|| k.to_string())).collect();
    let mut all: Vec<J> = hidden.iter().map(|k| serde_json::json!({ "expr": k })).collect();
    all.extend(sel.iter().cloned());
    let mut out = j.clone();
    out["select"] = J::Array(all);
    Some((out, format!("{} was added to the answer, so that each result says what it belongs to", names.join(", "))))
}

/// The repaired query and the sentences that say what was changed (empty = nothing could be repaired safely).
pub fn repair(j: &J, t: &Table) -> (J, Vec<String>) {
    let mut out = j.clone();
    let mut reps = Vec::new();
    fix_cols(&mut out, t, &mut reps);
    fix_missing_expr(&mut out, t, &mut reps);
    fix_order_by(&mut out, t, &mut reps);
    (out, reps)
}
