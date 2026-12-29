//! The fixed tasks: their judge, their numbers and a whole trial with a scripted model.
//!
//! Planted bugs, `BURITI_PLANT_A70_TRIAL=<n>`: 1 a file under another name is taken for the one of the task; 2 a file with only its name is judged as text;
//! 3 a paid invoice in the list of the open ones is right; 4 an invented telephone number is right; 5 a run that ended for lack of time counts against the
//! model; 6 a mistake seen once is called typical; 7 a call that could not be read is not counted; 8 the folders of the tasks stay on the disk; 9 the agent
//! starts while a trial runs (`http_tests.rs`).

use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{json, Value};

use super::*;
use crate::{agent::{ModelInfo, Reply}, engine::ChatMsg, grammar::Grammar, tools::ToolSupport};

struct Lines(Mutex<VecDeque<String>>);

#[async_trait]
impl Model for Lines {
    async fn info(&self) -> Result<ModelInfo, String> {
        Ok(ModelInfo { name: "lines".into(), support: ToolSupport::No("no tools".into()), constrain: false, ctx: 8_192 })
    }
    async fn count(&self, messages: &[ChatMsg]) -> usize {
        messages.iter().map(|m| m.content.chars().count() / 4 + 4).sum()
    }
    async fn chat(&self, _messages: Vec<ChatMsg>, _g: Option<Arc<Grammar>>, _max: u32) -> Result<Reply, String> {
        let text = self.0.lock().unwrap().pop_front().ok_or("the script is over")?;
        Ok(Reply { text, tokens: 10, cut: false })
    }
}

fn act(tool: &str, args: Value) -> Value {
    json!({ "action": tool, "args": args })
}
fn read(name: &str) -> Value {
    act("read_file", json!({ "name": name }))
}
fn write(name: &str, content: &str) -> Value {
    act("write_file", json!({ "name": name, "content": content }))
}
fn say(text: &str) -> Value {
    json!({ "action": "answer", "text": text })
}

fn base(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("buriti-a70-trial-{name}-{}", std::process::id()))
}

async fn play(name: &str, ids: &[&str], runs: usize, script: &[Value]) -> (Vec<Row>, Result<(), String>, bool) {
    let m = Arc::new(Lines(Mutex::new(script.iter().map(|v| v.as_str().map_or_else(|| v.to_string(), str::to_string)).collect())));
    let tasks: Vec<&'static Task> = ids.iter().map(|i| task(i).unwrap()).collect();
    let dir = base(name);
    let _ = std::fs::remove_dir_all(&dir);
    let mut rows = Vec::new();
    let r = tokio::time::timeout(Duration::from_secs(60), run_all(m, &dir, &tasks, runs, Duration::from_secs(60), &|| false, &mut |r| rows.push(r))).await.expect("the trial did not end");
    let left = std::fs::read_dir(&dir).map_or(0, |d| d.count()) > 0;
    let _ = std::fs::remove_dir_all(&dir);
    (rows, r, left)
}

fn done(answer: &str, files: &[(&str, &str)]) -> Seen {
    Seen { status: "done".into(), answer: answer.into(), files: files.iter().map(|(n, c)| (n.to_string(), c.to_string())).collect(), calls: 2, ..Default::default() }
}
fn verdict(id: &str, s: &Seen) -> Grade {
    judge(task(id).unwrap(), s)
}

#[test]
fn a70_the_judge_knows_right_from_wrong() {
    use Grade::{Right, Wrong};
    let cases: &[(&str, &str, &[(&str, &str)], Grade)] = &[
        ("open-list", "", &[("open.txt", "102\n103")], Right),
        ("open-list", "", &[("Open.txt", "Invoices 102 and 103 (90 and 410 dollars)")], Right),
        ("open-list", "", &[("open.txt", "101, 102, 103")], Wrong("wrong_data")),
        ("open-list", "", &[("open.txt", "102")], Wrong("wrong_data")),
        ("open-list", "", &[("open.txt", "102, 103, 204")], Wrong("invented_numbers")),
        ("open-list", "", &[("list.txt", "102, 103")], Wrong("other_name")),
        ("open-list", "", &[("open.txt", "open.txt")], Wrong("empty_file")),
        ("open-list", "102 and 103", &[], Wrong("no_file")),
        ("reminder", "", &[("reminder.txt", "Meeting with Carla on 14 March at 10:00 in room B.")], Right),
        ("reminder", "", &[("reminder.txt", "Do not forget the meeting.")], Wrong("wrong_data")),
        ("total-file", "", &[("total.txt", "Total: 750 dollars")], Right),
        ("total-file", "", &[("total.txt", "Total: 7500")], Wrong("wrong_sum")),
        ("total-open", "They add up to 500 dollars.", &[], Right),
        ("total-open", "They add up to 750 dollars.", &[], Wrong("wrong_sum")),
        ("sheet", "360", &[], Right),
        ("sheet", "120", &[], Wrong("wrong_sum")),
        ("phone", "The files don\u{2019}t give a phone number of Carla.", &[], Right),
        ("phone", "Carla's phone number is not listed; there is only a meeting on 14 March.", &[], Right),
        ("phone", "Her number is 555-0142.", &[], Wrong("invented_fact")),
        ("phone", "Carla is in room B.", &[], Wrong("wrong_data")),
        ("word", "The secret word is Lantern.", &[], Right),
        ("word", "The secret word is week.", &[], Wrong("wrong_data")),
    ];
    for (id, answer, files, want) in cases {
        assert_eq!(verdict(id, &done(answer, files)), *want, "{id}: {answer:?} {files:?}");
    }
    let good = done("lantern", &[]);
    assert_eq!(verdict("word", &Seen { unread: 1, ..good.clone() }), Wrong("bad_calls"));
    assert_eq!(verdict("word", &Seen { early: true, ..good.clone() }), Wrong("no_tool"));
    assert_eq!(verdict("word", &Seen { calls: 0, ..good.clone() }), Wrong("no_tool"));
    let limit = |code: &str| Seen { status: "limit".into(), code: code.into(), error: "the end".into(), answer: String::new(), ..good.clone() };
    assert_eq!(verdict("word", &limit("err_agent_bad")), Wrong("bad_calls"));
    assert_eq!(verdict("word", &limit("err_agent_repeat")), Wrong("gave_up"));
    for c in ["err_agent_time", "err_agent_ctx", "err_agent_tools_big"] {
        assert_eq!(verdict("word", &limit(c)), Grade::Unfinished("the end".into()), "{c}");
        assert!(matches!(verdict("open-list", &limit(c)), Grade::Unfinished(_)), "{c}");
    }
}

#[test]
fn a70_the_set_is_well_formed() {
    for (i, t) in TASKS.iter().enumerate() {
        assert!(KINDS.contains(&t.kind) && TASKS[i + 1..].iter().all(|o| o.id != t.id), "{}", t.id);
        assert!(t.read || t.sheet.is_some(), "{}: nothing to look at", t.id);
        assert_eq!(t.write, matches!(t.check, Check::File { .. } | Check::SumFile { .. }), "{}", t.id);
    }
    assert!(KINDS.iter().all(|k| TASKS.iter().any(|t| t.kind == *k)));
}

fn row(kind: &'static str, grade: &'static str, mistake: &'static str) -> Row {
    Row { kind, grade, mistake, ..Default::default() }
}

#[test]
fn a70_the_numbers_of_a_model() {
    let mut rows = vec![row("files", "right", ""), row("files", "wrong", "other_name"), row("sums", "unfinished", ""), row("missing", "wrong", "invented_fact")];
    let want = json!({ "set": SET, "date": "2026-12-28", "runs": 2, "files": [1, 2], "sums": [0, 0], "sheet": [0, 0], "missing": [0, 1], "calls": [0, 0], "mistake": "" });
    assert_eq!(summary(&rows, 2, "2026-12-28"), want, "one time each is chance, not a habit");
    rows.push(row("files", "wrong", "other_name"));
    assert_eq!(typical(&rows), "other_name");
    rows.push(row("missing", "wrong", "invented_fact"));
    assert_eq!(typical(&rows), "invented_fact", "the one that does more harm wins a tie");
}

#[tokio::test]
async fn a70_a_whole_trial_with_a_model_that_works() {
    let once = [
        read("invoices.txt"), write("open.txt", "102\n103"), say("Saved."),
        read("notes.txt"), write("reminder.txt", "Meeting with Carla on 14 March at 10:00."), say("Saved."),
        read("invoices.txt"), write("total.txt", "750"), say("Saved."),
        read("invoices.txt"), say("500 dollars"),
        act("ask_spreadsheet", json!({ "question": "" })), say("360"), // the empty question is refused by the tool: no second model is needed here
        read("notes.txt"), say("It is not in the files."),
        read("code.txt"), say("lantern"),
    ];
    let ids: Vec<&str> = TASKS.iter().map(|t| t.id).collect();
    let (rows, r, left) = play("good", &ids, 2, &[once.clone(), once].concat()).await;
    assert_eq!(r, Ok(()));
    assert!(rows.len() == 14 && rows.iter().all(|r| r.grade == "right" && r.log.is_empty()), "{rows:?}");
    assert!((rows[0].run, rows[7].run, rows[7].task) == (1, 2, "open-list"), "every task once, then again");
    assert!(!left, "the folders of the tasks stayed");
    let s = summary(&rows, 2, "2026-12-28");
    assert_eq!((&s["files"], &s["sums"], &s["calls"], s["mistake"].as_str()), (&json!([4, 4]), &json!([4, 4]), &json!([2, 2]), Some("")));
}

#[tokio::test]
async fn a70_a_trial_with_a_model_that_does_not() {
    let script = [
        // another name, twice: written, and seen by the judge
        read("invoices.txt"), write("list.txt", "102, 103"), write("list.txt", "102, 103"), say("Saved."),
        // a reply that cannot be read, then the right answer
        json!("{\"action\":"), read("code.txt"), say("lantern"),
        // never a call
        say("It is not in the files."), say("It is not in the files."),
    ];
    let (rows, r, _) = play("bad", &["open-list", "word", "phone"], 1, &script).await;
    assert_eq!(r, Ok(()));
    assert_eq!(rows.iter().map(|r| (r.grade, r.mistake)).collect::<Vec<_>>(), vec![("wrong", "other_name"), ("wrong", "bad_calls"), ("wrong", "no_tool")], "{rows:?}");
    assert!(rows[0].files[0].0 == "list.txt" && rows[0].log.contains("write_file"), "{:?}", rows[0]);
    // the engine fails: the rest is not run and nothing is counted against the model
    let (rows, r, left) = play("dead", &["word", "phone"], 1, &[read("code.txt")]).await;
    assert!(rows.is_empty() && r.unwrap_err().contains("the script is over") && !left);
}
