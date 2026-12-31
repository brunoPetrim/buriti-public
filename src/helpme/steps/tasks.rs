//! Step "small tasks with files" (A70, ROADMAP 141): the fixed tasks of `crate::agent::trial` once each on one of the tested models. The tasks and the
//! judge are the ones that fill the card of a model, so a report from another computer can be read next to it. One round is not a verdict: a wrong
//! answer is a FINDING about the model, never a failure of the program.

use std::{
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

use super::{clip, is_stop, model::ModelRef, model::Outcome, run_settings, speed::MAX_MB, Ctx, ENGINE_TIMEOUT};
use crate::{
    agent::{
        model::EngineModel,
        trial::{self, Row},
        Model,
    },
    config::Settings,
    helpme::{
        job::Job,
        report::{now_unix, utc_iso, Status},
    },
};

const TITLE: &str = "Small tasks with files (agent)";
/// One task, and the whole step.
const TASK: Duration = Duration::from_secs(4 * 60);
const STEP: Duration = Duration::from_secs(15 * 60);
/// What the page says before the person starts it.
pub const EST_MINUTES: u32 = 10;

/// The largest of the tested models that is still small: the smallest ones fail tasks like these whatever the computer.
/// Never a model that the catalog marks as made for one job (translation, embeddings, ranking, a decision): on a real Mac the step took a
/// translation model because it was the largest file, and it got 2 of 7 (report of 2026-12-29). And never a model the own engine said has no tool
/// calling (`Outcome::no_tools`, what the model step shows as "tool round trip: not applicable"): a real Apple M5 took StarCoder2 3B, a completion
/// model that follows no instruction (report of 2026-12-30).
fn pick(done: &[(ModelRef, Outcome)]) -> Option<&ModelRef> {
    pick_by(done, |name| crate::catalog::CATALOG.iter().any(|c| c.file == name && (c.translation || c.embedding || c.rerank || c.decision)))
}

fn pick_by(done: &[(ModelRef, Outcome)], one_job: impl Fn(&str) -> bool) -> Option<&ModelRef> {
    done.iter().filter(|(m, o)| o.loaded && m.size / 1_048_576 <= MAX_MB && (super::memory::plant(11) || !one_job(&m.name)) && (super::memory::plant(13) || !o.no_tools)).max_by_key(|(m, _)| m.size).map(|(m, _)| m)
}

/// The line of the report for one task.
fn told(r: &Row) -> (Status, String) {
    let end = format!("{} s, {} steps", r.secs, r.steps);
    let what = || r.files.iter().map(|(n, c)| format!("{n}: {c}")).chain([r.answer.clone()]).filter(|s| !s.is_empty()).map(|s| clip(&s, 140)).collect::<Vec<_>>().join(" | ");
    match r.grade {
        "right" => (Status::Pass, format!("right ({end})")),
        "wrong" => (Status::Finding, format!("{} ({end}). It left: {}", r.mistake, what())),
        _ => (Status::Skipped, format!("not finished, not counted: {} ({end})", clip(&r.why, 200))),
    }
}

pub async fn run(ctx: &Ctx, done: &[(ModelRef, Outcome)], saved: &Settings) {
    let j = &ctx.job;
    j.step("tasks", TITLE);
    j.touch("tasks");
    let Some(m) = pick(done) else {
        j.item("tasks", Status::Skipped, "small tasks", &format!("no GGUF model of up to {MAX_MB} MB that can call tools in the own engine was tested in this battery (a completion model, or one made for a single job, is never taken)"), None);
        return;
    };
    let g = Some(m.name.as_str());
    let mut s = run_settings(saved, "native", "cpu", &m.setting_model, &m.setting_path);
    s.ctx_size = trial::CTX;
    if let Err(e) = ctx.start_model(s, ENGINE_TIMEOUT).await {
        if !is_stop(&e) {
            j.item("tasks", Status::Fail, "load", &clip(&e, 240), g);
        }
        return;
    }
    j.line("tasks", &format!("The agent gets {} small tasks with known answers (task set {}, context {}), once each, in a folder made for them. Once is not a verdict on a model.", trial::TASKS.len(), trial::SET, trial::CTX));
    let model: Arc<dyn Model> = Arc::new(EngineModel { st: ctx.st.clone() });
    play(j, model, &ctx.tmp.join("tasks"), g).await;
    ctx.stop_engine().await;
}

async fn play(j: &Arc<Job>, model: Arc<dyn Model>, dir: &Path, g: Option<&str>) {
    let (t0, job) = (Instant::now(), j.clone());
    let stop = move || job.stopped() || t0.elapsed() > STEP;
    let mut rows: Vec<Row> = Vec::new();
    let mut on = |r: Row| {
        let (status, text) = told(&r);
        j.item("tasks", status, r.task, &text, g);
        j.step("tasks", &format!("{TITLE}: {} of {}", rows.len() + 1, trial::TASKS.len()));
        rows.push(r);
    };
    let res = trial::run_all(model, dir, &trial::all(), 1, TASK, &stop, &mut on).await;
    if let Err(e) = res {
        j.item("tasks", Status::Fail, "small tasks", &clip(&crate::errcode::english(&e), 240), g);
    } else if rows.len() < trial::TASKS.len() && !j.stopped() {
        j.line("tasks", &format!("The time limit of {} minutes ended the step after {} tasks.", STEP.as_secs() / 60, rows.len()));
    }
    if !rows.is_empty() {
        j.line("tasks", &format!("Numbers ([right, counted] for each kind): {}", trial::summary(&rows, 1, &utc_iso(now_unix())[..10])));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{agent::{ModelInfo, Reply}, engine::ChatMsg, grammar::Grammar, helpme::job::Options, tools::ToolSupport};

    /// Never uses a tool.
    struct Talker;
    #[async_trait::async_trait]
    impl Model for Talker {
        async fn info(&self) -> Result<ModelInfo, String> {
            Ok(ModelInfo { name: "talker".into(), support: ToolSupport::No("no tools".into()), constrain: false, ctx: 8_192 })
        }
        async fn count(&self, _m: &[ChatMsg]) -> usize {
            100
        }
        async fn chat(&self, _m: Vec<ChatMsg>, _g: Option<Arc<Grammar>>, _max: u32) -> Result<Reply, String> {
            Ok(Reply { text: r#"{"action":"answer","text":"I saved it."}"#.into(), tokens: 5, cut: false })
        }
    }

    #[test]
    fn a70_the_largest_small_model_does_the_tasks() {
        let m = |name: &str, mb: u64, loaded: bool| {
            let r = ModelRef { id: name.into(), name: name.into(), path: Default::default(), size: mb << 20, setting_model: name.into(), setting_path: String::new(), sha: None };
            (r, Outcome { loaded, ..Default::default() })
        };
        let done = [m("a", 400, true), m("b", 1900, true), m("c", 2500, false), m("d", MAX_MB + 1, true)];
        assert_eq!(pick(&done).map(|m| m.name.as_str()), Some("b"));
        assert!(pick(&done[2..]).is_none());
        // fails with `BURITI_PLANT_A68_CHECKS=11`: the largest file is a translation model, the next one does the tasks
        assert_eq!(pick_by(&done, |n| n == "b").map(|m| m.name.as_str()), Some("a"));
        assert!(pick_by(&done, |_| true).is_none());
        let hy = crate::catalog::CATALOG.iter().find(|c| c.translation).expect("the catalog has a translation model");
        let real = [m(hy.file, 1100, true), m("some-chat-model.gguf", 700, true)];
        assert_eq!(pick(&real).map(|m| m.name.as_str()), Some("some-chat-model.gguf"));
    }

    /// Fails with `BURITI_PLANT_A68_CHECKS=13`. The largest file is a completion model (StarCoder2 3B on a real Apple M5, report of 2026-12-30).
    #[test]
    fn a73_a_model_without_tool_calling_never_does_the_tasks() {
        let m = |name: &str, mb: u64, no_tools: bool| {
            let r = ModelRef { id: name.into(), name: name.into(), path: Default::default(), size: mb << 20, setting_model: name.into(), setting_path: String::new(), sha: None };
            (r, Outcome { loaded: true, no_tools, ..Default::default() })
        };
        let done = [m("qwen2.5-0.5b-instruct-q4_k_m.gguf", 470, false), m("starcoder2-3b-Q4_K_M.gguf", 1763, true), m("qwen2.5-1.5b-instruct-q4_k_m.gguf", 1066, false)];
        assert_eq!(pick(&done).map(|m| m.name.as_str()), Some("qwen2.5-1.5b-instruct-q4_k_m.gguf"), "the largest that can call tools, not the largest file");
        // only completion models: nobody does the tasks (the step says so and is skipped)
        assert!(pick(&done[1..2]).is_none());
        // the catalog does not mark a completion model as made for one job: only what the engine said keeps it out
        assert!(!crate::catalog::CATALOG.iter().any(|c| c.file == "starcoder2-3b-Q4_K_M.gguf" && (c.translation || c.embedding || c.rerank || c.decision)));
    }

    #[tokio::test]
    async fn a70_the_report_has_one_line_for_each_task_and_the_numbers() {
        let j = Job::new(Options::default());
        let dir = std::env::temp_dir().join(format!("buriti-a70-hm-{}", std::process::id()));
        play(&j, Arc::new(Talker), &dir, Some("talker")).await;
        let _ = std::fs::remove_dir_all(&dir);
        let i = j.inner.lock().unwrap();
        let s = i.report.sections.iter().find(|s| s.id == "tasks").unwrap();
        assert_eq!(s.items.len(), trial::TASKS.len(), "{s:?}");
        assert!(s.items.iter().all(|i| i.status == Status::Finding), "a wrong answer is about the model, not a failure: {s:?}");
        assert!(s.items[0].detail.starts_with("no_file") && s.items[0].detail.contains("I saved it."), "{s:?}");
        assert!(s.lines.last().unwrap().contains("\"files\":[0,2]"), "{s:?}");
    }
}
