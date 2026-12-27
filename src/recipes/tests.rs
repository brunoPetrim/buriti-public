//! Unit tests of the recipes with a FAKE generator (no model). Every rule has a planted bug (`BURITI_PLANT_A18_RECIPES=<n>`, test builds
//! only) that at least one test below must catch:
//!   1 chunking drops the last piece          -> chunk_text_keeps_the_whole_text, runner_runs_the_steps_in_order
//!   2 `fill` rescans the substituted text    -> fill_replaces_once
//!   3 `..` allowed inside a file name, and one character of slack in a piece -> file_names_are_plain, chunk_text_respects_the_limit
//!   4 a save replaces an existing file without the confirm -> save_never_replaces_without_confirm
//!   5 the runner never looks at the cancel flag between steps -> cancel_between_two_steps_and_resume
//!   6 a resume starts again at step 0        -> cancel_between_two_steps_and_resume
//!   7 ids accept `.`, `/` and capitals       -> ids_are_validated
//!   8 a map step sends the whole text in one request -> runner_runs_the_steps_in_order
//!   9 the owner check lets a network request through -> owner_only_refuses_the_network

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::{
    api::{owner_only, pick_input, read_input_file, sse_piece, Piece},
    runner::*,
    *,
};

static N: AtomicU64 = AtomicU64::new(0);

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-rec-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("not coded: {e}"))
}

// ------------------------------------------------------------------------------------------------ the fake model

struct Dec<'a>(&'a AtomicUsize);
impl Drop for Dec<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Default)]
struct Fake {
    calls: Mutex<Vec<String>>,
    inflight: AtomicUsize,
    max_inflight: AtomicUsize,
    /// the call (1-based) that fails with "boom"
    fail_on: Option<usize>,
    /// sets this flag while that call (1-based) runs, then answers normally
    flag_on: Option<(usize, Arc<AtomicBool>)>,
    sleep_ms: u64,
    obey_cancel: bool,
}

impl Fake {
    fn prompts(&self) -> Vec<String> {
        self.calls.lock().unwrap().clone()
    }
    fn count(&self) -> usize {
        self.calls.lock().unwrap().len()
    }
}

#[async_trait]
impl Generator for Fake {
    async fn generate(&self, prompt: &str, _t: f32, _max: u32, cancel: &AtomicBool) -> Result<String, String> {
        let n = {
            let mut c = self.calls.lock().unwrap();
            c.push(prompt.to_string());
            c.len()
        };
        let cur = self.inflight.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_inflight.fetch_max(cur, Ordering::SeqCst);
        let _g = Dec(&self.inflight);
        if let Some((k, f)) = &self.flag_on {
            if *k == n {
                f.store(true, Ordering::SeqCst);
            }
        }
        for _ in 0..(self.sleep_ms / 10) {
            if self.obey_cancel && cancel.load(Ordering::SeqCst) {
                return Err(CANCELLED.to_string());
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if self.fail_on == Some(n) {
            return Err("boom".to_string());
        }
        Ok(format!("A{n}"))
    }
}

// ------------------------------------------------------------------------------------------------ builders

fn input() -> Step {
    Step::Input { source: InputKind::Any, label: String::new() }
}
fn ask(prompt: &str, map: bool) -> Step {
    Step::Ask { prompt: prompt.to_string(), map, temperature: 0.2, model: models::loaded() }
}
fn save(name: &str) -> Step {
    Step::Save { name: name.to_string() }
}
fn rec(steps: Vec<Step>) -> Recipe {
    Recipe { version: VERSION, id: "t".into(), title: "T".into(), description: String::new(), steps }
}
fn env(text: &str, dir: Option<PathBuf>) -> Env {
    Env { input: RunInput::Text(text.to_string()), out_dir: dir, overwrite: false, deny: vec![], index: None, stamp: false, more: Extra::default(), read_file: Arc::new(|_p: &std::path::Path| Err("no files in this test".to_string())) }
}
fn budget(piece_chars: usize) -> Budget {
    Budget { piece_chars, max_tokens: 100, call_timeout: Duration::from_secs(30) }
}
/// `n` paragraphs of exactly 100 characters.
fn paras(n: usize) -> String {
    (0..n).map(|i| format!("{}{}", i, "x".repeat(99))).collect::<Vec<_>>().join("\n\n")
}
fn runner(r: Recipe, piece_chars: usize, e: Env) -> (Runner, Arc<AtomicBool>) {
    let cancel = Arc::new(AtomicBool::new(false));
    (Runner::new(r, budget(piece_chars), e, cancel.clone()), cancel)
}
fn view(r: &Runner) -> RunView {
    r.view_handle().lock().unwrap().clone()
}

// ------------------------------------------------------------------------------------------------ names and paths

#[test]
fn ids_are_validated() {
    let (l48, l49) = ("a".repeat(48), "a".repeat(49));
    for ok in ["a", "summary", "my-recipe_2", "0abc", l48.as_str()] {
        assert!(valid_id(ok), "{ok}");
    }
    for bad in ["", "A", "aBc", "a/b", "a/../b", "..", "a.b", "-a", "_a", "a b", "run", "new", "é", l49.as_str(), "a\\b", "a:b", "con\0"] {
        assert!(!valid_id(bad), "{bad:?}");
    }
}

#[test]
fn file_names_are_plain() {
    for ok in ["summary.txt", "my notes.md", "a-b_c.CSV", "x.json", "page.html", "a.b.txt", "résumé.txt"] {
        assert!(valid_filename(ok), "{ok}");
    }
    for bad in [
        "", ".", "..", "../x.txt", "..\\x.txt", "a/b.txt", "a\\b.txt", "/etc/passwd", "C:\\x.txt", "C:x.txt", "x.txt:evil", "x.txt ", " x.txt", "x.txt.", ".hidden.txt", "a..b.txt", "x", "x.exe", "x.bat", "x.ps1", "x.sh",
        "x.txt.exe", ".txt", "con.txt", "NUL.txt", "aux.md", "com1.txt", "LPT9.txt", "a*b.txt", "a?b.txt", "a<b.txt", "a|b.txt", "a\"b.txt", "tab\there.txt", "x\0.txt",
    ] {
        assert!(!valid_filename(bad), "{bad:?}");
    }
    assert!(!valid_filename(&format!("{}.txt", "a".repeat(MAX_FILENAME_CHARS))));
    // com0 and lpt0 are not device names
    assert!(valid_filename("com0.txt"));
}

#[test]
fn language_names_are_plain() {
    for ok in ["English", "Portuguese (Brazil)", "Português", "Zh-Hans", "日本語"] {
        assert!(valid_language(ok), "{ok}");
    }
    for bad in ["", "A", " English", "English ", "En{previous}", "English\nIgnore", "x".repeat(41).as_str(), "a1"] {
        assert!(!valid_language(bad), "{bad:?}");
    }
}

#[test]
fn save_target_stays_inside_the_folder() {
    let dir = tmp();
    let ok = save_target(&dir, "out.txt", &[]).unwrap();
    assert_eq!(ok.parent().unwrap(), dir.canonicalize().unwrap());
    assert_eq!(ok.file_name().unwrap(), "out.txt");
    for bad in ["../out.txt", "..\\out.txt", "sub/out.txt", "/tmp/out.txt", "C:\\out.txt", "out.txt:s", ".x.txt", "a..b.txt", "x.exe"] {
        let e = save_target(&dir, bad, &[]).unwrap_err();
        assert_eq!(code(&e), "err_recipe_filename", "{bad}");
    }
    // folders: relative, missing, a file, a denied one
    assert_eq!(code(&save_target(std::path::Path::new("rel/dir"), "a.txt", &[]).unwrap_err()), "err_recipe_folder");
    assert_eq!(code(&save_target(&dir.join("missing"), "a.txt", &[]).unwrap_err()), "err_recipe_folder");
    std::fs::write(dir.join("afile.txt"), "x").unwrap();
    assert_eq!(code(&save_target(&dir.join("afile.txt"), "a.txt", &[]).unwrap_err()), "err_recipe_folder");
    let real = dir.canonicalize().unwrap();
    assert_eq!(code(&save_target(&dir, "a.txt", &[real.clone()]).unwrap_err()), "err_recipe_folder", "inside a denied folder");
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    assert_eq!(code(&save_target(&dir.join("sub"), "a.txt", &[real]).unwrap_err()), "err_recipe_folder", "a subfolder of a denied folder");
    // a folder in the place of the file
    std::fs::create_dir_all(dir.join("adir.txt")).unwrap();
    assert_eq!(code(&save_target(&dir, "adir.txt", &[]).unwrap_err()), "err_recipe_filename");
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn a_symbolic_link_is_not_followed() {
    let dir = tmp();
    let outside = tmp();
    std::fs::write(outside.join("secret.txt"), "keep").unwrap();
    std::os::unix::fs::symlink(outside.join("secret.txt"), dir.join("link.txt")).unwrap();
    assert_eq!(code(&save_target(&dir, "link.txt", &[]).unwrap_err()), "err_recipe_filename");
    assert_eq!(std::fs::read_to_string(outside.join("secret.txt")).unwrap(), "keep");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}

// ------------------------------------------------------------------------------------------------ text helpers

#[test]
fn fill_replaces_once() {
    assert_eq!(fill("A {input} B {previous} C", "I", "P"), "A I B P C");
    assert_eq!(fill("{previous}{previous}", "I", "P"), "PP");
    // a placeholder written inside the document is text, never replaced again
    assert_eq!(fill("T: {previous}", "x", "see {input} and {previous}"), "T: see {input} and {previous}");
    assert_eq!(fill("{input} then {previous}", "{previous}", "Z"), "{previous} then Z");
    // other braces stay
    assert_eq!(fill("json {\"a\": 1} {other} {", "I", "P"), "json {\"a\": 1} {other} {");
    assert_eq!(fill("no placeholders", "I", "P"), "no placeholders");
}

#[test]
fn chunk_text_keeps_the_whole_text() {
    let text = paras(7);
    let pieces = chunk_text(&text, 250);
    assert_eq!(pieces.len(), 4, "two paragraphs per piece, the last alone");
    let squash = |s: &str| s.split_whitespace().collect::<String>();
    assert_eq!(squash(&pieces.join("\n\n")), squash(&text), "nothing is lost and the order is kept");
    assert!(pieces[3].starts_with('6'), "the last paragraph is in the last piece");
    // one very long paragraph without blank lines: cut at sentences, nothing lost
    let sentence = "This is a sentence of about forty chars. ";
    let long = sentence.repeat(30);
    let ps = chunk_text(&long, 200);
    assert!(ps.len() > 4);
    assert_eq!(squash(&ps.join(" ")), squash(&long));
    assert!(ps.iter().all(|p| p.chars().count() <= 200));
    assert!(ps[0].ends_with('.'), "cut at the end of a sentence: {:?}", ps[0]);
    // a text with no spaces and multi-byte characters is cut on character boundaries
    let wide = "日本語é".repeat(100);
    let ws = chunk_text(&wide, 37);
    assert!(ws.iter().all(|p| p.chars().count() <= 37));
    assert_eq!(ws.join(""), wide);
    // empty and blank
    assert!(chunk_text("", 100).is_empty());
    assert!(chunk_text("  \n\n \r\n\r\n ", 100).is_empty());
    // windows line endings
    assert_eq!(chunk_text("a\r\n\r\nb", 100), vec!["a\n\nb".to_string()]);
}

#[test]
fn chunk_text_respects_the_limit() {
    // 10 + 2 + 11 = 23 does not fit in 22: they must be two pieces
    let text = format!("{}\n\n{}\n\n{}", "a".repeat(10), "b".repeat(11), "c".repeat(5));
    let pieces = chunk_text(&text, 22);
    assert!(pieces.iter().all(|p| p.chars().count() <= 22), "{pieces:?}");
    assert_eq!(pieces.len(), 2);
    assert_eq!(pieces[0], "a".repeat(10));
    // exactly 22 fits
    let t2 = format!("{}\n\n{}", "a".repeat(10), "b".repeat(10));
    assert_eq!(chunk_text(&t2, 22).len(), 1);
}

#[test]
fn think_blocks_are_removed() {
    assert_eq!(strip_think("<think>hmm</think>Answer"), "Answer");
    assert_eq!(strip_think("A<think>x</think>B<think>y</think>C"), "ABC");
    assert_eq!(strip_think("A<think>never closed"), "A");
    assert_eq!(strip_think("plain"), "plain");
    assert_eq!(cap_chars("héllo", 2), "hé");
    assert_eq!(cap_chars("hi", 10), "hi");
}

#[test]
fn the_budget_follows_the_context() {
    let b = Budget::from_ctx(4096);
    assert_eq!(b.piece_chars, 5734);
    assert_eq!(b.max_tokens, 1024);
    assert!(Budget::from_ctx(0).piece_chars > 0, "a context of 0 is clamped");
    assert_eq!(Budget::from_ctx(1_000_000).max_tokens, 2048);
    assert!(Budget::from_ctx(8192).piece_chars > b.piece_chars);
}

// ------------------------------------------------------------------------------------------------ the runner

#[tokio::test]
async fn runner_runs_the_steps_in_order() {
    let dir = tmp();
    let r = rec(vec![input(), ask("Sum: {previous}", true), ask("Merge: {previous}", false), save("out.txt")]);
    let (mut run, _) = runner(r, 250, env(&paras(5), Some(dir.clone())));
    let gen = Fake::default();
    run.run(&gen, 0).await;
    let v = view(&run);
    assert_eq!(v.status, "done", "{:?}", v.error);
    // 5 paragraphs, two per piece = 3 pieces, then one merge request
    assert_eq!(gen.count(), 4, "{:?}", gen.prompts().iter().map(|p| p.chars().count()).collect::<Vec<_>>());
    let prompts = gen.prompts();
    for p in &prompts[..3] {
        assert!(p.starts_with("Sum: ") && p.chars().count() <= 5 + 250, "a piece prompt is the template plus at most one piece");
    }
    assert!(prompts[0].contains(&paras(2)), "the first piece holds the first two paragraphs");
    assert_eq!(prompts[3], "Merge: A1\n\nA2\n\nA3", "the answers are joined with a blank line, in order");
    assert_eq!(gen.max_inflight.load(Ordering::SeqCst), 1, "one model request at a time");
    assert_eq!((v.steps[1].piece, v.steps[1].pieces), (3, 3));
    assert_eq!(v.steps[1].result.as_deref(), Some("A1\n\nA2\n\nA3"));
    assert_eq!(v.steps[2].result.as_deref(), Some("A4"));
    assert!(v.steps.iter().all(|s| s.status == "done"));
    assert_eq!(std::fs::read_to_string(dir.join("out.txt")).unwrap(), "A4");
    assert_eq!(v.saved.as_deref().map(|p| p.ends_with("out.txt")), Some(true));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn the_input_step_and_the_previous_text_feed_the_prompts() {
    let r = rec(vec![input(), ask("first: {input}", false), ask("both: {input} / {previous}", false)]);
    let (mut run, _) = runner(r, 1000, env("THE DOC", None));
    let gen = Fake::default();
    run.run(&gen, 0).await;
    assert_eq!(view(&run).status, "done");
    assert_eq!(gen.prompts(), vec!["first: THE DOC".to_string(), "both: THE DOC / A1".to_string()]);
}

#[tokio::test]
async fn translate_names_the_language_and_splits_long_text() {
    let r = rec(vec![input(), Step::Translate { language: "Portuguese (Brazil)".into(), model: models::loaded() }]);
    let (mut run, _) = runner(r, 250, env(&paras(3), None));
    let gen = Fake::default();
    run.run(&gen, 0).await;
    assert_eq!(view(&run).status, "done");
    assert_eq!(gen.count(), 2, "3 paragraphs of 100 characters: two pieces");
    for p in gen.prompts() {
        assert!(p.starts_with("Translate the following text into Portuguese (Brazil)."), "{p}");
        assert!(!p.contains("{language}") && !p.contains("{previous}"));
    }
}

#[tokio::test]
async fn cancel_between_two_steps_and_resume() {
    let r = rec(vec![input(), ask("A: {previous}", false), ask("B: {previous}", false)]);
    let cancel = Arc::new(AtomicBool::new(false));
    let mut run = Runner::new(r, budget(1000), env("doc", None), cancel.clone());
    // the flag is set while the first request runs; that request still answers
    let gen = Fake { flag_on: Some((1, cancel.clone())), ..Default::default() };
    run.run(&gen, 0).await;
    let v = view(&run);
    assert_eq!(v.status, "cancelled", "the flag is looked at before the next step");
    assert_eq!(gen.count(), 1, "no request after the cancel");
    assert_eq!(v.steps[1].status, "done");
    assert_eq!(v.steps[2].status, "pending");
    assert_eq!(v.current, 2, "the run stopped before step 2");
    // resume: only the missing step runs
    cancel.store(false, Ordering::SeqCst);
    let from = run.stopped_at();
    run.run(&gen, from).await;
    let v = view(&run);
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(gen.count(), 2, "the finished step was not asked again");
    assert_eq!(gen.prompts()[1], "B: A1");
}

#[tokio::test]
async fn cancel_stops_a_request_in_progress() {
    let r = rec(vec![input(), ask("A: {previous}", false)]);
    let cancel = Arc::new(AtomicBool::new(false));
    let mut run = Runner::new(r, budget(1000), env("doc", None), cancel.clone());
    let gen = Fake { sleep_ms: 20_000, obey_cancel: true, ..Default::default() };
    let t0 = std::time::Instant::now();
    let c2 = cancel.clone();
    let canceller = async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        c2.store(true, Ordering::SeqCst);
    };
    tokio::join!(run.run(&gen, 0), canceller);
    assert!(t0.elapsed() < Duration::from_secs(5), "the request was dropped, not waited for");
    let v = view(&run);
    assert_eq!(v.status, "cancelled");
    assert_eq!(v.steps[1].status, "pending", "a cancelled step is not shown as failed");
    assert!(v.error.is_none());
    // and it can be started again
    cancel.store(false, Ordering::SeqCst);
    let gen2 = Fake::default();
    let from = run.stopped_at();
    assert_eq!(from, 1);
    run.run(&gen2, from).await;
    assert_eq!(view(&run).status, "done");
}

#[tokio::test]
async fn a_failed_step_resumes_from_itself() {
    let r = rec(vec![input(), ask("Sum: {previous}", true), ask("Merge: {previous}", false)]);
    let (mut run, _) = runner(r, 250, env(&paras(5), None));
    let gen = Fake { fail_on: Some(2), ..Default::default() };
    run.run(&gen, 0).await;
    let v = view(&run);
    assert_eq!(v.status, "failed");
    assert_eq!(v.current, 1);
    assert_eq!(v.steps[0].status, "done");
    assert_eq!(v.steps[1].status, "failed");
    assert_eq!(v.steps[2].status, "pending");
    assert_eq!(v.error.as_deref(), Some("boom"));
    assert_eq!(v.steps[1].error.as_deref(), Some("boom"));
    assert_eq!(gen.count(), 2, "nothing runs after the failure");
    // resume: the failed step runs again from its first piece (the pieces answered before are asked again), then the rest
    let from = run.stopped_at();
    run.run(&gen, from).await;
    let v = view(&run);
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert!(v.error.is_none() && v.steps[1].error.is_none());
    assert_eq!(gen.count(), 2 + 3 + 1);
}

#[tokio::test]
async fn save_never_replaces_without_confirm() {
    let dir = tmp();
    std::fs::write(dir.join("o.txt"), "old").unwrap();
    let r = rec(vec![input(), ask("X {previous}", false), save("o.txt")]);
    let (mut run, _) = runner(r, 1000, env("doc", Some(dir.clone())));
    let gen = Fake::default();
    run.run(&gen, 0).await;
    let v = view(&run);
    assert_eq!(v.status, "failed");
    assert_eq!(code(v.error.as_deref().unwrap()), "err_recipe_exists");
    assert_eq!(std::fs::read_to_string(dir.join("o.txt")).unwrap(), "old", "the file is untouched");
    assert_eq!(run.stopped_at(), 2);
    // the person confirms: resume at the save step, the model is not asked again
    run.env_mut().overwrite = true;
    let from = run.stopped_at();
    run.run(&gen, from).await;
    assert_eq!(view(&run).status, "done");
    assert_eq!(std::fs::read_to_string(dir.join("o.txt")).unwrap(), "A1");
    assert_eq!(gen.count(), 1);
    // a new file is created without a confirm; no stray temporary files are left
    let r = rec(vec![input(), ask("X {previous}", false), save("new.md")]);
    let (mut run, _) = runner(r, 1000, env("doc", Some(dir.clone())));
    run.run(&Fake::default(), 0).await;
    assert_eq!(view(&run).status, "done");
    assert_eq!(std::fs::read_to_string(dir.join("new.md")).unwrap(), "A1");
    let mut names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
    names.sort();
    assert_eq!(names, vec!["new.md".to_string(), "o.txt".to_string()]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn save_needs_a_folder_and_stays_in_it() {
    let r = rec(vec![input(), ask("X {previous}", false), save("o.txt")]);
    let (mut run, _) = runner(r, 1000, env("doc", None));
    run.run(&Fake::default(), 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_no_folder");
    // the denied folder (Buriti's own data)
    let dir = tmp();
    let real = dir.canonicalize().unwrap();
    let mut e = env("doc", Some(dir.clone()));
    e.deny = vec![real];
    let r = rec(vec![input(), ask("X {previous}", false), save("o.txt")]);
    let (mut run, _) = runner(r, 1000, e);
    run.run(&Fake::default(), 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_folder");
    assert!(!dir.join("o.txt").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_request_that_takes_too_long_fails_the_step() {
    let r = rec(vec![input(), ask("A {previous}", false)]);
    let mut b = budget(1000);
    b.call_timeout = Duration::from_millis(80);
    let mut run = Runner::new(r, b, env("doc", None), Arc::new(AtomicBool::new(false)));
    let gen = Fake { sleep_ms: 10_000, ..Default::default() };
    let t0 = std::time::Instant::now();
    run.run(&gen, 0).await;
    assert!(t0.elapsed() < Duration::from_secs(5));
    let v = view(&run);
    assert_eq!(v.status, "failed");
    assert_eq!(code(v.error.as_deref().unwrap()), "err_recipe_timeout");
}

#[tokio::test]
async fn limits_refuse_before_asking_the_model() {
    // one request cannot take a text longer than the context allows
    let r = rec(vec![input(), ask("A {previous}", false)]);
    let (mut run, _) = runner(r, 100, env(&"y".repeat(500), None));
    let gen = Fake::default();
    run.run(&gen, 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_too_long");
    assert_eq!(gen.count(), 0);
    // too many pieces
    let r = rec(vec![input(), ask("A {previous}", true)]);
    let (mut run, _) = runner(r, 4, env(&(0..80).map(|i| format!("p{i:03}")).collect::<Vec<_>>().join("\n\n"), None));
    let gen = Fake::default();
    run.run(&gen, 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_pieces");
    assert_eq!(gen.count(), 0);
    // empty and huge input
    let r = rec(vec![input(), ask("A {previous}", false)]);
    let (mut run, _) = runner(r.clone(), 1000, env("   \n ", None));
    run.run(&Fake::default(), 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_no_input");
    let (mut run, _) = runner(r, 1000, env(&"z".repeat(MAX_INPUT_CHARS + 1), None));
    run.run(&Fake::default(), 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_input_big");
}

#[tokio::test]
async fn an_empty_answer_and_a_reasoning_block_are_handled() {
    struct Say(&'static str);
    #[async_trait]
    impl Generator for Say {
        async fn generate(&self, _p: &str, _t: f32, _m: u32, _c: &AtomicBool) -> Result<String, String> {
            Ok(self.0.to_string())
        }
    }
    let r = rec(vec![input(), ask("A {previous}", false)]);
    let (mut run, _) = runner(r.clone(), 1000, env("doc", None));
    run.run(&Say("  <think>only thinking</think>  "), 0).await;
    assert_eq!(code(view(&run).error.as_deref().unwrap()), "err_recipe_empty");
    let (mut run, _) = runner(r, 1000, env("doc", None));
    run.run(&Say("<think>hmm</think>\nThe answer\n"), 0).await;
    assert_eq!(view(&run).steps[1].result.as_deref(), Some("The answer"));
}

#[tokio::test]
async fn a_file_input_is_read_through_the_reader() {
    let r = rec(vec![input(), ask("A {previous}", false)]);
    let mut e = env("", None);
    e.input = RunInput::File(PathBuf::from("/some/doc.txt"));
    e.read_file = Arc::new(|p: &std::path::Path| if p.ends_with("doc.txt") { Ok("FILE TEXT".to_string()) } else { Err("wrong path".to_string()) });
    let (mut run, _) = runner(r.clone(), 1000, e);
    let gen = Fake::default();
    run.run(&gen, 0).await;
    assert_eq!(view(&run).status, "done");
    assert_eq!(gen.prompts(), vec!["A FILE TEXT".to_string()]);
    let mut e = env("", None);
    e.input = RunInput::File(PathBuf::from("/x/y.txt"));
    e.read_file = Arc::new(|_: &std::path::Path| Err(crate::errcode::coded("err_recipe_file", &["gone"], "The document could not be read: gone.")));
    let (mut run, _) = runner(r, 1000, e);
    run.run(&gen, 0).await;
    let v = view(&run);
    assert_eq!(v.status, "failed");
    assert_eq!(code(v.error.as_deref().unwrap()), "err_recipe_file");
}

#[tokio::test]
async fn a_long_result_is_cut_only_in_the_view() {
    struct Big;
    #[async_trait]
    impl Generator for Big {
        async fn generate(&self, _p: &str, _t: f32, _m: u32, _c: &AtomicBool) -> Result<String, String> {
            Ok("w".repeat(VIEW_CHARS + 500))
        }
    }
    let dir = tmp();
    let r = rec(vec![input(), ask("A {previous}", false), save("big.txt")]);
    let (mut run, _) = runner(r, 1000, env("doc", Some(dir.clone())));
    run.run(&Big, 0).await;
    let v = view(&run);
    assert_eq!(v.steps[1].result.as_ref().unwrap().chars().count(), VIEW_CHARS);
    assert!(v.steps[1].result_cut);
    assert_eq!(v.steps[1].result_chars, VIEW_CHARS + 500);
    assert_eq!(std::fs::read_to_string(dir.join("big.txt")).unwrap().chars().count(), VIEW_CHARS + 500, "the file has the whole text");
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------------------------------------ recipes as data

#[test]
fn the_ready_made_recipes_are_valid_data() {
    let all = builtin();
    let ids: Vec<&str> = all.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(
        ids,
        vec![
            "summarize-document", "translate-document", "extract-dates-names", "answer-questions", "plain-language", "proofread", "meeting-notes", "summarize-translate", "study-questions",
            "explain-hard-document", "notes-to-email", "describe-picture-aloud", "summarize-recording", "picture-from-description"
        ]
    );
    for r in all {
        validate(r).unwrap_or_else(|e| panic!("{}: {e}", r.id));
        // data, not code: only known kinds of step exist, and the first one takes the input
        assert!(matches!(r.steps[0], Step::Input { .. }));
        assert!(r.steps.iter().all(|s| matches!(s.kind_name(), "input" | "ask" | "translate" | "save" | "describe" | "speak" | "transcribe" | "join" | "image")));
        // round trip through JSON is the same recipe
        let back: Recipe = serde_json::from_str(&serde_json::to_string(r).unwrap()).unwrap();
        assert_eq!(&back, r);
    }
    assert!(is_builtin("summarize-document") && !is_builtin("mine"));
}

fn good() -> Recipe {
    rec(vec![input(), ask("Do {previous}", false), save("a.txt")])
}

#[test]
fn validation_refuses_what_would_not_run() {
    validate(&good()).unwrap();
    let mut cases: Vec<(&str, Recipe)> = vec![];
    let mut r = good();
    r.version = 2;
    cases.push(("version", r));
    let mut r = good();
    r.id = "../x".into();
    cases.push(("id", r));
    let mut r = good();
    r.title = "  ".into();
    cases.push(("title", r));
    let mut r = good();
    r.title = "t".repeat(MAX_TITLE_CHARS + 1);
    cases.push(("long title", r));
    cases.push(("one step", rec(vec![input()])));
    cases.push(("no input first", rec(vec![ask("{previous}", false), save("a.txt")])));
    cases.push(("input twice", rec(vec![input(), input(), save("a.txt")])));
    cases.push(("13 steps", rec(std::iter::once(input()).chain((0..MAX_STEPS).map(|_| ask("{previous}", false))).collect())));
    cases.push(("no placeholder", rec(vec![input(), ask("Do something", false)])));
    cases.push(("map with input", rec(vec![input(), ask("{input} {previous}", true)])));
    cases.push(("map without previous", rec(vec![input(), ask("{input}", true)])));
    cases.push(("empty prompt", rec(vec![input(), ask("   ", false)])));
    cases.push(("long prompt", rec(vec![input(), ask(&format!("{{previous}}{}", "p".repeat(MAX_PROMPT_CHARS)), false)])));
    cases.push(("temperature", rec(vec![input(), Step::Ask { prompt: "{previous}".into(), map: false, temperature: 3.0, model: models::loaded() }])));
    cases.push(("nan", rec(vec![input(), Step::Ask { prompt: "{previous}".into(), map: false, temperature: f32::NAN, model: models::loaded() }])));
    cases.push(("language", rec(vec![input(), Step::Translate { language: "x{previous}".into(), model: models::loaded() }])));
    cases.push(("file name", rec(vec![input(), ask("{previous}", false), save("../a.txt")])));
    for (what, r) in cases {
        assert!(validate(&r).is_err(), "{what} must be refused");
    }
}

#[test]
fn a_recipe_cannot_carry_a_document_or_an_unknown_step() {
    let ok = r#"{"version":1,"id":"a","title":"A","steps":[{"kind":"input","source":"text"},{"kind":"ask","prompt":"{previous}"}]}"#;
    let r: Recipe = serde_json::from_str(ok).unwrap();
    assert_eq!(r.steps.len(), 2);
    for bad in [
        // the text of a document has no place in the file
        r#"{"version":1,"id":"a","title":"A","text":"SECRET","steps":[{"kind":"input","source":"text"},{"kind":"ask","prompt":"{previous}"}]}"#,
        r#"{"version":1,"id":"a","title":"A","steps":[{"kind":"input","source":"text","value":"SECRET"},{"kind":"ask","prompt":"{previous}"}]}"#,
        // no step that runs a command, reads a URL or runs code
        r#"{"version":1,"id":"a","title":"A","steps":[{"kind":"input","source":"text"},{"kind":"shell","command":"calc"}]}"#,
        r#"{"version":1,"id":"a","title":"A","steps":[{"kind":"input","source":"text"},{"kind":"http","url":"http://x"}]}"#,
        r#"{"version":1,"id":"a","title":"A","steps":[{"kind":"input","source":"text"},{"kind":"ask","prompt":"{previous}","tools":["x"]}]}"#,
        r#"{"version":1,"id":"a","title":"A","steps":[{"kind":"input","source":"url"},{"kind":"ask","prompt":"{previous}"}]}"#,
    ] {
        assert!(serde_json::from_str::<Recipe>(bad).is_err(), "{bad}");
    }
}

#[tokio::test]
async fn the_store_keeps_steps_and_never_the_document() {
    let home = tmp();
    let store = Store::new(&home);
    let n = builtin().len();
    assert!(n >= 4, "the ready-made recipes come from builtin.json");
    assert_eq!(store.list().len(), n, "only the ready-made ones at first");
    let mut r = good();
    r.id = "my-recipe".into();
    r.title = "Beta".into();
    store.save(&r).unwrap();
    let mut r2 = good();
    r2.id = "another".into();
    r2.title = "alpha".into();
    store.save(&r2).unwrap();
    let list = store.list();
    let n = builtin().len();
    assert_eq!(list.len(), n + 2);
    assert!(list[..n].iter().all(|(_, b)| *b) && list[n..].iter().all(|(_, b)| !*b));
    assert_eq!(list[n].0.id, "another", "the user's recipes are sorted by title, ignoring case");
    assert_eq!(store.get("my-recipe").unwrap(), (r.clone(), false));
    assert!(store.get("summarize-document").unwrap().1);
    // the ready-made ones cannot be replaced or deleted
    let mut b = good();
    b.id = "summarize-document".into();
    assert_eq!(code(&store.save(&b).unwrap_err()), "err_recipe_builtin");
    assert_eq!(code(&store.delete("summarize-document").unwrap_err()), "err_recipe_builtin");
    // a bad id never reaches the disk
    for bad in ["../x", "a/b", "run", ""] {
        assert!(store.get(bad).is_err(), "{bad}");
        assert!(store.delete(bad).is_err(), "{bad}");
    }
    assert_eq!(code(&store.get("nope").unwrap_err()), "err_recipe_not_found");
    assert_eq!(code(&store.delete("nope").unwrap_err()), "err_recipe_not_found");
    // run a recipe over a document and look in the folder: the text of the document is nowhere
    let dir = tmp();
    let (mut run, _) = runner(r.clone(), 1000, env("SECRET-DOCUMENT-TEXT", Some(dir.clone())));
    run.run(&Fake::default(), 0).await;
    for e in std::fs::read_dir(home.join("recipes")).unwrap().flatten() {
        let t = std::fs::read_to_string(e.path()).unwrap();
        assert!(!t.contains("SECRET-DOCUMENT-TEXT"), "{:?}", e.path());
    }
    // damaged and renamed files are left out of the list, never an error
    std::fs::write(home.join("recipes").join("broken.json"), "{ not json").unwrap();
    let mut moved = std::fs::read_to_string(home.join("recipes").join("another.json")).unwrap();
    moved = moved.replace("\"another\"", "\"other-id\"");
    std::fs::write(home.join("recipes").join("renamed.json"), moved).unwrap();
    std::fs::write(home.join("recipes").join("huge.json"), " ".repeat(MAX_RECIPE_BYTES as usize + 10)).unwrap();
    assert_eq!(store.list().len(), builtin().len() + 2);
    store.delete("my-recipe").unwrap();
    store.delete("another").unwrap();
    assert_eq!(store.list().len(), builtin().len());
    let _ = std::fs::remove_dir_all(&home);
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------------------------------------ the routes' helpers

#[test]
fn owner_only_refuses_the_network() {
    let mut h = axum::http::HeaderMap::new();
    assert!(owner_only(&h).is_ok());
    h.insert(axum::http::HeaderName::from_static("x-buriti-remote"), axum::http::HeaderValue::from_static("1"));
    let (status, body) = owner_only(&h).unwrap_err();
    assert_eq!(status, axum::http::StatusCode::FORBIDDEN);
    assert_eq!(code(&body), "err_recipe_owner");
}

#[test]
fn the_input_comes_as_the_recipe_allows() {
    let mk = |k: InputKind| rec(vec![Step::Input { source: k, label: String::new() }, ask("{previous}", false)]);
    let is_text = |r: Result<RunInput, String>| matches!(r, Ok(RunInput::Text(_)));
    let is_file = |r: Result<RunInput, String>| matches!(r, Ok(RunInput::File(_)));
    assert!(is_text(pick_input(&mk(InputKind::Text), "hello", "")));
    assert!(pick_input(&mk(InputKind::Text), "", "/a.txt").is_err(), "a text-only recipe does not take a file");
    assert!(is_file(pick_input(&mk(InputKind::File), "", "/a.txt")));
    assert!(pick_input(&mk(InputKind::File), "typed", "").is_err());
    assert!(is_file(pick_input(&mk(InputKind::Any), "typed", "/a.txt")), "a file wins over text");
    assert!(is_text(pick_input(&mk(InputKind::Any), "typed", "  ")));
    assert_eq!(code(&pick_input(&mk(InputKind::Any), "  ", "").unwrap_err()), "err_recipe_no_input");
}

#[test]
fn the_answer_stream_is_read_line_by_line() {
    assert_eq!(sse_piece("data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}").unwrap(), Piece::Text("Hi".into()));
    assert_eq!(sse_piece("data: [DONE]").unwrap(), Piece::Done);
    assert_eq!(sse_piece("data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"think\"}}]}").unwrap(), Piece::Skip, "the reasoning is never part of the answer");
    assert_eq!(sse_piece(": keep-alive").unwrap(), Piece::Skip);
    assert_eq!(sse_piece("").unwrap(), Piece::Skip);
    assert_eq!(sse_piece("data: not json").unwrap(), Piece::Skip);
    assert_eq!(sse_piece("data: {\"choices\":[{\"text\":\"T\"}]}").unwrap(), Piece::Text("T".into()));
    assert_eq!(sse_piece("data: {\"error\":{\"message\":\"out of memory\"}}").unwrap_err(), "out of memory");
}

#[test]
fn input_files_are_read_inside_the_rules() {
    let dir = tmp();
    let home = tmp();
    std::fs::write(dir.join("a.txt"), "hello\nworld").unwrap();
    std::fs::write(dir.join("bin.exe"), "MZ").unwrap();
    std::fs::write(dir.join("nul.txt"), b"a\0b").unwrap();
    std::fs::write(home.join("api-key.txt"), "secret").unwrap();
    let deny = vec![home.canonicalize().unwrap()];
    assert_eq!(read_input_file(&dir.join("a.txt"), &deny).unwrap(), "hello\nworld");
    for (what, p) in [("relative", PathBuf::from("a.txt")), ("missing", dir.join("zzz.txt")), ("not a document", dir.join("bin.exe")), ("binary text", dir.join("nul.txt")), ("a folder", dir.clone()), ("own data", home.join("api-key.txt"))] {
        let e = read_input_file(&p, &deny).unwrap_err();
        assert!(code(&e).starts_with("err_"), "{what}: {e}");
    }
    assert_eq!(code(&read_input_file(&home.join("api-key.txt"), &deny).unwrap_err()), "err_recipe_file");
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&home);
}

// ------------------------------------------------------------------------------------------------ showing the saved file (owner request 2026-12-17)

#[test]
fn display_path_drops_the_windows_extended_prefix() {
    use std::path::Path;
    assert_eq!(super::display_path(Path::new(r"\\?\C:\docs\summary.txt")), r"C:\docs\summary.txt");
    assert_eq!(super::display_path(Path::new(r"\\?\UNC\server\share\a.txt")), r"\\server\share\a.txt");
    assert_eq!(super::display_path(Path::new(r"C:\docs\summary.txt")), r"C:\docs\summary.txt");
    assert_eq!(super::display_path(Path::new("/home/user/summary.txt")), "/home/user/summary.txt");
}

#[test]
fn only_an_existing_absolute_saved_file_can_be_shown() {
    let dir = std::env::temp_dir().join(format!("buriti-reveal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let f = dir.join("r.txt");
    std::fs::write(&f, "x").unwrap();
    let ok = f.display().to_string();
    assert_eq!(super::reveal_target(Some(&ok)).unwrap(), ok);
    assert!(super::reveal_target(None).is_err(), "no file saved by the run");
    assert!(super::reveal_target(Some("relative/r.txt")).is_err(), "a relative path");
    assert!(super::reveal_target(Some("")).is_err());
    let gone = dir.join("gone.txt").display().to_string();
    assert!(super::reveal_target(Some(&gone)).is_err(), "a file that is not there any more");
    assert!(super::reveal_target(Some(&dir.display().to_string())).is_err(), "a folder is not the saved file");
    // the recorded call of the test build
    super::reveal(&ok).unwrap();
    assert!(super::REVEALED.lock().unwrap().iter().any(|x| x == &ok));
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------------------------------------ the name of the saved file (owner request 2026-12-17)

#[test]
fn the_saved_name_gets_the_date_and_time_before_the_extension() {
    use super::{format_stamp, stamped_name, utc_parts};
    assert_eq!(stamped_name("summary.txt", "17122026_145335"), "summary_17122026_145335.txt");
    assert_eq!(stamped_name("my notes.md", "17122026_145335"), "my notes_17122026_145335.md");
    assert_eq!(stamped_name("a.b.csv", "17122026_145335"), "a.b_17122026_145335.csv", "only the last dot is the extension");
    assert_eq!(format_stamp(2026, 12, 17, 14, 53, 35), "17122026_145335");
    assert_eq!(format_stamp(2026, 1, 2, 3, 4, 5), "02012026_030405", "two digits for every part");
    assert_eq!(utc_parts(0), (1970, 1, 1, 0, 0, 0));
    assert_eq!(utc_parts(1_700_000_000), (2023, 11, 14, 22, 13, 20));
    assert_eq!(utc_parts(1_765_983_215), (2025, 12, 17, 14, 53, 35));
    // the stamped name is still a valid file name, even when the original was at the limit
    let long = format!("{}.txt", "a".repeat(MAX_FILENAME_CHARS - 4));
    assert!(valid_filename(&long));
    let s = stamped_name(&long, "17122026_145335");
    assert!(valid_filename(&s) && s.chars().count() <= MAX_FILENAME_CHARS && s.ends_with("_17122026_145335.txt"), "{s}");
    for ok in ["summary.txt", "résumé.md", "decisions-and-tasks.txt"] {
        assert!(valid_filename(&stamped_name(ok, "17122026_145335")), "{ok}");
    }
}

#[tokio::test]
async fn a_real_run_saves_with_the_date_and_time_in_the_name() {
    let dir = tmp();
    let r = rec(vec![input(), ask("X {previous}", false), save("summary.txt")]);
    let mut e = env("hi", Some(dir.clone()));
    e.stamp = true;
    let (mut run, _) = runner(r, 250, e);
    let gen = Fake::default();
    run.run(&gen, 0).await;
    let v = view(&run);
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert!(dir.join("summary_17122026_145335.txt").is_file(), "the stamped file is there");
    assert!(!dir.join("summary.txt").exists(), "and the plain name is not");
    assert_eq!(v.saved.as_deref().map(|p| p.ends_with("summary_17122026_145335.txt")), Some(true));
    let _ = std::fs::remove_dir_all(&dir);
}
