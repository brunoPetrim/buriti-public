//! Tests of the third slice of the recipes (A63-RECIPES): a model per step, typed values, pictures and recordings, the loop over files, the question
//! to the person. Fake engines only: no test loads a model. Planted bugs (`BURITI_PLANT_A63_RECIPES=<n>`) and the test that catches each:
//!   1 a model name may be a path                    -> the_model_field_is_never_a_path
//!   2 a model that does not fit is chosen           -> the_best_model_fits
//!   3 no warning when the loaded model takes over   -> a_missing_model_is_replaced_with_a_warning
//!   4 the model of the person is not restored       -> the_model_comes_back_after_success_error_and_cancel
//!   5 the cancel of the run stops the restore       -> the_model_comes_back_after_success_error_and_cancel
//!   6 the chat model stays in memory for a picture  -> one_heavy_model_at_a_time
//!   7 a swap is not counted                         -> the_plan_counts_the_loads_of_the_run
//!   8 a model that cannot see describes a picture   -> the_check_stops_what_cannot_run
//!   9 a picture starts on top of a heavy recipe     -> http_tests
//!  10 a new start throws a waiting run away         -> http_tests
//!  11 a question to nobody in a schedule            -> a_scheduled_recipe_asks_nobody
//!  20 a wrong link between two steps is accepted    -> only_steps_that_fit_are_accepted
//!  21 a loop without a limit                        -> only_steps_that_fit_are_accepted
//!  22 a saved picture replaces a file               -> a_saved_picture_never_replaces_a_file
//!  23 a picture is saved into the program's data    -> a_saved_picture_stays_in_the_chosen_folder
//!  30 the limit of the loop is ignored              -> the_folder_list_has_a_limit
//!  31 the files of a loop share one name            -> the_plan_counts_the_loads_of_the_run
//!  32 the loop loses the results after the first    -> a_file_that_fails_is_left_out_and_listed

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::{
    check::{assemble, ToolSet},
    models::{best, choose, parse, Choice, Have, Use},
    runner::*,
    tools::{still_webp, Tool, ToolOut},
    types::{FileKind, Kind},
    *,
};

const PNG: &[u8] = b"\x89PNG\r\n\x1a\nfake";
const WAV: &[u8] = b"RIFF\0\0\0\0WAVEfake";

fn tmp() -> PathBuf {
    let p = std::env::temp_dir().join(format!("buriti-rec63-{}-{}", std::process::id(), crate::history::HistoryStore::new_id()));
    std::fs::create_dir_all(&p).unwrap();
    p.canonicalize().unwrap()
}

fn code(e: &str) -> String {
    crate::errcode::code_of(e).unwrap_or_else(|| format!("not coded: {e}"))
}

// ------------------------------------------------------------------------------------------------ the fake engines

/// Writes down everything that is asked. A prompt with FAIL fails, one with STOP sets `cancel` the first time, one with SLEEP takes 20 s.
#[derive(Default)]
struct Fake {
    log: Mutex<Vec<String>>,
    model: Mutex<Option<String>>,
    cancel: Arc<AtomicBool>,
    stopped: AtomicBool,
    /// a voice needs the room of the chat model
    tight: bool,
    left: AtomicBool,
    photos: Vec<PathBuf>,
    heard: String,
}

impl Fake {
    fn with(model: &str) -> Fake {
        Fake { model: Mutex::new(Some(model.to_string())), heard: "hello".to_string(), ..Fake::default() }
    }
    fn note(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
    fn log(&self) -> Vec<String> {
        self.log.lock().unwrap().clone()
    }
    fn model(&self) -> String {
        self.model.lock().unwrap().clone().unwrap_or_else(|| "none".to_string())
    }
    fn loads(&self) -> usize {
        self.log().iter().filter(|l| l.starts_with("load:") || l.starts_with("draw:")).count()
    }
}

fn file_name(p: &Path) -> String {
    p.file_name().unwrap().to_string_lossy().to_string()
}

#[async_trait]
impl Generator for Fake {
    async fn generate(&self, prompt: &str, _t: f32, _max: u32, _c: &AtomicBool) -> Result<String, String> {
        self.note(format!("ask:{}:{prompt}", self.model()));
        if prompt.contains("SLEEP") {
            tokio::time::sleep(Duration::from_secs(20)).await;
        }
        if prompt.contains("STOP") && !self.stopped.swap(true, Ordering::SeqCst) {
            self.cancel.store(true, Ordering::SeqCst);
            return Err(CANCELLED.to_string());
        }
        if prompt.contains("FAIL") {
            return Err("boom".to_string());
        }
        Ok(format!("<{prompt}>"))
    }
    async fn current_model(&self) -> Option<String> {
        self.model.lock().unwrap().clone()
    }
    async fn use_model(&self, name: &str, stop: &AtomicBool) -> Result<(), String> {
        if stop.load(Ordering::SeqCst) {
            return Err(CANCELLED.to_string());
        }
        self.note(format!("load:{name}"));
        *self.model.lock().unwrap() = Some(name.to_string());
        Ok(())
    }
    fn left_memory(&self) -> bool {
        self.left.swap(false, Ordering::SeqCst)
    }
    async fn unload(&self) {
        *self.model.lock().unwrap() = None;
    }
    async fn tool(&self, call: Tool, _stop: Arc<AtomicBool>) -> Result<ToolOut, String> {
        match call {
            Tool::Image { prompt, out, webp, .. } => {
                self.note(format!("draw:{}:{prompt}", self.model()));
                std::fs::write(&out, PNG).unwrap();
                if webp {
                    std::fs::write(out.with_extension("webp"), b"webp").unwrap();
                }
                Ok(ToolOut::Written)
            }
            Tool::Speak { text, language, out, .. } => {
                self.note(format!("speak:{language}:{text}"));
                if self.tight {
                    *self.model.lock().unwrap() = None;
                    self.left.store(true, Ordering::SeqCst);
                }
                std::fs::write(&out, WAV).unwrap();
                Ok(ToolOut::Written)
            }
            Tool::Transcribe { file, .. } => {
                self.note(format!("hear:{}", file_name(&file)));
                Ok(ToolOut::Text(self.heard.clone()))
            }
            Tool::Describe { file, .. } => {
                self.note(format!("see:{}:{}", self.model(), file_name(&file)));
                Ok(ToolOut::Text(format!("a view of {}", file_name(&file))))
            }
            Tool::FindPhotos { query, limit } => {
                self.note(format!("photos:{query}:{limit}"));
                Ok(ToolOut::Files(self.photos.clone()))
            }
            Tool::Rank { query, items } => {
                self.note(format!("rank:{query}"));
                Ok(ToolOut::Order((0..items.len()).rev().collect()))
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ builders

fn input(source: InputKind) -> Step {
    Step::Input { source, label: String::new() }
}
fn ask(prompt: &str, model: &str) -> Step {
    Step::Ask { prompt: prompt.to_string(), map: false, temperature: 0.2, model: model.to_string() }
}
fn draw() -> Step {
    Step::Image { prompt: "{previous}".into(), model: String::new() }
}
fn speak() -> Step {
    Step::Speak { language: "en".into(), voice: String::new(), speed: 1.0 }
}
fn hear() -> Step {
    Step::Transcribe { language: String::new() }
}
fn see(model: &str) -> Step {
    Step::Describe { prompt: "What is it?".into(), model: model.to_string() }
}
fn each(what: FileKind, limit: u32) -> Step {
    Step::ForEach { what, limit }
}
fn join(titles: bool) -> Step {
    Step::Join { titles }
}
fn person(keep: bool) -> Step {
    Step::AskPerson { question: "Is it right?".into(), keep }
}
fn save(name: &str) -> Step {
    Step::Save { name: name.to_string() }
}
fn rec(steps: Vec<Step>) -> Recipe {
    Recipe { version: VERSION, id: "t".into(), title: "T".into(), description: String::new(), steps }
}

/// A (loaded), B (code), V (sees pictures) and a large one that does not fit.
fn have() -> Vec<Have> {
    let h = |name: &str, size_mb: u64, verdict: &'static str| Have { name: name.into(), title: name.into(), size_mb, verdict, ..Have::default() };
    vec![
        h("A.gguf", 1000, "fits"),
        Have { code: true, ..h("B.gguf", 3000, "fits") },
        Have { vision: true, ..h("V.gguf", 2000, "fits") },
        Have { code: true, vision: true, ..h("HUGE.gguf", 90_000, "no_fit") },
    ]
}

fn tool_use(name: &str) -> Use {
    Use { name: name.into(), title: name.into(), size_mb: 500, verdict: "fits", ..Use::default() }
}

fn tools_ok() -> ToolSet {
    ToolSet {
        image: Some(Box::new(|wanted: &str| Some((tool_use("painter"), !wanted.is_empty() && wanted != "painter")))),
        voice: Some(Box::new(|lang: &str, _: &str| (lang == "en").then(|| (tool_use("voice"), false)))),
        whisper: Some(tool_use("tiny")),
        photos: Some(tool_use("clip")),
        photos_missing: String::new(),
        rank: Some(tool_use("ranker")),
    }
}

struct Go {
    runner: Runner,
    fake: Fake,
    out: PathBuf,
}

impl Go {
    fn new(r: &Recipe, input: RunInput, files: usize) -> Go {
        validate(r).unwrap();
        let plan = assemble(r, &have(), Some("A.gguf"), &tools_ok(), files);
        assert_eq!(plan.problems, Vec::<String>::new());
        let dir = tmp();
        let (out, work) = (dir.join("out"), dir.join("work"));
        std::fs::create_dir_all(&out).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        let fake = Fake::with("A.gguf");
        let env = Env {
            input,
            out_dir: Some(out.clone()),
            overwrite: false,
            deny: vec![],
            read_file: Arc::new(|p: &Path| std::fs::read_to_string(p).map_err(|e| e.to_string())),
            index: None,
            stamp: false,
            more: Extra { uses: plan.uses, warnings: plan.warnings, work: Some(work), deadline: None },
        };
        let budget = Budget { piece_chars: 1000, max_tokens: 100, call_timeout: Duration::from_secs(30) };
        let runner = Runner::new(r.clone(), budget, env, fake.cancel.clone());
        Go { runner, fake, out }
    }
    fn text(r: &Recipe, t: &str) -> Go {
        Go::new(r, RunInput::Text(t.to_string()), 1)
    }
    async fn run(&mut self, from: usize) -> RunView {
        self.runner.run(&self.fake, from).await;
        self.view()
    }
    fn view(&self) -> RunView {
        self.runner.view_handle().lock().unwrap().clone()
    }
    fn saved(&self) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&self.out).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        v.sort();
        v
    }
}

/// A folder with these files.
fn folder(files: &[(&str, &[u8])]) -> PathBuf {
    let d = tmp();
    for (n, b) in files {
        std::fs::write(d.join(n), b).unwrap();
    }
    d
}

// ------------------------------------------------------------------------------------------------ part A: a model per step

#[test]
fn the_model_field_is_never_a_path() {
    assert_eq!(parse("loaded"), Some(Choice::Loaded));
    assert_eq!(parse("model:a.gguf"), Some(Choice::Named("a.gguf")));
    assert_eq!(parse("model:mlx/some-id"), Some(Choice::Named("mlx/some-id")));
    assert_eq!(parse("can:vision"), Some(Choice::Can("vision")));
    for bad in ["", "a.gguf", "can:flying", "model:", "model: a.gguf", "model:../a.gguf", "model:d/a.gguf", "model:C:a.gguf", "model:mlx/../a", "model:\\\\host\\a.gguf"] {
        assert_eq!(parse(bad), None, "{bad}");
        assert!(validate(&rec(vec![input(InputKind::Any), ask("{input}", bad)])).is_err(), "{bad}");
    }
    assert_eq!(parse(&format!("model:{}", "x".repeat(300))), None);
}

#[test]
fn the_best_model_fits() {
    let h = have();
    assert_eq!(best("code", &h, None).map(|x| x.name.as_str()), Some("B.gguf"), "the larger one does not fit");
    assert_eq!(best("vision", &h, None).map(|x| x.name.as_str()), Some("V.gguf"));
    assert_eq!(best("reasoning", &h, None), None);
    let ocr = vec![Have { ocr: true, ..h[2].clone() }];
    assert_eq!(best("vision", &ocr, None), None, "a model that only reads documents does not describe a picture");
    let special = vec![Have { special: true, ..h[1].clone() }];
    assert_eq!(best("code", &special, None), None);
    let huge: Vec<Have> = have().into_iter().filter(|x| x.verdict == "no_fit").collect();
    assert!(!huge.is_empty());
    for x in &huge {
        for cap in ["code", "vision", "reasoning"] {
            assert_eq!(best(cap, std::slice::from_ref(x), None), None, "{} does not fit, so it is not chosen even when it is the only one", x.name);
        }
    }
}

#[test]
fn a_missing_model_is_replaced_with_a_warning() {
    let steps = vec![input(InputKind::Any), ask("1 {input}", "model:gone.gguf"), ask("2 {input}", "model:HUGE.gguf"), ask("3 {input}", "can:reasoning"), ask("4 {input}", "model:B.gguf")];
    let (uses, warnings) = choose(&steps, &have(), Some("A.gguf"));
    assert_eq!(uses.iter().map(|u| (u.step, u.name.as_str(), u.fallback)).collect::<Vec<_>>(), [(1, "A.gguf", true), (2, "A.gguf", true), (3, "A.gguf", true), (4, "B.gguf", false)]);
    assert_eq!(warnings.iter().map(|w| code(w)).collect::<Vec<_>>(), ["err_recipe_model_missing", "err_recipe_model_nofit", "err_recipe_no_capability"]);
}

#[tokio::test]
async fn the_model_comes_back_after_success_error_and_cancel() {
    let r = rec(vec![input(InputKind::Any), ask("Do {input}", "model:B.gguf")]);
    for (text, status) in [("fine", "done"), ("FAIL", "failed"), ("STOP", "cancelled")] {
        let mut g = Go::text(&r, text);
        let v = g.run(0).await;
        assert_eq!(v.status, status, "{:?}", v.error);
        assert_eq!(g.fake.log(), ["load:B.gguf".to_string(), format!("ask:B.gguf:Do {text}"), "load:A.gguf".to_string()], "{status}");
        assert_eq!(g.fake.model(), "A.gguf", "{status}");
        assert_eq!((v.swaps, v.phase), (2, ""), "{status}");
        assert_eq!(v.steps[1].model.as_deref(), Some("B.gguf"));
        assert!(v.warnings.is_empty(), "{:?}", v.warnings);
    }
}

#[tokio::test]
async fn the_time_limit_of_a_scheduled_run_stops_it_and_restores() {
    let r = rec(vec![input(InputKind::Any), ask("{input}", "model:B.gguf")]);
    let mut g = Go::text(&r, "SLEEP");
    g.runner.env_mut().more.deadline = Some(Duration::from_millis(300));
    let t0 = std::time::Instant::now();
    let v = g.run(0).await;
    assert!(t0.elapsed() < Duration::from_secs(10));
    assert_eq!((v.status, code(v.error.as_deref().unwrap())), ("failed", "err_recipe_deadline".to_string()));
    assert_eq!(g.fake.model(), "A.gguf");
}

#[tokio::test]
async fn the_plan_counts_the_loads_of_the_run() {
    let texts = folder(&[("a.txt", b"one"), ("b.txt", b"two"), ("c.txt", b"three")]);
    let text = || RunInput::Text("x".into());
    let dir = || RunInput::File(texts.clone());
    let cases = [
        (rec(vec![input(InputKind::Any), ask("{input}", "loaded")]), text(), 0),
        (rec(vec![input(InputKind::Any), ask("{input}", "model:B.gguf"), ask("{input}", "loaded"), ask("{input}", "can:code")]), text(), 4),
        (rec(vec![input(InputKind::Any), draw(), save("p.png")]), text(), 2),
        (rec(vec![input(InputKind::Any), draw(), save("p.png"), see("can:vision")]), text(), 3),
        (rec(vec![input(InputKind::Folder), each(FileKind::Text, 10), ask("{previous}", "model:B.gguf"), join(true), ask("{previous}", "loaded")]), dir(), 2),
        (rec(vec![input(InputKind::Folder), each(FileKind::Text, 10), ask("{previous}", "loaded"), draw(), save("pic.png")]), dir(), 6),
    ];
    for (r, inp, want) in cases {
        let files = if matches!(inp, RunInput::File(_)) { 3 } else { 1 };
        let planned = assemble(&r, &have(), Some("A.gguf"), &tools_ok(), files);
        let mut g = Go::new(&r, inp, files);
        let v = g.run(0).await;
        assert_eq!(v.status, "done", "{:?}", v.error);
        assert_eq!(planned.loads.len(), want, "{r:?}");
        assert_eq!(v.swaps, want, "the count on the screen: {r:?}");
        assert_eq!(g.fake.loads(), want, "what was really loaded: {r:?}");
        assert_eq!(g.fake.model(), "A.gguf");
        if files == 3 && want == 6 {
            assert_eq!(g.saved(), ["pic_001_a.png", "pic_002_b.png", "pic_003_c.png"]);
            assert_eq!(v.saved_count, 3);
        }
    }
}

#[test]
fn the_check_stops_what_cannot_run() {
    let blind = &have()[..2];
    let photo = rec(vec![input(InputKind::Image), see("can:vision")]);
    let p = assemble(&photo, blind, Some("A.gguf"), &tools_ok(), 1);
    assert_eq!(p.problems.iter().map(|e| code(e)).collect::<Vec<_>>(), ["err_recipe_no_vision"]);
    let p = assemble(&photo, &have(), Some("A.gguf"), &tools_ok(), 1);
    assert!(p.problems.is_empty() && p.uses[0].name == "V.gguf");
    assert_eq!(p.to_json()["swaps"], 2);

    let all = rec(vec![input(InputKind::Audio), hear(), Step::Rank { query: "q".into(), top: 3 }, speak(), save("a.wav")]);
    let none = ToolSet { photos_missing: "no photos".into(), ..ToolSet::default() };
    let p = assemble(&all, &have(), Some("A.gguf"), &none, 1);
    assert_eq!(p.problems.iter().map(|e| code(e)).collect::<Vec<_>>(), ["err_recipe_need_whisper", "err_recipe_need_ranker", "err_recipe_need_voice"]);
    let p = assemble(&rec(vec![input(InputKind::Any), draw()]), &have(), Some("A.gguf"), &none, 1);
    assert_eq!(code(&p.problems[0]), "err_recipe_need_image");

    let other = rec(vec![input(InputKind::Any), Step::Image { prompt: "{input}".into(), model: "gone".into() }]);
    let p = assemble(&other, &have(), Some("A.gguf"), &tools_ok(), 1);
    assert!(p.problems.is_empty() && p.uses[0].fallback);
    assert_eq!(code(&p.warnings[0]), "err_recipe_tool_other");
    let tight = ToolSet { image: Some(Box::new(|_: &str| Some((Use { verdict: "no_fit", ..tool_use("painter") }, false)))), ..ToolSet::default() };
    assert_eq!(code(&assemble(&other, &have(), Some("A.gguf"), &tight, 1).problems[0]), "err_recipe_tool_nofit");
}

// ------------------------------------------------------------------------------------------------ parts B and C: types and media

#[test]
fn only_steps_that_fit_are_accepted() {
    use InputKind as I;
    let good = [
        vec![input(I::Image), see("can:vision"), speak(), save("a.wav")],
        vec![input(I::Audio), hear(), ask("{previous}", "loaded"), save("a.txt")],
        vec![input(I::Text), draw(), save("a.webp"), see("can:vision")],
        vec![input(I::Folder), each(FileKind::Image, 5), see("can:vision"), join(true), save("a.md")],
        vec![input(I::Text), Step::FindPhotos { query: "{input}".into(), limit: 5 }, each(FileKind::Image, 5), see("can:vision")],
    ];
    for g in good {
        validate(&rec(g)).unwrap();
    }
    let wrong = [
        vec![input(I::Text), see("can:vision")],
        vec![input(I::Text), hear()],
        vec![input(I::Image), ask("{previous}", "loaded")],
        vec![input(I::Image), hear()],
        vec![input(I::Audio), draw()],
        vec![input(I::Text), draw(), save("a.txt")],
        vec![input(I::Text), speak(), save("a.png")],
        vec![input(I::Text), save("a.wav")],
        vec![input(I::Folder), ask("{previous}", "loaded")],
        vec![input(I::Folder), save("a.txt")],
        vec![input(I::Text), each(FileKind::Text, 5), ask("{previous}", "loaded")],
    ];
    for w in wrong {
        assert!(validate(&rec(w.clone())).is_err(), "a wrong link was accepted: {w:?}");
    }
    let others = [
        // the input is a picture: there is no text for {input}
        vec![input(I::Image), see("can:vision"), ask("{input} {previous}", "loaded")],
        // only one loop, no question inside it, something to repeat, and a limit
        vec![input(I::Folder), each(FileKind::Text, 5), ask("{previous}", "loaded"), each(FileKind::Text, 5), ask("{previous}", "loaded")],
        vec![input(I::Folder), each(FileKind::Text, 5), person(true), join(true)],
        vec![input(I::Folder), each(FileKind::Text, 5)],
        vec![input(I::Folder), each(FileKind::Text, 0), ask("{previous}", "loaded")],
        vec![input(I::Folder), each(FileKind::Text, MAX_EACH + 1), ask("{previous}", "loaded")],
        // a step that may be left out gives back what it takes
        vec![input(I::Text), Step::If { test: IfTest::Contains, text: "x".into(), chars: 0 }, draw()],
        vec![input(I::Text), Step::Speak { language: "en".into(), voice: "../v".into(), speed: 1.0 }],
        vec![input(I::Text), Step::Speak { language: "en".into(), voice: String::new(), speed: 9.0 }],
        vec![input(I::Text), Step::Image { prompt: "{input}".into(), model: "a/b".into() }],
        vec![input(I::Audio), Step::Transcribe { language: "english".into() }],
        vec![input(I::Text), Step::Rank { query: "q".into(), top: 0 }],
        vec![input(I::Text), Step::FindPhotos { query: "q".into(), limit: MAX_PHOTOS + 1 }],
    ];
    for w in others {
        assert!(validate(&rec(w.clone())).is_err(), "{w:?}");
    }
}

#[tokio::test]
async fn one_heavy_model_at_a_time() {
    let r = rec(vec![input(InputKind::Any), ask("{input}", "loaded"), draw(), save("cat.webp")]);
    let mut g = Go::text(&r, "a cat");
    let v = g.run(0).await;
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(g.fake.log(), ["ask:A.gguf:a cat", "draw:none:<a cat>", "load:A.gguf"], "the chat model left before the picture and came back");
    assert_eq!(v.steps[2].media, Some("image"));
    assert!(v.steps[2].file.as_ref().unwrap().is_file(), "the picture is a file, not a value in memory");
    assert_eq!(g.saved(), ["cat.webp"]);
    assert_eq!(std::fs::read(g.out.join("cat.webp")).unwrap(), b"webp");
}

#[tokio::test]
async fn a_voice_that_needed_the_room_counts_the_reload() {
    let r = rec(vec![input(InputKind::Any), speak(), save("talk.wav")]);
    for (tight, swaps) in [(false, 0), (true, 1)] {
        let mut g = Go::text(&r, "good morning");
        g.fake.tight = tight;
        let v = g.run(0).await;
        assert_eq!((v.status, v.swaps, g.fake.loads()), ("done", swaps, swaps));
        assert_eq!((v.steps[1].media, g.fake.model().as_str()), (Some("audio"), "A.gguf"));
        assert_eq!(std::fs::read(g.out.join("talk.wav")).unwrap(), WAV);
    }
    let mut g = Go::text(&r, &"x".repeat(tools::MAX_SPEAK_CHARS + 1));
    assert_eq!(code(g.run(0).await.error.as_deref().unwrap()), "err_recipe_speak_text");
}

#[test]
fn a_saved_picture_never_replaces_a_file() {
    let d = folder(&[("src.png", PNG), ("cat.png", b"mine"), ("photo.jpg", b"\xFF\xD8\xFFjpeg")]);
    let p = each::save_media(&d, "cat.png", &d.join("src.png"), &[]).unwrap();
    assert_eq!(file_name(&p), "cat_2.png");
    assert_eq!(std::fs::read(d.join("cat.png")).unwrap(), b"mine");
    assert_eq!(file_name(&each::save_media(&d, "cat.png", &d.join("src.png"), &[]).unwrap()), "cat_3.png");
    let p = each::save_media(&d, "copy.png", &d.join("photo.jpg"), &[]).unwrap();
    assert_eq!(file_name(&p), "copy.jpg", "the name says what the file is");
}

#[test]
fn a_saved_picture_stays_in_the_chosen_folder() {
    let d = folder(&[("src.png", PNG)]);
    let src = d.join("src.png");
    for bad in ["../x.png", "a/b.png", "C:x.png", "..\\x.png", "con.png", "x.exe", ".png"] {
        assert!(each::save_media(&d, bad, &src, &[]).is_err(), "{bad}");
    }
    assert!(each::save_media(&d, "x.png", &src, &[d.clone()]).is_err(), "the program's own data");
    assert!(each::save_media(&d.join("missing"), "x.png", &src, &[]).is_err());
    std::fs::write(d.join("src.exe"), b"x").unwrap();
    assert!(each::save_media(&d, "x.png", &d.join("src.exe"), &[]).is_err());
    assert!(!d.join("x.png").exists());
}

#[test]
fn a_still_webp_has_a_correct_header() {
    let f = crate::video_out::Frame { width: 3, height: 2, rgb: (0..18u8).map(|x| x * 9).collect() };
    let w = still_webp(&f).unwrap();
    let n = |at: usize| u32::from_le_bytes([w[at], w[at + 1], w[at + 2], w[at + 3]]) as usize;
    assert_eq!((&w[..4], &w[8..16]), (&b"RIFF"[..], &b"WEBPVP8L"[..]));
    assert_eq!(n(4), w.len() - 8);
    assert_eq!(20 + n(16) + n(16) % 2, w.len());
    assert_eq!(w[20], 0x2f, "the signature of the lossless format");
}

// ------------------------------------------------------------------------------------------------ parts D and E

#[tokio::test]
async fn pictures_and_recordings_come_in_by_reference() {
    let d = folder(&[("dog.png", PNG), ("talk.wav", WAV), ("fake.png", b"not a picture")]);
    let r = rec(vec![input(InputKind::Image), see("can:vision"), save("t.txt")]);
    let mut g = Go::new(&r, RunInput::File(d.join("dog.png")), 1);
    let v = g.run(0).await;
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(g.fake.log(), ["load:V.gguf", "see:V.gguf:dog.png", "load:A.gguf"]);
    assert_eq!(std::fs::read_to_string(g.out.join("t.txt")).unwrap(), "a view of dog.png");
    let mut g = Go::new(&r, RunInput::File(d.join("fake.png")), 1);
    assert_eq!(code(g.run(0).await.error.as_deref().unwrap()), "err_recipe_file");
    assert!(g.fake.log().is_empty(), "nothing was loaded for a file that is not a picture");

    let r = rec(vec![input(InputKind::Audio), hear(), ask("{previous}", "loaded")]);
    let mut g = Go::new(&r, RunInput::File(d.join("talk.wav")), 1);
    assert_eq!(g.run(0).await.status, "done");
    assert_eq!(g.fake.log(), ["hear:talk.wav", "ask:A.gguf:hello"]);
    let mut g = Go::new(&r, RunInput::File(d.join("talk.wav")), 1);
    g.fake.heard = "  ".into();
    assert_eq!(code(g.run(0).await.error.as_deref().unwrap()), "err_recipe_nothing");
    assert!(each::media_file(&d.join("dog.png"), Kind::Image, &[d.clone()]).is_err(), "the program's own data");
}

#[test]
fn the_folder_list_has_a_limit() {
    let d = folder(&[("c.txt", b"3"), ("A.txt", b"1"), ("b.md", b"2"), (".hidden.txt", b"x"), ("p.png", PNG)]);
    std::fs::create_dir_all(d.join("sub.txt")).unwrap();
    let names = |l: usize| each::list_folder(&d, FileKind::Text, l, &[]).map(|(f, left)| (f.iter().map(|p| file_name(p)).collect::<Vec<_>>(), left)).unwrap();
    assert_eq!(names(10), (vec!["A.txt".to_string(), "b.md".to_string(), "c.txt".to_string()], 0));
    assert_eq!(names(2), (vec!["A.txt".to_string(), "b.md".to_string()], 1));
    assert_eq!(code(&each::list_folder(&d, FileKind::Audio, 5, &[]).unwrap_err()), "err_recipe_no_files");
    assert!(each::list_folder(&d, FileKind::Text, 5, &[d.clone()]).is_err());
    assert!(each::list_folder(Path::new("relative"), FileKind::Text, 5, &[]).is_err());
}

#[cfg(unix)]
#[test]
fn a_link_does_not_lead_out_of_the_folder() {
    let (d, other) = (folder(&[("a.txt", b"1")]), folder(&[("secret.txt", b"s")]));
    std::os::unix::fs::symlink(other.join("secret.txt"), d.join("b.txt")).unwrap();
    assert_eq!(each::list_folder(&d, FileKind::Text, 5, &[]).unwrap().0.len(), 1);
}

fn loop_recipe() -> Recipe {
    rec(vec![input(InputKind::Folder), each(FileKind::Text, 10), ask("{previous}", "loaded"), join(true), save("all.txt")])
}

#[tokio::test]
async fn a_file_that_fails_is_left_out_and_listed() {
    let d = folder(&[("a.txt", b"one"), ("b.txt", b"FAIL"), ("c.txt", b"three"), ("d.txt", b"four")]);
    let mut g = Go::new(&loop_recipe(), RunInput::File(d), 4);
    let v = g.run(0).await;
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(std::fs::read_to_string(g.out.join("all.txt")).unwrap(), "a.txt\n<one>\n\nc.txt\n<three>\n\nd.txt\n<four>");
    let e = v.each.unwrap();
    assert_eq!((e.done, e.total, e.failed, e.left_out), (4, 4, 1, 0));
    assert_eq!(e.problems, [Problem { file: "b.txt".into(), error: "boom".into() }]);
}

#[tokio::test]
async fn a_cancelled_loop_goes_on_at_the_same_file() {
    let d = folder(&[("a.txt", b"one"), ("b.txt", b"STOP"), ("c.txt", b"three")]);
    let mut g = Go::new(&loop_recipe(), RunInput::File(d), 3);
    let v = g.run(0).await;
    assert_eq!((v.status, v.current), ("cancelled", 2));
    let e = v.each.unwrap();
    assert_eq!((e.done, e.file.as_str()), (1, "b.txt"));
    assert!(g.saved().is_empty());
    g.fake.cancel.store(false, Ordering::SeqCst);
    let at = g.runner.stopped_at();
    let v = g.run(at).await;
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(g.fake.log(), ["ask:A.gguf:one", "ask:A.gguf:STOP", "ask:A.gguf:STOP", "ask:A.gguf:three"], "the first file is not done twice");
    assert_eq!(std::fs::read_to_string(g.out.join("all.txt")).unwrap(), "a.txt\n<one>\n\nb.txt\n<STOP>\n\nc.txt\n<three>");
}

#[tokio::test]
async fn three_failures_in_a_row_stop_the_loop() {
    let d = folder(&[("a.txt", b"one"), ("b.txt", b"FAIL"), ("c.txt", b"FAIL"), ("d.txt", b"FAIL"), ("e.txt", b"five")]);
    let mut g = Go::new(&loop_recipe(), RunInput::File(d), 5);
    let v = g.run(0).await;
    assert_eq!((v.status, v.error.as_deref()), ("failed", Some("boom")));
    assert_eq!(g.fake.log().len(), 4, "the fifth file is not tried");
    let d = folder(&[("a.txt", b"FAIL"), ("b.txt", b"FAIL")]);
    let mut g = Go::new(&loop_recipe(), RunInput::File(d), 2);
    assert_eq!(code(g.run(0).await.error.as_deref().unwrap()), "err_recipe_all_failed");
}

#[tokio::test]
async fn the_photos_that_were_found_are_repeated_up_to_the_limit() {
    let d = folder(&[("1.png", PNG), ("2.png", PNG), ("3.png", PNG)]);
    let r = rec(vec![input(InputKind::Text), Step::FindPhotos { query: "{input}".into(), limit: 9 }, each(FileKind::Image, 2), see("can:vision"), join(false)]);
    let mut g = Go::text(&r, "beach");
    g.fake.photos = ["1.png", "2.png", "3.png"].iter().map(|n| d.join(n)).collect();
    let v = g.run(0).await;
    assert_eq!(v.status, "done", "{:?}", v.error);
    assert_eq!(v.steps[4].result.as_deref(), Some("a view of 1.png\n\na view of 2.png"));
    assert_eq!(v.each.unwrap().left_out, 1);
    assert_eq!(g.fake.log()[0], "photos:beach:9");
    let mut g = Go::text(&r, "nothing");
    assert_eq!(code(g.run(0).await.error.as_deref().unwrap()), "err_recipe_no_hits");
}

#[tokio::test]
async fn rank_keeps_the_best_lines_and_join_puts_texts_together() {
    let r = rec(vec![input(InputKind::Text), Step::Rank { query: "best {input}".into(), top: 2 }]);
    let mut g = Go::text(&r, "one\ntwo\n\n");
    let v = g.run(0).await;
    assert_eq!(v.steps[1].result.as_deref(), Some("two\none"));
    let mut g = Go::text(&r, "one\ntwo\nthree");
    assert_eq!(g.run(0).await.steps[1].result.as_deref(), Some("three\ntwo"));
    let r = rec(vec![input(InputKind::Text), ask("a {input}", "loaded"), ask("b {input}", "loaded"), join(true)]);
    let mut g = Go::text(&r, "x");
    assert_eq!(g.run(0).await.steps[3].result.as_deref(), Some("<a x>\n\n<b x>"));
}

#[tokio::test]
async fn the_question_to_the_person_holds_no_model() {
    let r = rec(vec![input(InputKind::Any), ask("{input}", "model:B.gguf"), person(true), ask("{previous}", "loaded")]);
    let mut g = Go::text(&r, "x");
    let v = g.run(0).await;
    assert_eq!((v.status, v.current, v.question.as_deref(), v.steps[2].status), ("waiting", 2, Some("Is it right?"), "waiting"));
    assert_eq!(g.fake.log(), ["load:B.gguf", "ask:B.gguf:x", "load:A.gguf"], "the model of the person is back while they think");
    assert!(!g.runner.needs_answer(), "the text stays, so an empty answer is fine");
    assert!(g.runner.answer(" yes "));
    let v = g.run(3).await;
    assert_eq!((v.status, v.question.clone()), ("done", None));
    assert_eq!(g.fake.log()[3], "ask:A.gguf:<x>\n\nyes");
    assert!(!g.runner.answer("again"), "nothing waits any more");

    let mut g = Go::text(&rec(vec![input(InputKind::Any), person(false), ask("{previous}", "loaded")]), "x");
    assert_eq!(g.run(0).await.status, "waiting");
    assert!(g.runner.needs_answer());
    assert!(g.runner.answer("mine"));
    assert_eq!(g.run(2).await.steps[2].result.as_deref(), Some("<mine>"));
}

#[test]
fn a_scheduled_recipe_asks_nobody() {
    assert!(schedule::asks_person(&rec(vec![input(InputKind::Any), person(true), save("a.txt")])));
    assert!(!schedule::asks_person(&rec(vec![input(InputKind::Any), save("a.txt")])));
}

#[test]
fn an_import_of_the_new_steps_is_untrusted() {
    let file = |source: &str, steps: &str| format!(r#"{{"format":"buriti-recipe","version":1,"recipe":{{"version":1,"title":"T","description":"","steps":[{{"kind":"input","source":"{source}"}},{steps}]}}}}"#);
    let ok = portable::import(&file("image", r#"{"kind":"describe","prompt":"Look"},{"kind":"speak","language":"en"},{"kind":"save","name":"a.wav"}"#), &[]).unwrap();
    assert_eq!(ok.steps[1], see_with("Look"), "a picture step asks for a model that sees when the file says nothing");
    for (source, steps) in [
        ("image", "{\"kind\":\"describe\",\"prompt\":\"Look \u{202E}evil\"}"),
        ("any", "{\"kind\":\"ask_person\",\"question\":\"ok\u{200B}?\"}"),
        ("any", r#"{"kind":"ask","prompt":"{input}","model":"model:../../x.gguf"}"#),
        ("any", r#"{"kind":"ask","prompt":"{input}","model":"https://example.org/x.gguf"}"#),
        ("any", r#"{"kind":"image","prompt":"{input}","out":"/tmp/x.png"}"#),
        ("any", r#"{"kind":"image","prompt":"{input}","model":"../x"}"#),
        ("any", r#"{"kind":"speak","language":"en","voice":"C:/v.bin"}"#),
        ("folder", r#"{"kind":"for_each","what":"text","limit":100000},{"kind":"join"}"#),
        ("folder", r#"{"kind":"for_each","what":"any"},{"kind":"join"}"#),
        ("any", r#"{"kind":"describe","prompt":"Look"}"#),
    ] {
        assert!(portable::import(&file(source, steps), &[]).is_err(), "{steps}");
    }
}

fn see_with(prompt: &str) -> Step {
    Step::Describe { prompt: prompt.into(), model: "can:vision".into() }
}
