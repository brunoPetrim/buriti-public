//! The check before a run (A63-RECIPES-1, the "plan"): which model answers each step, whether every model is installed and fits in this computer,
//! how many times a heavy model is loaded and about how long that takes, and the limits of the licences (the screen shows them from the
//! `license` of each `Use`). `plan` reads the computer and the folders; `assemble` is pure and holds the decisions, so the tests need no model.
//!
//! A problem refuses the run (a voice that is not installed cannot be replaced by anything); a warning lets it go on (a chat model that is not
//! installed is replaced by the loaded one). Nothing is ever downloaded from here.

use std::path::Path;

use serde_json::{json, Value};

use super::{
    each,
    models::{self, Have, Use},
    plant63,
    runner::RunInput,
    tools,
    types::{self, FileKind},
    InputKind, Recipe, Step,
};
use crate::{
    advisor, audiogen_catalog, catalog,
    config::Settings,
    errcode::coded,
    fit::{self, ModelSpec},
    fit_api::{self, FitContext},
    server::{active, Shared},
};

/// Memory a small tool model takes besides its file, in MB. An ESTIMATE, not a measurement.
const TOOL_OVERHEAD_MB: u64 = 500;

/// The models of the steps that are not chat requests.
#[derive(Default)]
pub struct ToolSet {
    /// the picture model and the voice for the wishes of a step; `true` = not the one asked for
    pub image: Option<Box<dyn Fn(&str) -> Option<(Use, bool)> + Send + Sync>>,
    pub voice: Option<Box<dyn Fn(&str, &str) -> Option<(Use, bool)> + Send + Sync>>,
    pub whisper: Option<Use>,
    pub photos: Option<Use>,
    /// why the photo search cannot be used (no model or no folder read yet)
    pub photos_missing: String,
    pub rank: Option<Use>,
}

#[derive(Clone, Debug, Default)]
pub struct Plan {
    pub uses: Vec<Use>,
    pub problems: Vec<String>,
    pub warnings: Vec<String>,
    /// sizes (MB) of the heavy models that will be loaded, in order
    pub loads: Vec<u64>,
    pub files: Option<usize>,
    pub left_out: usize,
}

impl Plan {
    pub fn to_json(&self) -> Value {
        let secs = self.loads.iter().map(|mb| models::load_seconds(*mb)).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
        json!({
            "ok": self.problems.is_empty(), "problems": self.problems, "warnings": self.warnings, "models": self.uses,
            "swaps": self.loads.len(), "load_secs": [secs.0, secs.1], "files": self.files, "left_out": self.left_out,
        })
    }
}

/// The recipe moves the chat model or runs another engine: it needs the computer for itself (nothing else heavy starts meanwhile).
pub fn heavy(r: &Recipe) -> bool {
    r.steps.iter().any(|s| {
        matches!(s, Step::Image { .. } | Step::Speak { .. } | Step::Transcribe { .. } | Step::Describe { .. } | Step::FindPhotos { .. } | Step::Rank { .. })
            || models::choice_of(s).is_some_and(|m| m != models::LOADED)
    })
}

/// The recipe has a step that asks a chat model.
pub fn asks_chat(r: &Recipe) -> bool {
    r.steps.iter().any(|s| models::choice_of(s).is_some())
}

/// The decisions: a `Use` for every step with a model, what stops the run, what only deserves a warning, and the loads.
pub fn assemble(r: &Recipe, have: &[Have], loaded: Option<&str>, t: &ToolSet, files: usize) -> Plan {
    let (mut uses, mut warnings) = models::choose(&r.steps, have, loaded);
    let mut problems: Vec<String> = vec![];
    for (i, s) in r.steps.iter().enumerate() {
        let n = (i + 1).to_string();
        let (role, got, missing) = match s {
            Step::Describe { .. } => {
                let sees = uses.iter().find(|u| u.step == i).and_then(|u| have.iter().find(|h| h.name == u.name)).is_some_and(|h| h.vision);
                if !sees && !plant63(8) {
                    problems.push(tools::no_vision(&n));
                }
                continue;
            }
            Step::Image { model, .. } => ("image", t.image.as_ref().and_then(|f| f(model)), tools::no_image_model()),
            Step::Speak { language, voice, .. } => ("speech", t.voice.as_ref().and_then(|f| f(language, voice)), tools::no_voice(language)),
            Step::Transcribe { .. } => ("transcribe", t.whisper.clone().map(|u| (u, false)), no_whisper()),
            Step::FindPhotos { .. } => ("photos", t.photos.clone().map(|u| (u, false)), t.photos_missing.clone()),
            Step::Rank { .. } => ("rank", t.rank.clone().map(|u| (u, false)), tools::no_ranker()),
            _ => continue,
        };
        let Some((u, other)) = got else {
            if !problems.contains(&missing) {
                problems.push(missing);
            }
            continue;
        };
        if other {
            warnings.push(coded("err_recipe_tool_other", &[&n, &u.title], format!("Step {n}: the model or the voice this step asks for is not installed. {} takes its place.", u.title)));
        }
        if u.verdict == "no_fit" {
            problems.push(coded("err_recipe_tool_nofit", &[&n, &u.title], format!("Step {n}: {} does not fit in the memory of this computer now. Close other programs and try again.", u.title)));
        }
        uses.push(Use { step: i, role, fallback: other, ..u });
    }
    uses.sort_by_key(|u| u.step);
    let loaded_mb = have.iter().find(|h| Some(h.name.as_str()) == loaded).map(|h| h.size_mb).unwrap_or(0);
    let loads = models::loads(&r.steps, &uses, loaded, loaded_mb, files);
    Plan { uses, problems, warnings, loads, files: None, left_out: 0 }
}

pub fn no_whisper() -> String {
    coded("err_recipe_need_whisper", &[], "This recipe listens to a recording, and no Whisper model is installed. Download one in Settings.")
}

/// A verdict for a model that needs `mb` of RAM, with what the chat model holds counted as free (it leaves when the room is short).
fn verdict_of(ctx: &FitContext, paths: &crate::config::Paths, mb: u64) -> &'static str {
    let mut m = ctx.machine(&ModelSpec { weights_bytes: 0, companion_bytes: 0, arch: None }, paths);
    if m.ram_total_mb == 0 {
        return "unknown";
    }
    (m.reserved_mb, m.gpu) = (0, None);
    let (room, need) = (fit::usable_ram_mb(&m), mb as f64);
    if room >= need * 1.15 {
        "fits"
    } else if room >= need {
        "tight"
    } else {
        "no_fit"
    }
}

fn mb(bytes: u64) -> u64 {
    bytes.div_ceil(1024 * 1024)
}

/// "29+" is 29, "" and a language code are 0.
fn languages(s: &str) -> u32 {
    s.trim_end_matches('+').parse().unwrap_or(0)
}

/// One installed chat model as the choice sees it.
fn describe_model(name: &str, file: &Path, paths: &crate::config::Paths) -> Have {
    if crate::hfmodel::folder::is_mlx_name(name) {
        let id = name.trim_start_matches("mlx/");
        let e = crate::catalog_mlx::find(id);
        let bytes: u64 = std::fs::read_dir(file).map(|rd| rd.flatten().filter_map(|x| x.metadata().ok()).map(|m| m.len()).sum()).unwrap_or(0);
        return Have {
            name: name.to_string(),
            id: id.to_string(),
            title: e.map(|e| e.name).unwrap_or(id).to_string(),
            license: e.map(|e| e.license).unwrap_or("").to_string(),
            size_mb: mb(bytes),
            verdict: "unknown",
            ..Have::default()
        };
    }
    let e = catalog::CATALOG.iter().find(|e| e.file == name);
    let id = e.map(|e| e.id).unwrap_or("");
    // the companion of a sound model is an audio encoder, not eyes
    let hears = catalog::mmproj_for(id).is_some_and(|m| !m.audio_languages.is_empty());
    let companion = paths.models.join(format!("{}.mmproj.gguf", name.strip_suffix(".gguf").unwrap_or(name)));
    Have {
        name: name.to_string(),
        id: id.to_string(),
        title: e.map(|e| e.name).unwrap_or(name).to_string(),
        license: e.map(|e| e.license).unwrap_or("").to_string(),
        size_mb: mb(fit::weights_bytes_of(file)),
        vision: !hears && companion.is_file(),
        ocr: matches!(id, "glm-ocr" | "granite-docling-258m"),
        code: e.is_some_and(|e| e.coding),
        reasoning: e.is_some_and(|e| e.thinking),
        languages: e.map(|e| languages(e.langs)).unwrap_or(0),
        special: hears || e.is_some_and(|e| e.translation) || advisor::COMPLETION_ONLY.contains(&id),
        verdict: "unknown",
    }
}

/// The installed chat models (and the loaded one, which may be a file outside the models folder). Reads headers: blocking.
fn chat_models(paths: &crate::config::Paths, s: &Settings, loaded: Option<&str>, ctx: &[FitContext; 2]) -> Vec<Have> {
    let mut names = crate::v1_swap::installed_ids(paths);
    names.extend(loaded.filter(|l| !names.iter().any(|n| n == l)).map(str::to_string));
    names
        .iter()
        .map(|name| {
            let is_loaded = Some(name.as_str()) == loaded;
            let file = if is_loaded { s.model_file(paths).unwrap_or_else(|_| paths.models.join(name)) } else { paths.models.join(name) };
            let mut h = describe_model(name, &file, paths);
            if is_loaded {
                h.verdict = "fits";
            } else if !crate::hfmodel::folder::is_mlx_name(name) {
                let mut next = s.clone();
                (next.model, next.model_path) = (name.clone(), String::new());
                let c = &ctx[usize::from(crate::fallback::planned_kind(paths, &next) != "native")];
                h.verdict = c.eval(&ModelSpec::of_file(&file), paths).verdict.name();
            }
            h
        })
        .collect()
}

fn tool_set(st: &Shared, s: &Settings, ctx: &FitContext) -> ToolSet {
    let paths = &st.paths;
    let mut images: Vec<(&'static str, Use)> = vec![];
    for e in crate::imagegen::catalog::all() {
        images.push((e.id, Use { name: e.id.into(), id: e.id.into(), title: e.name.into(), license: e.license.into(), size_mb: mb(e.total_size()), verdict: verdict_of(ctx, paths, e.min_ram_mb), ..Use::default() }));
    }
    let voices: Vec<(&'static str, &'static str)> =
        audiogen_catalog::all().into_iter().map(|e| (e.id, if audiogen_catalog::is_installed(&paths.models, e) { verdict_of(ctx, paths, e.min_ram_mb) } else { "unknown" })).collect();
    let (m1, m2) = (paths.models.clone(), paths.models.clone());
    let whisper = st.whisper.resolve_model(s).ok().map(|(m, _)| Use {
        name: m.id.into(),
        id: m.id.into(),
        title: format!("Whisper {}", m.id),
        license: String::from("MIT"),
        size_mb: mb(m.size),
        verdict: verdict_of(ctx, paths, mb(m.size) + TOOL_OVERHEAD_MB),
        ..Use::default()
    });
    let photos = crate::photos::ready(st);
    let clip_mb: u64 = std::fs::read_dir(crate::photos::model_dir(&paths.models)).map(|rd| rd.flatten().filter_map(|x| x.metadata().ok()).map(|m| m.len()).sum::<u64>()).map(mb).unwrap_or(0);
    let rank = crate::rerank::resolve_model(&paths.models, None).ok().map(|(name, file)| {
        let e = catalog::CATALOG.iter().find(|e| e.file == name);
        let size_mb = mb(fit::weights_bytes_of(&file));
        Use {
            id: e.map(|e| e.id).unwrap_or("").into(),
            title: e.map(|e| e.name).unwrap_or(&name).into(),
            license: e.map(|e| e.license).unwrap_or("").into(),
            size_mb,
            verdict: verdict_of(ctx, paths, size_mb + TOOL_OVERHEAD_MB),
            name,
            ..Use::default()
        }
    });
    ToolSet {
        image: Some(Box::new(move |wanted| {
            let (e, other) = tools::image_model(&m1, wanted)?;
            images.iter().find(|(id, _)| *id == e.id).map(|(_, u)| (u.clone(), other))
        })),
        voice: Some(Box::new(move |lang, voice| {
            let (e, v, other) = tools::voice_model(&m2, lang, voice)?;
            let label = e.voices.iter().find(|x| x.id == v).map(|x| x.label).unwrap_or(v);
            let verdict = voices.iter().find(|(id, _)| *id == e.id).map(|(_, x)| *x).unwrap_or("unknown");
            Some((Use { name: e.id.into(), id: e.id.into(), title: format!("{} ({label})", e.name), license: e.license.into(), size_mb: mb(e.total_size()), verdict, ..Use::default() }, other))
        })),
        whisper,
        photos: photos.is_ok().then(|| Use {
            name: crate::photos::MODEL_ID.into(),
            id: crate::photos::MODEL_ID.into(),
            title: crate::photos::MODEL_NAME.into(),
            license: crate::photos::MODEL_LICENSE.into(),
            size_mb: clip_mb,
            verdict: verdict_of(ctx, paths, clip_mb + TOOL_OVERHEAD_MB),
            ..Use::default()
        }),
        photos_missing: photos.err().unwrap_or_default(),
        rank,
    }
}

/// The name of the chat model in use (`None` = none was chosen).
pub fn loaded_name(s: &Settings) -> Option<String> {
    s.has_model().then(|| crate::openai::model_id(s)).filter(|m| !m.is_empty())
}

struct Look {
    settings: Settings,
    loaded: Option<String>,
    /// the loaded engine says that it sees pictures (`None` = it is not loaded now)
    sees: Option<bool>,
    ctx: [FitContext; 2],
}

async fn look(st: &Shared) -> Look {
    let settings = st.settings.read().await.clone();
    let engine = active(st).await;
    let sees = if engine.status().await.state == "ready" { Some(engine.vision().is_some()) } else { None };
    let of = |kind: &str| fit_api::Overrides { engine: Some(kind.to_string()), ..Default::default() };
    let ctx = [fit_api::context(st, &of("native")).await, fit_api::context(st, &of("llama")).await];
    Look { loaded: loaded_name(&settings), settings, sees, ctx }
}

impl Look {
    fn have(&self, paths: &crate::config::Paths) -> Vec<Have> {
        let mut have = chat_models(paths, &self.settings, self.loaded.as_deref(), &self.ctx);
        if let (Some(sees), Some(h)) = (self.sees, have.iter_mut().find(|h| Some(h.name.as_str()) == self.loaded.as_deref())) {
            h.vision = sees;
        }
        have
    }
}

/// The plan of `recipe` on this computer. Without an input (nothing picked yet) a folder counts as one file.
pub async fn plan(st: &Shared, recipe: &Recipe, input: Option<&RunInput>, deny: Vec<std::path::PathBuf>) -> Result<Plan, String> {
    let l = look(st).await;
    let (st, recipe, input) = (st.clone(), recipe.clone(), input.cloned());
    tokio::task::spawn_blocking(move || {
        let have = l.have(&st.paths);
        let tools = tool_set(&st, &l.settings, &l.ctx[0]);
        let mut counted = None;
        let mut bad_folder = None;
        if let (Some((what, limit)), Some(RunInput::File(dir))) = (folder_loop(&recipe.steps), &input) {
            match each::list_folder(dir, what, limit as usize, &deny) {
                Ok((f, left)) => counted = Some((f.len(), left)),
                Err(e) => bad_folder = Some(e),
            }
        }
        let mut p = assemble(&recipe, &have, l.loaded.as_deref(), &tools, counted.map(|c| c.0).unwrap_or(1));
        if let Some((n, left)) = counted {
            (p.files, p.left_out) = (Some(n), left);
        }
        p.problems.extend(bad_folder);
        p
    })
    .await
    .map_err(|_| coded("err_recipe_tool_failed", &["internal failure"], "This step failed: internal failure"))
}

/// The `for_each` step that goes over the folder of the input (not over the photo search).
fn folder_loop(steps: &[Step]) -> Option<(FileKind, u32)> {
    if !matches!(steps.first(), Some(Step::Input { source: InputKind::Folder, .. })) {
        return None;
    }
    let (at, _) = types::loop_of(steps)?;
    match &steps[at] {
        Step::ForEach { what, limit } => Some((*what, *limit)),
        _ => None,
    }
}

/// What the editor offers: the installed models of every kind (`GET /api/recipes/models`).
pub async fn offer(st: &Shared) -> Result<Value, String> {
    let l = look(st).await;
    let st = st.clone();
    tokio::task::spawn_blocking(move || {
        let have = l.have(&st.paths);
        let chat: Vec<Value> = have
            .iter()
            .map(|h| {
                json!({ "name": h.name, "id": h.id, "title": h.title, "license": h.license, "size_mb": h.size_mb, "vision": h.vision && !h.ocr, "ocr": h.ocr, "code": h.code,
                    "reasoning": h.reasoning, "languages": h.languages, "special": h.special, "verdict": h.verdict })
            })
            .collect();
        // which capabilities an installed model answers today, so that the editor can say which one it would be
        let best: serde_json::Map<String, Value> =
            models::CAPS.iter().map(|c| (c.to_string(), models::best(c, &have, l.loaded.as_deref()).map(|h| json!(h.name)).unwrap_or(Value::Null))).collect();
        let images: Vec<Value> = crate::imagegen::catalog::all()
            .into_iter()
            .filter(|e| crate::imagegen::catalog::is_installed(&st.paths.models, e))
            .map(|e| json!({ "id": e.id, "title": e.name, "license": e.license, "experimental": e.experimental }))
            .collect();
        let speech: Vec<Value> = audiogen_catalog::all()
            .into_iter()
            .filter(|e| e.available && audiogen_catalog::is_installed(&st.paths.models, e))
            .map(|e| {
                let voices: Vec<Value> = e.voices.iter().map(|v| json!({ "id": v.id, "label": v.label })).collect();
                json!({ "id": e.id, "title": e.name, "license": e.license, "langs": e.langs, "voices": voices })
            })
            .collect();
        json!({
            "loaded": l.loaded, "chat": chat, "best": best, "images": images, "speech": speech,
            "whisper": st.whisper.resolve_model(&l.settings).ok().map(|(m, _)| m.id),
            "rank": crate::rerank::resolve_model(&st.paths.models, None).ok().map(|(n, _)| n),
            "photos": crate::photos::ready(&st).is_ok(),
        })
    })
    .await
    .map_err(|_| coded("err_recipe_tool_failed", &["internal failure"], "This step failed: internal failure"))
}
