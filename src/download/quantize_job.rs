//! "Make this model smaller" in the app (D124): the quantizer of `crate::quantize` run in the background with the same
//! progress list the downloads use (id `quantize:<source file name>`, kind `quantize`).
//!
//! Rules: the client never gives an output path (the file goes to the models folder as `<stem>-<TYPE>.gguf`, a name that
//! does not exist yet), only one conversion runs at a time, the free disk space is checked before starting, and nothing
//! here keeps the source open (the quantizer opens and drops it), so the file can be deleted at any time.

use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::{json, Value};

use super::*;
use crate::{
    config::{is_gguf, valid_model_name},
    errcode::{coded, coded_owned},
    quantize::{self, Options, Override, QType},
};

/// The most per-tensor choices one conversion takes (the window has a short list; this only stops a hand-made request).
pub const MAX_OVERRIDES: usize = 64;

/// A test-only switch of the planted bugs of this part (A33-UI): `BURITI_PLANT_A33_UI=<n>`; always off in the program.
///   1 the overrides of the request are dropped   2 the importance matrix name is not passed on   3 the provenance cache ignores size and time
///   4 the estimates ignore the overrides   5 the output of an importance-matrix job is not marked -imat
#[cfg(test)]
pub fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A33_UI").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub fn plant(_n: u32) -> bool {
    false
}

/// `output=Q8_0,token_embd=Q8_0` (the comma list of the query) -> the overrides. Empty pieces are skipped; each piece goes through
/// `quantize::parse_override` (coded errors `err_quant_*`).
pub fn parse_overrides_param(list: &str) -> Result<Vec<Override>, String> {
    let items: Vec<String> = list.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
    parse_overrides(&items)
}

/// The array of the start request -> the overrides.
pub fn parse_overrides(items: &[String]) -> Result<Vec<Override>, String> {
    if items.len() > MAX_OVERRIDES {
        return Err(coded_owned("err_quant_override_limit", vec![MAX_OVERRIDES.to_string()], format!("Too many per-tensor choices (at most {MAX_OVERRIDES}).")));
    }
    let mut out = Vec::new();
    for s in items {
        if s.trim().is_empty() {
            continue;
        }
        // A55-QUANT: `plan_id=<id>` is not a per-tensor choice: it names a plan by measured error that the window asked for first
        if let Some(id) = s.trim().strip_prefix(PLAN_MARK).and_then(|r| r.strip_prefix('=')) {
            if !quantize::errplan::valid_id(id.trim()) {
                return Err(coded("err_quant_plan_gone", &[], "The size plan is no longer available. Make it again."));
            }
            out.push(Override { target: PLAN_MARK.to_string(), to: id.trim().to_string() });
            continue;
        }
        out.push(quantize::parse_override(s)?);
    }
    if plant(1) {
        out.clear(); // planted: the choices are dropped
    }
    Ok(out)
}

/// The marker of a plan by measured error inside a list of choices (`plan_id=<id>`; `quantize::errplan`).
pub const PLAN_MARK: &str = "plan_id";

/// Replaces the marker of a plan by the choices of that plan (they go first: the explicit choices after them are read last). A plan
/// that is not remembered any more, or was made for another file, is the coded refusal `err_quant_plan_gone`.
pub fn expand_plan(source: &Path, overrides: Vec<Override>) -> Result<Vec<Override>, String> {
    let mut plan: Vec<Override> = Vec::new();
    let mut rest: Vec<Override> = Vec::new();
    for o in overrides {
        if o.target == PLAN_MARK {
            plan.extend(quantize::errplan::overrides_of(&o.to, source)?);
        } else {
            rest.push(o);
        }
    }
    plan.extend(rest);
    Ok(plan)
}

/// `target=to` as the window and the CLI write it (`name:` targets keep their prefix).
pub fn override_string(o: &Override) -> String {
    format!("{}={}", o.target, o.to)
}

/// The size of the file or the time of its last change tell that the header may have changed.
fn file_key(path: &Path) -> Option<(u64, u64)> {
    let m = std::fs::metadata(path).ok()?;
    let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0);
    Some((m.len(), t))
}

/// What the list of models remembers about the header of each file: `(size, time) -> provenance` (None = the file was not made here).
/// A refresh of the list does not read every file again; a file that was replaced (new size or time) is read again.
#[derive(Default)]
pub struct ProvCache {
    map: Mutex<HashMap<PathBuf, ((u64, u64), Option<Value>)>>,
}

impl ProvCache {
    pub fn get(&self, path: &Path, key: (u64, u64), read: &dyn Fn(&Path) -> Option<Value>) -> Option<Value> {
        if let Some((k, v)) = self.map.lock().unwrap().get(path) {
            if *k == key || plant(3) {
                return v.clone();
            }
        }
        let v = read(path);
        self.map.lock().unwrap().insert(path.to_path_buf(), (key, v.clone()));
        v
    }
}

static PROV_CACHE: std::sync::OnceLock<ProvCache> = std::sync::OnceLock::new();

/// `quantize::provenance` of an installed file as JSON, cached by size and time. Blocking (reads a header the first time).
pub fn provenance_cached(path: &Path) -> Option<Value> {
    let key = file_key(path)?;
    PROV_CACHE.get_or_init(ProvCache::default).get(path, key, &|p| quantize::provenance(p).and_then(|x| serde_json::to_value(x).ok()))
}

/// `quantize::join::joined` of an installed file as JSON (None = not a joined file), cached like the provenance. When the base is a catalog
/// model, `catalog_id` says which: the page shows the limits of its licence on the joined file too.
pub fn joined_cached(path: &Path) -> Option<Value> {
    static CACHE: std::sync::OnceLock<ProvCache> = std::sync::OnceLock::new();
    let key = file_key(path)?;
    CACHE.get_or_init(ProvCache::default).get(path, key, &|p| {
        let j = quantize::join::joined(p)?;
        let id = crate::catalog::CATALOG.iter().find(|e| e.file == j.base).map(|e| e.id);
        let mut v = serde_json::to_value(j).ok()?;
        v["catalog_id"] = json!(id);
        Some(v)
    })
}

/// Free space kept beyond the exact output size: 2% of it, at least 64 MiB.
pub fn margin(output_bytes: u64) -> u64 {
    (output_bytes / 50).max(64 << 20)
}

/// The free bytes of the disk that holds `dir` (`None` = unknown). `sysinfo` has the same code for every system.
pub fn free_disk_space(dir: &Path) -> Option<u64> {
    let canon = std::fs::canonicalize(dir).ok()?;
    let text = canon.to_string_lossy().to_string();
    let p = PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(&text));
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks.list().iter().filter(|d| p.starts_with(d.mount_point())).max_by_key(|d| d.mount_point().as_os_str().len()).map(|d| d.available_space())
}

/// "1.20 GB" / "340 MB" for the messages (the numbers are not translated).
pub fn human(bytes: u64) -> String {
    if bytes >= 1_000_000_000 {
        format!("{:.2} GB", bytes as f64 / 1e9)
    } else {
        format!("{} MB", bytes.div_ceil(1_000_000))
    }
}

/// The file to convert: a `.gguf` of the models folder (`model`, a plain name) or a local file (`path`, absolute).
/// Exactly one of them. Same checks as the settings: absolute, `.gguf`, a real file with the GGUF header.
pub fn resolve_source(paths: &Paths, model: Option<&str>, path: Option<&str>) -> Result<PathBuf, String> {
    let p = match (model.filter(|s| !s.is_empty()), path.filter(|s| !s.is_empty())) {
        (Some(m), None) => {
            if !valid_model_name(m) {
                return Err(coded("err_model_name", &[], "Invalid model name (use a .gguf file from the models folder)."));
            }
            paths.models.join(m)
        }
        (None, Some(s)) => {
            let s = s.trim().trim_matches('"');
            let p = PathBuf::from(s);
            crate::fsafe::local_abs_path(&p)?; // NET-07
            if s.contains('\0') || !p.is_absolute() || !s.to_ascii_lowercase().ends_with(".gguf") {
                return Err(coded("err_model_path", &[], "Invalid path: use the full path of a .gguf file."));
            }
            p
        }
        _ => return Err(coded("err_model_name", &[], "Invalid model name (use a .gguf file from the models folder).")),
    };
    if !p.is_file() {
        return Err(coded("err_model_missing", &[&p.display().to_string()], format!("Model not found: {}", p.display())));
    }
    if !is_gguf(&p) {
        return Err(coded("err_not_gguf", &[&p.display().to_string()], format!("The file is not a valid GGUF: {}", p.display())));
    }
    Ok(p)
}

/// The progress id of a source file.
pub fn job_id(source: &Path) -> String {
    format!("quantize:{}", source.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default())
}

/// `<stem>-<TYPE>.gguf` in `dir`, made unique (`-2`, `-3`, ...) against existing files and leftovers of a crash. The stem is
/// cleaned to plain characters, so the result always passes `valid_model_name`.
pub fn output_name(dir: &Path, source: &Path, q: QType) -> String {
    let stem = source.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    output_name_with(dir, &stem, q.name())
}

/// Same with an explicit stem and suffix (`<stem>-<suffix>.gguf`), shared with the folder converter.
pub fn output_name_with(dir: &Path, stem: &str, suffix: &str) -> String {
    let mut clean: String = stem.chars().map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ' | '(' | ')') { c } else { '_' }).collect();
    while clean.contains("..") {
        clean = clean.replace("..", ".");
    }
    let clean: String = clean.trim_matches(|c: char| c == '.' || c == ' ').chars().take(120).collect();
    let clean = if clean.is_empty() { "model".to_string() } else { clean };
    for n in 1u32.. {
        let name = if n == 1 { format!("{clean}-{suffix}.gguf") } else { format!("{clean}-{suffix}-{n}.gguf") };
        if valid_model_name(&name) && !dir.join(&name).exists() && !dir.join(format!("{name}.part")).exists() {
            return name;
        }
    }
    unreachable!()
}

/// What the dialog shows: for every offered format the exact size, the warnings and what is missing to start. Reads only
/// the header of the file. `free`: free bytes of the output disk, when known.
pub fn describe(source: &Path, free: Option<u64>, overrides: &[Override]) -> Result<Value, String> {
    let input = std::fs::metadata(source).map(|m| m.len()).unwrap_or(0);
    let mut types = Vec::new();
    let mut any_requant = false;
    let expanded = expand_plan(source, overrides.to_vec())?;
    let ov: &[Override] = if plant(4) { &[] } else { &expanded };
    for q in QType::ALL.iter().copied() {
        let p = quantize::plan_with(source, q, ov)?;
        let (bits, hint) = q.describe();
        any_requant |= p.needs_requantize;
        let need = p.output_bytes + margin(p.output_bytes);
        types.push(json!({
            "type": q.name(),
            "bits": bits,
            "hint": hint,
            "output_bytes": p.output_bytes,
            "converted": p.converted,
            "needs_requantize": p.needs_requantize,
            "nothing_to_do": p.converted == 0,
            "bigger": p.output_bytes > input,
            "need_bytes": need,
            "fits": free.is_none_or(|f| f >= need),
            "needs_imatrix": p.requires_imatrix,
            "warnings": p.warnings,
        }));
    }
    let can = types.iter().any(|t| t["converted"].as_u64().unwrap_or(0) > 0);
    let presets: Vec<Value> = quantize::presets().into_iter().map(|(id, label, ovs)| json!({ "id": id, "label": label, "overrides": ovs.iter().map(override_string).collect::<Vec<_>>() })).collect();
    Ok(json!({ "input_bytes": input, "free_bytes": free, "already_quantized": any_requant, "can_convert": can, "types": types, "presets": presets, "overrides": overrides.iter().map(override_string).collect::<Vec<_>>() }))
}

/// Everything checked before the background job starts.
pub struct Prepared {
    pub source: PathBuf,
    pub output: PathBuf,
    pub out_name: String,
    pub input_bytes: u64,
    /// the per-tensor choices (already parsed) and the importance matrix (read once, here, so a missing or broken file is a refusal now)
    pub overrides: Vec<Override>,
    pub imatrix_name: String,
    pub imatrix: Option<Arc<quantize::imatrix::Imatrix>>,
}

/// Plan, refusals (already quantized without permission, nothing to convert, no space) and the output name. Blocking.
pub fn prepare(paths: &Paths, source: PathBuf, q: QType, allow_requantize: bool, overrides: Vec<Override>, imatrix_name: &str, free: &(dyn Fn(&Path) -> Option<u64> + Send + Sync)) -> Result<Prepared, String> {
    let overrides = expand_plan(&source, overrides)?;
    // an importance matrix changes the mix of some file types (IQ3_XXS, IQ4_NL, Q4_0, Q5_0), so the plan is made with its name
    let im_label = imatrix_name.trim();
    let plan = quantize::plan_full(&source, q, &overrides, (!im_label.is_empty()).then_some(im_label))?;
    // the very low-bit formats (IQ1, IQ2, IQ3_XXS) are made only with an importance matrix: refuse now, not after a long start
    if im_label.is_empty() {
        if let Some(e) = quantize::refusal_without_imatrix(&plan) {
            return Err(e);
        }
    }
    if plan.needs_requantize && !allow_requantize {
        return Err(coded("err_quant_already_quantized", &[], "This model is already quantized. Converting it again loses quality; allow it explicitly to continue."));
    }
    if plan.converted == 0 {
        return Err(coded("err_quant_nothing_to_do", &[], "The model already has this format; there is nothing to convert."));
    }
    std::fs::create_dir_all(&paths.models).map_err(|e| coded("err_quant_io", &[&e.to_string()], format!("Could not read or write the file: {e}")))?;
    let need = plan.output_bytes + margin(plan.output_bytes);
    if let Some(f) = free(&paths.models) {
        if f < need {
            return Err(coded_owned("err_quant_no_space", vec![human(need), human(f)], format!("Not enough free disk space: {} needed, {} free.", human(need), human(f))));
        }
    }
    // the importance matrix: a name from `GET /api/imatrix`; `path_of` refuses a name with a separator or a file that is not there
    let imatrix_name = imatrix_name.trim();
    let imatrix = if imatrix_name.is_empty() {
        None
    } else {
        let p = crate::imatrix::path_of(paths, imatrix_name)?;
        Some(Arc::new(quantize::imatrix::read(&p)?))
    };
    let stem = source.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let suffix = if imatrix.is_some() && !plant(5) { format!("{}-imat", q.name()) } else { q.name().to_string() };
    let out_name = output_name_with(&paths.models, &stem, &suffix);
    let imatrix_name = if plant(2) { String::new() } else { imatrix_name.to_string() };
    Ok(Prepared { output: paths.models.join(&out_name), out_name, source, input_bytes: plan.input_bytes, overrides, imatrix_name, imatrix })
}

/// The options of the quantizer for one prepared job (a function of its own so a test can look at what the job will be given).
pub fn make_options(p: &Prepared, threads: usize, allow_requantize: bool, cancel: Arc<AtomicBool>, progress: Option<Arc<dyn Fn(quantize::Progress) + Send + Sync>>) -> Options {
    Options {
        threads,
        allow_requantize,
        cancel,
        progress,
        overrides: p.overrides.clone(),
        imatrix: p.imatrix.clone(),
        source_name: p.source.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default(),
        imatrix_name: p.imatrix_name.clone(),
        ..Options::default()
    }
}

impl Downloads {
    /// The function that tells the free space (tests replace it).
    pub fn free_space_fn(&self) -> Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync> {
        self.free_space.lock().unwrap().clone()
    }

    #[cfg(test)]
    pub fn set_free_space_fn(&self, f: Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync>) {
        *self.free_space.lock().unwrap() = f;
    }

    /// Starts the conversion in the background (a blocking thread). Only one runs at a time.
    /// Returns the progress id and the number of this job (`detail.seq`: the UI tells it from an older job of the same id).
    pub fn start_quantize(self: &Arc<Self>, p: Prepared, q: QType, allow_requantize: bool, threads: usize) -> Result<(String, u64), String> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = job_id(&p.source);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let cancel = {
            let mut m = self.items.lock().unwrap();
            if m.values().any(|(x, _)| (x.kind == "quantize" || x.kind == "convert") && x.state == "running") {
                return Err(coded("err_quant_busy", &[], "Another conversion is already running; wait for it to finish."));
            }
            if m.values().any(|(x, _)| x.kind == "imatrix" && x.state == "running") {
                return Err(coded("err_quant_imatrix_running", &[], "An importance matrix is being made; wait for it to finish."));
            }
            let flag = Arc::new(AtomicBool::new(false));
            m.insert(
                id.clone(),
                (Progress { id: id.clone(), kind: "quantize", state: "running", done: 0, total: p.input_bytes, message: None, detail: Some(json!({ "output": p.out_name, "seq": seq })) }, flag.clone()),
            );
            flag
        };
        let this = self.clone();
        let job = id.clone();
        tokio::task::spawn_blocking(move || {
            let (t2, id2, out) = (this.clone(), job.clone(), p.out_name.clone());
            let progress: Arc<dyn Fn(quantize::Progress) + Send + Sync> = Arc::new(move |pr: quantize::Progress| {
                t2.update(&id2, |x| {
                    x.done = pr.done;
                    x.total = pr.total;
                    x.detail = Some(json!({ "output": out, "seq": seq, "tensor": pr.tensor, "tensors": pr.tensors }));
                });
            });
            let opts = make_options(&p, threads, allow_requantize, cancel, Some(progress));
            // a panic must not leave the job "running" for ever
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| quantize::run(&p.source, &p.output, q, &opts)))
                .unwrap_or_else(|_| Err(coded("err_quant_io", &["internal failure"], "Could not read or write the file: internal failure")));
            match res {
                Ok(rep) => {
                    this.update(&job, |x| {
                        x.done = x.total;
                        x.detail = Some(json!({ "output": p.out_name, "seq": seq, "output_bytes": rep.output_bytes, "input_bytes": rep.input_bytes, "warnings": rep.warnings, "elapsed_ms": rep.elapsed_ms }));
                    });
                    this.finish(&job, Ok(()));
                }
                Err(e) => this.finish(&job, Err(e)),
            }
        });
        Ok((id, seq))
    }

    /// Test only: an entry of the list in the state "running" (an importance-matrix job of the other module, for example).
    #[cfg(test)]
    pub fn test_mark_running(&self, id: &str, kind: &'static str) {
        self.items.lock().unwrap().insert(id.to_string(), (Progress { id: id.to_string(), kind, state: "running", done: 0, total: 0, message: None, detail: None }, Arc::new(AtomicBool::new(false))));
    }

    /// Asks the running conversion (if any) to stop; the partial file is deleted by the quantizer.
    pub fn cancel_quantize(&self) {
        for (p, flag) in self.items.lock().unwrap().values() {
            if p.kind == "quantize" && p.state == "running" {
                flag.store(true, Ordering::Relaxed);
            }
        }
    }

    /// At shutdown: cancel and wait (up to `max`) until the thread has removed its partial file.
    pub async fn stop_quantize(&self, max: Duration) {
        self.cancel_quantize();
        let t0 = std::time::Instant::now();
        while t0.elapsed() < max && self.items.lock().unwrap().values().any(|(p, _)| p.kind == "quantize" && p.state == "running") {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}
