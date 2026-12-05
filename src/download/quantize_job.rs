//! "Make this model smaller" in the app (D124): the quantizer of `crate::quantize` run in the background with the same
//! progress list the downloads use (id `quantize:<source file name>`, kind `quantize`).
//!
//! Rules: the client never gives an output path (the file goes to the models folder as `<stem>-<TYPE>.gguf`, a name that
//! does not exist yet), only one conversion runs at a time, the free disk space is checked before starting, and nothing
//! here keeps the source open (the quantizer opens and drops it), so the file can be deleted at any time.

use serde_json::{json, Value};

use super::*;
use crate::{
    config::{is_gguf, valid_model_name},
    errcode::{coded, coded_owned},
    quantize::{self, Options, QType},
};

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
pub fn describe(source: &Path, free: Option<u64>) -> Result<Value, String> {
    let input = std::fs::metadata(source).map(|m| m.len()).unwrap_or(0);
    let mut types = Vec::new();
    let mut any_requant = false;
    for q in QType::ALL {
        let p = quantize::plan(source, q)?;
        any_requant |= p.needs_requantize;
        let need = p.output_bytes + margin(p.output_bytes);
        types.push(json!({
            "type": q.name(),
            "output_bytes": p.output_bytes,
            "converted": p.converted,
            "needs_requantize": p.needs_requantize,
            "nothing_to_do": p.converted == 0,
            "bigger": p.output_bytes > input,
            "need_bytes": need,
            "fits": free.is_none_or(|f| f >= need),
            "warnings": p.warnings,
        }));
    }
    let can = types.iter().any(|t| t["converted"].as_u64().unwrap_or(0) > 0);
    Ok(json!({ "input_bytes": input, "free_bytes": free, "already_quantized": any_requant, "can_convert": can, "types": types }))
}

/// Everything checked before the background job starts.
pub struct Prepared {
    pub source: PathBuf,
    pub output: PathBuf,
    pub out_name: String,
    pub input_bytes: u64,
}

/// Plan, refusals (already quantized without permission, nothing to convert, no space) and the output name. Blocking.
pub fn prepare(paths: &Paths, source: PathBuf, q: QType, allow_requantize: bool, free: &(dyn Fn(&Path) -> Option<u64> + Send + Sync)) -> Result<Prepared, String> {
    let plan = quantize::plan(&source, q)?;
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
    let out_name = output_name(&paths.models, &source, q);
    Ok(Prepared { output: paths.models.join(&out_name), out_name, source, input_bytes: plan.input_bytes })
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
            let opts = Options {
                threads,
                allow_requantize,
                cancel,
                progress: Some(Arc::new(move |pr: quantize::Progress| {
                    t2.update(&id2, |x| {
                        x.done = pr.done;
                        x.total = pr.total;
                        x.detail = Some(json!({ "output": out, "seq": seq, "tensor": pr.tensor, "tensors": pr.tensors }));
                    });
                })),
                slab_elems: 0,
            };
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
