//! "Convert a Hugging Face folder to GGUF" in the app (D151): `hfmodel::arch::convert` run in the background with the same
//! progress list the downloads use (id `convert:<folder name>`, kind `convert`).
//!
//! Rules, as for the quantizer: the client never gives an output path (the file goes to the models folder as
//! `<folder>-<TYPE>.gguf`, a name that does not exist yet), only one conversion or quantization runs at a time, the free disk
//! space is checked before starting. The folder is only read (pointed at, never copied); it must hold float weights.

use serde_json::{json, Value};

use super::*;
use crate::{
    errcode::{coded, coded_owned},
    hfmodel::{
        arch::convert::{self, ConvertOpts, Target},
        folder,
    },
    quantize::QType,
};

use super::quantize_job::{human, margin, output_name_with};

/// The folder to convert: `mlx/<id>` (a folder of the models folder, see `hfmodel::folder`) or an absolute directory with
/// `config.json` and safetensors. Exactly one of `model` and `path`.
pub fn resolve_folder(paths: &Paths, model: Option<&str>, path: Option<&str>) -> Result<PathBuf, String> {
    let invalid = |w: &str| coded("err_mlx_dir_invalid", &[w], format!("Not a valid model folder: {w}"));
    let dir = match (model.filter(|s| !s.is_empty()), path.filter(|s| !s.is_empty())) {
        (Some(m), None) => {
            if !folder::is_mlx_name(m) {
                return Err(invalid(m));
            }
            paths.models.join("mlx").join(m.trim_start_matches("mlx/"))
        }
        (None, Some(s)) => {
            let s = s.trim().trim_matches('"');
            let p = PathBuf::from(s);
            crate::fsafe::local_abs_path(&p)?; // NET-07
            if s.contains('\0') || !p.is_absolute() {
                return Err(invalid(s));
            }
            p
        }
        _ => return Err(invalid("")),
    };
    if !dir.is_dir() {
        return Err(invalid(&dir.display().to_string()));
    }
    if !folder::is_hf_dir(&dir) {
        let d = dir.display().to_string();
        return Err(coded("err_mlx_incomplete", &[&d], format!("The model folder is incomplete (it needs config.json and at least one .safetensors file): {d}")));
    }
    Ok(dir)
}

fn stem_of(dir: &Path) -> String {
    dir.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()
}

/// The progress id of a folder.
pub fn job_id(dir: &Path) -> String {
    format!("convert:{}", stem_of(dir))
}

/// What the dialog shows: for every output type the size (exact for the float types, an estimate for the quantized ones),
/// the free space needed (a quantized output needs the temporary float file too) and whether it fits.
pub fn describe(dir: &Path, free: Option<u64>) -> Result<Value, String> {
    let (keep, ntens) = convert::float_size(dir, Target::Keep, None)?;
    let mut types = Vec::new();
    let mut add = |t: Target, out: u64, exact: bool, need: u64| {
        let need = need + margin(need);
        types.push(json!({ "type": t.name(), "output_bytes": out, "exact": exact, "need_bytes": need, "fits": free.is_none_or(|f| f >= need) }));
    };
    add(Target::Keep, keep, true, keep);
    for t in [Target::F16, Target::BF16, Target::F32] {
        let (b, _) = convert::float_size(dir, t, None)?;
        add(t, b, true, b);
    }
    // the conversion from a model folder has no importance matrix: the formats that need one (IQ1, IQ2, IQ3_XXS, IQ3_XS) are made
    // with "Make this model smaller" on the converted file
    for q in QType::ALL.iter().copied().filter(|q| !q.needs_imatrix()) {
        let a = convert::approx_quant_bytes(keep, dir, q)?;
        add(Target::Quant(q), a, false, keep + a);
    }
    Ok(json!({ "input_bytes": folder::weights_bytes(dir), "free_bytes": free, "tensors": ntens, "types": types }))
}

#[derive(Debug)]
pub struct Prepared {
    pub dir: PathBuf,
    pub output: PathBuf,
    pub out_name: String,
    pub target: Target,
    pub input_bytes: u64,
}

/// Refusals (architecture, quantized folder, no space) and the output name. Blocking.
pub fn prepare(paths: &Paths, dir: PathBuf, target: Target, free: &(dyn Fn(&Path) -> Option<u64> + Send + Sync)) -> Result<Prepared, String> {
    // the same validation the conversion does, so a refusal comes before the job exists
    let (keep, _) = convert::float_size(&dir, Target::Keep, None)?;
    if let Target::Quant(q) = target {
        if q.needs_imatrix() {
            // no importance matrix exists for a folder yet: convert to a float or Q8_0 file first, then use "Make this model smaller"
            return Err(coded_owned("err_convert_needs_imatrix", vec![q.name().to_string()], format!("The format {} needs an importance matrix, and a model folder has none. Convert to a float or Q8_0 file first, then use \"Make this model smaller\" with an importance matrix.", q.name())));
        }
    }
    let need_out = match target {
        Target::Quant(q) => keep + convert::approx_quant_bytes(keep, &dir, q)?,
        t => convert::float_size(&dir, t, None)?.0,
    };
    std::fs::create_dir_all(&paths.models).map_err(|e| coded("err_convert_io", &[&e.to_string()], format!("Could not read or write the file: {e}")))?;
    let need = need_out + margin(need_out);
    if let Some(f) = free(&paths.models) {
        if f < need {
            return Err(coded_owned("err_quant_no_space", vec![human(need), human(f)], format!("Not enough free disk space: {} needed, {} free.", human(need), human(f))));
        }
    }
    let out_name = output_name_with(&paths.models, &stem_of(&dir), &target.name().replace("keep", "float"));
    Ok(Prepared { output: paths.models.join(&out_name), out_name, dir: dir.clone(), target, input_bytes: folder::weights_bytes(&dir) })
}

impl Downloads {
    /// Starts the conversion in the background (a blocking thread). Only one conversion or quantization runs at a time.
    pub fn start_convert(self: &Arc<Self>, p: Prepared, threads: usize) -> Result<(String, u64), String> {
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let id = job_id(&p.dir);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let cancel = {
            let mut m = self.items.lock().unwrap();
            if m.values().any(|(x, _)| (x.kind == "quantize" || x.kind == "convert") && x.state == "running") {
                return Err(coded("err_quant_busy", &[], "Another conversion is already running; wait for it to finish."));
            }
            let flag = Arc::new(AtomicBool::new(false));
            m.insert(
                id.clone(),
                (Progress { id: id.clone(), kind: "convert", state: "running", done: 0, total: p.input_bytes, message: None, detail: Some(json!({ "output": p.out_name, "seq": seq })) }, flag.clone()),
            );
            flag
        };
        let this = self.clone();
        let job = id.clone();
        tokio::task::spawn_blocking(move || {
            let (t2, id2, out) = (this.clone(), job.clone(), p.out_name.clone());
            let opts = ConvertOpts {
                target: p.target,
                cancel,
                threads,
                progress: Some(Arc::new(move |pr: convert::Progress| {
                    t2.update(&id2, |x| {
                        x.done = pr.done;
                        x.total = pr.total;
                        x.detail = Some(json!({ "output": out, "seq": seq, "tensor": pr.tensor, "tensors": pr.tensors }));
                    });
                })),
                ..Default::default()
            };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| convert::convert(&p.dir, &p.output, &opts)))
                .unwrap_or_else(|_| Err(coded("err_convert_io", &["internal failure"], "Could not read or write the file: internal failure")));
            match res {
                Ok(rep) => {
                    this.update(&job, |x| {
                        x.done = x.total;
                        x.detail = Some(json!({ "output": p.out_name, "seq": seq, "output_bytes": rep.output_bytes, "warnings": rep.warnings, "elapsed_ms": rep.elapsed_ms }));
                    });
                    this.finish(&job, Ok(()));
                }
                Err(e) => this.finish(&job, Err(e)),
            }
        });
        Ok((id, seq))
    }

    /// Asks the running conversion (if any) to stop; the partial files are deleted by the conversion.
    pub fn cancel_convert(&self) {
        for (p, flag) in self.items.lock().unwrap().values() {
            if p.kind == "convert" && p.state == "running" {
                flag.store(true, Ordering::Relaxed);
            }
        }
    }

    /// At shutdown: cancel and wait (up to `max`) until the thread has removed its partial files.
    pub async fn stop_convert(&self, max: Duration) {
        self.cancel_convert();
        let t0 = std::time::Instant::now();
        while t0.elapsed() < max && self.items.lock().unwrap().values().any(|(p, _)| p.kind == "convert" && p.state == "running") {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errcode::code_of;
    use crate::hfmodel::testkit::{tmp_dir, write_text};
    use crate::hfmodel::testkit_model::*;
    use crate::hfmodel::testkit_tok::toy_tokenizer_json;

    fn folder_with_tokenizer(spec: &TinySpec) -> crate::hfmodel::testkit::TmpDir {
        let d = float_dir(spec, 5, &Extra::default());
        write_text(&d.path, "tokenizer.json", &toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)]));
        d
    }

    fn paths_in(root: &Path) -> Paths {
        Paths { home: root.to_path_buf(), models: root.join("models"), engine_dir: root.join("engine"), history: root.join("history"), settings_file: root.join("settings.json") }
    }

    #[test]
    fn the_folder_must_be_a_real_absolute_float_folder() {
        let root = tmp_dir("cj-paths");
        let paths = paths_in(&root.path);
        for (m, p) in [(None, None), (Some("mlx/a"), Some("C:/x")), (Some("../x"), None), (Some("mlx/../x"), None), (None, Some("relative/dir")), (None, Some("/definitely/not/here"))] {
            let e = resolve_folder(&paths, m, p).unwrap_err();
            assert_eq!(code_of(&e).as_deref(), Some("err_mlx_dir_invalid"), "{m:?} {p:?}: {e}");
        }
        // a directory without config/safetensors
        let e = resolve_folder(&paths, None, Some(root.path.to_str().unwrap())).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_mlx_incomplete"));
        // an installed folder by name
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let src = folder_with_tokenizer(&spec);
        let inst = paths.models.join("mlx").join("tiny");
        std::fs::create_dir_all(&inst).unwrap();
        for f in ["config.json", "model.safetensors", "tokenizer.json"] {
            std::fs::copy(src.path.join(f), inst.join(f)).unwrap();
        }
        assert_eq!(resolve_folder(&paths, Some("mlx/tiny"), None).unwrap(), inst);
        assert_eq!(resolve_folder(&paths, None, Some(src.path.to_str().unwrap())).unwrap(), src.path);
    }

    #[test]
    fn describe_sizes_are_exact_for_float_types_and_prepare_refuses_quantized_folders() {
        let root = tmp_dir("cj-describe");
        let paths = paths_in(&root.path);
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let d = folder_with_tokenizer(&spec);
        let v = describe(&d.path, Some(u64::MAX)).unwrap();
        let types = v["types"].as_array().unwrap();
        assert_eq!(types.len(), 4 + QType::ALL.iter().filter(|q| !q.needs_imatrix()).count(), "the types that need an importance matrix are not offered for a folder");
        for t in types.iter().filter(|t| t["exact"] == true) {
            let name = t["type"].as_str().unwrap();
            let out = root.path.join(format!("{name}.gguf"));
            convert::convert(&d.path, &out, &ConvertOpts { target: Target::parse(name).unwrap(), ..Default::default() }).unwrap();
            assert_eq!(std::fs::metadata(&out).unwrap().len(), t["output_bytes"].as_u64().unwrap(), "{name}");
        }
        // the quantized estimate is the right order of magnitude (within 25%) of the real file
        let q8 = types.iter().find(|t| t["type"] == "Q8_0").unwrap();
        let out = root.path.join("q8.gguf");
        let real = convert::convert(&d.path, &out, &ConvertOpts { target: Target::Quant(QType::Q8_0), ..Default::default() }).unwrap().output_bytes as f64;
        let est = q8["output_bytes"].as_f64().unwrap();
        assert!((est / real - 1.0).abs() < 0.25, "estimate {est} real {real}");
        // not enough room is refused before any job exists
        let e = prepare(&paths, d.path.clone(), Target::F16, &|_| Some(10)).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_quant_no_space"));
        // an MLX folder is refused
        let mlx = mlx_dir_with(&spec, 3, 32, &Extra::default(), &|_| {}, &|_| {}).unwrap();
        write_text(&mlx.path, "tokenizer.json", &toy_tokenizer_json(44, &[("<|endoftext|>", true)]));
        let e = prepare(&paths, mlx.path.clone(), Target::F16, &|_| None).unwrap_err();
        assert_eq!(code_of(&e).as_deref(), Some("err_convert_quantized_source"));
        // the output name goes to the models folder and is never an existing file
        let p = prepare(&paths, d.path.clone(), Target::F16, &|_| None).unwrap();
        assert_eq!(p.output.parent().unwrap(), paths.models);
        std::fs::write(&p.output, b"x").unwrap();
        let p2 = prepare(&paths, d.path.clone(), Target::F16, &|_| None).unwrap();
        assert_ne!(p.output, p2.output);
        assert!(crate::config::valid_model_name(&p2.out_name), "{}", p2.out_name);
    }
}
