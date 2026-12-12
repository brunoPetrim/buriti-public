//! Whole-folder download of an MLX model (task T6): the `.part` + SHA-256 + resume machinery of `parts.rs`, into
//! `models/mlx/<folder>.partdir/`, with ONE atomic rename of the folder when every file is verified.
//!
//! Rules: every file goes to `<name>.part` and is verified by its own SHA-256 (the URL is pinned to a commit by the caller); a
//! failure of the network keeps the `.part` files (the next start resumes with HTTP `Range`); a hash mismatch deletes that file;
//! cancelling deletes the whole `.partdir`. Inside the `.partdir` the files get their final names only when all of them are
//! verified (`config.json` last, so a folder is never "valid" half way), and the folder `models/mlx/<folder>` appears with ONE
//! `rename` of the directory: the model never shows up in the list half installed.

use super::parts::{io_err, is_sha};
use super::*;

/// A plain folder id: `[A-Za-z0-9._-]{1,100}`, not `.`/`..`, no `..`, not ending with `.partdir`.
pub fn plain_folder_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 100
        && !id.contains("..")
        && id != "."
        && !id.to_ascii_lowercase().ends_with(".partdir")
        && id.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'_' | b'-'))
}

/// A plain file name inside the folder: no directories, no drive/stream colon, no leading dot, not a `.part` name.
fn plain_file_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= 200
        && !n.contains(['/', '\\', ':', '\0'])
        && !n.contains("..")
        && !n.starts_with('.')
        && !n.to_ascii_lowercase().ends_with(".part")
        && n.chars().all(|c| !c.is_control())
}

fn plan_err() -> String {
    coded("err_dl_plan", &[], "The list of files to download is not valid.")
}

impl Downloads {
    /// Starts the job `id` (the progress id, `"mlx:<id>"` for the routes) for `files` into `models/mlx/<folder>/`. Names, hashes
    /// and the free disk space (for what is still missing) are checked BEFORE anything is written. Progress through the
    /// existing downloads route with `kind: "mlx"`. An installed folder of that name is refused (remove it first).
    pub fn start_folder(self: &Arc<Self>, paths: Paths, id: String, folder: String, files: Vec<PartSpec>) -> Result<(), String> {
        self.start_folder_with(paths, id, folder, files, None)
    }

    /// `start_folder` with a `check` that judges the finished folder (inside `<folder>.partdir`, every file under its final name)
    /// before the folder is renamed into place; when it fails the download is deleted and the error is the job's error.
    pub fn start_folder_with(self: &Arc<Self>, paths: Paths, id: String, folder: String, files: Vec<PartSpec>, check: Option<super::FolderCheck>) -> Result<(), String> {
        self.start_folder_kind("mlx", paths, id, folder, files, check)
    }

    /// `start_folder_with` with the `kind` of the progress entry (the Safetensors tab uses "st" so the MLX tab never shows its jobs).
    pub fn start_folder_kind(self: &Arc<Self>, kind: &'static str, paths: Paths, id: String, folder: String, files: Vec<PartSpec>, check: Option<super::FolderCheck>) -> Result<(), String> {
        self.start_folder_root(kind, "mlx", paths, id, folder, files, check)
    }

    /// `start_folder_kind` into `models/<root>/<folder>/` instead of `models/mlx/` (the image generation tab uses `imagegen`, so the
    /// model list never sees those folders). `root` is a constant of the caller, never user input.
    #[allow(clippy::too_many_arguments)]
    pub fn start_folder_root(self: &Arc<Self>, kind: &'static str, root: &'static str, paths: Paths, id: String, folder: String, files: Vec<PartSpec>, check: Option<super::FolderCheck>) -> Result<(), String> {
        if !plain_folder_id(&folder) || files.is_empty() || files.len() > 200 {
            return Err(plan_err());
        }
        if files.iter().any(|f| !plain_file_name(&f.name) || !is_sha(&f.sha256) || f.size == 0 || f.url.is_empty()) {
            return Err(plan_err());
        }
        for (i, a) in files.iter().enumerate() {
            if files[i + 1..].iter().any(|b| b.name.eq_ignore_ascii_case(&a.name)) {
                return Err(plan_err());
            }
        }
        let root = paths.models.join(root);
        let (part_dir, final_dir) = (root.join(format!("{folder}.partdir")), root.join(&folder));
        if final_dir.exists() {
            return Err(coded("err_dl_plan", &[], "This model is already installed; remove it first."));
        }
        std::fs::create_dir_all(&root).map_err(io_err)?;
        let total: u64 = files.iter().map(|f| f.size).sum();
        let have: u64 = files.iter().map(|f| std::fs::metadata(part_dir.join(format!("{}.part", f.name))).map(|m| m.len().min(f.size)).unwrap_or(0)).sum();
        let need = total - have;
        let need = need + quantize_job::margin(need);
        if let Some(free) = (self.free_space_fn())(&root) {
            if free < need {
                return Err(crate::errcode::coded_owned(
                    "err_quant_no_space",
                    vec![quantize_job::human(need), quantize_job::human(free)],
                    format!("Not enough free disk space: {} needed, {} free.", quantize_job::human(need), quantize_job::human(free)),
                ));
            }
        }
        let cancel = self.begin(&id, kind, total)?;
        let this = self.clone();
        tokio::spawn(async move {
            let res = this.folder_job(&id, &part_dir, &final_dir, &files, &cancel, check).await;
            if let Err(e) = &res {
                if crate::errcode::code_of(e).as_deref() == Some("err_cancelled") {
                    let _ = tokio::fs::remove_dir_all(&part_dir).await;
                }
            }
            this.finish(&id, res);
        });
        Ok(())
    }

    async fn folder_job(&self, id: &str, part_dir: &Path, final_dir: &Path, files: &[PartSpec], cancel: &AtomicBool, check: Option<super::FolderCheck>) -> Result<(), String> {
        tokio::fs::create_dir_all(part_dir).await.map_err(io_err)?;
        let n = files.len();
        let mut before = 0u64;
        for (i, f) in files.iter().enumerate() {
            self.update(id, |p| p.detail = Some(serde_json::json!({ "part": i + 1, "parts": n })));
            self.fetch_resume(id, f, &part_dir.join(format!("{}.part", f.name)), cancel, before).await?;
            before += f.size;
        }
        // every file is verified: final names inside the partdir (config.json last), then ONE rename of the folder
        let order: Vec<&PartSpec> = files.iter().filter(|f| f.name != "config.json").chain(files.iter().filter(|f| f.name == "config.json")).collect();
        let mut done: Vec<&PartSpec> = Vec::new();
        for f in order {
            if let Err(e) = tokio::fs::rename(part_dir.join(format!("{}.part", f.name)), part_dir.join(&f.name)).await {
                for d in done {
                    let _ = tokio::fs::rename(part_dir.join(&d.name), part_dir.join(format!("{}.part", d.name))).await;
                }
                return Err(io_err(e));
            }
            done.push(f);
        }
        if let Some(check) = check {
            let dir = part_dir.to_path_buf();
            let verdict = tokio::task::spawn_blocking(move || check(&dir)).await.map_err(|e| coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}")));
            if let Err(e) = verdict.and_then(|v| v) {
                let _ = tokio::fs::remove_dir_all(part_dir).await;
                return Err(e);
            }
        }
        if final_dir.exists() {
            return Err(coded("err_dl_plan", &[], "This model is already installed; remove it first."));
        }
        tokio::fs::rename(part_dir, final_dir).await.map_err(io_err)
    }
}

#[cfg(test)]
mod tests;
