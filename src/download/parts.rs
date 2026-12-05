//! Models made of several files (D131): split GGUF of the catalog and models added from Hugging Face.
//!
//! One job and one progress bar for all the files (total bytes). Every file goes to `<name>.part`, is verified by its own
//! SHA-256 and the job can resume after an interruption: a `.part` that is already there is hashed again and the download
//! continues from its end (HTTP `Range`). Nothing gets its final name until EVERY file is verified; then the other files
//! and the companion are renamed first and the first shard last, so the model never shows up in the list half done.
//! A failure keeps the `.part` files (resumable); a hash mismatch deletes that file; cancelling deletes them all.

use serde_json::json;
use tokio::io::AsyncReadExt;

use super::*;
use crate::config::valid_model_name;

/// One file of a job: where it comes from, the final name in the models folder, its exact size and SHA-256.
#[derive(Clone, Debug)]
pub struct PartSpec {
    pub url: String,
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

/// The files of a split catalog model (all shards in order) plus the companion `mmproj` when it has one.
pub fn specs_for_catalog(parts: &[crate::catalog::SplitPart], mmproj: Option<(&crate::catalog::MmprojFile, String)>) -> Vec<PartSpec> {
    let mut v: Vec<PartSpec> = parts.iter().map(|p| PartSpec { url: p.url.into(), name: p.file.into(), size: p.size, sha256: p.sha256.into() }).collect();
    if let Some((m, local)) = mmproj {
        v.push(PartSpec { url: m.url.into(), name: local, size: m.size, sha256: m.sha256.into() });
    }
    v
}

pub(super) fn io_err(e: impl std::fmt::Display) -> String {
    coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))
}

/// A request that failed before an answer: which host and what kind (D147).
fn net_err(url: &str, e: reqwest::Error) -> String {
    crate::netfail::from_reqwest(url, &e)
}

/// The `start` byte of a `Content-Range: bytes start-end/total` header.
fn content_range_start(resp: &reqwest::Response) -> Option<u64> {
    let v = resp.headers().get(reqwest::header::CONTENT_RANGE)?.to_str().ok()?;
    v.strip_prefix("bytes ")?.split('-').next()?.trim().parse().ok()
}

pub(super) fn is_sha(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit())
}

impl Downloads {
    /// Replaces the client used for these downloads (tests point it at a local server).
    #[cfg(test)]
    pub fn set_hf_client(&self, c: reqwest::Client) {
        *self.hf_http.lock().unwrap() = (u64::MAX, c);
    }

    /// Starts one job for `files` (in this order; the first one is the file the model is opened by). Checks the names, the
    /// hashes and the free disk space of the models folder for everything still missing BEFORE anything is written.
    /// `notes`: small files (name, text) written beside the model when all the files are verified (provenance).
    pub fn start_files(self: &Arc<Self>, paths: Paths, id: String, kind: &'static str, files: Vec<PartSpec>, notes: Vec<(String, String)>) -> Result<(), String> {
        if files.is_empty() || files.iter().any(|f| !valid_model_name(&f.name) || !is_sha(&f.sha256) || f.size == 0 || f.url.is_empty()) {
            return Err(coded("err_dl_plan", &[], "The list of files to download is not valid."));
        }
        for (i, a) in files.iter().enumerate() {
            if files[i + 1..].iter().any(|b| b.name.eq_ignore_ascii_case(&a.name)) {
                return Err(coded("err_dl_plan", &[], "The list of files to download is not valid."));
            }
        }
        std::fs::create_dir_all(&paths.models).map_err(io_err)?;
        let part_of = |n: &str| paths.models.join(format!("{n}.part"));
        let total: u64 = files.iter().map(|f| f.size).sum();
        // what is already on the disk as a verified-later `.part` needs no new space
        let have: u64 = files.iter().map(|f| std::fs::metadata(part_of(&f.name)).map(|m| m.len().min(f.size)).unwrap_or(0)).sum();
        let need = total - have;
        let need = need + quantize_job::margin(need);
        if let Some(free) = (self.free_space_fn())(&paths.models) {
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
            let res = this.files_job(&paths, &id, &files, &notes, &cancel).await;
            if let Err(e) = &res {
                if crate::errcode::code_of(e).as_deref() == Some("err_cancelled") {
                    for f in &files {
                        let _ = tokio::fs::remove_file(paths.models.join(format!("{}.part", f.name))).await;
                    }
                }
            }
            this.finish(&id, res);
        });
        Ok(())
    }

    async fn files_job(&self, paths: &Paths, id: &str, files: &[PartSpec], notes: &[(String, String)], cancel: &AtomicBool) -> Result<(), String> {
        let n = files.len();
        let mut before = 0u64;
        for (i, f) in files.iter().enumerate() {
            self.update(id, |p| p.detail = Some(json!({ "part": i + 1, "parts": n })));
            self.fetch_resume(id, f, &paths.models.join(format!("{}.part", f.name)), cancel, before).await?;
            before += f.size;
        }
        // every file is verified: write the notes, then give the final names (the first file last)
        for (name, text) in notes {
            tokio::fs::write(paths.models.join(name), text).await.map_err(io_err)?;
        }
        let mut done: Vec<&PartSpec> = Vec::new();
        let order = files.iter().skip(1).chain(files.iter().take(1));
        for f in order {
            let (part, dest) = (paths.models.join(format!("{}.part", f.name)), paths.models.join(&f.name));
            if let Err(e) = tokio::fs::rename(&part, &dest).await {
                for d in done {
                    let _ = tokio::fs::rename(paths.models.join(&d.name), paths.models.join(format!("{}.part", d.name))).await;
                }
                for (name, _) in notes {
                    let _ = tokio::fs::remove_file(paths.models.join(name)).await;
                }
                return Err(io_err(e));
            }
            done.push(f);
        }
        Ok(())
    }

    /// Downloads `f` into `part`, continuing a partial file, and checks its size and SHA-256. A failure of the network or of
    /// the disk keeps the file for the next try; a wrong hash or size deletes it. `offset`: bytes of the earlier files.
    pub(super) async fn fetch_resume(&self, id: &str, f: &PartSpec, part: &Path, cancel: &AtomicBool, offset: u64) -> Result<(), String> {
        let client = self.hf_client();
        let mut have = tokio::fs::metadata(part).await.map(|m| m.len()).unwrap_or(0);
        if have > f.size {
            let _ = tokio::fs::remove_file(part).await;
            have = 0;
        }
        let mut hasher = Sha256::new();
        if have > 0 {
            // what is already there is hashed again, so the final hash covers the whole file
            let mut file = tokio::fs::File::open(part).await.map_err(io_err)?;
            let mut buf = vec![0u8; 1 << 20];
            let mut read = 0u64;
            while read < have {
                if cancel.load(Ordering::Relaxed) {
                    return Err(coded("err_cancelled", &[], "cancelled"));
                }
                let k = file.read(&mut buf).await.map_err(io_err)?;
                if k == 0 {
                    break;
                }
                hasher.update(&buf[..k]);
                read += k as u64;
                self.update(id, |p| p.done = offset + read);
            }
            have = read;
        }
        let mut written = 0u64;
        if have < f.size {
            let mut attempt = 0;
            let (resp, append) = loop {
                attempt += 1;
                let mut req = client.get(&f.url);
                if have > 0 {
                    req = req.header("Range", format!("bytes={have}-"));
                }
                let resp = crate::netfail::within(&f.url, req.send()).await?.map_err(|e| net_err(&f.url, e))?;
                let resp = crate::netfail::screen(&f.url, resp)?;
                let st = resp.status().as_u16();
                if have > 0 && st == 206 {
                    if content_range_start(&resp) == Some(have) {
                        break (resp, true);
                    }
                    // a range that does not start where asked: use none of it
                    have = 0;
                    hasher = Sha256::new();
                    if attempt < 3 {
                        continue;
                    }
                }
                if have > 0 && (st == 200 || st == 416) && attempt < 3 {
                    // the server does not resume (or the partial file is not usable): start this file again
                    have = 0;
                    hasher = Sha256::new();
                    if st == 416 {
                        continue;
                    }
                }
                let resp = resp.error_for_status().map_err(|e| coded("err_server_error", &[&e.to_string()], format!("the server answered with an error: {e}")))?;
                if resp.status().as_u16() == 206 && have == 0 {
                    // a partial answer to a request without Range: not what was asked
                    return Err(coded("err_server_error", &["206"], "the server answered with an error: unexpected partial content"));
                }
                break (resp, false);
            };
            let mut file = if append {
                tokio::fs::OpenOptions::new().append(true).open(part).await.map_err(io_err)?
            } else {
                tokio::fs::File::create(part).await.map_err(io_err)?
            };
            let start = if append { have } else { 0 };
            let mut stream = resp.bytes_stream();
            let mut stream_err: Option<String> = None;
            loop {
                // a second guard besides the client's read timeout: no chunk in STALL_SECS is a stalled connection
                let chunk = match crate::netfail::within(&f.url, stream.next()).await {
                    Ok(Some(chunk)) => chunk,
                    Ok(None) => break,
                    Err(e) => {
                        stream_err = Some(e); // the `.part` is kept: the next try continues from here
                        break;
                    }
                };
                if cancel.load(Ordering::Relaxed) {
                    return Err(coded("err_cancelled", &[], "cancelled"));
                }
                let c = match chunk {
                    Ok(c) => c,
                    Err(e) => {
                        // keep what arrived: the next try continues from here
                        stream_err = Some(crate::netfail::from_stream(&f.url, &e));
                        break;
                    }
                };
                written += c.len() as u64;
                if start + written > f.size {
                    drop(file);
                    let _ = tokio::fs::remove_file(part).await;
                    return Err(coded("err_dl_size", &[&f.name], format!("{} is larger than the size announced; it was discarded.", f.name)));
                }
                hasher.update(&c);
                file.write_all(&c).await.map_err(io_err)?;
                self.update(id, |p| p.done = offset + start + written);
            }
            file.flush().await.map_err(io_err)?;
            drop(file);
            if let Some(e) = stream_err {
                return Err(e);
            }
            have = start + written;
        }
        if have != f.size {
            // the connection ended early: the file stays, the next try continues from here
            return Err(coded("err_dl_short", &[&f.name], format!("The download of {} ended before the file was complete. Try again to continue.", f.name)));
        }
        let got = hex(&hasher.finalize());
        if !got.eq_ignore_ascii_case(&f.sha256) {
            let _ = tokio::fs::remove_file(part).await;
            return Err(coded("err_sha", &[&f.sha256, &got], format!("SHA-256 does not match (expected {}, got {got}). File discarded.", f.sha256)));
        }
        self.update(id, |p| p.done = offset + f.size);
        Ok(())
    }
}
