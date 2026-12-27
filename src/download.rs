//! Downloads iniciados pela interface: modelos do catálogo e o motor (llama.cpp).
//! Tudo é verificado por SHA-256 antes de ser aceito:
//!  - modelos: hash embutido no catálogo (lido do Hugging Face);
//!  - motor: campo `digest` do asset no release oficial do GitHub (ggml-org/llama.cpp).
//! O motor é só extraído (nunca executado aqui); quem o executa é o botão "Iniciar".

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use serde::Serialize;
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;

use crate::{catalog::CatalogEntry, config::Paths, errcode::coded};

/// The llama.cpp build the app downloads: PINNED to the last one compared with the own engine for this version of Buriti (owner, 2026-12-20; D438).
/// Moving it needs the comparisons again and the CI manifest (`tools/llama-cpp-ci-manifest.txt`).
pub(crate) const LLAMA_TAG: &str = "b13683";
pub(crate) const RELEASES_URL: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b13683";
/// b13683 publishes no Intel Mac package: this is the last compared build that has one.
pub(crate) const LLAMA_TAG_MAC_X64: &str = "b12606";
pub(crate) const RELEASES_URL_MAC_X64: &str = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/b12606";

/// Where the release of this asset is asked for.
pub(crate) fn releases_url_for(suffix: &str) -> &'static str {
    if suffix == "bin-macos-x64.tar.gz" { RELEASES_URL_MAC_X64 } else { RELEASES_URL }
}

/// The GitHub answer for one tag is one release object; the list endpoint (and the test servers) answer with an array.
pub(crate) fn release_list(v: serde_json::Value) -> Vec<serde_json::Value> {
    match v {
        serde_json::Value::Array(a) => a,
        one => vec![one],
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;

    #[test]
    fn the_llama_cpp_download_is_pinned_to_the_compared_build() {
        assert_eq!(LLAMA_TAG, "b13683", "moving the pin needs the comparisons again and the CI manifest");
        assert!(RELEASES_URL.ends_with(&format!("/releases/tags/{LLAMA_TAG}")));
        assert!(RELEASES_URL_MAC_X64.ends_with(&format!("/releases/tags/{LLAMA_TAG_MAC_X64}")));
        assert_eq!(releases_url_for("bin-win-cpu-x64.zip"), RELEASES_URL);
        assert_eq!(releases_url_for("bin-macos-arm64.tar.gz"), RELEASES_URL);
        assert_eq!(releases_url_for("bin-macos-x64.tar.gz"), RELEASES_URL_MAC_X64);
        assert_eq!(cuda::CUDA_RELEASES_URL, RELEASES_URL, "the CUDA package is the same build");
        let ci = include_str!("../tools/llama-cpp-ci-manifest.txt");
        assert!(ci.lines().any(|l| l.trim() == format!("tag {LLAMA_TAG}")), "the CI compares with the build the app installs");
    }

    /// SUP-05: the whisper.cpp package is asked for by its tag, never "the newest one".
    #[test]
    fn a40_net_the_whisper_download_is_pinned_to_the_reviewed_build() {
        assert_eq!(WHISPER_TAG, "b5907", "moving the pin needs a new review of the package and the comparison with the own engine");
        assert!(WHISPER_RELEASES_URL.ends_with(&format!("/releases/tags/{WHISPER_TAG}")), "{WHISPER_RELEASES_URL}");
        assert!(!WHISPER_RELEASES_URL.contains("per_page") && !WHISPER_RELEASES_URL.ends_with("/releases"));
        assert!(WHISPER_RELEASES_URL.starts_with("https://api.github.com/repos/ggml-org/whisper.cpp/"));
        // the answer for one tag is one object: it reads like a list of one, and a build that is not the pinned one is not picked from a list of one
        let one = serde_json::json!({ "tag_name": WHISPER_TAG, "assets": [{ "name": "a.zip", "browser_download_url": "https://github.com/ggml-org/whisper.cpp/x", "digest": format!("sha256:{}", "a".repeat(64)) }] });
        let got = pick_whisper_release(&release_list(one), "a.zip").expect("the pinned release is read");
        assert_eq!(got.0, WHISPER_TAG);
    }

    /// NET-12: the redirect rule of the generic download client (https, a site of the list, default port, no user name).
    /// Plants `BURITI_PLANT_A40_NET`: 2 lets plain http through, 3 lets an unknown site through.
    #[test]
    fn a40_net_a_download_redirect_goes_only_to_the_sites_of_the_list() {
        let u = |s: &str| reqwest::Url::parse(s).unwrap();
        for ok in [
            "https://github.com/ggml-org/llama.cpp/releases/download/b1/x.zip",
            "https://release-assets.githubusercontent.com/x",
            "https://objects.githubusercontent.com/x",
            "https://cdn-lfs.hf.co/x",
            "https://cas-bridge.xethub.hf.co/x",
            "https://huggingface.co/x",
        ] {
            assert!(redirect_allowed(&u(ok), None), "{ok}");
        }
        for bad in [
            "http://github.com/x",
            "http://cdn-lfs.hf.co/x",
            "https://evil.example/x",
            "https://github.com.evil.example/x",
            "https://githubusercontent.com.evil.example/x",
            "https://user:pw\u{40}github.com/x",
            "https://github.com:8443/x",
            "ftp://github.com/x",
        ] {
            assert!(!redirect_allowed(&u(bad), None), "{bad}");
        }
        // the fake server of the tests (loopback, `BURITI_HF_BASE`) is the one other place a redirect may go
        let t = u("http://127.0.0.1:4555");
        assert!(redirect_allowed(&u("http://127.0.0.1:4555/f"), Some(&t)));
        assert!(!redirect_allowed(&u("http://127.0.0.1:4556/f"), Some(&t)));
        assert!(!redirect_allowed(&u("http://127.0.0.1:4555/f"), None));
    }

    #[test]
    fn one_release_and_a_list_of_releases_read_the_same() {
        let one = serde_json::json!({ "tag_name": "b1" });
        assert_eq!(release_list(one.clone()), vec![one.clone()]);
        assert_eq!(release_list(serde_json::json!([one.clone()])), vec![one]);
    }

    /// DEP-01 (plant `BURITI_PLANT_A39_ENG=9`): an archive cannot give an extracted file setuid, setgid or the sticky bit.
    #[test]
    fn a39_the_mode_of_an_archive_entry_keeps_only_the_permission_bits() {
        assert_eq!(safe_unix_mode(0o4755), 0o755, "setuid dropped");
        assert_eq!(safe_unix_mode(0o2755), 0o755, "setgid dropped");
        assert_eq!(safe_unix_mode(0o1777), 0o777, "sticky dropped");
        assert_eq!(safe_unix_mode(0o7777), 0o777);
        assert_eq!(safe_unix_mode(0o100644), 0o644, "file type bits are not permissions");
        assert_eq!(safe_unix_mode(0o750), 0o750, "an ordinary mode is kept (the server must stay executable)");
    }

    /// PARSE-12: a small package that unpacks to a huge one is stopped, and an ordinary one is not touched by the limit.
    #[test]
    fn a63_a_package_that_unpacks_to_too_much_is_stopped() {
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("buriti-a63-unpack-{}", crate::history::HistoryStore::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let big = vec![0u8; 300_000];
        // tar.gz
        let mut b = tar::Builder::new(Vec::new());
        let mut h = tar::Header::new_gnu();
        h.set_size(big.len() as u64);
        h.set_mode(0o644);
        b.append_data(&mut h, "pkg/a.bin", &big[..]).unwrap();
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(&b.into_inner().unwrap()).unwrap();
        let tgz = dir.join("p.tar.gz");
        std::fs::write(&tgz, enc.finish().unwrap()).unwrap();
        assert!(extract_tar_gz_capped(&tgz, &dir.join("t1"), 200_000).is_err());
        extract_tar_gz_capped(&tgz, &dir.join("t2"), 1_000_000).unwrap();
        assert_eq!(std::fs::metadata(dir.join("t2").join("pkg").join("a.bin")).unwrap().len(), 300_000);
        // zip: the limit counts all the files together
        let zp = dir.join("p.zip");
        let mut z = zip::ZipWriter::new(std::fs::File::create(&zp).unwrap());
        for n in ["a.bin", "b.bin"] {
            z.start_file(n, zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(&big).unwrap();
        }
        z.finish().unwrap();
        for d in ["z1", "z2"] {
            std::fs::create_dir_all(dir.join(d)).unwrap();
        }
        assert!(extract_zip_capped(&zp, &dir.join("z1"), 400_000).is_err());
        extract_zip_capped(&zp, &dir.join("z2"), 700_000).unwrap();
        assert_eq!(std::fs::metadata(dir.join("z2").join("b.bin")).unwrap().len(), 300_000);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The same through a real tar.gz, Unix only (Windows has no such bits).
    #[cfg(unix)]
    #[test]
    fn a39_a_tar_gz_with_a_setuid_file_is_extracted_without_the_bit() {
        use std::{io::Write, os::unix::fs::PermissionsExt};
        let mut b = tar::Builder::new(Vec::new());
        let mut h = tar::Header::new_gnu();
        h.set_size(3);
        h.set_mode(0o4755);
        b.append_data(&mut h, "pkg/llama-server", &b"abc"[..]).unwrap();
        let tar_bytes = b.into_inner().unwrap();
        let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        enc.write_all(&tar_bytes).unwrap();
        let gz = enc.finish().unwrap();
        let dir = std::env::temp_dir().join(format!("buriti-a39-tar-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let archive = dir.join("p.tar.gz");
        std::fs::write(&archive, gz).unwrap();
        let out = dir.join("out");
        std::fs::create_dir_all(&out).unwrap();
        extract_tar_gz(&archive, &out).unwrap();
        let mode = std::fs::metadata(out.join("pkg").join("llama-server")).unwrap().permissions().mode() & 0o7777;
        assert_eq!(mode & 0o7000, 0, "no setuid, setgid or sticky bit: {mode:o}");
        assert_ne!(mode & 0o100, 0, "still executable by its owner: {mode:o}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// NET-12: may a download of the generic client (packages of llama.cpp, CUDA and whisper.cpp, catalog models) follow a redirect to `url`?
/// https only, a site of `netfail::HOSTS` (the one list of the places Buriti talks to), the default port, no user name. `test`: the
/// origin of the fake server of the tests (`hf::test_origin`, loopback only).
pub(crate) fn redirect_allowed(url: &reqwest::Url, test: Option<&reqwest::Url>) -> bool {
    if let Some(t) = test {
        if url.scheme() == t.scheme() && url.host_str() == t.host_str() && url.port_or_known_default() == t.port_or_known_default() {
            return true;
        }
    }
    let https = url.scheme() == "https" || crate::server::a40_plant(2);
    let known = url.host_str().is_some_and(crate::netfail::known_host) || crate::server::a40_plant(3);
    https && known && url.username().is_empty() && url.password().is_none() && matches!(url.port(), None | Some(443))
}

#[derive(Serialize, Clone)]
pub struct Progress {
    pub id: String,
    /// "model" | "engine"
    pub kind: &'static str,
    /// "running" | "done" | "error"
    pub state: &'static str,
    pub done: u64,
    pub total: u64,
    pub message: Option<String>,
    /// extra facts of some kinds (quantize: output name, tensor n of m, final size, warnings)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<serde_json::Value>,
}

pub struct Downloads {
    items: Mutex<HashMap<String, (Progress, Arc<AtomicBool>)>>,
    /// client of the downloads of the llama.cpp, CUDA and Whisper packages and of the catalog; rebuilt when the network
    /// options change (D138: `netcfg`)
    http: Mutex<(u64, reqwest::Client)>,
    /// free bytes of the disk of a folder (`None` = unknown); a field so tests can fake it
    free_space: Mutex<Arc<dyn Fn(&Path) -> Option<u64> + Send + Sync>>,
    /// client of the Hugging Face downloads (split models, models added by address, D131): follows redirects only to the
    /// hosts of `crate::hf::url_allowed`, never to another scheme
    hf_http: Mutex<(u64, reqwest::Client)>,
}

/// `f`, or the "cancelled" error as soon as the person cancels (a piece of a file can take a while to come).
async fn or_cancel<T>(cancel: &AtomicBool, f: impl std::future::Future<Output = T>) -> Result<T, String> {
    let flag = async {
        while !cancel.load(Ordering::Relaxed) {
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    };
    tokio::select! {
        biased;
        v = f => Ok(v),
        _ = flag => Err(coded("err_cancelled", &[], "cancelled")),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

impl Downloads {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            items: Mutex::new(HashMap::new()),
            free_space: Mutex::new(Arc::new(quantize_job::free_disk_space)),
            hf_http: Mutex::new((crate::netcfg::generation(), crate::hf::client())),
            http: Mutex::new((crate::netcfg::generation(), Self::new_http())),
        })
    }

    fn new_http() -> reqwest::Client {
        crate::netcfg::client(|| {
            let test = crate::hf::test_origin();
            reqwest::Client::builder()
                .user_agent("buriti")
                .connect_timeout(Duration::from_secs(15))
                .read_timeout(Duration::from_secs(60))
                .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                    if attempt.previous().len() >= 10 {
                        attempt.error("too many redirects")
                    } else if redirect_allowed(attempt.url(), test.as_ref()) {
                        attempt.follow()
                    } else {
                        attempt.error("redirect to an address that is not allowed")
                    }
                }))
        })
    }

    /// The downloading client, rebuilt when the network options (certificates, proxy) changed since it was made.
    pub(crate) fn http(&self) -> reqwest::Client {
        let g = crate::netcfg::generation();
        let mut h = self.http.lock().unwrap();
        if h.0 != g {
            *h = (g, Self::new_http());
        }
        h.1.clone()
    }

    /// Same for the Hugging Face client (a client set by a test is never replaced).
    pub(crate) fn hf_client(&self) -> reqwest::Client {
        let g = crate::netcfg::generation();
        let mut h = self.hf_http.lock().unwrap();
        if h.0 != g && h.0 != u64::MAX {
            *h = (g, crate::hf::client());
        }
        h.1.clone()
    }

    pub fn list(&self) -> Vec<Progress> {
        self.items.lock().unwrap().values().map(|(p, _)| p.clone()).collect()
    }

    pub fn cancel(&self, id: &str) {
        if let Some((_, flag)) = self.items.lock().unwrap().get(id) {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn begin(&self, id: &str, kind: &'static str, total: u64) -> Result<Arc<AtomicBool>, String> {
        let mut m = self.items.lock().unwrap();
        if matches!(m.get(id), Some((p, _)) if p.state == "running") {
            return Err(coded("err_in_progress", &[], "Already in progress."));
        }
        let flag = Arc::new(AtomicBool::new(false));
        m.insert(
            id.to_string(),
            (Progress { id: id.to_string(), kind, state: "running", done: 0, total, message: None, detail: None }, flag.clone()),
        );
        Ok(flag)
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut Progress)) {
        if let Some((p, _)) = self.items.lock().unwrap().get_mut(id) {
            f(p);
        }
    }

    fn finish(&self, id: &str, res: Result<(), String>) {
        self.update(id, |p| match res {
            Ok(()) => {
                p.state = "done";
                p.message = None;
            }
            Err(e) => {
                p.state = "error";
                p.message = Some(e);
            }
        });
    }

    // ---------------------------------------------------------------- modelos

    pub fn start_model(self: &Arc<Self>, paths: Paths, e: &'static CatalogEntry) -> Result<(), String> {
        // a split model (D131): all the shards (and the mmproj) in one job, each verified by its own SHA-256
        if let Some(parts) = crate::catalog::parts_for(e.id) {
            let mm = crate::catalog::mmproj_for(e.id).map(|m| (m, crate::catalog::mmproj_file(e)));
            return self.start_files(paths, e.id.to_string(), "model", parts::specs_for_catalog(parts, mm), Vec::new());
        }
        // modelos com visão: o mmproj é baixado logo depois do modelo, com o mesmo id de progresso e a mesma conferência de SHA-256
        let mm = crate::catalog::mmproj_for(e.id);
        let cancel = self.begin(e.id, "model", e.size + mm.map_or(0, |m| m.size))?;
        let this = self.clone();
        tokio::spawn(async move {
            let dest = paths.models.join(e.file);
            let part = paths.models.join(format!("{}.part", e.file));
            let res = async {
                this.fetch_max(e.id, e.url, &part, e.sha256, &cancel, 0, mm.map_or(0, |m| m.size), e.size).await?;
                if let Some(m) = mm {
                    let mm_dest = paths.models.join(crate::catalog::mmproj_file(e));
                    let mm_part = paths.models.join(format!("{}.part", crate::catalog::mmproj_file(e)));
                    let r = this.fetch_max(e.id, m.url, &mm_part, m.sha256, &cancel, e.size, 0, m.size).await;
                    if r.is_err() {
                        let _ = tokio::fs::remove_file(&mm_part).await;
                    }
                    r?;
                    tokio::fs::rename(&mm_part, &mm_dest).await.map_err(|x| x.to_string())?;
                }
                tokio::fs::rename(&part, &dest).await.map_err(|x| x.to_string())
            }
            .await;
            if res.is_err() {
                let _ = tokio::fs::remove_file(&part).await;
            }
            this.finish(e.id, res);
        });
        Ok(())
    }

    /// GET of a GitHub release list: a failure names the host and the kind (D147); a block page is told apart.
    pub(crate) async fn github_get(&self, url: &str) -> Result<reqwest::Response, String> {
        let resp = self.http().get(url).header("Accept", "application/vnd.github+json").send().await.map_err(|e| crate::netfail::from_reqwest(url, &e))?;
        crate::netfail::screen(url, resp)
    }

    /// Baixa `url` para `dest` em streaming, calculando o SHA-256 no caminho.
    /// `offset`: bytes já baixados de arquivos anteriores do mesmo item; `extra`: bytes dos arquivos seguintes (só para o total).
    async fn fetch(&self, id: &str, url: &str, dest: &Path, expect_sha: &str, cancel: &AtomicBool, offset: u64, extra: u64) -> Result<(), String> {
        self.fetch_max(id, url, dest, expect_sha, cancel, offset, extra, 0).await
    }

    /// `fetch` with the size the file is known to have (`max`, 0 = not known: then the length the server announced is the limit, when it announced
    /// one). NET-12: a body that goes past the limit stops the download and the partial file is deleted, so a hostile server cannot fill the disk
    /// before the hash is checked.
    async fn fetch_max(&self, id: &str, url: &str, dest: &Path, expect_sha: &str, cancel: &AtomicBool, offset: u64, extra: u64, max: u64) -> Result<(), String> {
        let resp = crate::netfail::within(url, self.http().get(url).send()).await?.map_err(|e| crate::netfail::from_reqwest(url, &e))?;
        let resp = crate::netfail::screen(url, resp)?;
        let resp = resp
            .error_for_status()
            .map_err(|e| coded("err_server_error", &[&e.to_string()], format!("the server answered with an error: {e}")))?;
        let limit = if max > 0 { Some(max) } else { resp.content_length() };
        if let Some(len) = resp.content_length() {
            self.update(id, |p| p.total = offset + len + extra);
        }
        let mut file = tokio::fs::File::create(dest).await.map_err(|e| e.to_string())?;
        let mut hasher = Sha256::new();
        let size = if max > 0 { max } else { resp.content_length().unwrap_or(0) };
        // the bytes in order, over one or several connections; it has the stall guard inside
        let mut body = ranges::Body::new(ranges::Plan::from_env(), self.http(), url, resp, 0, size);
        let mut done = 0u64;
        loop {
            let Some(chunk) = or_cancel(cancel, body.next()).await? else { break };
            if cancel.load(Ordering::Relaxed) {
                return Err(coded("err_cancelled", &[], "cancelled"));
            }
            let c = chunk?;
            hasher.update(&c);
            file.write_all(&c).await.map_err(|e| e.to_string())?;
            done += c.len() as u64;
            if limit.is_some_and(|l| done > l) && !crate::server::a40_plant(1) {
                drop(file);
                let _ = tokio::fs::remove_file(dest).await;
                let name = dest.file_name().map(|n| n.to_string_lossy().trim_end_matches(".part").to_string()).unwrap_or_default();
                return Err(coded("err_dl_size", &[&name], format!("{name} is larger than the size announced; it was discarded.")));
            }
            self.update(id, |p| p.done = offset + done + body.ahead());
        }
        file.flush().await.map_err(|e| e.to_string())?;
        drop(file);
        let got = hex(&hasher.finalize());
        if !got.eq_ignore_ascii_case(expect_sha) {
            return Err(coded("err_sha", &[expect_sha, &got], format!("SHA-256 does not match (expected {expect_sha}, got {got}). File discarded.")));
        }
        Ok(())
    }

    // ------------------------------------------------------------------ motor

    pub fn start_engine(self: &Arc<Self>, paths: Paths, backend: String) -> Result<(), String> {
        if backend == "cuda" {
            return self.start_cuda(paths, 12); // D133: the interface picks the version through /engine/cuda/download
        }
        let suffix = engine_asset_suffix(&backend)?;
        let cancel = self.begin("engine", "engine", 0)?;
        let this = self.clone();
        tokio::spawn(async move {
            let res = this.engine_job(&paths, suffix, &cancel).await;
            this.finish("engine", res);
        });
        Ok(())
    }

    async fn engine_job(&self, paths: &Paths, suffix: &'static str, cancel: &AtomicBool) -> Result<(), String> {
        // one pinned release, asked for by its tag (all of them are "pre-release", so /latest would not serve anyway)
        let release: serde_json::Value = self
            .github_get(releases_url_for(suffix))
            .await?
            .error_for_status()
            .map_err(|e| coded("err_github_resp", &[&e.to_string()], format!("GitHub answered with an error: {e}")))?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        let releases = release_list(release);

        let mut found: Option<(String, String, String)> = None; // (nome, url, sha256)
        'outer: for r in &releases {
            if r["draft"].as_bool() == Some(true) {
                continue;
            }
            for a in r["assets"].as_array().into_iter().flatten() {
                let name = a["name"].as_str().unwrap_or("");
                if name.starts_with("llama-") && name.ends_with(suffix) {
                    let url = a["browser_download_url"].as_str().unwrap_or("");
                    let digest = a["digest"].as_str().unwrap_or("");
                    if let (true, Some(sha)) = (!url.is_empty(), digest.strip_prefix("sha256:")) {
                        found = Some((name.to_string(), url.to_string(), sha.to_string()));
                        break 'outer;
                    }
                }
            }
        }
        let (name, url, sha) = found.ok_or_else(|| {
            coded("err_no_release", &[suffix], format!("The llama.cpp release this version of Buriti uses has no '{suffix}' with a SHA-256 hash. Download it manually from github.com/ggml-org/llama.cpp/releases"))
        })?;
        if !url.starts_with("https://github.com/ggml-org/llama.cpp/") {
            return Err(coded("err_bad_url", &[], "Unexpected download URL; aborted."));
        }

        let archive = paths.engine_dir.join(format!("{name}.part"));
        let res = self.fetch("engine", &url, &archive, &sha, cancel, 0, 0).await;
        if let Err(e) = res {
            let _ = tokio::fs::remove_file(&archive).await;
            return Err(e);
        }

        let dest = paths.engine_dir.clone();
        let arc = archive.clone();
        let is_zip = name.ends_with(".zip");
        let ex = tokio::task::spawn_blocking(move || if is_zip { extract_zip(&arc, &dest) } else { extract_tar_gz(&arc, &dest) })
            .await
            .map_err(|e| e.to_string())?;
        let _ = tokio::fs::remove_file(&archive).await;
        ex?;

        if !paths.engine_binary().is_file() {
            return Err(coded("err_no_server_pkg", &[], "Extracted, but llama-server was not found in the package."));
        }
        // SUP-02: the hash of every executable and library of the package, kept beside the package folder; checked before every start
        let root = paths.engine_dir.clone();
        tokio::task::spawn_blocking(move || crate::engine::integrity::record(&root)).await.map_err(|e| e.to_string())??;
        Ok(())
    }
}

/// Sufixo do asset do llama.cpp para este sistema. `backend`: "cpu" ou "vulkan".
pub(crate) fn engine_asset_suffix(backend: &str) -> Result<&'static str, String> {
    let gpu = match backend {
        "cpu" => false,
        "vulkan" => true,
        _ => return Err(coded("err_bad_backend", &[], "invalid backend")),
    };
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    Ok(match (os, arch, gpu) {
        ("windows", "x86_64", false) => "bin-win-cpu-x64.zip",
        ("windows", "x86_64", true) => "bin-win-vulkan-x64.zip",
        ("windows", "aarch64", false) => "bin-win-cpu-arm64.zip",
        ("windows", "aarch64", true) => "bin-win-vulkan-arm64.zip",
        ("linux", "x86_64", false) => "bin-ubuntu-x64.tar.gz",
        ("linux", "x86_64", true) => "bin-ubuntu-vulkan-x64.tar.gz",
        ("linux", "aarch64", false) => "bin-ubuntu-arm64.tar.gz",
        ("linux", "aarch64", true) => "bin-ubuntu-vulkan-arm64.tar.gz",
        ("macos", "aarch64", _) => "bin-macos-arm64.tar.gz", // Metal já incluso
        ("macos", "x86_64", _) => "bin-macos-x64.tar.gz",
        _ => return Err(coded("err_no_auto_dl", &[&format!("{os}/{arch}")], format!("No automatic download for {os}/{arch}. Download it manually."))),
    })
}

/// Most bytes one package may unpack to (PARSE-12). The largest one of today, the CUDA libraries, is about 1.5 GB unpacked.
const MAX_UNPACKED: u64 = 8 << 30;

/// Reads `inner` and fails, instead of ending early, after `left` bytes.
struct Capped<R> {
    inner: R,
    left: u64,
}

impl<R: std::io::Read> std::io::Read for Capped<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n as u64 > self.left && !crate::hardening::plant_a63(17) {
            return Err(std::io::Error::other("the package unpacks to more data than any real one"));
        }
        self.left = self.left.saturating_sub(n as u64);
        Ok(n)
    }
}

fn extract_zip(archive: &Path, dest: &Path) -> Result<(), String> {
    extract_zip_capped(archive, dest, MAX_UNPACKED)
}

fn extract_zip_capped(archive: &Path, dest: &Path, cap: u64) -> Result<(), String> {
    let mut left = cap;
    let f = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let mut z = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
    for i in 0..z.len() {
        let mut entry = z.by_index(i).map_err(|e| e.to_string())?;
        // enclosed_name rejeita caminhos com ".." / absolutos (zip-slip)
        let Some(rel) = entry.enclosed_name() else { continue };
        let out: PathBuf = dest.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
            continue;
        }
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p).map_err(|e| e.to_string())?;
        }
        let mut o = std::fs::File::create(&out).map_err(|e| e.to_string())?;
        left -= std::io::copy(&mut Capped { inner: &mut entry, left }, &mut o).map_err(|e| e.to_string())?.min(left);
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(safe_unix_mode(mode)));
        }
    }
    Ok(())
}

/// DEP-01: the mode an archive entry may give an extracted file. Only the nine permission bits: no setuid, no setgid, no sticky bit
/// (a file of a package must never run with another user's rights, whatever the archive says).
#[allow(dead_code)] // only called on Unix; the test runs everywhere
pub(crate) fn safe_unix_mode(mode: u32) -> u32 {
    if crate::engine::child_auth::a39_plant(9) {
        return mode; // planted: the mode of the archive is applied as it is
    }
    mode & 0o777
}

/// DEP-01: after a tar is unpacked, no file or folder under `dest` keeps a setuid, setgid or sticky bit (the tar crate applies the mode of
/// the entry; this makes sure of it for every version of it). Does nothing on Windows.
#[cfg(unix)]
fn mask_modes_under(dir: &Path, depth: u8) {
    use std::os::unix::fs::PermissionsExt;
    if depth == 0 {
        return;
    }
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let p = e.path();
        let Ok(meta) = std::fs::symlink_metadata(&p) else { continue };
        if meta.file_type().is_symlink() {
            continue;
        }
        let mode = meta.permissions().mode();
        if safe_unix_mode(mode) != mode & 0o7777 {
            let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(safe_unix_mode(mode)));
        }
        if meta.is_dir() {
            mask_modes_under(&p, depth - 1);
        }
    }
}

fn extract_tar_gz(archive: &Path, dest: &Path) -> Result<(), String> {
    extract_tar_gz_capped(archive, dest, MAX_UNPACKED)
}

fn extract_tar_gz_capped(archive: &Path, dest: &Path, cap: u64) -> Result<(), String> {
    let f = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    tar::Archive::new(Capped { inner: flate2::read::GzDecoder::new(f), left: cap }).unpack(dest).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    mask_modes_under(dest, 8);
    Ok(())
}

// ------------------------------------------------------------------ whisper.cpp (D122)

/// SUP-05: the whisper.cpp build the app downloads is PINNED to the one that was reviewed and compared (the `whisper-server` of release b5907),
/// like `LLAMA_TAG`. Moving it needs a new review of the package and the comparison with the own Whisper engine (`tools/compare-whisper.ps1`).
pub(crate) const WHISPER_TAG: &str = "b5907";
pub(crate) const WHISPER_RELEASES_URL: &str = "https://api.github.com/repos/ggml-org/whisper.cpp/releases/tags/b5907";
pub(crate) const WHISPER_URL_PREFIX: &str = "https://github.com/ggml-org/whisper.cpp/";
/// Progress id of the whisper.cpp package; models use `whisper:<id>`.
pub const WHISPER_ENGINE_ID: &str = "whisper-engine";

/// The number of a `bNNNN` tag (the `v1.x` releases of whisper.cpp carry no binaries).
fn build_number(tag: &str) -> Option<u64> {
    tag.strip_prefix('b')?.parse().ok()
}

/// The newest `bNNNN` release that has `asset` with a SHA-256 digest: (tag, url, sha256).
fn pick_whisper_release(releases: &[serde_json::Value], asset: &str) -> Option<(String, String, String)> {
    releases
        .iter()
        .filter(|r| r["draft"].as_bool() != Some(true))
        .filter_map(|r| {
            let n = build_number(r["tag_name"].as_str()?)?;
            let a = r["assets"].as_array()?.iter().find(|a| a["name"].as_str() == Some(asset))?;
            let url = a["browser_download_url"].as_str().filter(|u| !u.is_empty())?;
            let sha = a["digest"].as_str()?.strip_prefix("sha256:").filter(|s| s.len() == 64)?;
            Some((n, r["tag_name"].as_str()?.to_string(), url.to_string(), sha.to_string()))
        })
        .max_by_key(|x| x.0)
        .map(|(_, tag, url, sha)| (tag, url, sha))
}

impl Downloads {
    /// Downloads and extracts the whisper.cpp package (never runs anything of it).
    pub fn start_whisper_engine(self: &Arc<Self>, paths: Paths) -> Result<(), String> {
        self.start_whisper_engine_from(paths, WHISPER_RELEASES_URL.into(), WHISPER_URL_PREFIX.into())
    }

    /// Same, with the release list and the accepted download prefix given (tests point them at a local server).
    pub fn start_whisper_engine_from(self: &Arc<Self>, paths: Paths, releases_url: String, url_prefix: String) -> Result<(), String> {
        let os = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
        let asset = crate::whisper::this_asset().ok_or_else(|| coded("err_whisper_unsupported", &[&os], format!("whisper.cpp has no package for {os} (macOS and other systems are not offered).")))?;
        let cancel = self.begin(WHISPER_ENGINE_ID, "whisper-engine", 0)?;
        let this = self.clone();
        tokio::spawn(async move {
            let res = this.whisper_engine_job(&paths, asset, &releases_url, &url_prefix, &cancel).await;
            this.finish(WHISPER_ENGINE_ID, res);
        });
        Ok(())
    }

    async fn whisper_engine_job(&self, paths: &Paths, asset: &str, releases_url: &str, url_prefix: &str, cancel: &AtomicBool) -> Result<(), String> {
        // one pinned release, asked for by its tag (a list is still read, for the test servers)
        let release: serde_json::Value = self
            .github_get(releases_url)
            .await?
            .error_for_status()
            .map_err(|e| coded("err_github_resp", &[&e.to_string()], format!("GitHub answered with an error: {e}")))?
            .json()
            .await
            .map_err(|e| e.to_string())?;
        let releases = release_list(release);
        let (_tag, url, sha) = pick_whisper_release(&releases, asset)
            .ok_or_else(|| coded("err_whisper_no_release", &[asset], format!("No recent whisper.cpp release has '{asset}' with a SHA-256 hash. Download it manually from github.com/ggml-org/whisper.cpp/releases")))?;
        if !url.starts_with(url_prefix) {
            return Err(coded("err_bad_url", &[], "Unexpected download URL; aborted."));
        }
        let final_dir = paths.whisper_engine_dir();
        let stage = final_dir.with_file_name("whisper-engine.new");
        let _ = tokio::fs::remove_dir_all(&stage).await;
        tokio::fs::create_dir_all(&stage).await.map_err(|e| e.to_string())?;
        let archive = stage.with_file_name(format!("{asset}.part"));
        if let Err(e) = self.fetch(WHISPER_ENGINE_ID, &url, &archive, &sha, cancel, 0, 0).await {
            let _ = tokio::fs::remove_file(&archive).await;
            let _ = tokio::fs::remove_dir_all(&stage).await;
            return Err(e);
        }
        let (arc, dest, is_zip) = (archive.clone(), stage.clone(), asset.ends_with(".zip"));
        let ex = tokio::task::spawn_blocking(move || if is_zip { extract_zip(&arc, &dest) } else { extract_tar_gz(&arc, &dest) }).await.map_err(|e| e.to_string())?;
        let _ = tokio::fs::remove_file(&archive).await;
        if let Err(e) = ex {
            let _ = tokio::fs::remove_dir_all(&stage).await;
            return Err(e);
        }
        let name = if cfg!(windows) { "whisper-server.exe" } else { "whisper-server" };
        if crate::config::find_file_pub(&stage, name, 3).is_none() {
            let _ = tokio::fs::remove_dir_all(&stage).await;
            return Err(coded("err_whisper_no_server_pkg", &[], "Extracted, but whisper-server was not found in the package."));
        }
        // swap the new package in only when it is complete
        let _ = tokio::fs::remove_dir_all(&final_dir).await;
        tokio::fs::rename(&stage, &final_dir).await.map_err(|e| e.to_string())
    }

    /// Downloads one Whisper model; the SHA-256 of `models.rs` must match.
    pub fn start_whisper_model(self: &Arc<Self>, paths: Paths, m: &'static crate::whisper::models::WhisperModel) -> Result<(), String> {
        self.start_whisper_model_from(paths, m, m.url.to_string(), m.sha256.to_string())
    }

    /// Same, with the URL and the hash given (tests).
    pub fn start_whisper_model_from(self: &Arc<Self>, paths: Paths, m: &'static crate::whisper::models::WhisperModel, url: String, sha: String) -> Result<(), String> {
        let id = format!("whisper:{}", m.id);
        let cancel = self.begin(&id, "whisper-model", m.size)?;
        let this = self.clone();
        tokio::spawn(async move {
            let dir = paths.whisper_models_dir();
            let res = async {
                tokio::fs::create_dir_all(&dir).await.map_err(|e| e.to_string())?;
                let (dest, part) = (dir.join(m.file), dir.join(format!("{}.part", m.file)));
                let r = this.fetch_max(&id, &url, &part, &sha, &cancel, 0, 0, m.size).await;
                if r.is_err() {
                    let _ = tokio::fs::remove_file(&part).await;
                }
                r?;
                tokio::fs::rename(&part, &dest).await.map_err(|e| e.to_string())
            }
            .await;
            this.finish(&id, res);
        });
        Ok(())
    }
}

#[cfg(test)]
mod whisper_tests;

// The CUDA package of llama.cpp (D133)
pub mod cuda;

// models of several files: split GGUF and Hugging Face addresses (D131)
mod ranges;
pub mod parts;
pub use parts::PartSpec;
/// A judgement of a downloaded model folder (`hfmodel::arch::inspect`) run on the folder BEFORE it is renamed into place: an error
/// deletes the download.
pub type FolderCheck = Arc<dyn Fn(&Path) -> Result<(), String> + Send + Sync>;
#[cfg(test)]
mod parts_tests;

// whole-folder download of MLX models (MLX/HF project)
pub mod mlx_folder;

// "Make this model smaller" (D124)
pub mod quantize_job;
// the importance-matrix job lives with its feature (src/imatrix/job.rs) but needs the private job table of this module
#[path = "imatrix/job.rs"]
pub mod imatrix_job;
pub mod convert_job;
#[cfg(test)]
pub(crate) mod quantize_tests;

// which host failed and what kind of failure (D147)
#[cfg(test)]
mod netfail_tests;
// NET-12: a body past its size stops and is deleted
#[cfg(test)]
mod net12_tests;
