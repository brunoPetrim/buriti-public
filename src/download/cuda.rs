//! D133: the CUDA package of llama.cpp (Windows x64 and Ubuntu x64): the choice of release and CUDA version, the download of
//! the main package AND the separate CUDA runtime package (both with their SHA-256), the staging, the check of every
//! archive entry before anything is written, the atomic swap, and what to tell the user. Nothing downloaded is ever run here.

use super::*;
use crate::gpu::discovery::AdapterReport;
use serde_json::{json, Value};

/// Progress id of the CUDA package.
pub const CUDA_ENGINE_ID: &str = "cuda-engine";
pub const CUDA_RELEASES_URL: &str = crate::download::RELEASES_URL;
pub(crate) const URL_PREFIX: &str = "https://github.com/ggml-org/llama.cpp/";
/// The disk needed is this many times the size of the two archives (the archives, then the extracted files, then the old package).
const DISK_FACTOR: u64 = 3;
/// Limits against a hostile archive (the real ones are far below).
const MAX_ENTRIES: usize = 20_000;
const MAX_UNPACKED: u64 = 12 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Plat {
    Windows,
    Linux,
}

impl Plat {
    /// The CUDA package exists for x86-64 Windows and Ubuntu only.
    pub fn of(os: &str, arch: &str) -> Option<Plat> {
        match (os, arch) {
            ("windows", "x86_64") => Some(Plat::Windows),
            ("linux", "x86_64") => Some(Plat::Linux),
            _ => None,
        }
    }
    pub fn this() -> Option<Plat> {
        Plat::of(std::env::consts::OS, std::env::consts::ARCH)
    }
    fn server_name(self) -> &'static str {
        match self {
            Plat::Windows => "llama-server.exe",
            Plat::Linux => "llama-server",
        }
    }
    fn is_zip(self) -> bool {
        self == Plat::Windows
    }
    fn main_name(self, tag: &str, ver: &str) -> String {
        match self {
            Plat::Windows => format!("llama-{tag}-bin-win-cuda-{ver}-x64.zip"),
            Plat::Linux => format!("llama-{tag}-bin-ubuntu-cuda-{ver}-x64.tar.gz"),
        }
    }
    fn cudart_name(self, tag: &str, ver: &str) -> String {
        match self {
            // the Windows runtime zip carries no tag (the same file in every release)
            Plat::Windows => format!("cudart-llama-bin-win-cuda-{ver}-x64.zip"),
            Plat::Linux => format!("cudart-llama-{tag}-bin-ubuntu-cuda-{ver}-x64.tar.gz"),
        }
    }
    /// The CUDA versions the releases carry, by major version (what the interface says before the real list is known).
    pub fn label(self, major: u32) -> &'static str {
        match (self, major) {
            (Plat::Windows, 12) => "12.4",
            (Plat::Linux, 12) => "12.8",
            _ => "13.5",
        }
    }
    /// Minimum NVIDIA driver of that build (NVIDIA's CUDA release notes, table of driver versions; 13.x: minor-version
    /// compatibility starts at the R580 branch).
    pub fn min_driver(self, major: u32) -> f64 {
        match (self, major) {
            (Plat::Windows, 12) => 551.61,
            (Plat::Linux, 12) => 570.26,
            _ => 580.0,
        }
    }
}

// ------------------------------------------------------------------ the GPU

/// NVIDIA generation, as far as the name of the adapter says.
#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Gen {
    Unknown,
    /// Maxwell, Pascal, Volta and older: CUDA 13 dropped them, so only the older build can serve them.
    PreTuring,
    Turing,
    Ampere,
    Ada,
    Blackwell,
}

/// The generation from the adapter name (`NVIDIA GeForce RTX 3060 Laptop GPU`). Unknown names stay `Unknown`.
pub fn generation_of(name: &str) -> Gen {
    let n = format!(" {} ", name.to_ascii_lowercase());
    let has = |ps: &[&str]| ps.iter().any(|p| n.contains(p));
    if has(&["blackwell", "rtx 50", " b200", " b100", " gb10", " gb200"]) {
        Gen::Blackwell
    } else if has(&["rtx 40", " ada", " l40", " l4 "]) {
        Gen::Ada
    } else if has(&["rtx 30", " a100", " a40 ", " a30 ", " a10 ", " a16 ", " a2 ", "rtx a", "ampere"]) {
        Gen::Ampere
    } else if has(&["rtx 20", "gtx 16", "titan rtx", "quadro rtx", " t4 ", " t1000", " t600", " t400", "tesla t4"]) {
        Gen::Turing
    } else if has(&[
        "gtx 10", "gtx 9", "gtx 8", "gtx 7", "gtx 6", "gtx 5", "gtx 4", "titan x", "titan v", "titan black", " v100", " p100", " p40", " p4 ", " p6 ", "gt 1030", "geforce gt ", "geforce mx", "geforce 9", "geforce 8", "quadro p", "quadro m", "quadro k", "quadro gv", "tesla p", "tesla v", "tesla k", "tesla m",
    ]) {
        Gen::PreTuring
    } else {
        Gen::Unknown
    }
}

/// An NVIDIA GPU found by the existing adapter discovery (no `nvidia-smi`, nothing of NVIDIA is run).
#[derive(Clone, Debug, serde::Serialize)]
pub struct Nv {
    pub name: String,
    pub generation: Gen,
    /// The driver version when the adapter text carries it in a form that was recognised (`576.80`).
    pub driver: Option<f64>,
}

/// NVIDIA driver version from the adapter text: the Vulkan form `576.80` (or `576.80.01`) and the DX12 form `32.0.15.7680`.
pub fn driver_of(info: &str) -> Option<f64> {
    let t = info.trim();
    let parts: Vec<&str> = t.split('.').collect();
    let num = |s: &str| s.parse::<u32>().ok();
    if parts.len() == 4 && parts.iter().all(|p| num(p).is_some()) {
        let (c, d) = (num(parts[2])?, num(parts[3])?);
        if d >= 1000 {
            return Some(((c % 10) * 100) as f64 + (d / 100) as f64 + (d % 100) as f64 / 100.0);
        }
    }
    let major = num(parts.first()?)?;
    if (300..1000).contains(&major) && parts.len() >= 2 {
        let minor = parts[1];
        if minor.len() == 2 && minor.chars().all(|c| c.is_ascii_digit()) {
            return format!("{major}.{minor}").parse().ok();
        }
    }
    None
}

/// The NVIDIA GPUs among the adapters (real ones only; the same card shows up once per backend).
pub fn nvidia_of(adapters: &[AdapterReport]) -> Vec<Nv> {
    let mut out: Vec<Nv> = Vec::new();
    for a in adapters.iter().filter(|a| a.vendor_id == 0x10DE && !a.software) {
        let drv = driver_of(&a.driver_info).or_else(|| driver_of(&a.driver));
        if let Some(e) = out.iter_mut().find(|e| e.name == a.name) {
            e.driver = e.driver.or(drv);
        } else {
            out.push(Nv { name: a.name.clone(), generation: generation_of(&a.name), driver: drv });
        }
    }
    out
}

/// What the interface should suggest: `(major, is_13_allowed)`. The older build (CUDA 12) runs on every NVIDIA generation
/// from Maxwell on (old ones through PTX, slower to start); CUDA 13 dropped everything before Turing. Only a Blackwell card on
/// Windows gets 13 by default: the Windows 12.4 build has no native code for it (the Ubuntu 12.8 build has).
pub fn recommend(plat: Plat, gpus: &[Nv]) -> (u32, bool) {
    let allow13 = !gpus.iter().any(|g| g.generation == Gen::PreTuring);
    let blackwell = gpus.iter().any(|g| g.generation == Gen::Blackwell);
    let major = if plat == Plat::Windows && blackwell && allow13 { 13 } else { 12 };
    (major, allow13)
}

/// The major CUDA version to download: "12", "13" or "auto" (the recommendation). 13 is refused when a pre-Turing NVIDIA GPU is present.
pub fn resolve_major(choice: &str, plat: Plat, gpus: &[Nv]) -> Result<u32, String> {
    let (rec, allow13) = recommend(plat, gpus);
    match choice.trim() {
        "12" => Ok(12),
        "13" if allow13 => Ok(13),
        "13" => Err(coded("err_cuda13_old_gpu", &[], "CUDA 13 does not support NVIDIA GPUs older than Turing (GTX 10 series, GTX 9 series, Titan V, V100 and older): choose the CUDA 12 package.")),
        _ => Ok(rec),
    }
}

// ------------------------------------------------------------------ the release

#[derive(Clone, Debug)]
pub struct Asset {
    pub name: String,
    pub url: String,
    pub sha: String,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct Pick {
    pub tag: String,
    /// `12.4`, `13.5`, ...
    pub version: String,
    pub main: Asset,
    pub cudart: Asset,
}

impl Pick {
    pub fn total(&self) -> u64 {
        self.main.size + self.cudart.size
    }
}

fn asset_of(r: &Value, name: &str) -> Option<Asset> {
    let a = r["assets"].as_array()?.iter().find(|a| a["name"].as_str() == Some(name))?;
    let url = a["browser_download_url"].as_str().filter(|u| !u.is_empty())?;
    let sha = a["digest"].as_str()?.strip_prefix("sha256:").filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))?;
    Some(Asset { name: name.to_string(), url: url.to_string(), sha: sha.to_ascii_lowercase(), size: a["size"].as_u64().unwrap_or(0) })
}

/// The CUDA versions (`12.4`, ...) whose main package is in this release for this system.
fn versions_of(r: &Value, plat: Plat, tag: &str) -> Vec<String> {
    let os = if plat == Plat::Windows { "win" } else { "ubuntu" };
    let ext = if plat.is_zip() { "zip" } else { "tar.gz" };
    let (pre, suf) = (format!("llama-{tag}-bin-{os}-cuda-"), format!("-x64.{ext}"));
    let mut v: Vec<String> = r["assets"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|a| a["name"].as_str())
        .filter_map(|n| n.strip_prefix(&pre)?.strip_suffix(&suf))
        .filter(|m| m.split_once('.').is_some_and(|(a, b)| !a.is_empty() && !b.is_empty() && a.bytes().chain(b.bytes()).all(|c| c.is_ascii_digit())))
        .map(str::to_string)
        .collect();
    let key = |s: &String| s.split_once('.').map(|(a, b)| (a.parse::<u32>().unwrap_or(0), b.parse::<u32>().unwrap_or(0))).unwrap_or((0, 0));
    v.sort_by_key(|s| std::cmp::Reverse(key(s)));
    v
}

/// The newest `bNNNN` release that has BOTH the main package and the CUDA runtime package of this major CUDA version, each with
/// a SHA-256 digest: nothing is picked when either is missing.
pub fn pick_release(releases: &[Value], plat: Plat, major: u32) -> Option<Pick> {
    releases
        .iter()
        .filter(|r| r["draft"].as_bool() != Some(true))
        .filter_map(|r| {
            let tag = r["tag_name"].as_str()?;
            let n = build_number(tag)?;
            for ver in versions_of(r, plat, tag) {
                if ver.split('.').next().and_then(|m| m.parse::<u32>().ok()) != Some(major) {
                    continue;
                }
                if let (Some(main), Some(cudart)) = (asset_of(r, &plat.main_name(tag, &ver)), asset_of(r, &plat.cudart_name(tag, &ver))) {
                    return Some((n, Pick { tag: tag.to_string(), version: ver, main, cudart }));
                }
            }
            None
        })
        .max_by_key(|x| x.0)
        .map(|x| x.1)
}

// ------------------------------------------------------------------ archives

/// Looks at every entry BEFORE anything is written: an absolute path, a `..`, a link that leaves the folder, too many entries
/// or too much data refuses the whole archive.
pub fn scan_archive(archive: &Path, zip: bool) -> Result<(), String> {
    let bad = |what: &str| coded("err_cuda_bad_archive", &[what], format!("The package has an unsafe entry ({what}); nothing was extracted."));
    let safe = |p: &Path| {
        !p.has_root() && p.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)) && !p.to_string_lossy().contains(':')
    };
    let f = std::fs::File::open(archive).map_err(|e| e.to_string())?;
    let (mut count, mut total) = (0usize, 0u64);
    if zip {
        let mut z = zip::ZipArchive::new(f).map_err(|e| e.to_string())?;
        for i in 0..z.len() {
            let e = z.by_index(i).map_err(|e| e.to_string())?;
            // zip 9: the name can be invalid (a non-UTF-8 name that cannot be read), which is an unsafe entry as well
            let raw = match e.name() {
                Ok(n) => n.replace('\\', "/"),
                Err(_) => return Err(bad("unreadable name")),
            };
            if !safe(Path::new(&raw)) || e.enclosed_name().is_none() {
                return Err(bad(&raw));
            }
            count += 1;
            total += e.size();
        }
    } else {
        let mut t = tar::Archive::new(flate2::read::GzDecoder::new(f));
        for e in t.entries().map_err(|e| e.to_string())? {
            let e = e.map_err(|e| e.to_string())?;
            let p = e.path().map_err(|e| e.to_string())?.into_owned();
            if !safe(&p) {
                return Err(bad(&p.to_string_lossy()));
            }
            if matches!(e.header().entry_type(), tar::EntryType::Symlink | tar::EntryType::Link) {
                let l = e.link_name().map_err(|e| e.to_string())?.map(|c| c.into_owned()).unwrap_or_default();
                if !safe(&l) {
                    return Err(bad(&l.to_string_lossy()));
                }
            }
            count += 1;
            total += e.size();
        }
    }
    if count > MAX_ENTRIES || total > MAX_UNPACKED {
        return Err(bad("too many entries or too much data"));
    }
    Ok(())
}

/// Every regular file under `dir` (depth-limited).
fn files_under(dir: &Path, depth: u8, out: &mut Vec<PathBuf>) {
    if depth == 0 {
        return;
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                files_under(&p, depth - 1, out);
            } else if p.is_file() {
                out.push(p);
            }
        }
    }
}

/// Is this file one of the CUDA runtime libraries (`cudart64_12.dll`, `libcudart.so.12`)?
fn is_cudart_file(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.starts_with("cudart64_") || n.starts_with("libcudart.so")
}

/// Copies the runtime libraries next to `llama-server` (where the loader looks); never replaces a file the main package has.
fn place_runtime(rt_stage: &Path, server_dir: &Path) -> Result<usize, String> {
    let mut files = Vec::new();
    files_under(rt_stage, 4, &mut files);
    let mut placed = 0;
    for f in files {
        let Some(name) = f.file_name() else { continue };
        let dest = server_dir.join(name);
        if dest.exists() {
            continue;
        }
        std::fs::copy(&f, &dest).map_err(|e| e.to_string())?;
        placed += 1;
    }
    Ok(placed)
}

/// Programs of the llama.cpp package that Buriti never starts and that talk to the network by themselves (`llama-connect`, `ggml-rpc-server`).
const UNNEEDED: [&str; 2] = ["llama-connect", "ggml-rpc-server"];

fn remove_unneeded(dir: &Path) {
    let mut files = Vec::new();
    files_under(dir, 4, &mut files);
    for f in files {
        let name = f.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
        if UNNEEDED.iter().any(|p| name == *p || name == format!("{p}.exe")) {
            let _ = std::fs::remove_file(&f);
        }
    }
}

// ------------------------------------------------------------------ the job

impl Downloads {
    /// Downloads and extracts the CUDA package of `major` (12 or 13). Never runs anything of it.
    pub fn start_cuda(self: &Arc<Self>, paths: Paths, major: u32) -> Result<(), String> {
        self.start_cuda_from(paths, major, Plat::this(), CUDA_RELEASES_URL.into(), URL_PREFIX.into())
    }

    /// Same, with the system, the release list and the accepted URL prefix given (tests point them at a local server).
    pub fn start_cuda_from(self: &Arc<Self>, paths: Paths, major: u32, plat: Option<Plat>, releases_url: String, url_prefix: String) -> Result<(), String> {
        let plat = plat.ok_or_else(unsupported)?;
        let cancel = self.begin(CUDA_ENGINE_ID, "cuda-engine", 0)?;
        let this = self.clone();
        tokio::spawn(async move {
            let res = this.cuda_job(&paths, major, plat, &releases_url, &url_prefix, &cancel).await;
            this.finish(CUDA_ENGINE_ID, res);
        });
        Ok(())
    }

    /// The release that would be downloaded, with the sizes (the interface shows them before the user starts).
    pub async fn cuda_plan(&self, major: u32, plat: Plat, releases_url: &str) -> Result<Pick, String> {
        let releases = self.github_releases(releases_url).await?;
        pick_release(&releases, plat, major).ok_or_else(|| no_release(plat, major))
    }

    async fn github_releases(&self, url: &str) -> Result<Vec<Value>, String> {
        self.github_get(url)
            .await?
            .error_for_status()
            .map_err(|e| coded("err_github_resp", &[&e.to_string()], format!("GitHub answered with an error: {e}")))?
            .json()
            .await
            .map(crate::download::release_list)
            .map_err(|e| e.to_string())
    }

    async fn cuda_job(&self, paths: &Paths, major: u32, plat: Plat, releases_url: &str, url_prefix: &str, cancel: &AtomicBool) -> Result<(), String> {
        let releases = self.github_releases(releases_url).await?;
        let pick = pick_release(&releases, plat, major).ok_or_else(|| no_release(plat, major))?;
        if !pick.main.url.starts_with(url_prefix) || !pick.cudart.url.starts_with(url_prefix) {
            return Err(coded("err_bad_url", &[], "Unexpected download URL; aborted."));
        }
        // these packages are hundreds of MB: look at the disk before starting
        let need = pick.total() * DISK_FACTOR;
        tokio::fs::create_dir_all(&paths.home).await.map_err(|e| e.to_string())?;
        if let Some(free) = (self.free_space_fn())(&paths.home) {
            if free < need {
                return Err(coded("err_cuda_disk", &[&(need >> 20).to_string(), &(free >> 20).to_string()], format!("Not enough disk space for the CUDA package: about {} MB needed, {} MB free.", need >> 20, free >> 20)));
            }
        }
        self.update(CUDA_ENGINE_ID, |p| p.total = pick.total());
        let final_dir = paths.cuda_engine_dir();
        let stage = final_dir.with_file_name("engine-cuda.new");
        let rt_stage = final_dir.with_file_name("engine-cuda.runtime");
        let parts = [paths.home.join(format!("{}.part", pick.main.name)), paths.home.join(format!("{}.part", pick.cudart.name))];
        cleanup_cuda(&stage, &rt_stage, &parts).await;
        let res = self.cuda_build(&pick, plat, &parts, &stage, &rt_stage, cancel).await;
        if let Err(e) = res {
            cleanup_cuda(&stage, &rt_stage, &parts).await;
            return Err(e);
        }
        // swap the new package in only when it is complete; the old CUDA package goes with it
        let _ = tokio::fs::remove_dir_all(&final_dir).await;
        if let Err(e) = tokio::fs::rename(&stage, &final_dir).await {
            cleanup_cuda(&stage, &rt_stage, &parts).await;
            return Err(coded("err_cuda_swap", &[&e.to_string()], format!("Could not put the CUDA package in place (is the engine running? stop it and try again): {e}")));
        }
        cleanup_cuda(&stage, &rt_stage, &parts).await;
        // SUP-02: the hash of every executable and library of the package (the very large CUDA libraries by size only), kept beside the folder
        let root = final_dir.clone();
        tokio::task::spawn_blocking(move || crate::engine::integrity::record(&root)).await.map_err(|e| e.to_string())??;
        write_backend(paths, "cuda").map_err(|e| e.to_string())
    }

    async fn cuda_build(&self, pick: &Pick, plat: Plat, parts: &[PathBuf; 2], stage: &Path, rt_stage: &Path, cancel: &AtomicBool) -> Result<(), String> {
        tokio::fs::create_dir_all(stage).await.map_err(|e| e.to_string())?;
        tokio::fs::create_dir_all(rt_stage).await.map_err(|e| e.to_string())?;
        self.fetch_max(CUDA_ENGINE_ID, &pick.main.url, &parts[0], &pick.main.sha, cancel, 0, pick.cudart.size, pick.main.size).await?;
        self.fetch_max(CUDA_ENGINE_ID, &pick.cudart.url, &parts[1], &pick.cudart.sha, cancel, pick.main.size, 0, pick.cudart.size).await?;
        let jobs = [(parts[0].clone(), stage.to_path_buf()), (parts[1].clone(), rt_stage.to_path_buf())];
        let zip = plat.is_zip();
        tokio::task::spawn_blocking(move || -> Result<(), String> {
            for (arc, dest) in &jobs {
                scan_archive(arc, zip)?; // every entry looked at before the first byte is written
                let r = if zip { extract_zip(arc, dest) } else { extract_tar_gz(arc, dest) };
                r?;
            }
            Ok(())
        })
        .await
        .map_err(|e| e.to_string())??;
        let Some(server) = crate::config::find_file_pub(stage, plat.server_name(), 3) else {
            return Err(coded("err_no_server_pkg", &[], "Extracted, but llama-server was not found in the package."));
        };
        let server_dir = server.parent().unwrap_or(stage).to_path_buf();
        let rt = rt_stage.to_path_buf();
        let sd = server_dir.clone();
        let placed = tokio::task::spawn_blocking(move || place_runtime(&rt, &sd)).await.map_err(|e| e.to_string())??;
        // tools of the package Buriti never uses and that open network connections of their own (the remote-connection tool, the RPC server): not kept
        let st = stage.to_path_buf();
        tokio::task::spawn_blocking(move || remove_unneeded(&st)).await.map_err(|e| e.to_string())?;
        let has_rt = std::fs::read_dir(&server_dir).map(|rd| rd.flatten().any(|e| is_cudart_file(&e.file_name().to_string_lossy()))).unwrap_or(false);
        if placed == 0 || !has_rt {
            return Err(coded("err_cuda_no_runtime", &[], "The CUDA runtime package had no CUDA runtime library; the package would not start."));
        }
        let marker = json!({ "backend": "cuda", "tag": pick.tag, "cuda": pick.version, "main": pick.main.name, "main_sha256": pick.main.sha, "cudart": pick.cudart.name, "cudart_sha256": pick.cudart.sha });
        std::fs::write(stage.join(MARKER), serde_json::to_vec_pretty(&marker).map_err(|e| e.to_string())?).map_err(|e| e.to_string())
    }
}

async fn cleanup_cuda(stage: &Path, rt_stage: &Path, parts: &[PathBuf; 2]) {
    let _ = tokio::fs::remove_dir_all(stage).await;
    let _ = tokio::fs::remove_dir_all(rt_stage).await;
    for p in parts {
        let _ = tokio::fs::remove_file(p).await;
    }
}

/// The file in the package folder that says which release and CUDA version it is.
pub const MARKER: &str = "buriti-cuda-package.json";

pub fn unsupported() -> String {
    let os = format!("{}/{}", std::env::consts::OS, std::env::consts::ARCH);
    coded("err_cuda_unsupported", &[&os], format!("The CUDA package exists only for Windows x64 and Ubuntu x64, not for {os}."))
}

fn no_release(plat: Plat, major: u32) -> String {
    let what = format!("CUDA {major} ({})", plat.label(major));
    coded("err_cuda_no_release", &[&what], format!("The llama.cpp release this version of Buriti uses does not have the {what} package AND its CUDA runtime package, each with a SHA-256 hash. Download them manually from github.com/ggml-org/llama.cpp/releases"))
}

// ------------------------------------------------------------------ which package is active

/// Which llama.cpp package Buriti starts: `cuda` or the default (CPU/Vulkan) one, kept in `engine-backend.txt`.
pub fn write_backend(paths: &Paths, which: &str) -> std::io::Result<()> {
    let file = paths.home.join("engine-backend.txt");
    if which == "cuda" {
        std::fs::write(file, "cuda")
    } else {
        match std::fs::remove_file(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
            _ => Ok(()),
        }
    }
}

/// What the last start of llama-server wrote about CUDA (`engine.log`).
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Verdict {
    /// The log does not say yet (not started, or still loading).
    Unknown,
    /// The CUDA backend loaded and found devices.
    Used { devices: Vec<String> },
    /// A CUDA library loaded but found no usable device or failed to start it: the server runs on the CPU.
    NoDevice { line: String },
    /// Other backends loaded, CUDA did not: wrong GPU, driver too old, or a missing library.
    NotLoaded,
}

pub fn log_verdict(log: &str) -> Verdict {
    let lower = log.to_ascii_lowercase();
    if !lower.contains("load_backend") && !lower.contains("system_info") && !lower.contains("ggml_cuda_init") {
        return Verdict::Unknown;
    }
    for l in log.lines() {
        let ll = l.to_ascii_lowercase();
        if ll.contains("no cuda-capable device") || ll.contains("ggml_cuda_init: failed") || ll.contains("failed to initialize cuda") || ll.contains("cuda driver version is insufficient") {
            return Verdict::NoDevice { line: l.trim().chars().take(200).collect() };
        }
    }
    let found = log.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.contains("ggml_cuda_init: found") && !l.contains("found 0 cuda")
    });
    if found {
        let devices = log.lines().filter(|l| l.contains("Device ") && l.to_ascii_lowercase().contains("compute capability")).map(|l| l.trim().chars().take(160).collect()).collect();
        return Verdict::Used { devices };
    }
    if lower.contains("loaded cuda backend") {
        return Verdict::Used { devices: vec![] };
    }
    if lower.contains("load_backend: loaded") {
        return Verdict::NotLoaded;
    }
    Verdict::Unknown
}

/// The state for Settings (`GET /api/engine/cuda`); reads local files only (the sizes come from `cuda_plan`).
pub fn plan_json(p: &Pick) -> Value {
    json!({ "tag": p.tag, "cuda": p.version, "main_size": p.main.size, "cudart_size": p.cudart.size, "total": p.total(), "need_free": p.total() * DISK_FACTOR })
}

pub fn describe(paths: &Paths, adapters: &[AdapterReport], plat: Option<Plat>, chosen: &str) -> Value {
    let gpus = nvidia_of(adapters);
    let installed = std::fs::read_to_string(paths.cuda_engine_dir().join(MARKER)).ok().and_then(|s| serde_json::from_str::<Value>(&s).ok());
    let active = paths.cuda_active();
    let default_name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let fallback = crate::config::find_file_pub(&paths.engine_dir, default_name, 3).is_some();
    let verdict = if active { std::fs::read(paths.home.join("engine.log")).ok().map(|b| log_verdict(&String::from_utf8_lossy(&b[..b.len().min(400_000)]))) } else { None };
    let Some(p) = plat else {
        return json!({ "supported": false, "installed": null, "active": false, "fallback_present": fallback });
    };
    let (rec, allow13) = recommend(p, &gpus);
    let chosen_major = match chosen {
        "12" => 12,
        "13" if allow13 => 13,
        _ => rec,
    };
    let min = |m: u32| p.min_driver(m);
    let driver = gpus.iter().filter_map(|g| g.driver).fold(None, |a: Option<f64>, d| Some(a.map_or(d, |x| x.min(d))));
    json!({
        "supported": true,
        "nvidia": !gpus.is_empty(),
        "gpus": gpus,
        "recommended": rec,
        "allow13": allow13,
        "chosen": chosen_major,
        "labels": { "12": p.label(12), "13": p.label(13) },
        "min_driver": { "12": min(12), "13": min(13) },
        "driver": driver,
        "driver_too_old": driver.is_some_and(|d| d < min(chosen_major)),
        "installed": installed,
        "active": active,
        "fallback_present": fallback,
        "verdict": verdict,
        "disk_factor": DISK_FACTOR,
    })
}

#[cfg(test)]
#[path = "cuda_tests.rs"]
mod tests;
