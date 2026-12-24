//! Add an MLX model by Hugging Face address (the MLX twin of `hf.rs`, D131).
//!
//! The user types `https://huggingface.co/<user>/<repo>`, `<user>/<repo>` or a link inside the repository. The server reads the
//! PUBLIC listing (`/api/models/<repo>?blobs=true`), picks the files of an MLX folder (`config.json`, `tokenizer.json`, the
//! optional `tokenizer_config.json` / `chat_template.jinja`, the weight index and every `*.safetensors` shard of the top level),
//! reads `config.json` (a few KB) from the pinned commit and judges it with the same checks as the local-folder import
//! (`hfmodel::arch::check_config`: vision, mixture of experts, architecture, RoPE, quantization mode, bit width and group size).
//! Most community repositories are therefore refused in a second, with the reason, before a weight byte is downloaded. After the
//! download the whole folder is judged again (`hfmodel::arch::inspect`: tokenizer, every tensor name, shape and data type) BEFORE
//! it appears in the models list; a folder that fails is deleted.
//!
//! What Hugging Face publishes, and what is checked against it:
//! * a LFS file (every weight shard, large tokenizers) has a published SHA-256: the download is checked against it;
//! * a small file stored in git (usually `config.json`) has NO SHA-256, only its git blob id (SHA-1 of `blob <size>\0<bytes>`),
//!   which the listing also publishes (`blobId`). Such a file is downloaded once into memory from the pinned commit, checked
//!   against the blob id, and the SHA-256 of those verified bytes is what the folder download then checks. A file with neither
//!   is refused. Everything is https from `huggingface.co` (the redirect policy of `hf::client`), no account, no token; gated
//!   and private repositories are refused. The page never supplies a hash or a URL: the listing is read again at download time.
//!
//! Test hook: `BURITI_HF_BASE` (see `hf.rs`).

use std::{collections::HashMap, path::Path, sync::Arc};

use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{
    download::{mlx_folder::plain_folder_id, PartSpec},
    errcode::coded,
    hf::{self, Listing, Target},
    hfmodel::{self, arch::ConfigFacts},
    server::Shared,
};

type ApiErr = (StatusCode, String);

/// A file verified by its git blob id is read whole into memory: at most this big.
const SMALL_MAX: u64 = 64 << 20;
/// `config.json` is read before anything else: a larger one is not a model configuration.
const CONFIG_MAX: u64 = 1 << 20;
const MAX_FILES: usize = 200;
/// The small files of an MLX folder that the loader reads, besides the weights.
// special_tokens_map.json and generation_config.json carry the extra end-of-generation ids that the generic tokenizer.json reader needs (ROADMAP item 20)
const SMALL_NAMES: [&str; 7] = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json", "special_tokens_map.json", "generation_config.json"];

#[cfg(test)]
pub(crate) mod planted {
    //! Test-only switches that turn one check off, so a test can prove it fails without the check (CLAUDE.md rule 3). Global, so
    //! the tests that use them (and every test that needs the checks) take `LOCK`.
    use std::sync::atomic::AtomicU8;
    pub(crate) static BUG: AtomicU8 = AtomicU8::new(0);
    pub(crate) static LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
    /// 1: the git blob id is not compared; 2: the config checks are skipped; 3: the folder is not judged after the download.
    pub(crate) fn is(n: u8) -> bool {
        BUG.load(std::sync::atomic::Ordering::SeqCst) == n
    }
}
#[cfg(not(test))]
mod planted {
    #[inline(always)]
    pub(crate) fn is(_n: u8) -> bool {
        false
    }
}

// ----------------------------------------------------------------------------------------------------------------- SHA-1

/// SHA-1 (RFC 3174), written here only to check git blob ids, which Hugging Face publishes for files that are not in LFS. It is
/// not used for anything that must resist an attacker on its own: the SHA-256 of the same bytes is what the download checks
/// afterwards, and the commit is pinned.
pub fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut m = Vec::with_capacity(data.len() + 72);
    m.extend_from_slice(data);
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&((data.len() as u64).wrapping_mul(8)).to_be_bytes());
    for chunk in m.chunks_exact(64) {
        let mut w = [0u32; 80];
        for (i, b) in chunk.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let (mut a, mut b, mut c, mut d, mut e) = (h[0], h[1], h[2], h[3], h[4]);
        for (i, wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 20];
    for (i, x) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// The id git gives a file: SHA-1 of `blob <size>\0` followed by the bytes (what the listing calls `blobId`).
pub fn git_blob_id(data: &[u8]) -> String {
    let mut v = format!("blob {}\0", data.len()).into_bytes();
    v.extend_from_slice(data);
    hex(&sha1(&v))
}

// ------------------------------------------------------------------------------------------------------------- the files

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wanted {
    pub name: String,
    pub size: u64,
    /// the published SHA-256 (a LFS file)
    pub sha256: Option<String>,
    /// the published git blob id (every file; the only proof for a file that is not in LFS)
    pub blob_id: Option<String>,
}

fn is_weight(n: &str) -> bool {
    n.to_ascii_lowercase().ends_with(".safetensors")
}

/// A plain file name of the top level of the repository (the same rule the folder download applies again).
pub fn plain_root_name(n: &str) -> bool {
    !n.is_empty()
        && n.len() <= 200
        && !n.contains(['/', '\\', ':', '\0'])
        && !n.contains("..")
        && !n.starts_with('.')
        && !n.to_ascii_lowercase().ends_with(".part")
        && n.chars().all(|c| !c.is_control())
}

fn missing(repo: &str, what: &str) -> String {
    coded("err_mlx_hf_missing", &[repo, what], format!("{repo} has no {what}, so it is not an MLX model folder Buriti can use"))
}

fn plan_err() -> String {
    coded("err_dl_plan", &[], "The list of files to download is not valid.")
}

/// Which files of the listing make the folder, with a proof for each. Pure (no network): the listing is the only input.
pub fn wanted(repo: &str, l: &Listing) -> Result<Vec<Wanted>, String> {
    if !l.files.iter().any(|f| f.path == "config.json") {
        return Err(missing(repo, "config.json"));
    }
    if !l.files.iter().any(|f| f.path == "tokenizer.json") {
        return Err(hfmodel::arch::no_tokenizer(repo));
    }
    let mut out: Vec<Wanted> = Vec::new();
    for f in &l.files {
        let n = f.path.as_str();
        if !(SMALL_NAMES.contains(&n) || is_weight(n)) || !plain_root_name(n) {
            continue;
        }
        if f.size == 0 {
            return Err(plan_err());
        }
        if f.sha256.is_none() && (f.blob_id.is_none() || f.size > SMALL_MAX) {
            return Err(coded("err_hf_no_sha", &[n], format!("{n} has no published SHA-256, so it cannot be verified and Buriti will not download it.")));
        }
        out.push(Wanted { name: n.to_string(), size: f.size, sha256: f.sha256.clone(), blob_id: f.blob_id.clone() });
    }
    if !out.iter().any(|w| is_weight(&w.name)) {
        return Err(missing(repo, "*.safetensors file"));
    }
    if out.len() > MAX_FILES {
        return Err(plan_err());
    }
    if out.iter().map(|w| w.size).sum::<u64>() > hf::MAX_TOTAL_BYTES {
        return Err(coded("err_hf_too_big", &[], "This model is larger than 4 TB; Buriti will not download it."));
    }
    Ok(out)
}

fn blob_err(name: &str, want: &str, got: &str) -> String {
    coded("err_mlx_hf_blob", &[name, want, got], format!("{name} does not match the checksum Hugging Face published for it (expected {want}, got {got}). Nothing was kept."))
}

/// Checks `bytes` against what the listing published for `w`: the SHA-256 when there is one, else the git blob id.
pub fn verify(w: &Wanted, bytes: &[u8]) -> Result<(), String> {
    if bytes.len() as u64 != w.size {
        return Err(coded("err_dl_size", &[&w.name], format!("{} has the wrong size.", w.name)));
    }
    if let Some(s) = &w.sha256 {
        let got = hex(&Sha256::digest(bytes));
        return if &got == s { Ok(()) } else { Err(coded("err_sha", &[s, &got], format!("SHA-256 does not match (expected {s}, got {got}). File discarded."))) };
    }
    let want = w.blob_id.clone().unwrap_or_default();
    let got = git_blob_id(bytes);
    if got != want && !planted::is(1) {
        return Err(blob_err(&w.name, &want, &got));
    }
    Ok(())
}

fn url_of(t: &Target, rev: &str, name: &str) -> String {
    format!("{}/{}/resolve/{rev}/{}", hf::base(), t.repo, hf::pct_encode_path(name))
}

/// Downloads one small file of the pinned commit into memory (at most `w.size` bytes, `SMALL_MAX` at the most) and verifies it.
async fn fetch_small(t: &Target, rev: &str, w: &Wanted) -> Result<Vec<u8>, String> {
    if w.size > SMALL_MAX {
        return Err(plan_err());
    }
    let url = url_of(t, rev, &w.name);
    let mut resp = hf::client().get(&url).send().await.map_err(|e| crate::netfail::from_reqwest(&url, &e))?;
    if let Some(e) = crate::netfail::from_status(&url, resp.status().as_u16(), resp.headers()) {
        return Err(e);
    }
    if !resp.status().is_success() {
        let s = resp.status().as_u16().to_string();
        return Err(coded("err_hf_status", &[&s], format!("Hugging Face answered with an error ({s}).")));
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(c) = resp.chunk().await.map_err(|e| crate::netfail::from_stream(&url, &e))? {
        body.extend_from_slice(&c);
        if body.len() as u64 > w.size {
            return Err(coded("err_dl_size", &[&w.name], format!("{} has the wrong size.", w.name)));
        }
    }
    verify(w, &body)?;
    Ok(body)
}

// ------------------------------------------------------------------------------------------------------------- judging

pub struct Judged {
    pub rev: String,
    pub files: Vec<Wanted>,
    pub facts: ConfigFacts,
}

fn config_facts(bytes: &[u8]) -> Result<ConfigFacts, String> {
    let cfg: Value = serde_json::from_slice(hfmodel::folder::strip_bom(bytes)).map_err(|e| coded("err_hf_config", &[&e.to_string()], format!("invalid model configuration: config.json is not valid JSON: {e}")))?;
    if planted::is(2) {
        return Ok(ConfigFacts { arch: "planted", layers: 0, ctx: 0, bits: None, quantized: false });
    }
    hfmodel::arch::check_config(&cfg)
}

/// Everything that can be decided from the listing and the config: the files, their proofs, the verdict of `check_config`.
pub async fn judge(t: &Target, l: &Listing) -> Result<Judged, String> {
    let files = wanted(&t.repo, l)?;
    let rev = l.sha.clone().unwrap_or_else(|| t.rev.clone());
    let cw = files.iter().find(|w| w.name == "config.json").ok_or_else(|| missing(&t.repo, "config.json"))?;
    if cw.size > CONFIG_MAX {
        return Err(coded("err_hf_config", &["config.json is larger than 1 MB"], "invalid model configuration: config.json is larger than 1 MB"));
    }
    let bytes = fetch_small(t, &rev, cw).await?;
    let facts = config_facts(&bytes)?;
    Ok(Judged { rev, files, facts })
}

/// The folder under `models/mlx/` of a repository: `<user>--<repo>`.
pub fn folder_id(repo: &str) -> Result<String, String> {
    let id = repo.replacen('/', "--", 1);
    if plain_folder_id(&id) {
        Ok(id)
    } else {
        Err(plan_err())
    }
}

/// `models/mlx/<id>.source.json`: where the folder came from (shown in the list; deleted with the folder).
pub fn note_path(models: &Path, id: &str) -> std::path::PathBuf {
    models.join("mlx").join(format!("{id}.source.json"))
}

/// What the list shows about where a folder came from (only these fields, read from the note beside the folder).
pub fn read_source(models: &Path, id: &str) -> Option<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(note_path(models, id)).ok()?).ok()?;
    if v["source"] != "huggingface" {
        return None;
    }
    let s = |x: &Value, n: usize| x.as_str().map(|t| t.chars().filter(|c| !c.is_control()).take(n).collect::<String>());
    Some(json!({ "repo": s(&v["repo"], 200), "page": hf::safe_page(s(&v["page"], 300), crate::server::a40_plant(11)), "license": s(&v["license"], 60), "revision": s(&v["revision"], 64) }))
}

fn quant_label(f: &ConfigFacts) -> &'static str {
    match (f.quantized, f.bits) {
        (false, _) => "float",
        (true, Some(4)) => "4bit",
        (true, Some(8)) => "8bit",
        _ => "unknown",
    }
}

// ---------------------------------------------------------------------------------------------------------------- routes

pub fn routes() -> Router<Shared> {
    Router::new().route("/mlx/hf/lookup", post(lookup)).route("/mlx/hf/download", post(download))
}

fn err400(e: impl ToString) -> ApiErr {
    (StatusCode::BAD_REQUEST, e.to_string())
}

#[derive(Deserialize)]
struct InputBody {
    input: String,
}

fn root_only(p: &str) -> bool {
    plain_root_name(p)
}

/// The address -> the public listing (top level files only) -> the verdict. No account, no token, nothing downloaded but the
/// listing and `config.json`.
async fn lookup(State(st): State<Shared>, Json(b): Json<InputBody>) -> Result<Json<Value>, ApiErr> {
    let t = hf::parse_repo_input(&b.input).map_err(err400)?;
    let l = hf::fetch_listing_with(&t, &root_only).await.map_err(err400)?;
    let j = judge(&t, &l).await.map_err(err400)?;
    let id = folder_id(&t.repo).map_err(err400)?;
    let total: u64 = j.files.iter().map(|w| w.size).sum();
    let weights: u64 = j.files.iter().filter(|w| is_weight(&w.name)).map(|w| w.size).sum();
    Ok(Json(json!({
        "repo": t.repo, "page": format!("{}/{}", hf::PUBLIC_BASE, t.repo), "license": l.license, "revision": j.rev, "id": id,
        "arch": j.facts.arch, "quant": quant_label(&j.facts), "layers": j.facts.layers, "ctx": j.facts.ctx,
        "files": j.files.len(), "size": total, "weights": weights,
        "installed": st.paths.models.join("mlx").join(&id).exists(),
    })))
}

async fn download(State(st): State<Shared>, Json(b): Json<InputBody>) -> Result<Json<Value>, ApiErr> {
    download_impl(&st, &b.input, false).await
}

/// The folder download of both tabs. `st_tab`: the Safetensors tab (float folders only, any platform, progress kind "st" and id
/// `st:<id>`); otherwise the MLX tab (macOS, or a float folder anywhere: the gate is decided from the config of the pinned
/// commit, so the answer for a quantized repository off macOS now comes after the listing and `config.json`, never after a weight).
pub(crate) async fn download_impl(st: &Shared, input: &str, st_tab: bool) -> Result<Json<Value>, ApiErr> {
    let b = InputBody { input: input.to_string() };
    let t = hf::parse_repo_input(&b.input).map_err(err400)?;
    let id = folder_id(&t.repo).map_err(err400)?;
    if st.paths.models.join("mlx").join(&id).exists() {
        return Err(err400(coded("err_hf_exists", &[&id], format!("{id} is already in the models folder. Delete it first, or use it as it is."))));
    }
    // the listing is read again: hashes and sizes always come from Hugging Face, never from the page
    let l = hf::fetch_listing_with(&t, &root_only).await.map_err(err400)?;
    let j = judge(&t, &l).await.map_err(err400)?;
    if st_tab && j.facts.quantized {
        return Err(err400(coded("err_st_not_float", &[&t.repo], format!("{} is quantized (MLX format); the Safetensors tab takes plain float models. Use the MLX tab.", t.repo))));
    }
    if !st_tab && !hfmodel::gate::mlx_supported() && j.facts.quantized {
        return Err(err400(coded("err_mlx_platform", &[], "MLX models run only on macOS")));
    }
    // the small files (no published SHA-256) are verified against their git blob id now; the SHA-256 of the verified bytes is
    // what the folder download checks
    let mut bytes_of: HashMap<String, Vec<u8>> = HashMap::new();
    let mut proven: Vec<(Wanted, String, u64)> = Vec::new();
    for w in &j.files {
        match &w.sha256 {
            Some(s) => proven.push((w.clone(), s.clone(), w.size)),
            None => {
                let bytes = fetch_small(&t, &j.rev, w).await.map_err(err400)?;
                proven.push((w.clone(), hex(&Sha256::digest(&bytes)), bytes.len() as u64));
                bytes_of.insert(w.name.clone(), bytes);
            }
        }
    }
    // an index says which shards belong to the model (a `consolidated.safetensors` next to them is another copy): download those only
    if let Some(ix) = bytes_of.get("model.safetensors.index.json") {
        let v: Value = serde_json::from_slice(hfmodel::folder::strip_bom(ix)).map_err(|_| err400(plan_err()))?;
        let shards: std::collections::BTreeSet<String> = v["weight_map"].as_object().map(|m| m.values().filter_map(|s| s.as_str().map(str::to_string)).collect()).unwrap_or_default();
        // a stale index beside a single `model.safetensors` names nothing: the whole repository is the model
        let weights: Vec<std::path::PathBuf> = proven.iter().filter(|(w, _, _)| is_weight(&w.name)).map(|(w, _, _)| w.name.clone().into()).collect();
        let named: HashMap<String, String> = shards.iter().map(|s| (s.clone(), s.clone())).collect();
        let shards = if hfmodel::safetensors::stale_index(&named, &weights) { Default::default() } else { shards };
        for s in &shards {
            if !proven.iter().any(|(w, _, _)| &w.name == s) {
                return Err(err400(missing(&t.repo, s)));
            }
        }
        if !shards.is_empty() {
            proven.retain(|(w, _, _)| !is_weight(&w.name) || shards.contains(&w.name));
        }
    }
    let specs: Vec<PartSpec> = proven.iter().map(|(w, sha, size)| PartSpec { url: url_of(&t, &j.rev, &w.name), name: w.name.clone(), size: *size, sha256: sha.clone() }).collect();
    let total: u64 = specs.iter().map(|s| s.size).sum();
    let note = json!({
        "source": "huggingface", "repo": t.repo, "page": format!("{}/{}", hf::PUBLIC_BASE, t.repo), "revision": j.rev, "license": l.license,
        "files": specs.iter().map(|s| json!({ "name": s.name, "size": s.size, "sha256": s.sha256 })).collect::<Vec<_>>(),
    });
    let note_file = note_path(&st.paths.models, &id);
    std::fs::create_dir_all(st.paths.models.join("mlx")).map_err(|e| err400(coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))))?;
    std::fs::write(&note_file, note.to_string()).map_err(|e| err400(coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))))?;
    // the whole folder is judged once more before it appears in the list (tokenizer, every tensor name, shape and data type)
    let float_only = st_tab || !hfmodel::gate::mlx_supported();
    let check: crate::download::FolderCheck = Arc::new(move |dir: &Path| {
        if planted::is(3) {
            return Ok(());
        }
        let f = hfmodel::arch::inspect(dir)?;
        // the folder must really be float when only float is allowed: judged from the tensors, not from the repository's words
        if float_only && (f.quant() != "float" || !hfmodel::gate::folder_is_float(dir)) {
            return Err(if st_tab { coded("err_st_not_float", &[&dir.display().to_string()], "The downloaded model is quantized (MLX format), not a plain float model.") } else { coded("err_mlx_platform", &[], "MLX models run only on macOS") });
        }
        Ok(())
    });
    let job = if st_tab { crate::st_api::job_id(&id) } else { crate::mlx_api::job_id(&id) };
    let started = st.downloads.start_folder_kind(if st_tab { "st" } else { "mlx" }, st.paths.clone(), job.clone(), id.clone(), specs, Some(check));
    if let Err(e) = started {
        let _ = std::fs::remove_file(&note_file);
        return Err(err400(e));
    }
    Ok(Json(json!({ "ok": true, "job": job, "id": id, "files": proven.len(), "total": total })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1_matches_the_published_test_vectors_and_git() {
        assert_eq!(hex(&sha1(b"abc")), "a9993e364706816aba3e25717850c26c9cd0d89d");
        assert_eq!(hex(&sha1(b"")), "da39a3ee5e6b4b0d3255bfef95601890afd80709");
        assert_eq!(hex(&sha1(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq")), "84983e441c3bd26ebaae4aa1f95129e5e54670f1");
        // lengths around the padding boundaries (55, 56, 63, 64, 65 bytes) against `git hash-object` values computed beforehand
        // are not available offline, so the million-a vector (many blocks) stands in for them
        let a = vec![b'a'; 1_000_000];
        assert_eq!(hex(&sha1(&a)), "34aa973cd4c4daa4f61eeb2bdbad27316534016f");
        // `printf 'hello\n' | git hash-object --stdin`
        assert_eq!(git_blob_id(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a");
        // the empty blob has a famous id
        assert_eq!(git_blob_id(b""), "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391");
    }
}
