//! Add a model from Hugging Face by address (D131), and delete a model with all its files.
//!
//! The user gives `https://huggingface.co/<user>/<repo>`, `<user>/<repo>` or the address of one `.gguf` file. The server
//! reads the PUBLIC listing of the repository (`/api/models/<repo>?blobs=true`: file names, sizes and the SHA-256 of every
//! LFS file), offers the `.gguf` files (split shards grouped as one choice) and downloads the chosen one with
//! `crate::download::parts`, which checks every file against the hash of that listing. The page sends nothing anywhere
//! else: the address is parsed here, the repository and file names are validated, and the listing is read again at
//! download time (the page never supplies a hash or a URL).
//!
//! Rules of the project that this module keeps: only `huggingface.co` over https (plus the hosts of its own download
//! links, see `url_allowed`), never a redirect to another scheme or host, no credentials asked or stored (gated and
//! private repositories are refused), a file without a published SHA-256 is refused, the model lands in the models folder
//! under a plain name that never overwrites anything, `.gguf` only, and the free disk space is checked first.
//!
//! Test hook (environment, not editable from the web, like `BURITI_ENGINE`): `BURITI_HF_BASE=http://127.0.0.1:<port>`
//! sends the listing and the downloads to a fake server. Only a loopback address is accepted; anything else is ignored.

use std::{collections::BTreeMap, path::Path, time::Duration};

use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use reqwest::Url;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::{
    config::valid_model_name,
    download::PartSpec,
    errcode::{coded, coded_owned},
    server::Shared,
    split,
};

pub const PUBLIC_BASE: &str = "https://huggingface.co";
/// A model of more than this is refused (4 TiB; the disk check says the rest).
pub const MAX_TOTAL_BYTES: u64 = 4 << 40;
const MAX_FILES: usize = 1000;
const LISTING_MAX_BYTES: usize = 16 << 20;

// ------------------------------------------------------------------------------------------------ where we may go

/// The fake server of the tests, from `BURITI_HF_BASE`; only a loopback address counts.
pub fn test_origin() -> Option<Url> {
    let v = std::env::var("BURITI_HF_BASE").ok()?;
    let u = Url::parse(v.trim()).ok()?;
    let loopback = matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"));
    (matches!(u.scheme(), "http" | "https") && loopback).then_some(u)
}

/// `https://huggingface.co`, or the fake server of the tests.
pub fn base() -> String {
    test_origin().map_or_else(|| PUBLIC_BASE.to_string(), |u| u.origin().ascii_serialization())
}

/// The hosts the downloads may talk to: `huggingface.co`, `hf.co` and their subdomains (the real download links redirect
/// to hosts like `us.aws.cdn.hf.co`, `cdn-lfs.hf.co` or `cas-bridge.xethub.hf.co`). The list itself is `netfail::HOSTS`
/// (D147), the one place that says which sites Buriti contacts.
pub fn host_allowed(host: &str) -> bool {
    crate::netfail::hf_host(host)
}

/// May a request (or a redirect) go to `url`? https, an allowed host, the default port and no user name. `test`: the origin
/// of the fake server (`test_origin`), which is also accepted when set.
pub fn url_allowed(url: &Url, test: Option<&Url>) -> bool {
    if let Some(t) = test {
        if url.scheme() == t.scheme() && url.host_str() == t.host_str() && url.port_or_known_default() == t.port_or_known_default() {
            return true;
        }
    }
    url.scheme() == "https" && url.username().is_empty() && url.password().is_none() && matches!(url.port(), None | Some(443)) && url.host_str().is_some_and(host_allowed)
}

/// The HTTP client of every Hugging Face request: the redirect policy follows only what `url_allowed` accepts.
pub fn client() -> reqwest::Client {
    crate::netcfg::client(|| {
        let test = test_origin();
        reqwest::Client::builder()
            .user_agent("buriti")
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .redirect(reqwest::redirect::Policy::custom(move |attempt| {
                if attempt.previous().len() >= 5 {
                    attempt.error("too many redirects")
                } else if url_allowed(attempt.url(), test.as_ref()) {
                    attempt.follow()
                } else {
                    attempt.error("redirect to an address that is not allowed")
                }
            }))
    })
}

/// The listing client, rebuilt when the network options (D138) changed.
fn listing_client() -> reqwest::Client {
    static C: std::sync::Mutex<Option<(u64, reqwest::Client)>> = std::sync::Mutex::new(None);
    let g = crate::netcfg::generation();
    let mut c = C.lock().unwrap_or_else(|e| e.into_inner());
    match c.as_ref() {
        Some((gen, client)) if *gen == g => client.clone(),
        _ => {
            let client = client();
            *c = Some((g, client.clone()));
            client
        }
    }
}

// ---------------------------------------------------------------------------------------------------- the address

#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Target {
    /// `user/repo`
    pub repo: String,
    /// the path of one file, when the address was a `blob` or `resolve` link
    pub file: Option<String>,
    pub rev: String,
}

fn pct_decode(s: &str) -> Option<String> {
    let b = s.as_bytes();
    let (mut out, mut i) = (Vec::new(), 0);
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(s.get(i + 1..i + 3)?, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

/// Percent-encodes a path for a URL (`/` stays).
pub fn pct_encode_path(p: &str) -> String {
    let mut o = String::new();
    for b in p.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/') {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

fn plain_part(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty() && b.len() <= 96 && b[0].is_ascii_alphanumeric() && b.iter().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_')) && !s.contains("..")
}

fn plain_rev(s: &str) -> bool {
    !s.is_empty() && s.len() <= 100 && s.bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'.' | b'-' | b'_')) && !s.contains("..")
}

/// A path inside a repository: segments without `..`, drive letters, separators or control characters; ends in `.gguf`.
pub fn valid_repo_path(p: &str) -> bool {
    !p.is_empty()
        && p.len() <= 400
        && p.to_ascii_lowercase().ends_with(".gguf")
        && p.split('/').all(|s| !s.is_empty() && s != "." && s != ".." && s.len() <= 255 && !s.chars().any(|c| c.is_control() || matches!(c, '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')))
}

fn bad_input() -> String {
    coded("err_hf_input", &[], "Type a Hugging Face address (https://huggingface.co/user/repo), or user/repo, or the address of one .gguf file.")
}

/// Reads what the user typed. Accepts `https://huggingface.co/<user>/<repo>[/tree/<rev>]`, `<user>/<repo>`,
/// `huggingface.co/<user>/<repo>` and file links (`/blob/<rev>/<file>.gguf`, `/resolve/<rev>/<file>.gguf`).
pub fn parse_input(input: &str) -> Result<Target, String> {
    parse_target(input, true)
}

/// The address of a whole repository (MLX folders): like `parse_input`, but a file link may point at any file (the file is ignored,
/// the repository and the revision are kept).
pub fn parse_repo_input(input: &str) -> Result<Target, String> {
    parse_target(input, false)
}

fn parse_target(input: &str, gguf_only: bool) -> Result<Target, String> {
    let s = input.trim().trim_matches(|c| c == '"' || c == '\'').trim();
    if s.is_empty() || s.len() > 600 || s.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(bad_input());
    }
    if s.starts_with('/') {
        return Err(bad_input());
    }
    if !s.contains("://") && !s.to_ascii_lowercase().starts_with("huggingface.co/") && !s.to_ascii_lowercase().starts_with("www.huggingface.co/") && !s.to_ascii_lowercase().starts_with("hf.co/") && s.trim_end_matches('/').split('/').count() != 2 {
        return Err(bad_input());
    }
    let lower = s.to_ascii_lowercase();
    let text = if s.contains("://") {
        s.to_string()
    } else if lower.starts_with("huggingface.co/") || lower.starts_with("www.huggingface.co/") || lower.starts_with("hf.co/") {
        format!("https://{s}")
    } else {
        format!("{PUBLIC_BASE}/{s}")
    };
    let u = Url::parse(&text).map_err(|_| bad_input())?;
    let host_ok = matches!(u.host_str(), Some("huggingface.co" | "www.huggingface.co" | "hf.co"));
    if u.scheme() != "https" || !host_ok || !u.username().is_empty() || u.password().is_some() || u.port().is_some() {
        return Err(coded("err_hf_host", &[], "Only https://huggingface.co addresses are accepted."));
    }
    let segs: Vec<String> = u.path_segments().ok_or_else(bad_input)?.filter(|x| !x.is_empty()).map(|x| pct_decode(x).ok_or_else(bad_input)).collect::<Result<_, _>>()?;
    if segs.len() < 2 || !plain_part(&segs[0]) || !plain_part(&segs[1]) {
        return Err(bad_input());
    }
    let repo = format!("{}/{}", segs[0], segs[1]);
    let (mut rev, mut file) = ("main".to_string(), None);
    match segs.get(2).map(String::as_str) {
        Some("tree") => {
            if let Some(r) = segs.get(3) {
                rev = r.clone();
            }
        }
        Some("blob" | "resolve") => {
            rev = segs.get(3).cloned().ok_or_else(bad_input)?;
            if gguf_only {
                let f = segs[4..].join("/");
                if !valid_repo_path(&f) {
                    return Err(coded("err_hf_not_gguf", &[], "Only .gguf files can be added."));
                }
                file = Some(f);
            }
        }
        _ => {}
    }
    if !plain_rev(&rev) {
        return Err(bad_input());
    }
    Ok(Target { repo, file, rev })
}

// ------------------------------------------------------------------------------------------------------ the listing

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfFile {
    pub path: String,
    pub size: u64,
    /// `lfs.sha256`; `None` = the repository publishes no SHA-256 for this file (it is then refused)
    pub sha256: Option<String>,
    /// `blobId`: the git blob id (SHA-1) the listing publishes for every file; the only proof of a file that is not in LFS (MLX folders)
    pub blob_id: Option<String>,
}

#[derive(Debug)]
pub struct Listing {
    pub sha: Option<String>,
    pub license: Option<String>,
    pub tags: Vec<String>,
    pub files: Vec<HfFile>,
}

fn is_hex(s: &str, len: usize) -> bool {
    s.len() == len && s.bytes().all(|c| c.is_ascii_hexdigit())
}

fn short_text(s: &str, max: usize) -> String {
    s.chars().filter(|c| !c.is_control()).take(max).collect()
}

fn not_found(repo: &str) -> String {
    coded("err_hf_not_found", &[repo], format!("{repo} was not found on Hugging Face, or it is private. Buriti never asks for a login."))
}

/// What the API said about a repository. Gated repositories are refused here (they need an account and a token).
pub fn parse_listing(repo: &str, v: &Value) -> Result<Listing, String> {
    parse_listing_with(repo, v, &valid_repo_path)
}

/// `parse_listing` keeping the files `keep` accepts (the `.gguf` rule for models, the top-level files of an MLX folder).
pub fn parse_listing_with(repo: &str, v: &Value, keep: &dyn Fn(&str) -> bool) -> Result<Listing, String> {
    if v["private"].as_bool() == Some(true) || v["disabled"].as_bool() == Some(true) {
        return Err(not_found(repo));
    }
    let gated = match &v["gated"] {
        Value::Bool(b) => *b,
        Value::String(s) => !s.is_empty() && s != "false",
        _ => false,
    };
    if gated {
        return Err(coded("err_hf_gated", &[repo], format!("{repo} is a gated repository: it needs a Hugging Face account and access approval. Buriti never asks for a login, so it cannot download it.")));
    }
    let tags: Vec<String> = v["tags"].as_array().into_iter().flatten().filter_map(Value::as_str).map(|t| short_text(t, 60)).take(200).collect();
    let card = &v["cardData"]["license"];
    let license = card
        .as_str()
        .map(str::to_string)
        .or_else(|| card.as_array().and_then(|a| a.first()).and_then(Value::as_str).map(str::to_string))
        .or_else(|| tags.iter().find_map(|t| t.strip_prefix("license:").map(str::to_string)))
        .map(|l| short_text(&l, 60))
        .filter(|l| !l.is_empty());
    let mut files = Vec::new();
    for s in v["siblings"].as_array().into_iter().flatten().take(100_000) {
        let Some(path) = s["rfilename"].as_str().filter(|p| keep(p)) else { continue };
        let size = s["lfs"]["size"].as_u64().or_else(|| s["size"].as_u64()).unwrap_or(0);
        let sha256 = s["lfs"]["sha256"].as_str().filter(|h| is_hex(h, 64)).map(str::to_ascii_lowercase);
        let blob_id = s["blobId"].as_str().filter(|h| is_hex(h, 40)).map(str::to_ascii_lowercase);
        files.push(HfFile { path: path.to_string(), size, sha256, blob_id });
    }
    let sha = v["sha"].as_str().filter(|h| is_hex(h, 40)).map(str::to_ascii_lowercase);
    Ok(Listing { sha, license, tags, files })
}

/// Reads the public listing of `t.repo` (an API GET, no credentials).
pub async fn fetch_listing(t: &Target) -> Result<Listing, String> {
    fetch_listing_with(t, &valid_repo_path).await
}

/// `fetch_listing` keeping the files `keep` accepts.
pub async fn fetch_listing_with(t: &Target, keep: &(dyn Fn(&str) -> bool + Sync)) -> Result<Listing, String> {
    let base = base();
    let url = if t.rev == "main" { format!("{base}/api/models/{}?blobs=true", t.repo) } else { format!("{base}/api/models/{}/revision/{}?blobs=true", t.repo, t.rev) };
    let reply = |why: &str| coded("err_hf_reply", &[why], format!("Hugging Face sent an answer that could not be read ({why})."));
    let mut resp = listing_client().get(&url).header("Accept", "application/json").send().await.map_err(|e| crate::netfail::from_reqwest(&url, &e))?;
    // a firewall or proxy page (D147) is not "not found": 407, 451 and an HTML 403 say what they are
    if let Some(e) = crate::netfail::from_status(&url, resp.status().as_u16(), resp.headers()) {
        return Err(e);
    }
    match resp.status().as_u16() {
        200 => {}
        401 | 403 | 404 => return Err(not_found(&t.repo)),
        s => return Err(coded("err_hf_status", &[&s.to_string()], format!("Hugging Face answered with an error ({s})."))),
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(c) = resp.chunk().await.map_err(|e| crate::netfail::from_stream(&url, &e))? {
        body.extend_from_slice(&c);
        if body.len() > LISTING_MAX_BYTES {
            return Err(reply("too large"));
        }
    }
    let v: Value = serde_json::from_slice(&body).map_err(|_| reply("not JSON"))?;
    parse_listing_with(&t.repo, &v, keep)
}

// ------------------------------------------------------------------------------------------------------ the choices

/// One thing the user can download: a plain file, or all the shards of a split model counted as one.
#[derive(Debug, Clone)]
pub struct Choice {
    /// the path of the first file (the one that identifies the choice)
    pub path: String,
    /// what is shown: the file name, or the name without the shard numbers
    pub name: String,
    pub quant: Option<String>,
    pub size: u64,
    pub files: Vec<HfFile>,
}

impl Choice {
    pub fn parts(&self) -> usize {
        self.files.len()
    }
    pub fn has_hashes(&self) -> bool {
        self.files.iter().all(|f| f.sha256.is_some() && f.size > 0)
    }
}

#[derive(Debug, Default)]
pub struct Choices {
    pub models: Vec<Choice>,
    pub mmproj: Vec<HfFile>,
    /// split models of the repository with a shard missing from the listing (not offered)
    pub incomplete: usize,
}

fn base_of(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// The quantization named in a file name (`Q4_K_M`, `IQ3_XXS`, `UD-Q4_K_XL` -> `Q4_K_XL`, `F16`, `BF16`, `MXFP4`...), as a hint only.
pub fn guess_quant(file: &str) -> Option<String> {
    let up = base_of(file).to_ascii_uppercase();
    up.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).find_map(|tok| {
        let rest = tok.strip_prefix("IQ").or_else(|| tok.strip_prefix("TQ")).or_else(|| tok.strip_prefix('Q'));
        let numbered = rest.is_some_and(|r| r.as_bytes().first().is_some_and(u8::is_ascii_digit));
        (numbered || matches!(tok, "F16" | "F32" | "BF16" | "MXFP4" | "NVFP4")).then(|| tok.to_string())
    })
}

/// Sorts the `.gguf` files of a listing into choices (shards grouped), companions (`mmproj`) and what is incomplete.
pub fn choices(l: &Listing) -> Choices {
    let mut out = Choices::default();
    let mut singles: Vec<HfFile> = Vec::new();
    let mut groups: BTreeMap<(String, String, u32), Vec<(u32, HfFile)>> = BTreeMap::new();
    for f in &l.files {
        let base = base_of(&f.path);
        if !base.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        if base.to_ascii_lowercase().contains("mmproj") {
            out.mmproj.push(f.clone());
        } else if let Some(s) = split::parse(base) {
            let dir = f.path[..f.path.len() - base.len()].to_string();
            groups.entry((dir, s.prefix.to_string(), s.total)).or_default().push((s.index, f.clone()));
        } else {
            singles.push(f.clone());
        }
    }
    for f in singles {
        out.models.push(Choice { path: f.path.clone(), name: base_of(&f.path).to_string(), quant: guess_quant(&f.path), size: f.size, files: vec![f] });
    }
    for ((dir, prefix, total), mut v) in groups {
        v.sort_by_key(|x| x.0);
        if v.len() as u32 != total || v.iter().enumerate().any(|(i, x)| x.0 != i as u32 + 1) {
            out.incomplete += 1;
            continue;
        }
        let files: Vec<HfFile> = v.into_iter().map(|x| x.1).collect();
        out.models.push(Choice { path: files[0].path.clone(), name: prefix.clone(), quant: guess_quant(&format!("{dir}{prefix}.gguf")), size: files.iter().map(|f| f.size).sum(), files });
    }
    out.models.sort_by_key(|c| c.path.to_ascii_lowercase());
    out.mmproj.sort_by_key(|f| f.path.to_ascii_lowercase());
    out
}

// ------------------------------------------------------------------------------------------------- the download plan

/// A plain file name for the models folder: letters, digits and `. - _ ( ) +`, nothing that can leave the folder.
pub fn sanitize_stem(s: &str) -> String {
    let mut clean: String = s.chars().map(|c| if c.is_alphanumeric() || matches!(c, '.' | '-' | '_' | ' ' | '(' | ')' | '+') { c } else { '_' }).collect();
    while clean.contains("..") {
        clean = clean.replace("..", ".");
    }
    let clean: String = clean.trim_matches(|c: char| c == '.' || c == ' ').chars().take(120).collect();
    let reserved = ["CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "LPT1", "LPT2", "LPT3"];
    if clean.is_empty() {
        "model".into()
    } else if reserved.contains(&clean.to_ascii_uppercase().as_str()) {
        format!("model-{clean}")
    } else {
        clean
    }
}

#[derive(Debug)]
pub struct Plan {
    /// progress id
    pub id: String,
    /// local name of the first file (the model is opened by it)
    pub first: String,
    pub files: Vec<PartSpec>,
    pub total: u64,
    pub parts: usize,
    pub notes: Vec<(String, String)>,
}

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Everything decided before a byte is downloaded: the local names (never an existing file), the URLs pinned to the
/// commit of the listing, the SHA-256 of every file and the provenance note. `mm`: the companion `mmproj` to add.
pub fn plan(t: &Target, l: &Listing, c: &Choice, mm: Option<&HfFile>, models: &Path) -> Result<Plan, String> {
    if c.files.len() > MAX_FILES {
        return Err(coded("err_dl_plan", &[], "The list of files to download is not valid."));
    }
    for f in c.files.iter().chain(mm) {
        if f.sha256.is_none() {
            return Err(coded("err_hf_no_sha", &[&f.path], format!("{} has no published SHA-256, so it cannot be verified and Buriti will not download it.", f.path)));
        }
        if f.size == 0 {
            return Err(coded("err_dl_plan", &[], "The list of files to download is not valid."));
        }
    }
    let total: u64 = c.files.iter().chain(mm).map(|f| f.size).sum();
    if total > MAX_TOTAL_BYTES {
        return Err(coded("err_hf_too_big", &[], "This model is larger than 4 TB; Buriti will not download it."));
    }
    let n = c.files.len() as u32;
    let first_base = base_of(&c.path);
    let names: Vec<String> = if n > 1 {
        let s = split::parse(first_base).ok_or_else(|| coded("err_dl_plan", &[], "The list of files to download is not valid."))?;
        let prefix = sanitize_stem(s.prefix);
        (1..=n).map(|i| split::shard_name(&prefix, i, n)).collect()
    } else {
        vec![format!("{}.gguf", sanitize_stem(first_base.strip_suffix(".gguf").or_else(|| first_base.strip_suffix(".GGUF")).unwrap_or(first_base)))]
    };
    let first = names[0].clone();
    let mm_name = format!("{}.mmproj.gguf", first.strip_suffix(".gguf").unwrap_or(&first));
    let note_name = split::source_note_name(&first);
    let mut all_names: Vec<&String> = names.iter().collect();
    if mm.is_some() {
        all_names.push(&mm_name);
    }
    for name in all_names {
        if !valid_model_name(name) {
            return Err(coded("err_model_name", &[], "Invalid model name (use a .gguf file from the models folder)."));
        }
        if models.join(name).exists() {
            return Err(coded("err_hf_exists", &[name], format!("{name} is already in the models folder. Delete it first, or use it as it is.")));
        }
    }
    if models.join(&note_name).exists() {
        return Err(coded("err_hf_exists", &[&first], format!("{first} is already in the models folder. Delete it first, or use it as it is.")));
    }
    let rev = l.sha.clone().unwrap_or_else(|| t.rev.clone());
    let base = base();
    let url_of = |path: &str| format!("{base}/{}/resolve/{rev}/{}", t.repo, pct_encode_path(path));
    let mut files: Vec<PartSpec> = c.files.iter().zip(&names).map(|(f, n)| PartSpec { url: url_of(&f.path), name: n.clone(), size: f.size, sha256: f.sha256.clone().unwrap_or_default() }).collect();
    if let Some(m) = mm {
        files.push(PartSpec { url: url_of(&m.path), name: mm_name.clone(), size: m.size, sha256: m.sha256.clone().unwrap_or_default() });
    }
    let list: Vec<Value> = files.iter().zip(c.files.iter().chain(mm)).map(|(p, f)| json!({ "name": p.name, "path": f.path, "size": p.size, "sha256": p.sha256 })).collect();
    let note = json!({
        "source": "huggingface",
        "repo": t.repo,
        "page": format!("{PUBLIC_BASE}/{}", t.repo),
        "revision": rev,
        "license": l.license,
        "added": now_secs(),
        "files": list,
    });
    Ok(Plan { id: format!("hf:{first}"), first, total, parts: c.files.len(), files, notes: vec![(note_name, note.to_string())] })
}

/// NET-14: the link a note may carry is a Hugging Face page (what Buriti itself writes: `https://huggingface.co/<repo>`); anything else
/// (a `javascript:` URL put in a note by hand, another site) is shown as empty, never as a link. `planted`: a test build keeps any link.
pub(crate) fn safe_page(page: Option<String>, planted: bool) -> Option<String> {
    page.map(|p| if p.starts_with("https://huggingface.co/") || planted { p } else { String::new() })
}

/// What the model list shows about where a model came from (read from the note beside it; only these fields).
pub fn read_source(dir: &Path, first: &str) -> Option<Value> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(split::source_note_name(first))).ok()?).ok()?;
    if v["source"] != "huggingface" {
        return None;
    }
    let s = |x: &Value, n| x.as_str().map(|t| short_text(t, n));
    Some(json!({
        "repo": s(&v["repo"], 200),
        "page": safe_page(s(&v["page"], 300), crate::server::a40_plant(10)),
        "license": s(&v["license"], 60),
        "revision": s(&v["revision"], 64),
        "sha256": v["files"][0]["sha256"].as_str().filter(|h| is_hex(h, 64)),
    }))
}

// ------------------------------------------------------------------------------------------------------------ routes

type ApiErr = (StatusCode, String);

pub fn routes() -> Router<Shared> {
    Router::new().route("/hf/lookup", post(lookup)).route("/hf/download", post(download)).route("/models/delete", post(delete_model))
}

fn err400(e: impl ToString) -> ApiErr {
    (StatusCode::BAD_REQUEST, e.to_string())
}

#[derive(Deserialize)]
struct LookupBody {
    input: String,
}

#[derive(Deserialize)]
struct DownloadBody {
    input: String,
    /// the path of the chosen file in the repository (the `id` of a choice); empty when the address named the file
    #[serde(default)]
    file: String,
    /// the path of the `mmproj` file to add too
    #[serde(default)]
    mmproj: String,
}

const VISION_TAGS: [&str; 6] = ["image-text-to-text", "visual-question-answering", "image-to-text", "audio-text-to-text", "any-to-any", "multimodal"];

async fn lookup(State(_st): State<Shared>, Json(b): Json<LookupBody>) -> Result<Json<Value>, ApiErr> {
    let t = parse_input(&b.input).map_err(err400)?;
    let l = fetch_listing(&t).await.map_err(err400)?;
    let ch = choices(&l);
    let mut models: Vec<&Choice> = ch.models.iter().collect();
    if let Some(f) = &t.file {
        models.retain(|c| c.files.iter().any(|x| &x.path == f));
        if models.is_empty() {
            return Err(err400(coded("err_hf_file_missing", &[f], format!("{f} is not in this repository (or it is not a complete .gguf)."))));
        }
    }
    let items: Vec<Value> = models.iter().map(|c| json!({ "id": c.path, "name": c.name, "quant": c.quant, "size": c.size, "parts": c.parts(), "verifiable": c.has_hashes() })).collect();
    let mm: Vec<Value> = ch.mmproj.iter().map(|f| json!({ "id": f.path, "name": base_of(&f.path), "size": f.size, "verifiable": f.sha256.is_some() })).collect();
    Ok(Json(json!({
        "repo": t.repo,
        "page": format!("{PUBLIC_BASE}/{}", t.repo),
        "license": l.license,
        "direct": t.file.is_some(),
        "choices": items,
        "mmproj": mm,
        "vision": l.tags.iter().any(|x| VISION_TAGS.contains(&x.as_str())),
        "incomplete": ch.incomplete,
    })))
}

async fn download(State(st): State<Shared>, Json(b): Json<DownloadBody>) -> Result<Json<Value>, ApiErr> {
    let t = parse_input(&b.input).map_err(err400)?;
    let want = if b.file.is_empty() { t.file.clone() } else { Some(b.file.clone()) }.ok_or_else(|| err400(coded("err_hf_file_needed", &[], "Choose a file first.")))?;
    // the listing is read again: the hash and the size always come from Hugging Face, never from the page
    let l = fetch_listing(&t).await.map_err(err400)?;
    let ch = choices(&l);
    let c = ch.models.iter().find(|c| c.files.iter().any(|f| f.path == want)).ok_or_else(|| err400(coded("err_hf_file_missing", &[&want], format!("{want} is not in this repository (or it is not a complete .gguf)."))))?;
    let mm = if b.mmproj.is_empty() {
        None
    } else {
        Some(ch.mmproj.iter().find(|f| f.path == b.mmproj).ok_or_else(|| err400(coded("err_hf_file_missing", &[&b.mmproj], format!("{} is not in this repository (or it is not a complete .gguf).", b.mmproj))))?)
    };
    let p = plan(&t, &l, c, mm, &st.paths.models).map_err(err400)?;
    st.downloads.start_files(st.paths.clone(), p.id.clone(), "hf", p.files, p.notes).map_err(err400)?;
    Ok(Json(json!({ "ok": true, "id": p.id, "name": p.first, "parts": p.parts, "total": p.total })))
}

#[derive(Deserialize)]
struct NameBody {
    name: String,
}

/// Deletes a model of the models folder with everything that belongs to it: all its shards, its companion `mmproj`, its
/// provenance note and the leftovers of an interrupted download. The model in use is refused.
async fn delete_model(State(st): State<Shared>, Json(b): Json<NameBody>) -> Result<Json<Value>, ApiErr> {
    if !valid_model_name(&b.name) {
        return Err(err400(coded("err_model_name", &[], "Invalid model name (use a .gguf file from the models folder).")));
    }
    let files = split::files_of(&st.paths.models, &b.name);
    if files.is_empty() {
        return Err((StatusCode::NOT_FOUND, coded("err_model_missing", &[&b.name], format!("Model not found: {}", b.name))));
    }
    let group: Vec<String> = split::names_of(&b.name).unwrap_or_else(|| vec![b.name.clone()]);
    {
        let s = st.settings.read().await;
        if !s.model.is_empty() && group.iter().any(|n| n.eq_ignore_ascii_case(&s.model)) {
            return Err(err400(coded("err_model_in_use", &[&b.name], format!("{} is the model in use. Choose another model first.", b.name))));
        }
    }
    // an extra resident model that holds the files leaves first; one that is answering keeps them
    if !crate::resident::release(&st, &group).await {
        return Err(err400(coded("err_model_in_use", &[&b.name], format!("{} is the model in use. Choose another model first.", b.name))));
    }
    let mut removed = 0;
    for f in &files {
        match std::fs::remove_file(f) {
            Ok(()) => removed += 1,
            Err(e) => return Err(err400(coded_owned("err_dl_io", vec![e.to_string()], format!("Could not read or write the file: {e}")))),
        }
    }
    Ok(Json(json!({ "ok": true, "removed": removed })))
}

#[cfg(test)]
#[path = "hf_tests.rs"]
mod hf_tests;
