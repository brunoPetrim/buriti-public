//! `buriti search`: the public search of Hugging Face (`GET /api/models?search=...`, no account, no token, only the listing: nothing is
//! downloaded). It uses the HTTP client of the downloads (`hf::client`: only Hugging Face hosts, the network options of the settings)
//! and the base address of `hf::base()`, so `BURITI_HF_BASE` points it to a fake server in the tests.
//!
//! What the listing gives: the parameter count of a Safetensors or GGUF repository (`safetensors.total` / `gguf.total`; the size in
//! bytes of a repository is not in the listing, it is read when the model is pulled), the tags (licence as `license:<id>`, formats),
//! downloads, likes and whether the repository is gated (gated repositories cannot be pulled: no credentials are asked or stored).

use serde_json::{json, Value};

use super::ctx::CliError;

/// The most that is read from the answer.
const MAX_BODY: usize = 8 << 20;
const MAX_LIMIT: usize = 100;

#[derive(Debug, Clone, PartialEq)]
pub struct Hit {
    pub repo: String,
    pub downloads: u64,
    pub likes: u64,
    pub params: Option<u64>,
    /// `gguf`, `mlx`, `safetensors` (a repository with `mlx` is not listed as `safetensors` too)
    pub formats: Vec<&'static str>,
    pub license: Option<String>,
    pub gated: bool,
}

impl Hit {
    pub fn to_json(&self) -> Value {
        json!({ "repo": self.repo, "downloads": self.downloads, "likes": self.likes, "params": self.params, "formats": self.formats, "license": self.license, "gated": self.gated })
    }
}

/// `751632384` -> `752M`, `7615616512` -> `7.6B`.
pub fn params_text(n: u64) -> String {
    let f = n as f64;
    if n >= 10_000_000_000 {
        format!("{:.0}B", f / 1e9)
    } else if n >= 1_000_000_000 {
        format!("{:.1}B", f / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.0}M", f / 1e6)
    } else if n > 0 {
        format!("{:.0}K", f / 1e3)
    } else {
        "?".to_string()
    }
}

/// `1234567` -> `1.2M`.
pub fn count_text(n: u64) -> String {
    let f = n as f64;
    if n >= 1_000_000 {
        format!("{:.1}M", f / 1e6)
    } else if n >= 1_000 {
        format!("{:.1}K", f / 1e3)
    } else {
        n.to_string()
    }
}

fn formats_of(tags: &[&str], library: &str) -> Vec<&'static str> {
    let has = |t: &str| tags.contains(&t) || library == t;
    let mut f = Vec::new();
    if has("gguf") {
        f.push("gguf");
    }
    if has("mlx") {
        f.push("mlx");
    } else if has("safetensors") {
        f.push("safetensors");
    }
    f
}

/// The hits of an answer of the listing. Private repositories and entries without a plain `owner/name` are dropped.
pub fn parse_hits(v: &Value) -> Vec<Hit> {
    let Some(list) = v.as_array() else { return Vec::new() };
    list.iter()
        .filter_map(|m| {
            let repo = m["id"].as_str().or_else(|| m["modelId"].as_str())?.to_string();
            // a plain `owner/name` (the same rule as the address of `pull`), nothing that could leave the folder or name a file
            if !crate::hf::parse_repo_input(&repo).is_ok_and(|t| t.repo == repo && t.file.is_none()) || m["private"].as_bool() == Some(true) {
                return None;
            }
            let tags: Vec<&str> = m["tags"].as_array().map(|t| t.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
            let license = tags.iter().find_map(|t| t.strip_prefix("license:")).map(|l| l.chars().filter(|c| !c.is_control()).take(40).collect::<String>());
            let params = m["safetensors"]["total"].as_u64().or_else(|| m["gguf"]["total"].as_u64()).filter(|p| *p > 0);
            // `gated` is false, or the text "auto" / "manual"
            let gated = m["gated"].as_bool().unwrap_or_else(|| m["gated"].is_string());
            Some(Hit {
                repo,
                downloads: m["downloads"].as_u64().unwrap_or(0),
                likes: m["likes"].as_u64().unwrap_or(0),
                params,
                formats: formats_of(&tags, m["library_name"].as_str().unwrap_or("")),
                license,
                gated,
            })
        })
        .collect()
}

/// The URL of the search. `format`: `gguf`, `mlx` or `safetensors` narrows it with the `filter` of the listing.
pub fn search_url(base: &str, query: &str, format: Option<&str>, limit: usize) -> Result<reqwest::Url, CliError> {
    let mut u = reqwest::Url::parse(&format!("{}/api/models", base.trim_end_matches('/'))).map_err(|e| CliError::fail(format!("bad Hugging Face address: {e}")))?;
    {
        let mut q = u.query_pairs_mut();
        q.append_pair("search", query);
        q.append_pair("limit", &limit.clamp(1, MAX_LIMIT).to_string());
        q.append_pair("sort", "downloads");
        q.append_pair("direction", "-1");
        if let Some(f) = format {
            q.append_pair("filter", f);
        }
        for e in ["downloads", "likes", "tags", "library_name", "gated", "safetensors", "gguf"] {
            q.append_pair("expand[]", e);
        }
    }
    Ok(u)
}

/// Searches Hugging Face. `base` is `hf::base()` (the real site, or the fake one of a test).
pub async fn search(base: &str, query: &str, format: Option<&str>, limit: usize) -> Result<Vec<Hit>, CliError> {
    let url = search_url(base, query, format, limit)?;
    let shown = url.to_string();
    let mut resp = crate::hf::client().get(url).header("Accept", "application/json").send().await.map_err(|e| CliError::fail(crate::errcode::english(&crate::netfail::from_reqwest(&shown, &e))))?;
    if let Some(e) = crate::netfail::from_status(&shown, resp.status().as_u16(), resp.headers()) {
        return Err(CliError::fail(crate::errcode::english(&e)));
    }
    if resp.status().as_u16() != 200 {
        return Err(CliError::fail(format!("Hugging Face answered with an error ({})", resp.status().as_u16())));
    }
    let mut body: Vec<u8> = Vec::new();
    while let Some(c) = resp.chunk().await.map_err(|e| CliError::fail(crate::errcode::english(&crate::netfail::from_stream(&shown, &e))))? {
        body.extend_from_slice(&c);
        if body.len() > MAX_BODY {
            return Err(CliError::fail("Hugging Face sent an answer that is too large"));
        }
    }
    let v: Value = serde_json::from_slice(&body).map_err(|_| CliError::fail("Hugging Face sent an answer that is not JSON"))?;
    if !v.is_array() {
        return Err(CliError::fail(format!("Hugging Face refused the search: {}", v["error"].as_str().unwrap_or("unexpected answer"))));
    }
    let mut hits = parse_hits(&v);
    // the site filters by `filter`; a server that does not (or a repository whose tags differ) must not show the wrong kind
    if let Some(f) = format {
        hits.retain(|h| h.formats.contains(&f));
    }
    hits.truncate(limit);
    Ok(hits)
}
