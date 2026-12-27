//! Two short checks that need no model: the permissions of a new data folder (Unix: `0700` for folders, `0600` for files) and whether the
//! program reaches the two hosts it downloads from, with which list of certificates.

use std::{
    path::Path,
    time::{Duration, Instant},
};

use serde_json::json;

use super::{child, clip, gpu, is_stop, memory::plant, Ctx};
use crate::helpme::report::Status;

const LIMIT: Duration = Duration::from_secs(90);

/// `(relative name, is a folder, permission bits)` of everything below `root` (and the root, as "."), at most 200.
#[cfg(unix)]
pub fn modes(root: &Path) -> Vec<(String, bool, u32)> {
    use std::os::unix::fs::PermissionsExt;
    let mut out = vec![];
    let mut todo = vec![root.to_path_buf()];
    while let Some(p) = todo.pop() {
        let Ok(md) = std::fs::symlink_metadata(&p) else { continue };
        if md.file_type().is_symlink() || out.len() >= 200 {
            continue;
        }
        let name = p.strip_prefix(root).map(|r| r.display().to_string()).unwrap_or_default();
        out.push((if name.is_empty() { ".".to_string() } else { name }, md.is_dir(), md.permissions().mode() & 0o777));
        if md.is_dir() {
            todo.extend(std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()));
        }
    }
    out.sort();
    out
}
#[cfg(not(unix))]
pub fn modes(_root: &Path) -> Vec<(String, bool, u32)> {
    vec![]
}

/// What other users of the computer could read or change. The models are not private: a file there is only listed.
pub fn loose(list: &[(String, bool, u32)]) -> Vec<String> {
    list.iter()
        .filter(|(n, _, m)| m & 0o077 != 0 && !n.starts_with("models") && !plant(2))
        .map(|(n, dir, m)| format!("{} {n} is {m:03o} (expected {})", if *dir { "folder" } else { "file" }, if *dir { "700" } else { "600" }))
        .collect()
}

pub async fn files(ctx: &Ctx) {
    let j = &ctx.job;
    j.step("files", "Permissions of a new data folder");
    j.touch("files");
    if !cfg!(unix) {
        j.item("files", Status::Skipped, "permissions", "this system uses access lists, not permission bits", None);
        return;
    }
    let mut slot = None;
    let t0 = Instant::now();
    // the program makes the folder itself, saves its settings and one empty conversation, as in a first use
    let work = async {
        let up = child::start(ctx, "fresh", None, &[], &mut slot).await?;
        let started = t0.elapsed().as_secs_f64();
        let s = up.page(ctx, reqwest::Method::GET, "/api/settings", None).await?;
        up.page(ctx, reqwest::Method::PUT, "/api/settings", Some(s)).await?;
        up.page(ctx, reqwest::Method::POST, "/api/chats", Some(json!({}))).await?;
        let keys = ctx.tmp.join("fresh-keys");
        let mut all = modes(&up.home);
        all.extend(modes(&keys).into_iter().map(|(n, d, m)| (format!("keys/{n}"), d, m)));
        Ok::<_, String>((all, started))
    };
    let res = tokio::time::timeout(LIMIT, work).await.unwrap_or_else(|_| Err("the child instance did not answer in time".to_string()));
    if let Some(mut c) = slot {
        gpu::kill(&mut c).await;
    }
    match res {
        Ok((all, started)) => {
            j.line("files", &format!("A program started with an empty data folder answered after {started:.1} s and made: {}", all.iter().map(|(n, _, m)| format!("{n} {m:03o}")).collect::<Vec<_>>().join(", ")));
            let bad = loose(&all);
            if bad.is_empty() {
                j.item("files", Status::Pass, "permissions", &format!("{} files and folders, private to the user", all.len()), None);
            } else {
                j.item("files", Status::Finding, "permissions", &clip(&bad.join("; "), 600), None);
            }
        }
        Err(e) if is_stop(&e) => {}
        Err(e) => j.item("files", Status::Fail, "permissions", &clip(&e, 240), None),
    }
}

/// The hosts of the downloads. One request for the headers of each; nothing about the user is sent.
const HOSTS: [&str; 2] = ["https://huggingface.co/", "https://github.com/"];

pub async fn net(ctx: &Ctx) {
    let j = &ctx.job;
    j.step("net", "Secure connections");
    j.touch("net");
    let system = cfg!(feature = "system-certs");
    j.line("net", if system { "This program was built with the certificate store of the system: the results below include it." } else { "This program was built WITHOUT the certificate store of the system (the default): it trusts its own list and the file of BURITI_CA_FILE, if any. The store of the system is tested only by a build made with it." });
    let Some(rows) = j.or_stop(crate::netcfg::test_targets(&HOSTS)).await else { return };
    for r in rows {
        let host = r["target"].as_str().unwrap_or("").trim_start_matches("https://").trim_end_matches('/').to_string();
        let ok = r["ok"].as_bool() == Some(true);
        let why = format!("{} {}", r["kind"].as_str().unwrap_or("?"), crate::errcode::english(r["message"].as_str().unwrap_or("")));
        j.item("net", if ok { Status::Pass } else { Status::Finding }, &format!("connection to {host}"), &if ok { "answered over TLS".to_string() } else { clip(&why, 300) }, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fails with plant 2.
    #[test]
    fn a_file_others_can_read_is_named_and_the_models_are_not() {
        let l = |n: &str, d: bool, m: u32| (n.to_string(), d, m);
        assert!(loose(&[l(".", true, 0o700), l("settings.json", false, 0o600), l("models", true, 0o755), l("models/a.gguf", false, 0o644)]).is_empty());
        assert_eq!(loose(&[l("history", true, 0o755), l("history/x", false, 0o640)]), ["folder history is 755 (expected 700)", "file history/x is 640 (expected 600)"]);
    }

    #[cfg(unix)]
    #[test]
    fn the_walk_reads_the_bits_of_folders_and_files() {
        use std::os::unix::fs::PermissionsExt;
        let d = std::env::temp_dir().join(format!("buriti-modes-{}", std::process::id()));
        std::fs::create_dir_all(d.join("in")).unwrap();
        std::fs::write(d.join("in/f"), b"x").unwrap();
        for (p, m) in [(d.clone(), 0o700), (d.join("in"), 0o750), (d.join("in/f"), 0o604)] {
            std::fs::set_permissions(p, std::fs::Permissions::from_mode(m)).unwrap();
        }
        let got = modes(&d);
        std::fs::remove_dir_all(&d).unwrap();
        assert_eq!(got, [(".".to_string(), true, 0o700), ("in".to_string(), true, 0o750), ("in/f".to_string(), false, 0o604)]);
    }
}
