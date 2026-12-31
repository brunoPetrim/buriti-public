//! Development only: with `BURITI_WEB_DIR=<folder>` the page and its scripts are read from that folder on EVERY request, instead of from the copies
//! that are compiled into the program. Changing `web/recipes.js` and pressing F5 then shows the change at once, with no compile and no restart.
//! It is read from the environment only (never from the web or from the settings), it serves only the fixed list of names below (so no path
//! can be asked for), and it changes nothing when the variable is not set. The normal program never reads a file of the folder `web/`.
//! A program compiled with `BURITI_NO_EMBED=1` (`embed.rs`) carries no copy, so there the folder `web/` of the repository is the default.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The only names that can come from the folder (with the files of `page_files::LANG`): the same files that are compiled in.
pub const NAMES: &[&str] = &[
    "index.html", "search.js", "photos.js", "report.js", "organize.js", "markdown.js",
    "licence.js", "scores.js", "tried.js", "memory.js", "lowprec.js", "speak.js", "quantize.js", "qr.js", "linktest.js", "lan.js", "dev.js", "named-models.js", "helpme.js",
    "imagegen.js", "audiogen.js", "imgtools.js", "imgselect.js", "diar.js", "videogen.js", "videogen-create.js", "recipes-steps.js", "recipes.js", "compare.js", "machines.js",
    "chatio.js", "sheets.js", "interp.js", "forecast.js", "lora.js", "autostart.js", "connect.js", "json-answer.js", "adapters.js", "advisor.js", "transcribe-chat.js", "runlog.js",
    "fit-speed.js", "remember.js", "mcp.js", "agent.js", "translate-models.js", "opus-mt.js", "batchjob.js", "distill.js", "grpo.js", "tinytrain.js", "guard.js", "cohere.js", "qwenasr.js", "tinyasr.js", "teach.js", "evals.js",
    "api-files.js", "health.js", "update.js",
];

/// The folder of the variable (read once; it must exist). A line on the console says that the mode is on.
pub fn dir() -> Option<&'static Path> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| {
        let Ok(v) = std::env::var("BURITI_WEB_DIR") else { return repo_web() };
        let p = PathBuf::from(v.trim());
        if p.is_dir() {
            eprintln!("[dev] the web files are read from {} on every request (BURITI_WEB_DIR); this is for developing the interface only", p.display());
            Some(p)
        } else {
            eprintln!("[dev] BURITI_WEB_DIR is not a folder: ignored");
            repo_web()
        }
    })
    .as_deref()
}

/// The folder without the variable: none, unless the program carries no copy of the files.
#[cfg(not(buriti_no_embed))]
fn repo_web() -> Option<PathBuf> {
    None
}
#[cfg(buriti_no_embed)]
fn repo_web() -> Option<PathBuf> {
    Some(crate::embed::repo_root().join("web"))
}

/// The text of the file `name`: from `dir` when it is given, the name is one of `NAMES` and the file can be read; else the embedded copy.
pub fn from_dir(dir: Option<&Path>, name: &str, embedded: &'static str) -> String {
    if let Some(d) = dir {
        if plant(1) || NAMES.contains(&name) || crate::page_files::LANG.iter().any(|(n, _)| *n == name) {
            if let Ok(s) = std::fs::read_to_string(d.join(name)) {
                return s;
            }
        }
    }
    embedded.to_string()
}

/// What the routes call: the file of the development folder, or the embedded copy.
pub fn asset(name: &str, embedded: &'static str) -> String {
    from_dir(dir(), name, embedded)
}

/// Test hook: `BURITI_PLANT_A18_WEBDEV=1` serves any name from the folder (only in test builds).
#[cfg(test)]
fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A18_WEBDEV").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("buriti-webdev-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn without_a_folder_the_embedded_copy_is_served() {
        assert_eq!(from_dir(None, "recipes.js", "EMBEDDED"), "EMBEDDED");
    }

    #[test]
    fn a_listed_file_is_read_from_the_folder_each_time() {
        let d = tmp("read");
        std::fs::write(d.join("recipes.js"), "ONE").unwrap();
        assert_eq!(from_dir(Some(&d), "recipes.js", "EMBEDDED"), "ONE");
        std::fs::write(d.join("recipes.js"), "TWO").unwrap();
        assert_eq!(from_dir(Some(&d), "recipes.js", "EMBEDDED"), "TWO", "no cache: the next request sees the edit");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a_missing_file_falls_back_and_an_unlisted_name_is_never_read() {
        let d = tmp("names");
        assert_eq!(from_dir(Some(&d), "dev.js", "EMBEDDED"), "EMBEDDED", "the folder has no such file");
        std::fs::write(d.join("secret.txt"), "SECRET").unwrap();
        std::fs::write(d.join("api-key.txt"), "KEY").unwrap();
        for n in ["secret.txt", "api-key.txt", "../secret.txt", "..\\secret.txt", "", "recipes.js/../secret.txt"] {
            assert_eq!(from_dir(Some(&d), n, "EMBEDDED"), "EMBEDDED", "{n:?}");
        }
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn every_listed_name_is_a_file_of_the_web_folder() {
        let web = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
        for n in NAMES {
            assert!(web.join(n).is_file(), "{n} is listed but is not in web/");
        }
    }
}
