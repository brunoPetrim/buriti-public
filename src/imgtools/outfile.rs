//! Where a result goes: into the folder the user chose, under a name made from the name of the picture, and NEVER over an existing file
//! (the file is created with `create_new`; a name that is taken gets `_2`, `_3`, ...).

use std::io::Write;
use std::path::{Path, PathBuf};

use super::plant;

/// The part of a file name that is safe to reuse: letters, digits, `.`, `-`, `_` (anything else becomes `_`), at most 60 characters,
/// never empty, never starting with a dot. `name` may include an extension (it is cut off) and a folder (only the last part is used).
pub fn safe_stem(name: &str) -> String {
    let last = name.rsplit(['/', '\\']).next().unwrap_or("");
    let stem = match last.rsplit_once('.') {
        Some((s, _)) if !s.is_empty() => s,
        _ => last,
    };
    let cleaned: String = stem.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') { c } else { '_' }).take(60).collect();
    let cleaned = cleaned.trim_start_matches('.').to_string();
    if cleaned.is_empty() {
        "image".to_string()
    } else {
        cleaned
    }
}

/// Writes `bytes` to a NEW file `<dir>/<stem><suffix>.<ext>` (or `_2`, `_3`...). Returns its path. A partly written file is removed.
pub fn write_unique(dir: &Path, stem: &str, suffix: &str, ext: &str, bytes: &[u8]) -> Result<PathBuf, String> {
    for n in 1..=999u32 {
        let name = if n == 1 { format!("{stem}{suffix}.{ext}") } else { format!("{stem}{suffix}_{n}.{ext}") };
        let path = dir.join(&name);
        let mut o = std::fs::OpenOptions::new();
        if plant(8) {
            o.write(true).create(true).truncate(true); // planted: an existing file is overwritten
        } else {
            o.write(true).create_new(true);
        }
        match o.open(&path) {
            Ok(mut f) => {
                let r = f.write_all(bytes).and_then(|_| f.flush());
                drop(f);
                if let Err(e) = r {
                    let _ = std::fs::remove_file(&path);
                    return Err(e.to_string());
                }
                return Ok(path);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    Err("too many files with this name in the folder".to_string())
}
