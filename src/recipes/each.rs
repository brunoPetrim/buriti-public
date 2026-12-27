//! The files of a recipe (A63-RECIPES): the checks of a picture, a recording or a folder that the person picked, the list a `for_each` step goes
//! over, the names of the files that a repeated `save` writes, the copy of a picture or a recording to the chosen folder, and the lines that a
//! `rank` step sorts. Only paths go around: nothing here reads a whole media file into memory.

use std::path::{Path, PathBuf};

use super::{
    plant63, save_target,
    types::{ext_of, FileKind, Kind},
};
use crate::{errcode::coded, search::walk};

/// Largest recording a recipe reads (a WAV of five minutes, the longest the engines take, is far below this).
pub const MAX_AUDIO_BYTES: u64 = 300 * 1024 * 1024;
/// How many names of a folder are looked at.
const MAX_ENTRIES: usize = 20_000;

fn bad_file(why: &str) -> String {
    coded("err_recipe_file", &[why], format!("The document could not be read: {why}."))
}

/// A path the person picked, checked: local, absolute, there, and not part of the program's own data.
fn checked(path: &Path, deny: &[PathBuf]) -> Result<PathBuf, String> {
    crate::fsafe::local_abs_path(path)?;
    if !path.is_absolute() || path.to_string_lossy().contains('\0') {
        return Err(bad_file("choose the full path of a document"));
    }
    let real = path.canonicalize().map_err(|_| bad_file("the file was not found"))?;
    if deny.iter().any(|d| real.starts_with(d)) {
        return Err(bad_file("this file is part of the program's own data"));
    }
    Ok(real)
}

fn kind_matches(name: &str, what: FileKind) -> bool {
    let e = ext_of(name);
    match what {
        FileKind::Image => matches!(e.as_str(), "png" | "jpg" | "jpeg"),
        FileKind::Audio => e == "wav",
        FileKind::Text => walk::kind_of(name).is_some(),
    }
}

/// A picture (PNG or JPEG) or a recording (WAV): the extension, the first bytes and the size are checked; the canonical path comes back.
pub fn media_file(path: &Path, kind: Kind, deny: &[PathBuf]) -> Result<PathBuf, String> {
    use std::io::Read;
    let real = checked(path, deny)?;
    let name = real.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
    let (what, max, no) = match kind {
        Kind::Audio => (FileKind::Audio, MAX_AUDIO_BYTES, "this is not a WAV recording"),
        _ => (FileKind::Image, crate::image::MAX_FILE_BYTES as u64, "this is not a PNG or JPEG picture"),
    };
    if !kind_matches(&name, what) {
        return Err(bad_file(no));
    }
    let meta = std::fs::metadata(&real).map_err(|_| bad_file("the file was not found"))?;
    if !meta.is_file() {
        return Err(bad_file("this is not a file"));
    }
    if meta.len() > max {
        return Err(bad_file("the file is too large"));
    }
    let mut head = Vec::new();
    std::fs::File::open(&real).and_then(|f| f.take(12).read_to_end(&mut head)).map_err(|e| bad_file(&e.to_string()))?;
    let ok = match what {
        FileKind::Audio => head.starts_with(b"RIFF") && head.get(8..12) == Some(b"WAVE".as_slice()),
        _ => head.starts_with(b"\x89PNG\r\n\x1a\n") || head.starts_with(&[0xFF, 0xD8, 0xFF]),
    };
    if !ok {
        return Err(bad_file(no));
    }
    Ok(real)
}

/// The files of `dir` that a loop goes over: only the ones directly in it, of the kind asked for, by name; no hidden file and no link (a link could
/// lead out of the folder). Returns at most `limit` and how many were left out.
pub fn list_folder(dir: &Path, what: FileKind, limit: usize, deny: &[PathBuf]) -> Result<(Vec<PathBuf>, usize), String> {
    let real = checked(dir, deny)?;
    if !real.is_dir() {
        return Err(bad_file("this is not a folder"));
    }
    let mut all: Vec<(String, PathBuf)> = vec![];
    for e in std::fs::read_dir(&real).map_err(|e| bad_file(&e.to_string()))?.flatten().take(MAX_ENTRIES) {
        let name = e.file_name().to_string_lossy().to_string();
        // `file_type` of a directory entry does not follow links
        let plain = e.file_type().is_ok_and(|t| t.is_file());
        if plain && !name.starts_with('.') && kind_matches(&name, what) {
            all.push((name.to_lowercase(), e.path()));
        }
    }
    if all.is_empty() {
        return Err(coded("err_recipe_no_files", &[], "The folder has no file of the kind this recipe works on."));
    }
    all.sort();
    let left = if plant63(30) { 0 } else { all.len().saturating_sub(limit) };
    all.truncate(if plant63(30) { usize::MAX } else { limit });
    Ok((all.into_iter().map(|(_, p)| p).collect(), left))
}

/// The name of a file that a repeated `save` writes: `notes.txt` for the third file `Trip 1.png` is `notes_003_Trip_1.txt`, so the results of two
/// files never have the same name and it is clear which one is which.
pub fn numbered_name(name: &str, index: usize, source: &str) -> String {
    if plant63(31) {
        return name.to_string();
    }
    let (stem, ext) = name.rsplit_once('.').unwrap_or((name, "txt"));
    let from = source.rsplit_once('.').map(|(s, _)| s).unwrap_or(source);
    let from: String = from.chars().map(|c| if c.is_alphanumeric() || c == '-' { c } else { '_' }).take(40).collect();
    let tail = format!("_{:03}_{from}", index + 1);
    // the date and time still have to fit after it (`stamped_name`)
    let room = super::MAX_FILENAME_CHARS.saturating_sub(tail.chars().count() + ext.len() + 1 + 16);
    let stem: String = stem.chars().take(room.max(1)).collect();
    format!("{stem}{tail}.{ext}")
}

/// Copies a picture or a recording to the chosen folder. ALWAYS a new file: when the name is taken a number is added, whatever the person confirmed
/// for the texts. The extension is the one of the real file (a JPEG photo saved as `x.png` stays a `.jpg`); a picture that this run drew also has a
/// WebP version when the recipe saves one.
pub fn save_media(dir: &Path, name: &str, src: &Path, deny: &[PathBuf]) -> Result<PathBuf, String> {
    let wanted = save_target(dir, name, if plant63(23) { &[] } else { deny })?;
    let webp = src.with_extension("webp");
    let src = if ext_of(name) == "webp" && webp.is_file() { webp.as_path() } else { src };
    let ext = ext_of(&src.to_string_lossy());
    if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "wav") {
        return Err(bad_file("this is not a picture or a recording"));
    }
    let werr = |e: std::io::Error| coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}"));
    let stem = wanted.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let folder = wanted.parent().ok_or_else(|| super::bad_name(name))?;
    for n in 1..=99u32 {
        let target = folder.join(if n == 1 { format!("{stem}.{ext}") } else { format!("{stem}_{n}.{ext}") });
        if plant63(22) {
            std::fs::copy(src, &target).map_err(werr)?;
            return Ok(target);
        }
        let mut out = match std::fs::OpenOptions::new().write(true).create_new(true).open(&target) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(werr(e)),
        };
        let copied = std::fs::File::open(src).and_then(|mut f| std::io::copy(&mut f, &mut out));
        if let Err(e) = copied {
            drop(out);
            // only the unfinished file that was just created here
            let _ = std::fs::remove_file(&target);
            return Err(werr(e));
        }
        return Ok(target);
    }
    Err(coded("err_recipe_exists", &[name], format!("The file '{name}' already exists in that folder. Replace it, or choose another folder.")))
}

/// The items a `rank` step sorts: the paragraphs when the text has blank lines, else the lines.
pub fn items_of(text: &str) -> Vec<String> {
    let t = text.replace("\r\n", "\n");
    let split = |sep: &str| t.split(sep).map(str::trim).filter(|x| !x.is_empty()).map(str::to_string).collect::<Vec<_>>();
    let paragraphs = split("\n\n");
    if paragraphs.len() > 1 {
        paragraphs
    } else {
        split("\n")
    }
}

/// The folder of the files that the runs make (`<data>/recipes-work`): one folder per run, emptied when the next run starts and when the program starts.
pub fn work_root(home: &Path) -> PathBuf {
    home.join("recipes-work")
}

/// Removes what earlier runs left. The folder is the program's own; a link in its place is not followed.
pub fn clean_work(home: &Path) {
    let root = work_root(home);
    if std::fs::symlink_metadata(&root).is_ok_and(|m| m.is_dir()) {
        let _ = std::fs::remove_dir_all(&root);
    }
}

pub fn new_work(home: &Path, run: u64) -> Result<PathBuf, String> {
    let dir = work_root(home).join(run.to_string());
    crate::fsafe::ensure_private_dir(&dir).map_err(|e| coded("err_recipe_write", &[&e.to_string()], format!("Could not write the file: {e}")))?;
    Ok(dir)
}
