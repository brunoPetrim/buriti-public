//! What may be indexed and how it is read (D104): the walk of the chosen file or folder, with strict limits, and the
//! text of each file. Nothing outside the chosen folder is ever opened: symbolic links and junctions are not followed,
//! and every file is checked again (canonical path) just before it is read.

use std::{
    io::Read,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

use crate::errcode::coded;

/// Supported files in one index.
pub const MAX_FILES: usize = 2_000;
/// Directory entries visited (a folder full of photos must not take forever just to be refused).
pub const MAX_ENTRIES: usize = 50_000;
/// Folder levels below the chosen one.
pub const MAX_DEPTH: usize = 8;
/// A text or code file.
pub const MAX_TEXT_BYTES: u64 = 5 * 1024 * 1024;
/// A PDF or DOCX (read in the isolated child process).
pub const MAX_DOC_BYTES: u64 = crate::pdf::INDEX_MAX_BYTES as u64;
/// Sum of the sizes of the supported files.
pub const MAX_TOTAL_BYTES: u64 = 500 * 1024 * 1024;
/// Characters kept from one file (the same cap as an attachment).
pub const MAX_FILE_CHARS: usize = crate::attach::MAX_PDF_TEXT_CHARS;

const CODE_EXT: &str = "js mjs cjs jsx ts tsx py rs go java kt kts c h cc cpp cxx hpp hh cs php rb sh bash zsh bat cmd ps1 psm1 sql swift lua r pl scala dart vue svelte html htm css scss sass less xml svg json jsonc jsonl yaml yml toml ini cfg conf properties gradle cmake mk dockerfile tf proto graphql ex exs erl hs clj groovy vb asm";
const TEXT_EXT: &str = "txt md markdown rst tex csv tsv log srt vtt";
const TEXT_NAMES: &str = "dockerfile makefile license readme changelog authors notice";
/// Folders that hold generated or third-party files, never the user's documents.
const SKIP_DIRS: [&str; 3] = ["node_modules", "target", "__pycache__"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    Pdf,
    Docx,
    /// PNG or JPEG: only walked when images were asked for, read by a vision model (ROADMAP 26)
    Image,
}

impl Kind {
    pub fn max_bytes(self) -> u64 {
        match self {
            Kind::Text => MAX_TEXT_BYTES,
            Kind::Pdf | Kind::Docx => MAX_DOC_BYTES,
            Kind::Image => crate::image::MAX_FILE_BYTES as u64,
        }
    }
}

/// The kind of a file by its name; `None` = not searchable (images, audio, binaries...).
pub fn kind_of(name: &str) -> Option<Kind> {
    let n = name.to_ascii_lowercase();
    let Some((_, ext)) = n.rsplit_once('.') else {
        return TEXT_NAMES.split(' ').any(|x| x == n).then_some(Kind::Text);
    };
    match ext {
        "pdf" => Some(Kind::Pdf),
        "docx" => Some(Kind::Docx),
        e if CODE_EXT.split(' ').chain(TEXT_EXT.split(' ')).any(|x| x == e) => Some(Kind::Text),
        _ => None,
    }
}

/// `kind_of`, plus pictures when they were asked for.
fn kind_with(name: &str, images: bool) -> Option<Kind> {
    let n = name.to_ascii_lowercase();
    #[cfg(test)]
    let images = images || crate::photos::plant(12);
    if images && [".png", ".jpg", ".jpeg"].iter().any(|e| n.ends_with(e)) {
        return Some(Kind::Image);
    }
    kind_of(name)
}

#[derive(Clone, Debug)]
pub struct Found {
    /// path inside the chosen folder, with `/`; for a single file, its name
    pub rel: String,
    pub path: PathBuf,
    pub size: u64,
    /// modification time in nanoseconds since 1970 (0 = unknown)
    pub mtime: u64,
    pub kind: Kind,
}

#[derive(Debug, Default)]
pub struct Walk {
    pub is_dir: bool,
    /// pictures were walked too
    pub images: bool,
    /// canonical form of the chosen path; every file read must stay inside it
    pub root: PathBuf,
    pub files: Vec<Found>,
    /// files of other types
    pub unsupported: usize,
    /// supported files above the size limit
    pub too_big: Vec<String>,
    /// symbolic links and junctions that were not followed
    pub links: usize,
    /// folders below the depth limit
    pub too_deep: usize,
}

impl Walk {
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|f| f.size).sum()
    }
}

#[derive(Clone, Copy)]
pub struct Limits {
    pub files: usize,
    pub entries: usize,
    pub depth: usize,
    pub total_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits { files: MAX_FILES, entries: MAX_ENTRIES, depth: MAX_DEPTH, total_bytes: MAX_TOTAL_BYTES }
    }
}

pub fn mtime_of(m: &std::fs::Metadata) -> u64 {
    m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos() as u64).unwrap_or(0)
}

fn bad_path() -> String {
    coded("err_search_path", &[], "Choose the full path of an existing file or folder.")
}

fn too_many(limit: usize) -> String {
    coded("err_search_many", &[&limit.to_string()], format!("Too many files (limit of {limit}). Choose a smaller folder."))
}

fn too_much(bytes: u64) -> String {
    let mb = (bytes / (1024 * 1024)).to_string();
    coded("err_search_big", &[&mb], format!("The documents hold too much data (limit of {mb} MB). Choose a smaller folder."))
}

/// Walks `path` without reading any content. `exclude` = canonical folders that are never indexed (Buriti's own data and
/// the folder of the keys).
pub fn walk(path: &str, exclude: &[PathBuf], limits: Limits) -> Result<Walk, String> {
    walk_with(path, exclude, limits, false)
}

/// `images`: also list PNG and JPEG files (the search that reads pictures, and the photo search).
pub fn walk_with(path: &str, exclude: &[PathBuf], limits: Limits, images: bool) -> Result<Walk, String> {
    let p = Path::new(path.trim().trim_matches('"'));
    if !p.is_absolute() || path.contains('\0') || crate::fsafe::is_non_local_spelling(&p.to_string_lossy()) {
        return Err(bad_path());
    }
    let root = p.canonicalize().map_err(|_| bad_path())?;
    if exclude.iter().any(|x| root.starts_with(x)) {
        return Err(bad_path());
    }
    let meta = std::fs::metadata(&root).map_err(|_| bad_path())?;
    let mut w = Walk { root: root.clone(), is_dir: meta.is_dir(), images, ..Walk::default() };

    if meta.is_file() {
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).ok_or_else(bad_path)?;
        let kind = kind_with(&name, images).ok_or_else(|| coded("err_search_type", &[], "This file type cannot be searched (only text, code, PDF and DOCX)."))?;
        if meta.len() > kind.max_bytes() {
            return Err(too_much(kind.max_bytes()));
        }
        w.files.push(Found { rel: name, path: root, size: meta.len(), mtime: mtime_of(&meta), kind });
        return Ok(w);
    }
    if !meta.is_dir() {
        return Err(bad_path());
    }

    let mut stack = vec![(root.clone(), String::new(), 0usize)];
    let mut seen = 0usize;
    let mut total = 0u64;
    while let Some((dir, prefix, depth)) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            seen += 1;
            if seen > limits.entries {
                return Err(too_many(limits.files));
            }
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            // `file_type` does not follow links; on Windows a junction also reports as a link
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_symlink() {
                w.links += 1;
                continue;
            }
            let rel = if prefix.is_empty() { name.clone() } else { format!("{prefix}/{name}") };
            let full = e.path();
            if exclude.iter().any(|x| full.starts_with(x)) {
                continue; // Buriti's own data and key files
            }
            if ft.is_dir() {
                if SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                if depth + 1 > limits.depth {
                    w.too_deep += 1;
                    continue;
                }
                stack.push((full, rel, depth + 1));
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Some(kind) = kind_with(&name, images) else {
                w.unsupported += 1;
                continue;
            };
            let Ok(m) = e.metadata() else { continue };
            if m.len() > kind.max_bytes() {
                w.too_big.push(rel);
                continue;
            }
            if w.files.len() >= limits.files {
                return Err(too_many(limits.files));
            }
            total += m.len();
            if total > limits.total_bytes {
                return Err(too_much(limits.total_bytes));
            }
            w.files.push(Found { rel, path: full, size: m.len(), mtime: mtime_of(&m), kind });
        }
    }
    w.files.sort_by(|a, b| a.rel.cmp(&b.rel));
    Ok(w)
}

/// The bytes of one found file, only if it still lies inside the chosen path and is within its size limit.
pub fn read_inside(root: &Path, f: &Found) -> Result<Vec<u8>, String> {
    let gone = || coded("err_search_file", &["the file is gone or moved"], "Could not read the file: the file is gone or moved");
    let real = f.path.canonicalize().map_err(|_| gone())?;
    if !real.starts_with(root) {
        return Err(coded("err_search_file", &["it points outside the chosen folder"], "Could not read the file: it points outside the chosen folder"));
    }
    let file = std::fs::File::open(&real).map_err(|e| coded("err_search_file", &[&e.to_string()], format!("Could not read the file: {e}")))?;
    let mut out = Vec::new();
    file.take(f.kind.max_bytes() + 1).read_to_end(&mut out).map_err(|e| coded("err_search_file", &[&e.to_string()], format!("Could not read the file: {e}")))?;
    if out.len() as u64 > f.kind.max_bytes() {
        return Err(too_much(f.kind.max_bytes()));
    }
    Ok(out)
}

/// Plain text and code: strict UTF-8 without NUL bytes, like an attachment.
pub fn plain_text(bytes: &[u8]) -> Result<String, String> {
    let b = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(bytes);
    let binary = || coded("err_search_binary", &[], "The file is not UTF-8 text.");
    if b.contains(&0) {
        return Err(binary());
    }
    String::from_utf8(b.to_vec()).map_err(|_| binary())
}

/// Reads the text of one file. PDF and DOCX go to the isolated child processes; `doc` is injected because unit tests
/// cannot run the binary again.
pub fn extract_with(bytes: &[u8], kind: Kind, doc: &dyn Fn(&[u8], Kind) -> Result<String, String>) -> Result<String, String> {
    let text = match kind {
        Kind::Text => plain_text(bytes)?,
        Kind::Pdf | Kind::Docx | Kind::Image => doc(bytes, kind)?,
    };
    Ok(match text.char_indices().nth(MAX_FILE_CHARS) {
        Some((cut, _)) => text[..cut].to_string(),
        None => text,
    })
}

/// The production reader of PDF and DOCX: the same child processes as the attachments, with the larger size limit.
pub fn doc_via_child(bytes: &[u8], kind: Kind) -> Result<String, String> {
    match kind {
        Kind::Pdf => {
            if !bytes[..bytes.len().min(1024)].windows(5).any(|w| w == b"%PDF-") {
                return Err(coded("err_attach_notpdf", &[], "The file does not look like a PDF."));
            }
            crate::pdf::extract_large_via_child(bytes).map_err(|e| {
                if crate::pdf::is_final_message(&e) {
                    e
                } else {
                    coded("err_attach_pdf", &[&e], format!("Could not read the PDF: {e}"))
                }
            })
        }
        Kind::Docx => {
            if bytes.starts_with(&[0xD0, 0xCF, 0x11, 0xE0]) {
                return Err(crate::docx::msg_protected());
            }
            if !bytes.starts_with(b"PK") {
                return Err(coded("err_attach_notdocx", &[], "The file does not look like a Word document (.docx)."));
            }
            crate::docx::extract_large_via_child(bytes).map_err(|e| {
                if crate::docx::is_final_message(&e) {
                    e
                } else {
                    coded("err_attach_docx", &[&e], format!("Could not read the Word document: {e}"))
                }
            })
        }
        Kind::Text => plain_text(bytes),
        Kind::Image => Err(coded("err_search_notext", &[], "No text in this file (scanned pages and images are not read).")),
    }
}
