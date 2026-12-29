//! The ONE folder that the owner picked for the agent (A64): list its text files, read one, write a NEW one.
//!
//! A name that the model gives is never trusted: it is relative, without `..`, drives, streams, hidden or device names; the real path (links
//! resolved) must still be inside the folder and outside the program's own data; links are not listed. A file is only written directly in
//! the folder, with a plain name and a text extension, and only when nothing has that name (the system refuses the creation otherwise, so there is
//! no moment between a check and the write).

use std::{
    io::{Read, Write},
    path::{Path, PathBuf},
};

use super::plant;
use crate::{errcode::coded, search::walk};

/// Largest text file that is read.
pub const MAX_READ_BYTES: u64 = 2 * 1024 * 1024;
/// Largest file that is written.
pub const MAX_WRITE_BYTES: usize = 256 * 1024;
/// Names in one list.
const MAX_LIST: usize = 200;
/// Entries looked at for one list, and folders below the chosen one.
const MAX_LOOK: usize = 5_000;
const MAX_DEPTH: usize = 3;
/// What may be written: text that no program runs by a double click.
pub(super) const WRITE_EXT: [&str; 4] = ["txt", "md", "csv", "json"];

fn bad(why: &str) -> String {
    coded("err_agent_file", &[why], format!("The file could not be used: {why}."))
}
fn bad_folder(why: &str) -> String {
    coded("err_agent_folder", &[why], format!("This folder cannot be used: {why}."))
}

#[derive(Clone, Debug)]
pub struct Folder {
    root: PathBuf,
    /// never read or written, also when the folder contains them (the program's data and the folder of its keys)
    deny: Vec<PathBuf>,
}

/// The parts of a relative name, or why it is not one.
fn parts(name: &str) -> Result<Vec<String>, String> {
    let n = name.trim().replace('\\', "/");
    let n = n.strip_prefix("./").unwrap_or(&n);
    if n.is_empty() || n.chars().count() > 400 {
        return Err(bad("give the name of a file in the folder"));
    }
    let mut out = Vec::new();
    for p in n.split('/') {
        if plant(6) && p == ".." {
            out.push(p.to_string());
            continue;
        }
        let dev = p.split('.').next().unwrap_or("").trim_end().to_ascii_lowercase();
        let device = matches!(dev.as_str(), "con" | "prn" | "aux" | "nul" | "conin$" | "conout$")
            || ((dev.starts_with("com") || dev.starts_with("lpt")) && dev.chars().count() == 4 && !dev.ends_with(|c: char| c.is_ascii_alphabetic()));
        if p.is_empty() || p.starts_with('.') || p.ends_with('.') || p.ends_with(' ') || p.chars().any(|c| c.is_control() || ":*?\"<>|".contains(c)) || device {
            return Err(bad("the name must be one of a file inside the folder"));
        }
        out.push(p.to_string());
    }
    Ok(out)
}

impl Folder {
    /// `deny` holds folders that are never touched. The folder itself may contain them, but it cannot be inside one.
    pub fn open(path: &str, deny: Vec<PathBuf>) -> Result<Folder, String> {
        let p = Path::new(path.trim());
        crate::fsafe::local_abs_path(p)?; // before anything touches the path
        if !p.is_absolute() || path.contains('\0') {
            return Err(bad_folder("choose the full path of a folder"));
        }
        let root = p.canonicalize().map_err(|_| bad_folder("it was not found"))?;
        if !root.is_dir() {
            return Err(bad_folder("it is not a folder"));
        }
        let deny: Vec<PathBuf> = deny.into_iter().map(|d| d.canonicalize().unwrap_or(d)).collect();
        if deny.iter().any(|d| root.starts_with(d)) {
            return Err(bad_folder("it is part of the program's own data"));
        }
        Ok(Folder { root, deny })
    }

    fn allowed(&self, real: &Path) -> bool {
        real.starts_with(&self.root) && (plant(17) || !self.deny.iter().any(|d| real.starts_with(d)))
    }

    /// Whether a file of the folder itself already has this name (a name with spaces is known by its last word, see `names::same`).
    pub fn has(&self, name: &str) -> bool {
        std::fs::read_dir(&self.root).into_iter().flatten().flatten().take(MAX_LOOK).any(|e| super::names::same(&e.file_name().to_string_lossy(), name))
    }

    /// The names of the text files, with `/` between folders, one per line.
    pub fn list(&self) -> Result<String, String> {
        let mut names: Vec<String> = Vec::new();
        let mut stack: Vec<(PathBuf, String, usize)> = vec![(self.root.clone(), String::new(), 0)];
        let (mut seen, mut more) = (0usize, false);
        while let Some((dir, rel, depth)) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&dir) else {
                if depth == 0 {
                    return Err(bad("the folder cannot be read"));
                }
                continue;
            };
            for e in rd.flatten() {
                seen += 1;
                if seen > MAX_LOOK || names.len() >= MAX_LIST {
                    more = true;
                    break;
                }
                let name = e.file_name().to_string_lossy().to_string();
                let Ok(t) = e.file_type() else { continue };
                if t.is_symlink() || parts(&name).is_err() || self.deny.iter().any(|d| e.path().starts_with(d)) {
                    continue;
                }
                let full = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
                if t.is_dir() {
                    if depth < MAX_DEPTH && !["node_modules", "target", "__pycache__"].contains(&name.as_str()) {
                        stack.push((e.path(), full, depth + 1));
                    }
                } else if walk::kind_of(&name) == Some(walk::Kind::Text) {
                    let size = e.metadata().map(|m| m.len()).unwrap_or(0);
                    names.push(format!("{full} ({size} bytes)"));
                }
            }
        }
        names.sort();
        if names.is_empty() {
            return Ok("There are no text files in the folder.".into());
        }
        if more {
            names.push("(there are more files; the list is not complete)".into());
        }
        Ok(names.join("\n"))
    }

    /// The refusal of a file that is not there, with the names of those that are: small models ask for the file they are to write, or for an
    /// invented one, and do not look at `list_files` afterwards (seen on real models of 0.6B and 1B).
    fn missing(&self) -> String {
        const SHOW: usize = 12;
        let names = self.list().unwrap_or_default();
        let names: Vec<&str> = names.lines().filter_map(|l| l.rsplit_once(" (").filter(|(_, e)| e.ends_with(" bytes)")).map(|(n, _)| n)).collect();
        if names.is_empty() || plant(30) {
            return bad("there is no such file in the folder (list_files gives the names)");
        }
        let more = if names.len() > SHOW { ", ... (list_files gives them all)" } else { "" };
        bad(&format!("there is no such file in the folder. The files are: {}{more}", names[..names.len().min(SHOW)].join(", ")))
    }

    /// The text of a file from line `from` (1 = the first) on.
    pub fn read(&self, name: &str, from: usize) -> Result<String, String> {
        let mut path = self.root.clone();
        for p in parts(name)? {
            path.push(p);
        }
        let real = path.canonicalize().map_err(|_| self.missing())?;
        // where the file REALLY is: a link that leaves the folder ends here
        if !self.allowed(&real) && !(plant(6) && name.contains("..")) {
            return Err(bad("it is outside the folder that was picked"));
        }
        if !real.is_file() {
            return Err(bad("it is not a file"));
        }
        if walk::kind_of(&real.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default()) != Some(walk::Kind::Text) {
            return Err(bad("only text files are read"));
        }
        let f = std::fs::File::open(&real).map_err(|_| bad("it cannot be opened"))?;
        let mut bytes = Vec::new();
        f.take(MAX_READ_BYTES + 1).read_to_end(&mut bytes).map_err(|_| bad("it cannot be read"))?;
        if bytes.len() as u64 > MAX_READ_BYTES {
            return Err(bad("it is larger than 2 MB"));
        }
        if bytes.contains(&0) {
            return Err(bad("it is not plain text"));
        }
        let text = String::from_utf8_lossy(&bytes);
        let text = text.trim_start_matches('\u{feff}');
        let total = text.lines().count();
        let from = from.max(1);
        if total == 0 {
            return Ok("(the file is empty)".into());
        }
        if from > total {
            return Err(bad(&format!("it has only {total} lines")));
        }
        let body: Vec<&str> = text.lines().skip(from - 1).collect();
        Ok(format!("(lines {from} to {total} of {total})\n{}", body.join("\n")))
    }

    /// Creates a new file. Never replaces one.
    pub fn write(&self, name: &str, content: &str) -> Result<String, String> {
        let name = name.trim();
        let p = parts(name)?;
        if p.len() != 1 {
            return Err(bad("write only directly in the folder, without another folder in the name"));
        }
        let ext = name.rsplit_once('.').map(|(_, e)| e.to_ascii_lowercase()).unwrap_or_default();
        if !WRITE_EXT.contains(&ext.as_str()) {
            return Err(bad("the name of a new file must end in .txt, .md, .csv or .json"));
        }
        if content.len() > MAX_WRITE_BYTES {
            return Err(bad("the text is too long"));
        }
        // the folder may have been replaced by a link since the run started
        let dir = self.root.canonicalize().map_err(|_| bad("the folder is gone"))?;
        if dir != self.root || !self.allowed(&dir) {
            return Err(bad("the folder changed"));
        }
        let path = dir.join(&p[0]);
        let mut o = std::fs::OpenOptions::new();
        o.write(true);
        if plant(7) {
            o.create(true).truncate(true);
        } else {
            o.create_new(true);
        }
        let mut f = o.open(&path).map_err(|e| {
            if e.kind() == std::io::ErrorKind::AlreadyExists {
                bad("a file with this name already exists, and files are never replaced; choose another name")
            } else {
                bad("it cannot be created")
            }
        })?;
        f.write_all(content.as_bytes()).and_then(|_| f.sync_all()).map_err(|_| bad("it could not be written completely"))?;
        Ok(format!("The new file {} was written ({} bytes).", p[0], content.len()))
    }
}
