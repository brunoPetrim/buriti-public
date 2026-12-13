//! Split GGUF files (D131): llama.cpp's `gguf-split` writes a big model as `name-00001-of-00003.gguf`, `...-00002-of-...`.
//! The first shard is small (metadata); llama-server opens it and finds the others in the same folder. These helpers
//! only work on names and on the models folder; nothing here reads a model.

use std::path::{Path, PathBuf};

/// One shard of a split model, parsed from its file name.
#[derive(Debug, PartialEq, Eq)]
pub struct Shard<'a> {
    /// the name before `-00001-of-00003.gguf`
    pub prefix: &'a str,
    /// 1-based
    pub index: u32,
    pub total: u32,
}

/// `name-00002-of-00005.gguf` -> prefix `name`, 2 of 5. Exactly five digits each, `index` in `1..=total`, `total` >= 2.
pub fn parse(name: &str) -> Option<Shard<'_>> {
    if !name.is_char_boundary(name.len().saturating_sub(5)) || !name.to_ascii_lowercase().ends_with(".gguf") {
        return None;
    }
    let stem = &name[..name.len() - 5];
    let b = stem.as_bytes();
    // "-NNNNN-of-MMMMM" is 15 bytes
    if b.len() < 16 {
        return None;
    }
    let tail = stem.get(stem.len() - 15..)?;
    let tb = tail.as_bytes();
    if tb[0] != b'-' || &tb[6..10] != b"-of-" || !tb[1..6].iter().all(u8::is_ascii_digit) || !tb[10..15].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let (index, total): (u32, u32) = (tail[1..6].parse().ok()?, tail[10..15].parse().ok()?);
    if total < 2 || index < 1 || index > total {
        return None;
    }
    Some(Shard { prefix: &stem[..stem.len() - 15], index, total })
}

/// The name of shard `index` of `total` for `prefix`.
pub fn shard_name(prefix: &str, index: u32, total: u32) -> String {
    format!("{prefix}-{index:05}-of-{total:05}.gguf")
}

/// All the shard names of the model whose any shard is `name` (`None` if `name` is not a shard).
pub fn names_of(name: &str) -> Option<Vec<String>> {
    let s = parse(name)?;
    Some((1..=s.total).map(|i| shard_name(s.prefix, i, s.total)).collect())
}

/// Is `name` the first shard of a split model?
pub fn is_first(name: &str) -> bool {
    parse(name).is_some_and(|s| s.index == 1)
}

/// A shard that is not the first: the model list does not show it (its first shard stands for the whole model).
pub fn is_later_shard(name: &str) -> bool {
    parse(name).is_some_and(|s| s.index > 1)
}

/// `(parts, total bytes)` of the split model whose first shard is `first` in `dir`, when every shard is there
/// (`None`: not a split model, or a shard is missing).
pub fn group_in(dir: &Path, first: &str) -> Option<(u32, u64)> {
    if !is_first(first) {
        return None;
    }
    let names = names_of(first)?;
    let mut total = 0u64;
    for n in &names {
        let m = std::fs::metadata(dir.join(n)).ok().filter(|m| m.is_file())?;
        total += m.len();
    }
    Some((names.len() as u32, total))
}

/// The number of files of the split model that `path` (a first shard or any other shard) belongs to; `None` for a plain model.
#[allow(dead_code)] // the reader names the shards itself now; kept for callers and tests
pub fn parts_of_path(path: &Path) -> Option<u32> {
    parse(path.file_name()?.to_str()?).map(|s| s.total)
}

/// Every file that belongs to the model called `name` in `dir` and exists: its shards (or itself), the image or audio
/// companion `<name>.mmproj.gguf`, the provenance note and leftovers of an interrupted download (`.part`).
pub fn files_of(dir: &Path, name: &str) -> Vec<PathBuf> {
    let models: Vec<String> = names_of(name).unwrap_or_else(|| vec![name.to_string()]);
    let stem_of = |n: &str| n.strip_suffix(".gguf").or_else(|| n.strip_suffix(".GGUF")).unwrap_or(n).to_string();
    let first = models[0].clone();
    let mut all = Vec::new();
    for n in &models {
        all.push(n.clone());
        all.push(format!("{n}.part"));
    }
    let mm = format!("{}.mmproj.gguf", stem_of(&first));
    all.push(format!("{mm}.part"));
    all.push(mm);
    all.push(source_note_name(&first));
    all.into_iter().map(|n| dir.join(n)).filter(|p| p.exists()).collect()
}

/// The provenance note beside a model added from Hugging Face.
pub fn source_note_name(first_file: &str) -> String {
    format!("{first_file}.source.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_names_are_recognised_exactly() {
        assert_eq!(parse("m-00001-of-00003.gguf"), Some(Shard { prefix: "m", index: 1, total: 3 }));
        assert_eq!(parse("Q4_K_M/x.y-00003-of-00003.GGUF").map(|s| (s.index, s.total)), Some((3, 3)));
        for bad in ["m.gguf", "m-0001-of-0003.gguf", "m-00001-of-00001.gguf", "m-00004-of-00003.gguf", "m-00000-of-00003.gguf", "m-0000a-of-00003.gguf", "m-00001-of-00003.bin", "-00001-of-00003.gguf", "m-00001-of-00003.mmproj.gguf", ""] {
            assert!(parse(bad).is_none(), "{bad}");
        }
        // non-ASCII before the tail must not panic
        assert!(parse("modèle-é.gguf").is_none());
        assert!(parse("é").is_none());
        assert_eq!(names_of("m-00002-of-00003.gguf").unwrap(), ["m-00001-of-00003.gguf", "m-00002-of-00003.gguf", "m-00003-of-00003.gguf"]);
        assert!(is_first("m-00001-of-00003.gguf") && !is_first("m-00002-of-00003.gguf") && !is_first("m.gguf"));
        assert!(is_later_shard("m-00002-of-00003.gguf") && !is_later_shard("m-00001-of-00003.gguf") && !is_later_shard("m.gguf"));
    }

    #[test]
    fn a_group_needs_every_shard_and_files_of_finds_the_companions() {
        let dir = std::env::temp_dir().join(format!("buriti-split-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (n, len) in [("m-00001-of-00003.gguf", 10), ("m-00002-of-00003.gguf", 20)] {
            std::fs::write(dir.join(n), vec![0u8; len]).unwrap();
        }
        assert_eq!(group_in(&dir, "m-00001-of-00003.gguf"), None, "the third shard is missing");
        std::fs::write(dir.join("m-00003-of-00003.gguf"), vec![0u8; 30]).unwrap();
        assert_eq!(group_in(&dir, "m-00001-of-00003.gguf"), Some((3, 60)));
        assert_eq!(group_in(&dir, "m-00002-of-00003.gguf"), None, "only the first shard stands for the model");
        std::fs::write(dir.join("m-00001-of-00003.mmproj.gguf"), b"x").unwrap();
        std::fs::write(dir.join("m-00001-of-00003.gguf.source.json"), b"{}").unwrap();
        std::fs::write(dir.join("m-00002-of-00003.gguf.part"), b"x").unwrap();
        std::fs::write(dir.join("other.gguf"), b"x").unwrap();
        let mut got: Vec<String> = files_of(&dir, "m-00002-of-00003.gguf").iter().map(|p| p.file_name().unwrap().to_string_lossy().to_string()).collect();
        got.sort();
        assert_eq!(got, ["m-00001-of-00003.gguf", "m-00001-of-00003.gguf.source.json", "m-00001-of-00003.mmproj.gguf", "m-00002-of-00003.gguf", "m-00002-of-00003.gguf.part", "m-00003-of-00003.gguf"]);
        assert_eq!(files_of(&dir, "other.gguf").len(), 1);
        assert_eq!(parts_of_path(&dir.join("m-00002-of-00003.gguf")), Some(3));
        assert_eq!(parts_of_path(&dir.join("other.gguf")), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
