//! Reads a split GGUF model (llama.cpp `gguf-split`: `name-00001-of-0000N.gguf` ...) as ONE `Gguf`.
//!
//! What a real shard looks like (read from the real first and second shards of Qwen3-Coder-Next, Laguna S 2.1 and Qwen3.8
//! Flash Next, D-split in DECISIONS): every shard has its own header with `split.no` (u16, 0-based), `split.count` (u16) and
//! `split.tensors.count` (i32, the total over all shards); only the FIRST shard carries the model metadata (the others hold
//! just those three keys); a shard can have no tensors at all (the first shards of Laguna and Qwen3.8 are metadata only); a
//! layer's tensors can be spread over two shards; every shard's tensor offsets are relative to ITS OWN data area (32-byte
//! aligned, or its own `general.alignment`).
//!
//! The shards are mapped one after the other into one range (`splitmap.rs`), so a tensor's absolute offset is
//! `base(shard) + data_start(shard) + offset_in_shard` and every reader of `gguf.mmap` keeps working unchanged, without a copy.

use std::{collections::HashMap, fs::File, path::Path};

use memmap2::Mmap;

use super::gguf::{parse_header, Backing, Dtype, Gguf, Header, ShardInfo, TensorInfo, Value};
use crate::errcode::{coded, coded_owned};

/// What the reader needs from one shard file (the pure part of the reader works on these, so tests need no file).
pub(super) struct ShardHead {
    pub name: String,
    pub head: Header,
    pub file_len: usize,
}

/// Test-only bug planting (CLAUDE.md principle 3): `BURITI_PLANT_SPLIT=1..4` makes the reader wrong in one place; the tests must fail.
#[cfg(test)]
fn plant() -> u8 {
    std::env::var("BURITI_PLANT_SPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
#[inline(always)]
fn plant() -> u8 {
    0
}

fn u64_of(m: &HashMap<String, Value>, k: &str) -> Option<u64> {
    m.get(k).and_then(Value::as_u64)
}

/// Bytes of a tensor of `dims` and ggml type `ty`; `None` for a type this reader does not know (then only the start is checked).
fn tensor_bytes(dims: &[usize], ty: u32) -> Option<Option<usize>> {
    let Some(dt) = Dtype::from_ggml(ty) else { return Some(None) };
    let (be, bb) = dt.block();
    if dims.is_empty() || dims[0] % be != 0 {
        return None; // a shape that does not tile into whole blocks: corrupt
    }
    let mut n = dims[0] / be * bb;
    for d in &dims[1..] {
        n = n.checked_mul(*d)?;
    }
    Some(Some(n))
}

/// Checks the set of shard headers and builds the tensor table over the single virtual range. `lens`-based layout is done by
/// the caller; `bases` are the starts of the shards in that range. Pure: no file is touched.
pub(super) fn assemble(heads: &[ShardHead], bases: &[usize]) -> Result<(HashMap<String, Value>, HashMap<String, TensorInfo>, Vec<ShardInfo>), String> {
    let total = heads.len();
    let first = &heads[0].head.meta;
    let arch = first.get("general.architecture").and_then(Value::as_str);
    let want_tensors = u64_of(first, "split.tensors.count");
    let mut tensors: HashMap<String, TensorInfo> = HashMap::new();
    let mut owner: HashMap<&str, usize> = HashMap::new();
    let mut shards = Vec::with_capacity(total);
    let mut sum = 0usize;
    for (i, (h, &base)) in heads.iter().zip(bases).enumerate() {
        let (name, m) = (h.name.as_str(), &h.head.meta);
        // this shard must say it is shard i of `total`
        let (no, count) = (u64_of(m, "split.no"), u64_of(m, "split.count"));
        // plant 3: a shard count that is off by one is accepted
        let count_ok = if plant() == 3 { count.is_some_and(|c| c.abs_diff(total as u64) <= 1) } else { count == Some(total as u64) };
        if no != Some(i as u64) || !count_ok {
            let found = |v: Option<u64>, add: u64| v.map_or("?".to_string(), |v| (v + add).to_string());
            return Err(coded_owned(
                "err_split_mismatch",
                vec![name.to_string(), found(no, 1), found(count, 0), (i + 1).to_string(), total.to_string()],
                format!("Shard {name} says it is part {} of {}, but its place in the set is part {} of {total}.", found(no, 1), found(count, 0), i + 1),
            ));
        }
        // the shards must belong to one model: the same tensor total and (when a shard carries it) the same architecture
        let mixed = u64_of(m, "split.tensors.count") != want_tensors || m.get("general.architecture").and_then(Value::as_str).is_some_and(|a| Some(a) != arch);
        if mixed {
            return Err(coded("err_split_mixed", &[name], format!("Shard {name} belongs to a different model than the first shard.")));
        }
        for (tn, dims, ty, off) in &h.head.infos {
            // the tensor must lie inside its own shard file: the range has gaps between shards that nothing may read
            let rel_end = match tensor_bytes(dims, *ty) {
                Some(Some(n)) => off.checked_add(n),
                Some(None) => Some(*off),
                None => None,
            };
            let end = rel_end.and_then(|r| r.checked_add(h.head.data_start));
            if end.is_none_or(|e| e > h.file_len) {
                return Err(coded("err_split_truncated", &[name, tn], format!("Shard {name} is truncated or corrupt (tensor {tn} lies beyond its end).")));
            }
            if let Some(&prev) = owner.get(tn.as_str()) {
                let (a, b) = (&heads[prev].name, name);
                return Err(coded("err_split_dup", &[tn, a, b], format!("Tensor {tn} is in two shards ({a} and {b}).")));
            }
            owner.insert(tn.as_str(), i);
            // plant 1: the base of the wrong shard (the previous one); plant 2: the data start of the first shard instead of this one
            let b = if plant() == 1 && i > 0 { bases[i - 1] } else { base };
            let ds = if plant() == 2 { heads[0].head.data_start } else { h.head.data_start };
            tensors.insert(tn.clone(), TensorInfo { dims: dims.clone(), ggml_type: *ty, offset: b + ds + off });
        }
        sum += h.head.infos.len();
        shards.push(ShardInfo { name: h.name.clone(), base, len: h.file_len, n_tensors: h.head.infos.len() });
    }
    if let Some(w) = want_tensors {
        if w as usize != sum {
            return Err(coded_owned("err_split_count", vec![sum.to_string(), w.to_string()], format!("The shards hold {sum} tensors but the model says {w}; the set does not match.")));
        }
    }
    Ok((first.clone(), tensors, shards))
}

/// Opens every shard of the set that `path` (any shard's name) belongs to, from the same folder, and maps them as one.
/// `declared` is the `split.count` of the file that was opened.
pub(super) fn open_set(path: &Path, declared: u64) -> Result<Gguf, String> {
    let fname = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let Some(sh) = crate::split::parse(fname) else {
        return Err(coded_owned(
            "err_split_name",
            vec![fname.to_string(), declared.to_string()],
            format!("{fname} is part of a split model of {declared} files, but its name does not end in -00001-of-0000N.gguf, so the other files cannot be found."),
        ));
    };
    if u64::from(sh.total) != declared {
        return Err(coded_owned(
            "err_split_mismatch",
            vec![fname.to_string(), "?".to_string(), declared.to_string(), sh.index.to_string(), sh.total.to_string()],
            format!("Shard {fname} says the model has {declared} parts, but its name says {}.", sh.total),
        ));
    }
    if !super::splitmap::SUPPORTED {
        return Err(coded("err_split_native", &[&declared.to_string()], format!("This model is split in {declared} files and this system cannot map them as one. Use the llama.cpp engine.")));
    }
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let names = crate::split::names_of(fname).unwrap_or_default();
    let (mut heads, mut files) = (Vec::with_capacity(names.len()), Vec::with_capacity(names.len()));
    for (i, name) in names.iter().enumerate() {
        let p = dir.join(name);
        let file = match File::open(&p) {
            Ok(f) => f,
            // plant 4: a missing shard is not noticed (skipped)
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && plant() == 4 => {
                let _ = e;
                continue;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(coded_owned("err_split_missing", vec![name.clone(), (i + 1).to_string(), names.len().to_string()], format!("The model is incomplete: shard {} of {} ({name}) is missing.", i + 1, names.len())));
            }
            Err(e) => return Err(coded("err_open_model", &[&e.to_string()], format!("could not open the model: {e}"))),
        };
        // SAFETY: read only, as for a single file (see `Gguf::open_file`); dropped as soon as the header is parsed.
        let mm = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap failed: {e}"))?;
        let head = parse_header(&mm).map_err(|e| coded_owned("err_split_shard_bad", vec![name.clone(), crate::errcode::english(&e)], format!("Shard {name} cannot be read: {}", crate::errcode::english(&e))))?;
        let file_len = mm.len();
        drop(mm);
        heads.push(ShardHead { name: name.clone(), head, file_len });
        files.push((file, file_len));
    }
    let lens: Vec<usize> = heads.iter().map(|h| h.file_len).collect();
    let (bases, len) = super::splitmap::layout(&lens).ok_or("the split model is too large to map")?;
    let (meta, tensors, shards) = assemble(&heads, &bases)?;
    let map = super::splitmap::map(&files, &bases, len).map_err(|e| coded_owned("err_split_map", vec![e.clone()], format!("Could not map the model files: {e}")))?;
    Ok(Gguf { mmap: Backing::Split(map), meta, tensors, shards, moe_stream: Default::default(), lstream: Default::default(), mac_read: Default::default() })
}
