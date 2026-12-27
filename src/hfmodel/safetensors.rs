//! Reading `.safetensors` (header JSON + raw tensors) from a model folder: own copy, no dependency.
//!
//! Hardened (task T1): every number of the header is untrusted. A shard is refused with a coded `err_st_*` error when its
//! header is cut off or larger than 100 MB, is not a JSON object, repeats a tensor name, has a range that is reversed, outside
//! the file or overlapping another one, or a size that does not match shape x dtype. A folder with a
//! `model.safetensors.index.json` is opened through the index: every listed shard must exist and hold the weights the
//! index assigns to it (a missing shard is `err_mlx_incomplete`), and a weight present in two shards is refused. Nothing in
//! here panics on external data (the fuzz tests below truncate and corrupt valid files).

use std::{
    collections::{HashMap, HashSet},
    fs::File,
    path::Path,
};

use memmap2::Mmap;
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};

use crate::errcode::coded;

/// Largest header accepted (the Hub's own tooling uses the same order of magnitude).
pub const MAX_HEADER: usize = 100 << 20;
/// Most tensors one file may have (a judgement call: the largest public models have about 100,000 in all their files together).
pub const MAX_TENSORS: usize = 200_000;
/// Most shards one folder may have (the biggest public models have a few hundred).
pub const MAX_SHARDS: usize = 1024;
/// Name of the shard index written by `transformers` / `mlx-lm`.
pub const INDEX_NAME: &str = "model.safetensors.index.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StDtype {
    F32,
    F16,
    BF16,
    U32,
    I64,
    U8,
    Other,
}

impl StDtype {
    pub fn from_name(n: &str) -> StDtype {
        match n {
            "F32" => StDtype::F32,
            "F16" => StDtype::F16,
            "BF16" => StDtype::BF16,
            "U32" => StDtype::U32,
            "I64" => StDtype::I64,
            "U8" => StDtype::U8,
            _ => StDtype::Other,
        }
    }

    /// Bytes per element (`None` for `Other`: the size is not checked, the tensor is not used).
    pub fn size(self) -> Option<usize> {
        match self {
            StDtype::F32 | StDtype::U32 => Some(4),
            StDtype::F16 | StDtype::BF16 => Some(2),
            StDtype::I64 => Some(8),
            StDtype::U8 => Some(1),
            StDtype::Other => None,
        }
    }

    #[cfg(test)]
    pub fn name(self) -> &'static str {
        match self {
            StDtype::F32 => "F32",
            StDtype::F16 => "F16",
            StDtype::BF16 => "BF16",
            StDtype::U32 => "U32",
            StDtype::I64 => "I64",
            StDtype::U8 => "U8",
            StDtype::Other => "F8_E4M3",
        }
    }
}

/// One tensor: `file` indexes the shard, `begin..end` are ABSOLUTE byte offsets inside that shard file (already bounds-checked).
#[derive(Clone, Debug)]
pub struct StTensor {
    pub name: String,
    pub dtype: StDtype,
    pub shape: Vec<usize>,
    pub file: usize,
    pub begin: usize,
    pub end: usize,
}

/// All shards of a folder.
pub struct StDir {
    maps: Vec<Mmap>,
    tensors: HashMap<String, StTensor>,
    total: u64,
}

fn bad(what: &str) -> String {
    coded("err_st_header", &[what], format!("invalid safetensors file: {what}"))
}

fn trunc(what: &str) -> String {
    coded("err_st_trunc", &[what], "safetensors file truncated")
}

/// A shard file name taken from the index: a plain `*.safetensors` name, never a path.
fn plain_shard_name(n: &str) -> bool {
    !n.is_empty() && n.len() <= 255 && !n.contains(['/', '\\', '\0', ':']) && !n.contains("..") && n.to_ascii_lowercase().ends_with(".safetensors")
}

impl StDir {
    /// Opens the shards of `dir` (see the module doc: through the index when there is one, else every `*.safetensors`,
    /// sorted by name). Coded `err_st_*` / `err_mlx_*` errors, never a panic.
    pub fn open(dir: &Path) -> Result<StDir, String> {
        let dir_s = dir.display().to_string();
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .map_err(|e| coded("err_mlx_dir_invalid", &[&dir_s], format!("cannot read the model folder: {e}")))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors")))
            .collect();
        files.sort();
        // the index (when present) decides which shards belong to the model (a `consolidated.safetensors` next to the
        // sharded weights is another copy of the same weights and would collide)
        let weight_map = read_index(dir)?.filter(|map| !stale_index(map, &files));
        if let Some(map) = &weight_map {
            let wanted: HashSet<&str> = map.values().map(String::as_str).collect();
            for w in &wanted {
                if !dir.join(w).is_file() {
                    return Err(coded("err_mlx_incomplete", &[&dir_s, w], format!("the folder lacks the shard {w} listed in the index")));
                }
            }
            files.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| wanted.contains(n)));
        }
        if files.len() > MAX_SHARDS {
            return Err(bad("too many shards"));
        }
        let mut maps = Vec::new();
        let mut tensors: HashMap<String, StTensor> = HashMap::new();
        let mut total = 0u64;
        for p in &files {
            let file = File::open(p).map_err(|e| bad(&format!("{}: {e}", p.display())))?;
            let len = file.metadata().map(|m| m.len()).unwrap_or(0);
            if len < 8 {
                return Err(trunc(&p.display().to_string()));
            }
            // SAFETY: read only; a file truncated by someone else during use is the same accepted risk as for the GGUF mmap.
            let map = unsafe { Mmap::map(&file) }.map_err(|e| bad(&format!("mmap: {e}")))?;
            let idx = maps.len();
            for t in parse_header(&map, idx)? {
                if tensors.contains_key(&t.name) {
                    return Err(bad(&format!("duplicate tensor {}", t.name)));
                }
                tensors.insert(t.name.clone(), t);
            }
            total += map.len() as u64;
            maps.push(map);
        }
        if maps.is_empty() {
            return Err(coded("err_mlx_incomplete", &[&dir_s], "the folder has no .safetensors file"));
        }
        if let Some(map) = &weight_map {
            // every weight of the index is in the shard the index names
            let shard_index: HashMap<&str, usize> = files.iter().enumerate().filter_map(|(i, p)| Some((p.file_name()?.to_str()?, i))).collect();
            for (w, shard) in map {
                let ok = tensors.get(w).is_some_and(|t| shard_index.get(shard.as_str()) == Some(&t.file));
                if !ok {
                    return Err(bad(&format!("the index puts {w} in {shard} but the shard does not hold it")));
                }
            }
        }
        Ok(StDir { maps, tensors, total })
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn get(&self, name: &str) -> Option<&StTensor> {
        self.tensors.get(name)
    }

    /// The bytes of `t` (empty for a tensor that does not belong to this folder).
    pub fn bytes(&self, t: &StTensor) -> &[u8] {
        self.maps.get(t.file).and_then(|m| m.get(t.begin..t.end)).unwrap_or(&[])
    }

    pub fn total_bytes(&self) -> u64 {
        self.total
    }
}

/// An index left over from the sharded original next to a repacked single file (seen in `mlx-community/gemma-3-4b-it-4bit`,
/// whose index lists `model-00001-of-00002.safetensors` while the repository holds only `model.safetensors`): the folder's
/// only weight file is `model.safetensors` and no file the index names is there. mlx-lm reads the files and not the index;
/// every tensor name and shape is still checked by the loader. A partly copied sharded model has no `model.safetensors`.
pub(crate) fn stale_index(map: &HashMap<String, String>, files: &[std::path::PathBuf]) -> bool {
    // planted bugs (BURITI_PLANT_A26_STALEINDEX=1 the rule is off, 2 any index without its shards is dropped)
    #[cfg(test)]
    let plant = crate::native::model::a26_plant("STALEINDEX");
    #[cfg(not(test))]
    let plant = 0;
    let single = matches!(files, [f] if f.file_name().is_some_and(|n| n == "model.safetensors"));
    let none_listed = !map.values().any(|s| files.iter().any(|f| f.file_name().is_some_and(|n| n == s.as_str())));
    plant != 1 && (single || plant == 2) && none_listed
}

/// `weight_map` of `model.safetensors.index.json` (`None` when the folder has no index). The shard names are checked to be
/// plain file names, so an index cannot point outside the folder.
fn read_index(dir: &Path) -> Result<Option<HashMap<String, String>>, String> {
    let p = dir.join(INDEX_NAME);
    if !p.is_file() {
        return Ok(None);
    }
    let len = std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
    if len > MAX_HEADER as u64 {
        return Err(bad("index too large"));
    }
    let text = std::fs::read(&p).map_err(|e| bad(&format!("index: {e}")))?;
    let v: serde_json::Value = serde_json::from_slice(super::folder::strip_bom(&text)).map_err(|e| bad(&format!("index json: {e}")))?;
    let map = v.get("weight_map").and_then(|m| m.as_object()).ok_or_else(|| bad("the index has no weight_map"))?;
    if map.is_empty() {
        return Err(bad("the index lists no weight"));
    }
    let mut out = HashMap::with_capacity(map.len());
    for (w, s) in map {
        let shard = s.as_str().filter(|s| plain_shard_name(s)).ok_or_else(|| bad(&format!("the index gives {w} an invalid shard name")))?;
        out.insert(w.clone(), shard.to_string());
    }
    Ok(Some(out))
}

/// The header object as an ordered list of pairs, so that a repeated key can be detected (`serde_json::Map` keeps the last one).
struct Pairs(Vec<(String, serde_json::Value)>);

impl<'de> Deserialize<'de> for Pairs {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Pairs;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<Pairs, A::Error> {
                let mut v = Vec::new();
                while let Some(kv) = m.next_entry::<String, serde_json::Value>()? {
                    if v.len() > MAX_TENSORS && !crate::hardening::plant_a63(16) {
                        return Err(serde::de::Error::custom("too many tensors"));
                    }
                    v.push(kv);
                }
                Ok(Pairs(v))
            }
        }
        d.deserialize_map(V)
    }
}

/// Parses the header of one shard (`bytes` = the whole file).
pub(crate) fn parse_header(bytes: &[u8], file: usize) -> Result<Vec<StTensor>, String> {
    let n = u64::from_le_bytes(bytes.get(..8).ok_or_else(|| trunc("header length"))?.try_into().map_err(|_| bad("length"))?);
    if n > MAX_HEADER as u64 {
        return Err(bad("header too large"));
    }
    let n = n as usize;
    let data_start = 8usize.checked_add(n).filter(|e| *e <= bytes.len()).ok_or_else(|| trunc("header is cut off"))?;
    let Pairs(pairs) = serde_json::from_slice(&bytes[8..data_start]).map_err(|e| bad(&format!("json: {e}")))?;
    let data_len = bytes.len() - data_start;
    let mut out: Vec<StTensor> = Vec::with_capacity(pairs.len());
    let mut seen: HashSet<&str> = HashSet::with_capacity(pairs.len());
    for (name, v) in &pairs {
        if !seen.insert(name.as_str()) {
            return Err(bad(&format!("duplicate tensor {name}")));
        }
        if name == "__metadata__" {
            continue; // free-form strings (`format`); not used
        }
        let o = v.as_object().ok_or_else(|| bad(name))?;
        let dtype = StDtype::from_name(o.get("dtype").and_then(|d| d.as_str()).ok_or_else(|| bad(name))?);
        let shape: Vec<usize> = o
            .get("shape")
            .and_then(|s| s.as_array())
            .ok_or_else(|| bad(name))?
            .iter()
            .map(|x| x.as_u64().and_then(|x| usize::try_from(x).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad(name))?;
        let off = o.get("data_offsets").and_then(|s| s.as_array()).filter(|a| a.len() == 2).ok_or_else(|| bad(name))?;
        let get = |i: usize| off[i].as_u64().and_then(|x| usize::try_from(x).ok()).ok_or_else(|| bad(name));
        let (b, e) = (get(0)?, get(1)?);
        if b > e || e > data_len {
            return Err(coded("err_st_bounds", &[name], format!("tensor {name} lies outside its file")));
        }
        if let Some(sz) = dtype.size() {
            let count = shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d));
            if count.and_then(|c| c.checked_mul(sz)) != Some(e - b) {
                return Err(coded("err_st_bounds", &[name], format!("tensor {name}: size does not match shape and dtype")));
            }
        }
        out.push(StTensor { name: name.clone(), dtype, shape, file, begin: data_start + b, end: data_start + e });
    }
    // no two tensors may share bytes (empty tensors take none)
    let mut spans: Vec<(usize, usize, &str)> = out.iter().filter(|t| t.end > t.begin).map(|t| (t.begin, t.end, t.name.as_str())).collect();
    spans.sort_unstable();
    if let Some(w) = spans.windows(2).find(|w| w[1].0 < w[0].1) {
        return Err(coded("err_st_bounds", &[w[1].2], format!("tensors {} and {} overlap", w[0].2, w[1].2)));
    }
    Ok(out)
}

/// Test helper (S0): writes a safetensors file. `metadata` becomes `"__metadata__": {"format": <metadata>}`.
/// Tensors are stored in the given order, back to back.
#[cfg(test)]
pub fn write_safetensors(path: &Path, tensors: &[(&str, StDtype, &[usize], &[u8])], metadata: Option<&str>) {
    let mut hdr = serde_json::Map::new();
    if let Some(m) = metadata {
        hdr.insert("__metadata__".into(), serde_json::json!({ "format": m }));
    }
    let mut off = 0usize;
    for (name, dt, shape, data) in tensors {
        hdr.insert(name.to_string(), serde_json::json!({ "dtype": dt.name(), "shape": shape, "data_offsets": [off, off + data.len()] }));
        off += data.len();
    }
    let h = serde_json::to_vec(&hdr).unwrap();
    let mut b = Vec::new();
    b.extend((h.len() as u64).to_le_bytes());
    b.extend(&h);
    for (_, _, _, data) in tensors {
        b.extend(*data);
    }
    std::fs::write(path, b).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hfmodel::testkit::{tmp_dir, write_text};

    fn code_of_err<T>(r: Result<T, String>) -> String {
        match r {
            Ok(_) => "OK".into(),
            Err(e) => crate::errcode::code_of(&e).unwrap_or_else(|| format!("UNCODED {e}")),
        }
    }

    /// A raw file: length prefix + `header` text + `data`.
    fn raw(header: &str, data: &[u8]) -> Vec<u8> {
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend(header.as_bytes());
        b.extend(data);
        b
    }

    #[test]
    fn round_trip_with_two_shards() {
        let d = tmp_dir("st-rt");
        let a: Vec<u8> = (0..16u8).collect();
        let b = [7u8; 8];
        write_safetensors(&d.path.join("model-00001-of-00002.safetensors"), &[("w", StDtype::U32, &[2, 2], &a)], Some("mlx"));
        write_safetensors(&d.path.join("model-00002-of-00002.safetensors"), &[("v", StDtype::BF16, &[4], &b)], None);
        let st = StDir::open(&d.path).unwrap();
        let mut names: Vec<_> = st.names().collect();
        names.sort();
        assert_eq!(names, ["v", "w"]);
        assert_eq!(st.bytes(st.get("w").unwrap()), &a[..]);
        assert_eq!(st.bytes(st.get("v").unwrap()), &b[..]);
        assert_eq!(st.get("w").unwrap().shape, vec![2, 2]);
        assert!(st.total_bytes() > 24);
    }

    #[test]
    fn bad_files_are_coded_errors() {
        let d = tmp_dir("st-bad");
        let p = d.path.join("model.safetensors");
        let code = |r: Result<StDir, String>| crate::errcode::code_of(&r.err().expect("must fail")).unwrap_or_default();
        std::fs::write(&p, b"").unwrap();
        assert_eq!(code(StDir::open(&d.path)), "err_st_trunc");
        std::fs::write(&p, u64::MAX.to_le_bytes()).unwrap();
        assert_eq!(code(StDir::open(&d.path)), "err_st_header");
        std::fs::write(&p, 100u64.to_le_bytes()).unwrap();
        assert_eq!(code(StDir::open(&d.path)), "err_st_trunc");
        // a size that does not match shape x dtype
        write_safetensors(&p, &[("w", StDtype::F32, &[2, 2], &[0u8; 12])], None);
        assert_eq!(code(StDir::open(&d.path)), "err_st_bounds");
        // an offset past the end of the file (a valid file cut short)
        write_safetensors(&p, &[("w", StDtype::F32, &[2, 2], &[0u8; 16])], None);
        let mut good = std::fs::read(&p).unwrap();
        good.truncate(good.len() - 4);
        std::fs::write(&p, good).unwrap();
        assert_eq!(code(StDir::open(&d.path)), "err_st_bounds");
        // no safetensors at all
        std::fs::remove_file(&p).unwrap();
        assert_eq!(code(StDir::open(&d.path)), "err_mlx_incomplete");
    }

    #[test]
    fn header_rules_one_by_one() {
        let t = |h: &str, data: &[u8]| code_of_err(parse_header(&raw(h, data), 0));
        let ok = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        assert_eq!(t(ok, &[0; 8]), "OK");
        // metadata is ignored, whatever it holds
        assert_eq!(t(r#"{"__metadata__":{"format":"mlx"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[0; 8]), "OK");
        assert_eq!(t(r#"{"__metadata__":5,"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#, &[0; 8]), "OK");
        // begin > end, out of range
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[4,2]}}"#, &[0; 8]), "err_st_bounds");
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[9],"data_offsets":[0,9]}}"#, &[0; 8]), "err_st_bounds");
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[8,9]}}"#, &[0; 8]), "err_st_bounds");
        // size != shape product (too small, too big, overflowing shape)
        assert_eq!(t(r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#, &[0; 8]), "err_st_bounds");
        assert_eq!(t(r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,8]}}"#, &[0; 8]), "err_st_bounds");
        assert_eq!(t(r#"{"a":{"dtype":"F32","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,8]}}"#, &[0; 8]), "err_st_bounds");
        // a scalar (empty shape) is one element
        assert_eq!(t(r#"{"a":{"dtype":"F32","shape":[],"data_offsets":[0,4]}}"#, &[0; 4]), "OK");
        // an unknown dtype is kept (size unchecked) but still has to lie inside the file
        assert_eq!(t(r#"{"a":{"dtype":"F8_E4M3","shape":[3],"data_offsets":[0,3]}}"#, &[0; 8]), "OK");
        assert_eq!(t(r#"{"a":{"dtype":"F8_E4M3","shape":[3],"data_offsets":[0,30]}}"#, &[0; 8]), "err_st_bounds");
        // overlapping ranges (also nested), adjacent ones and empty ones are fine
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#, &[0; 8]), "err_st_bounds");
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]},"b":{"dtype":"U8","shape":[2],"data_offsets":[3,5]}}"#, &[0; 8]), "err_st_bounds");
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}}"#, &[0; 8]), "OK");
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[0],"data_offsets":[2,2]}}"#, &[0; 8]), "OK");
        // two tensors with the same bytes (the same range twice)
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#, &[0; 8]), "err_st_bounds");
        // a repeated name inside one header
        assert_eq!(t(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"a":{"dtype":"U8","shape":[4],"data_offsets":[4,8]}}"#, &[0; 8]), "err_st_header");
        // malformed entries
        for h in [
            "{",
            "",
            "[]",
            "null",
            "5",
            r#"{"a":5}"#,
            r#"{"a":{}}"#,
            r#"{"a":{"dtype":"F32","shape":[1]}}"#,
            r#"{"a":{"dtype":"F32","data_offsets":[0,4]}}"#,
            r#"{"a":{"shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"a":{"dtype":7,"shape":[1],"data_offsets":[0,4]}}"#,
            r#"{"a":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1.5],"data_offsets":[0,4]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4,8]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[-1,4]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":["0","4"]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,18446744073709551615]}}"#,
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,99999999999999999999]}}"#,
        ] {
            let c = t(h, &[0; 8]);
            assert!(c == "err_st_header" || c == "err_st_bounds", "{h:?} gave {c}");
        }
    }

    #[test]
    fn header_length_rules() {
        assert_eq!(code_of_err(parse_header(&[], 0)), "err_st_trunc");
        assert_eq!(code_of_err(parse_header(&[1, 2, 3], 0)), "err_st_trunc");
        // declared header longer than the file
        assert_eq!(code_of_err(parse_header(&100u64.to_le_bytes(), 0)), "err_st_trunc");
        // declared header over the 100 MB limit: refused by size, before any read
        assert_eq!(code_of_err(parse_header(&((MAX_HEADER as u64) + 1).to_le_bytes(), 0)), "err_st_header");
        assert_eq!(code_of_err(parse_header(&u64::MAX.to_le_bytes(), 0)), "err_st_header");
        // exactly the limit is not "too large" (it is cut off here, the file being 8 bytes)
        assert_eq!(code_of_err(parse_header(&(MAX_HEADER as u64).to_le_bytes(), 0)), "err_st_trunc");
        // a header with more entries than any model has is refused while it is read
        let many = |n: usize| {
            let mut j = String::from("{");
            for i in 0..n {
                j.push_str(if i == 0 { "" } else { "," });
                j.push_str(&format!("\"{i}\":0"));
            }
            j.push('}');
            parse_header(&raw(&j, &[]), 0).unwrap_err()
        };
        assert!(many(MAX_TENSORS + 2).contains("too many tensors"), "a63");
        assert!(!many(3).contains("too many tensors"));
        // a zero-length header is not JSON
        assert_eq!(code_of_err(parse_header(&raw("", &[]), 0)), "err_st_header");
        // an empty object is a valid shard with no tensor
        assert_eq!(parse_header(&raw("{}", &[]), 0).unwrap().len(), 0);
        // a header that is not UTF-8 is an error
        let mut b = 8u64.to_le_bytes().to_vec();
        b.extend(b"{\"a\":\"");
        b.extend([0xff, b'"']);
        b.push(b'}');
        b[..8].copy_from_slice(&9u64.to_le_bytes());
        assert_eq!(code_of_err(parse_header(&b, 0)), "err_st_header");
        // deeply nested JSON is an error, not a stack overflow
        let deep = format!("{{\"a\":{}{}}}", "[".repeat(100_000), "]".repeat(100_000));
        assert_eq!(code_of_err(parse_header(&raw(&deep, &[]), 0)), "err_st_header");
    }

    #[test]
    fn folder_level_rules() {
        let d = tmp_dir("st-dir");
        // a zero-byte shard
        let p = d.path.join("model.safetensors");
        std::fs::write(&p, b"").unwrap();
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_trunc");
        // the same name in two shards
        write_safetensors(&p, &[("w", StDtype::U8, &[2], &[1, 2])], None);
        write_safetensors(&d.path.join("other.safetensors"), &[("w", StDtype::U8, &[2], &[1, 2])], None);
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header");
        // a directory called x.safetensors is not a shard
        std::fs::remove_file(d.path.join("other.safetensors")).unwrap();
        std::fs::create_dir(d.path.join("dir.safetensors")).unwrap();
        assert_eq!(StDir::open(&d.path).unwrap().names().count(), 1);
        // not a folder at all
        assert_eq!(code_of_err(StDir::open(&d.path.join("nope"))), "err_mlx_dir_invalid");
        // a shard that is only a valid empty header, next to a real one
        let mut e = 2u64.to_le_bytes().to_vec();
        e.extend(b"{}");
        std::fs::write(d.path.join("empty.safetensors"), e).unwrap();
        assert_eq!(StDir::open(&d.path).unwrap().names().count(), 1);
    }

    #[test]
    fn index_json_rules() {
        let d = tmp_dir("st-idx");
        let w = |n: &str, t: &str| write_safetensors(&d.path.join(n), &[(t, StDtype::U8, &[2], &[1, 2])], None);
        w("model-00001-of-00002.safetensors", "a");
        w("model-00002-of-00002.safetensors", "b");
        let idx = |s: &str| write_text(&d.path, INDEX_NAME, s);
        // a correct index
        idx(r#"{"metadata":{"total_size":4},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#);
        let st = StDir::open(&d.path).unwrap();
        assert_eq!(st.names().count(), 2);
        drop(st); // Windows refuses to rewrite a file that is still mapped
        // a listed shard that does not exist
        idx(r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00003-of-00002.safetensors"}}"#);
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_mlx_incomplete");
        // a weight the index lists is not in the shard it names (it is in the other one)
        idx(r#"{"weight_map":{"a":"model-00002-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#);
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header");
        // a weight the index lists is nowhere
        idx(r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","zzz":"model-00002-of-00002.safetensors"}}"#);
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header");
        // malformed indexes and shard names that try to leave the folder
        for s in [
            "{",
            "[]",
            "{}",
            r#"{"weight_map":{}}"#,
            r#"{"weight_map":[]}"#,
            r#"{"weight_map":{"a":5}}"#,
            r#"{"weight_map":{"a":"../model-00001-of-00002.safetensors"}}"#,
            r#"{"weight_map":{"a":"sub/model-00001-of-00002.safetensors"}}"#,
            r#"{"weight_map":{"a":"C:\\x.safetensors"}}"#,
            r#"{"weight_map":{"a":"model-00001-of-00002.bin"}}"#,
            r#"{"weight_map":{"a":""}}"#,
        ] {
            idx(s);
            assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header", "{s}");
        }
        // with an index, a stray unlisted shard is ignored (a `consolidated.safetensors` repeating the weights)
        idx(r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#);
        w("consolidated.safetensors", "a");
        assert_eq!(StDir::open(&d.path).unwrap().names().count(), 2);
        // ... and a tensor a listed shard holds but the index does not mention is still served
        write_safetensors(&d.path.join("model-00002-of-00002.safetensors"), &[("b", StDtype::U8, &[2], &[1, 2]), ("extra", StDtype::U8, &[1], &[9])], None);
        assert_eq!(StDir::open(&d.path).unwrap().names().count(), 3);
        // without the index the stray shard is a duplicate again
        std::fs::remove_file(d.path.join(INDEX_NAME)).unwrap();
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header");
    }

    #[test]
    fn a_stale_index_beside_a_single_model_file_is_ignored() {
        let d = tmp_dir("st-stale");
        let w = |n: &str, t: &str| write_safetensors(&d.path.join(n), &[(t, StDtype::U8, &[2], &[1, 2])], None);
        write_text(&d.path, INDEX_NAME, r#"{"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#);
        w("model.safetensors", "a");
        assert_eq!(StDir::open(&d.path).unwrap().names().count(), 1);
        // a second weight file: the index decides again, and its shards are missing
        w("other.safetensors", "c");
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_mlx_incomplete");
        // a partly copied sharded model is still incomplete
        std::fs::remove_file(d.path.join("model.safetensors")).unwrap();
        std::fs::remove_file(d.path.join("other.safetensors")).unwrap();
        w("model-00001-of-00002.safetensors", "a");
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_mlx_incomplete");
        // one file of another name with an index that does not list it: not the stale case
        std::fs::remove_file(d.path.join("model-00001-of-00002.safetensors")).unwrap();
        w("consolidated.safetensors", "a");
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_mlx_incomplete");
        // an index that does name model.safetensors is checked as before
        std::fs::remove_file(d.path.join("consolidated.safetensors")).unwrap();
        w("model.safetensors", "a");
        write_text(&d.path, INDEX_NAME, r#"{"weight_map":{"a":"model.safetensors","zzz":"model.safetensors"}}"#);
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header");
    }

    #[test]
    fn shard_count_limit() {
        let d = tmp_dir("st-many");
        for i in 0..=MAX_SHARDS {
            write_safetensors(&d.path.join(format!("s{i:05}.safetensors")), &[(&format!("t{i}"), StDtype::U8, &[1], &[1])], None);
        }
        assert_eq!(code_of_err(StDir::open(&d.path)), "err_st_header");
        std::fs::remove_file(d.path.join("s00000.safetensors")).unwrap();
        assert_eq!(StDir::open(&d.path).unwrap().names().count(), MAX_SHARDS);
    }

    /// What `parse_header` promises for every `Ok`, checked independently of its code.
    fn assert_sound(bytes: &[u8], ts: &[StTensor]) {
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        let data_start = 8 + n;
        assert!(data_start <= bytes.len());
        let mut names = HashSet::new();
        let mut spans = Vec::new();
        for t in ts {
            assert!(names.insert(t.name.clone()), "duplicate {}", t.name);
            assert!(t.begin >= data_start && t.begin <= t.end && t.end <= bytes.len(), "{} out of range", t.name);
            if let Some(sz) = t.dtype.size() {
                assert_eq!(t.shape.iter().product::<usize>() * sz, t.end - t.begin, "{} size", t.name);
            }
            if t.end > t.begin {
                spans.push((t.begin, t.end));
            }
        }
        spans.sort_unstable();
        assert!(spans.windows(2).all(|w| w[0].1 <= w[1].0), "overlap");
    }

    /// A small valid file with several tensors of several dtypes.
    fn sample_file() -> Vec<u8> {
        let d = tmp_dir("st-fuzz-src");
        let p = d.path.join("m.safetensors");
        let f: Vec<u8> = (0..48u8).collect();
        write_safetensors(
            &p,
            &[
                ("model.embed.weight", StDtype::BF16, &[4, 3], &f[..24]),
                ("model.norm.weight", StDtype::F32, &[3], &f[24..36]),
                ("model.q.weight", StDtype::U32, &[3], &f[36..48]),
                ("empty", StDtype::F16, &[0, 5], &[]),
            ],
            Some("mlx"),
        );
        std::fs::read(&p).unwrap()
    }

    #[test]
    fn fuzz_every_truncation_point_fails_cleanly() {
        let good = sample_file();
        assert_eq!(parse_header(&good, 0).unwrap().len(), 4);
        // the last tensor ends exactly at the end of the file, so EVERY shorter prefix must be refused
        for cut in 0..good.len() {
            let r = parse_header(&good[..cut], 0);
            assert!(r.is_err(), "a file cut at {cut} of {} was accepted", good.len());
            assert!(crate::errcode::code_of(&r.unwrap_err()).is_some_and(|c| c.starts_with("err_st_")), "cut {cut}: uncoded error");
        }
    }

    #[test]
    fn fuzz_one_thousand_corrupted_copies_never_panic_and_stay_sound() {
        let good = sample_file();
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as usize
        };
        let (mut accepted, mut refused) = (0, 0);
        for round in 0..1000 {
            let mut b = good.clone();
            for _ in 0..1 + next() % 4 {
                let i = if round % 4 == 0 { next() % 8 } else { next() % b.len() }; // a quarter hit the length prefix
                match next() % 3 {
                    0 => b[i] = (next() & 0xff) as u8,
                    1 => b[i] ^= 1 << (next() % 8),
                    _ => b[i] = b"0123456789[],:{}\""[next() % 17],
                }
            }
            if round % 10 == 9 {
                let cut = next() % b.len();
                b.truncate(cut);
            }
            match parse_header(&b, 0) {
                Ok(ts) => {
                    assert_sound(&b, &ts);
                    accepted += 1;
                }
                Err(e) => {
                    assert!(crate::errcode::code_of(&e).is_some_and(|c| c.starts_with("err_st_")), "round {round}: uncoded error {e}");
                    refused += 1;
                }
            }
        }
        // the corruption must be able to do both (else the test measures nothing)
        assert!(accepted > 20 && refused > 200, "accepted {accepted}, refused {refused}");
    }

    #[test]
    fn fuzz_whole_folders_never_panic() {
        // the same through `StDir::open` (mmap, index, shard list) on damaged files
        let good = sample_file();
        let d = tmp_dir("st-fuzz-dir");
        for cut in (0..good.len()).step_by(7) {
            std::fs::write(d.path.join("model.safetensors"), &good[..cut]).unwrap();
            assert!(StDir::open(&d.path).is_err(), "cut {cut}");
        }
        std::fs::write(d.path.join("model.safetensors"), &good).unwrap();
        let st = StDir::open(&d.path).unwrap();
        // a tensor of another folder gives an empty slice, not a panic
        let foreign = StTensor { name: "x".into(), dtype: StDtype::U8, shape: vec![1], file: 9, begin: 0, end: 1 << 40 };
        assert!(st.bytes(&foreign).is_empty());
        let foreign = StTensor { file: 0, ..foreign };
        assert!(st.bytes(&foreign).is_empty());
    }
}
