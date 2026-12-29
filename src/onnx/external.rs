//! Tensors whose bytes live in a second file beside the `.onnx` file (ONNX "external data"; the SAM 2.1 export keeps its weights that way).
//! From `TensorProto` of `onnx.proto`: `data_location` (field 14) is 1 and `external_data` (field 13) holds the pairs `location`, `offset` and
//! `length`.
//!
//! The file is untrusted, so `location` must be a plain file name in the SAME folder as the model: no separator, no drive, no `..`. Every
//! read is checked against the size of the file and the exact number of bytes the shape needs, before anything is allocated.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use super::ops_seg::plant70;
use super::proto::MAX_FILE_BYTES;
use super::tensor::R;

/// Where one tensor lives.
#[derive(Default, Debug)]
pub(crate) struct Place {
    pub location: String,
    pub offset: u64,
    /// `None`: the file does not say; the shape decides.
    pub length: Option<u64>,
}

impl Place {
    /// One `key: value` pair of `external_data`. An unknown key (`checksum`, `basepath`) is ignored.
    pub(crate) fn set(&mut self, key: &str, value: &str) -> R<()> {
        let num = || value.parse::<u64>().map_err(|_| format!("onnx: external data: {key} is not a number"));
        match key {
            "location" => self.location = value.to_string(),
            "offset" => self.offset = num()?,
            "length" => self.length = Some(num()?),
            _ => {}
        }
        Ok(())
    }
}

/// True for a name that can only mean a file in the folder itself.
pub(crate) fn plain_name(s: &str) -> bool {
    if plant70(7) {
        return !s.is_empty(); // planted: any path is accepted
    }
    !s.is_empty() && s.len() <= 255 && s != "." && s != ".." && !s.chars().any(|c| matches!(c, '/' | '\\' | ':') || c.is_control())
}

/// The data files of one model, opened once each.
pub(crate) struct Store {
    dir: PathBuf,
    files: HashMap<String, (File, u64)>,
    total: u64,
}

impl Store {
    pub(crate) fn new(dir: &Path) -> Store {
        Store { dir: dir.to_path_buf(), files: HashMap::new(), total: 0 }
    }

    /// The `need` bytes of a tensor.
    pub(crate) fn read(&mut self, p: &Place, need: usize) -> R<Vec<u8>> {
        if !plain_name(&p.location) {
            return Err("onnx: external data must be a file in the folder of the model".to_string());
        }
        if p.length.is_some_and(|l| l != need as u64) {
            return Err(format!("onnx: external data has {} bytes, expected {need}", p.length.unwrap_or(0)));
        }
        self.total = self.total.saturating_add(need as u64);
        if self.total > MAX_FILE_BYTES {
            return Err("onnx: the external data is larger than 2 GiB".to_string());
        }
        if !self.files.contains_key(&p.location) {
            let path = self.dir.join(&p.location);
            let f = File::open(&path).map_err(|e| format!("onnx: cannot read {}: {e}", path.display()))?;
            let meta = f.metadata().map_err(|e| format!("onnx: cannot read {}: {e}", path.display()))?;
            if !meta.is_file() {
                return Err(format!("onnx: {} is not a file", path.display()));
            }
            self.files.insert(p.location.clone(), (f, meta.len()));
        }
        let (f, len) = self.files.get_mut(&p.location).ok_or_else(|| "onnx: external data".to_string())?;
        let offset = if plant70(6) { 0 } else { p.offset }; // planted: every tensor is read from the start of the file
        if offset.checked_add(need as u64).is_none_or(|end| end > *len) {
            return Err(format!("onnx: external data: {} is shorter than the model needs", p.location));
        }
        let mut buf = vec![0u8; need];
        f.seek(SeekFrom::Start(offset)).and_then(|_| f.read_exact(&mut buf)).map_err(|e| format!("onnx: cannot read {}: {e}", p.location))?;
        Ok(buf)
    }
}
