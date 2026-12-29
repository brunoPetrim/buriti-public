//! Provenance: what a file made by `quantize::run` says about itself. Six string entries in the GGUF metadata (harmless for
//! llama.cpp, which ignores unknown keys): `buriti.quantized_by`, `_from`, `_type`, `_imatrix`, `_overrides`, `_requantized`.
//! `provenance(path)` reads only the header, so the model list can show "Quantized in Buriti" cheaply.

use std::{io::Read, path::Path};

use serde::Serialize;

use super::{header, plant};

pub const KEY_BY: &str = "buriti.quantized_by";
pub const KEY_FROM: &str = "buriti.quantized_from";
pub const KEY_TYPE: &str = "buriti.quantized_type";
pub const KEY_IMATRIX: &str = "buriti.quantized_imatrix";
pub const KEY_OVERRIDES: &str = "buriti.quantized_overrides";
pub const KEY_REQUANTIZED: &str = "buriti.quantized_requantized";

/// The prefix of every key of this module: a source file that already has them (a Buriti-made file converted again) gets
/// them replaced, never duplicated.
pub const KEY_PREFIX: &str = "buriti.quantized_";

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Provenance {
    /// "Buriti <version>"
    pub by: String,
    /// file name of the model it was made from
    pub from: String,
    /// the file type, e.g. "Q4_K_M"
    pub qtype: String,
    /// name of the importance matrix used ("" when none)
    pub imatrix: String,
    /// "output=Q8_0,token_embd=Q8_0" ("" when none)
    pub overrides: String,
    /// the source was already quantized
    pub requantized: bool,
}

impl Provenance {
    pub fn new(from: &str, qtype: &str, imatrix: &str, overrides: &str, requantized: bool) -> Provenance {
        Provenance {
            by: format!("Buriti {}", env!("CARGO_PKG_VERSION")),
            from: from.to_string(),
            qtype: qtype.to_string(),
            imatrix: imatrix.to_string(),
            overrides: overrides.to_string(),
            requantized,
        }
    }

    /// The metadata entries (raw GGUF bytes), in the order of the keys above.
    pub(super) fn entries(&self) -> Vec<Vec<u8>> {
        let req = if self.requantized { "true" } else { "false" };
        let req = if plant(11) { "false" } else { req }; // planted: the requantized flag is always false
        vec![
            header::kv_str(KEY_BY, &self.by),
            header::kv_str(KEY_FROM, &self.from),
            header::kv_str(KEY_TYPE, &self.qtype),
            header::kv_str(KEY_IMATRIX, &self.imatrix),
            header::kv_str(KEY_OVERRIDES, &self.overrides),
            header::kv_str(KEY_REQUANTIZED, req),
        ]
    }
}

/// The provenance of the GGUF at `path`, or `None` when the file has none (or is not a readable GGUF). Reads only the start
/// of the file: the metadata comes before the tensor data; the window grows until the whole metadata fits.
pub fn provenance(path: &Path) -> Option<Provenance> {
    with_header(path, from_header)
}

/// Reads as much of the start of `path` as its metadata needs and gives it to `read` (`None`: not a readable GGUF).
pub(super) fn with_header<T>(path: &Path, read: impl Fn(&[u8], &header::RawHeader) -> Option<T>) -> Option<T> {
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut want: u64 = 1 << 20;
    loop {
        let n = want.min(len) as usize;
        let mut buf = vec![0u8; n];
        f.read_exact(&mut buf).ok()?;
        if buf.len() < 4 || &buf[..4] != b"GGUF" {
            return None;
        }
        match header::scan(&buf, 32) {
            Ok(h) => return read(&buf, &h),
            Err(_) if want >= len || want >= (1 << 29) || plant(18) => return None,
            Err(_) => {
                // not enough bytes yet: read again from the start with a larger window
                want = want.saturating_mul(4);
                use std::io::{Seek, SeekFrom};
                f.seek(SeekFrom::Start(0)).ok()?;
            }
        }
    }
}

fn from_header(b: &[u8], h: &header::RawHeader) -> Option<Provenance> {
    let get = |k: &str| h.kvs.iter().find(|kv| kv.key == k).and_then(|kv| header::string_value(b, kv));
    Some(Provenance {
        by: get(KEY_BY)?,
        from: get(KEY_FROM).unwrap_or_default(),
        qtype: get(KEY_TYPE)?,
        imatrix: get(KEY_IMATRIX).unwrap_or_default(),
        overrides: get(KEY_OVERRIDES).unwrap_or_default(),
        requantized: get(KEY_REQUANTIZED).as_deref() == Some("true"),
    })
}
