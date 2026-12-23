//! Voice packs: a voice is a matrix of style vectors, `float32 [rows, 256]` (510 rows in every Kitten, Kokoro and Canora
//! file found), one row per input length. A chunk uses the row of its token count.
//!
//! Source: the vendor `model.py` (`pack[min(len(tokens) - 1, pack.shape[0] - 1)]`, the tokens INCLUDING the three padding
//! ids) and the study (`style[:, :128]` conditions the decoder and `style[:, 128:]` the prosody predictor: both halves are
//! passed to the graph as one `[1, 256]` input, nothing is split here).

use std::path::Path;

use super::npy::{self, NpyArray};

/// Width of a style vector.
pub(crate) const STYLE_DIM: usize = 256;
/// More rows than this is not a voice.
pub(crate) const MAX_ROWS: usize = 4096;

/// One voice: `rows` style vectors of `STYLE_DIM` floats.
#[derive(Clone, Debug)]
pub(crate) struct Voice {
    key: String,
    rows: usize,
    data: Vec<f32>,
}

impl Voice {
    /// A voice from an `.npy` array (a Kitten pack entry). The shape must be `[rows, 256]` and every value finite.
    pub(crate) fn from_array(key: &str, a: NpyArray) -> Result<Voice, String> {
        if a.shape.len() != 2 || a.shape[1] != STYLE_DIM || a.shape[0] == 0 || a.shape[0] > MAX_ROWS {
            return Err(format!("the voice '{key}' has the shape {:?}, expected [rows, {STYLE_DIM}] with 1 to {MAX_ROWS} rows", a.shape));
        }
        if a.data.len() != a.shape[0] * STYLE_DIM {
            return Err(format!("the voice '{key}' has {} values for the shape {:?}", a.data.len(), a.shape));
        }
        if a.data.iter().any(|v| !v.is_finite()) {
            return Err(format!("the voice '{key}' holds a value that is not a finite number"));
        }
        Ok(Voice { key: key.to_string(), rows: a.shape[0], data: a.data })
    }

    /// A voice from raw little-endian float32 bytes (the `.bin` files of Kokoro and Canora: 522,240 bytes = 510 x 256 x 4).
    pub(crate) fn from_raw_f32_le(key: &str, bytes: &[u8]) -> Result<Voice, String> {
        let row_bytes = STYLE_DIM * 4;
        if bytes.is_empty() || bytes.len() % row_bytes != 0 {
            return Err(format!("the voice '{key}' has {} bytes, not a whole number of {STYLE_DIM}-value rows", bytes.len()));
        }
        let rows = bytes.len() / row_bytes;
        let data: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Voice::from_array(key, NpyArray { shape: vec![rows, STYLE_DIM], data })
    }

    pub(crate) fn key(&self) -> &str {
        &self.key
    }

    pub(crate) fn rows(&self) -> usize {
        self.rows
    }

    /// Row of the pack for an input of `token_count` ids (the padding ids included): `token_count - 1`, at most the last row.
    pub(crate) fn row_index(&self, token_count: usize) -> usize {
        let want = if super::plant(1) { token_count } else { token_count.saturating_sub(1) };
        want.min(self.rows - 1)
    }

    /// The 256 values of the style row for an input of `token_count` ids.
    pub(crate) fn style_row(&self, token_count: usize) -> &[f32] {
        let r = self.row_index(token_count);
        &self.data[r * STYLE_DIM..(r + 1) * STYLE_DIM]
    }
}

/// The voices of one file.
#[derive(Clone, Debug, Default)]
pub(crate) struct VoiceSet {
    voices: Vec<Voice>,
}

impl VoiceSet {
    pub(crate) fn from_voices(voices: Vec<Voice>) -> VoiceSet {
        VoiceSet { voices }
    }

    /// Voices from the bytes of an `.npz` pack.
    pub(crate) fn from_npz_bytes(bytes: &[u8]) -> Result<VoiceSet, String> {
        let mut voices = Vec::new();
        for (key, arr) in npy::read_npz(bytes)? {
            voices.push(Voice::from_array(&key, arr)?);
        }
        if voices.is_empty() {
            return Err("the voices file holds no voice".into());
        }
        Ok(VoiceSet { voices })
    }

    /// Voices from a file.
    pub(crate) fn load(path: &Path) -> Result<VoiceSet, String> {
        let mut voices = Vec::new();
        for (key, arr) in npy::read_npz_file(path)? {
            voices.push(Voice::from_array(&key, arr)?);
        }
        if voices.is_empty() {
            return Err("the voices file holds no voice".into());
        }
        Ok(VoiceSet { voices })
    }

    pub(crate) fn len(&self) -> usize {
        self.voices.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.voices.is_empty()
    }

    /// The voice with this key, in any letter case.
    pub(crate) fn get(&self, key: &str) -> Option<&Voice> {
        self.voices.iter().find(|v| v.key.eq_ignore_ascii_case(key))
    }

    pub(crate) fn keys(&self) -> Vec<&str> {
        self.voices.iter().map(|v| v.key.as_str()).collect()
    }

    pub(crate) fn first(&self) -> Option<&Voice> {
        self.voices.first()
    }

    /// The voice after the one with `key` (wrapping around): used by the planted-defect tests only.
    pub(crate) fn other_than(&self, key: &str) -> Option<&Voice> {
        self.voices.iter().find(|v| !v.key.eq_ignore_ascii_case(key))
    }
}
