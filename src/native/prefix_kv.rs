//! Access to the plain f16 KV cache of a `Session` for the on-disk prefix cache (`prefix_cache.rs`). A child module of `model`, so it
//! can see the private fields. Only the plain layout is supported: f16 (not q8), CPU, no recurrent state, no Gemma 4 sliding buffer,
//! no indexer caches. Every other session gets `None` from `prefix_kv_rows` and is never saved or restored.

use super::{Model, Session};

impl Session {
    /// Number of u16 values per position of every cache tensor, in the fixed order "K of every layer, then V of every layer"
    /// (0 for a layer without cache; V is empty for the MLA models). `None` = this session is not supported.
    pub(crate) fn prefix_kv_rows(&self) -> Option<Vec<usize>> {
        if self.q8 || self.rec.is_some() || self.ds41.is_some() || self.g4_window != 0 || self.ctx == 0 {
            return None;
        }
        if self.ix.iter().any(|x| !x.is_empty()) {
            return None;
        }
        if self.gidx.iter().any(|x| !x.is_empty()) || self.kq.iter().chain(self.vq.iter()).any(|x| !x.is_empty()) {
            return None;
        }
        let mut rows = Vec::with_capacity(self.k.len() + self.v.len());
        for t in self.k.iter().chain(self.v.iter()) {
            if t.len() % self.ctx != 0 {
                return None;
            }
            rows.push(t.len() / self.ctx);
        }
        if rows.iter().all(|&r| r == 0) {
            None
        } else {
            Some(rows)
        }
    }

    /// The bytes (little endian) of positions `0..n` of every tensor, in the order of `prefix_kv_rows`.
    pub(crate) fn prefix_kv_export(&self, rows: &[usize], n: usize) -> Vec<u8> {
        let total: usize = rows.iter().map(|r| r * n * 2).sum();
        let mut out = Vec::with_capacity(total);
        for (t, &r) in self.k.iter().chain(self.v.iter()).zip(rows) {
            for &x in &t[..r * n] {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    /// Writes `data` (the output of `prefix_kv_export` for the same `rows` and `n`) into positions `0..n`. Returns false, having
    /// written NOTHING, when the layout or the length does not match this session.
    pub(crate) fn prefix_kv_import(&mut self, rows: &[usize], n: usize, data: &[u8]) -> bool {
        match self.prefix_kv_rows() {
            Some(mine) if mine == rows && n <= self.ctx => {}
            _ => return false,
        }
        let total: usize = rows.iter().map(|r| r * n * 2).sum();
        if data.len() != total {
            return false;
        }
        let mut pos = 0usize;
        for (t, &r) in self.k.iter_mut().chain(self.v.iter_mut()).zip(rows) {
            for x in &mut t[..r * n] {
                *x = u16::from_le_bytes([data[pos], data[pos + 1]]);
                pos += 2;
            }
        }
        true
    }
}

impl Model {
    /// A string that names the architecture and the shape of the model for the key of the prefix cache.
    pub(crate) fn prefix_arch(&self) -> String {
        let a = self.gguf.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("?");
        let c = &self.cfg;
        format!("{a}/{}/{}/{}/{}/{}/{}", c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_vocab)
    }
}
