//! Access to the plain KV cache of a `Session` for the on-disk prefix cache (`prefix_cache.rs`), the saved conversations
//! (`convstate.rs`) and the copy in memory (`chat_stash.rs`). A child module of `model`, so it can see the private fields. Only the
//! plain layout is supported, f16, 8-bit or 4-bit blocks (`kv_type`): CPU, no recurrent state, no Gemma 4 sliding buffer, no indexer caches.
//! Every other session gets `None` from `prefix_kv_rows` and is never saved or restored.
//!
//! Everything is counted in 16-bit units, so the callers do not care about the type: one 8-bit block (32 values) is 17 units, the f16
//! scale and then the 32 signed bytes; one 4-bit block is 9 units, the scale and then its 16 bytes. A block is copied exactly, never converted: the restored cache has the same bits.

use super::super::kvq4::{self, KvKind, Q4Blk};
use super::super::kvq8::{Q8Blk, BLOCK_BYTES};
use super::{Model, Session};

/// 16-bit units of one 8-bit block.
const BLOCK_UNITS: usize = BLOCK_BYTES / 2;
/// 16-bit units of one 4-bit block.
const Q4_UNITS: usize = kvq4::BLOCK_BYTES / 2;

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A61_KVQ8=<n>`. 1 the scale of a block is not restored; 2 the last byte of a
/// block is not restored; 3 the values (V) of an 8-bit cache are not written into the session.
fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A61_KVQ8").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

impl Session {
    /// How many leading tokens of `prompt` this session holds in a form that another session of the same model can copy (0 = none).
    pub(crate) fn shareable(&self, prompt: &[u32], lora_key: u64, rows: &[usize]) -> usize {
        let plain = self.cache_owner == 1 && self.lora_key == lora_key && self.img_key == 0 && self.spans.is_empty() && self.tokens.len() <= self.ctx;
        if !plain || self.prefix_kv_rows().as_deref() != Some(rows) {
            return 0;
        }
        self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count()
    }

    /// Gives the memory of the cache back to the system. The session holds nothing afterwards and cannot compute until it is replaced.
    pub(crate) fn drop_kv(&mut self) {
        for t in self.k.iter_mut().chain(&mut self.v).chain(&mut self.ix) {
            *t = Vec::new();
        }
        for t in self.kq.iter_mut().chain(&mut self.vq) {
            *t = Vec::new();
        }
        for t in self.k4.iter_mut().chain(&mut self.v4) {
            *t = Vec::new();
        }
        for t in &mut self.gidx {
            *t = Vec::new();
        }
        (self.rec, self.ds41, self.mtp, self.stash) = (None, None, None, None);
        self.tokens = Vec::new();
        self.cache_owner = 0;
        self.hollow = true;
    }

    /// Number of 16-bit units per position of every cache tensor, in the fixed order "K of every layer, then V of every layer"
    /// (0 for a layer without cache; V is empty for the MLA models). `None` = this session is not supported.
    pub(crate) fn prefix_kv_rows(&self) -> Option<Vec<usize>> {
        if self.rec.is_some() || self.ds41.is_some() || self.g4_window != 0 || self.ctx == 0 {
            return None;
        }
        if self.ix.iter().any(|x| !x.is_empty()) {
            return None;
        }
        if self.gidx.iter().any(|x| !x.is_empty()) {
            return None;
        }
        // a session keeps one type only; anything else is not a layout this file knows
        let kind = self.kv_kind();
        let (f, q8, q4) = (self.k.iter().chain(&self.v).any(|x| !x.is_empty()), self.kq.iter().chain(&self.vq).any(|x| !x.is_empty()), self.k4.iter().chain(&self.v4).any(|x| !x.is_empty()));
        if (f && kind != KvKind::F16) || (q8 && kind != KvKind::Q8) || (q4 && !matches!(kind, KvKind::Q4 { .. })) {
            return None;
        }
        let lens: Vec<(usize, usize)> = match kind {
            KvKind::F16 => self.k.iter().chain(&self.v).map(|t| (t.len(), 1)).collect(),
            KvKind::Q8 => self.kq.iter().chain(&self.vq).map(|t| (t.len(), BLOCK_UNITS)).collect(),
            KvKind::Q4 { .. } => self.k4.iter().chain(&self.v4).map(|t| (t.len(), Q4_UNITS)).collect(),
        };
        let mut rows = Vec::with_capacity(lens.len());
        for (len, units) in lens {
            if len % self.ctx != 0 {
                return None;
            }
            rows.push(len / self.ctx * units);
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
        if self.q8 {
            for (t, &r) in self.kq.iter().chain(self.vq.iter()).zip(rows) {
                for b in &t[..r / BLOCK_UNITS * n] {
                    out.extend_from_slice(&b.d.to_le_bytes());
                    out.extend(b.q.iter().map(|&q| q as u8));
                }
            }
            return out;
        }
        if self.q4 {
            for (t, &r) in self.k4.iter().chain(self.v4.iter()).zip(rows) {
                for b in &t[..r / Q4_UNITS * n] {
                    out.extend_from_slice(&b.d.to_le_bytes());
                    out.extend_from_slice(&b.q);
                }
            }
            return out;
        }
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
        if self.q8 {
            let mut blocks = data.chunks_exact(BLOCK_BYTES);
            let layers = self.kq.len();
            for (i, (t, &r)) in self.kq.iter_mut().chain(self.vq.iter_mut()).zip(rows).enumerate() {
                for (b, src) in t[..r / BLOCK_UNITS * n].iter_mut().zip(&mut blocks) {
                    if plant(3) && i >= layers {
                        continue;
                    }
                    let mut new = Q8Blk { d: if plant(1) { b.d } else { u16::from_le_bytes([src[0], src[1]]) }, q: b.q };
                    let keep = if plant(2) { new.q.len() - 1 } else { new.q.len() };
                    for (q, &x) in new.q[..keep].iter_mut().zip(&src[2..]) {
                        *q = x as i8;
                    }
                    *b = new;
                }
            }
            return true;
        }
        if self.q4 {
            let mut blocks = data.chunks_exact(kvq4::BLOCK_BYTES);
            for (t, &r) in self.k4.iter_mut().chain(self.v4.iter_mut()).zip(rows) {
                for (b, src) in t[..r / Q4_UNITS * n].iter_mut().zip(&mut blocks) {
                    let mut new = Q4Blk { d: u16::from_le_bytes([src[0], src[1]]), q: b.q };
                    let keep = if kvq4::plant(6) { new.q.len() - 1 } else { new.q.len() };
                    new.q[..keep].copy_from_slice(&src[2..2 + keep]);
                    *b = new;
                }
            }
            return true;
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
    /// A string that names the architecture, the shape of the model and the KV type of its sessions (rotated or not included), for the keys of the prefix cache
    /// and of the saved conversations.
    pub(crate) fn prefix_arch(&self) -> String {
        let a = self.gguf.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("?");
        let c = &self.cfg;
        let kv = self.kv_kind().tag();
        // a72: a model that reads its prompts through Apple's library (`macauto.rs`) writes other values; nothing is added otherwise
        format!("{a}/{}/{}/{}/{}/{}/{}/kv={kv}{}", c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_vocab, self.mac_read().tag())
    }
}
