//! The user's own list of generated pictures: ALWAYS the recipe (prompt, seed, steps, model, size, engine version; never the picture),
//! and, only when the user switched `Keep generated images` on (default OFF), the PNG too, encrypted, under a disk cap (default 500 MB;
//! the oldest pictures are removed first, the recipes stay). Owner decision of 2026-12-11.
//!
//! Where: `<history folder>/imagegen/`: `gallery.bin` (the settings and the recipes, one encrypted file) and `<id>.img` (one encrypted
//! picture each). The history folder is the one of the request's device (`lan::history_store`): the owner's computer has `history/`, a
//! device of the network has its own `history-remote/` unless the owner shared the history (D233), so a device only sees its own list.
//! Same cipher and key as the conversations (`HistoryStore::cipher`). Nothing of this is logged.

use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{errcode::coded, history::HistoryStore};

const MAGIC_META: &[u8; 4] = b"BIG1";
const MAGIC_IMG: &[u8; 4] = b"BIG2";
const AAD_META: &[u8] = b"buriti-imagegen-gallery";
/// The most recipes kept (oldest dropped first); they are a few hundred bytes each.
pub const MAX_RECIPES: usize = 1000;
pub const DEFAULT_CAP_MB: u64 = 500;
pub const CAP_MB_MAX: u64 = 100_000;
const MIB: u64 = 1024 * 1024;
/// A file larger than this is not a gallery file.
const MAX_META: u64 = 8 * MIB;

fn default_cap() -> u64 {
    DEFAULT_CAP_MB
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Recipe {
    pub id: String,
    pub created: u64,
    pub prompt: String,
    pub negative: Option<String>,
    pub seed: u64,
    pub steps: u32,
    pub guidance: f32,
    pub model: String,
    pub size: u32,
    /// the version of Buriti that drew it
    pub engine: String,
    pub has_image: bool,
    /// size of the stored (encrypted) picture, 0 without one
    pub bytes: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Meta {
    #[serde(default)]
    pub keep_images: bool,
    #[serde(default = "default_cap")]
    pub cap_mb: u64,
    /// the acceptable-use notice was acknowledged on this device
    #[serde(default)]
    pub notice_ack: bool,
    /// pictures removed because of the cap, since the setting was switched on
    #[serde(default)]
    pub trimmed: u64,
    #[serde(default)]
    pub items: Vec<Recipe>,
}

impl Default for Meta {
    fn default() -> Self {
        Meta { keep_images: false, cap_mb: DEFAULT_CAP_MB, notice_ack: false, trimmed: 0, items: vec![] }
    }
}

impl Meta {
    pub fn used_bytes(&self) -> u64 {
        self.items.iter().filter(|r| r.has_image).map(|r| r.bytes).sum()
    }
}

pub struct Gallery {
    dir: PathBuf,
    cipher: ChaCha20Poly1305,
}

fn io(e: impl std::fmt::Display) -> String {
    coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))
}

impl Gallery {
    pub fn of(history: &HistoryStore) -> Self {
        Gallery { dir: history.dir().join("imagegen"), cipher: history.cipher() }
    }

    fn meta_path(&self) -> PathBuf {
        self.dir.join("gallery.bin")
    }

    fn img_path(&self, id: &str) -> Result<PathBuf, String> {
        if id.len() == 16 && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
            Ok(self.dir.join(format!("{id}.img")))
        } else {
            Err(coded("err_img_item", &[], "That picture is not in your list."))
        }
    }

    fn seal(&self, magic: &[u8; 4], aad: &[u8], plain: &[u8]) -> Result<Vec<u8>, String> {
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
        let ct = self.cipher.encrypt(Nonce::from_slice(&nonce), Payload { msg: plain, aad }).map_err(|_| coded("err_encrypt", &[], "failed to encrypt"))?;
        let mut out = Vec::with_capacity(16 + ct.len());
        out.extend_from_slice(magic);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ct);
        Ok(out)
    }

    fn open(&self, magic: &[u8; 4], aad: &[u8], data: &[u8]) -> Result<Vec<u8>, String> {
        if data.len() < 4 + 12 + 16 || &data[..4] != magic {
            return Err(coded("err_chat_file", &[], "invalid conversation file"));
        }
        self.cipher
            .decrypt(Nonce::from_slice(&data[4..16]), Payload { msg: &data[16..], aad })
            .map_err(|_| coded("err_decrypt", &[], "could not decrypt (different key or the file was changed)"))
    }

    /// A missing file is the defaults; a file that does not decrypt is an error, never silently emptied.
    pub fn load(&self) -> Result<Meta, String> {
        let p = self.meta_path();
        let meta = match std::fs::metadata(&p) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Meta::default()),
            Err(e) => return Err(io(e)),
        };
        if meta.len() > MAX_META {
            return Err(coded("err_chat_file", &[], "invalid conversation file"));
        }
        let data = std::fs::read(&p).map_err(io)?;
        let plain = self.open(MAGIC_META, AAD_META, &data)?;
        serde_json::from_slice(&plain).map_err(|e| e.to_string())
    }

    fn save(&self, m: &Meta) -> Result<(), String> {
        let plain = serde_json::to_vec(m).map_err(|e| e.to_string())?;
        let out = self.seal(MAGIC_META, AAD_META, &plain)?;
        std::fs::create_dir_all(&self.dir).map_err(io)?;
        crate::fsafe::write_atomic(&self.meta_path(), &out).map_err(io)
    }

    /// Load, change, save, one at a time (also across instances that share the folder).
    pub fn edit<T>(&self, f: impl FnOnce(&mut Meta) -> Result<T, String>) -> Result<T, String> {
        std::fs::create_dir_all(&self.dir).map_err(io)?;
        let _g = crate::fsafe::lock(&self.meta_path())?;
        let mut m = self.load()?;
        let v = f(&mut m)?;
        self.save(&m)?;
        Ok(v)
    }

    /// Keeps the recipe of a finished picture and, when the user asked for it, the picture. Enforces the disk cap (oldest pictures first).
    /// Returns whether the picture was kept.
    pub fn record(&self, mut r: Recipe, png: &[u8]) -> Result<bool, String> {
        self.edit(|m| {
            let keep = m.keep_images || super::plant(15);
            if keep {
                let sealed = self.seal(MAGIC_IMG, r.id.as_bytes(), png)?;
                std::fs::create_dir_all(&self.dir).map_err(io)?;
                crate::fsafe::write_atomic(&self.img_path(&r.id)?, &sealed).map_err(io)?;
                r.has_image = true;
                r.bytes = sealed.len() as u64;
            } else {
                r.has_image = false;
                r.bytes = 0;
            }
            if !super::plant(19) {
                m.items.push(r.clone());
            }
            // too many recipes: the oldest go (with their pictures)
            while m.items.len() > MAX_RECIPES {
                let old = m.items.remove(0);
                if old.has_image {
                    if let Ok(p) = self.img_path(&old.id) {
                        let _ = std::fs::remove_file(p);
                    }
                }
            }
            if keep {
                self.enforce_cap(m);
            }
            Ok(keep && m.items.iter().any(|x| x.id == r.id && x.has_image))
        })
    }

    /// Removes the oldest pictures (not the recipes) until the stored pictures fit the cap.
    fn enforce_cap(&self, m: &mut Meta) {
        if super::plant(16) {
            return;
        }
        let cap = m.cap_mb.saturating_mul(MIB);
        while m.used_bytes() > cap {
            // oldest picture first (the list is in the order the pictures were made)
            let Some(i) = m.items.iter().position(|x| x.has_image) else { break };
            if let Ok(p) = self.img_path(&m.items[i].id) {
                let _ = std::fs::remove_file(p);
            }
            m.items[i].has_image = false;
            m.items[i].bytes = 0;
            m.trimmed += 1;
        }
    }

    /// Settings: `keep_images` and `cap_mb` (1 to `CAP_MB_MAX`). A lower cap trims at once.
    pub fn set_settings(&self, keep: Option<bool>, cap_mb: Option<u64>) -> Result<Meta, String> {
        self.edit(|m| {
            if let Some(k) = keep {
                m.keep_images = k;
            }
            if let Some(c) = cap_mb {
                if c == 0 || c > CAP_MB_MAX {
                    return Err(coded("err_img_cap", &[], format!("The disk space must be between 1 and {CAP_MB_MAX} MB.")));
                }
                m.cap_mb = c;
                self.enforce_cap(m);
            }
            Ok(m.clone())
        })
    }

    pub fn ack_notice(&self) -> Result<(), String> {
        self.edit(|m| {
            m.notice_ack = true;
            Ok(())
        })
    }

    /// The decrypted PNG of an item.
    pub fn image(&self, id: &str) -> Result<Vec<u8>, String> {
        let p = self.img_path(id)?;
        let data = std::fs::read(p).map_err(|_| coded("err_img_item", &[], "That picture is not in your list."))?;
        self.open(MAGIC_IMG, id.as_bytes(), &data)
    }

    /// Deletes one item (recipe and picture). `false` when it was not there.
    pub fn delete(&self, id: &str) -> Result<bool, String> {
        let p = self.img_path(id)?;
        self.edit(|m| {
            let before = m.items.len();
            if !super::plant(17) {
                m.items.retain(|x| x.id != id);
                let _ = std::fs::remove_file(&p);
            }
            Ok(m.items.len() != before)
        })
    }

    /// Deletes every recipe and every picture of this device (the settings stay).
    pub fn delete_all(&self) -> Result<usize, String> {
        self.edit(|m| {
            let n = m.items.len();
            if !super::plant(17) {
                for r in &m.items {
                    if let Ok(p) = self.img_path(&r.id) {
                        let _ = std::fs::remove_file(p);
                    }
                }
                m.items.clear();
            }
            Ok(n)
        })
    }
}
