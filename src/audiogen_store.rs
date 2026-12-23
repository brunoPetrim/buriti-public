//! The user's own list of generated speech: ALWAYS the recipe (the text, the model, the voice, the speed, the length; never the audio) and,
//! only when the user switched `Keep generated audio` on (default OFF), the WAV too, encrypted, under a disk cap (default 200 MB; the
//! oldest audio is removed first, the recipes stay). The same rule as the picture list of image generation (owner decision of 2026-12-11).
//!
//! Where: `<history folder>/audiogen/`: `audio.bin` (the settings and the recipes, one encrypted file) and `<id>.aud` (one encrypted WAV
//! each). The history folder is the one of the request's device (`lan::history_store`). The routes are owner-only, so it is the owner's.
//! Same cipher and key as the conversations (`HistoryStore::cipher`). The text of a recipe is as private as a conversation: it is stored
//! encrypted and never logged.

use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{errcode::coded, history::HistoryStore};

const MAGIC_META: &[u8; 4] = b"BAG1";
const MAGIC_AUD: &[u8; 4] = b"BAG2";
const AAD_META: &[u8] = b"buriti-audiogen-list";
/// The most recipes kept (oldest dropped first).
pub const MAX_RECIPES: usize = 500;
pub const DEFAULT_CAP_MB: u64 = 200;
pub const CAP_MB_MAX: u64 = 100_000;
const MIB: u64 = 1024 * 1024;
/// A file larger than this is not a list file.
const MAX_META: u64 = 8 * MIB;

fn default_cap() -> u64 {
    DEFAULT_CAP_MB
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Recipe {
    pub id: String,
    pub created: u64,
    pub text: String,
    pub model: String,
    pub voice: String,
    pub lang: String,
    pub speed: f32,
    /// length of the speech in seconds
    pub seconds: f32,
    /// the version of Buriti that spoke it
    pub engine: String,
    pub has_audio: bool,
    /// size of the stored (encrypted) audio, 0 without one
    pub bytes: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Meta {
    #[serde(default)]
    pub keep_audio: bool,
    #[serde(default = "default_cap")]
    pub cap_mb: u64,
    /// audio removed because of the cap, since the setting was switched on
    #[serde(default)]
    pub trimmed: u64,
    #[serde(default)]
    pub items: Vec<Recipe>,
}

impl Default for Meta {
    fn default() -> Self {
        Meta { keep_audio: false, cap_mb: DEFAULT_CAP_MB, trimmed: 0, items: vec![] }
    }
}

impl Meta {
    pub fn used_bytes(&self) -> u64 {
        self.items.iter().filter(|r| r.has_audio).map(|r| r.bytes).sum()
    }
}

pub struct Store {
    dir: PathBuf,
    cipher: ChaCha20Poly1305,
}

fn io(e: impl std::fmt::Display) -> String {
    coded("err_dl_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))
}

/// Planted defects of the tests (`BURITI_PLANT_A40_TTSAPI=<n>`): 11 = the audio is kept although the setting is off, 12 = the disk cap is
/// not enforced, 13 = the recipe is not saved, 14 = a delete does nothing. Never true outside tests.
fn plant(n: u32) -> bool {
    crate::audiogen_api::plant(n)
}

impl Store {
    pub fn of(history: &HistoryStore) -> Self {
        Store { dir: history.dir().join("audiogen"), cipher: history.cipher() }
    }

    fn meta_path(&self) -> PathBuf {
        self.dir.join("audio.bin")
    }

    /// Only a 16-hex id names a file: nothing else can reach another path.
    fn aud_path(&self, id: &str) -> Result<PathBuf, String> {
        if valid_id(id) || plant(2) {
            Ok(self.dir.join(format!("{id}.aud")))
        } else {
            Err(coded("err_aud_item", &[], "That audio is not in your list."))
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

    /// Keeps a finished speech (its recipe: the text, the voice and the length, and the WAV) ONLY when the user asked for it (`keep` of the request or
    /// the setting); otherwise nothing of it is written, not even the text (0.9.1). Enforces the disk cap (oldest audio first; the recipe of an audio
    /// that the cap removed stays). Returns whether the audio was kept.
    pub fn record(&self, mut r: Recipe, wav: &[u8], keep_now: bool) -> Result<bool, String> {
        self.edit(|m| {
            let keep = m.keep_audio || keep_now || plant(11);
            // nothing is saved unless it was asked for (plant 13: the text of an unkept speech is written to the list anyway)
            if !keep && !plant(13) {
                return Ok(false);
            }
            if keep {
                let sealed = self.seal(MAGIC_AUD, r.id.as_bytes(), wav)?;
                std::fs::create_dir_all(&self.dir).map_err(io)?;
                crate::fsafe::write_atomic(&self.aud_path(&r.id)?, &sealed).map_err(io)?;
                r.has_audio = true;
                r.bytes = sealed.len() as u64;
            } else {
                r.has_audio = false;
                r.bytes = 0;
            }
            m.items.push(r.clone());
            while m.items.len() > MAX_RECIPES {
                let old = m.items.remove(0);
                if old.has_audio {
                    if let Ok(p) = self.aud_path(&old.id) {
                        let _ = std::fs::remove_file(p);
                    }
                }
            }
            if keep {
                self.enforce_cap(m);
            }
            Ok(keep && m.items.iter().any(|x| x.id == r.id && x.has_audio))
        })
    }

    /// Removes the oldest audio (not the recipes) until the stored audio fits the cap.
    fn enforce_cap(&self, m: &mut Meta) {
        if plant(12) {
            return;
        }
        let cap = m.cap_mb.saturating_mul(MIB);
        while m.used_bytes() > cap {
            let Some(i) = m.items.iter().position(|x| x.has_audio) else { break };
            if let Ok(p) = self.aud_path(&m.items[i].id) {
                let _ = std::fs::remove_file(p);
            }
            m.items[i].has_audio = false;
            m.items[i].bytes = 0;
            m.trimmed += 1;
        }
    }

    /// Settings: `keep_audio` and `cap_mb` (1 to `CAP_MB_MAX`). A lower cap trims at once.
    pub fn set_settings(&self, keep: Option<bool>, cap_mb: Option<u64>) -> Result<Meta, String> {
        self.edit(|m| {
            if let Some(k) = keep {
                m.keep_audio = k;
            }
            if let Some(c) = cap_mb {
                if c == 0 || c > CAP_MB_MAX {
                    return Err(coded("err_aud_cap", &[], format!("The disk space must be between 1 and {CAP_MB_MAX} MB.")));
                }
                m.cap_mb = c;
                self.enforce_cap(m);
            }
            Ok(m.clone())
        })
    }

    /// The decrypted WAV of an item.
    pub fn audio(&self, id: &str) -> Result<Vec<u8>, String> {
        let p = self.aud_path(id)?;
        let data = std::fs::read(p).map_err(|_| coded("err_aud_item", &[], "That audio is not in your list."))?;
        self.open(MAGIC_AUD, id.as_bytes(), &data)
    }

    /// Deletes one item (recipe and audio). `false` when it was not there.
    pub fn delete(&self, id: &str) -> Result<bool, String> {
        let p = self.aud_path(id)?;
        self.edit(|m| {
            let before = m.items.len();
            if !plant(14) {
                m.items.retain(|x| x.id != id);
                let _ = std::fs::remove_file(&p);
            }
            Ok(m.items.len() != before)
        })
    }

    /// Deletes every recipe and every audio file of this device (the settings stay).
    pub fn delete_all(&self) -> Result<usize, String> {
        self.edit(|m| {
            let n = m.items.len();
            if !plant(14) {
                for r in &m.items {
                    if let Ok(p) = self.aud_path(&r.id) {
                        let _ = std::fs::remove_file(p);
                    }
                }
                m.items.clear();
            }
            Ok(n)
        })
    }
}

/// A 16-hex id (the shape of `HistoryStore::new_id`). Anything else, a path included, is refused.
pub fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}
