//! Presets ("assistants") and folders for conversations (D139).
//!
//! One small encrypted file, `organize.bin`, beside the conversation files: `"BRO1" + nonce(12) + ChaCha20-Poly1305(json)`
//! with the same key as the history and the fixed associated data `buriti-organize`, so a conversation file copied over it
//! (or the reverse) does not decrypt. Nothing about presets, folder names or which conversation is in which folder is
//! written in plain text. The conversation files themselves are NOT changed (no new field in `Chat`): the folder and the
//! preset of a conversation live here, in `assign`, which keeps every old history file valid and readable by an older build.
//!
//! A preset is a saved system prompt plus parameters. The server only stores it and hands out the final text
//! (`Preset::prompt`); the web page puts that text as the first message of each `/api/chat` request and sends the
//! temperature, so a preset is never written into the conversation itself.

use std::{collections::BTreeMap, path::PathBuf};

use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};

use crate::{errcode::coded, history::HistoryStore};

const MAGIC: &[u8; 4] = b"BRO1";
const AAD: &[u8] = b"buriti-organize";
pub const MAX_PRESETS: usize = 50;
pub const MAX_FOLDERS: usize = 100;
pub const MAX_NAME: usize = 60;
pub const MAX_SYSTEM: usize = 8000;
pub const MAX_LANGUAGE: usize = 40;
const MAX_FILE: u64 = 4 * 1024 * 1024;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Preset {
    #[serde(default)]
    pub id: String,
    pub name: String,
    /// The system prompt ("" = none).
    #[serde(default)]
    pub system: String,
    /// Sampling temperature; absent = the engine's default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Context size in tokens this preset wants; 0 = leave the current setting alone.
    #[serde(default)]
    pub ctx: u32,
    /// The language the answers must be in ("" = whatever the model chooses).
    #[serde(default)]
    pub language: String,
}

impl Preset {
    /// The text sent as the system message: the system prompt, then the language rule. "" when there is nothing to say.
    pub fn prompt(&self) -> String {
        let mut s = self.system.trim().to_string();
        let lang = self.language.trim();
        if !lang.is_empty() {
            if !s.is_empty() {
                s.push_str("\n\n");
            }
            s.push_str(&format!("Always reply in {lang}."));
        }
        s
    }

    /// Trims and checks the values; the caller assigns the id.
    fn clean(mut self) -> Result<Self, String> {
        self.name = one_line(&self.name, MAX_NAME);
        if self.name.is_empty() {
            return Err(coded("err_org_name", &[], "The name is empty."));
        }
        if self.system.chars().count() > MAX_SYSTEM {
            return Err(coded("err_org_system", &[&MAX_SYSTEM.to_string()], format!("The system prompt is longer than {MAX_SYSTEM} characters.")));
        }
        self.system = self.system.chars().filter(|c| !c.is_control() || matches!(c, '\n' | '\t')).collect::<String>().replace("\r\n", "\n");
        self.language = one_line(&self.language, MAX_LANGUAGE);
        if let Some(t) = self.temperature {
            if !t.is_finite() || !(0.0..=2.0).contains(&t) {
                return Err(coded("err_org_value", &[], "The temperature must be between 0 and 2, and the context 0 (keep) or 256 to 1048576."));
            }
        }
        if self.ctx != 0 && !(256..=1_048_576).contains(&self.ctx) {
            return Err(coded("err_org_value", &[], "The temperature must be between 0 and 2, and the context 0 (keep) or 256 to 1048576."));
        }
        Ok(self)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Folder {
    #[serde(default)]
    pub id: String,
    pub name: String,
}

/// Where one conversation is: its folder and its preset ("" = none).
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Assign {
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub folder: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub preset: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Organize {
    #[serde(default)]
    pub presets: Vec<Preset>,
    #[serde(default)]
    pub folders: Vec<Folder>,
    /// conversation id -> its folder and preset
    #[serde(default)]
    pub assign: BTreeMap<String, Assign>,
}

fn one_line(s: &str, max: usize) -> String {
    s.chars().map(|c| if c.is_control() { ' ' } else { c }).collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ").chars().take(max).collect()
}

fn not_found(what: &str) -> String {
    coded("err_org_not_found", &[what], format!("Not found: {what}"))
}

impl Organize {
    /// A preset by id.
    pub fn preset(&self, id: &str) -> Option<&Preset> {
        self.presets.iter().find(|p| p.id == id)
    }

    pub fn add_preset(&mut self, p: Preset) -> Result<Preset, String> {
        if self.presets.len() >= MAX_PRESETS {
            return Err(coded("err_org_limit", &[&MAX_PRESETS.to_string()], format!("At most {MAX_PRESETS} presets.")));
        }
        let mut p = p.clean()?;
        p.id = HistoryStore::new_id();
        self.presets.push(p.clone());
        Ok(p)
    }

    pub fn update_preset(&mut self, id: &str, p: Preset) -> Result<Preset, String> {
        let mut p = p.clean()?;
        let slot = self.presets.iter_mut().find(|x| x.id == id).ok_or_else(|| not_found("preset"))?;
        p.id = id.to_string();
        *slot = p.clone();
        Ok(p)
    }

    /// Removes a preset; the conversations that used it simply have none any more.
    pub fn delete_preset(&mut self, id: &str) -> Result<(), String> {
        let n = self.presets.len();
        self.presets.retain(|p| p.id != id);
        if self.presets.len() == n {
            return Err(not_found("preset"));
        }
        for a in self.assign.values_mut() {
            if a.preset == id {
                a.preset.clear();
            }
        }
        self.assign.retain(|_, a| !a.folder.is_empty() || !a.preset.is_empty());
        Ok(())
    }

    pub fn add_folder(&mut self, name: &str) -> Result<Folder, String> {
        if self.folders.len() >= MAX_FOLDERS {
            return Err(coded("err_org_limit", &[&MAX_FOLDERS.to_string()], format!("At most {MAX_FOLDERS} folders.")));
        }
        let name = one_line(name, MAX_NAME);
        if name.is_empty() {
            return Err(coded("err_org_name", &[], "The name is empty."));
        }
        let f = Folder { id: HistoryStore::new_id(), name };
        self.folders.push(f.clone());
        Ok(f)
    }

    pub fn rename_folder(&mut self, id: &str, name: &str) -> Result<Folder, String> {
        let name = one_line(name, MAX_NAME);
        if name.is_empty() {
            return Err(coded("err_org_name", &[], "The name is empty."));
        }
        let f = self.folders.iter_mut().find(|f| f.id == id).ok_or_else(|| not_found("folder"))?;
        f.name = name;
        Ok(f.clone())
    }

    /// Removes a folder; its conversations are NOT deleted, they just have no folder.
    pub fn delete_folder(&mut self, id: &str) -> Result<(), String> {
        let n = self.folders.len();
        self.folders.retain(|f| f.id != id);
        if self.folders.len() == n {
            return Err(not_found("folder"));
        }
        for a in self.assign.values_mut() {
            if a.folder == id {
                a.folder.clear();
            }
        }
        self.assign.retain(|_, a| !a.folder.is_empty() || !a.preset.is_empty());
        Ok(())
    }

    /// Puts a conversation in a folder and/or gives it a preset. `None` leaves that part as it is, `Some("")` clears it.
    pub fn assign(&mut self, chat: &str, folder: Option<&str>, preset: Option<&str>) -> Result<(), String> {
        if let Some(f) = folder {
            if !f.is_empty() && !self.folders.iter().any(|x| x.id == f) {
                return Err(not_found("folder"));
            }
        }
        if let Some(p) = preset {
            if !p.is_empty() && self.preset(p).is_none() {
                return Err(not_found("preset"));
            }
        }
        let mut a = self.assign.get(chat).cloned().unwrap_or_default();
        if let Some(f) = folder {
            a.folder = f.to_string();
        }
        if let Some(p) = preset {
            a.preset = p.to_string();
        }
        if a.folder.is_empty() && a.preset.is_empty() {
            self.assign.remove(chat);
        } else {
            self.assign.insert(chat.to_string(), a);
        }
        Ok(())
    }
}

/// The encrypted file. Built from the history store so the key handling is the same one.
pub struct OrganizeStore {
    path: PathBuf,
    cipher: ChaCha20Poly1305,
    /// Tests only: skip the lock, to prove that without it updates are lost.
    #[cfg(test)]
    pub(crate) unlocked: bool,
}

impl OrganizeStore {
    pub fn new(history: &HistoryStore) -> Self {
        Self { path: history.dir().join("organize.bin"), cipher: history.cipher(), #[cfg(test)] unlocked: false }
    }

    /// A missing file is an empty set; a file that does not decrypt (another key, or changed) is an error, never silently emptied.
    pub fn load(&self) -> Result<Organize, String> {
        let meta = match std::fs::metadata(&self.path) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Organize::default()),
            Err(e) => return Err(e.to_string()),
        };
        if meta.len() > MAX_FILE {
            return Err(coded("err_chat_file", &[], "invalid conversation file"));
        }
        let data = std::fs::read(&self.path).map_err(|e| e.to_string())?;
        if data.len() < 4 + 12 + 16 || &data[..4] != MAGIC {
            return Err(coded("err_chat_file", &[], "invalid conversation file"));
        }
        let plain = self
            .cipher
            .decrypt(Nonce::from_slice(&data[4..16]), Payload { msg: &data[16..], aad: AAD })
            .map_err(|_| coded("err_decrypt", &[], "could not decrypt (different key or the file was changed)"))?;
        serde_json::from_slice(&plain).map_err(|e| e.to_string())
    }

    pub fn save(&self, o: &Organize) -> Result<(), String> {
        let plain = serde_json::to_vec(o).map_err(|e| e.to_string())?;
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
        let ct = self.cipher.encrypt(Nonce::from_slice(&nonce), Payload { msg: &plain, aad: AAD }).map_err(|_| coded("err_encrypt", &[], "failed to encrypt"))?;
        let mut out = Vec::with_capacity(16 + ct.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ct);
        if let Some(dir) = self.path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        crate::fsafe::write_atomic_private(&self.path, &out).map_err(|e| e.to_string())
    }

    /// Load, change, save: one at a time, across threads AND across Buriti instances that share the data folder (a lock on
    /// `organize.bin.lock`, held only for this step). The closure's value is returned when the save worked.
    pub fn edit<T>(&self, f: impl FnOnce(&mut Organize) -> Result<T, String>) -> Result<T, String> {
        #[cfg(test)]
        let on = !self.unlocked;
        #[cfg(not(test))]
        let on = true;
        let _g = crate::fsafe::lock_if(on, &self.path)?;
        let mut o = self.load()?;
        let v = f(&mut o)?;
        self.save(&o)?;
        Ok(v)
    }
}

#[cfg(test)]
#[path = "organize_tests.rs"]
mod tests;
