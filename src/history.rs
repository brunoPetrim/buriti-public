//! Histórico de conversas criptografado em disco.
//!
//! Cada conversa é um arquivo `history/<id>.chat`: `"BRT1" + nonce(12) + ChaCha20-Poly1305(json)`.
//! O id da conversa entra como dado associado (AAD), então um arquivo renomeado não decifra.
//! A chave (32 bytes aleatórios) é gerada no primeiro uso e guardada no perfil do usuário.

use std::path::{Path, PathBuf};

use chacha20poly1305::{
    aead::{Aead, KeyInit, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};

const MAGIC: &[u8; 4] = b"BRT1";

/// Metadados de um arquivo anexado a uma mensagem do usuário. O CONTEÚDO do arquivo nunca é guardado
/// (nem o caminho: o navegador não o expõe). Campos desconhecidos (como um `text` enviado por engano)
/// são descartados na leitura.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct AttachMeta {
    pub name: String,
    #[serde(default)]
    pub size: u64,
    /// "text" | "code" | "pdf" | "image" | "docx" | "audio" | "search" (a file whose passages were used, D104)
    #[serde(default)]
    pub kind: String,
    /// duration in seconds, only for "audio" (the audio itself is never stored)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secs: Option<u32>,
}

pub const MAX_ATTACH_PER_MSG: usize = 20;
pub const MAX_ATTACH_NAME: usize = 200;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Ausente nos arquivos antigos (`default`) e omitido quando vazio, para manter o formato antigo.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<AttachMeta>,
}

impl Message {
    /// Limita a quantidade e o tamanho dos metadados e normaliza o tipo.
    pub fn sanitize(&mut self) {
        self.attachments.truncate(MAX_ATTACH_PER_MSG);
        for a in &mut self.attachments {
            a.name = a.name.chars().filter(|c| !c.is_control()).take(MAX_ATTACH_NAME).collect();
            if !matches!(a.kind.as_str(), "text" | "code" | "pdf" | "image" | "docx" | "audio" | "search") {
                a.kind = "text".into();
            }
            // only audio has a duration
            if a.kind != "audio" {
                a.secs = None;
            }
        }
    }
}

#[derive(Serialize, Deserialize, Clone)]
pub struct Chat {
    pub id: String,
    pub title: String,
    pub created: u64,
    pub updated: u64,
    pub messages: Vec<Message>,
    /// The model that last answered here: a file name in the models folder or a full path ("" in older files).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    /// The person chose the title (rename or import): the automatic title that the page sends with every save no longer replaces it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub custom_title: bool,
    /// The LoRA adapter chosen for this conversation (a70): its id, "none", or "" for the ones of the settings.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub adapter: String,
}

#[derive(Serialize)]
pub struct ChatMeta {
    pub id: String,
    pub title: String,
    pub updated: u64,
}

pub fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Clone)]
pub struct HistoryStore {
    dir: PathBuf,
    cipher: ChaCha20Poly1305,
}

impl HistoryStore {
    pub fn open(dir: PathBuf, key_file: &Path) -> Result<Self, String> {
        let key = load_or_create_key(key_file)?;
        let cipher = ChaCha20Poly1305::new_from_slice(&key).map_err(|e| e.to_string())?;
        Ok(Self { dir, cipher })
    }

    /// A second store with the same key in another folder: the history that devices of the network see when the owner did not share
    /// the conversations of this computer (`lan::history_store`).
    pub(crate) fn sibling(&self, dir: PathBuf) -> Self {
        let _ = crate::fsafe::ensure_private_dir(&dir);
        Self { dir, cipher: self.cipher.clone() }
    }

    /// The cipher of the history, so that the search indexes (D104) use the same key handling.
    pub(crate) fn cipher(&self) -> ChaCha20Poly1305 {
        self.cipher.clone()
    }

    /// The folder of the conversation files (the presets and folders file of `organize.rs` lives beside them).
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    /// Is there a file for this conversation? (a valid id and a file; nothing is decrypted)
    pub fn exists(&self, id: &str) -> bool {
        self.path(id).map(|p| p.is_file()).unwrap_or(false)
    }

    pub fn new_id() -> String {
        let mut b = [0u8; 8];
        getrandom::fill(&mut b).expect("randomness");
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Só aceita ids de 16 hex (impede path traversal).
    fn path(&self, id: &str) -> Result<PathBuf, String> {
        if id.len() == 16 && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
            Ok(self.dir.join(format!("{id}.chat")))
        } else {
            Err(crate::errcode::coded("err_chat_id", &[], "invalid conversation id"))
        }
    }

    pub fn save(&self, chat: &Chat) -> Result<(), String> {
        let path = self.path(&chat.id)?;
        let plain = serde_json::to_vec(chat).map_err(|e| e.to_string())?;
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
        let ct = self
            .cipher
            .encrypt(Nonce::from_slice(&nonce), Payload { msg: &plain, aad: chat.id.as_bytes() })
            .map_err(|_| crate::errcode::coded("err_encrypt", &[], "failed to encrypt"))?;
        let mut out = Vec::with_capacity(4 + 12 + ct.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&nonce);
        out.extend_from_slice(&ct);
        // a whole-file replace: atomic, with a temp name no other instance shares
        // (0600 on Unix, and the folder repaired to 0700: names and sizes are visible to other local users otherwise)
        crate::fsafe::write_atomic_private(&path, &out).map_err(|e| e.to_string())
    }

    pub fn load(&self, id: &str) -> Result<Chat, String> {
        let data = std::fs::read(self.path(id)?).map_err(|e| e.to_string())?;
        if data.len() < 4 + 12 + 16 || &data[..4] != MAGIC {
            return Err(crate::errcode::coded("err_chat_file", &[], "invalid conversation file"));
        }
        let plain = self
            .cipher
            .decrypt(Nonce::from_slice(&data[4..16]), Payload { msg: &data[16..], aad: id.as_bytes() })
            .map_err(|_| crate::errcode::coded("err_decrypt", &[], "could not decrypt (different key or the file was changed)"))?;
        serde_json::from_slice(&plain).map_err(|e| e.to_string())
    }

    pub fn list(&self) -> Vec<ChatMeta> {
        let mut out = Vec::new();
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                if let Some(id) = name.strip_suffix(".chat") {
                    if let Ok(c) = self.load(id) {
                        out.push(ChatMeta { id: c.id, title: c.title, updated: c.updated });
                    }
                }
            }
        }
        out.sort_by(|a, b| b.updated.cmp(&a.updated));
        out
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        std::fs::remove_file(self.path(id)?).map_err(|e| e.to_string())
    }
}

/// SUP-04: reads the key file. `Ok(None)` ONLY when the file does not exist. A file that cannot be read (permissions, a folder in its place,
/// a disk error) or that has the wrong length is an error: a new key would replace the old one for good and every saved chat would be lost.
fn read_key_file(path: &Path) -> Result<Option<[u8; 32]>, String> {
    use crate::engine::child_auth::a39_plant;
    match std::fs::read(path) {
        Ok(bytes) => match <[u8; 32]>::try_from(bytes.as_slice()) {
            Ok(k) => Ok(Some(k)),
            Err(_) if a39_plant(11) => Ok(None), // planted: a key file of the wrong length is replaced
            Err(_) => Err(crate::errcode::coded("err_history_key_invalid", &[&path.display().to_string()], format!("The history key file {} has the wrong size, so it was not replaced: the saved conversations could not be read with a new key. Restore the file from a copy, or move it away to start a new history.", path.display()))),
        },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(_) if a39_plant(10) => Ok(None), // planted: any read error counts as "no key yet"
        Err(e) => Err(crate::errcode::coded("err_history_key_unreadable", &[&path.display().to_string(), &e.to_string()], format!("The history key file {} could not be read ({e}), so it was not replaced: the saved conversations could not be read with a new key. Fix the file or its permissions and start again.", path.display()))),
    }
}

fn load_or_create_key(path: &Path) -> Result<[u8; 32], String> {
    if let Some(k) = read_key_file(path)? {
        return Ok(k);
    }
    // Two instances starting for the first time must not each create a different key (the second would make the first one's
    // chats unreadable): create it under the lock and look again once it is held.
    let _g = crate::fsafe::lock(path)?;
    if let Some(k) = read_key_file(path)? {
        return Ok(k);
    }
    let mut key = [0u8; 32];
    getrandom::fill(&mut key).map_err(|e| e.to_string())?;
    crate::config::write_private(path, &key).map_err(|e| format!("could not write the key: {e}"))?;
    Ok(key)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_store(tag: &str) -> (HistoryStore, PathBuf) {
        let dir = std::env::temp_dir().join(format!("buriti-hist-test-{tag}-{}", HistoryStore::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        let store = HistoryStore::open(dir.clone(), &dir.join("key.bin")).unwrap();
        (store, dir)
    }

    #[test]
    fn arquivo_antigo_sem_anexos_ainda_carrega() {
        let old = r#"{"id":"0123456789abcdef","title":"t","created":1,"updated":2,"messages":[{"role":"user","content":"oi"}]}"#;
        let c: Chat = serde_json::from_str(old).unwrap();
        assert!(c.messages[0].attachments.is_empty());
        // sem anexos o JSON gravado continua idêntico ao formato antigo
        let out = serde_json::to_string(&c.messages[0]).unwrap();
        assert_eq!(out, r#"{"role":"user","content":"oi"}"#);
    }

    /// Unix only: a saved chat is 0600 and its history folder 0700, also when both were looser before (an older version made them).
    #[cfg(unix)]
    #[test]
    fn a37_saved_chat_is_0600_and_the_history_folder_0700() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let (store, dir) = temp_store("a37mode");
        std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
        let chat = Chat { id: HistoryStore::new_id(), title: "x".into(), created: 1, updated: 1, messages: vec![], model: "some.gguf".into(), custom_title: false, adapter: String::new() };
        let file = dir.join(format!("{}.chat", chat.id));
        std::fs::write(&file, b"older").unwrap();
        std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o644)).unwrap();
        store.save(&chat).unwrap();
        assert_eq!(mode(&file), 0o600, "the chat file");
        assert_eq!(mode(&dir), 0o700, "the history folder");
        assert_eq!(store.load(&chat.id).unwrap().id, chat.id);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn anexos_ida_e_volta_sem_conteudo() {
        let raw = r#"{"role":"user","content":"veja","attachments":[{"name":"a.rs","size":12,"kind":"code","text":"SEGREDO-NO-ARQUIVO"}]}"#;
        let m: Message = serde_json::from_str(raw).unwrap();
        let out = serde_json::to_string(&m).unwrap();
        assert!(!out.contains("SEGREDO"), "conteúdo vazou: {out}");
        assert!(out.contains("a.rs") && out.contains("\"size\":12"));
        // pelo cofre criptografado também
        let (store, dir) = temp_store("anexo");
        let chat = Chat { id: HistoryStore::new_id(), title: "x".into(), created: 1, updated: 1, messages: vec![m], model: "some.gguf".into(), custom_title: false, adapter: String::new() };
        store.save(&chat).unwrap();
        let back = store.load(&chat.id).unwrap();
        assert_eq!(back.messages[0].attachments, vec![AttachMeta { name: "a.rs".into(), size: 12, kind: "code".into(), secs: None }]);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn audio_keeps_only_name_size_type_and_duration() {
        let raw = r#"{"role":"user","content":"x","audios":["UklGRg=="],"attachments":[{"name":"a.ogg","size":7,"kind":"audio","secs":12,"wav":"UklGRg=="},{"name":"d.docx","size":3,"kind":"docx","text":"SECRET"}]}"#;
        let mut m: Message = serde_json::from_str(raw).unwrap();
        m.sanitize();
        assert_eq!(
            serde_json::to_string(&m).unwrap(),
            r#"{"role":"user","content":"x","attachments":[{"name":"a.ogg","size":7,"kind":"audio","secs":12},{"name":"d.docx","size":3,"kind":"docx"}]}"#
        );
    }

    #[test]
    fn sanitize_limita_e_normaliza() {
        let many = (0..30).map(|i| AttachMeta { name: format!("f{i}\n"), size: 1, kind: "exe".into(), secs: Some(9) }).collect();
        let mut m = Message { role: "user".into(), content: String::new(), attachments: many };
        m.attachments[0].name = "x".repeat(500);
        m.sanitize();
        assert_eq!(m.attachments.len(), MAX_ATTACH_PER_MSG);
        assert_eq!(m.attachments[0].name.chars().count(), MAX_ATTACH_NAME);
        assert_eq!(m.attachments[1].name, "f1"); // caractere de controle removido
        assert!(m.attachments.iter().all(|a| a.kind == "text" && a.secs.is_none()));
        let mut ok = Message { role: "user".into(), content: String::new(), attachments: vec![AttachMeta { name: "a.pdf".into(), size: 1, kind: "pdf".into(), secs: None }] };
        ok.sanitize();
        assert_eq!(ok.attachments[0].kind, "pdf");
    }

    fn a39_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("buriti-hist-key-{tag}-{}", HistoryStore::new_id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// SUP-04 (plant `BURITI_PLANT_A39_ENG=10`): a key file that cannot be READ is an error; it is not replaced by a new key. A FOLDER named
    /// `key.bin` fails to read on every system.
    #[test]
    fn a39_a_key_file_that_cannot_be_read_is_not_replaced() {
        let dir = a39_dir("unreadable");
        let key = dir.join("key.bin");
        std::fs::create_dir(&key).unwrap();
        let e = match HistoryStore::open(dir.join("chats"), &key) {
            Ok(_) => panic!("a new key was made over an unreadable one"),
            Err(e) => e,
        };
        assert!(e.contains("err_history_key_unreadable"), "{e}");
        assert!(key.is_dir(), "the old file (here a folder) is still what it was");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// SUP-04 (plant 11): a key file of the wrong length is an error and stays as it is.
    #[test]
    fn a39_a_key_file_of_the_wrong_length_is_kept() {
        let dir = a39_dir("length");
        let key = dir.join("key.bin");
        std::fs::write(&key, b"ten bytes!").unwrap();
        let e = match HistoryStore::open(dir.join("chats"), &key) {
            Ok(_) => panic!("a new key was made over a key file of the wrong length"),
            Err(e) => e,
        };
        assert!(e.contains("err_history_key_invalid"), "{e}");
        assert_eq!(std::fs::read(&key).unwrap(), b"ten bytes!", "the file was not touched");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Only a file that is really not there makes a key, and the next start reads the same one.
    #[test]
    fn a39_only_a_missing_key_file_creates_a_key_and_it_is_kept() {
        let dir = a39_dir("missing");
        let key = dir.join("key.bin");
        let a = load_or_create_key(&key).unwrap();
        assert_eq!(std::fs::read(&key).unwrap().len(), 32);
        assert_eq!(load_or_create_key(&key).unwrap(), a, "the same key the second time");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
