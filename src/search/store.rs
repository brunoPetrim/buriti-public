//! The index (D104): how it is built and updated, kept encrypted on disk, and searched.
//!
//! One file per index, `search/<id>.idx`, encrypted with the same key as the history (ChaCha20-Poly1305):
//! `"BRS1" + u32 meta length + nonce + sealed meta + nonce + sealed body`. The two parts are sealed apart so that listing
//! does not decrypt the passages; each carries its role and the id as associated data, so parts cannot be swapped between
//! files or with a conversation.

use std::{
    collections::HashMap,
    io::Read,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
};

use chacha20poly1305::{
    aead::{Aead, Payload},
    ChaCha20Poly1305, Nonce,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    text,
    walk::{self, Found, Kind, Walk},
};
use crate::{errcode::coded, history::now};

const MAGIC: &[u8; 4] = b"BRS1";
/// Passages in one index (about 5 million tokens).
pub const MAX_PASSAGES: usize = 20_000;
/// Indexes kept at the same time.
pub const MAX_INDEXES: usize = 50;
/// A file above this is not an index of ours.
const MAX_FILE: u64 = 300 * 1024 * 1024;
/// Files that could not be read, listed on screen.
const MAX_PROBLEMS: usize = 20;
/// Passages per call of the embedding model (progress and cancel are checked between calls).
const BATCH: usize = 4;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Meta {
    pub id: String,
    /// the path as the user chose it
    pub path: String,
    pub is_dir: bool,
    pub created: u64,
    pub updated: u64,
    /// file name of the embedding model of the vectors; `None` = keyword search only
    pub model: Option<String>,
    pub model_size: u64,
    pub dim: usize,
    /// the user asked for keyword search
    pub words_only: bool,
    /// pictures and scanned pages are read by a vision model (ROADMAP 26)
    #[serde(default)]
    pub images: bool,
    pub files: usize,
    pub passages: usize,
    /// passages without a vector (indexed while the model could not be loaded)
    pub without_vector: usize,
    /// bytes of the source files
    pub source_bytes: u64,
    /// files that could not be read: how many, and the first ones with the reason
    pub failed: usize,
    pub problems: Vec<(String, String)>,
    /// found but not indexed: other types, above the size limit, links, folders below the depth limit
    pub unsupported: usize,
    pub too_big: usize,
    pub links: usize,
    pub too_deep: usize,
    /// the indexing was cancelled: only what was done until then is here
    #[serde(default)]
    pub partial: bool,
    /// keep the index up to date by itself (D148); old files have no such field and read as `false`
    #[serde(default)]
    pub watch: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct FileRec {
    pub rel: String,
    pub size: u64,
    pub mtime: u64,
    /// SHA-256 of the bytes ("" = not read)
    pub hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// the vision model that read the text of this picture or scanned PDF
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub read_by: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Passage {
    pub file: u32,
    pub text: String,
    /// factor of the quantized vector; 0 = no vector
    pub scale: f32,
}

#[derive(Serialize, Deserialize, Default)]
struct BodyJson {
    files: Vec<FileRec>,
    passages: Vec<Passage>,
}

#[derive(Clone, Debug)]
pub struct Index {
    pub meta: Meta,
    pub files: Vec<FileRec>,
    pub passages: Vec<Passage>,
    /// `passages.len() * meta.dim` values (empty when there is no model)
    pub vectors: Vec<i8>,
}

// ------------------------------------------------------------------ vectors

/// A normalized vector in 8 bits per value (a quarter of f32; the ranking barely changes).
pub fn quantize(v: &[f32], out: &mut [i8]) -> f32 {
    let max = v.iter().fold(0f32, |m, x| m.max(x.abs()));
    if !max.is_finite() || max == 0.0 {
        out.fill(0);
        return 0.0;
    }
    let scale = max / 127.0;
    for (o, x) in out.iter_mut().zip(v) {
        *o = (x / scale).round().clamp(-127.0, 127.0) as i8;
    }
    scale
}

fn dot(q: &[f32], d: &[i8], scale: f32) -> f32 {
    q.iter().zip(d).map(|(a, b)| a * *b as f32).sum::<f32>() * scale
}

// ------------------------------------------------------------------ building

/// What turns text into vectors. The real one is the embedding model; tests use a fake.
pub trait VecModel {
    fn name(&self) -> &str;
    fn size(&self) -> u64;
    /// one normalized vector per text
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String>;
    /// The text embedded for a passage of the file `rel`; a model that wants its own form (EmbeddingGemma, D142) overrides it.
    fn document_input(&self, rel: &str, passage: &str) -> String {
        embed_input(rel, passage)
    }
}

#[derive(Default)]
pub struct Progress {
    pub cancel: AtomicBool,
    /// the index is being deleted: a cancelled job must not save what it has
    pub discard: AtomicBool,
    /// 0 reading files, 1 computing vectors, 2 saving
    pub phase: AtomicUsize,
    pub done: AtomicUsize,
    pub total: AtomicUsize,
}

impl Progress {
    fn start(&self, phase: usize, total: usize) {
        self.phase.store(phase, SeqCst);
        self.done.store(0, SeqCst);
        self.total.store(total, SeqCst);
    }
}

pub struct BuildInput<'a> {
    pub id: String,
    /// the path as the user wrote it
    pub path: String,
    pub walk: Walk,
    pub old: Option<&'a Index>,
    pub words_only: bool,
    /// compare the content (hash) of every file, not only size and modification time
    pub verify: bool,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn embed_input(rel: &str, text: &str) -> String {
    // the file name often says what the passage is about
    format!("{rel}\n{text}")
}

pub fn build(
    input: BuildInput<'_>,
    mut model: Option<&mut dyn VecModel>,
    doc: &dyn Fn(&[u8], Kind) -> Result<String, String>,
    progress: &Progress,
) -> Result<Index, String> {
    let BuildInput { id, path, walk, old, words_only, verify } = input;
    if words_only {
        model = None;
    }
    let old_files: HashMap<&str, (usize, &FileRec)> = old.map(|o| o.files.iter().enumerate().map(|(i, f)| (f.rel.as_str(), (i, f))).collect()).unwrap_or_default();
    let mut old_passages: Vec<Vec<usize>> = vec![Vec::new(); old.map_or(0, |o| o.files.len())];
    if let Some(o) = old {
        for (i, p) in o.passages.iter().enumerate() {
            if let Some(v) = old_passages.get_mut(p.file as usize) {
                v.push(i);
            }
        }
    }

    progress.start(0, walk.files.len());
    let mut files: Vec<FileRec> = Vec::with_capacity(walk.files.len());
    // (file, text, index of the old passage that is identical)
    let mut passages: Vec<(u32, String, Option<usize>)> = Vec::new();
    // where the reading stopped, if the user cancelled
    let mut stopped_at = None;
    for (at, f) in walk.files.iter().enumerate() {
        if progress.cancel.load(SeqCst) {
            stopped_at = Some(at);
            break;
        }
        let previous = old_files.get(f.rel.as_str()).copied();
        let (rec, reused) = read_one(&walk, f, previous, verify, doc);
        let n = files.len() as u32;
        match reused {
            Read1::Same => {
                let (i, _) = previous.expect("only an old file can be the same");
                let o = old.expect("old index");
                passages.extend(old_passages[i].iter().map(|&p| (n, o.passages[p].text.clone(), Some(p))));
            }
            Read1::New(t) => passages.extend(text::split(&t).into_iter().map(|t| (n, t, None))),
            Read1::Failed => {}
        }
        files.push(rec);
        if passages.len() > MAX_PASSAGES {
            return Err(coded(
                "err_search_passages",
                &[&MAX_PASSAGES.to_string()],
                format!("The documents hold too much text (limit of {MAX_PASSAGES} passages). Choose a smaller folder."),
            ));
        }
        progress.done.fetch_add(1, SeqCst);
    }
    // files not reached yet keep what the old index had; their old size and date still say they changed
    if let (Some(at), Some(o)) = (stopped_at, old) {
        for f in &walk.files[at..] {
            if let Some(&(i, rec)) = old_files.get(f.rel.as_str()) {
                let n = files.len() as u32;
                passages.extend(old_passages[i].iter().map(|&p| (n, o.passages[p].text.clone(), Some(p))));
                files.push(rec.clone());
            }
        }
    }
    let mut partial = stopped_at.is_some();
    if passages.is_empty() && partial {
        return Err(coded("err_cancelled", &[], "cancelled"));
    }
    if passages.is_empty() {
        return Err(match files.iter().find_map(|f| f.error.clone()) {
            Some(e) if files.len() == 1 => e,
            _ => coded("err_search_empty", &[], "No readable text was found there."),
        });
    }

    // vectors: reuse those of unchanged passages made by the same model, compute the rest
    let old_model = old.and_then(|o| o.meta.model.as_deref().map(|m| (m, o.meta.model_size, o.meta.dim)));
    // with a model: that model's vectors; without one: keep whatever the old index had
    let keep_old = match (&model, old_model) {
        _ if words_only => None,
        (Some(m), Some((name, size, dim))) if m.name() == name && m.size() == size => Some(dim),
        (None, Some((_, _, dim))) => Some(dim),
        _ => None,
    };
    let mut scales = vec![0f32; passages.len()];
    let mut dim = keep_old.unwrap_or(0);
    let mut vectors = vec![0i8; passages.len() * dim];
    if let (Some(d), Some(o)) = (keep_old, old) {
        for (i, (_, _, from)) in passages.iter().enumerate() {
            if let Some(p) = *from {
                if o.passages[p].scale != 0.0 {
                    vectors[i * d..(i + 1) * d].copy_from_slice(&o.vectors[p * d..(p + 1) * d]);
                    scales[i] = o.passages[p].scale;
                }
            }
        }
    }
    if let Some(m) = model.as_deref_mut() {
        let todo: Vec<usize> = (0..passages.len()).filter(|&i| scales[i] == 0.0).collect();
        progress.start(1, todo.len());
        for chunk in todo.chunks(BATCH) {
            if progress.cancel.load(SeqCst) {
                partial = true;
                break;
            }
            let texts = chunk.iter().map(|&i| m.document_input(&files[passages[i].0 as usize].rel, &passages[i].1)).collect();
            let out = m.embed(texts)?;
            if out.len() != chunk.len() || out.iter().any(|v| v.is_empty() || (dim != 0 && v.len() != dim)) {
                return Err(coded("err_search_embed", &["wrong number or size of vectors"], "The embedding model failed: wrong number or size of vectors"));
            }
            if dim == 0 {
                dim = out[0].len();
                vectors = vec![0i8; passages.len() * dim];
            }
            for (&i, v) in chunk.iter().zip(&out) {
                scales[i] = quantize(v, &mut vectors[i * dim..(i + 1) * dim]);
            }
            progress.done.fetch_add(chunk.len(), SeqCst);
        }
    }
    // cancelled before the first vector: an index by words, which the next update completes
    if partial && dim == 0 {
        model = None;
    }
    progress.start(2, 0);

    let (model_name, model_size) = match (&model, keep_old, old_model) {
        (Some(m), _, _) => (Some(m.name().to_string()), m.size()),
        (None, Some(_), Some((name, size, _))) => (Some(name.to_string()), size),
        _ => (None, 0),
    };
    let failed: Vec<(String, String)> = files.iter().filter_map(|f| f.error.as_ref().map(|e| (f.rel.clone(), e.clone()))).collect();
    let without_vector = if model_name.is_some() { scales.iter().filter(|s| **s == 0.0).count() } else { 0 };
    let meta = Meta {
        id,
        path,
        is_dir: walk.is_dir,
        created: old.map_or_else(now, |o| o.meta.created),
        updated: now(),
        model: model_name,
        model_size,
        dim,
        words_only,
        images: walk.images,
        files: files.len() - failed.len(),
        passages: passages.len(),
        without_vector,
        source_bytes: walk.bytes(),
        failed: failed.len(),
        problems: failed.into_iter().take(MAX_PROBLEMS).collect(),
        unsupported: walk.unsupported,
        too_big: walk.too_big.len(),
        links: walk.links,
        too_deep: walk.too_deep,
        partial,
        watch: old.is_some_and(|o| o.meta.watch),
    };
    let passages = passages.into_iter().zip(scales).map(|((file, text, _), scale)| Passage { file, text, scale }).collect();
    Ok(Index { meta, files, passages, vectors })
}

enum Read1 {
    /// unchanged: keep the old passages
    Same,
    New(String),
    Failed,
}

fn read_one(
    walk: &Walk,
    f: &Found,
    previous: Option<(usize, &FileRec)>,
    verify: bool,
    doc: &dyn Fn(&[u8], Kind) -> Result<String, String>,
) -> (FileRec, Read1) {
    let rec = |hash: String, error: Option<String>| FileRec { rel: f.rel.clone(), size: f.size, mtime: f.mtime, hash, error, read_by: None };
    let kept = |hash: String, p: &FileRec| FileRec { read_by: p.read_by.clone(), ..rec(hash, p.error.clone()) };
    let unchanged = |p: &FileRec| p.size == f.size && p.mtime == f.mtime && f.mtime != 0;
    if let Some((_, p)) = previous {
        // with images on, a file that could not be read before (a scan, a model without vision) is tried again
        if !verify && unchanged(p) && !(walk.images && p.error.is_some()) {
            return (kept(p.hash.clone(), p), if p.error.is_some() { Read1::Failed } else { Read1::Same });
        }
    }
    let bytes = match walk::read_inside(&walk.root, f) {
        Ok(b) => b,
        Err(e) => return (rec(String::new(), Some(e)), Read1::Failed),
    };
    let hash = hex(&Sha256::digest(&bytes));
    if let Some((_, p)) = previous {
        if p.hash == hash && p.error.is_none() {
            return (kept(hash, p), Read1::Same);
        }
    }
    let mut read_by = None;
    let read = walk::extract_with(&bytes, f.kind, doc).map(|t| {
        if !matches!(f.kind, Kind::Pdf | Kind::Image) {
            return t;
        }
        let (model, text) = super::ocr::take_mark(t);
        read_by = model;
        text
    });
    match read {
        Ok(t) if t.trim().is_empty() => {
            let e = coded("err_search_notext", &[], "No text in this file (scanned pages and images are not read).");
            (rec(hash, Some(e)), Read1::Failed)
        }
        Ok(t) => (FileRec { read_by, ..rec(hash, None) }, Read1::New(t)),
        Err(e) => (rec(hash, Some(e)), Read1::Failed),
    }
}

// ------------------------------------------------------------------ changes on disk

#[derive(Debug, Default, Serialize, PartialEq)]
pub struct Stale {
    pub changed: usize,
    pub added: usize,
    pub removed: usize,
}

impl Stale {
    pub fn any(&self) -> bool {
        self.changed + self.added + self.removed > 0
    }
}

/// Compares names, sizes and modification times only (no content is read).
pub fn stale(index: &Index, walk: &Walk) -> Stale {
    let old: HashMap<&str, &FileRec> = index.files.iter().map(|f| (f.rel.as_str(), f)).collect();
    let mut s = Stale::default();
    let mut found = 0;
    for f in &walk.files {
        match old.get(f.rel.as_str()) {
            Some(o) => {
                found += 1;
                if o.size != f.size || o.mtime != f.mtime {
                    s.changed += 1;
                }
            }
            None => s.added += 1,
        }
    }
    s.removed = old.len() - found;
    s
}

// ------------------------------------------------------------------ searching

/// Words for keyword search: lowercase runs of letters and digits; scripts written without spaces as pairs of characters.
pub fn words(s: &str) -> Vec<String> {
    fn unspaced(c: char) -> bool {
        matches!(c as u32, 0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF | 0x3040..=0x30FF | 0x3400..=0x9FFF | 0xF900..=0xFAFF)
    }
    // vowel signs and other marks of Indic, Thai, Arabic... scripts are not "alphanumeric" but belong to the word
    fn mark(c: char) -> bool {
        matches!(c as u32, 0x0300..=0x036F | 0x0591..=0x05C7 | 0x0610..=0x061A | 0x064B..=0x065F | 0x0900..=0x0DFF | 0x0E31 | 0x0E34..=0x0E4E | 0x102B..=0x103E | 0x17B4..=0x17D3)
            && !matches!(c as u32, 0x0964 | 0x0965)
    }
    let mut out = Vec::new();
    let mut word = String::new();
    let mut run: Vec<char> = Vec::new();
    let flush_run = |run: &mut Vec<char>, out: &mut Vec<String>| {
        if run.len() == 1 {
            out.push(run[0].to_string());
        } else {
            out.extend(run.windows(2).map(|w| w.iter().collect::<String>()));
        }
        run.clear();
    };
    for c in s.chars().flat_map(char::to_lowercase) {
        if unspaced(c) {
            if !word.is_empty() {
                out.push(std::mem::take(&mut word));
            }
            run.push(c);
            continue;
        }
        if !run.is_empty() {
            flush_run(&mut run, &mut out);
        }
        if c.is_alphanumeric() || (mark(c) && !word.is_empty()) {
            word.push(c);
        } else if !word.is_empty() {
            out.push(std::mem::take(&mut word));
        }
    }
    if !word.is_empty() {
        out.push(word);
    }
    if !run.is_empty() {
        flush_run(&mut run, &mut out);
    }
    out
}

/// BM25 score of every passage for the question (0 = no word in common).
pub fn keyword_scores(index: &Index, question: &str) -> Vec<f32> {
    let mut q = words(question);
    q.sort();
    q.dedup();
    let n = index.passages.len();
    let mut tf = vec![vec![0u32; q.len()]; n];
    let mut len = vec![0usize; n];
    let mut df = vec![0usize; q.len()];
    for (i, p) in index.passages.iter().enumerate() {
        let rel = index.files.get(p.file as usize).map_or("", |f| f.rel.as_str());
        for w in words(rel).into_iter().chain(words(&p.text)) {
            len[i] += 1;
            if let Ok(j) = q.binary_search(&w) {
                if tf[i][j] == 0 {
                    df[j] += 1;
                }
                tf[i][j] += 1;
            }
        }
    }
    let avg = (len.iter().sum::<usize>() as f32 / n.max(1) as f32).max(1.0);
    let (k1, b) = (1.2f32, 0.75f32);
    (0..n)
        .map(|i| {
            (0..q.len())
                .filter(|&j| tf[i][j] > 0)
                .map(|j| {
                    let idf = (1.0 + (n as f32 - df[j] as f32 + 0.5) / (df[j] as f32 + 0.5)).ln();
                    let f = tf[i][j] as f32;
                    idf * f * (k1 + 1.0) / (f + k1 * (1.0 - b + b * len[i] as f32 / avg))
                })
                .sum()
        })
        .collect()
}

fn order(scores: &[f32], keep: impl Fn(usize) -> bool) -> Vec<usize> {
    let mut ids: Vec<usize> = (0..scores.len()).filter(|&i| keep(i)).collect();
    ids.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    ids
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    Meaning,
    Words,
    Both,
}

/// Passages from the most to the least relevant. With a question vector, meaning and keywords are combined by
/// reciprocal rank; without one, only passages that share a word with the question are returned.
pub fn rank(index: &Index, question: &str, vector: Option<&[f32]>, how: How) -> Vec<usize> {
    let keyword = keyword_scores(index, question);
    let by_words = order(&keyword, |i| keyword[i] > 0.0);
    let vector = vector.filter(|v| index.meta.dim > 0 && v.len() == index.meta.dim);
    let Some(v) = vector else { return by_words };
    if how == How::Words {
        return by_words;
    }
    let d = index.meta.dim;
    let meaning: Vec<f32> = index
        .passages
        .iter()
        .enumerate()
        .map(|(i, p)| if p.scale == 0.0 { f32::MIN } else { dot(v, &index.vectors[i * d..(i + 1) * d], p.scale) })
        .collect();
    let by_meaning = order(&meaning, |i| index.passages[i].scale != 0.0);
    if how == How::Meaning {
        return by_meaning;
    }
    let mut fused = vec![0f32; index.passages.len()];
    for (r, &i) in by_meaning.iter().enumerate() {
        fused[i] += 1.0 / (60.0 + r as f32);
    }
    // keywords count for half: they add names and codes without outranking meaning (a choice; other weights not measured)
    for (r, &i) in by_words.iter().enumerate() {
        fused[i] += 0.5 / (60.0 + r as f32);
    }
    order(&fused, |i| fused[i] > 0.0)
}

/// Cosine of every passage with the question vector (`NEG_INFINITY` for a passage without a vector); `None` when the vector
/// does not belong to this index.
pub fn meaning_scores(index: &Index, v: &[f32]) -> Option<Vec<f32>> {
    let d = index.meta.dim;
    if d == 0 || v.len() != d {
        return None;
    }
    Some(index.passages.iter().enumerate().map(|(i, p)| if p.scale == 0.0 { f32::NEG_INFINITY } else { dot(v, &index.vectors[i * d..(i + 1) * d], p.scale) }).collect())
}

/// The passages with their file, part number and count.
pub fn hit(index: &Index, i: usize) -> text::Hit {
    let p = &index.passages[i];
    let of = index.passages.iter().filter(|x| x.file == p.file).count();
    let part = index.passages[..i].iter().filter(|x| x.file == p.file).count() + 1;
    let file = index.files.get(p.file as usize).map_or_else(String::new, |f| f.rel.clone());
    text::Hit { file, part, of, text: p.text.clone() }
}

// ------------------------------------------------------------------ disk

pub struct Store {
    dir: PathBuf,
    cipher: ChaCha20Poly1305,
}

fn damaged() -> String {
    coded("err_search_damaged", &[], "The index cannot be read (different key or changed file). Delete it and index again.")
}

fn missing() -> String {
    coded("err_search_missing", &[], "That index does not exist any more.")
}

impl Store {
    pub fn new(dir: PathBuf, cipher: ChaCha20Poly1305) -> Self {
        Store { dir, cipher }
    }

    /// Only 16 hex digits (no path traversal).
    pub fn path(&self, id: &str) -> Result<PathBuf, String> {
        if id.len() == 16 && id.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)) {
            Ok(self.dir.join(format!("{id}.idx")))
        } else {
            Err(missing())
        }
    }

    pub(super) fn seal(&self, aad: &str, plain: &[u8]) -> Result<Vec<u8>, String> {
        let mut nonce = [0u8; 12];
        getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
        let ct = self
            .cipher
            .encrypt(Nonce::from_slice(&nonce), Payload { msg: plain, aad: aad.as_bytes() })
            .map_err(|_| coded("err_encrypt", &[], "failed to encrypt"))?;
        Ok([&nonce[..], &ct].concat())
    }

    fn unseal(&self, aad: &str, data: &[u8]) -> Result<Vec<u8>, String> {
        if data.len() < 12 + 16 {
            return Err(damaged());
        }
        self.cipher.decrypt(Nonce::from_slice(&data[..12]), Payload { msg: &data[12..], aad: aad.as_bytes() }).map_err(|_| damaged())
    }

    pub fn save(&self, ix: &Index) -> Result<(), String> {
        let id = &ix.meta.id;
        let path = self.path(id)?;
        std::fs::create_dir_all(&self.dir).map_err(|e| e.to_string())?;
        let meta = serde_json::to_vec(&ix.meta).map_err(|e| e.to_string())?;
        let json = serde_json::to_vec(&BodyJson { files: ix.files.clone(), passages: ix.passages.clone() }).map_err(|e| e.to_string())?;
        let mut body = Vec::with_capacity(4 + json.len() + ix.vectors.len());
        body.extend_from_slice(&(json.len() as u32).to_le_bytes());
        body.extend_from_slice(&json);
        body.extend(ix.vectors.iter().map(|v| *v as u8));
        let meta = self.seal(&format!("search-meta:{id}"), &meta)?;
        let body = self.seal(&format!("search-body:{id}"), &body)?;
        let mut out = Vec::with_capacity(8 + meta.len() + body.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&meta);
        out.extend_from_slice(&body);
        crate::fsafe::write_atomic(&path, &out).map_err(|e| e.to_string())
    }

    /// Turns "keep updated" on or off by sealing the meta part again; the body (passages, vectors) is copied as it is.
    pub fn set_watch(&self, id: &str, on: bool) -> Result<(), String> {
        let path = self.path(id)?;
        // read-modify-write of one index file: one instance at a time (the lock file is `<id>.idx.lock`, not an index)
        if !path.is_file() {
            return Err(missing());
        }
        let _lock = crate::fsafe::lock(&path)?;
        let mut f = std::fs::File::open(&path).map_err(|_| missing())?;
        let (mut meta, _) = self.read_meta(&mut f, id)?;
        if meta.watch == on {
            return Ok(());
        }
        meta.watch = on;
        let mut rest = Vec::new();
        f.read_to_end(&mut rest).map_err(|_| damaged())?;
        drop(f);
        let sealed = self.seal(&format!("search-meta:{id}"), &serde_json::to_vec(&meta).map_err(|e| e.to_string())?)?;
        let mut out = Vec::with_capacity(8 + sealed.len() + rest.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(sealed.len() as u32).to_le_bytes());
        out.extend_from_slice(&sealed);
        out.extend_from_slice(&rest);
        crate::fsafe::write_atomic(&path, &out).map_err(|e| e.to_string())
    }

    /// The sealed meta part, reading only the start of the file.
    fn read_meta(&self, file: &mut std::fs::File, id: &str) -> Result<(Meta, usize), String> {
        let mut head = [0u8; 8];
        file.read_exact(&mut head).map_err(|_| damaged())?;
        let n = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
        if &head[..4] != MAGIC || n > 1 << 20 {
            return Err(damaged());
        }
        let mut sealed = vec![0u8; n];
        file.read_exact(&mut sealed).map_err(|_| damaged())?;
        let plain = self.unseal(&format!("search-meta:{id}"), &sealed)?;
        let meta: Meta = serde_json::from_slice(&plain).map_err(|_| damaged())?;
        if meta.id != id {
            return Err(damaged());
        }
        Ok((meta, n))
    }

    pub fn meta(&self, id: &str) -> Result<Meta, String> {
        let mut f = std::fs::File::open(self.path(id)?).map_err(|_| missing())?;
        Ok(self.read_meta(&mut f, id)?.0)
    }

    pub fn load(&self, id: &str) -> Result<Index, String> {
        let mut f = std::fs::File::open(self.path(id)?).map_err(|_| missing())?;
        if f.metadata().map(|m| m.len()).unwrap_or(u64::MAX) > MAX_FILE {
            return Err(damaged());
        }
        let (meta, _) = self.read_meta(&mut f, id)?;
        let mut sealed = Vec::new();
        f.read_to_end(&mut sealed).map_err(|_| damaged())?;
        let body = self.unseal(&format!("search-body:{id}"), &sealed)?;
        let n = body.get(..4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).ok_or_else(damaged)?;
        let json = body.get(4..4 + n).ok_or_else(damaged)?;
        let j: BodyJson = serde_json::from_slice(json).map_err(|_| damaged())?;
        let vectors: Vec<i8> = body[4 + n..].iter().map(|b| *b as i8).collect();
        let want = if meta.model.is_some() { j.passages.len().saturating_mul(meta.dim) } else { 0 };
        if vectors.len() != want || j.passages.iter().any(|p| p.file as usize >= j.files.len()) {
            return Err(damaged());
        }
        Ok(Index { meta, files: j.files, passages: j.passages, vectors })
    }

    /// (readable indexes, newest first; ids of files that cannot be read)
    pub fn list(&self) -> (Vec<Meta>, Vec<String>) {
        let (mut ok, mut bad) = (Vec::new(), Vec::new());
        if let Ok(rd) = std::fs::read_dir(&self.dir) {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().to_string();
                let Some(id) = name.strip_suffix(".idx").filter(|id| self.path(id).is_ok()) else { continue };
                match self.meta(id) {
                    Ok(m) => ok.push(m),
                    Err(_) => bad.push(id.to_string()),
                }
            }
        }
        ok.sort_by(|a, b| b.updated.cmp(&a.updated).then(a.path.cmp(&b.path)));
        bad.sort();
        (ok, bad)
    }

    pub fn delete(&self, id: &str) -> Result<(), String> {
        let path = self.path(id)?;
        let _ = std::fs::remove_file(path.with_extension("tmp"));
        std::fs::remove_file(path).map_err(|_| missing())
    }
}

/// Is `path` the same place as the one of an index? (case-insensitive on Windows)
pub fn same_path(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        let p = Path::new(s.trim().trim_matches('"'));
        let p = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
        let s = p.to_string_lossy().to_string();
        if cfg!(windows) {
            s.to_lowercase()
        } else {
            s
        }
    };
    norm(a) == norm(b)
}
