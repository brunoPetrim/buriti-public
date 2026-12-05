//! "Keep updated" (D148): the scan against a temp folder, a fake embedding model that counts its calls, a fixed clock and no
//! waiting. The loop that calls it and the screen are in `mod.rs` and `web/search.js`.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicUsize, Ordering::SeqCst},
        mpsc, Arc,
    },
    time::{Duration, SystemTime},
};

use chacha20poly1305::{aead::KeyInit, ChaCha20Poly1305};

use super::{
    store::{self, Index, Progress, Stale, Store, VecModel},
    walk::{self, Kind, Limits},
    watch::{self, Env, Outcome, Peek, Watcher},
};
use crate::errcode::code_of;

const ID: &str = "0123456789abcdef";

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("buriti-watch-{tag}-{}", crate::history::HistoryStore::new_id()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d.canonicalize().unwrap())
    }
    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, content).unwrap();
        p
    }
    fn s(&self) -> String {
        self.0.to_string_lossy().trim_start_matches(r"\\?\").to_string()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Counts what it embeds; the vector only has to be stable and non-zero.
struct Fake {
    name: &'static str,
    embedded: Vec<String>,
}

impl Fake {
    fn new(name: &'static str) -> Fake {
        Fake { name, embedded: Vec::new() }
    }
}

impl VecModel for Fake {
    fn name(&self) -> &str {
        self.name
    }
    fn size(&self) -> u64 {
        7
    }
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        let out = texts.iter().map(|t| vec![1.0, (t.len() % 7) as f32 + 1.0, 0.5]).collect();
        self.embedded.extend(texts);
        Ok(out)
    }
}

fn no_doc(_: &[u8], _: Kind) -> Result<String, String> {
    Err("no document reader here".into())
}

fn store_in(dir: &Path) -> Store {
    Store::new(dir.to_path_buf(), ChaCha20Poly1305::new_from_slice(&[9u8; 32]).unwrap())
}

fn never_busy() -> bool {
    false
}

fn mkenv<'a>(store: &'a Store, busy: &'a dyn Fn() -> bool, now: u64) -> Env<'a> {
    Env { store, exclude: &[], doc: &no_doc, busy, pause: Duration::ZERO, tick: Duration::from_millis(1), now }
}

/// Builds the first index of the folder, saves it and (optionally) marks it as watched.
fn first_index(d: &Dir, store: &Store, model: Option<&mut Fake>, watched: bool) -> Index {
    let walked = walk::walk(&d.s(), &[], Limits::default()).unwrap();
    let input = store::BuildInput { id: ID.into(), path: d.s(), walk: walked, old: None, words_only: false, verify: false };
    let mut ix = store::build(input, model.map(|m| m as &mut dyn VecModel), &no_doc, &Progress::default()).unwrap();
    ix.meta.watch = watched;
    store.save(&ix).unwrap();
    ix
}

fn corpus() -> Dir {
    let d = Dir::new("corpus");
    d.write("a.txt", "The river Tapajos has clear water.\n");
    d.write("sub/b.md", "# Bread\n\nMix flour and water and heat the oven.\n");
    d.write("c.txt", "The motor of the old car needs oil.\n");
    d
}

/// A date a few seconds ahead, so that the change is seen whatever the clock resolution of the file system.
fn bump(p: &Path, secs: u64) {
    let f = std::fs::File::options().write(true).open(p).unwrap();
    f.set_modified(SystemTime::now() + Duration::from_secs(secs)).unwrap();
}

fn scan_with(w: &Watcher, st: &Store, now: u64, model: Option<&mut Fake>, progress: &Progress) -> Result<Outcome, String> {
    let busy = never_busy;
    let env = mkenv(st, &busy, now);
    watch::scan(w, &env, ID, model.map(|m| m as &mut dyn VecModel), progress, &|ix| st.save(&ix))
}

// ------------------------------------------------------------------ the scan

#[test]
fn a_scan_adds_changes_and_removes_files_and_leaves_the_others_alone() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    let w = Watcher::new(0);
    let first = first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);

    // nothing changed: no job, no embedding, the status says "ok" and when
    let mut m = Fake::new("m.gguf");
    assert_eq!(scan_with(&w, &st, 100, Some(&mut m), &Progress::default()).unwrap(), Outcome::Unchanged);
    assert!(m.embedded.is_empty());
    let s = w.status(ID);
    assert_eq!((s.state, s.last_scan, s.pending), ("ok", Some(100), 0));
    assert_eq!(st.load(ID).unwrap().passages.len(), first.passages.len());

    // one changed, one new, one removed
    d.write("a.txt", "A new text about the invoice and the payment.\n");
    bump(&d.0.join("a.txt"), 3);
    d.write("new/d.txt", "Fresh words about an engine.\n");
    std::fs::remove_file(d.0.join("c.txt")).unwrap();
    let mut m = Fake::new("m.gguf");
    let out = scan_with(&w, &st, 200, Some(&mut m), &Progress::default()).unwrap();
    assert_eq!(out, Outcome::Updated(Stale { changed: 1, added: 1, removed: 1 }));
    assert_eq!(m.embedded.len(), 2, "only the changed and the new file: {:?}", m.embedded);
    let now = st.load(ID).unwrap();
    assert!(now.meta.watch, "the flag survives an update");
    assert!(now.passages.iter().all(|p| p.scale != 0.0));
    assert!(now.passages.iter().any(|p| p.text.contains("invoice")) && now.passages.iter().any(|p| p.text.contains("Fresh words")));
    assert!(!now.passages.iter().any(|p| p.text.contains("motor") || p.text.contains("Tapajos")), "removed and replaced text is gone");
    assert!(now.files.iter().all(|f| f.rel != "c.txt"));
    let s = w.status(ID);
    assert_eq!((s.state, s.last_scan, s.updated_files), ("updated", Some(200), 3));
    // the file that did not change kept its vectors exactly
    let vec_of = |ix: &Index, needle: &str| {
        let i = ix.passages.iter().position(|p| p.text.contains(needle)).unwrap();
        ix.vectors[i * ix.meta.dim..(i + 1) * ix.meta.dim].to_vec()
    };
    assert_eq!(vec_of(&now, "flour"), vec_of(&first, "flour"));
    // and the next scan has nothing to do
    let mut m = Fake::new("m.gguf");
    assert_eq!(scan_with(&w, &st, 300, Some(&mut m), &Progress::default()).unwrap(), Outcome::Unchanged);
    assert!(m.embedded.is_empty());
}

#[test]
fn a_file_with_a_new_date_but_the_same_content_is_not_embedded_again() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);
    bump(&d.0.join("a.txt"), 5); // the date changes, the bytes do not
    let mut m = Fake::new("m.gguf");
    let out = scan_with(&Watcher::new(0), &st, 10, Some(&mut m), &Progress::default()).unwrap();
    assert_eq!(out, Outcome::Updated(Stale { changed: 1, added: 0, removed: 0 }), "the date alone makes the look say 'changed'");
    assert!(m.embedded.is_empty(), "the hash says the content is the same: {:?}", m.embedded);
    // the new date is now in the index: the following look is quiet
    assert_eq!(scan_with(&Watcher::new(0), &st, 20, None, &Progress::default()).unwrap(), Outcome::Unchanged);
}

#[test]
fn a_cancelled_scan_keeps_what_was_done() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    let first = first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);
    d.write("e.txt", "Added after the index.\n");
    let progress = Progress::default();
    progress.cancel.store(true, SeqCst);
    let w = Watcher::new(0);
    let out = scan_with(&w, &st, 50, Some(&mut Fake::new("m.gguf")), &progress).unwrap();
    assert!(matches!(out, Outcome::Stopped(_)), "{out:?}");
    let kept = st.load(ID).unwrap();
    assert!(kept.meta.partial && kept.meta.watch);
    assert_eq!(kept.passages.len(), first.passages.len(), "the old passages are all still there");
    assert_eq!(w.status(ID).state, "stopped");
    // the file not reached is still seen as new
    assert_eq!(watch::peek(&mkenv(&st, &never_busy, 1), ID).unwrap(), Peek::Changed(Stale { changed: 0, added: 1, removed: 0 }));
}

#[test]
fn a_missing_folder_marks_the_index_and_deletes_nothing() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    let first = first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);
    let w = Watcher::new(0);
    let gone = d.0.clone();
    drop(d); // the folder is removed
    assert!(!gone.exists());
    assert_eq!(scan_with(&w, &st, 77, Some(&mut Fake::new("m.gguf")), &Progress::default()).unwrap(), Outcome::Missing);
    assert_eq!(w.status(ID).state, "missing");
    assert_eq!(w.status(ID).last_scan, Some(77));
    let after = st.load(ID).unwrap();
    assert_eq!((after.passages.len(), after.files.len(), after.vectors.len()), (first.passages.len(), first.files.len(), first.vectors.len()));
    assert_eq!(watch::peek(&mkenv(&st, &never_busy, 1), ID).unwrap(), Peek::Missing);
}

#[test]
fn a_folder_emptied_by_the_user_is_an_error_not_an_erased_index() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    let first = first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);
    for f in ["a.txt", "sub/b.md", "c.txt"] {
        std::fs::remove_file(d.0.join(f)).unwrap();
    }
    let w = Watcher::new(0);
    let e = scan_with(&w, &st, 5, Some(&mut Fake::new("m.gguf")), &Progress::default()).unwrap_err();
    assert_eq!(code_of(&e).unwrap(), "err_search_empty");
    assert_eq!(w.status(ID).state, "error");
    assert_eq!(st.load(ID).unwrap().passages.len(), first.passages.len(), "the index is as it was");
}

#[test]
fn an_index_that_is_not_watched_is_left_alone() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    first_index(&d, &st, Some(&mut Fake::new("m.gguf")), false);
    d.write("e.txt", "Added after the index.\n");
    let mut m = Fake::new("m.gguf");
    assert_eq!(scan_with(&Watcher::new(0), &st, 5, Some(&mut m), &Progress::default()).unwrap(), Outcome::NotWatched);
    assert!(m.embedded.is_empty());
    assert!(!st.load(ID).unwrap().files.iter().any(|f| f.rel == "e.txt"));
}

#[test]
fn the_scan_uses_the_embedder_of_the_index_and_no_other() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    first_index(&d, &st, Some(&mut Fake::new("a.gguf")), true);
    d.write("e.txt", "Added after the index.\n");
    let mut other = Fake::new("b.gguf");
    let out = scan_with(&Watcher::new(0), &st, 5, Some(&mut other), &Progress::default()).unwrap();
    assert!(matches!(out, Outcome::Updated(_)));
    assert!(other.embedded.is_empty(), "vectors of two models never mix");
    let ix = st.load(ID).unwrap();
    assert_eq!(ix.meta.model.as_deref(), Some("a.gguf"));
    assert_eq!(ix.meta.without_vector, 1, "the new passage waits for its own model");
    // the right model completes it, and only it
    let mut right = Fake::new("a.gguf");
    bump(&d.0.join("e.txt"), 4);
    scan_with(&Watcher::new(0), &st, 6, Some(&mut right), &Progress::default()).unwrap();
    assert_eq!(right.embedded.len(), 1, "{:?}", right.embedded);
    assert_eq!(st.load(ID).unwrap().meta.without_vector, 0);
}

// ------------------------------------------------------------------ one at a time, and politeness

/// Blocks inside `embed` until released, to hold a scan open.
struct Slow {
    entered: mpsc::Sender<()>,
    release: mpsc::Receiver<()>,
}

impl VecModel for Slow {
    fn name(&self) -> &str {
        "m.gguf"
    }
    fn size(&self) -> u64 {
        7
    }
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        self.entered.send(()).unwrap();
        self.release.recv().unwrap();
        Ok(texts.iter().map(|_| vec![1.0, 2.0, 0.5]).collect())
    }
}

#[test]
fn two_scans_never_run_at_the_same_time() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = Arc::new(store_in(&sd.0));
    first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);
    d.write("e.txt", "Added after the index.\n");
    let w = Arc::new(Watcher::new(0));
    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let (w2, st2) = (w.clone(), st.clone());
    let first = std::thread::spawn(move || {
        let mut slow = Slow { entered: entered_tx, release: release_rx };
        let busy = never_busy;
        let env = mkenv(&st2, &busy, 1);
        watch::scan(&w2, &env, ID, Some(&mut slow), &Progress::default(), &|ix| st2.save(&ix))
    });
    entered_rx.recv_timeout(Duration::from_secs(20)).expect("the first scan reached the model");
    assert!(w.lease().is_none(), "the slot is taken");
    let second = scan_with(&w, &st, 2, None, &Progress::default()).unwrap_err();
    assert_eq!(code_of(&second).unwrap(), "err_search_busy");
    release_tx.send(()).unwrap();
    assert!(matches!(first.join().unwrap().unwrap(), Outcome::Updated(_)));
    assert!(w.lease().is_some(), "the slot is free again");
}

#[test]
fn the_scan_waits_while_the_machine_is_busy() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    first_index(&d, &st, Some(&mut Fake::new("m.gguf")), true);
    d.write("e.txt", "Added after the index.\n");
    let asked = AtomicUsize::new(0);
    // busy for the first five questions (a chat is being answered), then free
    let busy = || asked.fetch_add(1, SeqCst) < 5;
    let env = mkenv(&st, &busy, 1);
    let mut m = Fake::new("m.gguf");
    let out = watch::scan(&Watcher::new(0), &env, ID, Some(&mut m), &Progress::default(), &|ix| st.save(&ix)).unwrap();
    assert!(matches!(out, Outcome::Updated(_)));
    assert!(asked.load(SeqCst) > 5, "it asked until the machine was free: {}", asked.load(SeqCst));
    assert_eq!(m.embedded.len(), 1);
    // a cancel ends the wait: here the machine is always busy and the user cancels after a few questions
    d.write("f.txt", "Another file.
");
    let progress = Progress::default();
    let asked = AtomicUsize::new(0);
    let busy = || {
        if asked.fetch_add(1, SeqCst) >= 3 {
            progress.cancel.store(true, SeqCst);
        }
        true
    };
    let env = mkenv(&st, &busy, 2);
    assert!(watch::scan(&Watcher::new(0), &env, ID, Some(&mut Fake::new("m.gguf")), &progress, &|ix| st.save(&ix)).is_ok());
}

// ------------------------------------------------------------------ when to look, the machine

#[test]
fn the_clock_decides_when_an_index_is_due() {
    let w = Watcher::new(1_000);
    assert!(!w.due("x", 1_500, 600), "an index never scanned is first looked at one interval after the start");
    assert!(w.due("x", 1_600, 600));
    w.note("x", 2_000, &Peek::Unchanged);
    assert!(!w.due("x", 2_599, 600) && w.due("x", 2_600, 600));
    w.forget("x");
    assert!(w.due("x", 1_600, 600));
    assert!(!w.paused());
    w.set_paused(true);
    assert!(w.paused());
}

#[test]
fn the_interval_and_the_pause_follow_the_machine() {
    assert_eq!(watch::interval_for(16_000, 8), 600);
    assert_eq!(watch::interval_for(16_000, 2), 1_200);
    assert_eq!(watch::interval_for(6_000, 8), 1_200);
    assert_eq!(watch::interval_for(3_000, 8), 3_600);
    assert!(watch::pause_for(16_000, 8) < watch::pause_for(4_000, 2));
}

#[test]
fn the_battery_is_read_from_the_power_supplies() {
    let s = |a: &str, b: &str| (a.to_string(), b.to_string());
    assert_eq!(watch::linux_on_battery(&[s("Mains", "")]), None, "a desktop has no battery: unknown, the scan runs");
    assert_eq!(watch::linux_on_battery(&[s("Mains", ""), s("Battery", "Discharging")]), Some(true));
    assert_eq!(watch::linux_on_battery(&[s("Mains", ""), s("Battery", "Charging")]), Some(false));
    assert_eq!(watch::linux_on_battery(&[s("Battery", "Full")]), Some(false));
}

// ------------------------------------------------------------------ the file format

/// An index written before D148 has no `watch` in its meta: it must load (as not watched) and keep its content.
#[test]
fn an_index_file_from_before_the_flag_still_loads() {
    let d = corpus();
    let sd = Dir::new("store");
    let st = store_in(&sd.0);
    let ix = first_index(&d, &st, Some(&mut Fake::new("m.gguf")), false);
    // rewrite the file the way the old version did: the same layout, the meta without the new field
    let path = st.path(ID).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let n = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let mut old_meta = serde_json::to_value(st.meta(ID).unwrap()).unwrap();
    assert!(old_meta.as_object_mut().unwrap().remove("watch").is_some());
    let sealed = st.seal(&format!("search-meta:{ID}"), &serde_json::to_vec(&old_meta).unwrap()).unwrap();
    let mut out = bytes[..4].to_vec();
    out.extend_from_slice(&(sealed.len() as u32).to_le_bytes());
    out.extend_from_slice(&sealed);
    out.extend_from_slice(&bytes[8 + n..]);
    std::fs::write(&path, out).unwrap();

    let old = st.load(ID).unwrap();
    assert!(!old.meta.watch);
    assert_eq!((old.passages.len(), old.files.len(), old.vectors.clone()), (ix.passages.len(), ix.files.len(), ix.vectors.clone()));
    assert!(st.list().0.iter().any(|m| m.id == ID && !m.watch));
    // turning it on seals only the meta again: the body is untouched and the key still opens both
    st.set_watch(ID, true).unwrap();
    let on = st.load(ID).unwrap();
    assert!(on.meta.watch);
    assert_eq!((on.passages.len(), on.vectors.clone()), (ix.passages.len(), ix.vectors.clone()));
    assert_eq!(on.files.iter().map(|f| f.rel.clone()).collect::<Vec<_>>(), ix.files.iter().map(|f| f.rel.clone()).collect::<Vec<_>>());
    st.set_watch(ID, false).unwrap();
    assert!(!st.load(ID).unwrap().meta.watch);
    // a different key still cannot read it
    let other = Store::new(sd.0.clone(), ChaCha20Poly1305::new_from_slice(&[1u8; 32]).unwrap());
    assert!(other.set_watch(ID, true).is_err());
    // an update made by the manual button keeps the flag
    st.set_watch(ID, true).unwrap();
    let walked = walk::walk(&d.s(), &[], Limits::default()).unwrap();
    let again = store::build(store::BuildInput { id: ID.into(), path: d.s(), walk: walked, old: Some(&on), words_only: false, verify: false }, None, &no_doc, &Progress::default()).unwrap();
    assert!(again.meta.watch);
}
