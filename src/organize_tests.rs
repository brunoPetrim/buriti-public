//! Storage tests of the presets and folders (D139): encrypted round trip, nothing in plain text, a wrong key fails,
//! old conversation files still load and are never touched, the rules of every operation.

use super::*;
use crate::history::Chat;

fn temp(tag: &str) -> (HistoryStore, PathBuf) {
    let dir = std::env::temp_dir().join(format!("buriti-org-test-{tag}-{}", HistoryStore::new_id()));
    std::fs::create_dir_all(&dir).unwrap();
    let store = HistoryStore::open(dir.clone(), &dir.join("key.bin")).unwrap();
    (store, dir)
}

fn preset(name: &str) -> Preset {
    Preset { name: name.into(), system: "You are a careful reviewer.".into(), temperature: Some(0.3), ctx: 4096, language: "Portugues".into(), ..Default::default() }
}

#[test]
fn round_trip_is_encrypted_and_not_plain() {
    let (h, dir) = temp("rt");
    let s = OrganizeStore::new(&h);
    assert_eq!(s.load().unwrap(), Organize::default(), "no file = empty");
    let (pid, fid) = s
        .edit(|o| {
            let p = o.add_preset(preset("SecretPresetName"))?;
            let f = o.add_folder("SecretFolderName")?;
            o.assign("0123456789abcdef", Some(&f.id), Some(&p.id))?;
            Ok((p.id, f.id))
        })
        .unwrap();
    let raw = std::fs::read(dir.join("organize.bin")).unwrap();
    assert_eq!(&raw[..4], b"BRO1");
    let hay = String::from_utf8_lossy(&raw).to_string();
    for needle in ["SecretPresetName", "SecretFolderName", "careful reviewer", "Portugues", "0123456789abcdef"] {
        assert!(!hay.contains(needle), "plain text leaked: {needle}");
    }
    // a second handle (as after a restart) reads the same
    let back = OrganizeStore::new(&h).load().unwrap();
    assert_eq!(back.presets.len(), 1);
    assert_eq!(back.presets[0].id, pid);
    assert_eq!(back.presets[0].temperature, Some(0.3));
    assert_eq!(back.presets[0].ctx, 4096);
    assert_eq!(back.folders[0].name, "SecretFolderName");
    assert_eq!(back.assign["0123456789abcdef"], Assign { folder: fid, preset: pid });
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_wrong_key_fails_instead_of_showing_an_empty_set() {
    let (h, dir) = temp("key");
    OrganizeStore::new(&h).edit(|o| o.add_folder("A").map(|_| ())).unwrap();
    // the same folder, another key
    let other = HistoryStore::open(dir.clone(), &dir.join("other-key.bin")).unwrap();
    let e = OrganizeStore::new(&other).load().unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_decrypt"), "{e}");
    // and an edit through the wrong key must not overwrite the file
    let before = std::fs::read(dir.join("organize.bin")).unwrap();
    assert!(OrganizeStore::new(&other).edit(|o| o.add_folder("B").map(|_| ())).is_err());
    assert_eq!(before, std::fs::read(dir.join("organize.bin")).unwrap());
    // a changed byte fails too
    let mut raw = before.clone();
    let n = raw.len();
    raw[n - 1] ^= 1;
    std::fs::write(dir.join("organize.bin"), raw).unwrap();
    assert!(OrganizeStore::new(&h).load().is_err());
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_conversation_file_does_not_pass_as_the_organize_file() {
    let (h, dir) = temp("aad");
    let id = HistoryStore::new_id();
    h.save(&Chat { id: id.clone(), title: "t".into(), created: 1, updated: 1, messages: vec![], model: String::new(), custom_title: false, adapter: String::new() }).unwrap();
    std::fs::copy(dir.join(format!("{id}.chat")), dir.join("organize.bin")).unwrap();
    assert!(OrganizeStore::new(&h).load().is_err(), "the associated data must differ");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn an_old_conversation_file_still_loads_and_is_never_touched() {
    use chacha20poly1305::aead::{Aead, Payload};
    let (h, dir) = temp("old");
    // a file as the first versions wrote it: no `model`, no `attachments`
    let id = "0123456789abcdef";
    let old = r#"{"id":"0123456789abcdef","title":"antiga","created":1,"updated":2,"messages":[{"role":"user","content":"oi"},{"role":"assistant","content":"ola"}]}"#;
    let nonce = [7u8; 12];
    let ct = h.cipher().encrypt(Nonce::from_slice(&nonce), Payload { msg: old.as_bytes(), aad: id.as_bytes() }).unwrap();
    let mut file = b"BRT1".to_vec();
    file.extend_from_slice(&nonce);
    file.extend_from_slice(&ct);
    std::fs::write(dir.join(format!("{id}.chat")), &file).unwrap();
    let c = h.load(id).unwrap();
    assert_eq!((c.title.as_str(), c.messages.len(), c.model.as_str()), ("antiga", 2, ""));
    assert_eq!(h.list().len(), 1, "the organize file must not show up in the list of conversations");
    // use the organizer on it: the conversation file stays byte for byte the same, and the list still shows one conversation
    let s = OrganizeStore::new(&h);
    s.edit(|o| {
        let f = o.add_folder("Work")?;
        o.assign(id, Some(&f.id), None)
    })
    .unwrap();
    assert_eq!(std::fs::read(dir.join(format!("{id}.chat"))).unwrap(), file);
    assert_eq!(h.list().len(), 1);
    assert!(h.exists(id) && !h.exists("ffffffffffffffff") && !h.exists("../x"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_prompt_joins_the_system_text_and_the_language() {
    let p = Preset { name: "x".into(), system: "  Be brief.  ".into(), language: "Portugues".into(), ..Default::default() };
    assert_eq!(p.prompt(), "Be brief.\n\nAlways reply in Portugues.");
    let only_lang = Preset { name: "x".into(), language: "Deutsch".into(), ..Default::default() };
    assert_eq!(only_lang.prompt(), "Always reply in Deutsch.");
    assert_eq!(Preset { name: "x".into(), ..Default::default() }.prompt(), "");
}

#[test]
fn values_are_checked() {
    let mut o = Organize::default();
    let bad = |p: Preset| crate::errcode::code_of(&Organize::default().add_preset(p).unwrap_err()).unwrap();
    assert_eq!(bad(Preset { name: "  ".into(), ..Default::default() }), "err_org_name");
    assert_eq!(bad(Preset { name: "a".into(), system: "x".repeat(MAX_SYSTEM + 1), ..Default::default() }), "err_org_system");
    for t in [-0.1f32, 2.1, f32::NAN, f32::INFINITY] {
        assert_eq!(bad(Preset { name: "a".into(), temperature: Some(t), ..Default::default() }), "err_org_value", "{t}");
    }
    for c in [1u32, 255, 1_048_577] {
        assert_eq!(bad(Preset { name: "a".into(), ctx: c, ..Default::default() }), "err_org_value", "{c}");
    }
    // limits of the name and of the language, and control characters
    let p = o.add_preset(Preset { name: format!("{}\n\u{0}x", "n".repeat(100)), language: "l".repeat(100), system: "a\r\nb\u{7}c".into(), ..Default::default() }).unwrap();
    assert_eq!(p.name.chars().count(), MAX_NAME);
    assert!(!p.name.contains('\n'));
    assert_eq!(p.language.chars().count(), MAX_LANGUAGE);
    assert_eq!(p.system, "a\nbc");
    assert_eq!(p.id.len(), 16);
    // counts
    for i in 0..MAX_PRESETS - 1 {
        o.add_preset(preset(&format!("p{i}"))).unwrap();
    }
    assert_eq!(crate::errcode::code_of(&o.add_preset(preset("one more")).unwrap_err()).as_deref(), Some("err_org_limit"));
    for i in 0..MAX_FOLDERS {
        o.add_folder(&format!("f{i}")).unwrap();
    }
    assert_eq!(crate::errcode::code_of(&o.add_folder("one more").unwrap_err()).as_deref(), Some("err_org_limit"));
    assert_eq!(crate::errcode::code_of(&Organize::default().add_folder(" \n ").unwrap_err()).as_deref(), Some("err_org_name"));
}

#[test]
fn assignments_follow_the_rules() {
    let mut o = Organize::default();
    let p = o.add_preset(preset("P")).unwrap();
    let f = o.add_folder("F").unwrap();
    let chat = "0123456789abcdef";
    // unknown ids are refused
    assert_eq!(crate::errcode::code_of(&o.assign(chat, Some("nope"), None).unwrap_err()).as_deref(), Some("err_org_not_found"));
    assert_eq!(crate::errcode::code_of(&o.assign(chat, None, Some("nope")).unwrap_err()).as_deref(), Some("err_org_not_found"));
    assert!(o.assign.is_empty());
    // None keeps the other part
    o.assign(chat, Some(&f.id), None).unwrap();
    o.assign(chat, None, Some(&p.id)).unwrap();
    assert_eq!(o.assign[chat], Assign { folder: f.id.clone(), preset: p.id.clone() });
    // Some("") clears one part; clearing both removes the entry
    o.assign(chat, Some(""), None).unwrap();
    assert_eq!(o.assign[chat], Assign { folder: String::new(), preset: p.id.clone() });
    o.assign(chat, None, Some("")).unwrap();
    assert!(o.assign.is_empty());
    // deleting a folder or a preset clears it from the conversations, and renaming keeps the id
    o.assign(chat, Some(&f.id), Some(&p.id)).unwrap();
    let r = o.rename_folder(&f.id, "  Renamed \n folder ").unwrap();
    assert_eq!((r.id.as_str(), r.name.as_str()), (f.id.as_str(), "Renamed folder"));
    o.delete_folder(&f.id).unwrap();
    assert_eq!(o.assign[chat], Assign { folder: String::new(), preset: p.id.clone() });
    o.delete_preset(&p.id).unwrap();
    assert!(o.assign.is_empty() && o.presets.is_empty() && o.folders.is_empty());
    assert!(o.delete_folder(&f.id).is_err() && o.delete_preset(&p.id).is_err() && o.rename_folder(&f.id, "x").is_err());
    // update keeps the id and the position
    let a = o.add_preset(preset("A")).unwrap();
    let b = o.add_preset(preset("B")).unwrap();
    let a2 = o.update_preset(&a.id, Preset { name: "A2".into(), ..Default::default() }).unwrap();
    assert_eq!(a2.id, a.id);
    assert_eq!(o.presets.iter().map(|x| x.name.as_str()).collect::<Vec<_>>(), ["A2", "B"]);
    assert!(o.update_preset("nope", preset("x")).is_err());
    let _ = b;
}

#[test]
fn simultaneous_edits_do_not_lose_each_other() {
    let (h, dir) = temp("par");
    let threads: Vec<_> = (0..8)
        .map(|i| {
            let s = OrganizeStore::new(&h);
            std::thread::spawn(move || {
                for j in 0..5 {
                    s.edit(|o| o.add_folder(&format!("f{i}-{j}")).map(|_| ())).unwrap();
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(OrganizeStore::new(&h).load().unwrap().folders.len(), 40);
    let _ = std::fs::remove_dir_all(dir);
}

/// `threads` handles over the SAME folder (as two instances would have), each adding `per` folders. Returns (adds that reported
/// success, folders found in the file at the end).
fn race(tag: &str, threads: usize, per: usize, locked: bool) -> (usize, usize) {
    let (h, dir) = temp(tag);
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let (dir, locked) = (dir.clone(), locked);
            std::thread::spawn(move || {
                // an own history store and organize store per thread: nothing shared in memory but the folder
                let h = HistoryStore::open(dir.clone(), &dir.join("key.bin")).unwrap();
                let mut s = OrganizeStore::new(&h);
                s.unlocked = !locked;
                let mut ok = 0;
                for i in 0..per {
                    if s.edit(|o| o.add_folder(&format!("f{t}-{i}")).map(|_| ())).is_ok() {
                        ok += 1;
                    }
                }
                ok
            })
        })
        .collect();
    let ok: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    let n = OrganizeStore::new(&h).load().unwrap().folders.len();
    let _ = std::fs::remove_dir_all(dir);
    (ok, n)
}

#[test]
fn concurrent_edits_from_several_handles_lose_nothing_with_the_lock_and_do_without_it() {
    // planted run: the lock is switched off, updates are lost (the test has teeth)
    let (ok, n) = race("race-off", 4, 20, false);
    assert!(n < ok, "without the lock nothing was lost ({n} folders for {ok} successful edits): the test proves nothing");
    // real run
    let (ok, n) = race("race-on", 4, 20, true);
    assert_eq!((ok, n), (80, 80), "with the lock every edit must be kept");
}
