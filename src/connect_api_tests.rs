//! Tests of `connect_api.rs` (A44-CONNECT). Every test works in a temporary HOME folder (the real home is never touched). Planted defects:
//! `BURITI_PLANT_A44_CONNECT=1..10` (read once per process, so run one id per process: `cargo test a44_connect_` with the variable set).
use super::*;
use std::sync::atomic::{AtomicU32, Ordering};

static N: AtomicU32 = AtomicU32::new(0);

fn tmp_home() -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-a44-connect-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

const KEY: &str = "sk-buriti-0123456789abcdef-SECRET";

fn env() -> Vec<(String, String)> {
    env_values(8421, KEY)
}

fn put(home: &Path, bytes: &[u8]) -> PathBuf {
    let p = settings_path(home);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, bytes).unwrap();
    p
}

fn names(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().to_string()).collect();
    v.sort();
    v
}

fn backups(home: &Path) -> Vec<String> {
    names(&home.join(".claude")).into_iter().filter(|n| n.starts_with("settings.json.buriti-backup-")).collect()
}

fn read_json(p: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}

#[test]
fn a44_connect_merge_keeps_every_other_key() {
    let home = tmp_home();
    let p = put(&home, br#"{"theme":"dark","permissions":{"allow":["Bash(ls)"]},"env":{"FOO":"1","ANTHROPIC_MODEL":"old"}}"#);
    let r = write_settings(&home, &env(), 1000).unwrap();
    assert_eq!(r["changed"], json!(true));
    let v = read_json(&p);
    assert_eq!(v["theme"], json!("dark"));
    assert_eq!(v["permissions"]["allow"][0], json!("Bash(ls)"));
    assert_eq!(v["env"]["FOO"], json!("1"), "another env key must stay");
    assert_eq!(v["env"]["ANTHROPIC_MODEL"], json!("buriti"));
    assert_eq!(v["env"]["ANTHROPIC_BASE_URL"], json!("http://127.0.0.1:8421"));
    assert_eq!(v["env"]["ANTHROPIC_AUTH_TOKEN"], json!(KEY));
    assert_eq!(r["keys_written"].as_array().unwrap().len(), 4);
}

#[test]
fn a44_connect_creates_the_file_and_folder_when_missing() {
    let home = tmp_home();
    let r = write_settings(&home, &env(), 1000).unwrap();
    assert_eq!(r["backup"], Value::Null);
    let v = read_json(&settings_path(&home));
    assert_eq!(v["env"]["ANTHROPIC_SMALL_FAST_MODEL"], json!("buriti"));
    assert_eq!(names(&home.join(".claude")), vec!["settings.json".to_string()]);
}

#[test]
fn a44_connect_refuses_invalid_json_and_leaves_it() {
    let home = tmp_home();
    let bad = b"{ \"theme\": \"dark\", // a comment\n";
    let p = put(&home, bad);
    let e = write_settings(&home, &env(), 1000).unwrap_err();
    assert!(e.contains("err_connect_invalid_json"), "{e}");
    assert_eq!(std::fs::read(&p).unwrap(), bad.to_vec(), "the invalid file must stay byte for byte");
    assert_eq!(names(&home.join(".claude")), vec!["settings.json".to_string()], "no backup and no temporary file");
    let pv = preview(&home, &env());
    assert_eq!(pv["valid_json"], json!(false));
    assert!(pv["problem"].as_str().unwrap().contains("err_connect_invalid_json"));
}

#[test]
fn a44_connect_refuses_a_top_level_array() {
    let home = tmp_home();
    let p = put(&home, b"[1,2,3]");
    let e = write_settings(&home, &env(), 1000).unwrap_err();
    assert!(e.contains("err_connect_not_object"), "{e}");
    assert_eq!(std::fs::read(&p).unwrap(), b"[1,2,3]".to_vec());
    assert_eq!(backups(&home).len(), 0);
}

#[test]
fn a44_connect_refuses_an_env_that_is_a_string() {
    let home = tmp_home();
    let raw = br#"{"env":"oops","theme":"dark"}"#;
    let p = put(&home, raw);
    let e = write_settings(&home, &env(), 1000).unwrap_err();
    assert!(e.contains("err_connect_env_not_object"), "{e}");
    assert_eq!(std::fs::read(&p).unwrap(), raw.to_vec());
    assert_eq!(backups(&home).len(), 0);
}

#[test]
fn a44_connect_backup_is_identical_once_and_never_overwritten() {
    let home = tmp_home();
    // a byte order mark and odd spacing: the backup must keep every byte
    let mut old = vec![0xEF, 0xBB, 0xBF];
    old.extend_from_slice(b"{ \"theme\" :  \"dark\" ,\r\n \"env\": {\"A\":\"1\"} }");
    put(&home, &old);
    let r = write_settings(&home, &env(), 1000).unwrap();
    let b1 = PathBuf::from(r["backup"].as_str().expect("a backup path"));
    assert!(b1.to_string_lossy().ends_with("settings.json.buriti-backup-1000"));
    assert_eq!(std::fs::read(&b1).unwrap(), old, "the backup must be byte-identical to the old file");
    // the same call again: nothing changes, so no write and no second backup
    let r2 = write_settings(&home, &env(), 1000).unwrap();
    assert_eq!(r2["backup"], Value::Null);
    assert_eq!(r2["changed"], json!(false));
    assert_eq!(backups(&home).len(), 1);
    // another port in the SAME second: a second backup with ANOTHER name; the first one keeps the old bytes
    let r3 = write_settings(&home, &env_values(9999, KEY), 1000).unwrap();
    let b2 = PathBuf::from(r3["backup"].as_str().expect("a second backup"));
    assert_ne!(b1, b2);
    assert_eq!(std::fs::read(&b1).unwrap(), old, "an older backup must never be overwritten");
    assert_eq!(read_json(&b2)["env"]["ANTHROPIC_BASE_URL"], json!("http://127.0.0.1:8421"));
    assert_eq!(backups(&home).len(), 2);
}

#[test]
fn a44_connect_preview_hides_the_key_and_writes_nothing() {
    let home = tmp_home();
    let pv = preview(&home, &env());
    let s = pv.to_string();
    assert!(!s.contains(KEY) && !s.contains("0123456789abcdef"), "the key must not appear: {s}");
    assert_eq!(pv["will_set"]["ANTHROPIC_AUTH_TOKEN"], json!("sk-b..."));
    assert_eq!(pv["will_set"]["ANTHROPIC_BASE_URL"], json!("http://127.0.0.1:8421"));
    assert_eq!(pv["exists"], json!(false));
    assert!(!home.join(".claude").exists(), "a preview creates nothing");
    // with an existing file: it lists the env keys and leaves the file alone
    let raw = br#"{"env":{"B":"2","A":"1"}}"#;
    let p = put(&home, raw);
    let pv2 = preview(&home, &env());
    assert_eq!(pv2["existing_env_keys"], json!(["A", "B"]));
    assert_eq!(pv2["valid_json"], json!(true));
    assert!(!pv2.to_string().contains(KEY));
    assert_eq!(std::fs::read(&p).unwrap(), raw.to_vec());
    assert_eq!(names(&home.join(".claude")).len(), 1);
}

#[test]
fn a44_connect_leaves_no_temporary_file() {
    let home = tmp_home();
    put(&home, br#"{"theme":"dark"}"#);
    write_settings(&home, &env(), 1000).unwrap();
    let n = names(&home.join(".claude"));
    assert_eq!(n.len(), 2, "{n:?}");
    assert!(n.contains(&"settings.json".to_string()));
    assert!(n.iter().all(|x| !x.contains("tmp")), "{n:?}");
}

#[cfg(unix)]
#[test]
fn a44_connect_new_file_is_mode_0600() {
    use std::os::unix::fs::PermissionsExt;
    let home = tmp_home();
    put(&home, br#"{"theme":"dark"}"#);
    let r = write_settings(&home, &env(), 1000).unwrap();
    let m = std::fs::metadata(settings_path(&home)).unwrap().permissions().mode() & 0o777;
    assert_eq!(m, 0o600);
    let bm = std::fs::metadata(r["backup"].as_str().unwrap()).unwrap().permissions().mode() & 0o777;
    assert_eq!(bm, 0o600);
}

#[test]
fn a44_connect_env_names_are_the_ones_of_the_page_snippet() {
    // one truth: every variable written here is shown by the snippet of the API screen (`apiTexts()` in web/index.html)
    let page = crate::embed::embed_text!("web/index.html");
    for (k, _) in env() {
        assert!(page.contains(&format!("export {k}=")), "{k} is not in the macOS/Linux snippet of the page");
        assert!(page.contains(&format!("$env:{k} = ")), "{k} is not in the PowerShell snippet of the page");
    }
    assert!(page.contains("\"export ANTHROPIC_MODEL=buriti\"") && page.contains("\"export ANTHROPIC_SMALL_FAST_MODEL=buriti\""));
}

#[test]
fn a44_connect_redact_shows_four_characters_at_most() {
    assert_eq!(redact("sk-buriti-0123456789"), "sk-b...");
    assert_eq!(redact("short"), "...");
    assert_eq!(redact(""), "...");
}

#[test]
fn a44_connect_no_home_and_body_are_coded_errors() {
    assert!(home_of(None).unwrap_err().contains("err_connect_nohome"));
    assert!(home_of(Some(PathBuf::new())).unwrap_err().contains("err_connect_nohome"));
    assert!(home_of(Some(PathBuf::from("/x"))).is_ok());
    assert_eq!(parse_body(b"").unwrap(), false);
    assert_eq!(parse_body(b"{}").unwrap(), false);
    assert_eq!(parse_body(br#"{"write":true}"#).unwrap(), true);
    assert!(parse_body(br#"{"write":"yes"}"#).unwrap_err().contains("err_connect_body"));
    assert!(parse_body(b"[1]").unwrap_err().contains("err_connect_body"));
}

#[test]
fn a44_connect_project_file_is_the_local_settings_of_that_folder() {
    let home = tmp_home();
    let proj = tmp_home();
    let path = project_settings_path(&proj);
    assert!(path.ends_with(Path::new(".claude").join("settings.local.json")));
    // a project that already has a local file: the other keys stay, one backup with the file's own name
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, br#"{"permissions":{"allow":["Bash(ls)"]}}"#).unwrap();
    let r = write_settings_at(&path, &env(), 1_700_000_000).unwrap();
    assert_eq!(r["changed"], true);
    let v = read_json(&path);
    assert_eq!(v["permissions"]["allow"][0], "Bash(ls)");
    assert_eq!(v["env"]["ANTHROPIC_AUTH_TOKEN"].as_str().is_some() || v["env"].as_object().map_or(false, |m| !m.is_empty()), true);
    let bk = names(path.parent().unwrap());
    assert!(bk.iter().any(|n| n == "settings.local.json.buriti-backup-1700000000"), "{bk:?}");
    // the global file of the home is not touched
    assert!(!settings_path(&home).exists());
}

#[test]
fn a44_connect_project_body_accepts_only_an_existing_absolute_folder() {
    let proj = tmp_home();
    let body = |p: &str| serde_json::to_vec(&json!({ "write": false, "project": p })).unwrap();
    assert_eq!(parse_project(b"").unwrap(), None);
    assert_eq!(parse_project(br#"{"write":true}"#).unwrap(), None);
    assert_eq!(parse_project(&body("")).unwrap(), None);
    assert_eq!(parse_project(&body("   ")).unwrap(), None);
    assert_eq!(parse_project(&body(&proj.display().to_string())).unwrap(), Some(proj.clone()));
    for bad in ["relative/folder", "//server/share/x", "\\\\server\\share\\x"] {
        assert!(parse_project(&body(bad)).unwrap_err().contains("err_connect_project"), "{bad}");
    }
    let missing = proj.join("does-not-exist");
    assert!(parse_project(&body(&missing.display().to_string())).unwrap_err().contains("err_connect_project"));
    assert!(!missing.exists(), "a typing mistake must not create folders");
    assert!(parse_project(br#"{"project":5}"#).unwrap_err().contains("err_connect_project"));
}
