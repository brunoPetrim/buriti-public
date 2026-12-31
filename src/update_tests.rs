//! Tests of `update.rs`: the pure rules, the archive, the replacement of the file and one whole installation against a loopback server.
use super::*;

const SHA: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

fn list(version: &str, date: &str, sha: &str, bytes: u64) -> String {
    json!({ "schema": 1, "files": { "buriti-linux-x64.tar.gz": { "version": version, "date": date, "sha256": sha, "bytes": bytes } } }).to_string()
}

fn dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-upd-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn a73_upd_versions_compare_as_numbers_and_never_go_back() {
    assert!(newer("0.9.9", "0.9.10"), "10 is after 9, not before it");
    assert!(newer("0.9.9", "0.10.0") && newer("0.9.9", "1.0.0"));
    assert!(!newer("0.9.10", "0.9.9"), "no downgrade");
    assert!(!newer("0.9.9", "0.9.9"), "the same version is not an update");
    for bad in ["", "0.9", "0.9.9.1", "0.9.x", "v0.9.10", "0.9.-1", " ", "9999999.0.0"] {
        assert!(!newer("0.9.9", bad), "{bad:?}");
    }
}

#[test]
fn a73_upd_every_system_with_a_build_has_its_file_and_the_others_none() {
    for (os, arch, f) in [("windows", "x86_64", "buriti-windows-x64.exe"), ("windows", "aarch64", "buriti-windows-arm64.exe"), ("linux", "x86_64", "buriti-linux-x64.tar.gz"), ("linux", "aarch64", "buriti-linux-arm64.tar.gz"), ("macos", "aarch64", "buriti-macos-arm64.tar.gz"), ("macos", "x86_64", "buriti-macos-x64.tar.gz")] {
        assert_eq!(asset_for(os, arch), Some(f));
    }
    assert_eq!(asset_for("freebsd", "x86_64"), None);
    assert_eq!(asset_for("linux", "riscv64"), None);
    // the names are the ones the publishing tool uploads
    let tool = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/tools/publish-latest.js")).unwrap();
    for (os, arch) in [("windows", "x86_64"), ("windows", "aarch64"), ("linux", "x86_64"), ("linux", "aarch64"), ("macos", "aarch64"), ("macos", "x86_64")] {
        let f = asset_for(os, arch).unwrap();
        assert!(tool.contains(&format!("file: \"{f}\"")), "{f} is not a file of tools/publish-latest.js");
    }
}

#[test]
fn a73_upd_the_list_is_read_strictly() {
    let e = entry_of(&list("0.9.10", "2027-01-05", SHA, 21_000_000), "buriti-linux-x64.tar.gz").unwrap().unwrap();
    assert_eq!(e, Entry { version: "0.9.10".into(), date: "2027-01-05".into(), sha256: SHA.into(), bytes: 21_000_000 });
    // a system that is not in the list has no build: not an error
    assert_eq!(entry_of(&list("0.9.10", "2027-01-05", SHA, 1), "buriti-macos-x64.tar.gz").unwrap(), None);
    let upper = entry_of(&list("0.9.10", "2027-01-05", &SHA.to_uppercase(), 5), "buriti-linux-x64.tar.gz").unwrap().unwrap();
    assert_eq!(upper.sha256, SHA, "the hash is compared in lower case");
    for (what, text) in [
        ("not JSON", "<html>blocked</html>".to_string()),
        ("layout", list("0.9.10", "2027-01-05", SHA, 5).replace("\"schema\":1", "\"schema\":2")),
        ("version", list("latest", "2027-01-05", SHA, 5)),
        ("date", list("0.9.10", "05/01/2027", SHA, 5)),
        ("date", list("0.9.10", "2027-01-05T10:00", SHA, 5)),
        ("short hash", list("0.9.10", "2027-01-05", &SHA[..40], 5)),
        ("hash with other letters", list("0.9.10", "2027-01-05", &SHA.replace('f', "g"), 5)),
        ("no size", list("0.9.10", "2027-01-05", SHA, 0)),
        ("a size no build has", list("0.9.10", "2027-01-05", SHA, 5_000_000_000)),
    ] {
        let r = entry_of(&text, "buriti-linux-x64.tar.gz");
        assert!(r.is_err(), "{what}: {r:?}");
        assert!(r.unwrap_err().contains("err_update_list"), "{what}");
    }
}

#[test]
fn a73_upd_the_answer_of_the_check() {
    let e = Entry { version: "0.9.10".into(), date: "2027-01-05".into(), sha256: SHA.into(), bytes: 22_020_096 };
    let v = verdict("0.9.9", Some(&e), false);
    assert_eq!((v["state"].as_str(), v["version"].as_str(), v["date"].as_str(), v["current"].as_str()), (Some("available"), Some("0.9.10"), Some("2027-01-05"), Some("0.9.9")));
    assert_eq!(v["size_mb"], 21.0);
    assert_eq!(v["can_apply"], true);
    let d = verdict("0.9.9", Some(&e), true);
    assert_eq!((d["state"].as_str(), d["can_apply"].as_bool(), d["why"].as_str()), (Some("available"), Some(false), Some("dev")));
    assert_eq!(verdict("0.9.10", Some(&e), false)["state"], "current");
    assert_eq!(verdict("0.9.11", Some(&e), false)["state"], "current", "a newer program than the release is not offered an older file");
    assert_eq!(verdict("0.9.9", None, false)["state"], "no_build");
}

#[test]
fn a73_upd_the_printed_version_must_be_the_exact_one() {
    assert!(says_version("buriti 0.9.10", "0.9.10") && says_version("0.9.10", "0.9.10") && says_version("Buriti v0.9.10\n", "0.9.10"));
    assert!(!says_version("buriti 0.9.100", "0.9.10") && !says_version("buriti 0.9.1", "0.9.10") && !says_version("", "0.9.10"));
}

fn tar_gz(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
    let mut b = tar::Builder::new(flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast()));
    for (name, data, file) in entries {
        let mut h = tar::Header::new_gnu();
        h.set_size(data.len() as u64);
        h.set_mode(0o755);
        h.set_entry_type(if *file { tar::EntryType::Regular } else { tar::EntryType::Symlink });
        h.set_cksum();
        b.append_data(&mut h, name, *data).unwrap();
    }
    b.into_inner().unwrap().finish().unwrap()
}

#[test]
fn a73_upd_only_the_program_entry_of_the_archive_is_taken() {
    let d = dir("unpack");
    let (dl, out) = (d.join("x.part"), d.join("x.new"));
    std::fs::write(&dl, tar_gz(&[("README", b"hello", true), ("buriti", b"PROGRAM", true)])).unwrap();
    unpack(&dl, "buriti-linux-x64.tar.gz", &out).unwrap();
    assert_eq!(std::fs::read(&out).unwrap(), b"PROGRAM");
    assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2, "nothing else of the archive is written");
    for (what, bytes) in [
        ("another folder", tar_gz(&[("bin/buriti", b"X", true)])),
        ("a longer name", tar_gz(&[("evil-buriti", b"X", true)])),
        ("a link", tar_gz(&[("buriti", b"", false)])),
        ("no program", tar_gz(&[("README", b"hello", true)])),
        ("not an archive", b"MZ this is not a tar".to_vec()),
    ] {
        let _ = std::fs::remove_file(&out);
        std::fs::write(&dl, bytes).unwrap();
        let r = unpack(&dl, "buriti-linux-x64.tar.gz", &out);
        assert!(r.is_err() && !out.exists(), "{what}: {r:?}");
    }
    // Windows: the file is the program
    std::fs::write(&dl, b"MZ").unwrap();
    unpack(&dl, "buriti-windows-x64.exe", &out).unwrap();
    assert!(std::fs::read(&out).unwrap() == b"MZ" && !dl.exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a73_upd_the_swap_keeps_the_old_file_and_undoes_itself_on_a_failure() {
    let d = dir("swap");
    let (exe, new) = (d.join("buriti.exe"), d.join("buriti.exe.update.new"));
    std::fs::write(&exe, b"OLD").unwrap();
    std::fs::write(&new, b"NEW").unwrap();
    std::fs::write(d.join("buriti.exe.old"), b"OLDER").unwrap();
    swap(&exe, &new).unwrap();
    assert_eq!(std::fs::read(&exe).unwrap(), b"NEW");
    assert_eq!(std::fs::read(d.join("buriti.exe.old")).unwrap(), b"OLD", "the previous program stays beside the new one until the next start");
    assert!(!new.exists());
    // the new file is missing: the program that runs keeps its name and its content
    let r = swap(&exe, &d.join("missing.new"));
    assert!(r.is_err() && r.unwrap_err().contains("err_update_folder"));
    assert_eq!(std::fs::read(&exe).unwrap(), b"NEW", "the running file is back under its name");
    let _ = std::fs::remove_dir_all(&d);
}

/// A loopback server that answers every request with the body of its path.
async fn serve(files: Vec<(&'static str, Vec<u8>)>) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", l.local_addr().unwrap());
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else { return };
            let files = files.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 4096];
                let n = s.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]).to_string();
                let path = req.split_whitespace().nth(1).unwrap_or("/").trim_start_matches('/').to_string();
                match files.iter().find(|(p, _)| *p == path) {
                    Some((_, body)) => {
                        let _ = s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes()).await;
                        let _ = s.write_all(body).await;
                    }
                    None => {
                        let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await;
                    }
                }
                let _ = s.shutdown().await;
            });
        }
    });
    base
}

fn sha_of(b: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(b);
    hex(&h.finalize())
}

/// One installation from a loopback address, through the real `install`; the new file "prints" `printed` for `--version`.
async fn install_from(base: &str, exe: &Path, asset: &str, e: &Entry, printed: &'static str) -> Result<String, String> {
    install_proved(base, exe, asset, e, printed, |bundle, sha| if bundle == "PROOF" && sha == e.sha256 { Ok(()) } else { Err(format!("the test proof was not given ({bundle})")) }).await
}
async fn install_proved(base: &str, exe: &Path, asset: &str, e: &Entry, printed: &'static str, prove: impl Fn(&str, &str) -> Result<(), String>) -> Result<String, String> {
    install(&reqwest::Client::new(), &format!("{base}/{asset}"), exe, asset, e, prove, |_| Ok(printed.to_string())).await
}

#[tokio::test]
async fn a73_upd_a_whole_installation_and_what_stops_one() {
    let pack = tar_gz(&[("buriti", b"NEW PROGRAM", true)]);
    let good = Entry { version: "0.9.10".into(), date: "2027-01-05".into(), sha256: sha_of(&pack), bytes: pack.len() as u64 };
    let base = serve(vec![("buriti-linux-x64.tar.gz", pack.clone()), ("buriti-linux-x64.tar.gz.sigstore.json", b"PROOF".to_vec()), ("buriti-windows-x64.exe", pack.clone())]).await;
    let d = dir("install");
    let exe = d.join("buriti");
    let fresh = || std::fs::write(&exe, b"OLD PROGRAM").unwrap();
    let untouched = |why: &str| {
        assert_eq!(std::fs::read(&exe).unwrap(), b"OLD PROGRAM", "{why}: the program was changed");
        let left: Vec<String> = std::fs::read_dir(&d).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, vec!["buriti".to_string()], "{why}: files were left behind");
    };
    // the hash of the list is not the hash of the file
    fresh();
    let mut e = good.clone();
    e.sha256 = SHA.into();
    let r = install_from(&base, &exe, "buriti-linux-x64.tar.gz", &e, "buriti 0.9.10").await;
    assert!(r.as_ref().is_err_and(|m| m.contains("err_sha")), "{r:?}");
    untouched("wrong hash");
    // the file is longer than the list says: stopped before the hash
    let mut e = good.clone();
    e.bytes = 10;
    let r = install_from(&base, &exe, "buriti-linux-x64.tar.gz", &e, "buriti 0.9.10").await;
    assert!(r.as_ref().is_err_and(|m| m.contains("err_update_size")), "{r:?}");
    untouched("too long");
    // the new file says another version
    let r = install_from(&base, &exe, "buriti-linux-x64.tar.gz", &good, "buriti 0.9.9").await;
    assert!(r.as_ref().is_err_and(|m| m.contains("err_update_start")), "{r:?}");
    untouched("another version");
    // the server has no such file
    let r = install_from(&base, &exe, "buriti-linux-arm64.tar.gz", &good, "buriti 0.9.10").await;
    assert!(r.is_err(), "{r:?}");
    untouched("missing file");
    // the proof of origin is refused: the new file is never started
    let started = std::cell::Cell::new(false);
    let r = install(&reqwest::Client::new(), &format!("{base}/buriti-linux-x64.tar.gz"), &exe, "buriti-linux-x64.tar.gz", &good, |_, _| Err("the certificate names another workflow".to_string()), |_| {
        started.set(true);
        Ok("buriti 0.9.10".to_string())
    })
    .await;
    assert!(r.as_ref().is_err_and(|m| m.contains("err_update_proof") && m.contains("another workflow")), "{r:?}");
    assert!(!started.get(), "a file without a proof of origin must never be started");
    untouched("refused proof");
    // a file that has no proof beside it on the server
    let mut e = good.clone();
    e.sha256 = sha_of(&pack);
    let r = install_proved(&base, &exe, "buriti-windows-x64.exe", &e, "buriti 0.9.10", |_, _| Ok(())).await;
    assert!(r.as_ref().is_err_and(|m| m.contains("err_update_proof")), "{r:?}");
    untouched("no proof on the server");
    // and the good case
    let r = install_from(&base, &exe, "buriti-linux-x64.tar.gz", &good, "buriti 0.9.10").await;
    assert_eq!(r.as_deref(), Ok("0.9.10"));
    assert_eq!(std::fs::read(&exe).unwrap(), b"NEW PROGRAM");
    assert_eq!(std::fs::read(d.join("buriti.old")).unwrap(), b"OLD PROGRAM");
    assert!(!d.join("buriti.update.part").exists() && !d.join("buriti.update.new").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a73_upd_the_real_proof_check_is_the_attestation_of_this_project() {
    // a bundle of another project, real and valid, is refused by the rule of this one
    let other = include_str!("../tools/fixtures/attest/sample-bundle.json");
    let e = proof_of_origin(other, "fbf16c540c4c167fd0b55da15e52cd62ee47a36bdb54e3092583699eff301ef7").unwrap_err();
    assert!(e.contains("names another workflow"), "{e}");
    assert!(proof_of_origin("", "00").is_err());
    assert_eq!(PROOF_SUFFIX, ".sigstore.json");
    let tool = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/.github/workflows/publish-latest.yml")).unwrap();
    assert!(tool.contains(".sigstore.json") && tool.contains("actions/attest@"), "the workflow publishes the proof under the name the program asks for");
}

#[test]
fn a73_upd_the_test_address_is_loopback_only_and_the_real_one_is_the_public_release() {
    // the rule of `url_of`, read from the source: no other host may ever be named by the variable
    let src = include_str!("update.rs");
    assert!(src.contains("https://github.com/brunoPetrim/buriti-public/releases/download/latest/"));
    assert!(src.contains(r#"matches!(u.host_str(), Some("127.0.0.1" | "localhost" | "[::1]"))"#) && src.contains(r#"u.scheme() == "http" && loopback"#));
    assert!(crate::netfail::known_host("github.com"), "the release is on a site of the one list of sites");
}
