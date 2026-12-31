//! `buriti --verify-proof <file> <bundle.json>` (round a74): does THIS program accept the proof of origin of a release file?
//!
//! A hidden command for the publishing workflow (`publish-latest.yml`, job `verify`): after the files and their `.sigstore.json` are on
//! the release, the program that was just built checks each of them the way "Check for a new version" would. If Sigstore replaced a key
//! or the layout of the bundle changed, the workflow fails there, and not on the computer of the first person who presses the button.
//!
//! It cannot be weaker than the real check: the proof goes through `update::proof_of_origin`, the very function `update::apply` hands to
//! `install` (same trusted root, same signer `publish-latest.yml@refs/heads/main` of the public repository), and a proof larger than the
//! updater reads (`PROOF_MAX`) is refused here too. No network, nothing written: two files are read, one line is printed
//! (`proof of origin OK: ...` or `proof of origin REFUSED: ...`), and the exit code is 0 or 1.
//!
//! Not covered: the download itself, the size and SHA-256 of the list (`tools/publish-latest.js proofs` compares those), the unpacking
//! and the start of the new file.

use std::path::Path;

use sha2::{Digest, Sha256};

pub const VERIFY_PROOF_ARG: &str = "--verify-proof";

/// The SHA-256 of a file, read in pieces (a build is tens of megabytes).
fn sha256_of(path: &Path) -> Result<String, String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| format!("the file cannot be read ({e})"))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| format!("the file cannot be read ({e})"))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        if plant(1) {
            break;
        }
    }
    Ok(super::hex(&h.finalize()))
}

/// The text of the file of proofs, with the limit of the updater: what it would not read is not accepted here.
fn read_bundle(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("the proof cannot be read ({e})"))?;
    if bytes.len() as u64 > super::PROOF_MAX && !plant(3) {
        return Err(format!("the proof is larger than the {} bytes the program reads", super::PROOF_MAX));
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// The check the updater makes, and nothing else.
fn real_prove(bundles: &str, sha256: &str) -> Result<(), String> {
    if plant(4) {
        return Ok(());
    }
    super::proof_of_origin(bundles, sha256)
}

/// The exit code and the one line. `args` are the two paths; `hash` and `prove` are parameters only so that a test can stand in for a
/// file nobody downloads and for the signer of the sample bundle.
pub fn run_with(args: &[String], hash: impl Fn(&Path) -> Result<String, String>, prove: impl Fn(&str, &str) -> Result<(), String>) -> (i32, String) {
    let [file, bundle] = args else {
        return (if plant(5) { 0 } else { 1 }, format!("usage: buriti {VERIFY_PROOF_ARG} <file> <bundle.json>"));
    };
    let name = Path::new(file).file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let res = hash(Path::new(file)).and_then(|sha| {
        let text = read_bundle(Path::new(bundle))?;
        prove(&text, &sha).map(|()| sha)
    });
    match res {
        Ok(sha) => (0, format!("proof of origin OK: {name} sha256 {sha}")),
        Err(why) => (if plant(2) { 0 } else { 1 }, format!("proof of origin REFUSED: {name}: {}", why.replace(['\r', '\n'], " "))),
    }
}

/// The command as the program runs it.
pub fn run(args: &[String]) -> (i32, String) {
    run_with(args, sha256_of, real_prove)
}

/// `buriti --verify-proof <file> <bundle.json>`.
pub fn cli_main() -> i32 {
    let args: Vec<String> = std::env::args_os().skip(2).map(|a| a.to_string_lossy().into_owned()).collect();
    let (code, line) = run(&args);
    println!("{line}");
    code
}

#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

/// Planted bugs (tests only): 1 only the first piece of the file is hashed, 2 a refused proof exits with 0, 3 a proof of any size is
/// read, 4 the real command accepts any proof (the check of the updater is not called), 5 a call without the two paths exits with 0.
#[cfg(test)]
fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A74_VPROOF").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attest::{verify_any, Policy, Root};
    use std::path::PathBuf;

    /// the real bundle of `attest_tests.rs`: the provenance of a release file of the GitHub CLI
    const BUNDLE: &str = include_str!("../tools/fixtures/attest/sample-bundle.json");
    /// the SHA-256 of the file that bundle is about (15 MB, never downloaded: the tests stand in for its hash)
    const FILE: &str = "fbf16c540c4c167fd0b55da15e52cd62ee47a36bdb54e3092583699eff301ef7";

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("buriti-vproof-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }
    fn put(d: &Path, name: &str, bytes: &[u8]) -> String {
        let p = d.join(name);
        std::fs::write(&p, bytes).unwrap();
        p.to_string_lossy().into_owned()
    }
    /// the signer of the sample, through the same `verify_any` and the same compiled-in root the updater uses
    fn prove_cli(bundles: &str, sha: &str) -> Result<(), String> {
        let policy = Policy { issuer: "https://token.actions.githubusercontent.com".into(), workflow: "https://github.com/cli/cli/.github/workflows/deployment.yml@refs/heads/trunk".into(), repository: "https://github.com/cli/cli".into() };
        verify_any(bundles, sha, &policy, &Root::embedded()?).map(|_| ())
    }
    fn as_the_zip(_: &Path) -> Result<String, String> {
        Ok(FILE.to_string())
    }
    fn full_hash(b: &[u8]) -> String {
        crate::update::hex(&Sha256::digest(b))
    }

    #[test]
    fn a74_vproof_the_hash_is_of_the_whole_file() {
        let d = dir("hash");
        let abc = put(&d, "abc.bin", b"abc");
        assert_eq!(sha256_of(Path::new(&abc)).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        // larger than one piece, and two files that differ only in the last byte
        let mut big = vec![7u8; 200_000];
        let a = put(&d, "a.bin", &big);
        *big.last_mut().unwrap() = 8;
        let b = put(&d, "b.bin", &big);
        let (ha, hb) = (sha256_of(Path::new(&a)).unwrap(), sha256_of(Path::new(&b)).unwrap());
        assert_eq!(hb, full_hash(&big), "every byte of the file is hashed");
        assert_ne!(ha, hb, "a change after the first piece changes the hash");
        assert!(sha256_of(&d.join("missing.bin")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a74_vproof_a_good_proof_is_accepted_and_says_so_in_one_line() {
        let d = dir("good");
        let file = put(&d, "gh_2.108.0_windows_amd64.zip", b"stand-in: the hash comes from the test");
        let bundle = put(&d, "good.sigstore.json", BUNDLE.as_bytes());
        let (code, line) = run_with(&[file.clone(), bundle.clone()], as_the_zip, prove_cli);
        assert_eq!((code, line.as_str()), (0, format!("proof of origin OK: gh_2.108.0_windows_amd64.zip sha256 {FILE}").as_str()));
        assert!(!line.contains('\n'));
        // the file of bundles the action writes: one per line
        let two = put(&d, "two.sigstore.json", format!("{{}}\n{}\n", BUNDLE.trim()).as_bytes());
        assert_eq!(run_with(&[file, two], as_the_zip, prove_cli).0, 0);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a74_vproof_the_wrong_file_is_refused() {
        let d = dir("wrong");
        let file = put(&d, "other.zip", b"not the file the proof is about");
        let bundle = put(&d, "good.sigstore.json", BUNDLE.as_bytes());
        // the real hash of the file on disk: the proof is real, but it names another file
        let (code, line) = run_with(&[file, bundle.clone()], sha256_of, prove_cli);
        assert_eq!(code, 1, "{line}");
        assert!(line.starts_with("proof of origin REFUSED: other.zip: ") && line.contains("does not name this file"), "{line}");
        // a file that is not there
        let (code, line) = run_with(&[d.join("missing.zip").to_string_lossy().into_owned(), bundle], sha256_of, prove_cli);
        assert!(code == 1 && line.contains("REFUSED") && line.contains("cannot be read"), "{line}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a74_vproof_a_cut_or_empty_or_missing_proof_is_refused() {
        let d = dir("cut");
        let file = put(&d, "f.zip", b"x");
        let cut = put(&d, "cut.sigstore.json", BUNDLE[..BUNDLE.len() / 2].as_bytes());
        let (code, line) = run_with(&[file.clone(), cut], as_the_zip, prove_cli);
        assert!(code == 1 && line.contains("REFUSED") && line.contains("not JSON"), "{line}");
        let empty = put(&d, "empty.sigstore.json", b"");
        let (code, line) = run_with(&[file.clone(), empty], as_the_zip, prove_cli);
        assert!(code == 1 && line.contains("empty"), "{line}");
        let (code, line) = run_with(&[file, d.join("none.sigstore.json").to_string_lossy().into_owned()], as_the_zip, prove_cli);
        assert!(code == 1 && line.contains("the proof cannot be read"), "{line}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a74_vproof_a_proof_larger_than_the_updater_reads_is_refused() {
        let d = dir("large");
        let file = put(&d, "f.zip", b"x");
        let max = usize::try_from(crate::update::PROOF_MAX).unwrap();
        // a good bundle on the first line and blank lines after it: it would verify if it were read
        let mut text = format!("{}\n", BUNDLE.trim());
        text.push_str(&"\n".repeat(max - text.len()));
        let exact = put(&d, "exact.sigstore.json", text.as_bytes());
        assert_eq!(run_with(&[file.clone(), exact], as_the_zip, prove_cli).0, 0, "exactly the limit is still read");
        text.push('\n');
        let over = put(&d, "over.sigstore.json", text.as_bytes());
        let (code, line) = run_with(&[file, over], as_the_zip, prove_cli);
        assert!(code == 1 && line.contains("larger than"), "{line}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a74_vproof_the_real_command_asks_for_the_signer_of_this_project() {
        let d = dir("real");
        let file = put(&d, "buriti-linux-x64.tar.gz", b"any bytes");
        let bundle = put(&d, "buriti-linux-x64.tar.gz.sigstore.json", BUNDLE.as_bytes());
        // a real attestation of GitHub, of another project: only the rule of the updater (publish-latest.yml of the public repository,
        // started from main) refuses it at this point
        let (code, line) = run(&[file, bundle]);
        assert_eq!(code, 1, "{line}");
        assert!(line.contains("names another workflow"), "{line}");
        // and the command is the function of the updater, not a copy of its rule
        let src = include_str!("update_proof.rs");
        assert!(src.contains(concat!("super::proof_of_", "origin(bundles, sha256)")) && !src.contains(concat!("Policy::", "buriti")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn a74_vproof_without_the_two_paths_it_explains_itself_and_fails() {
        for args in [vec![], vec!["one".to_string()], vec!["a".to_string(), "b".to_string(), "c".to_string()]] {
            let (code, line) = run(&args);
            assert_eq!(code, 1, "{args:?}");
            assert!(line.starts_with("usage: buriti --verify-proof "), "{line}");
        }
    }
}
