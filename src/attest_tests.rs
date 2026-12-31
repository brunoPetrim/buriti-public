//! Tests of `attest.rs` on a REAL bundle: the provenance attestation of a release file of the GitHub CLI (public data, fetched on
//! 2026-12-30; `tools/fixtures/attest/`), verified with the trusted root compiled in. Every check is then made to fail by changing one
//! thing, and the test asks for the sentence of THAT check, so a check that silently stopped working is noticed.
use super::*;

const BUNDLE: &str = include_str!("../tools/fixtures/attest/sample-bundle.json");
/// the file that bundle is about: gh_2.108.0_windows_amd64.zip
const FILE: &str = "fbf16c540c4c167fd0b55da15e52cd62ee47a36bdb54e3092583699eff301ef7";

fn cli() -> Policy {
    Policy { issuer: "https://token.actions.githubusercontent.com".into(), workflow: "https://github.com/cli/cli/.github/workflows/deployment.yml@refs/heads/trunk".into(), repository: "https://github.com/cli/cli".into() }
}
fn root() -> Root {
    Root::embedded().expect("the trusted root")
}
fn enc64(b: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut o = String::new();
    for c in b.chunks(3) {
        let n = u32::from(c[0]) << 16 | u32::from(*c.get(1).unwrap_or(&0)) << 8 | u32::from(*c.get(2).unwrap_or(&0));
        o.push(A[(n >> 18) as usize & 63] as char);
        o.push(A[(n >> 12) as usize & 63] as char);
        o.push(if c.len() > 1 { A[(n >> 6) as usize & 63] as char } else { '=' });
        o.push(if c.len() > 2 { A[n as usize & 63] as char } else { '=' });
    }
    o
}
/// The bundle with one thing changed.
fn changed(f: impl FnOnce(&mut Value)) -> String {
    let mut v: Value = serde_json::from_str(BUNDLE).unwrap();
    f(&mut v);
    v.to_string()
}
/// The value at `path` (base64), decoded, changed by `f`, encoded again.
fn bytes_at(v: &mut Value, path: &[&str], f: impl FnOnce(&mut Vec<u8>)) {
    let mut x = &mut *v;
    for p in path {
        x = if let Ok(i) = p.parse::<usize>() { &mut x[i] } else { &mut x[*p] };
    }
    let mut b = b64(x.as_str().unwrap()).unwrap();
    f(&mut b);
    *x = Value::from(enc64(&b));
}
fn refused(bundle: &str, policy: &Policy, r: &Root, words: &str) {
    let e = verify(bundle, FILE, policy, r).expect_err(words);
    assert!(e.contains(words), "expected the check '{words}', got: {e}");
}

#[test]
fn a73_att_the_real_bundle_verifies() {
    let v = verify(BUNDLE, FILE, &cli(), &root()).expect("a real attestation of GitHub must verify");
    assert_eq!(v.time, 1_797_457_415, "2026-12-16T21:43:35Z, the time the log signed");
    assert_eq!(v.workflow, "https://github.com/cli/cli/.github/workflows/deployment.yml@refs/heads/trunk");
    // upper case digits of the same hash are the same file
    assert!(verify(BUNDLE, &FILE.to_uppercase(), &cli(), &root()).is_ok());
    // the same through the file of bundles the action writes, after a line that is not a bundle
    assert!(verify_any(&format!("not a bundle\n\n{}\r\n", BUNDLE.trim()), FILE, &cli(), &root()).is_ok());
    assert!(verify_any("", FILE, &cli(), &root()).is_err() && verify_any("{}\n", FILE, &cli(), &root()).is_err());
}

#[test]
fn a73_att_another_file_is_not_covered() {
    let other = "0000000000000000000000000000000000000000000000000000000000000000";
    let e = verify(BUNDLE, other, &cli(), &root()).unwrap_err();
    assert!(e.contains("does not name this file"), "{e}");
    assert!(verify(BUNDLE, &FILE[..40], &cli(), &root()).is_err() && verify(BUNDLE, "", &cli(), &root()).is_err());
}

#[test]
fn a73_att_the_signer_must_be_exactly_the_one_asked_for() {
    let mut p = cli();
    p.workflow = "https://github.com/cli/cli/.github/workflows/other.yml@refs/heads/trunk".into();
    refused(BUNDLE, &p, &root(), "names another workflow");
    let mut p = cli();
    p.workflow = "https://github.com/cli/cli/.github/workflows/deployment.yml@refs/heads/evil".into();
    refused(BUNDLE, &p, &root(), "names another workflow");
    let mut p = cli();
    p.repository = "https://github.com/cli/cli-fork".into();
    refused(BUNDLE, &p, &root(), "names another repository");
    let mut p = cli();
    p.issuer = "https://accounts.google.com".into();
    refused(BUNDLE, &p, &root(), "not issued for GitHub Actions");
    // and the real rule of this project refuses the bundle of another project
    let e = verify(BUNDLE, FILE, &Policy::buriti(), &root()).unwrap_err();
    assert!(e.contains("names another workflow"), "{e}");
    let b = Policy::buriti();
    assert_eq!(b.workflow, "https://github.com/brunoPetrim/buriti-public/.github/workflows/publish-latest.yml@refs/heads/main");
    assert_eq!((b.repository.as_str(), b.issuer.as_str()), ("https://github.com/brunoPetrim/buriti-public", "https://token.actions.githubusercontent.com"));
}

#[test]
fn a73_att_a_changed_statement_or_signature_is_refused() {
    // one letter of the statement
    let b = changed(|v| bytes_at(v, &["dsseEnvelope", "payload"], |p| { let i = p.iter().position(|c| *c == b'g').unwrap(); p[i] = b'G'; }));
    refused(&b, &cli(), &root(), "signature of the statement does not verify");
    // one bit of the signature
    let b = changed(|v| bytes_at(v, &["dsseEnvelope", "signatures", "0", "sig"], |s| { let n = s.len(); s[n - 1] ^= 1; }));
    refused(&b, &cli(), &root(), "signature of the statement does not verify");
    refused(&changed(|v| v["dsseEnvelope"]["payloadType"] = "text/plain".into()), &cli(), &root(), "another type");
    refused(&changed(|v| v["mediaType"] = "application/vnd.dev.sigstore.bundle+json;version=0.1".into()), &cli(), &root(), "unknown kind of bundle");
}

#[test]
fn a73_att_a_changed_certificate_is_refused_by_the_right_check() {
    // one bit of the signature of the certificate authority over the leaf: the timestamp still verifies, the chain does not
    let b = changed(|v| bytes_at(v, &["verificationMaterial", "certificate", "rawBytes"], |c| { let n = c.len(); c[n - 1] ^= 1; }));
    refused(&b, &cli(), &root(), "not issued by the Sigstore certificate authority");
    // one bit inside the certificate timestamp (its log id)
    let b = changed(|v| bytes_at(v, &["verificationMaterial", "certificate", "rawBytes"], |c| {
        let at = c.windows(OID_SCT.len()).position(|w| w == OID_SCT).unwrap();
        c[at + OID_SCT.len() + 20] ^= 1;
    }));
    refused(&b, &cli(), &root(), "certificate timestamp");
    // a certificate that is not one
    refused(&changed(|v| v["verificationMaterial"]["certificate"]["rawBytes"] = "AAAA".into()), &cli(), &root(), "certificate cannot be read");
}

#[test]
fn a73_att_another_root_or_another_log_key_is_refused() {
    // the root of the older Sigstore authority in the place of the current one: a real certificate, but not the issuer of the intermediate
    let all: Value = serde_json::from_str(ROOT_JSON).unwrap();
    let old = b64(all["certificateAuthorities"][0]["certChain"]["certificates"][0]["rawBytes"].as_str().unwrap()).unwrap();
    let mut r = root();
    assert_ne!(r.root, old);
    r.root = old;
    refused(BUNDLE, &cli(), &r, "does not lead to the trusted root");
    // the key of the certificate log in the place of the key of the transparency log
    let mut r = root();
    r.rekor = r.ct[0].1.clone();
    refused(BUNDLE, &cli(), &r, "signature of the log over the entry");
    let mut r = root();
    r.rekor_id[0] ^= 1;
    refused(BUNDLE, &cli(), &r, "a log this program does not know");
    let mut r = root();
    r.ct.clear();
    refused(BUNDLE, &cli(), &r, "certificate timestamp");
}

#[test]
fn a73_att_a_changed_log_entry_is_refused_by_the_right_check() {
    fn e(v: &mut Value) -> &mut Value {
        &mut v["verificationMaterial"]["tlogEntries"][0]
    }
    // the time moved by one second: the log did not sign that
    refused(&changed(|v| e(v)["integratedTime"] = "1797457416".into()), &cli(), &root(), "signature of the log over the entry");
    refused(&changed(|v| e(v)["logIndex"] = "4442450546".into()), &cli(), &root(), "signature of the log over the entry");
    refused(&changed(|v| { e(v)["inclusionPromise"] = Value::Null; }), &cli(), &root(), "did not sign the time");
    // one bit of one hash of the proof
    refused(&changed(|v| bytes_at(v, &["verificationMaterial", "tlogEntries", "0", "inclusionProof", "hashes", "3"], |h| h[0] ^= 1)), &cli(), &root(), "inclusion proof");
    refused(&changed(|v| e(v)["inclusionProof"]["logIndex"] = "95385758".into()), &cli(), &root(), "inclusion proof");
    // one letter of the signature of the checkpoint
    let b = changed(|v| {
        let s = e(v)["inclusionProof"]["checkpoint"]["envelope"].as_str().unwrap().to_string();
        let at = s.rfind("wNI9aj").unwrap() + 12;
        let mut c: Vec<char> = s.chars().collect();
        let i = s[..at].chars().count();
        c[i] = if c[i] == 'A' { 'B' } else { 'A' };
        e(v)["inclusionProof"]["checkpoint"]["envelope"] = c.into_iter().collect::<String>().into();
    });
    refused(&b, &cli(), &root(), "checkpoint");
    // two entries, or none
    refused(&changed(|v| { let x = e(v).clone(); v["verificationMaterial"]["tlogEntries"].as_array_mut().unwrap().push(x); }), &cli(), &root(), "not exactly one log entry");
    refused(&changed(|v| e(v)["kindVersion"]["kind"] = "hashedrekord".into()), &cli(), &root(), "unknown kind of log entry");
}

#[test]
fn a73_att_the_entry_must_name_this_payload_signature_and_certificate() {
    let v: Value = serde_json::from_str(BUNDLE).unwrap();
    let e = &v["verificationMaterial"]["tlogEntries"][0];
    let body: Value = serde_json::from_slice(&b64(e["canonicalizedBody"].as_str().unwrap()).unwrap()).unwrap();
    let payload = b64(v["dsseEnvelope"]["payload"].as_str().unwrap()).unwrap();
    let sig = v["dsseEnvelope"]["signatures"][0]["sig"].as_str().unwrap();
    let leaf = b64(v["verificationMaterial"]["certificate"]["rawBytes"].as_str().unwrap()).unwrap();
    assert!(entry_names(&body, &payload, sig, &leaf));
    let mut other = payload.clone();
    other[10] ^= 1;
    assert!(!entry_names(&body, &other, sig, &leaf), "another statement");
    assert!(!entry_names(&body, &payload, &sig.replace('M', "N"), &leaf), "another signature");
    let mut cert2 = leaf.clone();
    cert2[100] ^= 1;
    assert!(!entry_names(&body, &payload, sig, &cert2), "another certificate");
    let mut b2 = body.clone();
    b2["kind"] = "intoto".into();
    assert!(!entry_names(&b2, &payload, sig, &leaf));
}

#[test]
fn a73_att_the_statement_must_be_a_build_provenance_of_this_file() {
    let st = |ty: &str, pred: &str| serde_json::json!({ "_type": ty, "predicateType": pred, "subject": [{ "name": "a", "digest": { "sha256": FILE } }, { "name": "b", "digest": { "sha256": "11" } }] });
    assert_eq!(statement_names(&st(STATEMENT, PROVENANCE), FILE), Ok(()));
    assert!(statement_names(&st(STATEMENT, "https://spdx.dev/Document/v2.3"), FILE).is_err(), "a list of parts is not a provenance");
    assert!(statement_names(&st("https://in-toto.io/Statement/v0.1", PROVENANCE), FILE).is_err());
    assert!(statement_names(&st(STATEMENT, PROVENANCE), &FILE.replace('f', "e")).is_err());
    assert!(statement_names(&serde_json::json!({ "_type": STATEMENT, "predicateType": PROVENANCE }), FILE).is_err(), "no subject");
}

#[test]
fn a73_att_the_time_of_the_entry_counts_at_both_ends_of_the_validity() {
    assert!(inside(100, 700, 100) && inside(100, 700, 700) && inside(100, 700, 400));
    assert!(!inside(100, 700, 99) && !inside(100, 700, 701));
    // the leaf of the sample was logged in the very second it starts
    let v: Value = serde_json::from_str(BUNDLE).unwrap();
    let der = b64(v["verificationMaterial"]["certificate"]["rawBytes"].as_str().unwrap()).unwrap();
    let c = cert(&der).unwrap();
    assert_eq!((c.not_before, c.not_after - c.not_before), (1_797_457_415, 600), "ten minutes from 2026-12-16T21:43:35Z");
    assert_eq!(c.key.curve, Curve::P256);
    assert_eq!(c.fulcio(8).as_deref(), Some("https://token.actions.githubusercontent.com"));
    assert_eq!(c.fulcio(5).as_deref(), Some("cli/cli"), "the older extensions are plain text");
    assert_eq!(c.fulcio(12).as_deref(), Some("https://github.com/cli/cli"));
    assert!(c.code_signing() && c.san_uris().len() == 1);
}

#[test]
fn a73_att_inclusion_proofs_of_small_trees() {
    let h = |b: u8| sha256(&[&[b; 4]]);
    let node = |l: [u8; 32], r: [u8; 32]| sha256(&[&[1], &l, &r]);
    let (a, b, c) = (h(1), h(2), h(3));
    assert_eq!(proof_root(a, 0, 1, &[]), Some(a), "a tree of one leaf is the leaf");
    assert_eq!(proof_root(a, 0, 2, &[b]), Some(node(a, b)));
    assert_eq!(proof_root(b, 1, 2, &[a]), Some(node(a, b)));
    let r3 = node(node(a, b), c);
    assert_eq!(proof_root(c, 2, 3, &[node(a, b)]), Some(r3));
    assert_eq!(proof_root(a, 0, 3, &[b, c]), Some(r3));
    assert_eq!(proof_root(b, 1, 3, &[a, c]), Some(r3));
    assert_ne!(proof_root(a, 1, 3, &[b, c]), Some(r3), "the index is part of the proof");
    assert_eq!(proof_root(a, 0, 3, &[b]), None, "too short");
    assert_eq!(proof_root(a, 0, 2, &[b, c]), None, "too long");
    assert_eq!(proof_root(a, 3, 3, &[b, c]), None, "outside the tree");
}

#[test]
fn a73_att_base64_and_der_are_strict() {
    assert_eq!(b64("aGVsbG8=").as_deref(), Some(&b"hello"[..]));
    assert_eq!(b64("aGVs\nbG8=\r\n").as_deref(), Some(&b"hello"[..]), "PEM bodies have line breaks");
    assert_eq!(b64(""), Some(vec![]));
    for bad in ["aGVsbG8*", "aGVs=bG8=", "aGVsbG8===", "aGVsbG9="] {
        assert_eq!(b64(bad), None, "{bad}");
    }
    assert_eq!(enc64(b"hello"), "aGVsbG8=");
    // lengths: short, long, and what must be refused
    assert_eq!(tlv(&[0x04, 0x02, 1, 2, 9]).map(|(t, r)| (t.tag, t.body.to_vec(), r.to_vec())), Some((4, vec![1, 2], vec![9])));
    let long = enc(0x04, &[7u8; 300]);
    assert_eq!(&long[..4], &[0x04, 0x82, 0x01, 0x2C]);
    assert_eq!(tlv(&long).map(|(t, r)| (t.body.len(), r.len())), Some((300, 0)));
    for bad in [&[0x04u8][..], &[0x04, 0x05, 1], &[0x04, 0x80, 0, 0], &[0x04, 0x85, 0, 0, 0, 0, 1, 0], &[0x04, 0x82, 0xFF]] {
        assert!(tlv(bad).is_none(), "{bad:?}");
    }
    let t = |tag: u8, s: &str| der_time(Tlv { tag, body: s.as_bytes(), raw: s.as_bytes() });
    assert_eq!(t(0x17, "261216214335Z"), Some(1_797_457_415));
    assert_eq!(t(0x18, "20261216214335Z"), Some(1_797_457_415));
    assert_eq!(t(0x17, "700101000000Z"), Some(0));
    assert_eq!(t(0x17, "491231235959Z"), Some(2_524_607_999), "years 00 to 49 are 20xx");
    for bad in ["261216214335", "2612162143Z", "261316214335Z", "26121621433xZ"] {
        assert_eq!(t(0x17, bad), None, "{bad}");
    }
}

#[test]
fn a73_att_the_trusted_root_is_the_file_that_was_fetched_and_holds_what_is_needed() {
    // the copy of sigstore/root-signing of 2026-12-30, whatever line endings the checkout gave it
    let lf: String = ROOT_JSON.replace("\r\n", "\n");
    assert_eq!(hex(&sha256(&[lf.as_bytes()])), "6494e21ea73fa7ee769f85f57d5a3e6a08725eae1e38c755fc3517c9e6bc0b66");
    let r = root();
    let (i, t) = (cert(&r.intermediate).unwrap(), cert(&r.root).unwrap());
    assert_eq!((i.key.curve, t.key.curve, r.rekor.curve), (Curve::P384, Curve::P384, Curve::P256));
    assert!(i.signed_by(&t.key) && t.signed_by(&t.key));
    assert_eq!(enc64(&r.rekor_id), "wNI9atQGlz+VWfO6LRygH4QUfY/8W4RFwiT5i5WRgB0=");
    assert_eq!(r.ct.len(), 2);
    assert!(Root::parse("{}").is_err() && Root::parse("x").is_err());
}
