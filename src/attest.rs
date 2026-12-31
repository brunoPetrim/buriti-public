//! Verifies a GitHub artifact attestation (a Sigstore bundle) of a release file, offline and by this project's own code (owner, 2026-12-30:
//! no new dependency; the elliptic-curve signature check itself is `ring`, which already comes with the TLS of every download).
//!
//! What a bundle of the public-good Sigstore instance holds, and what is checked here, in this order (`verify`):
//! 1. the leaf certificate (10 minutes of validity, P-256 key) with the identity of the workflow that asked for it;
//! 2. the signed certificate timestamp inside it, signed by the certificate transparency log (RFC 6962 section 3.2, precertificate entry);
//! 3. the chain: leaf signed by the Fulcio intermediate, intermediate signed by the Fulcio root (both P-384 with SHA-384); the two CA
//!    certificates come from `attest/trusted_root.json`, compiled in, never from the bundle;
//! 4. the identity: OIDC issuer, the workflow file with its ref (the URI of the subject alternative name) and the source repository;
//! 5. the DSSE envelope: the signature of the leaf key over the pre-authentication encoding of the in-toto statement;
//! 6. the statement: its type, the SLSA provenance predicate, and the SHA-256 of OUR file among its subjects;
//! 7. the transparency log entry (Rekor v1, kind `dsse` 0.0.1): it names this payload, this signature and this certificate;
//! 8. the signed entry timestamp: the log's signature over body, time, log id and index; it is the only signed source of the time;
//! 9. the inclusion proof up to the root hash, and the checkpoint that signs that root hash;
//! 10. the time of the entry inside the validity of the leaf, the intermediate and the root.
//! Any failure refuses the file. A bundle of another shape (a Rekor v2 entry, an RFC 3161 timestamp instead of an entry, a certificate
//! chain inside the bundle) is refused as unknown, never accepted by leaving a check out.
//!
//! Limits, said plainly: the trusted root is a copy of 2026-12-30 (`trusted_root.json` of sigstore/root-signing, fetched over https and
//! compared with the hash in that repository's metadata; its TUF signatures were NOT verified). When Sigstore replaces a key, an older
//! Buriti stops accepting new attestations and says so; it then points to the download page. Revocation does not exist in this design
//! (the certificates live 10 minutes and the log is the record). The formats were read from the Sigstore client specification, the
//! bundle and Rekor definitions and the Fulcio OID list, and every step was first confirmed on a real bundle; no code was copied.

use serde_json::Value;
use sha2::{Digest, Sha256};

const ROOT_JSON: &str = include_str!("attest/trusted_root.json");

// ---------------------------------------------------------------- small pieces: base64, hex, DER

/// Standard base64 with padding; spaces and line breaks are ignored (PEM bodies). `None` on any other byte.
pub fn b64(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut acc, mut bits, mut pad) = (0u32, 0u32, 0u32);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                continue;
            }
            b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        };
        if pad > 0 {
            return None; // data after the padding
        }
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    (pad <= 2 && acc == 0).then_some(out)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha256(parts: &[&[u8]]) -> [u8; 32] {
    let mut h = Sha256::new();
    for p in parts {
        h.update(p);
    }
    h.finalize().into()
}

/// One DER element: its tag, its content and the whole encoding.
#[derive(Clone, Copy)]
struct Tlv<'a> {
    tag: u8,
    body: &'a [u8],
    raw: &'a [u8],
}

/// The first element of `d` and what follows it. Definite lengths of at most four bytes; everything is bounds-checked.
fn tlv(d: &[u8]) -> Option<(Tlv<'_>, &[u8])> {
    let (&tag, &l0) = (d.first()?, d.get(1)?);
    let (len, head) = if l0 < 0x80 {
        (usize::from(l0), 2)
    } else {
        let n = usize::from(l0 & 0x7f);
        if n == 0 || n > 4 {
            return None;
        }
        let mut len = 0usize;
        for i in 0..n {
            len = (len << 8) | usize::from(*d.get(2 + i)?);
        }
        (len, 2 + n)
    };
    let end = head.checked_add(len)?;
    if end > d.len() {
        return None;
    }
    Some((Tlv { tag, body: &d[head..end], raw: &d[..end] }, &d[end..]))
}

/// Every element of a constructed body.
fn items(mut d: &[u8]) -> Option<Vec<Tlv<'_>>> {
    let mut v = Vec::new();
    while !d.is_empty() {
        let (t, rest) = tlv(d)?;
        v.push(t);
        d = rest;
        if v.len() > 256 {
            return None;
        }
    }
    Some(v)
}

/// The DER encoding of one element.
fn enc(tag: u8, body: &[u8]) -> Vec<u8> {
    let mut o = vec![tag];
    let n = body.len();
    if n < 0x80 {
        o.push(n as u8);
    } else {
        let bytes = n.to_be_bytes();
        let skip = bytes.iter().take_while(|b| **b == 0).count();
        o.push(0x80 | (bytes.len() - skip) as u8);
        o.extend_from_slice(&bytes[skip..]);
    }
    o.extend_from_slice(body);
    o
}

/// Seconds since 1970 of a UTCTime (`YYMMDDHHMMSSZ`) or a GeneralizedTime (`YYYYMMDDHHMMSSZ`).
fn der_time(t: Tlv<'_>) -> Option<i64> {
    let s = std::str::from_utf8(t.body).ok()?;
    let s = s.strip_suffix('Z')?;
    let (year, rest) = match (t.tag, s.len()) {
        (0x17, 12) => {
            let y: i64 = s[..2].parse().ok()?;
            (if y < 50 { 2000 + y } else { 1900 + y }, &s[2..])
        }
        (0x18, 14) => (s[..4].parse().ok()?, &s[4..]),
        _ => return None,
    };
    if !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n = |i: usize| -> i64 { rest[i..i + 2].parse().unwrap_or(0) };
    let (mo, d, h, mi, sec) = (n(0), n(2), n(4), n(6), n(8));
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || sec > 60 {
        return None;
    }
    // days from the civil date (the usual algorithm with March as the first month)
    let (y, m) = if mo <= 2 { (year - 1, mo + 9) } else { (year, mo - 3) };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let doy = (153 * m + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some((era * 146_097 + doe - 719_468) * 86_400 + h * 3600 + mi * 60 + sec)
}

// ---------------------------------------------------------------- X.509, only what is needed

const OID_EC_KEY: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01];
const OID_P256: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07];
const OID_P384: &[u8] = &[0x2B, 0x81, 0x04, 0x00, 0x22];
const OID_ECDSA_SHA384: &[u8] = &[0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x03];
const OID_SAN: &[u8] = &[0x55, 0x1D, 0x11];
const OID_EKU: &[u8] = &[0x55, 0x1D, 0x25];
const OID_CODE_SIGNING: &[u8] = &[0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x03];
const OID_SCT: &[u8] = &[0x2B, 0x06, 0x01, 0x04, 0x01, 0xD6, 0x79, 0x02, 0x04, 0x02];
/// 1.3.6.1.4.1.57264.1.<n>: the Fulcio extensions (issuer v2 is 8, source repository URI is 12).
const OID_FULCIO: &[u8] = &[0x2B, 0x06, 0x01, 0x04, 0x01, 0x83, 0xBF, 0x30, 0x01];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Curve {
    P256,
    P384,
}

/// A public key as `ring` wants it: the curve and the uncompressed point.
#[derive(Clone)]
struct Key {
    curve: Curve,
    point: Vec<u8>,
    /// the DER of the whole SubjectPublicKeyInfo (hashed by the certificate timestamp and by the log id)
    spki: Vec<u8>,
}

fn spki_key(spki: Tlv<'_>) -> Option<Key> {
    let parts = items(spki.body)?;
    let [alg, bits] = parts.as_slice() else { return None };
    let a = items(alg.body)?;
    let [kind, curve] = a.as_slice() else { return None };
    if kind.tag != 0x06 || kind.body != OID_EC_KEY || curve.tag != 0x06 || bits.tag != 0x03 || bits.body.first() != Some(&0) {
        return None;
    }
    let curve = match curve.body {
        x if x == OID_P256 => Curve::P256,
        x if x == OID_P384 => Curve::P384,
        _ => return None,
    };
    Some(Key { curve, point: bits.body[1..].to_vec(), spki: spki.raw.to_vec() })
}

fn key_from_spki_der(der: &[u8]) -> Option<Key> {
    let (t, rest) = tlv(der)?;
    (t.tag == 0x30 && rest.is_empty()).then(|| spki_key(t)).flatten()
}

/// ECDSA with the hash that goes with the curve, signature in ASN.1 DER.
fn ecdsa(key: &Key, msg: &[u8], sig: &[u8]) -> bool {
    use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_ASN1, ECDSA_P384_SHA384_ASN1};
    match key.curve {
        Curve::P256 => UnparsedPublicKey::new(&ECDSA_P256_SHA256_ASN1, &key.point).verify(msg, sig).is_ok(),
        Curve::P384 => UnparsedPublicKey::new(&ECDSA_P384_SHA384_ASN1, &key.point).verify(msg, sig).is_ok(),
    }
}

struct Cert<'a> {
    der: &'a [u8],
    tbs: Tlv<'a>,
    /// the elements of the TBSCertificate, in order
    fields: Vec<Tlv<'a>>,
    sig_alg: &'a [u8],
    sig: &'a [u8],
    not_before: i64,
    not_after: i64,
    key: Key,
    /// (oid, critical, value) of every extension, with the encoding of the whole extension
    exts: Vec<(&'a [u8], &'a [u8], &'a [u8])>,
}

fn cert(der: &[u8]) -> Option<Cert<'_>> {
    let (c, rest) = tlv(der)?;
    if c.tag != 0x30 || !rest.is_empty() {
        return None;
    }
    let top = items(c.body)?;
    let [tbs, alg, sig] = top.as_slice() else { return None };
    if tbs.tag != 0x30 || alg.tag != 0x30 || sig.tag != 0x03 || sig.body.first() != Some(&0) {
        return None;
    }
    let sig_alg = items(alg.body)?.first().filter(|o| o.tag == 0x06)?.body;
    let fields = items(tbs.body)?;
    // [0] version, serial, signature, issuer, validity, subject, subjectPublicKeyInfo, ..., [3] extensions
    let base = usize::from(fields.first()?.tag == 0xA0);
    let (validity, spki) = (fields.get(base + 3)?, fields.get(base + 5)?);
    let v = items(validity.body)?;
    let [nb, na] = v.as_slice() else { return None };
    let mut exts = Vec::new();
    if let Some(x) = fields.iter().find(|f| f.tag == 0xA3) {
        let (list, tail) = tlv(x.body)?;
        if list.tag != 0x30 || !tail.is_empty() {
            return None;
        }
        for e in items(list.body)? {
            let p = items(e.body)?;
            let (oid, val) = (p.first()?, p.last()?);
            if e.tag != 0x30 || oid.tag != 0x06 || val.tag != 0x04 || p.len() < 2 || p.len() > 3 {
                return None;
            }
            exts.push((oid.body, val.body, e.raw));
        }
    }
    Some(Cert { der, tbs: *tbs, sig_alg, sig: &sig.body[1..], not_before: der_time(*nb)?, not_after: der_time(*na)?, key: spki_key(*spki)?, exts, fields })
}

impl<'a> Cert<'a> {
    fn ext(&self, oid: &[u8]) -> Option<&'a [u8]> {
        self.exts.iter().find(|e| e.0 == oid).map(|e| e.1)
    }
    /// A Fulcio extension as text: numbers up to 6 are the raw text, the later ones a DER UTF8String.
    fn fulcio(&self, n: u8) -> Option<String> {
        let mut oid = OID_FULCIO.to_vec();
        oid.push(n);
        let v = self.ext(&oid)?;
        if n <= 6 {
            return String::from_utf8(v.to_vec()).ok();
        }
        let (t, rest) = tlv(v)?;
        (t.tag == 0x0C && rest.is_empty()).then(|| String::from_utf8(t.body.to_vec()).ok()).flatten()
    }
    /// The URIs of the subject alternative name.
    fn san_uris(&self) -> Vec<String> {
        let Some(v) = self.ext(OID_SAN) else { return vec![] };
        let Some((seq, _)) = tlv(v) else { return vec![] };
        items(seq.body).unwrap_or_default().iter().filter(|g| g.tag == 0x86).filter_map(|g| String::from_utf8(g.body.to_vec()).ok()).collect()
    }
    fn code_signing(&self) -> bool {
        let Some(v) = self.ext(OID_EKU) else { return false };
        let Some((seq, _)) = tlv(v) else { return false };
        items(seq.body).unwrap_or_default().iter().any(|o| o.tag == 0x06 && o.body == OID_CODE_SIGNING)
    }
    /// Was this certificate signed by `issuer`? Only the algorithm the public-good CA uses is accepted.
    fn signed_by(&self, issuer: &Key) -> bool {
        self.sig_alg == OID_ECDSA_SHA384 && issuer.curve == Curve::P384 && ecdsa(issuer, self.tbs.raw, self.sig)
    }
}

/// The certificate timestamp embedded in the leaf, checked as RFC 6962 section 3.2 says for a precertificate entry: the log signs the
/// hash of the issuer's key and the TBSCertificate WITHOUT this extension. `ct`: (log id, key) of the logs of the trusted root.
fn sct_ok(leaf: &Cert<'_>, issuer: &Key, ct: &[(Vec<u8>, Key)]) -> Option<()> {
    let (inner, rest) = tlv(leaf.ext(OID_SCT)?)?;
    if inner.tag != 0x04 || !rest.is_empty() {
        return None;
    }
    let l = inner.body;
    let u16at = |i: usize| -> Option<usize> { Some(usize::from(*l.get(i)?) << 8 | usize::from(*l.get(i + 1)?)) };
    let (list_len, sct_len) = (u16at(0)?, u16at(2)?);
    let s = l.get(4..4 + sct_len)?;
    if list_len != l.len() - 2 || s.first() != Some(&0) {
        return None; // one timestamp, version 1
    }
    let (log_id, ts) = (s.get(1..33)?, s.get(33..41)?);
    let ext_len = usize::from(*s.get(41)?) << 8 | usize::from(*s.get(42)?);
    let exts = s.get(43..43 + ext_len)?;
    let p = 43 + ext_len;
    if s.get(p..p + 2)? != [4, 3] {
        return None; // SHA-256 with ECDSA
    }
    let sig_len = usize::from(*s.get(p + 2)?) << 8 | usize::from(*s.get(p + 3)?);
    let sig = s.get(p + 4..p + 4 + sig_len)?;
    if p + 4 + sig_len != s.len() {
        return None;
    }
    let key = &ct.iter().find(|(id, _)| id == log_id)?.1;
    // the TBSCertificate again, with the extension list rebuilt without the timestamp
    let kept: Vec<u8> = leaf.exts.iter().filter(|e| e.0 != OID_SCT).flat_map(|e| e.2.iter().copied()).collect();
    let mut tbs = Vec::new();
    for f in &leaf.fields {
        if f.tag == 0xA3 {
            tbs.extend(enc(0xA3, &enc(0x30, &kept)));
        } else {
            tbs.extend_from_slice(f.raw);
        }
    }
    let tbs = enc(0x30, &tbs);
    let mut m = vec![0u8, 0u8];
    m.extend_from_slice(ts);
    m.extend_from_slice(&[0, 1]);
    m.extend_from_slice(&sha256(&[&issuer.spki]));
    m.extend_from_slice(&(tbs.len() as u32).to_be_bytes()[1..]);
    m.extend_from_slice(&tbs);
    m.extend_from_slice(&(ext_len as u16).to_be_bytes());
    m.extend_from_slice(exts);
    (key.curve == Curve::P256 && ecdsa(key, &m, sig)).then_some(())
}

// ---------------------------------------------------------------- the trusted root

/// What is taken from `trusted_root.json`: the newest Fulcio chain, the Rekor v1 key and the certificate transparency keys.
pub struct Root {
    intermediate: Vec<u8>,
    root: Vec<u8>,
    rekor: Key,
    rekor_id: Vec<u8>,
    ct: Vec<(Vec<u8>, Key)>,
}

impl Root {
    /// The copy compiled into the program.
    pub fn embedded() -> Result<Root, String> {
        Root::parse(ROOT_JSON)
    }

    pub fn parse(text: &str) -> Result<Root, String> {
        let bad = |w: &str| format!("the trusted root is not readable ({w})");
        let v: Value = serde_json::from_str(text).map_err(|_| bad("JSON"))?;
        let raw = |x: &Value| x["rawBytes"].as_str().and_then(b64);
        // the certificate authority without an end date, with its intermediate and its root
        let ca = v["certificateAuthorities"].as_array().and_then(|a| a.iter().find(|c| c["validFor"]["end"].is_null() && c["certChain"]["certificates"].as_array().is_some_and(|x| x.len() == 2))).ok_or_else(|| bad("certificate authority"))?;
        let chain = &ca["certChain"]["certificates"];
        let (intermediate, root) = (raw(&chain[0]).ok_or_else(|| bad("intermediate"))?, raw(&chain[1]).ok_or_else(|| bad("root"))?);
        let log = v["tlogs"].as_array().and_then(|a| a.iter().find(|t| t["publicKey"]["keyDetails"] == "PKIX_ECDSA_P256_SHA_256" && t["publicKey"]["validFor"]["end"].is_null())).ok_or_else(|| bad("log"))?;
        let rekor = raw(&log["publicKey"]).and_then(|d| key_from_spki_der(&d)).ok_or_else(|| bad("log key"))?;
        let rekor_id = log["logId"]["keyId"].as_str().and_then(b64).ok_or_else(|| bad("log id"))?;
        if rekor_id != sha256(&[&rekor.spki]) {
            return Err(bad("log id is not the hash of the log key"));
        }
        let mut ct = Vec::new();
        for c in v["ctlogs"].as_array().ok_or_else(|| bad("certificate logs"))? {
            if let (Some(k), Some(id)) = (raw(&c["publicKey"]).and_then(|d| key_from_spki_der(&d)), c["logId"]["keyId"].as_str().and_then(b64)) {
                if id == sha256(&[&k.spki]) {
                    ct.push((id, k));
                }
            }
        }
        if ct.is_empty() {
            return Err(bad("no certificate log key"));
        }
        Ok(Root { intermediate, root, rekor, rekor_id, ct })
    }
}

// ---------------------------------------------------------------- the rules of this project

/// Who must have signed.
#[derive(Clone, Debug)]
pub struct Policy {
    /// the OIDC issuer of GitHub Actions
    pub issuer: String,
    /// the workflow file and the ref it ran from, exactly as in the certificate
    pub workflow: String,
    /// the source repository
    pub repository: String,
}

impl Policy {
    /// The files of Buriti: published by `publish-latest.yml` of the public repository, started from its main branch.
    pub fn buriti() -> Policy {
        Policy {
            issuer: "https://token.actions.githubusercontent.com".into(),
            workflow: "https://github.com/brunoPetrim/buriti-public/.github/workflows/publish-latest.yml@refs/heads/main".into(),
            repository: "https://github.com/brunoPetrim/buriti-public".into(),
        }
    }
}

/// What a verified bundle says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Verified {
    /// when the log took the entry (seconds since 1970)
    pub time: i64,
    pub workflow: String,
}

const STATEMENT: &str = "https://in-toto.io/Statement/v1";
const PROVENANCE: &str = "https://slsa.dev/provenance/v1";
const PAYLOAD_TYPE: &str = "application/vnd.in-toto+json";

/// Is `t` inside the validity of a certificate? Both ends count (a leaf is often logged in the second it starts).
fn inside(not_before: i64, not_after: i64, t: i64) -> bool {
    if plant(9) {
        return true;
    }
    not_before <= t && t <= not_after
}

/// Does the log entry (`dsse` 0.0.1) name this payload, this signature and this certificate?
fn entry_names(body: &Value, payload: &[u8], sig_b64: &str, leaf_der: &[u8]) -> bool {
    if plant(8) {
        return true;
    }
    let s = &body["spec"];
    let signer = s["signatures"].as_array().filter(|a| a.len() == 1).map(|a| &a[0]);
    let pem_der = signer.and_then(|x| x["verifier"].as_str()).and_then(b64).and_then(|pem| {
        let t = String::from_utf8(pem).ok()?;
        let inner: String = t.lines().filter(|l| !l.starts_with("-----")).collect();
        b64(&inner)
    });
    body["kind"] == "dsse"
        && body["apiVersion"] == "0.0.1"
        && s["payloadHash"]["algorithm"] == "sha256"
        && s["payloadHash"]["value"].as_str() == Some(hex(&sha256(&[payload])).as_str())
        && signer.and_then(|x| x["signature"].as_str()) == Some(sig_b64)
        && pem_der.as_deref() == Some(leaf_der)
}

/// Is the statement a build provenance that lists a file with this SHA-256 among its subjects?
fn statement_names(st: &Value, file_sha256: &str) -> Result<(), &'static str> {
    if !plant(13) && !(st["_type"] == STATEMENT && st["predicateType"] == PROVENANCE) {
        return Err("the statement is not a build provenance");
    }
    let want = file_sha256.to_ascii_lowercase();
    let named = st["subject"].as_array().is_some_and(|a| a.iter().any(|s| s["digest"]["sha256"].as_str() == Some(want.as_str())));
    if !plant(4) && !(want.len() == 64 && want.bytes().all(|b| b.is_ascii_hexdigit()) && named) {
        return Err("the statement does not name this file");
    }
    Ok(())
}

/// The root hash that an inclusion proof gives for a leaf (RFC 9162, section 2.1.3.2). `None` when the proof has the wrong length.
fn proof_root(leaf: [u8; 32], index: u64, size: u64, hashes: &[[u8; 32]]) -> Option<[u8; 32]> {
    if index >= size {
        return None;
    }
    let (mut f, mut s, mut r) = (index, size - 1, leaf);
    for p in hashes {
        if s == 0 {
            return None;
        }
        if f & 1 == 1 || f == s {
            r = sha256(&[&[1], p, &r]);
            if f & 1 == 0 {
                while f != 0 && f & 1 == 0 {
                    f >>= 1;
                    s >>= 1;
                }
            }
        } else {
            r = sha256(&[&[1], &r, p]);
        }
        f >>= 1;
        s >>= 1;
    }
    (s == 0).then_some(r)
}

/// Verify one bundle for the file whose SHA-256 is `file_sha256` (64 hex digits). The error is one plain English sentence.
pub fn verify(bundle: &str, file_sha256: &str, policy: &Policy, root: &Root) -> Result<Verified, String> {
    let no = |why: &str| -> String { format!("the proof of origin was refused: {why}") };
    let v: Value = serde_json::from_str(bundle).map_err(|_| no("it is not JSON"))?;
    if v["mediaType"] != "application/vnd.dev.sigstore.bundle.v0.3+json" {
        return Err(no("unknown kind of bundle"));
    }
    let vm = &v["verificationMaterial"];
    let leaf_der = vm["certificate"]["rawBytes"].as_str().and_then(b64).ok_or_else(|| no("no certificate"))?;
    let leaf = cert(&leaf_der).ok_or_else(|| no("the certificate cannot be read"))?;
    let inter = cert(&root.intermediate).ok_or_else(|| no("the trusted intermediate certificate cannot be read"))?;
    let top = cert(&root.root).ok_or_else(|| no("the trusted root certificate cannot be read"))?;

    // 2. the certificate timestamp
    if !plant(12) && sct_ok(&leaf, &inter.key, &root.ct).is_none() {
        return Err(no("the certificate timestamp of the certificate log does not verify"));
    }
    // 3. the chain
    if !plant(1) && !(leaf.key.curve == Curve::P256 && leaf.signed_by(&inter.key) && leaf.code_signing()) {
        return Err(no("the certificate was not issued by the Sigstore certificate authority"));
    }
    if !plant(2) && !(inter.signed_by(&top.key) && top.signed_by(&top.key)) {
        return Err(no("the intermediate certificate does not lead to the trusted root"));
    }
    // 4. who asked for the certificate
    if !plant(11) && leaf.fulcio(8).as_deref() != Some(policy.issuer.as_str()) {
        return Err(no("the certificate was not issued for GitHub Actions"));
    }
    let sans = leaf.san_uris();
    if !plant(10) && !(sans.len() == 1 && sans[0] == policy.workflow) {
        return Err(no("the certificate names another workflow"));
    }
    if !plant(14) && leaf.fulcio(12).as_deref() != Some(policy.repository.as_str()) {
        return Err(no("the certificate names another repository"));
    }

    // 5. the envelope
    let env = &v["dsseEnvelope"];
    let payload = env["payload"].as_str().and_then(b64).ok_or_else(|| no("no statement"))?;
    let sigs = env["signatures"].as_array().filter(|a| a.len() == 1).ok_or_else(|| no("not exactly one signature"))?;
    let sig_b64 = sigs[0]["sig"].as_str().ok_or_else(|| no("no signature"))?;
    let sig = b64(sig_b64).ok_or_else(|| no("the signature cannot be read"))?;
    if env["payloadType"] != PAYLOAD_TYPE {
        return Err(no("the statement is of another type"));
    }
    let mut pae = format!("DSSEv1 {} {PAYLOAD_TYPE} {} ", PAYLOAD_TYPE.len(), payload.len()).into_bytes();
    pae.extend_from_slice(&payload);
    if !plant(3) && !ecdsa(&leaf.key, &pae, &sig) {
        return Err(no("the signature of the statement does not verify"));
    }
    // 6. the statement
    let st: Value = serde_json::from_slice(&payload).map_err(|_| no("the statement is not JSON"))?;
    statement_names(&st, file_sha256).map_err(no)?;

    // 7. the log entry
    let entries = vm["tlogEntries"].as_array().filter(|a| a.len() == 1).ok_or_else(|| no("not exactly one log entry"))?;
    let e = &entries[0];
    let num = |x: &Value| -> Option<u64> { x.as_str().and_then(|s| s.parse().ok()).or_else(|| x.as_u64()) };
    let body_b64 = e["canonicalizedBody"].as_str().ok_or_else(|| no("no log entry body"))?;
    let body_bytes = b64(body_b64).ok_or_else(|| no("the log entry body cannot be read"))?;
    let body: Value = serde_json::from_slice(&body_bytes).map_err(|_| no("the log entry body is not JSON"))?;
    if e["kindVersion"]["kind"] != "dsse" || e["kindVersion"]["version"] != "0.0.1" {
        return Err(no("unknown kind of log entry"));
    }
    if !entry_names(&body, &payload, sig_b64, leaf.der) {
        return Err(no("the log entry is about another signature"));
    }
    // 8. the signed entry timestamp
    let log_id = e["logId"]["keyId"].as_str().and_then(b64).ok_or_else(|| no("no log id"))?;
    let (index, time) = (num(&e["logIndex"]).ok_or_else(|| no("no log index"))?, num(&e["integratedTime"]).ok_or_else(|| no("no time in the log entry"))?);
    if log_id != root.rekor_id {
        return Err(no("the entry is from a log this program does not know"));
    }
    let set = e["inclusionPromise"]["signedEntryTimestamp"].as_str().and_then(b64).ok_or_else(|| no("the log did not sign the time of the entry"))?;
    let signed = format!("{{\"body\":\"{body_b64}\",\"integratedTime\":{time},\"logID\":\"{}\",\"logIndex\":{index}}}", hex(&log_id));
    if !plant(5) && !ecdsa(&root.rekor, signed.as_bytes(), &set) {
        return Err(no("the signature of the log over the entry does not verify"));
    }
    // 9. the inclusion proof and its checkpoint
    let pr = &e["inclusionProof"];
    let h32 = |x: &Value| -> Option<[u8; 32]> { x.as_str().and_then(b64).and_then(|b| b.try_into().ok()) };
    let hashes: Option<Vec<[u8; 32]>> = pr["hashes"].as_array().map(|a| a.iter().map(&h32).collect()).unwrap_or(None);
    let (hashes, root_hash) = (hashes.ok_or_else(|| no("no inclusion proof"))?, h32(&pr["rootHash"]).ok_or_else(|| no("no root hash"))?);
    let (p_index, size) = (num(&pr["logIndex"]).ok_or_else(|| no("no index in the proof"))?, num(&pr["treeSize"]).ok_or_else(|| no("no tree size"))?);
    if !plant(6) && proof_root(sha256(&[&[0], &body_bytes]), p_index, size, &hashes) != Some(root_hash) {
        return Err(no("the inclusion proof does not lead to the root of the log"));
    }
    let note = pr["checkpoint"]["envelope"].as_str().ok_or_else(|| no("no checkpoint"))?;
    if !plant(7) && !checkpoint_ok(note, size, &root_hash, &root.rekor, &root.rekor_id) {
        return Err(no("the checkpoint of the log does not verify"));
    }
    // 10. the time
    let t = i64::try_from(time).map_err(|_| no("the time of the log entry is not a time"))?;
    if !(inside(leaf.not_before, leaf.not_after, t) && inside(inter.not_before, inter.not_after, t) && inside(top.not_before, top.not_after, t)) {
        return Err(no("the certificate was not valid when the log took the entry"));
    }
    Ok(Verified { time: t, workflow: sans.into_iter().next().unwrap_or_default() })
}

/// The signed note of the log: origin, tree size, root hash, a blank line, then `— name base64(key hint, signature)`.
fn checkpoint_ok(note: &str, size: u64, root_hash: &[u8; 32], key: &Key, log_id: &[u8]) -> bool {
    let Some((text, sigs)) = note.split_once("\n\n") else { return false };
    let mut lines = text.lines();
    let (Some(_origin), Some(n), Some(h), None) = (lines.next(), lines.next(), lines.next(), lines.next()) else { return false };
    if n.parse::<u64>().ok() != Some(size) || b64(h).as_deref() != Some(&root_hash[..]) {
        return false;
    }
    let signed = format!("{text}\n");
    sigs.lines().any(|l| {
        let Some(rest) = l.strip_prefix("\u{2014} ") else { return false };
        let Some(raw) = rest.rsplit(' ').next().and_then(b64) else { return false };
        raw.len() > 4 && raw[..4] == log_id[..4] && ecdsa(key, signed.as_bytes(), &raw[4..])
    })
}

/// The first bundle of a file of bundles (one JSON document per line, as the attesting action writes it) that verifies for this file.
/// The error is the one of the last bundle tried.
pub fn verify_any(bundles: &str, file_sha256: &str, policy: &Policy, root: &Root) -> Result<Verified, String> {
    let mut last = "the proof of origin was refused: the file of proofs is empty".to_string();
    for line in bundles.lines().map(str::trim).filter(|l| !l.is_empty()).take(32) {
        match verify(line, file_sha256, policy, root) {
            Ok(v) => return Ok(v),
            Err(e) => last = e,
        }
    }
    Err(last)
}

#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

/// Planted bugs (tests only), one check left out each: 1 leaf signed by the CA, 2 intermediate signed by the root, 3 the signature of
/// the statement, 4 the file among the subjects, 5 the signed entry timestamp, 6 the inclusion proof, 7 the checkpoint, 8 the entry
/// names this signature, 9 the time inside the validity, 10 the workflow, 11 the issuer, 12 the certificate timestamp, 13 the kind of
/// statement, 14 the repository.
#[cfg(test)]
fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A73_ATT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(test)]
#[path = "attest_tests.rs"]
mod tests;
