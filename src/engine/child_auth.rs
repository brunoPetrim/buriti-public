//! The secret and the port of a llama-server child (security review of 2026-12-22, NET-02 / SUP-01).
//!
//! Before this, the llama-server child listened on a fixed, predictable port (8081) with no key: any web page of the owner's browser
//! (or any local program) could talk to it and bypass the `/v1` key and the `Host` check of Buriti. Now every start gets
//! * a RANDOM free loopback port (bind port 0, read the number, release it), and
//! * a RANDOM secret passed as `--api-key` (32 random bytes in hex, memory only, never written to disk, never logged: it is added to the
//!   developer-log redaction at once),
//! and every request Buriti itself makes to the child goes through [`authed`], so none is missed.
//! `engine_port` in the settings stays as a (now unused) preference so the settings file keeps loading.

use std::ffi::OsString;

/// Planted defects for the tests (`BURITI_PLANT_A39_ENG=<n>`), always false outside tests. Ids of this family:
/// 1 `authed` leaves the header out; 2 the secret is a constant; 3 the port is the old fixed one; 4 the start leaves `--api-key` out;
/// 5 `--api-key` and its value come in the wrong order; 6, 7, 8 are in `integrity.rs`; 9 is in `download.rs`; 10 and 11 are in `history.rs`.
#[cfg(test)]
pub fn a39_plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A39_ENG").ok().and_then(|v| v.trim().parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub fn a39_plant(_n: u32) -> bool {
    false
}

/// The port the child used to have on every start (the default `engine_port`).
pub const OLD_FIXED_PORT: u16 = 8081;

/// A new secret for one start of a child: 64 hex characters from the system's random source. Added to the developer-log redaction.
pub fn new_secret() -> Result<String, String> {
    if a39_plant(2) {
        return Ok("0".repeat(64));
    }
    let mut raw = [0u8; 32];
    getrandom::fill(&mut raw).map_err(|e| format!("no source of randomness: {e}"))?;
    let secret: String = raw.iter().map(|b| format!("{b:02x}")).collect();
    crate::devlog::add_secret(&secret);
    Ok(secret)
}

/// A free loopback port chosen by the system (port 0, read, released). Another process could take it before the child binds it: the
/// child would then fail to start and say so in its log, and the next start picks another.
pub fn random_port() -> Result<u16, String> {
    if a39_plant(3) {
        return Ok(OLD_FIXED_PORT);
    }
    std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).map_err(|e| format!("no free local port: {e}"))
}

/// `--api-key <secret>`: the only way llama-server is asked to require a key (a long-standing option; no other new flag is used).
pub fn key_args(secret: &str) -> Vec<OsString> {
    if a39_plant(5) {
        return vec![secret.into(), "--api-key".into()];
    }
    vec!["--api-key".into(), secret.into()]
}

/// The value of the `Authorization` header for `secret`.
pub fn bearer(secret: &str) -> String {
    format!("Bearer {secret}")
}

/// Adds `Authorization: Bearer <secret>` to a request to the child. The ONE place where the header is made.
pub fn authed(rb: reqwest::RequestBuilder, secret: &str) -> reqwest::RequestBuilder {
    if a39_plant(1) {
        return rb;
    }
    rb.header(reqwest::header::AUTHORIZATION, bearer(secret))
}

#[cfg(test)]
#[path = "child_auth_tests.rs"]
pub(crate) mod child_auth_tests;
