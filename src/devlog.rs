//! What may enter the developer screen's log (A18-DEVSCREEN): one cleaning step, run where the line is made, and the level of a line.
//!
//! The log is in memory only (`devpanel.rs`), but it is shown on screen and copied by a button, so a line must never carry the
//! session token, the API key, the network PIN, a prompt, an answer or the folders of the user. The cleaning reuses the redaction of
//! the "Report this problem" feature (`report::redact`: exact secrets, `key=value` secrets, e-mails, URLs, home folders, absolute
//! paths, user and host names, IPs, opaque strings) and adds what a log needs: the query string of a request path is dropped, one
//! line, no control characters, bounded length.

use std::sync::Mutex;

use crate::report::{redact, Private};

/// Longest line kept, in characters.
pub const LINE_MAX: usize = 300;

static PRIVATE: Mutex<Option<Private>> = Mutex::new(None);

fn private() -> std::sync::MutexGuard<'static, Option<Private>> {
    PRIVATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Called once at boot with the secrets that exist then (session token, API key) and the folders of the data.
pub fn init(secrets: Vec<String>, dirs: Vec<String>) {
    *private() = Some(Private::from_env(secrets, dirs));
}

/// A secret born later (a new API key): added to the list.
pub fn add_secret(secret: &str) {
    if secret.len() < 4 {
        return;
    }
    let mut g = private();
    let p = g.get_or_insert_with(|| Private::from_env(vec![], vec![]));
    if !p.secrets.iter().any(|s| s == secret) {
        p.secrets.push(secret.to_string());
    }
}

/// Planted defects for the tests (`BURITI_PLANT_A18_DEV=<n>`), always false outside tests.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A18_DEV").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// The cleaning with an explicit list of private values (the tests use this one; the log uses [`clean`]).
pub fn clean_with(text: &str, p: &Private) -> String {
    // one line first: a newline could hide the rest of a secret from the line rules
    let flat: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
    let s = if plant(1) { flat } else { redact(&flat, p) };
    // a query string never stays (`/v1/models?key=...`): cut at the first `?` of a token that starts with `/`
    let s = if plant(2) { s } else { drop_queries(&s) };
    s.chars().take(LINE_MAX).collect()
}

/// The cleaning with the secrets of this process: the token and the key given to [`init`], the PIN of the network access now.
pub fn clean(text: &str) -> String {
    clean_with_pin(text, crate::lan::current_pin())
}

/// [`clean`] with the PIN given (the tests use this one, so they do not touch the process-wide network state).
pub fn clean_with_pin(text: &str, pin: Option<String>) -> String {
    let mut p = private().clone().unwrap_or_default();
    if p.names.is_empty() && p.dirs.is_empty() {
        p = Private::from_env(p.secrets, vec![]);
    }
    if !plant(3) {
        if let Some(pin) = pin {
            p.secrets.push(pin);
        }
    }
    clean_with(text, &p)
}

fn drop_queries(s: &str) -> String {
    s.split(' ')
        .map(|w| match (w.starts_with('/'), w.find('?')) {
            (true, Some(i)) => &w[..i],
            _ => w,
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// `info`, `warn` or `error`, from what the line says: an HTTP status of a request line (`GET /v1/x 503 12 ms`), or the marker of the
/// event (`[error]`, `failed`).
pub fn level_of(text: &str) -> &'static str {
    let words: Vec<&str> = text.split(' ').collect();
    // request line: METHOD /path STATUS N ms
    if words.len() >= 4 && words[1].starts_with('/') {
        if let Ok(code) = words[2].parse::<u16>() {
            return if code >= 500 {
                "error"
            } else if code >= 400 {
                "warn"
            } else {
                "info"
            };
        }
    }
    let low = text.to_ascii_lowercase();
    if low.contains("[error]") || low.contains("error:") || low.contains(" failed") || low.contains("panic") {
        "error"
    } else if low.contains("[warn]") || low.contains("warning") || low.contains("refused") {
        "warn"
    } else {
        "info"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p() -> Private {
        Private { secrets: vec!["tok-0123456789abcdef".into(), "key-secret-xyz".into(), "482913".into()], dirs: vec![], names: vec![] }
    }

    #[test]
    fn secrets_are_redacted_in_a_line() {
        let c = clean_with("GET /v1/models/tok-0123456789abcdef 200 3 ms", &p());
        assert!(!c.contains("tok-0123456789abcdef"), "{c}");
        let c = clean_with("auth key-secret-xyz and pin 482913 seen", &p());
        assert!(!c.contains("key-secret-xyz") && !c.contains("482913"), "{c}");
        // a secret split by a newline does not hide from the rules: the line is flattened first
        let c = clean_with("x\ny key-secret-xyz\r\nz", &p());
        assert!(!c.contains("key-secret-xyz") && !c.contains('\n') && !c.contains('\r'), "{c}");
        // a `key=value` secret that is not in the list is still cut
        let c = clean_with("GET /x token=abcdef1234567890abcdef1234567890 200 1 ms", &p());
        assert!(!c.contains("abcdef1234567890abcdef1234567890"), "{c}");
        // a `Bearer` value
        let c = clean_with("header Bearer sk-abcdefghijklmnopqrstuvwxyz0123456789", &p());
        assert!(!c.contains("sk-abcdefghijklmnopqrstuvwxyz0123456789"), "{c}");
    }

    #[test]
    fn paths_and_queries_do_not_stay() {
        let c = clean_with(&["loaded C:", r"\Users\maria\Documents\contract private.pdf ok"].concat(), &p());
        assert!(!c.contains("maria") && !c.contains("Documents"), "{c}");
        let c = clean_with("GET /v1/models?api_key=zzz-not-listed-value 200 1 ms", &p());
        assert!(!c.contains('?') && !c.contains("zzz-not-listed-value"), "{c}");
        assert!(c.starts_with("GET /v1/models 200"), "{c}");
    }

    #[test]
    fn a_line_is_bounded_and_flat() {
        let c = clean_with(&"a b ".repeat(500), &p());
        assert!(c.chars().count() <= LINE_MAX);
    }

    #[test]
    fn the_global_cleaning_knows_the_added_secret_and_the_pin() {
        add_secret("a18-global-secret-value-1");
        let c = clean("line with a18-global-secret-value-1 inside");
        assert!(!c.contains("a18-global-secret-value-1"), "{c}");
        // the PIN of the network access, whatever it is now
        let c = clean_with_pin("device paired with 731904 now", Some("731904".into()));
        assert!(!c.contains("731904"), "{c}");
    }

    #[test]
    fn levels() {
        assert_eq!(level_of("GET /v1/models 200 3 ms"), "info");
        assert_eq!(level_of("POST /v1/chat/completions 404 3 ms"), "warn");
        assert_eq!(level_of("POST /v1/chat/completions 503 3 ms"), "error");
        assert_eq!(level_of("[engine] load failed: out of memory"), "error");
        assert_eq!(level_of("[imagegen] a request was refused by the text rules"), "warn");
        assert_eq!(level_of("[idle] model unloaded after 300 s"), "info");
    }
}
