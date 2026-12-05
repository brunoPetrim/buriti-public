//! Why did the llama.cpp package exit before it was ready (D160)?
//!
//! `engine.log` holds the real reason (`E llama_init_from_model: model does not support different K ... cache types`). When the
//! child has exited, `exit_error` reads the TAIL of that file (bounded), picks the error line, cleans it (timestamp, ANSI, private
//! paths and names through `report::redact`, the one redaction of the project) and answers a coded error:
//! a known reason becomes an actionable hint, anything else shows the cleaned line, and with no usable line the old
//! `err_engine_exit` stays.

use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::errcode::coded;
use crate::report::{redact, Private};

/// Only this much of the end of the log is read (the file may be huge).
const TAIL_BYTES: u64 = 64 * 1024;
/// Longest reason shown, after cleaning.
const REASON_MAX: usize = 200;

/// Generic wrapper lines that llama.cpp prints AFTER the specific reason; they are used only when nothing else is there.
const GENERIC: [&str; 4] = ["exiting due to model loading error", "failed to load model", "failed to create context with model", "failed to initialize the context"];

/// Known reasons -> `(all of these words, code, English text)`. Words are lower case; the first row that matches the LATEST line wins.
const KNOWN: [(&[&str], &str, &str); 3] = [
    (&["does not support different k", "cache types"], "err_engine_cache_types", "This model needs the K and V cache types to be the same: set both to the same value in Settings > llama.cpp options"),
    (&["check_tensor_dims", "not found"], "err_engine_unsupported_file", "This llama.cpp package could not load this file (it may need a newer llama.cpp)"),
    (&["unknown model architecture"], "err_engine_unsupported_file", "This llama.cpp package could not load this file (it may need a newer llama.cpp)"),
];

/// The last bytes of the file as text, or None when the file is missing or unreadable (then the caller behaves as before).
fn read_tail(path: &Path) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let start = len.saturating_sub(TAIL_BYTES);
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::with_capacity((len - start) as usize);
    f.take(TAIL_BYTES).read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    // a cut in the middle of a line: drop the partial first line
    if start > 0 {
        return Some(text.split_once('\n').map(|(_, rest)| rest.to_string()).unwrap_or_default());
    }
    Some(text)
}

/// Removes ANSI escape sequences and other control characters.
fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if ('@'..='~').contains(&d) {
                        break;
                    }
                }
            }
        } else if c == '\t' || !c.is_control() {
            out.push(c);
        }
    }
    out
}

/// `Some(text)` when the line is an error line: llama.cpp's level letter `E` after the timestamp
/// (`0.02.388.274 E llama_init_from_model: ...`), or a line that starts with `error`. The timestamp and level are removed.
fn error_text(line: &str) -> Option<String> {
    let line = strip_ansi(line);
    let t = line.trim();
    let mut parts = t.splitn(3, ' ');
    let (a, b, rest) = (parts.next()?, parts.next(), parts.next());
    let stamp = a.len() >= 3 && a.contains('.') && a.chars().all(|c| c.is_ascii_digit() || c == '.');
    if stamp && b == Some("E") {
        return Some(rest.unwrap_or("").trim().to_string()).filter(|s| !s.is_empty());
    }
    if t.to_lowercase().starts_with("error") {
        return Some(t.to_string());
    }
    None
}

/// The error line that explains the exit: a known reason (the latest one), else the last error line that is not a generic wrapper,
/// else the last error line. `None` when the tail has no error line.
pub fn pick_reason(tail: &str) -> Option<String> {
    let errors: Vec<String> = tail.lines().filter_map(error_text).collect();
    for line in errors.iter().rev() {
        let low = line.to_lowercase();
        if KNOWN.iter().any(|(words, _, _)| words.iter().all(|w| low.contains(w))) {
            return Some(line.clone());
        }
    }
    errors.iter().rev().find(|l| {
        let low = l.to_lowercase();
        !GENERIC.iter().any(|g| low.contains(g))
    }).or(errors.last()).cloned()
}

/// Cleans a line for the screen: private paths and names out (the report module's redaction), capped.
pub fn clean(line: &str, p: &Private) -> String {
    let red = redact(line, p);
    let one: String = red.split_whitespace().collect::<Vec<_>>().join(" ");
    if one.chars().count() > REASON_MAX {
        let cut: String = one.chars().take(REASON_MAX - 3).collect();
        format!("{cut}...")
    } else {
        one
    }
}

/// The coded error for a child that exited with `code` (the text of `ExitStatus`, e.g. `exit code: 1`).
pub fn exit_error(code: &str, log: &Path, p: &Private) -> String {
    let fallback = || coded("err_engine_exit", &[code], format!("The engine exited ({code}). See engine.log"));
    let Some(raw) = read_tail(log).as_deref().and_then(pick_reason) else { return fallback() };
    let low = raw.to_lowercase();
    if let Some((_, c, en)) = KNOWN.iter().find(|(words, _, _)| words.iter().all(|w| low.contains(w))) {
        return coded(c, &[], *en);
    }
    let reason = clean(&raw, p);
    if reason.is_empty() {
        return fallback();
    }
    coded("err_engine_exit_reason", &[code, &reason], format!("The engine exited ({code}): {reason}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errcode::parse;

    fn priv_() -> Private {
        Private { secrets: vec![], dirs: vec![concat!("C:\\Us", "ers\\maria").into()], names: vec!["maria".into()] }
    }

    fn log_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("buriti-exit-reason-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    const KV: &str = "0.00.012.100 I build: 1234\n0.02.388.274 E llama_init_from_model: model does not support different K (q8_0) and V (f16) cache types\n0.02.388.300 E common_init_from_params: failed to create context with model 'D:/models/kimi.gguf'\n0.02.388.400 E srv    load_model: failed to load model, 'D:/models/kimi.gguf'\n";

    #[test]
    fn kv_cache_case_becomes_the_hint_even_though_wrapper_lines_come_after() {
        let p = log_file("kv.log", KV.as_bytes());
        let (code, args, en) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert_eq!(code, "err_engine_cache_types");
        assert!(args.is_empty());
        assert!(en.contains("K and V cache types"));
    }

    /// Two known reasons in one log (an old run, then a new one): the LATEST wins, in both orders. Scanning oldest first would show
    /// the stale reason (found by planting that bug: the other tests did not catch it).
    #[test]
    fn with_two_known_reasons_the_latest_one_wins() {
        let arch = "0.01.000.000 E llama_model_load: error loading model: unknown model architecture: 'foo'\n";
        let kv = "0.02.388.274 E llama_init_from_model: model does not support different K (q8_0) and V (f16) cache types\n";
        let p = log_file("two1.log", format!("{arch}{kv}").as_bytes());
        assert_eq!(parse(&exit_error("exit code: 1", &p, &priv_())).unwrap().0, "err_engine_cache_types", "the newer reason (K/V) must win");
        let p = log_file("two2.log", format!("{kv}{arch}").as_bytes());
        assert_eq!(parse(&exit_error("exit code: 1", &p, &priv_())).unwrap().0, "err_engine_unsupported_file", "the newer reason (architecture) must win");
    }

    #[test]
    fn unknown_tensor_case_becomes_the_unsupported_file_hint() {
        let log = "0.01.000.000 E llama_model_load: error loading model: check_tensor_dims: tensor 'blk.12.nextn.hc_head_norm.weight' not found\n0.01.000.100 E llama_model_load_from_file_impl: failed to load model\n";
        let p = log_file("tensor.log", log.as_bytes());
        let (code, _, en) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert_eq!(code, "err_engine_unsupported_file");
        assert!(en.contains("newer llama.cpp"));
    }

    #[test]
    fn unknown_reason_shows_the_cleaned_last_line_with_the_exit_code() {
        let log = "0.01.000.000 E first: an old problem\n0.02.388.274 E llama_init_from_model: failed to create llama_context from model\n0.03 I done\n";
        let p = log_file("ctx.log", log.as_bytes());
        let (code, args, en) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert_eq!(code, "err_engine_exit_reason");
        assert_eq!(args, vec!["exit code: 1".to_string(), "llama_init_from_model: failed to create llama_context from model".to_string()]);
        assert_eq!(en, "The engine exited (exit code: 1): llama_init_from_model: failed to create llama_context from model");
    }

    #[test]
    fn last_error_wins_over_the_first() {
        let log = "0.01.000.000 E first: the early problem\n0.02.000.000 E second: the real last problem\n";
        assert_eq!(pick_reason(log).unwrap(), "second: the real last problem");
    }

    #[test]
    fn missing_file_and_no_error_line_keep_the_old_error() {
        let missing = std::env::temp_dir().join("buriti-exit-reason-none").join("nope.log");
        assert_eq!(parse(&exit_error("exit code: 1", &missing, &priv_())).unwrap().0, "err_engine_exit");
        let p = log_file("quiet.log", b"0.00.001.000 I all fine\n0.00.002.000 W just a warning\n");
        assert_eq!(parse(&exit_error("exit code: 3", &p, &priv_())).unwrap().0, "err_engine_exit");
        let empty = log_file("empty.log", b"");
        assert_eq!(parse(&exit_error("exit code: 3", &empty, &priv_())).unwrap().0, "err_engine_exit");
    }

    #[test]
    fn huge_file_reads_only_the_tail_and_finds_the_error_at_the_end() {
        let mut log = String::from("0.00.000.001 E ancient: error from the very beginning\n");
        let filler = "0.00.000.002 I some progress line that is long enough to fill the log quickly xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n";
        for _ in 0..(3 * 1024 * 1024 / filler.len()) {
            log.push_str(filler);
        }
        log.push_str("0.09.000.000 E llama_init_from_model: the final reason\n");
        let p = log_file("huge.log", log.as_bytes());
        assert!(log.len() > 3_000_000);
        let (code, args, _) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert_eq!(code, "err_engine_exit_reason");
        assert_eq!(args[1], "llama_init_from_model: the final reason");
        // the tail reader itself is bounded
        assert!(read_tail(&p).unwrap().len() as u64 <= TAIL_BYTES);
    }

    #[test]
    fn paths_and_user_names_never_appear() {
        let log = concat!("0.02.000.000 E llama_model_load: failed to open 'C:\\Us", "ers\\maria\\models\\secret-name\\model.gguf' as maria in /ho", "me/maria/x\n");
        let p = log_file("path.log", log.as_bytes());
        let (code, args, en) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert_eq!(code, "err_engine_exit_reason");
        for s in [&args[1], &en] {
            assert!(!s.contains("maria"), "{s}");
            assert!(!s.contains(concat!("Us", "ers")), "{s}");
            assert!(!s.contains("secret-name"), "{s}");
            assert!(!s.contains("home"), "{s}");
        }
        assert!(args[1].contains("<path>/model.gguf"), "{}", args[1]);
    }

    #[test]
    fn ansi_is_stripped_and_long_lines_are_capped() {
        let log = format!("\u{1b}[31m0.02.000.000 E x: bad \u{1b}[0m{}\n", "z".repeat(500));
        let p = log_file("ansi.log", log.as_bytes());
        let (_, args, _) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert!(!args[1].contains('\u{1b}') && !args[1].contains("[31m"), "{}", args[1]);
        assert!(args[1].starts_with("x: bad "));
        assert_eq!(args[1].chars().count(), REASON_MAX);
    }

    #[test]
    fn binary_garbage_and_non_utf8_bytes_do_not_panic_and_still_find_the_line() {
        let mut bytes: Vec<u8> = (0..4000u32).map(|i| (i * 31 % 256) as u8).collect();
        bytes.retain(|b| *b != b'\n');
        bytes.extend_from_slice(b"\n0.02.000.000 E load: bad byte \xff\xfe in text\n");
        let p = log_file("bin.log", &bytes);
        let (code, args, _) = parse(&exit_error("exit code: 1", &p, &priv_())).unwrap();
        assert_eq!(code, "err_engine_exit_reason");
        assert!(args[1].starts_with("load: bad byte "), "{}", args[1]);
        // pure garbage without any error line: the old error
        let g: Vec<u8> = (0..3000u32).map(|i| ((i * 7 + 3) % 251) as u8).filter(|b| *b != b'\n').collect();
        let p2 = log_file("garbage.log", &g);
        let _ = exit_error("exit code: 1", &p2, &priv_());
    }
}
