//! Small hardening helpers from the security review of 2026-12-22 (round a54): a memory cap for the reader child processes (PARSE-10),
//! a scrubbed or minimal environment for child processes (NET-02 / SUP), absolute paths for the Windows helper programs (SUP-13) and a
//! safe `.html` file for the recipe save step (NET-17).
//!
//! Nothing here adds a dependency: the memory watch uses `sysinfo`, which the program already has.

use std::path::PathBuf;
use std::time::{Duration, Instant};

/// Test-only planted defects of this round (`BURITI_PLANT_A54_SEC=<n>`). Always false outside tests.
///   1 header/first-byte timeout never applied        -> netguard::tests::a_slow_header_is_cut
///   2 connection cap ignored                          -> netguard::tests::the_cap_holds_and_releases
///   3 a streaming answer is cut by the header timer   -> netguard::tests::a_stream_longer_than_the_timeouts_is_not_cut
///   4 idle timeout never applied                      -> netguard::tests::an_idle_connection_is_closed
///   5 a closed connection keeps its slot              -> netguard::tests::the_cap_holds_and_releases
///   6 the end-of-header scan forgets what it saw      -> netguard::tests::the_end_of_the_header_is_found_across_reads
///   7 memory watch never fires                        -> hardening::tests::the_memory_watch_sees_a_big_process, pdf::tests::a_reader_over_its_memory_cap_is_killed
///   8 html result not escaped                         -> hardening::tests::html_pages_hold_text_only, recipes write_result test
///   9 the environment keeps secrets                   -> hardening::tests::secrets_are_scrubbed_and_the_minimum_stays
///  10 helper programs are looked up by bare name      -> hardening::tests::windows_helpers_have_absolute_paths
///  15 recipe .html written raw                      -> hardening::tests::a_recipe_result_saved_as_html_is_escaped
///  (lan.rs: 11 per-address lock off, 12 no back-off, 13 sessions never expire, 14 sessions are not renewed by use
///   -> lan::a54_tests; tools/plants.js table: the ids 1 to 15 above all run with the filter `a54`)
#[cfg(test)]
pub(crate) fn plant_a54(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A54_SEC").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant_a54(_n: u32) -> bool {
    false
}

/// Test-only planted defects of round a63 (`BURITI_PLANT_A63_SEC=<n>`). Always false outside tests. The list of the numbers is in
/// `tools/plants.js` (family `A63_SEC`) and in the module of each fix; every test that catches one has `a63` in its name.
#[cfg(test)]
pub(crate) fn plant_a63(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A63_SEC").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant_a63(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------------------------ memory cap of the reader children

/// Default cap of a reader child (PDF, DOCX, spreadsheet, image decoder, document search): 2 GiB of resident memory.
pub const DEFAULT_READER_MEM_MB: u64 = 2048;

/// The cap in bytes. `BURITI_READER_MEM_MB` changes it (environment only; values under 64 are ignored).
pub fn reader_mem_cap() -> u64 {
    let mb = std::env::var("BURITI_READER_MEM_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|n| *n >= 64).unwrap_or(DEFAULT_READER_MEM_MB);
    mb * 1024 * 1024
}

const MEM_POLL: Duration = Duration::from_millis(200);

/// Parent-side watchdog: asks the system how much memory the child holds (resident set, working set on Windows) at most every 200 ms.
/// There is no `setrlimit` or Job Object limit here on purpose: neither `libc` nor `windows-sys` is a dependency, and a hand-written
/// `extern` per system would be a bigger change than the review asked for. A child that allocates faster than the poll can overshoot the
/// cap by what it allocates in 200 ms; the 2 GiB default leaves room for that.
pub struct MemWatch {
    sys: sysinfo::System,
    pid: sysinfo::Pid,
    cap: u64,
    last: Option<Instant>,
}

impl MemWatch {
    pub fn new(pid: u32, cap: u64) -> Self {
        MemWatch { sys: sysinfo::System::new(), pid: sysinfo::Pid::from_u32(pid), cap, last: None }
    }

    /// Memory held by the process now (bytes), `None` when the system does not know the process (already gone).
    pub fn used(&mut self) -> Option<u64> {
        let pids = [self.pid];
        self.sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
        self.sys.process(self.pid).map(|p| p.memory())
    }

    /// `true` when the child holds more than the cap. Cheap to call in a loop: the system is asked at most every 200 ms.
    pub fn over_cap(&mut self) -> bool {
        if let Some(t) = self.last {
            if t.elapsed() < MEM_POLL {
                return false;
            }
        }
        self.last = Some(Instant::now());
        if plant_a54(7) {
            return false; // planted: the watch never fires
        }
        self.used().map(|m| m > self.cap).unwrap_or(false)
    }
}

// ------------------------------------------------------------------------------------------------ environment of child processes

/// A variable that probably holds a credential: never handed to `llama-server` (it needs none of them; its own key goes on the command line).
pub fn is_secret_name(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    if u.starts_with("BURITI_") {
        return false;
    }
    const PARTS: [&str; 9] = ["TOKEN", "SECRET", "PASSWORD", "PASSWD", "API_KEY", "APIKEY", "CREDENTIAL", "PRIVATE_KEY", "ACCESS_KEY"];
    const PREFIXES: [&str; 8] = ["AWS_", "AZURE_", "GITHUB_", "GH_", "HF_", "HUGGING", "OPENAI_", "ANTHROPIC_"];
    PARTS.iter().any(|p| u.contains(p)) || PREFIXES.iter().any(|p| u.starts_with(p)) || u == "SSH_AUTH_SOCK"
}

/// The variables a reader child (our own executable run again) may keep: what the operating system needs to start a process, the
/// language and time zone, and our own `BURITI_*` / `RAYON_*` / `RUST_*` switches. Everything else (tokens, proxies, keys) is dropped.
pub fn keep_for_reader(name: &str) -> bool {
    let u = name.to_ascii_uppercase();
    const EXACT: [&str; 14] = ["PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "TEMP", "TMP", "TMPDIR", "HOME", "USERPROFILE", "LANG", "TZ", "NUMBER_OF_PROCESSORS"];
    EXACT.contains(&u.as_str()) || ["LC_", "BURITI_", "RAYON_", "RUST_"].iter().any(|p| u.starts_with(p))
}

/// A reader child gets the minimal environment (`keep_for_reader`).
pub fn minimal_env_std(cmd: &mut std::process::Command) {
    if plant_a54(9) {
        return; // planted: the child inherits everything
    }
    cmd.env_clear();
    for (k, v) in std::env::vars_os() {
        if k.to_str().map(keep_for_reader).unwrap_or(false) {
            cmd.env(k, v);
        }
    }
}

/// `llama-server` keeps its environment except for the variables that look like credentials (GPU, library and locale settings stay).
pub fn scrub_secrets_tokio(cmd: &mut tokio::process::Command) {
    if plant_a54(9) {
        return;
    }
    for (k, _) in std::env::vars_os() {
        if k.to_str().map(is_secret_name).unwrap_or(false) {
            cmd.env_remove(k);
        }
    }
}

/// The same for a child started from a plain thread: the trainers, the importance matrix, the GPU checks (SUP-12). They run our own program,
/// which needs no credential of the user.
pub fn scrub_secrets_std(cmd: &mut std::process::Command) {
    if plant_a63(13) {
        return; // planted: the child inherits everything
    }
    for (k, _) in std::env::vars_os() {
        if k.to_str().map(is_secret_name).unwrap_or(false) {
            cmd.env_remove(k);
        }
    }
}

/// Windows: libraries are never searched in the current folder. A Buriti started from a folder of downloads would otherwise load a file
/// placed there with the name of a graphics library that this computer does not have. The children inherit the setting; each engine still
/// finds its own libraries, which sit beside its program. Returns whether the system accepted it (always `true` elsewhere).
pub fn no_library_from_the_current_folder() -> bool {
    if plant_a63(14) {
        return false;
    }
    #[cfg(windows)]
    {
        extern "system" {
            fn SetDllDirectoryW(path: *const u16) -> i32;
        }
        let empty = [0u16];
        // SAFETY: a NUL-terminated empty string, which is the documented way to take the current folder out of the search.
        unsafe { SetDllDirectoryW(empty.as_ptr()) != 0 }
    }
    #[cfg(not(windows))]
    {
        true
    }
}

// ------------------------------------------------------------------------------------------------ names of files

/// Is this one plain file name on every system (PARSE-06)? No drive or stream marker (`:`), no character that Windows refuses, no control
/// character, no space at an end, nothing hidden, and not the name of a Windows device (`NUL.gguf` is the null device there).
pub fn plain_file_name(name: &str) -> bool {
    if plant_a63(12) {
        return true; // planted: only the folder marks are looked at, as before
    }
    if name.is_empty() || name.starts_with(['.', ' ']) || name.ends_with(['.', ' ']) {
        return false;
    }
    if name.chars().any(|c| c.is_control() || matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|')) {
        return false;
    }
    let first = name.split('.').next().unwrap_or("").trim_end().to_ascii_lowercase();
    let numbered = first.strip_prefix("com").or_else(|| first.strip_prefix("lpt")).is_some_and(|d| d.len() == 1 && matches!(d.as_bytes()[0], b'1'..=b'9'));
    !(numbered || matches!(first.as_str(), "con" | "prn" | "aux" | "nul"))
}

// ------------------------------------------------------------------------------------------------ helper programs by absolute path

/// Where a Windows helper program lives: `<root>\System32\<name>`, `<root>\<name>`, and for the NVIDIA tool its own folder.
#[allow(dead_code)]
pub fn system_exe_candidates(root: &str, program_files: &str, name: &str) -> Vec<PathBuf> {
    let r = PathBuf::from(root);
    let mut v = vec![r.join("System32").join(name), r.join(name)];
    if name.to_ascii_lowercase().starts_with("nvidia") && !program_files.is_empty() {
        v.push(PathBuf::from(program_files).join("NVIDIA Corporation").join("NVSMI").join(name));
    }
    v
}

/// Windows: the absolute path of a helper program (`cmd.exe`, `explorer.exe`, `nvidia-smi.exe`), so that a file of the same name next to
/// our executable is never started instead (SUP-13). A path that does not exist makes `spawn` fail cleanly: no other place is searched.
#[cfg(windows)]
pub fn system_exe(name: &str) -> PathBuf {
    let root = std::env::var("SystemRoot").or_else(|_| std::env::var("windir")).unwrap_or_else(|_| "C:\\Windows".to_string());
    let pf = std::env::var("ProgramFiles").unwrap_or_default();
    if plant_a54(10) {
        return PathBuf::from(name);
    }
    let c = system_exe_candidates(&root, &pf, name);
    c.iter().find(|p| p.is_file()).cloned().unwrap_or_else(|| c[0].clone())
}

/// Other systems: `open` of macOS has a fixed place; the rest is looked up in `PATH` (its folder differs between distributions).
#[cfg(not(windows))]
pub fn system_exe(name: &str) -> PathBuf {
    if cfg!(target_os = "macos") && name == "open" {
        return PathBuf::from("/usr/bin/open");
    }
    PathBuf::from(name)
}

// ------------------------------------------------------------------------------------------------ recipe results saved as .html

/// Is this a file name that a browser would open as a page?
pub fn is_html_name(name: &str) -> bool {
    let l = name.to_ascii_lowercase();
    l.ends_with(".html") || l.ends_with(".htm")
}

pub fn html_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + s.len() / 8);
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' if !plant_a54(8) => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#39;"),
            c => o.push(c),
        }
    }
    o
}

/// A recipe result saved as `.html` is the text, escaped, inside a page that also forbids scripts and any load (NET-17): a model answer
/// shaped by a poisoned document can never run code when the owner opens the file.
pub fn html_page(text: &str) -> String {
    format!(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; style-src 'unsafe-inline'\"><title>Buriti result</title></head>\n<body><pre style=\"white-space:pre-wrap;font-family:inherit\">{}</pre></body></html>\n",
        html_escape(text)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_memory_watch_sees_a_big_process() {
        // this very test process holds more than 1 MiB and far less than 1 TiB
        let pid = std::process::id();
        let mut w = MemWatch::new(pid, 1024 * 1024);
        assert!(w.used().unwrap_or(0) > 1024 * 1024, "the system must report the memory of a live process");
        assert!(w.over_cap(), "a process above the cap must be reported");
        let mut w = MemWatch::new(pid, 1u64 << 40);
        assert!(!w.over_cap(), "a process under the cap must not be reported");
        // a process that does not exist is not "over"
        let mut w = MemWatch::new(u32::MAX - 7, 1);
        assert!(!w.over_cap());
    }

    /// A harmless long-lived program of the system: `ping` on Windows, `sleep` elsewhere (`secs` seconds).
    fn waiter(secs: u32) -> (PathBuf, Vec<String>) {
        #[cfg(windows)]
        {
            (system_exe("ping.exe"), vec!["-n".to_string(), (secs + 1).to_string(), "127.0.0.1".to_string()])
        }
        #[cfg(not(windows))]
        {
            (PathBuf::from("sleep"), vec![secs.to_string()])
        }
    }

    #[test]
    fn a_reader_over_its_memory_cap_is_killed() {
        // a child above its cap (1 byte: any process is above it) is killed at the first look, long before it would end by itself
        let (exe, args) = waiter(8);
        let args: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let t = Instant::now();
        let r = crate::pdf::run_isolated_mem(&exe, &args, b"", Duration::from_secs(30), 1 << 20, 1).expect("the child must start");
        assert!(t.elapsed() < Duration::from_secs(5), "killed at once, took {:?}", t.elapsed());
        match r {
            crate::pdf::ChildEnd::Exited { code: None, err, .. } => assert!(String::from_utf8_lossy(&err).contains("memory limit"), "{}", String::from_utf8_lossy(&err)),
            _ => panic!("a child over its memory cap must end as Exited with no code"),
        }
        // the same program with a roomy cap runs to its end and is not touched
        let (exe, args) = waiter(1);
        let args: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
        let r = crate::pdf::run_isolated_mem(&exe, &args, b"", Duration::from_secs(30), 1 << 20, 1u64 << 40).expect("the child must start");
        match r {
            crate::pdf::ChildEnd::Exited { code: Some(0), .. } => {}
            _ => panic!("a child under its cap must run to the end"),
        }
    }

    #[test]
    fn the_cap_has_a_default_and_a_floor() {
        // only the pure part: the default is 2 GiB when nothing is set, and a tiny value from the environment would be ignored
        assert_eq!(DEFAULT_READER_MEM_MB * 1024 * 1024, 2u64 << 30);
        assert!(reader_mem_cap() >= 64 * 1024 * 1024);
    }

    #[test]
    fn secrets_are_scrubbed_and_the_minimum_stays() {
        for n in ["HF_TOKEN", "GITHUB_PAT", "OPENAI_API_KEY", "my_secret", "AWS_ACCESS_KEY_ID", "HUGGINGFACE_HUB_TOKEN", "Db_Password", "SSH_AUTH_SOCK", "LLAMA_ARG_API_KEY"] {
            assert!(is_secret_name(n), "{n} must be scrubbed");
        }
        for n in ["PATH", "CUDA_VISIBLE_DEVICES", "GGML_VK_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "BURITI_KEY_FILE", "BURITI_HOME", "LANG", "SystemRoot"] {
            assert!(!is_secret_name(n), "{n} must stay");
        }
        for n in ["PATH", "SystemRoot", "TEMP", "BURITI_PLANT_A54_SEC", "RAYON_NUM_THREADS", "LC_ALL", "HOME"] {
            assert!(keep_for_reader(n), "{n} must reach a reader child");
        }
        for n in ["HF_TOKEN", "HTTPS_PROXY", "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "OPENAI_API_KEY", "USERNAME"] {
            assert!(!keep_for_reader(n), "{n} must not reach a reader child");
        }
        // the real command: a secret in our own environment does not reach the child (a process that prints its environment)
        std::env::set_var("BURITI_A54_FAKE_TOKEN_X", "kept-because-it-is-ours");
        std::env::set_var("A54_FAKE_PASSWORD_X", "must-not-leak");
        let mut cmd = std::process::Command::new("x");
        minimal_env_std(&mut cmd);
        let envs: Vec<(String, Option<String>)> = cmd.get_envs().map(|(k, v)| (k.to_string_lossy().into_owned(), v.map(|v| v.to_string_lossy().into_owned()))).collect();
        assert!(envs.iter().any(|(k, _)| k == "BURITI_A54_FAKE_TOKEN_X"), "our own switches stay");
        assert!(!envs.iter().any(|(k, _)| k == "A54_FAKE_PASSWORD_X"), "a foreign secret must be dropped");
        std::env::remove_var("BURITI_A54_FAKE_TOKEN_X");
        std::env::remove_var("A54_FAKE_PASSWORD_X");
    }

    #[test]
    fn a63_no_child_gets_a_credential_of_the_environment() {
        std::env::set_var("A63_FAKE_SECRET_X", "must-not-leak");
        let mut cmd = std::process::Command::new("x");
        scrub_secrets_std(&mut cmd);
        let removed = cmd.get_envs().any(|(k, v)| k == "A63_FAKE_SECRET_X" && v.is_none());
        std::env::remove_var("A63_FAKE_SECRET_X");
        assert!(removed, "a credential must be taken out of the child's environment");
        // and every place that starts a program uses one of the helpers
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        for f in [
            "gpu/bench.rs", "gpu/mod.rs", "grpo/child.rs", "imatrix/child.rs", "lora_child.rs", "search/llama_embed.rs", "gpu/fast.rs", "helpme/steps/child.rs", "helpme/steps/variants.rs", "whisper/mod.rs",
            "engine/llama_server.rs", "pdf.rs",
        ] {
            let text = std::fs::read_to_string(src.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
            let starts = text.matches("Command::new(exe)").count() + text.matches("Command::new(&t.exe)").count() + text.matches("Command::new(bin)").count() + text.matches("Command::new(&bin)").count();
            let cleaned = text.matches("hardening::scrub_secrets_").count() + text.matches("hardening::minimal_env_std").count();
            assert!(starts > 0 && cleaned >= starts, "{f}: {starts} programs started, {cleaned} environments cleaned");
        }
        // the servers that the battery starts hold a model in memory: they must end together with a program that was killed
        for f in ["helpme/steps/child.rs", "helpme/steps/variants.rs"] {
            let text = std::fs::read_to_string(src.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"));
            for call in ["child_guard::PARENT_ENV", "child_guard::before_spawn(", "child_guard::after_spawn("] {
                assert!(text.contains(call), "{f}: {call} is missing");
            }
        }
    }

    #[test]
    fn a63_the_current_folder_is_not_searched_for_libraries() {
        assert!(no_library_from_the_current_folder());
        #[cfg(target_os = "macos")]
        assert_eq!(system_exe("open"), PathBuf::from("/usr/bin/open"));
    }

    #[test]
    fn windows_helpers_have_absolute_paths() {
        let c = system_exe_candidates("C:\\Windows", "C:\\Program Files", "nvidia-smi.exe");
        assert_eq!(c.len(), 3);
        assert!(c.iter().all(|p| p.to_string_lossy().starts_with("C:\\")), "{c:?}");
        assert!(c[0].to_string_lossy().ends_with("nvidia-smi.exe") && c[0].to_string_lossy().contains("System32"));
        let c = system_exe_candidates("C:\\Windows", "C:\\Program Files", "cmd.exe");
        assert_eq!(c.len(), 2, "only the NVIDIA tool has a third place");
        #[cfg(windows)]
        {
            let p = system_exe("cmd.exe");
            assert!(p.is_absolute(), "{p:?}");
            assert!(p.to_string_lossy().to_ascii_lowercase().ends_with("cmd.exe"));
        }
    }

    #[test]
    fn a_recipe_result_saved_as_html_is_escaped() {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let dir = std::env::temp_dir().join(format!("buriti-a54-html-{}-{}", std::process::id(), nanos));
        std::fs::create_dir_all(&dir).unwrap();
        let w = crate::recipes::runner::write_result;
        let p = w(&dir, "out.html", "<script>alert(1)</script>", false, &[]).expect("an .html result is saved");
        let body = std::fs::read_to_string(&p).unwrap();
        assert!(!body.contains("<script"), "{body}");
        assert!(body.contains("&lt;script&gt;alert(1)&lt;/script&gt;"), "{body}");
        let p2 = w(&dir, "out.txt", "<b>x</b>", false, &[]).expect("a .txt result is saved");
        assert_eq!(std::fs::read_to_string(&p2).unwrap(), "<b>x</b>", "other extensions are written as they are");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn html_pages_hold_text_only() {
        assert!(is_html_name("a.html") && is_html_name("B.HTM") && !is_html_name("a.txt") && !is_html_name("html"));
        let page = html_page("<script>alert(1)</script> & <img src=x onerror=\"y\">");
        assert!(!page.contains("<script"), "{page}");
        assert!(!page.contains("<img"), "{page}");
        assert!(page.contains("&lt;script&gt;alert(1)&lt;/script&gt; &amp; &lt;img src=x onerror=&quot;y&quot;&gt;"), "{page}");
        assert!(page.contains("Content-Security-Policy") && page.contains("default-src 'none'"));
    }
}
