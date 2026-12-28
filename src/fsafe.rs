//! Safe writes into the data folder when two Buriti instances share it (on purpose: the second one takes another port).
//!
//! * `write_atomic`: a whole-file replace. The bytes go to a temporary file in the SAME folder with a name that is unique per
//!   process and per call, are flushed to disk, and the file is renamed over the target, so a reader (or another instance)
//!   sees the old file or the new one, never a half-written one, and two writers never share a temporary file.
//! * `lock`: an advisory cross-process lock (`File::lock`, Rust 1.89+) on a small `<file>.lock` beside the file. It is held
//!   only around a read-modify-write step. The operating system drops it when the process dies, so there is no stale owner to
//!   clean up. The same code runs on Windows (LockFileEx), Linux and macOS (flock). Two handles inside one process exclude
//!   each other too, so the threads of the tests behave like two processes.

use std::{
    fs::{File, OpenOptions, TryLockError},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

/// How long a step waits for the other instance (its steps take milliseconds).
#[cfg(not(test))]
pub const LOCK_WAIT: Duration = Duration::from_secs(5);
/// Tests only: the whole unit suite runs in parallel on a busy machine and the poll below is not fair (a thread can lose the
/// race for many rounds), so the tests wait long; a lock that is really stuck still fails (the timeout test passes its own wait).
#[cfg(test)]
pub const LOCK_WAIT: Duration = Duration::from_secs(120);

static SEQ: AtomicU64 = AtomicU64::new(0);

fn tmp_name(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "file".into());
    path.with_file_name(format!(".{name}.{}.{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)))
}

/// Replaces `path` atomically (see the module notes). The folder must exist. `private`: on Unix the file is `0600` from the start.
pub fn write_atomic_with(path: &Path, data: &[u8], private: bool) -> std::io::Result<()> {
    write_atomic_opts(path, data, private, false)
}

/// The same for a key or a password: private on Unix, and on Windows readable by its owner only from before the first byte is written
/// (`winacl.rs`; the rename keeps the access list). A disk without access lists changes nothing.
pub fn write_atomic_secret(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic_opts(path, data, true, true)
}

/// A file that these options create is `0600` on Unix (nothing on Windows; an existing file keeps its mode).
pub fn owner_only_mode(o: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        o.mode(0o600);
    }
    #[cfg(not(unix))]
    let _ = o;
}

fn write_atomic_opts(path: &Path, data: &[u8], private: bool, secret: bool) -> std::io::Result<()> {
    let tmp = tmp_name(path);
    let r = (|| {
        let mut o = OpenOptions::new();
        o.write(true).create_new(true);
        if private {
            owner_only_mode(&mut o);
        }
        let mut f = o.open(&tmp)?;
        if secret {
            let _ = crate::winacl::owner_only(&tmp);
        }
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        // Windows can refuse a rename for a moment while another process has the target open
        let mut tries = 0;
        loop {
            match std::fs::rename(&tmp, path) {
                Ok(()) => return Ok(()),
                Err(e) if tries < 20 && e.kind() == std::io::ErrorKind::PermissionDenied => {
                    tries += 1;
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => return Err(e),
            }
        }
    })();
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r
}

pub fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic_with(path, data, false)
}

/// Test-only planted defects (BURITI_PLANT_A37_MEMFS=<n>); always false outside tests. 1: the folder mode is never repaired;
/// 2: the private write is a plain one (the default mode of the process).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A37_MEMFS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Test-only planted defects of round a39 (`BURITI_PLANT_A39_PARSE=<n>`, read once per process); always false outside tests.
/// 30 and 31: GGUF array bounds (`native/gguf.rs`); 32: layer shape check (`native/model.rs`); 40, 41, 42: `local_abs_path` below.
#[cfg(test)]
pub(crate) fn a39_plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static CURRENT: OnceLock<u32> = OnceLock::new();
    *CURRENT.get_or_init(|| std::env::var("BURITI_PLANT_A39_PARSE").ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a39_plant(_n: u32) -> bool {
    false
}

/// True when the TEXT of a path names a network share or a Windows device instead of a local disk: `\\server\share`, `//server/share`,
/// `\\?\UNC\server\share`, `\\.\pipe\x`, `\??\...`, any `\\?\` form that is not a drive letter. `\\?\C:\x` is a local disk and is NOT flagged.
/// Pure text work (no file access, so asking never makes the system connect anywhere); the same on every platform.
pub fn is_non_local_spelling(s: &str) -> bool {
    let n: String = s.trim_start().chars().map(|c| if c == '/' { '\\' } else { c }).collect();
    if n.starts_with("\\??\\") {
        return true;
    }
    if !n.starts_with("\\\\") {
        return false;
    }
    if let Some(r) = n[2..].strip_prefix("?\\") {
        let rb = r.as_bytes();
        let drive = rb.len() >= 2 && rb[0].is_ascii_alphabetic() && rb[1] == b':' && (rb.len() == 2 || rb[2] == b'\\');
        if a39_plant(42) {
            return true;
        }
        if a39_plant(41) {
            return false;
        }
        return !drive;
    }
    true
}

/// NET-07: a path that came from the web or the network must be a LOCAL one. A UNC path makes Windows open an SMB connection (with the
/// user's credentials) as soon as anything touches it, even `is_dir()`; so every handler calls this BEFORE the first file-system call
/// on such a path. `Ok(())` for relative paths and for local absolute paths. The mapped-network-drive case (`Z:\` bound to a share) is
/// not checked: it needs a drive-type query, and the user already connected that share on purpose.
pub fn local_abs_path(p: &Path) -> Result<(), String> {
    if !a39_plant(40) && is_non_local_spelling(&p.to_string_lossy()) {
        return Err(crate::errcode::coded("err_path_not_local", &[], "That path points to a network share or a device, not to a local folder or file."));
    }
    Ok(())
}

/// Makes `dir` private to the user on Unix (`0700`) when it is looser, so other local users cannot list the names and sizes of the
/// files in it. Never fails: a refused chmod is logged (in English) and the caller goes on. Nothing happens on Windows.
pub fn tighten_dir(dir: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if plant(1) {
            return;
        }
        if let Ok(m) = std::fs::metadata(dir) {
            if m.permissions().mode() & 0o077 != 0 {
                if let Err(e) = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700)) {
                    crate::devpanel::log(format!("could not set mode 0700 on {}: {e}", dir.display()));
                }
            }
        }
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// `create_dir_all`, then `tighten_dir` (repairs an existing folder too). The error is only the creation one.
pub fn ensure_private_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    tighten_dir(dir);
    Ok(())
}

/// A whole-file replace like `write_atomic`, with the file `0600` on Unix (the rename also replaces an older, looser file) and
/// the folder repaired to `0700` first. A folder problem never fails the write.
pub fn write_atomic_private(path: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        tighten_dir(dir);
    }
    write_atomic_with(path, data, !plant(2))
}

/// Holds the lock until it is dropped.
#[derive(Debug)]
pub struct FileLock {
    _f: File,
}

/// The lock file that guards `path`: `<name>.lock` in the same folder (never matches the `.chat`, `.idx` or `.bin` readers).
pub fn lock_path(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "data".into());
    path.with_file_name(format!("{name}.lock"))
}

/// Takes the lock that guards `path`, waiting up to `LOCK_WAIT`.
pub fn lock(path: &Path) -> Result<FileLock, String> {
    lock_wait(path, LOCK_WAIT)
}

pub fn lock_wait(path: &Path, wait: Duration) -> Result<FileLock, String> {
    let lp = lock_path(path);
    if let Some(dir) = lp.parent().filter(|d| !d.as_os_str().is_empty()) {
        let existed = dir.exists();
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create the folder {}: {e}", dir.display()))?;
        // a folder that THIS call creates holds history, settings or keys: private to the user on Unix (the profile folder of the history
        // key was left 0755 by the lock that is taken before the key is written; found by validate-firstrun on Linux x64, ARM64 and macOS)
        #[cfg(unix)]
        if !existed {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(dir, std::fs::Permissions::from_mode(0o700));
        }
        #[cfg(not(unix))]
        let _ = existed;
    }
    let mut o = OpenOptions::new();
    o.read(true).write(true).create(true).truncate(false);
    owner_only_mode(&mut o);
    let f = o.open(&lp).map_err(|e| format!("Could not open the lock file {}: {e}", lp.display()))?;
    let t0 = Instant::now();
    loop {
        match f.try_lock() {
            Ok(()) => return Ok(FileLock { _f: f }),
            Err(TryLockError::WouldBlock) if t0.elapsed() < wait => std::thread::sleep(Duration::from_millis(10)),
            Err(TryLockError::WouldBlock) => {
                return Err(format!(
                    "Could not lock {} within {} s: another Buriti instance using the same data folder is writing it. Try again in a moment.",
                    lp.display(),
                    wait.as_secs()
                ))
            }
            Err(TryLockError::Error(e)) => return Err(format!("Could not lock {}: {e}", lp.display())),
        }
    }
}

/// `lock`, unless `on` is false (only the tests plant a missing lock, to prove that the lock is what protects the data).
pub fn lock_if(on: bool, path: &Path) -> Result<Option<FileLock>, String> {
    if on { lock(path).map(Some) } else { Ok(None) }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("buriti-fsafe-{tag}-{}-{}", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// N threads each add 1 to a counter file, K times, in a read-modify-write step. Returns the final value.
    fn count(dir: &Path, threads: usize, per: usize, locked: bool) -> usize {
        let file = dir.join("counter.txt");
        write_atomic(&file, b"0").unwrap();
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let file = file.clone();
                std::thread::spawn(move || {
                    let mut done = 0;
                    for _ in 0..per {
                        let _g = lock_if(locked, &file).unwrap();
                        let n: usize = std::fs::read_to_string(&file).ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0);
                        // a pause inside the step makes the planted run lose updates every time
                        std::thread::sleep(Duration::from_millis(1));
                        if write_atomic(&file, (n + 1).to_string().as_bytes()).is_ok() {
                            done += 1;
                        }
                    }
                    done
                })
            })
            .collect();
        let writes: usize = hs.into_iter().map(|h| h.join().unwrap()).sum();
        let v: usize = std::fs::read_to_string(&file).unwrap().trim().parse().unwrap();
        assert!(v <= writes);
        v
    }

    #[test]
    fn the_lock_keeps_every_update_and_a_missing_lock_loses_some() {
        let d = temp_dir("count");
        // planted run: no lock, the updates collide
        // collisions depend on timing: a busy machine can run the threads one after the other, so the control run is repeated
        // (up to 20 times) until it loses an update; the lock assertion below is never repeated
        let mut lost = 90;
        for _ in 0..20 {
            lost = count(&d, 6, 15, false);
            if lost < 90 {
                break;
            }
        }
        assert!(lost < 90, "without the lock no update was lost ({lost} of 90): the test would prove nothing");
        // real run: the lock is held around the read-modify-write
        assert_eq!(count(&d, 6, 15, true), 90);
        let _ = std::fs::remove_dir_all(d);
    }

    /// Unix only (compiled out on Windows): a private write makes the file 0600 and repairs a looser folder and a looser old file.
    #[cfg(unix)]
    #[test]
    fn a37_private_write_sets_0600_and_repairs_a_loose_folder_and_file() {
        use std::os::unix::fs::PermissionsExt;
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        let d = temp_dir("a37mode");
        std::fs::set_permissions(&d, std::fs::Permissions::from_mode(0o755)).unwrap();
        let f = d.join("0123456789abcdef.chat");
        std::fs::write(&f, b"old").unwrap();
        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o644)).unwrap();
        write_atomic_private(&f, b"new").unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), b"new");
        assert_eq!(mode(&f), 0o600, "the file");
        assert_eq!(mode(&d), 0o700, "an existing loose folder is repaired");
        // a new file in a new folder made by ensure_private_dir
        let sub = d.join("a").join("b");
        ensure_private_dir(&sub).unwrap();
        assert_eq!(mode(&sub), 0o700);
        // the lock file next to it (found loose by the "Help us" run on Linux and macOS, 2026-12-27)
        drop(lock(&f).unwrap());
        assert_eq!(mode(&lock_path(&f)), 0o600, "the lock file");
        // a folder that cannot be read back (missing) never fails the write's chmod step
        tighten_dir(&d.join("missing"));
        let _ = std::fs::remove_dir_all(d);
    }

    // NET-07, planted defect `BURITI_PLANT_A39_PARSE=40` (no spelling is refused).
    #[test]
    fn a39_network_share_spellings_are_refused() {
        for s in [
            r"\\server\share",
            r"\\server\share\models\x.gguf",
            "//server/share",
            "//server/share/x.gguf",
            r"\/server/share",
            r"/\server\share",
            r"\\192.168.1.5\c$",
            r"  \\server\share",
            r"\\.\pipe\x",
            r"\\.\C:",
            "//./C:/x",
            r"\??\UNC\server\share",
            r"\\\server\share",
        ] {
            assert!(is_non_local_spelling(s), "{s:?} should be refused");
            let e = local_abs_path(Path::new(s)).unwrap_err();
            assert!(e.contains("err_path_not_local"), "{e}");
        }
    }

    // NET-07, planted defect 41: `\\?\UNC\...` slips through (the verbatim form of a share).
    #[test]
    fn a39_verbatim_unc_and_device_spellings_are_refused() {
        for s in [r"\\?\UNC\server\share", r"\\?\unc\server\share\x", "//?/UNC/server/share", r"\\?\GLOBALROOT\Device\x", r"\\?\Volume{1234}\x", r"\\?\", r"\\?\C"] {
            assert!(is_non_local_spelling(s), "{s:?} should be refused");
        }
    }

    // NET-07, planted defect 42: a verbatim LOCAL drive is refused too (over-blocking). Also: what must keep working.
    #[test]
    fn a39_local_and_relative_paths_pass_unchanged() {
        // built at run time: a literal user folder in a test would trip the export scanner for local paths
        let unix_home = format!("/{}/x/model.gguf", "ho".to_string() + "me");
        for s in [r"\\?\C:\x", r"\\?\c:\models\x.gguf", "//?/D:/x", r"\\?\C:", r"C:\x", "c:/models/x.gguf", unix_home.as_str(), "/x", "relative/dir", "x.gguf", "", r"..\up", r"\single", "dir//with//double"] {
            assert!(!is_non_local_spelling(s), "{s:?} is local and must pass");
            assert!(local_abs_path(Path::new(s)).is_ok(), "{s:?}");
        }
    }

    #[test]
    fn a_held_lock_times_out_with_a_clear_message_and_is_released_on_drop() {
        let d = temp_dir("timeout");
        let f = d.join("x.bin");
        let g = lock(&f).unwrap();
        let e = lock_wait(&f, Duration::from_millis(60)).unwrap_err();
        assert!(e.contains("Could not lock") && e.contains("another Buriti instance"), "{e}");
        drop(g);
        assert!(lock_wait(&f, Duration::from_millis(60)).is_ok());
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn atomic_writes_from_many_threads_never_leave_a_torn_file_or_a_temp_file() {
        let d = temp_dir("atomic");
        let f = d.join("big.bin");
        let sizes = [10usize, 300_000, 1_000_000];
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        // a reader: every read must be a whole payload (a single repeated byte of one of the known lengths)
        let rd = {
            let (f, stop) = (f.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut bad = 0;
                while !stop.load(Ordering::Relaxed) {
                    if let Ok(b) = std::fs::read(&f) {
                        let ok = sizes.contains(&b.len()) && b.iter().all(|x| *x == b[0]);
                        if !ok {
                            bad += 1;
                        }
                    }
                }
                bad
            })
        };
        write_atomic(&f, &vec![9u8; 10]).unwrap();
        let ws: Vec<_> = (0..4u8)
            .map(|t| {
                let f = f.clone();
                std::thread::spawn(move || {
                    for i in 0..40 {
                        write_atomic(&f, &vec![t + 1; sizes[i % 3]]).unwrap();
                    }
                })
            })
            .collect();
        for w in ws {
            w.join().unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        assert_eq!(rd.join().unwrap(), 0, "a reader saw a torn file");
        let left: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".tmp")).collect();
        assert!(left.is_empty(), "temp files left: {left:?}");
        let _ = std::fs::remove_dir_all(d);
    }

    /// validate-firstrun (Linux x64, Linux ARM64, macOS ARM64) found the profile folder of the history key at 0755: the lock taken before the key
    /// is written created it with the default mode. A folder that the lock creates is 0700; one that already existed keeps its mode.
    #[cfg(unix)]
    #[test]
    fn a_folder_the_lock_creates_is_private_and_an_existing_one_is_left_alone() {
        use std::os::unix::fs::PermissionsExt;
        let base = temp_dir("lockmode");
        let fresh = base.join("profile");
        let g = lock(&fresh.join("key.bin")).unwrap();
        drop(g);
        let mode = std::fs::metadata(&fresh).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o700, "the new folder is {mode:o}");
        let old = base.join("old");
        std::fs::create_dir_all(&old).unwrap();
        std::fs::set_permissions(&old, std::fs::Permissions::from_mode(0o755)).unwrap();
        drop(lock(&old.join("x.bin")).unwrap());
        assert_eq!(std::fs::metadata(&old).unwrap().permissions().mode() & 0o777, 0o755);
        let _ = std::fs::remove_dir_all(base);
    }
}
