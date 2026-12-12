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
    let tmp = tmp_name(path);
    let r = (|| {
        let mut o = OpenOptions::new();
        o.write(true).create_new(true);
        #[cfg(unix)]
        if private {
            use std::os::unix::fs::OpenOptionsExt;
            o.mode(0o600);
        }
        #[cfg(not(unix))]
        let _ = private;
        let mut f = o.open(&tmp)?;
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
        std::fs::create_dir_all(dir).map_err(|e| format!("Could not create the folder {}: {e}", dir.display()))?;
    }
    let f = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&lp).map_err(|e| format!("Could not open the lock file {}: {e}", lp.display()))?;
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
}
