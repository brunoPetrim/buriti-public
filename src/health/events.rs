//! The slow sources, read once per start of the program, in the background, each with a time limit: which graphics cards there are, and what
//! the system wrote in its own record in the last 30 days (starts after an unexpected stop, disk operations it had to repeat).
//!
//! - Windows: `wevtutil qe System` (the reader of the event log that comes with Windows; the System log may be read by any user).
//!   Kernel-Power 41 = "The system has rebooted without cleanly shutting down first"; disk 153 = an operation was retried, 7 = a bad block,
//!   51 = an error during a paging operation.
//! - Linux: `/var/log/wtmp`, read directly. The journal needs a group most people are not in, so the disk column comes from the counter of
//!   ext4 (`disk_errors` of a reading) and this one says why it is empty.
//! - macOS: `/usr/bin/last reboot`. Its dates have no year, so there is a number and no times.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
    time::Duration,
};

use serde_json::{json, Value};

use super::value::*;

pub const DAYS: u64 = 30;
const LIMIT: Duration = Duration::from_secs(20);

#[derive(Clone, Debug)]
pub struct Log {
    /// unexpected stops the system counted
    pub shutdowns: Val,
    /// disk operations the system repeated or reported
    pub disk: Val,
    /// when the system started again after them (Unix), where it says so
    pub times: Vec<u64>,
}

impl Log {
    pub fn empty(why: &'static str) -> Log {
        Log { shutdowns: Val::No(why), disk: Val::No(why), times: vec![] }
    }
    pub fn json(&self) -> Value {
        json!({ "days": DAYS, "shutdowns": self.shutdowns.json(), "disk": self.disk.json(), "times": self.times })
    }
}

#[derive(Clone, Debug)]
pub struct Slow {
    pub gpus: Vec<String>,
    pub log: Log,
}

static SLOW: Mutex<Option<Slow>> = Mutex::new(None);
static STARTED: AtomicBool = AtomicBool::new(false);

/// What is known so far; None = not yet.
pub fn known() -> Option<Slow> {
    SLOW.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// Starts the reading unless it was started already. Returns at once.
pub fn start() {
    if STARTED.swap(true, Ordering::SeqCst) {
        return;
    }
    tokio::spawn(async {
        let s = read_all().await;
        *SLOW.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
    });
}

/// For the "Help us" battery and the command line, which may wait (every source has its limit).
pub async fn wait() -> Slow {
    start();
    for _ in 0..600 {
        if let Some(s) = known() {
            return s;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Slow { gpus: vec![], log: Log::empty(FAILED) }
}

async fn read_all() -> Slow {
    let (cards, log) = tokio::join!(tokio::time::timeout(LIMIT, crate::helpme::steps::machine::gpus_json()), read_log());
    let gpus = cards.unwrap_or_default().iter().filter(|g| g["software"] != true).map(|g| super::info::gpu_words(g["name"].as_str().unwrap_or("?"), g["vram_mb"].as_u64())).collect();
    Slow { gpus, log }
}

#[allow(dead_code)]
async fn output(program: std::path::PathBuf, args: &[&str]) -> Option<String> {
    let mut cmd = tokio::process::Command::new(program);
    cmd.args(args).stdin(std::process::Stdio::null()).kill_on_drop(true);
    crate::hardening::scrub_secrets_tokio(&mut cmd);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000); // no console window
    let out = tokio::time::timeout(LIMIT, cmd.output()).await.ok()?.ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The query for the System log: one provider, some event numbers, the last `DAYS` days.
#[allow(dead_code)]
pub fn query(provider: &str, ids: &[u32]) -> String {
    let ids: Vec<String> = ids.iter().map(|i| format!("EventID={i}")).collect();
    format!("*[System[Provider[@Name='{provider}'] and ({}) and TimeCreated[timediff(@SystemTime) <= {}]]]", ids.join(" or "), DAYS * 86_400_000)
}

/// The times of the events in the XML that `wevtutil /f:xml` prints (one `<Event>` after another, no root element).
#[allow(dead_code)]
pub fn event_times(xml: &str) -> Vec<u64> {
    xml.split("<Event ")
        .skip(1)
        .filter_map(|e| {
            let at = e.find("SystemTime=")? + "SystemTime=".len();
            let quote = e[at..].chars().next().filter(|c| matches!(c, '\'' | '"'))?;
            let rest = &e[at + 1..];
            unix_of(&rest[..rest.find(quote)?])
        })
        .collect()
}

/// `2026-12-28T10:11:12.123Z` (always UTC in the event log) as Unix seconds.
#[allow(dead_code)]
pub fn unix_of(iso: &str) -> Option<u64> {
    let n = |a: usize, b: usize| iso.get(a..b)?.parse::<i64>().ok();
    let (y, m, d, h, mi, s) = (n(0, 4)?, n(5, 7)?, n(8, 10)?, n(11, 13)?, n(14, 16)?, n(17, 19)?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) || h > 23 || mi > 59 || s > 60 {
        return None;
    }
    // days since 1970-01-01 of a Gregorian date (March is month 0, so that the leap day is the last one)
    let (y2, m2) = if m > 2 { (y, m - 3) } else { (y - 1, m + 9) };
    let (era, yoe) = (y2.div_euclid(400), y2.rem_euclid(400));
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + (153 * m2 + 2) / 5 + d - 1;
    u64::try_from((era * 146_097 + doe - 719_468) * 86_400 + h * 3600 + mi * 60 + s).ok()
}

#[cfg(windows)]
async fn read_log() -> Log {
    let exe = crate::hardening::system_exe("wevtutil.exe");
    let ask = |q: String| {
        let exe = exe.clone();
        async move { output(exe, &["qe", "System", &format!("/q:{q}"), "/f:xml", "/c:200", "/rd:true"]).await }
    };
    let power = ask(query("Microsoft-Windows-Kernel-Power", &[41])).await;
    let disk = ask(query("disk", &[7, 51, 153])).await;
    let times = power.as_deref().map(event_times);
    Log {
        shutdowns: Val::of(times.as_ref().map(|t| t.len() as f64), NOT_REPORTED),
        disk: Val::of(disk.map(|x| event_times(&x).len() as f64), NOT_REPORTED),
        times: times.unwrap_or_default(),
    }
}

#[cfg(target_os = "linux")]
async fn read_log() -> Log {
    let since = super::recorder::now().saturating_sub(DAYS * 86_400);
    let times = tokio::task::spawn_blocking(super::linux::sys::unexpected).await.ok().flatten().map(|v| v.into_iter().filter(|t| *t >= since).collect::<Vec<_>>());
    Log { shutdowns: Val::of(times.as_ref().map(|t| t.len() as f64), NOT_REPORTED), disk: Val::No(NEEDS_ADMIN), times: times.unwrap_or_default() }
}

#[cfg(target_os = "macos")]
async fn read_log() -> Log {
    let n = output("/usr/bin/last".into(), &["reboot"]).await.as_deref().and_then(super::mac::last_unexpected);
    Log { shutdowns: Val::of(n.map(|n| n as f64), NOT_REPORTED), disk: Val::No(NOT_HERE), times: vec![] }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
async fn read_log() -> Log {
    Log::empty(NOT_HERE)
}
