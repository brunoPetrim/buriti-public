//! One reading: a table with every key, taken without a privilege and without starting a process on the way of a request.

use super::value::*;

/// The order of the screen and of the report. A key never disappears: a system that does not have it says so.
pub const KEYS: [&str; 21] = [
    "cpu_load_pct",
    "cpu_mhz",
    "cpu_max_mhz",
    "cpu_limit_pct",
    "heat",
    "throttle_events",
    "temp_c",
    "mem_total_mb",
    "mem_free_mb",
    "swap_used_mb",
    "mem_pressure",
    "mem_stall_pct",
    "app_mem_mb",
    "disk_busy_pct",
    "disk_queue",
    "disk_errors",
    "disk_free_gb",
    "on_battery",
    "gpu_load_pct",
    "gpu_temp_c",
    "gpu_mem_used_mb",
];

/// The limits outside which a number can only be a reader that went wrong (the CI checks one reading of each system against them).
pub fn possible(key: &str, n: f64) -> bool {
    let max = match key {
        "cpu_load_pct" | "cpu_limit_pct" | "mem_stall_pct" | "disk_busy_pct" | "gpu_load_pct" => 100.0,
        "cpu_mhz" | "cpu_max_mhz" => 10_000.0,
        "temp_c" | "gpu_temp_c" => 150.0,
        "disk_queue" => 1e6,
        _ => 1e9,
    };
    let min = if key == "mem_total_mb" { 64.0 } else { 0.0 };
    n.is_finite() && (min..=max).contains(&n)
}

pub struct Sampler {
    sys: sysinfo::System,
    pid: Option<sysinfo::Pid>,
    /// the processor load of sysinfo is a difference too
    first: bool,
    #[allow(dead_code)] // used by the systems that give two counters to compare
    disk: Option<(u64, std::time::Instant)>,
    #[cfg(windows)]
    os: super::win::sys::State,
    #[cfg(target_os = "linux")]
    os: super::linux::sys::State,
    models: std::path::PathBuf,
    /// asked once a minute: listing the disks every 3 s could keep a sleeping one awake
    free: Option<(std::time::Instant, Val)>,
}

impl Sampler {
    pub fn new(models: &std::path::Path) -> Sampler {
        #[cfg(target_os = "linux")]
        let device = super::info::disk_of(models).map(|d| d.device);
        #[cfg(windows)]
        let full = std::fs::canonicalize(models).unwrap_or_else(|_| models.to_path_buf());
        Sampler {
            sys: sysinfo::System::new(),
            pid: sysinfo::get_current_pid().ok(),
            first: true,
            disk: None,
            #[cfg(windows)]
            os: super::win::sys::State::new(&full.to_string_lossy()),
            #[cfg(target_os = "linux")]
            os: super::linux::sys::State::new(device.as_deref()),
            models: models.to_path_buf(),
            free: None,
        }
    }

    /// `background` = the caller is not a request: on a Mac where the system library does not say how much memory is free, a small system
    /// program may be asked (`memavail.rs`).
    pub fn read(&mut self, background: bool) -> Table {
        let mut t = Table::new(&KEYS);
        self.sys.refresh_memory();
        self.sys.refresh_cpu_usage();
        const MB: f64 = 1_048_576.0;
        let total = self.sys.total_memory();
        let free = match self.sys.available_memory() {
            0 if background => crate::memavail::available_bytes(&self.sys),
            n => n,
        };
        let some = |n: u64| (n > 0).then_some(n as f64 / MB);
        t.set("mem_total_mb", Val::of(some(total), NOT_REPORTED));
        t.set("mem_free_mb", Val::of(some(free.min(total)), NOT_REPORTED));
        t.set("swap_used_mb", Val::of((self.sys.total_swap() > 0).then(|| self.sys.used_swap() as f64 / MB), NOT_REPORTED));
        t.set("cpu_load_pct", if std::mem::replace(&mut self.first, false) { Val::No(SECOND) } else { Val::of(Some(f64::from(self.sys.global_cpu_usage()).clamp(0.0, 100.0)), NOT_REPORTED) });
        if let Some(p) = self.pid {
            self.sys.refresh_processes_specifics(sysinfo::ProcessesToUpdate::Some(&[p]), false, sysinfo::ProcessRefreshKind::nothing().with_memory());
            t.set("app_mem_mb", Val::of(self.sys.process(p).map(|p| p.memory() as f64 / MB), NOT_REPORTED));
        }
        t.set("on_battery", Val::flag_of(crate::search::watch::on_battery(), NOT_REPORTED));
        if !self.free.as_ref().is_some_and(|(at, _)| at.elapsed() < std::time::Duration::from_secs(60)) {
            self.free = Some((std::time::Instant::now(), Val::of(super::info::disk_of(&self.models).map(|d| d.free as f64 / 1e9), NOT_REPORTED)));
        }
        t.set("disk_free_gb", self.free.as_ref().map_or(Val::No(NOT_REPORTED), |f| f.1.clone()));
        for k in ["gpu_load_pct", "gpu_temp_c", "gpu_mem_used_mb"] {
            t.set(k, Val::No(IDLE));
        }
        #[cfg(windows)]
        t.set_all(self.os.read());
        #[cfg(target_os = "linux")]
        {
            t.set_all(self.os.read());
            let d = self.os.disk();
            t.set("disk_queue", Val::of(d.map(|d| d.1 as f64), NOT_REPORTED));
            t.set("disk_busy_pct", self.busy(d.map(|d| d.0)));
        }
        #[cfg(target_os = "macos")]
        t.set_all(super::mac::sys::read());
        // a number that cannot be is worse than none
        let wrong: Vec<&'static str> = t.rows().iter().filter(|(k, v)| v.num().is_some_and(|n| !possible(k, n))).map(|(k, _)| *k).collect();
        for k in wrong {
            t.set(k, Val::No(FAILED));
        }
        t
    }

    #[allow(dead_code)]
    fn busy(&mut self, ms: Option<u64>) -> Val {
        let now = std::time::Instant::now();
        let before = self.disk.take();
        self.disk = ms.map(|m| (m, now));
        match (before, ms) {
            (_, None) => Val::No(NOT_REPORTED),
            (None, _) => Val::No(SECOND),
            (Some((a, t)), Some(b)) => Val::of(busy_of(a, b, now.duration_since(t).as_secs_f64() * 1000.0), SECOND),
        }
    }
}

/// Per cent of `span_ms` in which the disk was working, from two values of its "busy milliseconds" counter.
#[allow(dead_code)]
pub fn busy_of(before: u64, now: u64, span_ms: f64) -> Option<f64> {
    (span_ms >= 1.0 && now >= before).then(|| ((now - before) as f64 * 100.0 / span_ms).min(100.0))
}

/// The answer of `nvidia-smi --query-gpu=utilization.gpu,temperature.gpu,memory.used --format=csv,noheader,nounits`: the first card.
pub fn nvidia(text: &str) -> Option<[Option<f64>; 3]> {
    let line = text.lines().find(|l| l.contains(','))?;
    let mut it = line.split(',').map(|w| w.trim().parse::<f64>().ok());
    Some([it.next()?, it.next()?, it.next()?])
}
