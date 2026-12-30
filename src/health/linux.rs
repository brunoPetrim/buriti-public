//! Linux: what the kernel publishes in /proc and /sys to every user. No privilege, no process started.
//!
//! The parsers take text or bytes and are compiled and tested on every system; `sys` at the end is the thin part that reads the files.
//! Sources: Documentation/admin-guide/iostats.rst (diskstats), Documentation/accounting/psi.rst (pressure), cpufreq and thermal ABI pages,
//! drivers/thermal/intel/therm_throt.c (`core_throttle_count`, `package_throttle_count`: thermal events since the start, mode 0444),
//! fs/ext4/sysfs.c (`errors_count`, the counter kept in the superblock), glibc `bits/utmp.h` (the records of wtmp).

/// Milliseconds the disk was busy (field 10) and operations in progress (field 9) of one device of `/proc/diskstats`.
pub fn diskstats(text: &str, dev: &str) -> Option<(u64, u64)> {
    text.lines().find_map(|l| {
        let f: Vec<&str> = l.split_whitespace().collect();
        // major minor name, then the counters: field 1 is f[3], so field 9 is f[11] and field 10 is f[12]
        if f.len() < 13 || f[2] != dev {
            return None;
        }
        Some((f[12].parse().ok()?, f[11].parse().ok()?))
    })
}

/// `some avg10=0.12 avg60=...` of `/proc/pressure/memory`: per cent of the last 10 s in which some task waited for memory.
pub fn pressure_some(text: &str) -> Option<f64> {
    let line = text.lines().find(|l| l.starts_with("some "))?;
    line.split_whitespace().find_map(|w| w.strip_prefix("avg10="))?.parse().ok()
}

/// A clock of cpufreq is in kHz.
pub fn khz_to_mhz(text: &str) -> Option<f64> {
    text.trim().parse::<f64>().ok().filter(|k| *k > 0.0).map(|k| k / 1000.0)
}

/// A temperature of the thermal class or of hwmon is in thousandths of a degree Celsius. Sensors that are not connected give nonsense.
pub fn milli_c(text: &str) -> Option<f64> {
    text.trim().parse::<f64>().ok().map(|m| m / 1000.0).filter(|c| (1.0..=150.0).contains(c))
}

/// Is this thermal zone or hwmon chip about the processor?
pub fn is_cpu_sensor(kind: &str) -> bool {
    let k = kind.trim().to_ascii_lowercase();
    ["x86_pkg_temp", "coretemp", "k10temp", "zenpower", "cpu", "soc"].iter().any(|w| k.contains(w))
}

/// `/dev/nvme0n1p2` is `nvme0n1p2` in diskstats (the caller resolves links such as `/dev/mapper/x` first).
pub fn dev_name(path: &str) -> Option<&str> {
    path.strip_prefix("/dev/").and_then(|p| p.rsplit('/').next()).filter(|p| !p.is_empty())
}

const RUN_LVL: i16 = 1;
const BOOT_TIME: i16 = 2;

/// Starts of the system that were not preceded by a shutdown record, from the bytes of `/var/log/wtmp`: Unix times, oldest first.
///
/// glibc keeps `ut_session` and the time in 32 bits on some processors (x86-64: a record of 384 bytes) and in 64 bits on others (400 bytes).
/// The size used is the one that gives known types in every record. The first start of the file has nothing before it, so it is never counted.
pub fn wtmp_unexpected(bytes: &[u8]) -> Option<Vec<u64>> {
    let (size, wide) = [(384usize, false), (400, true)].into_iter().find(|(n, _)| {
        !bytes.is_empty() && bytes.len() % n == 0 && bytes.chunks(*n).all(|r| (0..=9).contains(&i16::from_le_bytes([r[0], r[1]])))
    })?;
    let mut out = vec![];
    let (mut started, mut shut) = (false, false);
    for r in bytes.chunks(size) {
        let kind = i16::from_le_bytes([r[0], r[1]]);
        let user = &r[44..76];
        let secs = if wide {
            i64::from_le_bytes(r[344..352].try_into().ok()?).max(0) as u64
        } else {
            u64::from(u32::from_le_bytes(r[340..344].try_into().ok()?))
        };
        if kind == RUN_LVL && user.starts_with(b"shutdown\0") {
            shut = true;
        }
        if kind == BOOT_TIME {
            if started && (!shut || super::plant(9)) {
                out.push(secs);
            }
            (started, shut) = (true, false);
        }
    }
    Some(out)
}

#[cfg(target_os = "linux")]
pub mod sys {
    use super::super::value::*;
    use super::*;
    use std::path::{Path, PathBuf};

    fn text(p: impl AsRef<Path>) -> Option<String> {
        std::fs::read_to_string(p).ok()
    }

    fn dirs(root: &str, prefix: &str) -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(root).map(|d| d.flatten().map(|e| e.path()).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with(prefix))).collect()).unwrap_or_default();
        v.sort();
        v
    }

    /// Where the readings come from, found once: listing /sys every 3 s would be a waste.
    pub struct State {
        cpus: Vec<PathBuf>,
        temps: Vec<PathBuf>,
        gpu_temps: Vec<PathBuf>,
        dev: Option<String>,
        throttle_first: Option<u64>,
    }

    impl State {
        pub fn new(device: Option<&str>) -> State {
            let cpus = dirs("/sys/devices/system/cpu", "cpu").into_iter().filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy()[3..].bytes().all(|b| b.is_ascii_digit()) && n.len() > 3)).collect();
            let mut temps: Vec<PathBuf> = dirs("/sys/class/thermal", "thermal_zone").into_iter().filter(|z| text(z.join("type")).is_some_and(|t| is_cpu_sensor(&t))).map(|z| z.join("temp")).collect();
            let mut gpu_temps = vec![];
            for h in dirs("/sys/class/hwmon", "hwmon") {
                let name = text(h.join("name")).unwrap_or_default();
                if is_cpu_sensor(&name) {
                    temps.push(h.join("temp1_input"));
                } else if name.trim() == "amdgpu" {
                    gpu_temps.push(h.join("temp1_input"));
                }
            }
            // `/dev/mapper/x` is a link to `../dm-0`, the name diskstats uses
            let dev = device.and_then(|d| std::fs::canonicalize(d).ok()).and_then(|p| dev_name(&p.to_string_lossy()).map(str::to_string));
            State { cpus, temps, gpu_temps, dev, throttle_first: None }
        }

        fn throttled(&self) -> Option<u64> {
            let count = |c: &PathBuf| ["core_throttle_count", "package_throttle_count"].iter().filter_map(|f| text(c.join("thermal_throttle").join(f))?.trim().parse::<u64>().ok()).max();
            self.cpus.iter().filter_map(count).max()
        }

        pub fn read(&mut self) -> Vec<(&'static str, Val)> {
            let clock = |f: &str| {
                let v: Vec<f64> = self.cpus.iter().filter_map(|c| khz_to_mhz(&text(c.join("cpufreq").join(f))?)).collect();
                (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
            };
            let hot = |v: &[PathBuf]| v.iter().filter_map(|p| milli_c(&text(p)?)).fold(None, |m: Option<f64>, c| Some(m.map_or(c, |m| m.max(c))));
            let now = self.throttled();
            if self.throttle_first.is_none() {
                self.throttle_first = now;
            }
            vec![
                ("cpu_mhz", Val::of(clock("scaling_cur_freq"), NOT_REPORTED)),
                ("cpu_max_mhz", Val::of(clock("cpuinfo_max_freq"), NOT_REPORTED)),
                // since Buriti started: the counter itself starts with the computer
                ("throttle_events", Val::of(now.zip(self.throttle_first).map(|(n, f)| n.saturating_sub(f) as f64), NOT_REPORTED)),
                ("temp_c", Val::of(hot(&self.temps), NOT_REPORTED)),
                ("gpu_temp_c", Val::of(hot(&self.gpu_temps), NOT_REPORTED)),
                ("mem_stall_pct", Val::of(text("/proc/pressure/memory").as_deref().and_then(pressure_some), NOT_REPORTED)),
                ("disk_errors", Val::of(self.dev.as_ref().and_then(|d| text(format!("/sys/fs/ext4/{d}/errors_count"))?.trim().parse::<f64>().ok()), NOT_REPORTED)),
            ]
        }

        /// (busy ms, operations in progress)
        pub fn disk(&self) -> Option<(u64, u64)> {
            diskstats(&text("/proc/diskstats")?, self.dev.as_deref()?)
        }
    }

    /// The random id of this start of the system.
    pub fn boot_id() -> Option<String> {
        text("/proc/sys/kernel/random/boot_id")
    }

    pub fn unexpected() -> Option<Vec<u64>> {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = std::fs::File::open("/var/log/wtmp").ok()?;
        let len = f.metadata().ok()?.len();
        // the newest part only, cut at a record of both sizes (9600 = 384 * 25 = 400 * 24)
        const MAX: u64 = 9600 * 200;
        if len > MAX {
            f.seek(SeekFrom::Start((len - MAX).div_ceil(9600) * 9600)).ok()?;
        }
        let mut b = vec![];
        f.take(MAX).read_to_end(&mut b).ok()?;
        wtmp_unexpected(&b)
    }
}
