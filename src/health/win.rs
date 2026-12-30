//! Windows: calls that any user may make. No privilege, no process started (the event log is in `events.rs`).
//!
//! - `CallNtPowerInformation(ProcessorInformation = 11)`: one PROCESSOR_POWER_INFORMATION per logical processor. "MhzLimit: the limit on the
//!   processor clock frequency, in MHz. This number is the maximum specified processor clock frequency multiplied by the current processor
//!   thermal throttle limit" (Microsoft, powerbase.h and "PROCESSOR_POWER_INFORMATION structure").
//! - `DeviceIoControl(IOCTL_DISK_PERFORMANCE)` on `\\.\X:` opened with desired access 0, which CreateFileW documents for "reading statistics
//!   without requiring higher-level data read/write permission". The control code also switches the counters of that disk on.
//! - The processor temperature needs an administrator (WMI `MSAcpi_ThermalZoneTemperature`), so it is reported as such.

/// PROCESSOR_POWER_INFORMATION: six u32 (Number, MaxMhz, CurrentMhz, MhzLimit, MaxIdleState, CurrentIdleState).
pub const POWER_RECORD: usize = 24;
/// DISK_PERFORMANCE on every Windows of 64 bits.
pub const DISK_RECORD: usize = 88;

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}
fn i64_at(b: &[u8], at: usize) -> i64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[at..at + 8]);
    i64::from_le_bytes(a)
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct Clocks {
    pub max: f64,
    pub now: f64,
    /// the lowest limit of any processor, in per cent of its maximum
    pub limit_pct: f64,
}

pub fn clocks(b: &[u8]) -> Option<Clocks> {
    let v: Vec<(f64, f64, f64)> = b.chunks_exact(POWER_RECORD).map(|r| (f64::from(u32_at(r, 4)), f64::from(u32_at(r, 8)), f64::from(u32_at(r, 12)))).filter(|(m, _, _)| *m > 0.0).collect();
    if v.is_empty() {
        return None;
    }
    let n = v.len() as f64;
    let limit = v.iter().map(|(m, _, l)| if *l > 0.0 { 100.0 * l / m } else { 100.0 }).fold(f64::MAX, f64::min);
    Some(Clocks { max: v.iter().map(|x| x.0).sum::<f64>() / n, now: v.iter().map(|x| x.1).sum::<f64>() / n, limit_pct: limit.min(100.0) })
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub struct DiskCounters {
    /// units of 100 ns
    pub idle: i64,
    pub query: i64,
    pub queue: u32,
}

/// BytesRead, BytesWritten, ReadTime, WriteTime, IdleTime (i64 each), ReadCount, WriteCount, QueueDepth, SplitCount (u32 each), QueryTime (i64).
pub fn disk_counters(b: &[u8]) -> Option<DiskCounters> {
    (b.len() >= 64).then(|| DiskCounters { idle: i64_at(b, 32), queue: u32_at(b, 48), query: i64_at(b, 56) })
}

/// The part of the time between two readings in which the disk was not idle.
pub fn busy_pct(a: &DiskCounters, b: &DiskCounters) -> Option<f64> {
    let (idle, total) = (b.idle - a.idle, b.query - a.query);
    (total > 0 && idle >= 0).then(|| (100.0 * (1.0 - idle as f64 / total as f64)).clamp(0.0, 100.0))
}

/// The drive letter of a path such as `D:\models` or `\\?\D:\models`.
pub fn drive_of(path: &str) -> Option<char> {
    let p = path.strip_prefix(r"\\?\").unwrap_or(path).as_bytes();
    (p.len() >= 2 && p[1] == b':' && p[0].is_ascii_alphabetic()).then(|| (p[0] as char).to_ascii_uppercase())
}

#[cfg(windows)]
pub mod sys {
    use super::super::value::*;
    use super::*;
    use std::ffi::c_void;

    #[link(name = "powrprof")]
    extern "system" {
        fn CallNtPowerInformation(level: i32, input: *const c_void, input_len: u32, output: *mut c_void, output_len: u32) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateFileW(name: *const u16, access: u32, share: u32, security: *const c_void, disposition: u32, flags: u32, template: *mut c_void) -> *mut c_void;
        fn DeviceIoControl(h: *mut c_void, code: u32, input: *const c_void, input_len: u32, output: *mut c_void, output_len: u32, returned: *mut u32, overlapped: *mut c_void) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
        fn GetActiveProcessorCount(group: u16) -> u32;
    }
    const PROCESSOR_INFORMATION: i32 = 11;
    const IOCTL_DISK_PERFORMANCE: u32 = 0x0007_0020;
    const FILE_SHARE_READ_WRITE: u32 = 3;
    const OPEN_EXISTING: u32 = 3;
    const ALL_PROCESSOR_GROUPS: u16 = 0xffff;

    pub struct State {
        drive: Option<char>,
        last: Option<DiskCounters>,
    }

    fn read_clocks() -> Option<Clocks> {
        // SAFETY: the buffer has room for one record per logical processor and its size is given; no input buffer, as documented.
        unsafe {
            let n = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS).clamp(1, 4096) as usize;
            let mut b = vec![0u8; n * POWER_RECORD];
            (CallNtPowerInformation(PROCESSOR_INFORMATION, std::ptr::null(), 0, b.as_mut_ptr().cast(), b.len() as u32) == 0).then(|| clocks(&b))?
        }
    }

    fn read_disk(drive: char) -> Option<DiskCounters> {
        let name: Vec<u16> = format!(r"\\.\{drive}:").encode_utf16().chain([0]).collect();
        // u64 so that the buffer has the alignment of the structure
        let mut b = [0u64; DISK_RECORD / 8];
        let mut got = 0u32;
        // SAFETY: a NUL-terminated name, access 0 (statistics only), an output buffer of the size given, the handle is closed.
        unsafe {
            let h = CreateFileW(name.as_ptr(), 0, FILE_SHARE_READ_WRITE, std::ptr::null(), OPEN_EXISTING, 0, std::ptr::null_mut());
            if h.is_null() || h as isize == -1 {
                return None;
            }
            let ok = DeviceIoControl(h, IOCTL_DISK_PERFORMANCE, std::ptr::null(), 0, b.as_mut_ptr().cast(), DISK_RECORD as u32, &mut got, std::ptr::null_mut());
            CloseHandle(h);
            if ok == 0 {
                return None;
            }
        }
        let bytes: Vec<u8> = b.iter().flat_map(|w| w.to_le_bytes()).collect();
        disk_counters(&bytes[..(got as usize).min(DISK_RECORD)])
    }

    impl State {
        pub fn new(models: &str) -> State {
            State { drive: drive_of(models), last: None }
        }

        pub fn read(&mut self) -> Vec<(&'static str, Val)> {
            let c = read_clocks();
            let d = self.drive.and_then(read_disk);
            let busy = match (&self.last, &d) {
                (_, None) => Val::No(NOT_REPORTED),
                (None, Some(_)) => Val::No(SECOND),
                (Some(a), Some(b)) => Val::of(busy_pct(a, b), NOT_REPORTED),
            };
            self.last = d;
            vec![
                ("cpu_mhz", Val::of(c.map(|c| c.now), NOT_REPORTED)),
                ("cpu_max_mhz", Val::of(c.map(|c| c.max), NOT_REPORTED)),
                ("cpu_limit_pct", Val::of(c.map(|c| c.limit_pct), NOT_REPORTED)),
                ("temp_c", Val::No(NEEDS_ADMIN)),
                ("disk_busy_pct", busy),
                ("disk_queue", Val::of(d.map(|d| f64::from(d.queue)), NOT_REPORTED)),
            ]
        }
    }
}
