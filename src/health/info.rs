//! What the computer is: the same table idea as a reading, for facts that do not change while a model works.

use std::path::{Path, PathBuf};

use super::value::*;

pub const KEYS: [&str; 14] = ["os", "kernel", "arch", "cpu", "cores", "threads", "instructions", "mem_total_mb", "disk_kind", "disk_format", "disk_total_gb", "disk_free_gb", "gpu", "up_hours"];

pub struct DiskFacts {
    pub kind: Option<&'static str>,
    pub format: String,
    pub total: u64,
    pub free: u64,
    /// `/dev/...` on Linux; never shown (it is not private, only useless to a person)
    #[allow(dead_code)]
    pub device: String,
}

/// The disk that holds a folder (or, when it does not exist yet, its nearest parent): the longest mount point that is a parent of it.
pub fn disk_of(dir: &Path) -> Option<DiskFacts> {
    let canon = dir.ancestors().find_map(|a| std::fs::canonicalize(a).ok())?;
    let text = canon.to_string_lossy().to_string();
    let p = PathBuf::from(text.strip_prefix(r"\\?\").unwrap_or(&text));
    let disks = sysinfo::Disks::new_with_refreshed_list();
    disks.list().iter().filter(|d| p.starts_with(d.mount_point())).max_by_key(|d| d.mount_point().as_os_str().len()).map(|d| DiskFacts {
        kind: match d.kind() {
            sysinfo::DiskKind::SSD => Some("SSD"),
            sysinfo::DiskKind::HDD => Some("HDD"),
            sysinfo::DiskKind::Unknown(_) => None,
        },
        format: d.file_system().to_string_lossy().to_string(),
        total: d.total_space(),
        free: d.available_space(),
        device: d.name().to_string_lossy().to_string(),
    })
}

/// `gpus` = the answer of the slow source (`events.rs`): None while it has not come.
pub fn read(models: &Path, gpus: Option<&[String]>) -> Table {
    let mut t = Table::new(&KEYS);
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    sys.refresh_cpu_all();
    let own = |o: Option<String>| Val::text_of(o.as_deref(), NOT_REPORTED);
    t.set("os", own(sysinfo::System::long_os_version()));
    t.set("kernel", own(sysinfo::System::kernel_version()));
    t.set("arch", Val::Text(std::env::consts::ARCH.into()));
    t.set("cpu", Val::text_of(sys.cpus().first().map(|c| c.brand()), NOT_REPORTED));
    t.set("cores", Val::of(sys.physical_core_count().map(|n| n as f64), NOT_REPORTED));
    t.set("threads", Val::of(std::thread::available_parallelism().ok().map(|n| n.get() as f64), NOT_REPORTED));
    t.set("instructions", Val::text_of(Some(&crate::helpme::steps::machine::extensions()), NOT_REPORTED));
    t.set("mem_total_mb", Val::of((sys.total_memory() > 0).then(|| sys.total_memory() as f64 / 1_048_576.0), NOT_REPORTED));
    match disk_of(models) {
        Some(d) => {
            t.set("disk_kind", Val::text_of(d.kind, NOT_REPORTED));
            t.set("disk_format", Val::text_of(Some(&d.format), NOT_REPORTED));
            t.set("disk_total_gb", Val::of(Some(d.total as f64 / 1e9), NOT_REPORTED));
            t.set("disk_free_gb", Val::of(Some(d.free as f64 / 1e9), NOT_REPORTED));
        }
        None => ["disk_kind", "disk_format", "disk_total_gb", "disk_free_gb"].into_iter().for_each(|k| t.set(k, Val::No(NOT_REPORTED))),
    }
    t.set(
        "gpu",
        match gpus {
            None => Val::No(NOT_YET),
            Some(v) => Val::text_of(Some(&v.join("; ")), NOT_REPORTED),
        },
    );
    t.set("up_hours", Val::of(Some(sysinfo::System::uptime() as f64 / 3600.0), NOT_REPORTED));
    t
}

/// "NVIDIA GeForce 940MX (4096 MB)": one text per card.
pub fn gpu_words(name: &str, vram_mb: Option<u64>) -> String {
    match vram_mb {
        Some(m) => format!("{name} ({m} MB)"),
        None => name.to_string(),
    }
}
