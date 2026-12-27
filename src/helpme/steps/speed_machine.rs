//! The machine block of the step "speed": the facts that explain a speed (chip, cores by kind, memory, system version, GPU, instructions the
//! system reports, power source, slow-down). No user name, computer name, path or serial number: only the values listed here are read.

use super::{machine, speed_hooks, Ctx};

#[cfg(target_os = "macos")]
fn sysctl(name: &str) -> Option<String> {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", name]).output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !s.is_empty()).then_some(s)
}

/// Cores by kind: "8 logical, 8 physical; 4 Performance + 4 Efficiency".
fn cores_line() -> String {
    let c = speed_hooks::cores();
    let mut s = format!("{} logical, {} physical", c.logical, c.physical.map_or("?".to_string(), |p| p.to_string()));
    #[cfg(target_os = "macos")]
    {
        let kinds: Vec<String> = (0..4)
            .filter_map(|i| {
                let n = sysctl(&format!("hw.perflevel{i}.physicalcpu"))?;
                Some(format!("{n} {}", sysctl(&format!("hw.perflevel{i}.name")).unwrap_or_else(|| format!("level {i}"))))
            })
            .collect();
        if !kinds.is_empty() {
            s.push_str(&format!("; {}", kinds.join(" + ")));
            return s;
        }
    }
    match c.perf_logical {
        Some(p) => s.push_str(&format!("; {p} logical processors of the fast class, {} of the slow one", c.logical.saturating_sub(p))),
        None => s.push_str("; the cores look alike to this system"),
    }
    s
}

/// The instructions the SYSTEM reports beyond the ones the kernels look for (SME, SVE, bf16).
fn system_features() -> String {
    #[cfg(target_os = "macos")]
    {
        let v: Vec<&str> = [("FEAT_DotProd", "dotprod"), ("FEAT_I8MM", "i8mm"), ("FEAT_BF16", "bf16"), ("FEAT_FP16", "fp16"), ("FEAT_SME", "sme"), ("FEAT_SME2", "sme2")]
            .iter()
            .filter(|(k, _)| sysctl(&format!("hw.optional.arm.{k}")).as_deref() == Some("1"))
            .map(|(_, n)| *n)
            .collect();
        if v.is_empty() { "none of dotprod, i8mm, bf16, fp16, sme, sme2 reported".to_string() } else { v.join(" ") }
    }
    #[cfg(target_os = "linux")]
    {
        let info = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
        linux_features(&info)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        "not reported by this system".to_string()
    }
}

/// The features that matter for speed out of the text of `/proc/cpuinfo` (pure; compiled everywhere for the tests).
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
pub(super) fn linux_features(info: &str) -> String {
    const WANT: [&str; 18] = ["avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512_vnni", "avx_vnni", "amx_int8", "asimddp", "i8mm", "bf16", "fphp", "asimdhp", "sve", "sve2", "sme", "sme2"];
    let line = info.lines().find(|l| l.starts_with("flags") || l.starts_with("Features")).and_then(|l| l.split_once(':')).map(|x| x.1).unwrap_or("");
    let have: Vec<&str> = line.split_whitespace().collect();
    let v: Vec<&str> = WANT.iter().copied().filter(|w| have.contains(w)).collect();
    if v.is_empty() {
        "none of the ones looked for".to_string()
    } else {
        v.join(" ")
    }
}

/// macOS: what the system says about heat and the power source ("AC Power" or "Battery Power"); empty elsewhere.
pub fn power_lines() -> Vec<String> {
    #[cfg(target_os = "macos")]
    {
        let pmset = |what: &str| std::process::Command::new("/usr/bin/pmset").args(["-g", what]).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
        pmset_lines(&pmset("batt"), &pmset("therm"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        vec![]
    }
}

/// Only two kinds of line are kept: the power source (the first line of `pmset -g batt`; the others carry a battery id) and speed limits or
/// thermal warnings of `pmset -g therm`.
#[cfg_attr(not(any(target_os = "macos", test)), allow(dead_code))]
pub(super) fn pmset_lines(batt: &str, therm: &str) -> Vec<String> {
    let mut v = vec![];
    if batt.contains("'AC Power'") {
        v.push("Power source: AC power".to_string());
    } else if batt.contains("'Battery Power'") {
        v.push("Power source: battery (the system may run slower; the numbers are better taken with the charger)".to_string());
    }
    for l in therm.lines().map(str::trim).filter(|l| l.contains("Speed_Limit") || l.to_ascii_lowercase().contains("thermal warning")).take(4) {
        v.push(format!("System thermal state: {}", super::clip(l, 120)));
    }
    v
}

pub async fn block(ctx: &Ctx) -> Vec<String> {
    let b = machine::basic(&ctx.st);
    let mut v = vec![
        "Machine (this block explains the numbers below; it holds no name, path or serial number):".to_string(),
        format!("  chip: {}", machine::cpu_brand()),
        format!("  cores: {}", cores_line()),
        format!("  memory: {} MB total, {} MB available now", b.ram_mb, b.ram_free_mb),
        format!("  system: {} {}", sysinfo::System::long_os_version().unwrap_or_else(|| b.os.to_string()), b.arch),
        format!("  instructions found by the engine: {}", machine::extensions()),
        format!("  instructions reported by the system: {}", system_features()),
    ];
    for g in machine::gpus_json().await {
        let sw = if g["software"] == true { ", software renderer" } else { "" };
        v.push(format!("  GPU: {} ({}{sw})", g["name"].as_str().unwrap_or("?"), g["backend"].as_str().unwrap_or("?")));
    }
    v.extend(power_lines().into_iter().map(|l| format!("  {l}")));
    v
}
