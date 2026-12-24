// The ONE helper that says which machine a CI job ran on: CPU model, instruction-set extensions and the SVE vector length.
// Used by tools/ci-report.js (the top of EVERY report, human summary and JSON) and by tools/ci-compare.js / ci-compare-run.js (the
// `comparison.machine` block). Pure parsing functions (tested with real samples in tools/fixtures/machine/) plus `collectMachine(deps)`
// that takes its readers as arguments, so that every platform can be tested on any machine. No network, no third-party program.
//
//   Linux x86-64   /proc/cpuinfo ("model name", "flags")
//   Linux ARM64    /proc/cpuinfo ("CPU implementer", "CPU part", "Features"): the part number is looked up in ARM_PARTS (the kernel prints no
//                  model name on ARM); `lscpu` ("Model name") is the fallback for a part this table does not know
//   macOS          `sysctl -n machdep.cpu.brand_string` and the hw.optional.* keys
//   anything else  os.cpus()[0].model (Windows as before); the extensions then come from what the program itself reported, if anything
//   SVE length     /proc/sys/abi/sve_default_vector_length (BYTES; reported in BITS). It is the DEFAULT length the kernel gives a new
//                  process, which is at most the hardware maximum: it is not a proof of the hardware vector length. null where unknown.
"use strict";

const round = (x, d = 0) => { const p = 10 ** d; return Math.round(x * p) / p; };

// ---- ARM: implementer + part -> name (Arm Ltd. is 0x41). Only parts that exist in cloud and phone-class machines; unknown parts stay unknown.
const ARM_IMPLEMENTERS = { 0x41: "Arm", 0x51: "Qualcomm", 0x61: "Apple", 0xc0: "Ampere", 0x46: "Fujitsu", 0x48: "HiSilicon", 0x4e: "NVIDIA", 0x43: "Cavium", 0x50: "APM" };
const ARM_PARTS = {
  0x41: {
    0xd03: "Cortex-A53", 0xd04: "Cortex-A35", 0xd05: "Cortex-A55", 0xd07: "Cortex-A57", 0xd08: "Cortex-A72", 0xd09: "Cortex-A73", 0xd0a: "Cortex-A75",
    0xd0b: "Cortex-A76", 0xd0c: "Neoverse-N1", 0xd0d: "Cortex-A77", 0xd40: "Neoverse-V1", 0xd41: "Cortex-A78", 0xd44: "Cortex-X1", 0xd46: "Cortex-A510",
    0xd47: "Cortex-A710", 0xd48: "Cortex-X2", 0xd49: "Neoverse-N2", 0xd4a: "Neoverse-E1", 0xd4b: "Cortex-A78C", 0xd4d: "Cortex-A715", 0xd4e: "Cortex-X3",
    0xd4f: "Neoverse-V2", 0xd80: "Cortex-A520", 0xd81: "Cortex-A720", 0xd82: "Cortex-X4", 0xd84: "Neoverse-V3", 0xd85: "Cortex-X925", 0xd87: "Cortex-A725",
    0xd8e: "Neoverse-N3",
  },
  0xc0: { 0xac3: "AmpereOne", 0xac4: "AmpereOne" },
};
const hexNum = (s) => { const v = parseInt(String(s).trim(), 16); return Number.isFinite(v) ? v : null; };
// The distinct "implementer/part" pairs of /proc/cpuinfo (one per logical CPU; big.LITTLE machines have several), in order of appearance.
function armPartsOf(text) {
  const out = [];
  let imp = null;
  for (const l of String(text || "").split(/\r?\n/)) {
    let m = /^CPU implementer\s*:\s*(\S+)/.exec(l);
    if (m) { imp = hexNum(m[1]); continue; }
    m = /^CPU part\s*:\s*(\S+)/.exec(l);
    if (m && imp !== null) {
      const part = hexNum(m[1]);
      if (part !== null && !out.some((x) => x.imp === imp && x.part === part)) out.push({ imp, part });
    }
  }
  return out;
}
function armModelFromParts(parts) {
  if (!parts.length) return null;
  const names = parts.map((p) => (ARM_PARTS[p.imp] && ARM_PARTS[p.imp][p.part]) || null);
  if (names.some((n) => !n)) return null; // one unknown part: the caller falls back to lscpu instead of printing a half answer
  return [...new Set(names)].join(" + ");
}

// ---- extensions: logical name -> flag in /proc/cpuinfo
const X86_FLAGS = { avx2: "avx2", fma: "fma", f16c: "f16c", avx512f: "avx512f", avx512bw: "avx512bw", avx512_vnni: "avx512_vnni", avx_vnni: "avx_vnni", amx_tile: "amx_tile" };
const ARM_FLAGS = { neon: "asimd", dotprod: "asimddp", fp16: "asimdhp", i8mm: "i8mm", bf16: "bf16", sve: "sve", sve2: "sve2" };
const ARM_ORDER = ["neon", "dotprod", "fp16", "i8mm", "bf16", "sve", "sve2"];

function parseCpuInfo(text) {
  const t = String(text || "");
  const model = (/^model name\s*:\s*(.+)$/m.exec(t) || [])[1] || null;
  const flagsLine = (/^flags\s*:\s*(.+)$/m.exec(t) || [])[1];
  const featLine = (/^Features\s*:\s*(.+)$/m.exec(t) || [])[1];
  const set = new Set((flagsLine || featLine || "").trim().split(/\s+/).filter(Boolean));
  const arch = flagsLine ? "x86" : featLine ? "arm" : null;
  const table = arch === "x86" ? X86_FLAGS : arch === "arm" ? ARM_FLAGS : {};
  const flags = {};
  for (const [k, f] of Object.entries(table)) flags[k] = set.has(f);
  // every AVX-512 sub-feature the kernel lists (avx512f, avx512bw, avx512vl, avx512_vnni, avx512_bf16, ...), not only the fixed table
  const avx512 = arch === "x86" ? [...set].filter((f) => /^avx512/.test(f)).sort() : [];
  const parts = arch === "arm" ? armPartsOf(t) : [];
  return { model: model ? model.trim() : null, arch, flags, avx512, arm_parts: parts, part_model: armModelFromParts(parts) };
}
// `lscpu` prints "Model name:  Neoverse-N2" on ARM Linux, where /proc/cpuinfo has no model name
function parseLscpuModel(text) { const m = /^Model name:\s*(.+)$/m.exec(String(text || "")); return m ? m[1].trim() : null; }
// macOS: lines "key: value" of `sysctl` for the few keys read
function parseSysctl(text) {
  const kv = {};
  for (const l of String(text || "").split(/\r?\n/)) { const m = /^([\w.]+):\s*(.*)$/.exec(l.trim()); if (m) kv[m[1]] = m[2]; }
  const on = (k) => kv[k] === "1";
  return {
    model: kv["machdep.cpu.brand_string"] || null,
    arch: "arm",
    flags: {
      neon: on("hw.optional.neon") || on("hw.optional.AdvSIMD"), dotprod: on("hw.optional.arm.FEAT_DotProd"), fp16: on("hw.optional.arm.FEAT_FP16"),
      i8mm: on("hw.optional.arm.FEAT_I8MM"), bf16: on("hw.optional.arm.FEAT_BF16"), sve: on("hw.optional.arm.FEAT_SVE"), sve2: on("hw.optional.arm.FEAT_SVE2"),
    },
    ncpu: kv["hw.ncpu"] ? +kv["hw.ncpu"] : null,
    memsize: kv["hw.memsize"] ? +kv["hw.memsize"] : null,
  };
}
// /proc/sys/abi/sve_default_vector_length holds BYTES ("16", "32", "64"); the answer is in BITS. Anything that is not a positive multiple
// of 16 bytes (128 bits, the SVE granule) is "unknown" (null), never a guess.
function parseSveBytes(text) {
  const s = String(text == null ? "" : text).trim();
  if (!/^\d{1,5}$/.test(s)) return null;
  const b = +s;
  return b > 0 && b % 16 === 0 ? b * 8 : null;
}

// Extensions as a flat, ordered, lower-case list ("avx2", "fma", ..., "avx512bw", ...; "neon", "dotprod", ...).
function extensionList(info) {
  if (info.arch === "x86") {
    const base = Object.keys(X86_FLAGS).filter((k) => info.flags[k] && !k.startsWith("avx512"));
    return [...base, ...info.avx512.map((f) => f)];
  }
  if (info.arch === "arm") return ARM_ORDER.filter((k) => info.flags[k]);
  return [];
}

// deps: { platform, arch, cpus (os.cpus()), totalmem, readFile(p)->string|null, run(cmd,args)->string|null }
function collectMachine(deps) {
  const { platform, arch, cpus, totalmem } = deps;
  let info = { model: null, arch: null, flags: {}, avx512: [], arm_parts: [], part_model: null };
  let source = null;
  let sveBits = null;
  if (platform === "linux") {
    info = { ...info, ...parseCpuInfo(deps.readFile("/proc/cpuinfo")) };
    if (info.model) source = "/proc/cpuinfo model name";
    else if (info.part_model) { info.model = info.part_model; source = "/proc/cpuinfo CPU implementer + CPU part"; }
    else {
      const l = parseLscpuModel(deps.run("lscpu", []));
      if (l) { info.model = l; source = "lscpu"; }
    }
    if (info.arch === "arm") sveBits = parseSveBytes(deps.readFile("/proc/sys/abi/sve_default_vector_length"));
  } else if (platform === "darwin") {
    const keys = ["machdep.cpu.brand_string", "hw.ncpu", "hw.memsize", "hw.optional.neon", "hw.optional.AdvSIMD", "hw.optional.arm.FEAT_DotProd", "hw.optional.arm.FEAT_FP16", "hw.optional.arm.FEAT_I8MM", "hw.optional.arm.FEAT_BF16", "hw.optional.arm.FEAT_SVE", "hw.optional.arm.FEAT_SVE2"];
    const lines = keys.map((k) => { const v = deps.run("sysctl", ["-n", k]); return v === null ? "" : `${k}: ${String(v).trim()}`; }).join("\n");
    info = { ...info, ...parseSysctl(lines) };
    if (info.model) source = "sysctl machdep.cpu.brand_string";
  }
  if (!info.model && cpus && cpus[0]) { info.model = String(cpus[0].model || "").trim() || null; if (info.model) source = "os.cpus()"; }
  const exts = extensionList(info);
  const on = Object.entries(info.flags).filter(([, v]) => v).map(([k]) => k.toUpperCase());
  return {
    platform, arch,
    cpu_model: info.model,
    cpu_model_source: source,
    cpu_arch_family: info.arch, // "x86" | "arm" | null (Windows: the OS readers above do not know)
    cpu_extensions: info.arch ? exts : null, // null = unknown on this platform, [] = known and none of the listed ones
    sve_vector_length_bits: sveBits,
    logical_cores: cpus ? cpus.length : 0,
    ram_gib: round(totalmem / 2 ** 30, 1),
    cpu_flags: info.flags,
    cpu_flags_present: on,
    note: "The CPU of a GitHub-hosted runner varies between runs (different generations are in the same pool): read the model and the flags of each run.",
  };
}

// ---- a47: facts the speed and memory questions need (cache sizes, performance/efficiency cores, memory limit of the container, swap, free RAM, free
// disk, clock). Collected from the OS only (no program is run besides `sysctl`, and only on macOS). EVERY fact is optional: null = not readable.
// deps (all optional): readFile(p), run(cmd, args), freemem (bytes, os.freemem()), freeDiskBytes(path) -> bytes|null, cwd.
const KIB = 1024;
// "32K", "1024K", "32M", "1G" (the size files of /sys/.../cache/index*/size) -> bytes; anything else null
function parseCacheSize(text) {
  const m = /^(\d{1,9})\s*([KMG]?)B?$/i.exec(String(text == null ? "" : text).trim());
  if (!m) return null;
  const n = +m[1];
  const mult = { "": 1, K: KIB, M: KIB ** 2, G: KIB ** 3 }[m[2].toUpperCase()];
  return n > 0 ? n * mult : null;
}
const wholeNum = (t) => { const s = String(t == null ? "" : t).trim(); return /^\d{1,18}$/.test(s) ? +s : null; };
// the cgroup memory limit: v2 "max" or a number; v1 a number where a huge one (>= 2^60, the page-rounded "no limit") means unlimited.
// -> { bytes: number|null, unlimited: boolean|null }
function parseCgroupLimit(text) {
  const s = String(text == null ? "" : text).trim();
  if (s === "") return { bytes: null, unlimited: null };
  if (s === "max") return { bytes: null, unlimited: true };
  // the v1 "no limit" value (9223372036854771712) is above 2^53: compare it as a BigInt, a Number would lose it
  if (/^[0-9]+$/.test(s) && BigInt(s) >= 2n ** 60n) return { bytes: null, unlimited: true };
  const n = wholeNum(s);
  if (n === null || n <= 0) return { bytes: null, unlimited: null };
  if (n >= 2 ** 60) return { bytes: null, unlimited: true };
  return { bytes: n, unlimited: false };
}
// "SwapTotal:   2097148 kB" style lines of /proc/meminfo
function parseMeminfoKb(text, key) {
  const m = new RegExp("^" + key + ":\\s*(\\d{1,15})\\s*kB", "m").exec(String(text || ""));
  return m ? +m[1] * KIB : null;
}
// macOS `sysctl -n vm.swapusage`: "total = 1024.00M  used = 0.00M  free = 1024.00M  (encrypted)"
function parseSwapUsage(text) {
  const m = /total\s*=\s*([\d.]+)\s*([KMG])/i.exec(String(text || ""));
  if (!m) return null;
  return Math.round(parseFloat(m[1]) * { K: KIB, M: KIB ** 2, G: KIB ** 3 }[m[2].toUpperCase()]);
}
const tryRead = (deps, p) => { try { return deps.readFile ? deps.readFile(p) : null; } catch (_) { return null; } };
const tryRun = (deps, c, a) => { try { return deps.run ? deps.run(c, a) : null; } catch (_) { return null; } };

function collectExtraFacts(deps) {
  const f = {
    cache_l1d_bytes: null, cache_l1i_bytes: null, cache_l2_bytes: null, cache_l3_bytes: null,
    performance_cores: null, efficiency_cores: null,
    cgroup_memory_limit_bytes: null, cgroup_memory_unlimited: null,
    swap_total_bytes: null, free_ram_bytes: null, free_disk_bytes: null,
    cpu_mhz_now: null, cpu_mhz_max: null,
  };
  const platform = deps.platform;
  if (platform === "linux") {
    for (let i = 0; i < 8; i++) {
      const base = `/sys/devices/system/cpu/cpu0/cache/index${i}/`;
      const size = parseCacheSize(tryRead(deps, base + "size"));
      if (size === null) continue;
      const level = wholeNum(tryRead(deps, base + "level"));
      const type = String(tryRead(deps, base + "type") || "").trim().toLowerCase();
      if (level === 1 && type === "data") f.cache_l1d_bytes = size;
      else if (level === 1 && type === "instruction") f.cache_l1i_bytes = size;
      else if (level === 2 && f.cache_l2_bytes === null) f.cache_l2_bytes = size;
      else if (level === 3 && f.cache_l3_bytes === null) f.cache_l3_bytes = size;
    }
    let cg = parseCgroupLimit(tryRead(deps, "/sys/fs/cgroup/memory.max"));
    if (cg.unlimited === null) cg = parseCgroupLimit(tryRead(deps, "/sys/fs/cgroup/memory/memory.limit_in_bytes"));
    f.cgroup_memory_limit_bytes = cg.bytes; f.cgroup_memory_unlimited = cg.unlimited;
    const mi = tryRead(deps, "/proc/meminfo");
    f.swap_total_bytes = parseMeminfoKb(mi, "SwapTotal");
    f.free_ram_bytes = parseMeminfoKb(mi, "MemAvailable");
    const mhz = /^cpu MHz\s*:\s*([\d.]+)/m.exec(String(tryRead(deps, "/proc/cpuinfo") || ""));
    if (mhz) f.cpu_mhz_now = Math.round(parseFloat(mhz[1]));
    const maxKhz = wholeNum(tryRead(deps, "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq"));
    if (maxKhz) f.cpu_mhz_max = Math.round(maxKhz / 1000);
    const curKhz = wholeNum(tryRead(deps, "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"));
    if (curKhz && f.cpu_mhz_now === null) f.cpu_mhz_now = Math.round(curKhz / 1000);
  } else if (platform === "darwin") {
    const sc = (k) => wholeNum(tryRun(deps, "sysctl", ["-n", k]));
    f.cache_l1d_bytes = sc("hw.l1dcachesize"); f.cache_l1i_bytes = sc("hw.l1icachesize"); f.cache_l2_bytes = sc("hw.l2cachesize"); f.cache_l3_bytes = sc("hw.l3cachesize");
    f.performance_cores = sc("hw.perflevel0.physicalcpu"); f.efficiency_cores = sc("hw.perflevel1.physicalcpu");
    f.swap_total_bytes = parseSwapUsage(tryRun(deps, "sysctl", ["-n", "vm.swapusage"]));
    const hz = sc("hw.cpufrequency"), hzMax = sc("hw.cpufrequency_max"); // Intel Macs only: Apple Silicon has neither key
    if (hz) f.cpu_mhz_now = Math.round(hz / 1e6);
    if (hzMax) f.cpu_mhz_max = Math.round(hzMax / 1e6);
  }
  // a zero cache size, core count or clock is "not reported", not a measurement (a swap of 0 bytes IS a measurement: no swap)
  for (const k of Object.keys(f)) if (f[k] === 0 && /^(cache_|performance_|efficiency_|cpu_mhz)/.test(k)) f[k] = null;
  if (f.free_ram_bytes === null && typeof deps.freemem === "number" && deps.freemem > 0) f.free_ram_bytes = Math.round(deps.freemem);
  if (typeof deps.freeDiskBytes === "function") {
    try { const d = deps.freeDiskBytes(deps.cwd || "."); if (typeof d === "number" && d >= 0 && Number.isFinite(d)) f.free_disk_bytes = Math.round(d); } catch (_) {}
  }
  return f;
}

// One line for the top of every human report. `m` is a collectMachine() result; `programFeatures` (optional) is the `features` object that the
// program itself printed (BURITI-CI-MACHINE), used only where the OS readers know no extensions (Windows).
function summaryLine(m, programFeatures) {
  let ext = m.cpu_extensions;
  let from = "";
  if (ext == null && programFeatures && typeof programFeatures === "object") {
    ext = Object.entries(programFeatures).filter(([, v]) => v === true).map(([k]) => k);
    from = " (as reported by the program)";
  }
  const extText = ext == null ? "unknown" : ext.length ? ext.join(", ") : "none of the listed ones";
  const sve = m.sve_vector_length_bits == null ? "unknown or none" : m.sve_vector_length_bits + " bits";
  return `CPU: ${m.cpu_model || "unknown"}; extensions: ${extText}${from}; SVE vector length: ${sve}`;
}

module.exports = {
  ARM_PARTS, ARM_IMPLEMENTERS, X86_FLAGS, ARM_FLAGS,
  armPartsOf, armModelFromParts, parseCpuInfo, parseLscpuModel, parseSysctl, parseSveBytes, extensionList, collectMachine, summaryLine,
  parseCacheSize, parseCgroupLimit, parseMeminfoKb, parseSwapUsage, collectExtraFacts,
};
