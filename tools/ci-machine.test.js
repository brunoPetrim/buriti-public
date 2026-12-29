// Tests of tools/ci-machine.js (CPU model, extensions, SVE vector length). Run: node --test tools/ci-machine.test.js
// Samples: tools/fixtures/machine/ (hand-written in the real kernel/lscpu/sysctl format; see the README there).
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("assert");
const fs = require("fs");
const path = require("path");
const M = require("./ci-machine.js");

const fx = (n) => fs.readFileSync(path.join(__dirname, "fixtures", "machine", n), "utf8");
const cpus = (n, model = "x") => Array.from({ length: n }, () => ({ model }));
const GiB = 2 ** 30;
// fake readers: files = { path: text }, cmds = { "cmd arg...": text }
const deps = (platform, arch, files, cmds, n = 4) => ({
  platform, arch, cpus: cpus(n), totalmem: 16 * GiB,
  readFile: (p) => (p in files ? files[p] : null),
  run: (c, a) => { const k = [c, ...a].join(" "); return k in cmds ? cmds[k] : null; },
});

test("Neoverse-N2: the model comes from the CPU part number, not from os.cpus (the old 'unknown')", () => {
  const m = M.collectMachine(deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-neoverse-n2.txt"), "/proc/sys/abi/sve_default_vector_length": fx("sve-default-vector-length-n2.txt") }, {}));
  assert.strictEqual(m.cpu_model, "Neoverse-N2");
  assert.match(m.cpu_model_source, /CPU part/);
  assert.deepStrictEqual(m.cpu_extensions, ["neon", "dotprod", "fp16", "i8mm", "bf16", "sve", "sve2"]);
  assert.strictEqual(m.sve_vector_length_bits, 128);
  assert.strictEqual(m.cpu_arch_family, "arm");
  assert.ok(m.cpu_flags_present.includes("SVE2") && m.cpu_flags_present.includes("DOTPROD"), "the old field stays");
});

test("Neoverse-V3: 256-bit SVE from 32 bytes", () => {
  const m = M.collectMachine(deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-neoverse-v3.txt"), "/proc/sys/abi/sve_default_vector_length": fx("sve-default-vector-length-v3.txt") }, {}));
  assert.strictEqual(m.cpu_model, "Neoverse-V3");
  assert.strictEqual(m.sve_vector_length_bits, 256);
});

test("a part this table does not know falls back to lscpu; a mix of known parts lists both; with nothing it is os.cpus() or null", () => {
  const unk = M.collectMachine(deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-arm-unknown-part.txt") }, { lscpu: fx("lscpu-neoverse-n2.txt") }));
  assert.strictEqual(unk.cpu_model, "Neoverse-N2");
  assert.strictEqual(unk.cpu_model_source, "lscpu");
  assert.strictEqual(unk.sve_vector_length_bits, null, "no sve file: unknown, not 0");
  const bl = M.collectMachine(deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-arm-big-little.txt") }, {}));
  assert.strictEqual(bl.cpu_model, "Cortex-A55 + Cortex-A76");
  const none = M.collectMachine({ ...deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-arm-unknown-part.txt") }, {}), cpus: [] });
  assert.strictEqual(none.cpu_model, null);
});

test("x86 EPYC: model name, AVX2 family, no AVX-512 on the 7763, all AVX-512 words on the 9V74, no SVE", () => {
  const a = M.collectMachine(deps("linux", "x64", { "/proc/cpuinfo": fx("cpuinfo-epyc-7763.txt") }, {}));
  assert.strictEqual(a.cpu_model, "AMD EPYC 7763 64-Core Processor");
  assert.strictEqual(a.cpu_model_source, "/proc/cpuinfo model name");
  assert.deepStrictEqual(a.cpu_extensions, ["avx2", "fma", "f16c"]);
  assert.strictEqual(a.sve_vector_length_bits, null);
  const b = M.collectMachine(deps("linux", "x64", { "/proc/cpuinfo": fx("cpuinfo-epyc-9v74.txt") }, {}));
  assert.deepStrictEqual(b.cpu_extensions, ["avx2", "fma", "f16c", "avx512_bf16", "avx512_bitalg", "avx512_vbmi2", "avx512_vnni", "avx512_vpopcntdq", "avx512bw", "avx512cd", "avx512dq", "avx512f", "avx512vbmi", "avx512vl"]);
  assert.ok(!b.cpu_extensions.includes("avx_vnni"));
});

test("macOS Apple M1 sysctl text", () => {
  const keys = Object.fromEntries(fx("sysctl-apple-m1.txt").trim().split("\n").map((l) => { const i = l.indexOf(": "); return ["sysctl -n " + l.slice(0, i), l.slice(i + 2)]; }));
  const m = M.collectMachine(deps("darwin", "arm64", {}, keys, 3));
  assert.strictEqual(m.cpu_model, "Apple M1 (Virtual)");
  assert.deepStrictEqual(m.cpu_extensions, ["neon", "dotprod", "fp16"]);
  assert.strictEqual(m.sve_vector_length_bits, null);
  assert.strictEqual(m.logical_cores, 3);
});

test("Windows (or any other platform): os.cpus model as before, extensions unknown (null), never a made-up list", () => {
  const d = { platform: "win32", arch: "x64", cpus: cpus(4, "  Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz "), totalmem: 8 * GiB, readFile: () => null, run: () => null };
  const m = M.collectMachine(d);
  assert.strictEqual(m.cpu_model, "Intel(R) Core(TM) i7-7500U CPU @ 2.70GHz");
  assert.strictEqual(m.cpu_extensions, null);
  assert.strictEqual(m.sve_vector_length_bits, null);
});

test("SVE length: bytes to bits; junk, zero and non multiples of 16 are unknown", () => {
  assert.strictEqual(M.parseSveBytes("16\n"), 128);
  assert.strictEqual(M.parseSveBytes("64"), 512);
  assert.strictEqual(M.parseSveBytes("0"), null);
  assert.strictEqual(M.parseSveBytes("24"), null);
  assert.strictEqual(M.parseSveBytes("sixteen"), null);
  assert.strictEqual(M.parseSveBytes(null), null);
  assert.strictEqual(M.parseSveBytes(""), null);
});

test("the one-line summary for the top of the report", () => {
  const m = M.collectMachine(deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-neoverse-n2.txt"), "/proc/sys/abi/sve_default_vector_length": "16\n" }, {}));
  assert.strictEqual(M.summaryLine(m), "CPU: Neoverse-N2; extensions: neon, dotprod, fp16, i8mm, bf16, sve, sve2; SVE vector length: 128 bits");
  const w = M.collectMachine({ platform: "win32", arch: "x64", cpus: cpus(2, "Some CPU"), totalmem: GiB, readFile: () => null, run: () => null });
  assert.strictEqual(M.summaryLine(w), "CPU: Some CPU; extensions: unknown; SVE vector length: unknown or none");
  assert.match(M.summaryLine(w, { avx2: true, f16c: true, neon: false }), /extensions: avx2, f16c \(as reported by the program\)/);
});

test("the compare tool still gets the same functions (one helper)", () => {
  const C = require("./ci-compare.js");
  assert.strictEqual(C.collectMachine, M.collectMachine);
  assert.strictEqual(C.parseCpuInfo, M.parseCpuInfo);
});

test("the report carries the fields on top (JSON and human line), from fake readers", () => {
  const R = require("./ci-report.js");
  const d = fs.mkdtempSync(path.join(require("os").tmpdir(), "bci-mach-"));
  const dd = deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-neoverse-n2.txt"), "/proc/sys/abi/sve_default_vector_length": "16\n" }, {});
  const r = R.buildReport(d, {}, dd);
  assert.strictEqual(r.machine.cpu_model, "Neoverse-N2");
  assert.strictEqual(r.machine.sve_vector_length_bits, 128);
  assert.ok(r.machine.cpu_extensions.includes("sve2"));
  const md = R.renderMd(r);
  const lines = md.split("\n");
  const at = lines.findIndex((l) => l.startsWith("CPU: Neoverse-N2; extensions: neon, dotprod"));
  assert.ok(at > 0 && at < 6, "the CPU line is in the first lines, before the machine section");
});

// ---- a47: the extra facts (caches, P/E cores, cgroup limit, swap, free RAM and disk, clock)
const KiB = 1024, MiB = 1024 * 1024;
test("parsers of the extra facts: sizes, cgroup limits (v2 'max', v1 huge number), meminfo, macOS swap; junk is null", () => {
  assert.strictEqual(M.parseCacheSize("32K\n"), 32 * KiB);
  assert.strictEqual(M.parseCacheSize("32768K"), 32 * MiB);
  assert.strictEqual(M.parseCacheSize("32M"), 32 * MiB);
  assert.strictEqual(M.parseCacheSize("0K"), null);
  assert.strictEqual(M.parseCacheSize("big"), null);
  assert.strictEqual(M.parseCacheSize(null), null);
  assert.deepStrictEqual(M.parseCgroupLimit("max\n"), { bytes: null, unlimited: true });
  assert.deepStrictEqual(M.parseCgroupLimit("7516192768\n"), { bytes: 7516192768, unlimited: false });
  assert.deepStrictEqual(M.parseCgroupLimit("9223372036854771712"), { bytes: null, unlimited: true });
  assert.deepStrictEqual(M.parseCgroupLimit(""), { bytes: null, unlimited: null });
  assert.deepStrictEqual(M.parseCgroupLimit("lots"), { bytes: null, unlimited: null });
  assert.strictEqual(M.parseMeminfoKb("MemTotal: 100 kB\nSwapTotal:   2097148 kB\n", "SwapTotal"), 2097148 * KiB);
  assert.strictEqual(M.parseMeminfoKb("SwapTotal: 0 kB\n", "SwapTotal"), 0);
  assert.strictEqual(M.parseMeminfoKb("nothing", "SwapTotal"), null);
  assert.strictEqual(M.parseSwapUsage("total = 1024.00M  used = 3.00M  free = 1021.00M  (encrypted)"), 1024 * MiB);
  assert.strictEqual(M.parseSwapUsage("garbage"), null);
});

test("Linux extra facts from fake /sys and /proc files; swap of 0 is a measurement, an absent file is null", () => {
  const files = {
    "/sys/devices/system/cpu/cpu0/cache/index0/size": "64K\n", "/sys/devices/system/cpu/cpu0/cache/index0/level": "1\n", "/sys/devices/system/cpu/cpu0/cache/index0/type": "Data\n",
    "/sys/devices/system/cpu/cpu0/cache/index1/size": "64K\n", "/sys/devices/system/cpu/cpu0/cache/index1/level": "1\n", "/sys/devices/system/cpu/cpu0/cache/index1/type": "Instruction\n",
    "/sys/devices/system/cpu/cpu0/cache/index2/size": "1024K\n", "/sys/devices/system/cpu/cpu0/cache/index2/level": "2\n", "/sys/devices/system/cpu/cpu0/cache/index2/type": "Unified\n",
    "/sys/devices/system/cpu/cpu0/cache/index3/size": "32M\n", "/sys/devices/system/cpu/cpu0/cache/index3/level": "3\n", "/sys/devices/system/cpu/cpu0/cache/index3/type": "Unified\n",
    "/sys/fs/cgroup/memory.max": "max\n",
    "/proc/meminfo": "MemTotal: 16000000 kB\nMemAvailable:   12582912 kB\nSwapTotal:             0 kB\n",
    "/proc/cpuinfo": "processor : 0\ncpu MHz\t\t: 2445.426\n",
    "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq": "3500000\n",
  };
  const d = { ...deps("linux", "x64", files, {}), freemem: 1, freeDiskBytes: (p) => (p === "/work" ? 30 * 2 ** 30 : null), cwd: "/work" };
  const f = M.collectExtraFacts(d);
  assert.deepStrictEqual([f.cache_l1d_bytes, f.cache_l1i_bytes, f.cache_l2_bytes, f.cache_l3_bytes], [64 * KiB, 64 * KiB, MiB, 32 * MiB]);
  assert.strictEqual(f.cgroup_memory_limit_bytes, null);
  assert.strictEqual(f.cgroup_memory_unlimited, true);
  assert.strictEqual(f.swap_total_bytes, 0);
  assert.strictEqual(f.free_ram_bytes, 12582912 * KiB, "MemAvailable wins over os.freemem");
  assert.strictEqual(f.free_disk_bytes, 30 * 2 ** 30);
  assert.strictEqual(f.cpu_mhz_now, 2445);
  assert.strictEqual(f.cpu_mhz_max, 3500);
  assert.strictEqual(f.performance_cores, null);
  // a v1 cgroup with a real limit, nothing else readable: everything else null, no throw
  const g = M.collectExtraFacts({ ...deps("linux", "arm64", { "/sys/fs/cgroup/memory/memory.limit_in_bytes": "4294967296\n" }, {}), freemem: 5 * MiB });
  assert.strictEqual(g.cgroup_memory_limit_bytes, 4294967296);
  assert.strictEqual(g.cgroup_memory_unlimited, false);
  assert.strictEqual(g.cache_l2_bytes, null);
  assert.strictEqual(g.swap_total_bytes, null);
  assert.strictEqual(g.free_ram_bytes, 5 * MiB, "no /proc/meminfo: os.freemem");
  assert.strictEqual(g.free_disk_bytes, null);
});

test("macOS extra facts from fake sysctl: P and E cores, caches, swap; Apple Silicon has no clock key", () => {
  const keys = { "sysctl -n hw.l1dcachesize": "65536", "sysctl -n hw.l1icachesize": "131072", "sysctl -n hw.l2cachesize": "4194304", "sysctl -n hw.perflevel0.physicalcpu": "4", "sysctl -n hw.perflevel1.physicalcpu": "4", "sysctl -n vm.swapusage": "total = 2048.00M  used = 0.00M  free = 2048.00M  (encrypted)" };
  const f = M.collectExtraFacts({ ...deps("darwin", "arm64", {}, keys), freemem: 3 * 2 ** 30, freeDiskBytes: () => { throw new Error("boom"); } });
  assert.deepStrictEqual([f.cache_l1d_bytes, f.cache_l1i_bytes, f.cache_l2_bytes, f.cache_l3_bytes], [65536, 131072, 4194304, null]);
  assert.deepStrictEqual([f.performance_cores, f.efficiency_cores], [4, 4]);
  assert.strictEqual(f.swap_total_bytes, 2048 * MiB);
  assert.strictEqual(f.cpu_mhz_now, null);
  assert.strictEqual(f.free_ram_bytes, 3 * 2 ** 30);
  assert.strictEqual(f.free_disk_bytes, null, "a failing reader is null, not a crash");
  // every key printing "0" (a runner that reports nothing) is null for caches and cores
  const z = M.collectExtraFacts(deps("darwin", "arm64", {}, Object.fromEntries(Object.keys(keys).map((k) => [k, "0"]))));
  assert.strictEqual(z.cache_l2_bytes, null);
  assert.strictEqual(z.performance_cores, null);
  // Windows: nothing readable, everything null
  const w = M.collectExtraFacts({ platform: "win32", arch: "x64", cpus: [], totalmem: 1, readFile: () => null, run: () => null });
  assert.ok(Object.values(w).every((v) => v === null));
});

test("the report carries machine.facts: from machine_start.json when it exists (job start), else at report time; renders the lines", () => {
  const R = require("./ci-report.js");
  const dd = { ...deps("linux", "arm64", { "/proc/cpuinfo": fx("cpuinfo-neoverse-n2.txt"), "/proc/meminfo": "MemAvailable: 1000 kB\nSwapTotal: 0 kB\n" }, {}), freemem: 1, cwd: "." };
  const d0 = fs.mkdtempSync(path.join(require("os").tmpdir(), "bci-fact0-"));
  const r0 = R.buildReport(d0, {}, dd);
  assert.strictEqual(r0.machine.facts.measured_when, "report time");
  assert.strictEqual(r0.machine.facts.free_ram_bytes, 1000 * KiB);
  const d1 = fs.mkdtempSync(path.join(require("os").tmpdir(), "bci-fact1-"));
  fs.writeFileSync(path.join(d1, "machine_start.json"), JSON.stringify({ schema: "buriti-machine-start/1", measured_at: "2026-12-24T10:00:00.000Z", facts: { free_ram_bytes: 9 * 2 ** 30, free_disk_bytes: 40 * 2 ** 30, swap_total_bytes: 0, cache_l2_bytes: 123 } }));
  const r1 = R.buildReport(d1, {}, dd);
  assert.strictEqual(r1.machine.facts.measured_when, "job start");
  assert.strictEqual(r1.machine.facts.free_ram_bytes, 9 * 2 ** 30, "the START value, not the report-time one");
  assert.strictEqual(r1.machine.facts.free_ram_bytes_at_report, 1000 * KiB);
  assert.strictEqual(r1.machine.facts.free_disk_bytes, 40 * 2 ** 30);
  assert.strictEqual(r1.machine.facts.swap_total_bytes, 0);
  assert.strictEqual(r1.machine.facts.cache_l2_bytes, 123);
  const md = R.renderMd(r1);
  assert.match(md, /- Caches: L1d \?, L1i \?, L2 0 KiB, L3 \?; cores: performance \?, efficiency \?/);
  assert.match(md, /- Memory \(job start\): free RAM 9\.0 GiB, swap 0\.0 MiB, container limit \?, free disk of the work folder 40\.0 GiB/);
  // a damaged start file falls back to the report-time facts, never a crash
  const d2 = fs.mkdtempSync(path.join(require("os").tmpdir(), "bci-fact2-"));
  fs.writeFileSync(path.join(d2, "machine_start.json"), "{nope");
  assert.strictEqual(R.buildReport(d2, {}, dd).machine.facts.measured_when, "report time");
  assert.ok(R.verifyBlock(R.renderBlock(r1).block).ok);
});

// Planted bugs (2026-12-09, each removed afterwards): `b * 8` -> `b` in parseSveBytes (6 tests fail), the N2 part name swapped to V3 (4 fail),
// the avx512 word filter broken (2 fail).
