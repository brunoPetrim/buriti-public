// Tests of tools/ci-machine.js (CPU model, extensions, SVE vector length). Run: node --test tools/ci-machine.test.js
// Samples: tools/fixtures/machine/ (hand-written in the real kernel/lscpu/sysctl format; see the README there).
"use strict";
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

// Planted bugs (2026-12-09, each removed afterwards): `b * 8` -> `b` in parseSveBytes (6 tests fail), the N2 part name swapped to V3 (4 fail),
// the avx512 word filter broken (2 fail).
