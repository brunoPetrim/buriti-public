// The hardware health on a real system, in the CI and by hand. Two checks, only with our own program and a tiny synthetic model of the repository:
//
//   node tools/ci-health.js reading [--exe <program>]   `buriti --health --json` once: every key is there, with a possible value or a known reason
//   node tools/ci-health.js kill    [--exe <program>]   the program is killed while it "reads a prompt", started again, and must tell what was running
//
// "kill" holds that stage after its mark with BURITI_HEALTH_HOLD=prompt:<ms>, so that there is a middle to kill it in. It ends the program it started
// itself and no other. A temporary data folder, a free port, no download, no network. Exit code 1 when a check fails.
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");

const ROOT = path.join(__dirname, "..");
const REASONS = ["not_on_this_system", "not_reported", "needs_admin", "needs_second_reading", "not_read_yet", "only_while_working", "read_failed"];
// at least these must have a value on each system: a reader that stopped working would otherwise hide behind a reason
const MUST = {
  all: { info: ["os", "arch", "cpu", "threads", "mem_total_mb", "disk_total_gb", "disk_free_gb", "up_hours"], reading: ["cpu_load_pct", "mem_total_mb", "mem_free_mb", "app_mem_mb"] },
  win32: { info: [], reading: ["cpu_mhz", "cpu_max_mhz", "cpu_limit_pct"] },
  linux: { info: ["kernel"], reading: [] }, // a virtual machine often has no clock, no sensor and no counter of its own
  darwin: { info: ["kernel"], reading: ["heat", "mem_pressure", "on_battery"] },
};

// The keys, read from the source of the program.
function keysOf(file) {
  const s = fs.readFileSync(path.join(ROOT, "src", "health", file), "utf8");
  const a = s.indexOf("[", s.indexOf("=", s.indexOf("pub const KEYS")));
  return [...s.slice(a, s.indexOf("]", a)).matchAll(/"([a-z_0-9]+)"/g)].map((m) => m[1]);
}

function possible(k, v) {
  if (typeof v !== "number") return typeof v === "boolean" || (typeof v === "string" && v.length > 0);
  if (!Number.isFinite(v) || v < 0) return false;
  if (/_pct$/.test(k)) return v <= 100;
  if (/_mhz$/.test(k)) return v <= 10000;
  if (/temp_c$/.test(k)) return v <= 150;
  if (k === "mem_total_mb") return v >= 64;
  return true;
}

// Returns the list of what is wrong with one answer of `--health --json` (or of GET /api/health).
function judge(j, platform, keys = { info: keysOf("info.rs"), reading: keysOf("reading.rs") }) {
  const bad = [];
  if (!j || typeof j !== "object") return ["no answer"];
  for (const part of ["info", "reading"]) {
    const rows = Array.isArray(j[part]) ? j[part] : [];
    for (const k of keys[part]) {
      const r = rows.find((x) => x.k === k);
      if (!r) { bad.push(`${part}.${k}: missing`); continue; }
      if ("na" in r) { if (!REASONS.includes(r.na)) bad.push(`${part}.${k}: unknown reason ${r.na}`); } else if (!possible(k, r.v)) bad.push(`${part}.${k}: impossible value ${JSON.stringify(r.v)}`);
      if (r.na === "read_failed") bad.push(`${part}.${k}: the reading failed`);
    }
    for (const k of [...MUST.all[part], ...((MUST[platform] || { info: [], reading: [] })[part])]) {
      const r = rows.find((x) => x.k === k);
      if (r && "na" in r) bad.push(`${part}.${k}: this system should give it (${r.na})`);
    }
  }
  if (!Array.isArray(j.findings)) bad.push("findings: missing");
  if (!j.log || !j.log.shutdowns) bad.push("log: missing");
  return bad;
}

// What is wrong with the answer of GET /api/health/last after the program was killed in the middle of a prompt.
function judgeKill(j) {
  const i = j && j.incident;
  if (!i) return ["the program was killed while a model worked and nothing is told"];
  const bad = [];
  if (i.kind !== "killed") bad.push(`the computer did not restart, but it is told as "${i.kind}"`);
  if (!i.work || i.work.length !== 1 || i.work[0].stage !== "prompt") bad.push("the stage is not told: " + JSON.stringify(i.work));
  else if (i.work[0].engine !== "own") bad.push("the engine is not told");
  if (!(i.readings >= 1) || !i.read || !(i.read.mem_free_mb > 0)) bad.push("no reading was kept");
  return bad;
}

// The files of the recorder must not have a path, the names of this computer and user, or the words of the question.
function leaks(text, words) {
  return words.filter((w) => w && w.length > 2 && text.toLowerCase().includes(String(w).toLowerCase()));
}

function report(name, bad) {
  for (const b of bad) console.log(`FAIL ${name}: ${b}`);
  if (!bad.length) console.log(`PASS ${name}`);
  return bad.length ? 1 : 0;
}

function reading(exe) {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-health-"));
  try {
    const r = spawnSync(exe, ["--health", "--json"], { encoding: "utf8", timeout: 120000, windowsHide: true, env: { ...process.env, BURITI_HOME: home } });
    if (r.status !== 0) return report("reading", [`exit ${r.status} ${r.signal || ""} ${String(r.stderr || r.error || "").slice(0, 400)}`]);
    let j = null;
    try { j = JSON.parse(r.stdout.trim().split("\n").pop()); } catch (e) { return report("reading", ["the answer is not JSON: " + r.stdout.slice(0, 200)]); }
    console.log(j.text); // which values exist here: the reason this step is in the report
    const own = [os.hostname(), os.userInfo().username].filter((w) => !/^(runner|root|user)$/i.test(w));
    return report("reading", [...judge(j, process.platform), ...leaks(j.text, own).map((w) => "the report has a private name")]);
  } finally { fs.rmSync(home, { recursive: true, force: true }); }
}

async function kill(exe) {
  const D = require("./doors-lib.js");
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-health-"));
  const model = path.join(ROOT, "tools", "fixtures", "synth", "qwen2.gguf");
  const question = "zebra umbrella question";
  let app = null;
  try {
    app = await D.open({ exe, model, base, env: { BURITI_HEALTH_HOLD: "prompt:30000" } });
    const dir = path.join(app.home, "health");
    const text = () => fs.readdirSync(dir).filter((f) => f.startsWith("flight-")).map((f) => fs.readFileSync(path.join(dir, f), "utf8")).join("");
    D.ask(app, "page", [{ role: "user", content: question }], { maxTokens: 4 }).catch(() => {}); // it never ends: the program is killed under it
    // the mark and one reading after it
    const t0 = Date.now();
    let seen = "";
    while (Date.now() - t0 < 20000) {
      seen = fs.existsSync(dir) ? text() : "";
      const at = seen.lastIndexOf('"stage":"prompt"');
      if (at >= 0 && seen.indexOf('"t":"read"', at) >= 0) break;
      await D.sleep(200);
    }
    await app.kill9();
    const bad = leaks(seen, ["zebra", path.basename(model), base, os.hostname()]).map((w) => `the recorder wrote something private (${w === "zebra" ? "the question" : "a name or a path"})`);
    app = await D.open({ exe, model, base, keep: true });
    const last = await app.json("GET", "/api/health/last");
    console.log(JSON.stringify(last.j));
    bad.push(...judgeKill(last.j));
    // the slow source (the log of the system) is read in the background once per start: wait for it, as a page that stays open does (found on Windows, a72: the first answer came 6 s after the start, before it)
    let all = await app.json("GET", "/api/health");
    for (const t1 = Date.now(); !(all.j && all.j.log) && Date.now() - t1 < 60000; ) { await D.sleep(1000); all = await app.json("GET", "/api/health"); }
    bad.push(...judge(all.j, process.platform));
    if ((await app.json("POST", "/api/health/dismiss", {})).status !== 200) bad.push("the card cannot be dismissed");
    if (((await app.json("GET", "/api/health/last")).j || {}).incident) bad.push("a dismissed card comes back");
    return report("kill", bad);
  } catch (e) {
    return report("kill", [String(e && e.message).slice(0, 600)]);
  } finally {
    if (app) await app.stop();
    fs.rmSync(base, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
  }
}

module.exports = { REASONS, MUST, keysOf, possible, judge, judgeKill, leaks };

if (require.main === module) {
  const a = process.argv.slice(2), at = a.indexOf("--exe");
  const exe = at >= 0 ? path.resolve(a[at + 1]) : path.join(process.env.CARGO_TARGET_DIR || path.join(ROOT, "target"), "debug", process.platform === "win32" ? "buriti.exe" : "buriti");
  if (!fs.existsSync(exe)) { console.log("FAIL: the program is not there: build it first (cargo build --locked)"); process.exit(1); }
  if (a[0] === "reading") process.exitCode = reading(exe);
  else if (a[0] === "kill") kill(exe).then((c) => { process.exitCode = c; });
  else { console.log("use: reading | kill"); process.exit(2); }
}
