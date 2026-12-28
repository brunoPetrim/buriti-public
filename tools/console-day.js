#!/usr/bin/env node
// THE COMMAND LINE IN A REAL WINDOWS CONSOLE (ROADMAP 131 c): every command, accents, the line editor and Ctrl+C, typed into a pseudoconsole
// (tools/win-pty.ps1), against the real program with a real model. Windows only; loopback, a free port, a temporary data folder and key.
//   node tools/console-day.js --exe <buriti.exe> --model <file.gguf> [--dir <scratch folder>] [--out <file.json>]
"use strict";
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");
const D = require("./doors-lib.js");

const ACCENTS = "S\u00e3o Jo\u00e3o \u00e9 \u00f3timo, cora\u00e7\u00e3o e ma\u00e7\u00e3 \u00fcber \u00f1";
// a UTF-8 text read as an old Windows code page, or a character that was lost
const BROKEN = /\u00c3[\u0080-\u00bf\u00a0-\u00ff\u2010-\u2122]|\ufffd|\u251c/;
const K = { enter: "\r", ctrlC: "\x03", up: "\x1b[A", left: "\x1b[D", home: "\x1b[H", end: "\x1b[F", back: "\x7f", tab: "\t", ctrlR: "\x12" };

function plan(exe, name, model) {
  const q = (s) => `"${s}"`, b = q(exe);
  const one = (n, args, code = 0, want = null) => ({ name: n, cmd: `${b} ${args}`, steps: [], code, want });
  const P = [
    one("--version", "--version", 0, /\d+\.\d+\.\d+/), one("help", "help", 0, /quantize/), one("help run", "help run", 0, /max-tokens/), one("list", "list", 0, new RegExp(name.slice(0, 12), "i")),
    one("ps", "ps", 0, new RegExp(name.slice(0, 12), "i")), one("show", `show ${q(name)}`, 0, /GGUF|ctx|context/i), one("config without a word", "config", "bad", /config get/), one("config get", "config get ctx_size", 0, /4096/),
    one("engine status", "engine status", 0), one("engine without a word", "engine", "bad", /missing install or status/), one("key", "key", 0), one("history", "history", 0), one("doctor", "doctor", null), one("autostart", "autostart", 0), one("lora", "lora", null),
    one("help of the rest", "help quantize", 0), one("help imatrix", "help imatrix", 0), one("help transcribe", "help transcribe", 0), one("help search", "help search", 0),
    one("an unknown command", "nothing-like-this", "bad"), one("a model that does not exist", "show no-such-model.gguf", "bad"), one("rm of a missing model", "rm no-such-model.gguf --yes", "bad"),
    one("run with accents", `run ${q(model)} "Repita exatamente esta frase: ${ACCENTS}" --temperature 0 --max-tokens 40`, 0, /[\u00c0-\u017f]/),
    { name: "chat: accents, editing, history, Ctrl+C", cmd: `${b} chat ${q(model)}`, code: 0, steps: [
      { wait: ">>> ", ms: 20000 },
      { send: `/set system ${ACCENTS}${K.enter}`, wait: ">>> $", ms: 4000 },
      { send: `/show${K.enter}`, wait: "cora\u00e7\u00e3o e ma\u00e7\u00e3 \u00fcber \u00f1", ms: 4000 },
      // backspace over an accent, arrows, and a letter in the middle: "caf" + e-acute + x, two backspaces, "e", left, "\u00ed"
      { send: `/set system caf\u00e9x${K.back}${K.back}ez${K.left}\u00ed${K.enter}`, wait: ">>> $", ms: 4000 },
      { send: `/show${K.enter}`, wait: "cafe\u00edz", ms: 4000 },
      { send: `/set system Answer briefly.${K.enter}`, wait: ">>> $", ms: 4000 },
      { send: `/clear${K.enter}`, wait: ">>> $", ms: 4000 },
      { send: `Write a very long story about a lighthouse and a boy.${K.enter}`, wait: "boy\\.[\\s\\S]*(\\w+ ){12}", ms: 40000 },
      { send: K.ctrlC, wait: "answer stopped[\\s\\S]*>>> $", ms: 6000 },
      { send: `Say hello.${K.enter}`, wait: "Say hello\\.[\\s\\S]*\\w[\\s\\S]*>>> $", ms: 40000 },
      { send: K.up, wait: "Say hello\\.", ms: 3000 },
      { send: K.ctrlC, sleep: 300 },
      { send: `/bye${K.enter}` }] },
    { name: "the prompt: Tab, Up, Ctrl+R, an error, exit", cmd: `${b} --cli`, code: 0, steps: [
      { wait: "buriti> $", ms: 8000 },
      { send: `versi${K.tab}${K.enter}`, wait: "\\d+\\.\\d+\\.\\d+[\\s\\S]*buriti> $", ms: 6000 },
      { send: `ps${K.enter}`, wait: "buriti> $", ms: 8000 },
      { send: `${K.up}${K.up}${K.enter}`, wait: "\\d+\\.\\d+\\.\\d+[\\s\\S]*buriti> $", ms: 6000 },
      { send: `${K.ctrlR}vers`, wait: "version", ms: 4000 },
      { send: K.enter, wait: "buriti> $", ms: 6000 },
      { send: `n\u00e3o-existe${K.enter}`, wait: "n\u00e3o-existe[\\s\\S]*buriti> $", ms: 6000 },
      { send: `exit${K.enter}` }] },
    { name: "a narrow console: a line longer than the window", cols: 40, cmd: `${b} --cli`, code: 0, steps: [
      { wait: "buriti> $", ms: 8000 },
      { send: `config get ctx_size${" ".repeat(30)}${K.home}${K.end}${K.enter}`, wait: "4096[\\s\\S]*buriti> $", ms: 6000 },
      { send: `exit${K.enter}` }] },
    { name: "Ctrl+C ends `run`", cmd: `${b} run ${q(model)} "Count slowly from 1 to 300, one number per line." --max-tokens 600`, code: "any", steps: [{ wait: "\\b3\\b", ms: 40000 }, { send: K.ctrlC }], ms: 6000 },
    one("the server is still there after the Ctrl+C", "ps", 0, new RegExp(name.slice(0, 12), "i")),
    one("stop", "stop", 0), one("ps after stop", "ps", 0),
  ];
  return P;
}

function verdict(p, r) {
  const bad = r.steps.findIndex((s) => !s.ok);
  if (bad >= 0) return `step ${bad + 1} did not see ${p.steps[bad].wait}: ${JSON.stringify(r.steps[bad].text.slice(-200))}`;
  if (r.code === null) return "it did not end";
  if (p.code === "bad" ? r.code === 0 : typeof p.code === "number" && r.code !== p.code) return `exit code ${r.code}: ${JSON.stringify(r.all.trim().slice(0, 200))}`;
  if (p.want && !p.want.test(r.all)) return `the text lacks ${p.want}: ${JSON.stringify(r.all.trim().slice(0, 300))}`;
  if (BROKEN.test(r.all)) return "broken characters: " + JSON.stringify(r.all.slice(Math.max(0, r.all.search(BROKEN) - 20)).slice(0, 80));
  if (!r.all.trim()) return "no text at all";
  return "";
}

async function main(o) {
  // the model lies in the models folder, as an installed one does
  D.L.rmrf(o.dir);
  const name = path.basename(o.model), models = path.join(o.dir, "home", "models");
  fs.mkdirSync(models, { recursive: true });
  try { fs.linkSync(o.model, path.join(models, name)); } catch (_) { fs.copyFileSync(o.model, path.join(models, name)); }
  fs.writeFileSync(path.join(o.dir, "home", "settings.json"), JSON.stringify({ engine_kind: "native", processor: "cpu", model: name, model_path: "", ctx_size: 4096, idle_unload: "never" }));
  const app = await D.open({ exe: o.exe, model: name, base: o.dir, keep: true });
  let rows = [];
  try {
    const P = plan(o.exe, name, name);
    fs.writeFileSync(path.join(o.dir, "plan.json"), JSON.stringify(P));
    const env = { ...process.env };
    for (const k of Object.keys(env)) if (k.startsWith("BURITI_")) delete env[k];
    Object.assign(env, { BURITI_HOME: app.home, BURITI_KEY_FILE: app.keyFile, BURITI_PORT: String(app.port), BURITI_NO_BROWSER: "1" });
    const r = spawnSync("powershell", ["-NoProfile", "-ExecutionPolicy", "Bypass", "-File", path.join(__dirname, "win-pty.ps1"), "-Plan", path.join(o.dir, "plan.json"), "-Out", path.join(o.dir, "out.json")], { env, encoding: "utf8", timeout: 400000 });
    if (r.status !== 0) throw new Error("win-pty: " + (r.stderr || r.stdout || r.error));
    const got = JSON.parse(fs.readFileSync(path.join(o.dir, "out.json"), "utf8"));
    rows = P.map((p, i) => ({ name: p.name, why: verdict(p, got[i]), code: got[i].code, all: got[i].all }));
    for (const x of rows) console.log(`${x.why ? "FAIL" : "PASS"}  ${x.name}${x.why ? ": " + x.why : ""}`);
  } finally { await app.stop(); }
  if (o.out) fs.writeFileSync(o.out, JSON.stringify(rows, null, 1));
  const failed = rows.filter((x) => x.why).length;
  console.log(`\nconsole: ${rows.length - failed} passed, ${failed} failed`);
  return failed;
}

if (require.main === module) {
  const a = (n, d) => { const i = process.argv.indexOf("--" + n); return i >= 0 && process.argv[i + 1] ? process.argv[i + 1] : d; };
  if (process.platform !== "win32") { console.error("console-day: Windows only"); process.exit(2); }
  const o = { exe: a("exe", ""), model: a("model", ""), out: a("out", ""), dir: path.resolve(a("dir", path.join(os.tmpdir(), "buriti-console-" + process.pid))) };
  if (!fs.existsSync(o.exe) || !fs.existsSync(o.model)) { console.error("usage: node tools/console-day.js --exe <buriti.exe> --model <file.gguf>"); process.exit(2); }
  main({ ...o, exe: path.resolve(o.exe), model: path.resolve(o.model) }).then((n) => process.exit(n ? 1 : 0), (e) => { console.error("console-day: " + (e.stack || e)); process.exit(1); });
}
module.exports = { plan, verdict, BROKEN };
