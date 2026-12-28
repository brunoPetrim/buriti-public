// How much do requests that run together and start with the same long text cost? (ROADMAP 115: measured BEFORE sharing anything.)
//   node tools/shared-prefix.js --exe <buriti> --model <gguf> [--n 1,2,4,8] [--words 700] [--rounds 1] [--out report.json]
// For each number of requests, with a fresh program:
//   cold    all of them at once, nobody read the text before
//   warm    one request reads the text first, then all the others at once
// Prints the time to the first word (best and worst), the time until all ended, and the memory of the process. The answers of the same question
// are compared with the ones of a program that answers one request at a time: sharing may never change a word.
"use strict";
const fs = require("fs"), path = require("path"), os = require("os");
const { execFileSync } = require("child_process");
const D = require("./doors-lib.js");

const arg = (n, d) => { const i = process.argv.indexOf("--" + n); return i > 0 ? process.argv[i + 1] : d; };
const exe = arg("exe"), model = arg("model"), out = arg("out");
const counts = arg("n", "1,2,4,8").split(",").map(Number), words = Number(arg("words", 700)), rounds = Number(arg("rounds", 1));
const ctx = Number(arg("ctx", 2048));
if (!exe || !model) { console.error("usage: node tools/shared-prefix.js --exe <buriti> --model <gguf>"); process.exit(2); }

// Private memory of a process in MB: what it asked for itself, without the pages of the model file (null = this system does not tell).
function privateMb(pid) {
  try {
    if (process.platform === "win32") return Math.round(Number(execFileSync("powershell", ["-NoProfile", "-Command", `(Get-Process -Id ${pid}).PrivateMemorySize64`], { encoding: "utf8", windowsHide: true })) / 1048576);
    if (process.platform === "linux") return Math.round(Number(/RssAnon:\s+(\d+)/.exec(fs.readFileSync(`/proc/${pid}/status`, "utf8"))[1]) / 1024);
    return Math.round(Number(execFileSync("ps", ["-o", "rss=", "-p", String(pid)], { encoding: "utf8" })) / 1024);
  } catch (_) { return null; }
}

const PLACES = ["harbour", "mill", "library", "market", "garden", "bridge", "school", "bakery"];
function document(n) {
  const s = [];
  for (let i = 0, w = 0; w < n; i++) {
    const t = `Entry ${i + 1}: the ${PLACES[i % 8]} opened in ${1800 + (i * 37) % 200} and has ${3 + (i * 7) % 40} workers.`;
    s.push(t); w += t.split(" ").length;
  }
  return s.join(" ");
}
const DOC = document(words);
const question = (i) => [{ role: "user", content: `${DOC}\n\nIn which year did the ${PLACES[i % 8]} of entry ${i + 1} open? Answer with one short sentence.` }];

async function one(n, mode, base) {
  const app = await D.open({ exe, model, base, settings: { parallel: String(n), ctx_size: ctx } });
  try {
    const pid = app.pid || (app.child && app.child.pid) || (app.proc && app.proc.pid);
    const idle = privateMb(pid);
    const seen = {};
    if (mode === "warm") seen.lead = (await D.ask(app, "openai", question(20), { maxTokens: 8 })).first;
    const t0 = performance.now();
    const r = await Promise.all(Array.from({ length: n }, (_, i) => D.ask(app, "openai", question(i), { maxTokens: 24 })));
    const all = performance.now() - t0;
    const bad = r.find((x) => x.status !== 200 || x.error);
    if (bad) throw new Error("a request failed: " + JSON.stringify(bad).slice(0, 300));
    const f = r.map((x) => x.first);
    return { n, mode, ...seen, first: Math.min(...f), last: Math.max(...f), all, idle, used: privateMb(pid), texts: r.map((x) => x.text) };
  } finally { await app.stop(); }
}

(async () => {
  const base = path.join(arg("dir", os.tmpdir()), "buriti-shared-" + process.pid);
  const rows = [], truth = {};
  const app = await D.open({ exe, model, base, settings: { parallel: "1", ctx_size: ctx } });
  try { for (let i = 0; i < Math.max(...counts); i++) truth[i] = (await D.ask(app, "openai", question(i), { maxTokens: 24 })).text; } finally { await app.stop(); }
  let differ = 0;
  console.log("requests  mode   first word s (best .. worst)   all done s   private MB (idle -> after)   same text");
  for (let k = 0; k < rounds; k++) for (const n of counts) for (const mode of ["cold", "warm"]) {
    const r = await one(n, mode, base);
    const same = r.texts.filter((t, i) => t === truth[i]).length;
    differ += n - same;
    rows.push({ ...r, same });
    const s = (x) => (x / 1000).toFixed(2);
    console.log(`${String(n).padStart(8)}  ${mode}   ${s(r.first)} .. ${s(r.last)}`.padEnd(48) + `${s(r.all)}`.padEnd(13) + `${r.idle} -> ${r.used}`.padEnd(29) + `${same} of ${n}`);
    if (out) fs.writeFileSync(out, JSON.stringify({ model: path.basename(model), words, ctx, rows }, null, 1));
  }
  D.L.rmrf(base);
  process.exit(differ ? 1 : 0);
})().catch((e) => { console.error(e.message); process.exit(3); });
