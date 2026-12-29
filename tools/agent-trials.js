#!/usr/bin/env node
// What a model gets right and wrong with files (ROADMAP 141): starts the program with one model after the other, has it run the fixed small tasks of
// src/agent/trial.rs several times, and keeps every result. The tasks and the judge are in the program; this file only drives and records.
//   node tools/agent-trials.js run --exe <buriti> --model <a.gguf> [--model <b.gguf> ...] [--runs 5] [--minutes 6] [--task open-list ...] --out <results.json>
//   node tools/agent-trials.js record <results.json> [...]   writes the numbers into the section "tried" of src/catalog/data.json and stamps it
// Rules: one model in memory at a time; no file above --max-gb (5) and only with free memory for the file and 5 GB more; a free port; a new data folder,
// deleted at the end; the results are written after every task. `record` takes only complete trials of the whole set, with at least 3 runs, of a file that has
// the name and the size of the catalog's: one run is chance.
"use strict";
const fs = require("fs"), os = require("os"), path = require("path"), net = require("net");
const C = require("./catalog-data.js");
const GB = 2 ** 30, MIN_RUNS = 3;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const freePort = () => new Promise((res, rej) => { const s = net.createServer(); s.on("error", rej); s.listen(0, "127.0.0.1", () => { const p = s.address().port; s.close(() => res(p)); }); });

function options(argv) {
  const o = { model: [], task: [], runs: 5, minutes: 6, "max-gb": 5 };
  for (let i = 0; i < argv.length; i += 2) {
    const k = argv[i].replace(/^--/, ""), v = argv[i + 1];
    if (!argv[i].startsWith("--") || v === undefined || !["exe", "model", "task", "runs", "minutes", "max-gb", "out"].includes(k)) throw new Error("unknown or incomplete option " + argv[i]);
    if (Array.isArray(o[k])) o[k].push(v); else o[k] = typeof o[k] === "number" ? Number(v) : v;
  }
  if (!o.exe || !o.out || !o.model.length) throw new Error("--exe, --model and --out are required");
  if (!(o.runs >= 1 && o.runs <= 20 && o.minutes >= 1 && o.minutes <= 60 && o["max-gb"] > 0)) throw new Error("--runs is 1 to 20, --minutes 1 to 60");
  return o;
}

/** Why this file is not run here, or "". */
function refuse(size, free, maxGb) {
  if (size > maxGb * GB) return `the file is above ${maxGb} GB`;
  if (free < size + 5 * GB) return `free memory ${(free / GB).toFixed(1)} GB, the rule asks for the file and 5 GB more (${(size / GB + 5).toFixed(1)} GB)`;
  return "";
}

async function one(o, model, R, save) {
  const { launch } = require("./app-smoke.js");
  const size = fs.statSync(model).size, no = refuse(size, os.freemem(), o["max-gb"]);
  Object.assign(R, { size, date: new Date().toISOString() });
  if (no) { R.status = "refused"; R.error = no; return; }
  const home = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-trials-"));
  let app = null;
  try {
    app = await launch({ exe: path.resolve(o.exe), timeoutMs: 60000, env: { BURITI_HOME: home, BURITI_PORT: String(await freePort()), BURITI_NO_BROWSER: "1", BURITI_KEY_FILE: path.join(home, "key.bin"), BURITI_NO_WARM: "1", BURITI_NO_PREFIX_CACHE: "1" } });
    if (!app.ok) throw new Error("the program gave no address: " + app.log().slice(0, 300));
    const call = async (method, p, body) => {
      const r = await fetch(`http://127.0.0.1:${app.port}/api${p}`, { method, headers: { "X-Buriti-Token": app.token, ...(body ? { "content-type": "application/json" } : {}) }, body: body && JSON.stringify(body), signal: AbortSignal.timeout(120000) });
      const text = await r.text();
      if (!r.ok) throw new Error(`${method} ${p}: ${r.status} ${text.slice(0, 300)}`);
      return text ? JSON.parse(text) : null;
    };
    const info = await call("GET", "/agent/trial");
    R.set = info.set;
    R.whole_set = !o.task.length;
    await call("PUT", "/settings", { ...(await call("GET", "/settings")), engine_kind: "native", model: "", model_path: path.resolve(model), processor: "cpu", ctx_size: info.ctx });
    await call("POST", "/engine/start", {});
    for (const t0 = Date.now(); ;) {
      const s = await call("GET", "/engine/status");
      if (s.state === "ready") break;
      if (s.state === "error") throw new Error("the model did not load: " + JSON.stringify(s).slice(0, 300));
      if (Date.now() - t0 > 600000) throw new Error("the model did not load in 10 minutes");
      await sleep(500);
    }
    await call("POST", "/agent/trial", { runs: o.runs, minutes: o.minutes, tasks: o.task });
    for (let seen = -1; ;) {
      const { trial: t } = await call("GET", "/agent/trial");
      if (t.done !== seen) {
        seen = t.done;
        Object.assign(R, { status: t.status, error: t.error, done: t.done, total: t.total, summary: t.summary, rows: t.rows });
        save();
        const r = t.rows.at(-1);
        if (r) console.log(`  ${t.done}/${t.total} ${r.task} (${r.run}): ${r.grade} ${r.mistake} ${r.secs} s`);
      }
      if (t.status !== "running") { Object.assign(R, { status: t.status, error: t.error }); break; }
      await sleep(1000);
    }
  } catch (e) {
    R.status = "failed"; R.error = String(e.message || e);
  } finally {
    if (app) await app.stop();
    try { fs.rmSync(home, { recursive: true, force: true }); } catch { /* the next cleaning of the temporary folder takes it */ }
  }
}

async function run(argv) {
  const o = options(argv);
  const all = { tool: "agent-trials", runs: o.runs, models: [] };
  const save = () => fs.writeFileSync(o.out, JSON.stringify(all, null, 1) + "\n");
  for (const m of o.model) {
    const R = { file: path.basename(m), status: "running" };
    all.models.push(R);
    console.log(R.file);
    await one(o, m, R, save);
    save();
    console.log(`  ${R.status}${R.error ? ": " + R.error : ""} ${JSON.stringify(R.summary || {})}`);
  }
  return all.models.every((m) => m.status === "done") ? 0 : 1;
}

/** The catalog with the numbers of these results, and a line for each model. The old row of a model is replaced. */
function record(data, results) {
  const said = [];
  for (const m of results) {
    const e = data.models.find((x) => x.file === m.file);
    const no = !e ? "not a file of the catalog"
      : m.size !== e.size ? "not the file of the catalog (another size)"
      : m.status !== "done" || !m.whole_set ? "the trial is not complete"
      : !(m.summary.runs >= MIN_RUNS) ? `fewer than ${MIN_RUNS} runs`
      : !["files", "sums", "sheet", "missing", "calls"].some((k) => m.summary[k][1] > 0) ? "no run was counted" : "";
    if (no) { said.push(`${m.file}: NOT recorded, ${no}`); continue; }
    const row = Object.fromEntries(Object.keys(C.TRIED).map((k) => [k, k === "model_id" ? e.id : m.summary[k]]));
    const at = data.tried.findIndex((t) => t.model_id === e.id);
    if (at < 0) data.tried.push(row); else data.tried[at] = row;
    said.push(`${e.id}: recorded`);
  }
  const p = C.problems(data);
  if (p.length) throw new Error(p.join("\n"));
  return said;
}

function recordMain(files) {
  if (!files.length) throw new Error("record needs a results file");
  const root = path.join(__dirname, ".."), data = C.load(root);
  const said = record(data, files.flatMap((f) => JSON.parse(fs.readFileSync(f, "utf8")).models));
  fs.writeFileSync(path.join(root, C.DATA), C.format(data));
  fs.writeFileSync(path.join(root, C.HASH), C.hash(data) + "\n");
  console.log(said.join("\n"));
  return said.some((s) => s.includes("NOT recorded")) ? 1 : 0;
}

module.exports = { options, refuse, record };
if (require.main === module) {
  const [cmd, ...rest] = process.argv.slice(2);
  Promise.resolve().then(() => {
    if (cmd === "run") return run(rest);
    if (cmd === "record") return recordMain(rest);
    throw new Error("usage: node tools/agent-trials.js run ... | record <results.json>");
  }).then((c) => { process.exitCode = c; }, (e) => { console.error(e.message); process.exitCode = 2; });
}
