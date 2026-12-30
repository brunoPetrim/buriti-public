// The CI side of ROADMAP 52 (.github/workflows/validate-continue.yml): the Continue command line, a real program that other people wrote, uses Buriti as
// its model.   node tools/ci-continue.js <pull|fetch|run> --exe <buriti> --dir <folder> [--model <catalog id>]
//   pull   Buriti downloads one catalog model by itself
//   fetch  downloads one exact version of the client, checks its SHA-512 before anything is unpacked, and refuses odd names in the archive
//   run    starts Buriti and the client; it refuses to start the client when the outside network can be reached (the workflow runs this part in a
//          network namespace that has only 127.0.0.1, as a user that cannot get more rights)
// A broken connection between the two programs is a FAIL. A small model that answers badly is a FINDING: it says nothing about the connection.
"use strict";
const fs = require("fs"), path = require("path"), http = require("http"), net = require("net"), crypto = require("crypto");
const { spawn, spawnSync } = require("child_process");
const D = require("./doors-lib.js");

const PACKAGE = {
  name: "@continuedev/cli", version: "1.5.47",
  url: "https://registry.npmjs.org/@continuedev/cli/-/cli-1.5.47.tgz",
  size: 17945195,
  sha512: "gtpewV3RoIOD9dyTtKIBi1SY0VOHRu3Ehe7C/mmnswm+j34MPyrcQhQaWj/m+jdfGO4fNIKdrgGIlLso1ULDFw==",
  entry: "package/dist/cn.js",
};
const CODE = "K7-4419";
const TASKS = [
  { name: "plain answer", prompt: "Reply with the single word ready.", good: (r) => /ready/i.test(r.out) },
  { name: "read a file", prompt: "Read the file note.txt in this folder and tell me the access code written in it.", tool: true, good: (r) => r.out.includes(CODE) },
  { name: "write a file", prompt: "Create a file named hello.txt in this folder with exactly this line: hello from buriti", tool: true,
    good: (r) => { try { return /hello from buriti/i.test(fs.readFileSync(path.join(r.project, "hello.txt"), "utf8")); } catch (_) { return false; } } },
];

// null = the file is the reviewed one
function checkFile(buf, want = PACKAGE) {
  if (buf.length !== want.size) return `size ${buf.length}, expected ${want.size}`;
  const got = crypto.createHash("sha512").update(buf).digest("base64");
  return got === want.sha512 ? null : "SHA-512 " + got;
}

// null = every name of the archive stays inside package/ (`listing` = the output of `tar -tvzf`)
function checkNames(listing) {
  const lines = listing.split(/\r?\n/).filter(Boolean);
  if (!lines.length) return "empty archive";
  for (const l of lines) {
    if (!/^[-d]/.test(l)) return "a link or a special file: " + l.slice(0, 200);
    const name = l.replace(/^\S+\s+\S+\s+(?:\d+\s+)?\S+\s+\S+\s+(?:\d\d:\d\d\s+)?/, "");
    if (!/^package\//.test(name) || name.split("/").includes("..") || name.includes("\\")) return "a name outside the folder: " + l.slice(0, 200);
  }
  return null;
}

// What one answer of the server said, from its body (a stream or one JSON object).
function readAnswer(text) {
  const r = { text: "", calls: [], finish: null, error: null, chunks: 0 };
  const take = (ev) => {
    if (ev.error || ev.unreadable) r.error = JSON.stringify(ev).slice(0, 300);
    const c = ev.choices && ev.choices[0];
    if (!c) return;
    r.chunks++;
    const d = c.delta || c.message || {};
    if (typeof d.content === "string") r.text += d.content;
    for (const t of d.tool_calls || []) {
      const k = t.index ?? r.calls.length;
      const at = (r.calls[k] ??= { name: "", args: "" });
      if (t.function && t.function.name) at.name += t.function.name;
      if (t.function && t.function.arguments) at.args += t.function.arguments;
    }
    if (c.finish_reason) r.finish = c.finish_reason;
  };
  if (/^\s*\{/.test(text)) { try { take(JSON.parse(text)); } catch (_) { r.error = "unreadable JSON"; } }
  else D.sseReader()(text + "\n").forEach(take);
  r.calls = r.calls.filter(Boolean);
  return r;
}

// Stands between the two programs and writes down what passes: nothing is changed.
function recorder(target) {
  const log = [];
  const srv = http.createServer((q, a) => {
    const parts = [];
    q.on("data", (d) => parts.push(d));
    q.on("end", () => {
      const body = Buffer.concat(parts);
      const e = { method: q.method, path: q.url, status: 0, tools: [], results: 0, answer: null };
      log.push(e);
      try {
        const j = JSON.parse(body.toString());
        e.tools = (j.tools || []).map((t) => t.function && t.function.name);
        e.results = (j.messages || []).filter((m) => m.role === "tool").length;
      } catch (_) {}
      const up = http.request(target + q.url, { method: q.method, headers: { ...q.headers, host: new URL(target).host } }, (r) => {
        e.status = r.statusCode;
        a.writeHead(r.statusCode, r.headers);
        const got = [];
        // also when the client hangs up after the last piece it wanted
        const done = () => { e.body = Buffer.concat(got).toString(); if (/chat\/completions/.test(e.path) && e.status === 200) e.answer = readAnswer(e.body); };
        r.on("data", (d) => { got.push(d); a.write(d); });
        r.on("end", () => { done(); a.end(); });
        r.on("close", done);
        r.on("error", (x) => { e.broken = x.message; a.destroy(); });
      });
      up.on("error", (x) => { e.broken = x.message; a.destroy(); });
      a.on("close", () => { if (!a.writableEnded) { e.left = true; up.destroy(); } });
      up.end(body);
    });
  });
  return new Promise((res) => srv.listen(0, "127.0.0.1", () => res({ base: "http://127.0.0.1:" + srv.address().port, log, close: () => { srv.closeAllConnections(); srv.close(); } })));
}

// The verdict of one task. `log` = what the recorder saw during it.
function judge(task, r, log) {
  const chat = log.filter((e) => /\/chat\/completions/.test(e.path));
  const bad = [];
  if (r.late) bad.push("the client did not finish in time");
  else if (r.code !== 0) bad.push("the client ended with code " + r.code);
  if (!chat.length) bad.push("the client never asked the model");
  for (const e of chat) {
    if (e.status !== 200) bad.push(`${e.path} answered ${e.status || "nothing"}: ${(e.body || e.broken || "").slice(0, 300)}`);
    else if (!e.answer || (!e.answer.finish && e.left)) bad.push("an answer was cut" + (e.left ? " by the client" : ""));
    else {
      if (e.answer.error) bad.push("an error inside the answer: " + e.answer.error);
      if (!e.answer.finish) bad.push("an answer without a finish_reason");
      for (const c of e.answer.calls) {
        if (!e.tools.includes(c.name)) bad.push(`a call to ${c.name || "(no name)"}, which the client does not offer`);
        try { JSON.parse(c.args); } catch (_) { bad.push("a call with arguments that are not JSON: " + c.args.slice(0, 120)); }
      }
      if (e.answer.calls.length && e.answer.finish !== "tool_calls") bad.push("a call that ends with finish_reason " + e.answer.finish);
    }
  }
  const calls = chat.flatMap((e) => (e.answer ? e.answer.calls.map((c) => c.name) : []));
  if (!bad.length && calls.length && !chat.some((e) => e.results)) bad.push("the client never sent the result of a call back");
  const facts = `${chat.length} request(s), tools offered: ${(chat[0] && chat[0].tools.join(", ")) || "none"}; calls: ${calls.join(", ") || "none"}`;
  if (bad.length) return { kind: "FAIL", text: `${task.name}: ${[...new Set(bad)].slice(0, 4).join("; ")} (${facts})` };
  if (task.good(r)) return { kind: "PASS", text: `${task.name} (${facts})` };
  return { kind: "FINDING", text: `${task.name}: the connection worked, but the model did not do the task (${facts}); it said: ${r.out.trim().slice(-200)}` };
}

// Can this process open a connection to the outside? (`true` = the client must not start)
function outside(places = [["1.1.1.1", 443], ["8.8.8.8", 53], ["registry.npmjs.org", 443], ["api.continue.dev", 443]], ms = 4000) {
  const one = ([host, port]) => new Promise((res) => {
    const s = net.connect({ host, port });
    const end = (v) => { s.destroy(); res(v); };
    s.setTimeout(ms, () => end(false));
    s.on("connect", () => end(true));
    s.on("error", () => end(false));
  });
  return Promise.all(places.map(one)).then((v) => v.some(Boolean));
}

const config = (base, key) => `name: buriti
version: 0.0.1
schema: v1
models:
  - name: buriti
    provider: openai
    model: buriti
    apiBase: ${base}/v1
    apiKey: ${key}
    roles: [chat]
    capabilities: [tool_use]
`;

// One task in its own empty project, with its own home and nothing of the environment of the machine.
function client(entry, task, dir, base, key, timeoutMs) {
  const w = path.join(dir, task.name.replace(/ /g, "-")), project = path.join(w, "project");
  for (const d of ["home", "global", "project", "tmp"]) fs.mkdirSync(path.join(w, d), { recursive: true });
  fs.writeFileSync(path.join(project, "note.txt"), `The access code is ${CODE}.\n`);
  const cfg = path.join(w, "config.yaml");
  fs.writeFileSync(cfg, config(base, key));
  const env = {
    PATH: path.dirname(process.execPath) + path.delimiter + (process.platform === "win32" ? "C:\\Windows\\System32" : "/usr/bin:/bin"), HOME: path.join(w, "home"), USERPROFILE: path.join(w, "home"), TMPDIR: path.join(w, "tmp"), LANG: "C.UTF-8",
    CONTINUE_GLOBAL_DIR: path.join(w, "global"), CONTINUE_METRICS_ENABLED: "0", CONTINUE_CLI_AUTO_UPDATED: "1", CONTINUE_API_BASE: "http://127.0.0.1:9/",
  };
  if (process.platform === "win32") env.SYSTEMROOT = process.env.SYSTEMROOT;
  return new Promise((res) => {
    // without --allow the client leaves out, in -p mode, every tool that asks a person first: Write was never offered (run of 2026-12-29)
    const p = spawn(process.execPath, [entry, "--config", cfg, "--exclude", "Bash", "--exclude", "Fetch", "--allow", "Write", "-p", task.prompt], { cwd: project, env, stdio: ["ignore", "pipe", "pipe"] });
    let out = "", err = "", late = false;
    const timer = setTimeout(() => { late = true; p.kill("SIGKILL"); }, timeoutMs);
    p.stdout.on("data", (d) => (out += d));
    p.stderr.on("data", (d) => (err += d));
    p.on("error", (e) => { clearTimeout(timer); res({ code: null, out, err: String(e.message), late, project }); });
    p.on("close", (code) => { clearTimeout(timer); res({ code, out, err, late, project }); });
  });
}

function notice(part, kind, text) { console.log(`::${kind} title=continue ${part}::` + text.replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }

async function main() {
  const arg = (n) => { const i = process.argv.indexOf("--" + n); return i > 0 ? process.argv[i + 1] : undefined; };
  const part = process.argv[2], dir = path.resolve(arg("dir") || "."), exe = path.resolve(arg("exe") || ".");
  if (!["pull", "fetch", "run"].includes(part) || !arg("dir") || (part !== "fetch" && !arg("exe"))) { console.error("usage: node tools/ci-continue.js <pull|fetch|run> --exe <buriti> --dir <folder> [--model <catalog id>]"); return 2; }
  const entry = path.join(dir, "client", PACKAGE.entry), store = path.join(dir, "store");
  fs.mkdirSync(dir, { recursive: true });
  if (part === "pull") {
    const id = arg("model") || "qwen3-1.7b";
    fs.mkdirSync(path.join(store, "home"), { recursive: true });
    const c = await D.cli({ exe, home: path.join(store, "home"), keyFile: path.join(store, "k", "key.bin"), port: await D.L.freePort() }, ["pull", id], { timeoutMs: 1500000 });
    notice(part, c.code === 0 ? "notice" : "error", `pull ${id}: exit ${c.code} ${c.code === 0 ? "" : (c.err || c.out).slice(-600)}`);
    return c.code === 0 ? 0 : 1;
  }
  if (part === "fetch") {
    const tgz = path.join(dir, "client.tgz"), to = path.join(dir, "client");
    const c = spawnSync("curl", ["-sSfL", "--proto", "=https", "--proto-redir", "=https", "--max-time", "300", "-o", tgz, PACKAGE.url], { encoding: "utf8" });
    if (c.status !== 0) { notice(part, "error", "download failed: " + (c.stderr || c.error)); return 1; }
    let why = checkFile(fs.readFileSync(tgz));
    if (!why) { const l = spawnSync("tar", ["-tvzf", tgz], { encoding: "utf8", maxBuffer: 1 << 26 }); why = l.status === 0 ? checkNames(l.stdout) : "the archive cannot be listed"; }
    if (why) { fs.rmSync(tgz); notice(part, "error", `REFUSED, the file is not the reviewed ${PACKAGE.name} ${PACKAGE.version}: ${why}`); return 1; }
    fs.mkdirSync(to, { recursive: true });
    const x = spawnSync("tar", ["-xzf", tgz, "-C", to, "--no-same-owner"], { encoding: "utf8" });
    if (x.status !== 0 || !fs.existsSync(entry)) { notice(part, "error", "could not unpack: " + x.stderr); return 1; }
    notice(part, "notice", `${PACKAGE.name} ${PACKAGE.version}, SHA-512 checked`);
    return 0;
  }
  if (await outside()) { notice(part, "error", "REFUSED: the outside network can be reached from here, so the client was not started"); return 1; }
  const models = path.join(store, "home", "models");
  const file = fs.readdirSync(models).find((f) => f.endsWith(".gguf"));
  if (!file) { notice(part, "error", "no model file: run the part `pull` first"); return 1; }
  const app = await D.open({ exe, model: path.join(models, file), base: path.join(dir, "app"), settings: { ctx_size: 16384 }, timeoutMs: 300000 });
  const rec = await recorder(app.base);
  const lines = [`${PACKAGE.name} ${PACKAGE.version} with ${file}, no network outside this machine`];
  let failed = 0;
  try {
    for (const t of TASKS) {
      const from = rec.log.length, t0 = Date.now();
      const r = await client(entry, t, path.join(dir, "run"), rec.base, app.key, 900000);
      const v = judge(t, r, rec.log.slice(from));
      if (v.kind === "FAIL") { failed++; console.log("--- stdout\n" + r.out.slice(-3000) + "\n--- stderr\n" + r.err.slice(-3000)); }
      lines.push(`${v.kind} ${v.text} [${Math.round((Date.now() - t0) / 1000)} s]`);
      console.log(lines.at(-1));
    }
  } finally { rec.close(); await app.stop(); }
  notice(part, failed ? "error" : lines.some((l) => l.startsWith("FINDING")) ? "warning" : "notice", lines.join("\n"));
  return failed ? 1 : 0;
}

module.exports = { PACKAGE, TASKS, CODE, checkFile, checkNames, readAnswer, recorder, judge, outside, client, config };
if (require.main === module) main().then((c) => process.exit(c), (e) => { notice(process.argv[2], "error", String(e.stack || e)); process.exit(1); });
