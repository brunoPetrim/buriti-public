// The CI side of ROADMAP 131 and 115 (.github/workflows/validate-doors.yml): one release program, two small models that it downloads itself, and
// one part per call:   node tools/ci-doors.js <pull|doors|day|together|clients> --exe <buriti> --dir <folder> [--python <python>]
// Every PASS / FAIL line is also written as a notice, so that the result can be read without a login. Exit 1 when the part failed.
"use strict";
const fs = require("fs"), path = require("path");
const { spawnSync, spawn } = require("child_process");
const D = require("./doors-lib.js");
const arg = (n) => { const i = process.argv.indexOf("--" + n); return i > 0 ? process.argv[i + 1] : undefined; };
const part = process.argv[2], exe = path.resolve(arg("exe") || "."), dir = path.resolve(arg("dir") || ".");
const PARTS = ["pull", "doors", "day", "together", "clients"];
if (!PARTS.includes(part) || !arg("exe") || !arg("dir")) { console.error("usage: node tools/ci-doors.js <" + PARTS.join("|") + "> --exe <buriti> --dir <folder>"); process.exit(2); }
const IDS = ["qwen2.5-0.5b", "qwen3-0.6b"];
const store = path.join(dir, "store"), list = path.join(dir, "models.json");

function notice(kind, text) { console.log(`::${kind} title=doors ${part}::` + text.replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }

// Runs a script of ours, shows its lines as they come and keeps them for the notice.
function run(cmd, args, env) {
  return new Promise((res) => {
    const p = spawn(cmd, args, { stdio: ["ignore", "pipe", "inherit"], env: { ...process.env, ...env } });
    let out = "";
    p.stdout.on("data", (d) => { out += d; process.stdout.write(d); });
    p.on("error", (e) => res({ code: 1, out: String(e.message) }));
    p.on("close", (code) => res({ code, out }));
  });
}

(async () => {
  let r;
  if (part === "pull") {
    fs.mkdirSync(path.join(store, "home"), { recursive: true });
    const app = { exe, home: path.join(store, "home"), keyFile: path.join(store, "k", "key.bin"), port: await D.L.freePort() };
    for (const id of IDS) {
      const c = await D.cli(app, ["pull", id], { timeoutMs: 1200000 });
      if (c.code !== 0) { notice("error", `pull ${id}: exit ${c.code} ${(c.err || c.out).slice(-600)}`); process.exit(1); }
    }
    const files = fs.readdirSync(path.join(app.home, "models")).filter((f) => f.endsWith(".gguf")).map((f) => path.join(app.home, "models", f));
    files.sort((a, b) => (/qwen2/i.test(b) ? 1 : 0) - (/qwen2/i.test(a) ? 1 : 0));
    if (files.length !== IDS.length) { notice("error", "expected 2 model files, found " + files.length); process.exit(1); }
    fs.writeFileSync(list, JSON.stringify(files));
    notice("notice", "downloaded: " + files.map((f) => path.basename(f)).join(", "));
    return;
  }
  const [a, b] = JSON.parse(fs.readFileSync(list, "utf8"));
  const tool = (n) => path.join(__dirname, n);
  if (part === "doors") r = await run(process.execPath, [tool("four-doors.js"), "--exe", exe, "--model", a, "--dir", path.join(dir, "d")]);
  if (part === "day") r = await run(process.execPath, [tool("day-of-use.js"), "--exe", exe, "--model", a, "--second", b, "--dir", path.join(dir, "u")]);
  if (part === "together") r = await run(process.execPath, [tool("shared-prefix.js"), "--exe", exe, "--model", b, "--n", "1,4", "--dir", dir]);
  if (part === "clients") {
    const app = await D.open({ exe, model: a, base: path.join(dir, "c") });
    try { r = await run(arg("python") || "python3", [tool("ci-clients.py")], { DOORS_BASE: app.base, DOORS_KEY: app.key, DOORS_MODEL: app.modelId }); } finally { await app.stop(); }
  }
  notice(r.code === 0 ? "notice" : "error", r.out.trim().split(/\r?\n/).slice(-45).join("\n"));
  process.exit(r.code === 0 ? 0 : 1);
})().catch((e) => { notice("error", String(e.stack || e)); process.exit(1); });
