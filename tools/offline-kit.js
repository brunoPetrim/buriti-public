#!/usr/bin/env node
// Offline kit list (D147): prints what to download on a machine that is allowed to, with the SHA-256 to verify it.
// NO network access: it only reads a file and, with --verify, hashes the files of a folder. It runs nothing of the project.
//
// Usage:
//   node tools/offline-kit.js kit.json                  table of every file (kind, name, file, size, sha256, url)
//   node tools/offline-kit.js kit.json --format csv     csv | json | sums | urls | table
//   node tools/offline-kit.js kit.json --kind model     only these kinds (model, model-part, mmproj, whisper-model, whisper-vad, mlx-file)
//   node tools/offline-kit.js kit.json --id qwen3-0.6b  only this catalog id
//   node tools/offline-kit.js kit.json --verify DIR     hash the files found in DIR and say OK / BAD / MISSING (exit 1 on BAD)
//   node tools/offline-kit.js --catalog src/catalog/data.json  the same table read from the source tree (models, mmproj, shards)
// `kit.json` is what the app returns: Settings > Network > "Save the offline kit list", or GET /api/offline-kit with the
// session token. It matches the installed version exactly; the --catalog form matches the source tree you point it at.
// `sums` prints `<sha256>  <file>` lines that `sha256sum -c` understands (run it inside the folder with the files).
"use strict";
const fs = require("fs");
const path = require("path");
const CATALOG = require("./catalog-data.js");
const crypto = require("crypto");

const HEX64 = /^[0-9a-f]{64}$/;

function human(n) {
  if (n >= 2 ** 30) return (n / 2 ** 30).toFixed(2) + " GiB";
  if (n >= 2 ** 20) return (n / 2 ** 20).toFixed(1) + " MiB";
  if (n >= 2 ** 10) return (n / 2 ** 10).toFixed(1) + " KiB";
  return n + " B";
}

// ---- reading the app's JSON
function rowsFromKit(kit) {
  if (!kit || !Array.isArray(kit.files)) throw new Error("not an offline kit list (no 'files' array)");
  return kit.files.map((f, i) => {
    for (const k of ["kind", "file", "size", "sha256", "url"]) if (f[k] === undefined || f[k] === "") throw new Error(`row ${i}: missing '${k}'`);
    if (!HEX64.test(String(f.sha256).toLowerCase())) throw new Error(`row ${i} (${f.file}): the sha256 is not 64 hex digits`);
    if (!Number.isInteger(f.size) || f.size < 0) throw new Error(`row ${i} (${f.file}): bad size`);
    return { kind: f.kind, id: f.id || "", name: f.name || f.file, file: f.file, folder: f.folder || "models", size: f.size, sha256: String(f.sha256).toLowerCase(), url: f.url, license: f.license || "" };
  });
}

// ---- reading src/catalog/data.json
function rowsFromCatalogSource(text) {
  const c = CATALOG.lenient(text);
  const split = new Set(c.splits.map((s) => s.model_id));
  const rows = c.models.filter((m) => !split.has(m.id)).map((m) => ({ kind: "model", id: m.id, name: m.name, file: m.file, folder: "models", size: m.size, sha256: m.sha256, url: m.url, license: m.license }));
  for (const s of c.splits) for (const p of s.parts) rows.push({ kind: "model-part", id: s.model_id, name: s.model_id, file: p.file, folder: "models", size: p.size, sha256: p.sha256, url: p.url, license: "" });
  for (const m of c.mmproj) {
    const model = rows.find((r) => r.id === m.model_id);
    const base = model && model.kind === "model" ? model.file.replace(/\.gguf$/, "") : m.model_id;
    rows.push({ kind: "mmproj", id: m.model_id, name: model ? model.name : m.model_id, file: base + ".mmproj.gguf", folder: "models", size: m.size, sha256: m.sha256, url: m.url, license: model ? model.license : "" });
  }
  if (!rows.length) throw new Error("no catalog entries found in the file");
  return rows;
}

function filter(rows, opts) {
  return rows.filter((r) => (!opts.kind || opts.kind.includes(r.kind)) && (!opts.id || r.id === opts.id));
}

// ---- output
function table(rows) {
  const head = ["kind", "name", "file", "size", "sha256", "url"];
  const body = rows.map((r) => [r.kind, r.name, r.file, human(r.size), r.sha256, r.url]);
  const w = head.map((h, i) => Math.max(h.length, ...body.map((b) => String(b[i]).length)));
  const line = (c) => c.map((x, i) => String(x).padEnd(w[i])).join("  ").trimEnd();
  return [line(head), line(w.map((n) => "-".repeat(n))), ...body.map(line)].join("\n");
}

function csv(rows) {
  const q = (s) => (/[",\n]/.test(String(s)) ? '"' + String(s).replace(/"/g, '""') + '"' : String(s));
  return ["kind,id,name,file,folder,size,sha256,url,license", ...rows.map((r) => [r.kind, r.id, r.name, r.file, r.folder, r.size, r.sha256, r.url, r.license].map(q).join(","))].join("\n");
}

function sums(rows) {
  return rows.map((r) => `${r.sha256}  ${r.file}`).join("\n");
}

// ---- verification of a folder (hashing only)
function sha256File(p) {
  return new Promise((resolve, reject) => {
    const h = crypto.createHash("sha256");
    fs.createReadStream(p).on("data", (c) => h.update(c)).on("end", () => resolve(h.digest("hex"))).on("error", reject);
  });
}

// Looks for each file by its name in `dir` (and one level down, where models/ whisper-models/ may have been copied).
async function verify(rows, dir) {
  const found = (name) => {
    const direct = path.join(dir, name);
    if (fs.existsSync(direct)) return direct;
    for (const e of fs.readdirSync(dir, { withFileTypes: true })) {
      if (e.isDirectory()) {
        const p = path.join(dir, e.name, name);
        if (fs.existsSync(p)) return p;
      }
    }
    return null;
  };
  const out = [];
  for (const r of rows) {
    const p = found(r.file);
    if (!p) { out.push({ file: r.file, status: "MISSING" }); continue; }
    if (fs.statSync(p).size !== r.size) { out.push({ file: r.file, status: "BAD", why: "size " + fs.statSync(p).size + " instead of " + r.size }); continue; }
    const got = await sha256File(p);
    out.push(got === r.sha256 ? { file: r.file, status: "OK" } : { file: r.file, status: "BAD", why: "sha256 " + got });
  }
  return out;
}

function parseArgs(argv) {
  const o = { format: "table" };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--format") o.format = argv[++i];
    else if (a === "--kind") o.kind = String(argv[++i]).split(",");
    else if (a === "--id") o.id = argv[++i];
    else if (a === "--verify") o.verify = argv[++i];
    else if (a === "--catalog") o.catalog = argv[++i];
    else if (a.startsWith("--")) throw new Error("unknown option " + a);
    else o.file = a;
  }
  return o;
}

async function main(argv) {
  const o = parseArgs(argv);
  let rows;
  if (o.catalog) rows = rowsFromCatalogSource(fs.readFileSync(o.catalog, "utf8"));
  else if (o.file) rows = rowsFromKit(JSON.parse(fs.readFileSync(o.file, "utf8")));
  else throw new Error("give the kit.json saved by the app, or --catalog src/catalog/data.json (see the top of this file)");
  rows = filter(rows, o);
  if (o.verify) {
    const res = await verify(rows, o.verify);
    for (const r of res) console.log(r.status.padEnd(8) + r.file + (r.why ? "  (" + r.why + ")" : ""));
    const bad = res.filter((r) => r.status === "BAD").length;
    const missing = res.filter((r) => r.status === "MISSING").length;
    console.log(`${res.length - bad - missing} OK, ${bad} BAD, ${missing} missing of ${res.length}`);
    return bad ? 1 : 0;
  }
  const fmt = { table, csv, sums, json: (r) => JSON.stringify(r, null, 2), urls: (r) => r.map((x) => x.url).join("\n") }[o.format];
  if (!fmt) throw new Error("unknown format " + o.format);
  console.log(fmt(rows));
  console.error(`${rows.length} files, ${human(rows.reduce((s, r) => s + r.size, 0))} in total`);
  return 0;
}

module.exports = { rowsFromKit, rowsFromCatalogSource, table, csv, sums, verify, filter, human };

if (require.main === module) {
  main(process.argv.slice(2)).then((c) => process.exit(c), (e) => { console.error("error: " + e.message); process.exit(2); });
}
