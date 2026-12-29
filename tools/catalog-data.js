#!/usr/bin/env node
// The model catalog as data (src/catalog/data.json): reading, strict checks, one way of writing it, and a hash of every field.
//   node tools/catalog-data.js check             strict checks, and src/catalog/rows-hash.txt must be the hash of the rows (exit 1 when not)
//   node tools/catalog-data.js stamp             after an edit: checks, writes the file again in the one layout and writes the hash
//   node tools/catalog-data.js hash [file.json]  prints the hash of the rows
// The program reads the same file with its own reader (src/catalog/data.rs); a Rust test hashes what IT read and compares it with rows-hash.txt,
// so the tools and the program can never see two different catalogs. No compile is needed after `stamp`: a program built with BURITI_NO_EMBED=1
// and its tests read both files at run time. Node standard library only; it reads and writes only these two files.
"use strict";
const fs = require("fs");
const path = require("path");
const crypto = require("crypto");

const DATA = "src/catalog/data.json";
const HASH = "src/catalog/rows-hash.txt";
// the fields of a row, in the order of the Rust struct (`CatalogEntry`); every one is required
const MODEL = { id: "s", name: "s", desc: "s", file: "s", url: "s", size: "n", sha256: "s", min_ram_gb: "n", native: "b", provider: "s", released: "s", params: "s", ctx_k: "n", license: "s", non_commercial: "b", langs: "s", english_best: "b", thinking: "b", coding: "b", embedding: "b", translation: "b", rerank: "b", decision: "b" };
const MMPROJ = { model_id: "s", url: "s", size: "n", sha256: "s", audio_languages: "l" };
const PART = { file: "s", url: "s", size: "n", sha256: "s" };
const SPLIT = { model_id: "s", parts: "p" };
const NAMED = { id: "s" };
// what a model did in the fixed small tasks (src/agent/trial.rs); only real runs, written by `node tools/agent-trials.js record`; a pair is [right, counted runs]
const TRIED = { model_id: "s", set: "n", date: "s", runs: "n", files: "r", sums: "r", sheet: "r", missing: "r", calls: "r", mistake: "s" };
const MISTAKES = ["invented_numbers", "invented_fact", "wrong_sum", "wrong_data", "other_name", "empty_file", "no_file", "no_tool", "bad_calls", "gave_up"];
const SECTIONS = { models: MODEL, mmproj: MMPROJ, splits: SPLIT, native_experimental: NAMED, audio_without_language_list: NAMED, tried: TRIED };
// where a line of a model row ends (only for the eyes)
const BREAK_AFTER = new Set(["name", "desc", "file", "url", "min_ram_gb", "ctx_k", "langs", "decision"]);

const isType = {
  s: (v) => typeof v === "string",
  n: (v) => Number.isSafeInteger(v) && v >= 0,
  b: (v) => typeof v === "boolean",
  l: (v) => Array.isArray(v) && v.every((x) => typeof x === "string"),
  p: (v) => Array.isArray(v),
  r: (v) => Array.isArray(v) && v.length === 2 && v.every(isType.n),
};

/** Unknown, missing or wrong-typed fields of one object. */
function shape(o, fields, at, out) {
  if (!o || typeof o !== "object" || Array.isArray(o)) { out.push(`${at}: not an object`); return; }
  for (const k of Object.keys(o)) if (!Object.hasOwn(fields, k) && k !== "note") out.push(`${at}: unknown field ${k}`);
  for (const [k, t] of Object.entries(fields)) {
    if (!Object.hasOwn(o, k)) out.push(`${at}: missing field ${k}`);
    else if (!isType[t](o[k])) out.push(`${at}: wrong type of ${k}`);
  }
  if (Object.hasOwn(o, "note") && typeof o.note !== "string") out.push(`${at}: the note is not a text`);
}

/** Every problem of the data (the same rules as `problems` in src/catalog/data.rs, plus the shapes that serde checks there). */
function problems(d) {
  const out = [];
  if (!d || typeof d !== "object") return ["not an object"];
  for (const k of Object.keys(d)) if (!Object.hasOwn(SECTIONS, k) && k !== "note") out.push(`unknown section ${k}`);
  for (const [s, fields] of Object.entries(SECTIONS)) {
    if (!Array.isArray(d[s])) { out.push(`missing section ${s}`); continue; }
    d[s].forEach((r, i) => shape(r, fields, `${s}[${i}]${r && (r.id || r.model_id) ? " " + (r.id || r.model_id) : ""}`, out));
  }
  if (out.length) return out;
  d.splits.forEach((s) => s.parts.forEach((p, i) => shape(p, PART, `splits ${s.model_id} part ${i + 1}`, out)));
  if (out.length) return out;
  const twice = (list, what) => { const seen = new Set(); for (const x of list) { if (seen.has(x)) out.push(`${what} ${x} appears twice`); seen.add(x); } };
  const file = (at, r) => {
    if (!/^[0-9a-f]{64}$/.test(r.sha256)) out.push(`${at}: sha256 is not 64 lower-case hex digits`);
    if (!r.url.startsWith("https://")) out.push(`${at}: the url is not https`);
    if (!(r.size > 0)) out.push(`${at}: no size`);
    if (r.file !== undefined && (!r.file || /[\\/]/.test(r.file))) out.push(`${at}: not a plain file name`);
  };
  const byId = new Map(d.models.map((m) => [m.id, m]));
  twice(d.models.map((m) => m.id), "the id");
  twice(d.models.map((m) => m.file), "the file");
  for (const m of d.models) { file(m.id, m); for (const k of ["id", "name", "desc"]) if (!m[k]) out.push(`${m.id}: empty ${k}`); }
  for (const [s, key] of [["mmproj", "model_id"], ["splits", "model_id"], ["native_experimental", "id"], ["audio_without_language_list", "id"], ["tried", "model_id"]]) {
    twice(d[s].map((r) => r[key]), s);
    for (const r of d[s]) if (!byId.has(r[key])) out.push(`${s}: ${r[key]} is not a model of the catalog`);
  }
  for (const t of d.tried) {
    const pairs = [t.files, t.sums, t.sheet, t.missing, t.calls];
    if (!/^\d{4}-\d\d-\d\d$/.test(t.date) || !t.set || !t.runs || pairs.some(([a, b]) => a > b) || pairs.every(([, b]) => !b)) out.push(`tried ${t.model_id}: the date or the numbers are wrong`);
    if (t.mistake && !MISTAKES.includes(t.mistake)) out.push(`tried ${t.model_id}: unknown mistake ${t.mistake}`);
  }
  for (const m of d.mmproj) file("mmproj " + m.model_id, m);
  for (const s of d.splits) {
    s.parts.forEach((p, i) => file(`${s.model_id} part ${i + 1}`, p));
    const m = byId.get(s.model_id), a = s.parts[0];
    if (!m) continue;
    if (s.parts.length < 2) out.push(`${s.model_id}: a split model has at least two parts`);
    else if (a.file !== m.file || a.url !== m.url || a.sha256 !== m.sha256) out.push(`${s.model_id}: the first part is not the file of the row`);
    else if (s.parts.reduce((n, p) => n + p.size, 0) !== m.size) out.push(`${s.model_id}: the parts do not add up to the size of the row`);
  }
  return out;
}

/** The data of a text, strictly: throws with every problem. */
function parse(text) {
  const d = JSON.parse(text);
  const p = problems(d);
  if (p.length) throw new Error(`${DATA}: ${p.length} problem(s)\n  ` + p.slice(0, 30).join("\n  "));
  return d;
}
/** The data of a text with no check, for the tools that only look something up: empty lists when it is not the catalog. */
function lenient(text) {
  let d = null;
  try { d = JSON.parse(String(text)); } catch { /* not JSON */ }
  const list = (k) => (d && Array.isArray(d[k]) ? d[k] : []);
  return Object.fromEntries(Object.keys(SECTIONS).map((k) => [k, list(k)]));
}
const load = (root = path.join(__dirname, "..")) => parse(fs.readFileSync(path.join(root, DATA), "utf8"));

/** Every field of every row in a fixed text: the program writes the same text from what it read (`canon` in src/catalog/data.rs). Notes are left out. */
function canon(d) {
  const row = (kind, o, fields) => kind + Object.keys(fields).map((k) => "\x1f" + k + "=" + (Array.isArray(o[k]) ? o[k].join(",") : String(o[k]))).join("") + "\n";
  let s = "";
  for (const m of d.models) s += row("model", m, MODEL);
  for (const m of d.mmproj) s += row("mmproj", m, MMPROJ);
  for (const m of d.splits) { s += row("split", m, { model_id: 1 }); for (const p of m.parts) s += row("part", p, PART); }
  for (const e of d.native_experimental) s += row("experimental", e, NAMED);
  for (const e of d.audio_without_language_list) s += row("audio_without_language_list", e, NAMED);
  for (const t of d.tried) s += row("tried", t, TRIED);
  return s;
}
const hash = (d) => crypto.createHash("sha256").update(canon(d), "utf8").digest("hex");

const J = JSON.stringify;
/** One model row as it is written in the file. */
function formatModel(m) {
  const lines = [];
  let line = [];
  const flush = () => { if (line.length) lines.push("      " + line.join(", ")); line = []; };
  for (const k of Object.keys(MODEL)) { line.push(`${J(k)}: ${J(m[k])}`); if (BREAK_AFTER.has(k)) flush(); }
  flush();
  if (m.note) lines.push("      " + `"note": ${J(m.note)}`);
  return "    {\n" + lines.join(",\n") + "\n    }";
}
function flat(o, fields) {
  return "{ " + [...Object.keys(fields), ...(o.note ? ["note"] : [])].map((k) => `${J(k)}: ${Array.isArray(o[k]) ? "[" + o[k].map((x) => J(x)).join(", ") + "]" : J(o[k])}`).join(", ") + " }";
}
/** The whole file, in the one layout. */
function format(d) {
  const list = (rows) => (rows.length ? "[\n" + rows.join(",\n") + "\n  ]" : "[]");
  const split = (s) => `    {\n      "model_id": ${J(s.model_id)},\n      "parts": [\n${s.parts.map((p) => "        " + flat(p, PART)).join(",\n")}\n      ]${s.note ? `,\n      "note": ${J(s.note)}` : ""}\n    }`;
  const body = {
    models: list(d.models.map(formatModel)),
    mmproj: list(d.mmproj.map((m) => "    " + flat(m, MMPROJ))),
    splits: list(d.splits.map(split)),
    native_experimental: list(d.native_experimental.map((e) => "    " + flat(e, NAMED))),
    audio_without_language_list: list(d.audio_without_language_list.map((e) => "    " + flat(e, NAMED))),
    tried: list(d.tried.map((t) => "    " + flat(t, TRIED))),
  };
  return "{\n" + [...(d.note ? [`  "note": ${J(d.note)}`] : []), ...Object.entries(body).map(([k, v]) => `  ${J(k)}: ${v}`)].join(",\n") + "\n}\n";
}

function main(argv) {
  const root = path.join(__dirname, "..");
  const at = (p) => path.join(root, p);
  const cmd = argv[0] || "check";
  if (cmd === "hash") { console.log(hash(parse(fs.readFileSync(argv[1] || at(DATA), "utf8")))); return 0; }
  const d = load(root), h = hash(d);
  if (cmd === "stamp") {
    fs.writeFileSync(at(DATA), format(d));
    fs.writeFileSync(at(HASH), h + "\n");
    console.log(`${d.models.length} models written, hash ${h}`);
    return 0;
  }
  if (cmd !== "check") { console.error("usage: node tools/catalog-data.js check | stamp | hash [file.json]"); return 2; }
  const want = fs.existsSync(at(HASH)) ? fs.readFileSync(at(HASH), "utf8").trim() : "";
  if (want !== h) { console.error(`${HASH} is not the hash of the rows: after an edit run  node tools/catalog-data.js stamp`); return 1; }
  console.log(`${d.models.length} models, ${d.mmproj.length} encoders, ${d.splits.length} split models: ok`);
  return 0;
}

module.exports = { DATA, HASH, MODEL, TRIED, MISTAKES, parse, lenient, load, problems, canon, hash, format, formatModel };
if (require.main === module) { try { process.exitCode = main(process.argv.slice(2)); } catch (e) { console.error(e.message); process.exitCode = 1; } }
