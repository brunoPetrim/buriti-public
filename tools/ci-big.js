// The planner and checker of the manual workflow compare-llama-big (.github/workflows/compare-llama-big.yml, round a76): the catalog
// models whose file is above the 5 GB the development laptop may run, and the float (F16/BF16) controls that llama.cpp may never run
// on that laptop, compared with the pinned llama.cpp on a GitHub-hosted Linux runner. Node only, no packages. This file starts NOTHING:
// the run itself is `node tools/ci-compare-run.js run --model <id>` (the runner of every compare-llama workflow), which reads the
// entries of tools/ci-big-manifest.json next to its own table.
//
//   node tools/ci-big.js check                          the manifest is well formed, pinned and equal to the catalog (no network); exit 1 otherwise
//   node tools/ci-big.js list                           one line per entry: group, files, sizes, limits
//   node tools/ci-big.js plan --models <list> [--float true] [--stretch true] [--oses a,b]
//                                                       the matrix for $GITHUB_OUTPUT (one job per entry and runner); a refused entry is a warning notice
//   node tools/ci-big.js notice [--out ci-out]          the result of one job as notices (read with `node tools/ci-read.js <run id>`)
//
// Words of the input `entries` (the --models argument): entry ids (with or without the `big-` / `float-` prefix), and the group words `whole` (every whole-file
// entry), `floats` (every float control; needs --float true), `stretch` (needs --stretch true), `all` (= whole, plus floats when
// --float is on; never the stretch entries: those are named or asked for by their word).
"use strict";
const fs = require("fs"), path = require("path");
const { split } = require("./ci-list.js");

const MANIFEST = path.join(__dirname, "ci-big-manifest.json");
const BASE_TABLE = path.join(__dirname, "ci-compare-models.json");
const CATALOG = path.join(__dirname, "..", "src", "catalog", "data.json");
const SCHEMA = "buriti-ci-big/1";
const GB = 1e9;
// Linux only: the macOS runner has 7 GB of RAM, below every file here
const RUNNERS = { "ubuntu-latest": "Linux x86-64", "ubuntu-24.04-arm": "Linux ARM64" };
const GROUPS = ["whole", "stretch", "float"];
// the limits the owner set for this workflow (2027-01-01): a whole file up to about 10 GB (10.5 leaves room for the 9.95 GB file), a
// stretch file below the 16 GB of RAM of the runner, a float file of 12 GB or less
const LIMITS = { whole_bytes: 10.5 * GB, stretch_bytes: 15 * GB, float_bytes: 12 * GB, quant_min_bytes: 5 * GB };
const MAX_STEP_MINUTES = 170; // the two builds take up to 180 of the 360 minutes a job may last
const BUILD_MINUTES = 180;
const OWN_ENV_ALLOWED = ["BURITI_NO_REPACK", "BURITI_NO_REPACK_IQ4NL", "BURITI_NO_IQ_WIDE"]; // memory-saving switches only

// planted bugs for the node tests (read once): 1 a placeholder instead of a SHA-256 is accepted, 2 `all` also selects the stretch
// entries, 3 a float control is planned without the float file, 4 the notice says "identical" when token ids differ, 5 a file that is
// not pinned to a commit is accepted, 6 a catalog file with another size than the catalog is accepted
const PLANT = Number(process.env.BURITI_PLANT_A76_BIG || 0);
const plant = (n) => PLANT === n;

// ------------------------------------------------------------------------------------------------ pure parts (tested)

const hex = (s, n) => typeof s === "string" && new RegExp(`^[0-9a-f]{${n}}$`).test(s);

/** The problems of one file entry; empty = it may be downloaded. A placeholder (FILL-IN, TODO, empty) is a problem, never a value. */
function fileProblems(f) {
  const bad = [];
  if (!f || typeof f !== "object") return ["no file entry"];
  if (!/^[A-Za-z0-9][A-Za-z0-9._-]*\.gguf$/.test(f.file || "")) bad.push("bad file name");
  let u = null;
  try { u = new URL(f.url); } catch (_) { /* reported below */ }
  if (!u || u.protocol !== "https:" || u.hostname !== "huggingface.co" || !/^\/[^/]+\/[^/]+\/resolve\/main\/.+\.gguf$/.test(u.pathname)) bad.push("the address is not https://huggingface.co/<owner>/<name>/resolve/main/<file>.gguf");
  else if (path.posix.basename(u.pathname) !== f.file) bad.push("the address names another file");
  if (!plant(5) && !hex(f.revision, 40)) bad.push("not pinned: `revision` is not a commit of the repository (40 hex characters)");
  if (!Number.isInteger(f.bytes) || f.bytes <= 0) bad.push("no size in bytes");
  if (!plant(1) && !hex(f.sha256, 64)) bad.push("no SHA-256 (64 hex characters; a placeholder is not a hash)");
  if (typeof f.source !== "string" || !/^(catalog:[a-z0-9][a-z0-9._-]*|hub:[A-Za-z0-9._-]+\/[A-Za-z0-9._-]+)/.test(f.source)) bad.push("`source` must start with catalog:<id> or hub:<owner>/<name>");
  return bad;
}

/** The problems of one entry. `catalog` is the array of catalog rows (or null when the catalog is not in the checkout). */
function entryProblems(id, e, catalog) {
  const bad = [];
  if (!/^(big|float)-[a-z0-9][a-z0-9._-]*$/.test(id)) bad.push("the id must start with big- or float-");
  if (!e || typeof e !== "object") return [...bad, "no entry"];
  if (e.suite !== "big" || e.kind !== "chat") bad.push("suite must be big and kind chat");
  if (!GROUPS.includes(e.group)) bad.push("group must be one of " + GROUPS.join(", "));
  if ((e.group === "float") !== id.startsWith("float-")) bad.push("the prefix of the id and the group disagree");
  if (typeof e.title !== "string" || !e.title) bad.push("no title");
  if (!Number.isInteger(e.limit_minutes) || e.limit_minutes < 20 || e.limit_minutes > MAX_STEP_MINUTES) bad.push(`limit_minutes must be 20 to ${MAX_STEP_MINUTES}`);
  if (!(e.min_ram_gib > 0 && e.min_ram_gib <= 15)) bad.push("min_ram_gib must be 1 to 15 (a Linux runner reports about 15.6 GiB)");
  for (const k of Object.keys(e.own_env || {})) if (!OWN_ENV_ALLOWED.includes(k) || e.own_env[k] !== "1") bad.push("own_env may only set " + OWN_ENV_ALLOWED.join(", ") + " to 1");
  if (e.parts || e.splits) bad.push("a split file is not supported by the runner");
  // the thinking switch of the chat requests, the same on both sides (tools/ci-compare-run.js buildPlan); absent = each side's default
  if (e.thinking !== undefined && typeof e.thinking !== "boolean") bad.push("thinking must be true or false");
  if (e.chat_thinking_extra !== undefined && (e.chat_thinking_extra !== true && e.chat_thinking_extra !== false || typeof e.thinking !== "boolean")) bad.push("chat_thinking_extra must be true or false and needs thinking");
  // llama-server b13683 defaults to thinking ON; the own engine writes the Gemma 4 prompt with thinking off (its switch is not plumbed)
  if (e.arch === "gemma4" && e.thinking !== false) bad.push("a gemma4 entry must say \"thinking\": false (llama.cpp's default writes a think system turn the own engine does not write)");
  const files = e.files && typeof e.files === "object" ? e.files : {};
  const dv = Array.isArray(e.default_variants) ? e.default_variants : [];
  if (dv.length !== 1 || !files[dv[0]]) bad.push("default_variants must name exactly one file of the entry");
  const fl = e.float_variant || null;
  if (fl && fl !== "F16") bad.push("float_variant must be F16 (the runner judges a label that starts with F16 by the float bar)");
  if (e.group === "float" && !(fl && files[fl])) bad.push("a float entry needs its float file");
  if (fl && files[fl] && !["F16", "BF16"].includes(files[fl].format)) bad.push("the float file must say its format: F16 or BF16");
  for (const [label, f] of Object.entries(files)) {
    for (const p of fileProblems(f)) bad.push(`${label}: ${p}`);
    if (!f || !Number.isInteger(f.bytes)) continue;
    if (label === fl) { if (f.bytes > LIMITS.float_bytes) bad.push(`${label}: the float file is above 12 GB`); continue; }
    const max = e.group === "stretch" ? LIMITS.stretch_bytes : LIMITS.whole_bytes;
    if (f.bytes > max) bad.push(`${label}: ${(f.bytes / GB).toFixed(2)} GB is above the limit of the group ${e.group}`);
    if (e.group === "stretch" && f.bytes <= LIMITS.whole_bytes) bad.push(`${label}: fits the group whole`);
    if (e.group === "whole" && f.bytes <= LIMITS.quant_min_bytes) bad.push(`${label}: 5 GB or less runs on the development laptop and belongs to the other workflows`);
    // a catalog file is the catalog's own file: same address, size and hash
    const m = /^catalog:([a-z0-9][a-z0-9._-]*)/.exec(f.source || "");
    if (m && catalog) {
      const row = catalog.find((r) => r.id === m[1]);
      if (!row) bad.push(`${label}: the catalog has no row ${m[1]}`);
      else if (row.url !== f.url || row.sha256 !== f.sha256 || row.file !== f.file || (!plant(6) && row.size !== f.bytes)) bad.push(`${label}: not the file of the catalog row ${m[1]} (address, size or SHA-256 differs)`);
      if (m[1] !== e.catalog_id) bad.push(`${label}: catalog_id of the entry is ${e.catalog_id}`);
    }
  }
  if (dv.length === 1 && files[dv[0]] && !/^catalog:/.test(files[dv[0]].source || "")) bad.push("the compared file must be a catalog file");
  return bad;
}

/** { usable: {id: entry}, refused: [{id, problems}], problems: [manifest level] }. A refused entry never reaches a runner. */
function checkManifest(man, { catalog = null, baseIds = [] } = {}) {
  const out = { usable: {}, refused: [], problems: [] };
  if (!man || man.schema !== SCHEMA) out.problems.push("schema is not " + SCHEMA);
  const models = (man && man.models) || {};
  if (!Object.keys(models).length) out.problems.push("no entries");
  for (const [id, e] of Object.entries(models)) {
    const p = entryProblems(id, e, catalog);
    if (baseIds.includes(id)) p.push("the id is already in tools/ci-compare-models.json (that table wins: this entry would never run)");
    if (p.length) out.refused.push({ id, problems: p }); else out.usable[id] = e;
  }
  return out;
}

const yes = (v) => v === true || /^(1|true|yes|on)$/i.test(String(v == null ? "" : v));

/** The matrix of the workflow. Throws on an unknown word, an unknown runner, or an empty selection; a refused entry that was asked for by
 *  name is an error, one reached through a group word is left out and listed in `left_out`. */
function planBig(usable, refused, o = {}) {
  const float = yes(o.float), stretch = yes(o.stretch);
  const oses = split(o.oses || "ubuntu-latest");
  const badOs = oses.filter((x) => !RUNNERS[x]);
  if (badOs.length) throw new Error(`unknown runner(s): ${badOs.join(", ")}; known: ${Object.keys(RUNNERS).join(", ")}`);
  if (!oses.length) throw new Error("no runner");
  const ids = Object.keys(usable);
  const of = (g) => ids.filter((id) => usable[id].group === g);
  const words = split(o.models || "");
  if (!words.length) throw new Error("no model was named: give ids, or one of the words whole, floats, stretch, all");
  const picked = [], left_out = [];
  const add = (id) => { if (!picked.includes(id)) picked.push(id); };
  const refusedIds = refused.map((r) => r.id);
  for (const w0 of words) {
    const w = w0.toLowerCase();
    if (w === "all") { of("whole").forEach(add); if (float) of("float").forEach(add); if (plant(2)) of("stretch").forEach(add); continue; }
    if (w === "whole") { of("whole").forEach(add); continue; }
    if (w === "floats") { if (!float) throw new Error("`floats` needs the float box: without it the float file would not be run"); of("float").forEach(add); continue; }
    if (w === "stretch") { if (!stretch) throw new Error("`stretch` needs the stretch box"); of("stretch").forEach(add); continue; }
    const cand = [w0, "big-" + w0, "float-" + w0].filter((x) => usable[x]);
    // a bare catalog id may have both a whole entry and a float entry: then the float box decides
    const id = cand.length > 1 ? (float ? cand.find((x) => x.startsWith("float-")) : cand.find((x) => x.startsWith("big-"))) : cand[0];
    if (!id) {
      const r = [w0, "big-" + w0, "float-" + w0].find((x) => refusedIds.includes(x));
      if (r) throw new Error(`${r} is refused by the manifest check: ${refused.find((x) => x.id === r).problems.join("; ")}`);
      throw new Error(`unknown model: ${w0}; known: ${ids.join(", ")}`);
    }
    const e = usable[id];
    if (e.group === "stretch" && !stretch) throw new Error(`${id} is a stretch entry (it may not fit the RAM of the runner): tick the stretch box to run it`);
    if (e.group === "float" && !float && !plant(3)) throw new Error(`${id} is a float control: tick the float box (without it only the quantized file would run)`);
    add(id);
  }
  for (const r of refused) left_out.push(`${r.id}: ${r.problems.join("; ")}`);
  const include = [];
  for (const id of picked) {
    const e = usable[id];
    const withFloat = float && !!(e.float_variant && e.files[e.float_variant]);
    for (const os of oses) include.push({ model: id, os, name: `${e.title.split(" (")[0]} on ${RUNNERS[os]}${withFloat ? " (with the float file)" : ""}`, float: withFloat, limit: e.limit_minutes, job_limit: Math.min(360, e.limit_minutes + BUILD_MINUTES + 10) });
  }
  if (!include.length) throw new Error("nothing selected");
  return { include, left_out };
}

/** The lines of the result notice of one job, from the compare.json the runner wrote. `bad` = something to look at. */
function summaryLines(comp) {
  const L = [], flags = [];
  if (!comp || !Array.isArray(comp.models) || !comp.models.length) return { lines: ["no result: the comparison did not write a model section"], bad: true };
  L.push(`llama.cpp ${(comp.llama_cpp && comp.llama_cpp.tag) || "?"}, ${(comp.machine && (comp.machine.cpu_model || comp.machine.arch)) || "runner"}, ${(comp.conditions && comp.conditions.threads) || "?"} threads, CPU only; one run`);
  for (const m of comp.models) {
    L.push(`${m.id}: ${m.title}`);
    for (const v of m.variants || []) {
      const t = v.tokens, lg = v.logits || {};
      const parts = [];
      if (t && t.status === "measured") {
        const same = t.texts_identical === t.texts_total && t.chat_identical === t.chat_total;
        parts.push(`token ids ${t.texts_identical} of ${t.texts_total}, chat prompt ids ${t.chat_identical} of ${t.chat_total}${same || plant(4) ? " (identical)" : " (DIFFER)"}`);
        if (!same) { flags.push("token ids differ"); if (t.first_difference) parts.push("first difference: " + String(t.first_difference).slice(0, 160)); }
      } else if (t) parts.push("token ids not compared: " + String(t.why || "").slice(0, 120));
      for (const k of ["text", "chat"]) if (lg[k]) {
        parts.push(`${k}: same first choice ${lg[k].top1}, mean ${lg[k].mean_abs_dlogprob}, largest ${lg[k].max_abs_dlogprob}`);
        if (lg[k].top1_pct !== 100) flags.push(`first choice differs (${k})`);
      }
      if (!v.logits) flags.push(`${v.label}: no logits compared`);
      if (v.chat_thinking) parts.push("chat asked with thinking " + v.chat_thinking);
      if (v.error_vs_float_not_computed) parts.push("error against the float file: " + String(v.error_vs_float_not_computed).slice(0, 300));
      if (v.error_vs_float) parts.push(`error against the float file (${v.error_vs_float.kind}${v.error_vs_float.positions !== undefined ? ", " + v.error_vs_float.positions + " positions" : ""}${v.error_vs_float.dropped_note ? "; " + String(v.error_vs_float.dropped_note).slice(0, 200) : ""}): own ${v.error_vs_float.own.mean_abs_dlogprob}, llama.cpp ${v.error_vs_float.llama.mean_abs_dlogprob}, ratio ${v.error_vs_float.ratio}`);
      if (v.verdicts && v.verdicts.logits) parts.push("verdict: " + v.verdicts.logits + (v.verdicts.error_ratio ? "; " + v.verdicts.error_ratio : ""));
      if (v.own_engine_env) parts.push("own engine ran with " + v.own_engine_env);
      for (const s of (v.skipped || []).slice(0, 4)) { parts.push("skipped: " + String(s).slice(0, 200)); if (!/^position excluded/.test(s)) flags.push(`${v.label}: ${String(s).slice(0, 60)}`); }
      L.push(`  ${v.label}${v.bytes ? ` (${(v.bytes / GB).toFixed(2)} GB)` : ""}: ${parts.join("; ") || "nothing ran"}`);
    }
  }
  if (flags.length) L.push("LOOK AT: " + [...new Set(flags)].join(" | "));
  return { lines: L, bad: flags.length > 0 };
}

// ------------------------------------------------------------------------------------------------ the command line

const readJson = (p) => JSON.parse(fs.readFileSync(p, "utf8"));
function loadChecked() {
  const catalog = fs.existsSync(CATALOG) ? readJson(CATALOG).models : null;
  const baseIds = fs.existsSync(BASE_TABLE) ? Object.keys(readJson(BASE_TABLE).models || {}) : [];
  return checkManifest(readJson(MANIFEST), { catalog, baseIds });
}
function notice(kind, title, text) { console.log(`::${kind} title=big ${title}::` + String(text).replace(/%/g, "%25").replace(/\r?\n/g, "%0A").slice(0, 3500)); }
const arg = (a, n, d) => { const i = a.indexOf("--" + n); return i >= 0 && a[i + 1] !== undefined ? a[i + 1] : d; };

module.exports = { MANIFEST, SCHEMA, RUNNERS, GROUPS, LIMITS, MAX_STEP_MINUTES, OWN_ENV_ALLOWED, fileProblems, entryProblems, checkManifest, planBig, summaryLines, yes };

if (require.main === module) {
  const a = process.argv.slice(2);
  const part = a[0];
  try {
    if (part === "check") {
      const c = loadChecked();
      for (const p of c.problems) console.log("PROBLEM " + p);
      for (const r of c.refused) console.log(`REFUSED ${r.id}: ${r.problems.join("; ")}`);
      console.log(`${Object.keys(c.usable).length} usable entr${Object.keys(c.usable).length === 1 ? "y" : "ies"}, ${c.refused.length} refused`);
      if (c.problems.length || c.refused.length) process.exit(1);
    } else if (part === "list") {
      const c = loadChecked();
      for (const [id, e] of Object.entries(c.usable)) console.log(`${id}\t${e.group}\t${Object.entries(e.files).map(([l, f]) => `${l}${f.format ? "/" + f.format : ""} ${(f.bytes / GB).toFixed(2)} GB`).join(", ")}\tlimit ${e.limit_minutes} min${e.own_env ? "\t" + Object.keys(e.own_env).join(",") : ""}`);
      for (const r of c.refused) console.log(`${r.id}\tREFUSED\t${r.problems.join("; ")}`);
    } else if (part === "plan") {
      const c = loadChecked();
      if (c.problems.length) throw new Error("the manifest cannot be used: " + c.problems.join("; "));
      const m = planBig(c.usable, c.refused, { models: arg(a, "models", ""), float: arg(a, "float", "false"), stretch: arg(a, "stretch", "false"), oses: arg(a, "oses", "") });
      if (m.left_out.length) notice("warning", "entries refused by the manifest check (not run)", m.left_out.join("\n"));
      const line = JSON.stringify({ include: m.include });
      console.log("matrix=" + line);
      if (process.env.GITHUB_OUTPUT) fs.appendFileSync(process.env.GITHUB_OUTPUT, "matrix=" + line + "\n");
    } else if (part === "notice") {
      const file = path.join(arg(a, "out", process.env.BURITI_CI_OUT || "ci-out"), "compare.json");
      if (!fs.existsSync(file)) { notice("error", "result", "no compare.json: the comparison step did not finish (time limit, out of memory, or a failed download); see the report notices of this job"); process.exit(1); }
      const s = summaryLines(readJson(file));
      console.log(s.lines.join("\n"));
      notice(s.bad ? "warning" : "notice", "result", s.lines.join("\n"));
    } else { console.error("usage: node tools/ci-big.js check|list|plan|notice (see the header)"); process.exit(2); }
  } catch (e) { notice("error", String(part), String(e.message || e)); console.error("ci-big: " + (e && e.message ? e.message : e)); process.exit(1); }
}
