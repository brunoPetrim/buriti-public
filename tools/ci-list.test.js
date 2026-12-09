// Tests of the `all` rule of the multi-item workflow inputs (D-draft m7): tools/ci-list.js and the four tools that use it.
// Run: node --test tools/ci-list.test.js   (no network, no program started, no workflow run)
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { expandList, langsOfInterface } = require("./ci-list.js");
const M = require("./ci-models.js");
const R = require("./ci-compare-run.js");
const B = require("./browser-check.js");
const V = require("./ci-visiondocs.js");

const KNOWN = ["a", "b", "c"];
test("expandList: all in any case, alone or inside the list, none, empty and plain lists", () => {
  for (const raw of ["all", "ALL", "All", " all ", "a,all", "all,c", "x, AlL ,y"]) assert.strictEqual(expandList(raw, { all: KNOWN }).all, true, raw);
  assert.deepStrictEqual(expandList("ALL", { all: KNOWN }).items, KNOWN);
  assert.deepStrictEqual(expandList("b,all", { all: KNOWN }).items, KNOWN, "no duplicates");
  assert.deepStrictEqual(expandList("all,extra", { all: KNOWN }).items, [...KNOWN, "extra"], "an explicit name is kept for the caller to validate");
  assert.deepStrictEqual(expandList("", { all: KNOWN, def: ["b"] }).items, ["b"]);
  assert.deepStrictEqual(expandList(undefined, { all: KNOWN, def: ["b"] }).items, ["b"]);
  assert.deepStrictEqual(expandList("a, c", { all: KNOWN }).items, ["a", "c"]);
  assert.deepStrictEqual(expandList("None", { all: KNOWN, noneOk: true }), { items: [], all: false, none: true });
  assert.deepStrictEqual(expandList("none", { all: KNOWN }).items, ["none"], "none is an ordinary item where not allowed");
  assert.deepStrictEqual(expandList("a,b", { re: /,/ }).items, ["a", "b"]);
  assert.deepStrictEqual(expandList("a b", { re: /,/ }).items, ["a b"], "comma-only splitting keeps spaces inside an item");
  assert.strictEqual(expandList("allx,xall", { all: KNOWN }).all, false, "all is a whole word");
});

test("langsOfInterface: the 34 codes of web/i18n.js, nothing evaluated", () => {
  const c = langsOfInterface();
  if (!c.length) return; // a checkout without web/
  assert.strictEqual(c.length, 34);
  for (const x of ["en", "pt", "ar", "ur", "ja", "th", "de", "pap", "fil"]) assert.ok(c.includes(x), x);
  assert.deepStrictEqual(langsOfInterface('const LANG_NAMES = {\n  pt: "P", "zh-Hans": "Z", en: "E",\n};'), ["pt", "zh-Hans", "en"]);
  assert.deepStrictEqual(langsOfInterface("nothing here"), []);
});

test("validate-models plan (ci-models.js): models and formats accept all, ALL, a,all", () => {
  const every = M.planMatrix({ models: "all", oses: "ubuntu-latest" });
  assert.ok(every.families.include.length >= 7);
  assert.ok(!every.families.include.some((e) => e.id === "mistral-7b-v0.3"), "Mistral still needs its own input");
  for (const raw of ["ALL", "qwen3-0.6b,all", " All "]) assert.deepStrictEqual(M.planMatrix({ models: raw, oses: "ubuntu-latest" }).families.include, every.families.include, raw);
  assert.ok(M.planMatrix({ models: "all", mistral: "true", oses: "ubuntu-latest" }).families.include.some((e) => e.id === "mistral-7b-v0.3"));
  assert.strictEqual(M.planMatrix({ models: "None", oses: "ubuntu-latest" }).has_families, false);
  assert.throws(() => M.planMatrix({ models: "all,nope", oses: "ubuntu-latest" }), /unknown model/);
  const fmt = M.planMatrix({ formats: "all", oses: "ubuntu-latest" }).formats_list.split(" ");
  assert.ok(fmt.length >= 14);
  assert.deepStrictEqual(M.planMatrix({ formats: "Q4_0,ALL", oses: "ubuntu-latest" }).formats_list.split(" "), fmt);
  assert.throws(() => M.planMatrix({ formats: "all,ZZZ", oses: "ubuntu-latest" }), /unknown format/);
  assert.strictEqual(M.planMatrix({ formats: "none", oses: "ubuntu-latest" }).has_formats, false);
});

test("compare-llama plan (ci-compare-run.js): models accept all in any case and inside the list; formats pass on as the word all", () => {
  const models = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  for (const suite of ["dense", "formats", "embed-rerank", "moe-code"]) {
    const base = R.planMatrix(models, { suite, models: "", oses: "ubuntu-latest" }).include.map((e) => e.model);
    assert.ok(base.length > 0, suite);
    for (const raw of ["all", "ALL", Object.keys(models).find((k) => models[k].suite === suite) + ",All"]) assert.deepStrictEqual(R.planMatrix(models, { suite, models: raw, oses: "ubuntu-latest" }).include.map((e) => e.model), base, suite + " " + raw);
  }
  assert.ok(!R.planMatrix(models, { suite: "moe-code", models: "all", oses: "ubuntu-latest" }).include.some((e) => e.model === "mistral-7b-v0.3"), "opt-in model still needs its input");
  assert.throws(() => R.planMatrix(models, { suite: "dense", models: "all,nope" }), /unknown model/);
  assert.strictEqual(R.planMatrix(models, { suite: "formats", models: "all", formats: "Q2_K,All", oses: "ubuntu-latest" }).include[0].formats, "all");
  assert.strictEqual(R.planMatrix(models, { suite: "formats", models: "all", formats: "Q2_K", oses: "ubuntu-latest" }).include[0].formats, "Q2_K");
  assert.strictEqual(R.planMatrix(models, { suite: "formats", models: "all", formats: "", oses: "ubuntu-latest" }).include[0].formats, "");
});

test("compare-llama run: variantLabels expands all from the files of the model, once, without the float reference", () => {
  const models = JSON.parse(fs.readFileSync(path.join(__dirname, "ci-compare-models.json"), "utf8")).models;
  const q = models["formats-qwen2.5-0.5b"], l = models["formats-llama3.2-1b"];
  assert.deepStrictEqual(R.variantLabels("", q), q.default_variants);
  assert.deepStrictEqual(R.variantLabels("Q2_K", q), ["Q2_K"]);
  for (const raw of ["all", "ALL", "Q2_K,All"]) {
    const x = R.variantLabels(raw, l);
    assert.deepStrictEqual(new Set(x), new Set(Object.keys(l.files).filter((k) => k !== "F16")), raw);
    assert.strictEqual(x.length, new Set(x).size);
    assert.ok(!x.includes("F16"));
  }
  assert.ok(R.variantLabels("all", l).includes("IQ4_NL") && R.variantLabels("all", l).length > l.default_variants.length);
  assert.deepStrictEqual(R.variantLabels("all,ZZZ", q).slice(-1), ["ZZZ"], "an unknown explicit name still reaches the 'unknown variant' error");
});

test("browser-check: suites and langs accept all (the one table of suites; the 34 languages of web/i18n.js)", () => {
  assert.deepStrictEqual(B.resolveSuites("ALL"), B.ALL_SUITES);
  assert.deepStrictEqual(B.resolveSuites("ui,all"), B.ALL_SUITES);
  assert.deepStrictEqual(B.resolveSuites("ui,kbd"), ["ui", "kbd"]);
  assert.deepStrictEqual(B.resolveSuites("ui,report,site,a11y,kbd"), ["ui", "report", "site", "a11y", "kbd"]);
  const l = B.resolveLangs("All");
  if (langsOfInterface().length) { assert.strictEqual(l.length, 34); assert.deepStrictEqual(B.resolveLangs("en,all"), l); }
  assert.deepStrictEqual(B.resolveLangs("en,ar"), ["en", "ar"]);
});

test("ci-visiondocs: parts accept all", () => {
  assert.deepStrictEqual([...V.resolveParts("All")], V.ALL_PARTS);
  assert.deepStrictEqual([...V.resolveParts("docs,ALL")].sort(), [...V.ALL_PARTS].sort());
  assert.deepStrictEqual([...V.resolveParts("docs")], ["docs"]);
  assert.deepStrictEqual([...V.resolveParts("")], V.ALL_PARTS);
});

// ---- the workflows: every multi-item string input says "or: all"; the YAML text around it is intact (no YAML parser on this machine) ----
const wfDir = path.join(__dirname, "..", ".github", "workflows");
const MULTI = new Set(["models", "formats", "langs", "suites", "parts"]);
// inputs of one workflow file by indentation: { name: { description, type, default } } (the workflows use 6/8 spaces and one-line quoted values)
function inputsOf(text) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const out = {};
  let i = lines.findIndex((l) => /^ {2}workflow_dispatch:\s*$/.test(l));
  if (i < 0) return out;
  const j = lines.findIndex((l, k) => k > i && /^ {4}inputs:\s*$/.test(l));
  if (j < 0) return out;
  let cur = null;
  for (let k = j + 1; k < lines.length; k++) {
    const l = lines[k];
    if (/^\S/.test(l) || /^ {0,3}\S/.test(l)) break;
    let m;
    if ((m = /^ {6}([a-z_0-9]+):\s*$/.exec(l))) cur = out[m[1]] = {};
    else if (cur && (m = /^ {8}(description|type|default):\s*(.*)$/.exec(l))) cur[m[1]] = m[2];
  }
  return out;
}
const unq = (s) => (s || "").replace(/^"(.*)"$/, "$1");
function badMulti(text) {
  const bad = [];
  for (const [n, v] of Object.entries(inputsOf(text))) {
    if (!MULTI.has(n) || v.type !== "string") continue;
    const d = v.description || "";
    if (!/^".*"$/.test(d) || /(?<!\\)"/.test(unq(d))) bad.push(n + ": description is not one clean quoted line");
    else if (!/or: all\b/.test(unq(d))) bad.push(n + ": description lacks 'or: all'");
  }
  return bad;
}
const files = fs.existsSync(wfDir) ? fs.readdirSync(wfDir).filter((f) => f.endsWith(".yml")).sort() : [];
test("every workflow: multi-item string inputs say 'or: all' and keep a clean description line", () => {
  let seen = 0;
  for (const f of files) {
    const t = fs.readFileSync(path.join(wfDir, f), "utf8");
    assert.ok(!/\t/.test(t), f + ": tab character");
    assert.deepStrictEqual(badMulti(t), [], f);
    seen += Object.keys(inputsOf(t)).filter((n) => MULTI.has(n) && inputsOf(t)[n].type === "string").length;
  }
  if (files.length) assert.strictEqual(seen, 12, "models x5, formats x2, langs x2, suites x2, parts x1"); // a new multi-item input must be listed here on purpose
});
test("the workflow check has teeth: a description without 'or: all' (or with a stray quote) is reported", () => {
  const good = '  workflow_dispatch:\n    inputs:\n      suites:\n        description: "Suites (a,b; or: all)"\n        type: string\n        default: "a"\n';
  assert.deepStrictEqual(badMulti(good), []);
  assert.strictEqual(badMulti(good.replace("; or: all", "")).length, 1);
  assert.strictEqual(badMulti(good.replace("Suites (", 'Su"ites (')).length, 1);
  assert.deepStrictEqual(badMulti(good.replace("type: string", "type: boolean")), [], "booleans are not lists");
});
test("the plan steps still pass the raw input to the tools (the tools do the expansion, not the shell)", () => {
  const need = { "compare-llama-dense.yml": /--models "\$MODELS"/, "compare-llama-formats.yml": /--formats "\$FORMATS"/, "compare-llama-moe-code.yml": /--models "\$MODELS"/, "compare-llama-embed-rerank.yml": /--models "\$MODELS"/, "validate-browsers.yml": /--suites "\$\{SUITES:-/, "validate-safari-sudo.yml": /--langs "\$LANGS"/, "validate-vision-docs.yml": /--parts "\$\{PARTS:-/ };
  for (const [f, re] of Object.entries(need)) { const p = path.join(wfDir, f); if (fs.existsSync(p)) assert.match(fs.readFileSync(p, "utf8"), re, f); }
});

test("compare-llama-formats: labels pasted with spaces work like commas (six CI jobs died on 'unknown variant' with a space-separated list, 2026-12-08)", () => {
  const spec = { default_variants: ["Q4_K_M", "Q2_K"], float_variant: "F16", files: { Q4_K_M: {}, F16: {}, Q2_K: {}, Q3_K_S: {} } };
  const R = require("./ci-compare-run.js");
  assert.deepStrictEqual(R.variantLabels("Q4_K_M Q2_K Q3_K_S", spec), ["Q4_K_M", "Q2_K", "Q3_K_S"]);
  assert.deepStrictEqual(R.variantLabels("Q4_K_M, Q2_K ,Q3_K_S", spec), ["Q4_K_M", "Q2_K", "Q3_K_S"]);
  assert.deepStrictEqual(R.variantLabels("", spec), ["Q4_K_M", "Q2_K"]);
  assert.deepStrictEqual(R.variantLabels("ALL", spec).sort(), ["Q2_K", "Q3_K_S", "Q4_K_M"], "all = every non-float file");
  // teeth: the OLD comma-only behaviour would have kept the whole string as ONE label, which no table has
  assert.strictEqual(R.variantLabels("Q4_K_M Q2_K", spec).some((l) => l.includes(" ")), false);
  // the plan keeps the string and the run job parses it the same way
  const plan = R.planMatrix(require("./ci-compare-models.json").models, { suite: "formats", models: "formats-qwen2.5-0.5b", formats: "Q4_K_M Q2_K", oses: "ubuntu-latest," });
  assert.strictEqual(plan.include[0].formats, "Q4_K_M Q2_K");
});
