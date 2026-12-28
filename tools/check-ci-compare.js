// Checks the comparison set of D164 (called by tools/check-ci-hashes.js; also usable alone: node tools/check-ci-compare.js [--self-test]):
//  - tools/ci-compare-models.json: every file has a valid SHA-256, a size and an https huggingface.co URL; a `catalog:` entry equals src/catalog/data.json
//    (URL, SHA-256, size); a `hub:` entry has nothing in the repository to be compared with (its hash came from the Hub tree API and is checked again
//    at every download);
//  - tools/llama-cpp-ci-manifest.txt: tag b13683 and exactly the three package lines;
//  - every .github/workflows/compare-llama-*.yml keeps the owner's conditions: workflow_dispatch only, permissions exactly `contents: read`, no
//    secret, cache or artifact action, no `llama-connect` outside a comment, the only action is the checkout pinned by the same hash as ci.yml,
//    the public-repository condition, a timeout, and the rules comment at the top.
// Reads files only.
"use strict";
const fs = require("fs");
const path = require("path");
const CATALOG = require("./catalog-data.js");
const root = path.join(__dirname, "..");
const rd = (p) => fs.readFileSync(path.join(root, p), "utf8");

function catalogFiles(src) {
  const c = CATALOG.lenient(src), map = new Map();
  for (const m of [...c.models, ...c.mmproj, ...c.splits.flatMap((s) => s.parts)]) if (m.url.startsWith("https://huggingface.co/")) map.set(m.url, { bytes: m.size, sha256: m.sha256 });
  return map;
}

// A Windows checkout has CRLF line ends; the patterns below are written for LF, so every input is read with LF (a `\r` used to
// make the permissions, trigger, tag and package-line checks report problems that did not exist).
const lf = (s) => String(s).replace(/\r\n/g, "\n");

function checkCompare(input) {
  const workflows = {};
  for (const [name, text] of Object.entries(input.workflows)) workflows[name] = lf(text);
  const catalogSrc = lf(input.catalogSrc), modelsJson = lf(input.modelsJson), manifestText = lf(input.manifestText), ciYml = lf(input.ciYml);
  const problems = [];
  let ok = 0;
  const cat = catalogFiles(catalogSrc);
  let models;
  try { models = JSON.parse(modelsJson).models; } catch (_) { return { ok: 0, problems: ["tools/ci-compare-models.json does not parse"] }; }
  for (const [id, m] of Object.entries(models)) {
    for (const [label, f] of Object.entries(m.files || {})) {
      const at = `${id} ${label}`;
      if (!/^[0-9a-f]{64}$/.test(f.sha256 || "")) { problems.push(`${at}: no valid SHA-256`); continue; }
      if (!/^https:\/\/huggingface\.co\//.test(f.url || "")) { problems.push(`${at}: not a huggingface.co https URL`); continue; }
      if (!(f.bytes > 0)) { problems.push(`${at}: no size`); continue; }
      if (String(f.source).startsWith("catalog:")) {
        const c = cat.get(f.url);
        if (!c) problems.push(`${at}: ${f.url} is not in src/catalog/data.json`);
        else if (c.sha256 !== f.sha256) problems.push(`${at}: hash ${f.sha256} differs from the catalog ${c.sha256}`);
        else if (c.bytes !== f.bytes) problems.push(`${at}: size ${f.bytes} differs from the catalog ${c.bytes}`);
        else ok++;
      } else if (String(f.source).startsWith("hub:")) ok++;
      else problems.push(`${at}: unknown source ${f.source}`);
    }
  }
  if (!/^tag b13683$/m.test(manifestText)) problems.push("llama-cpp-ci-manifest.txt: tag b13683 not found");
  const n = (manifestText.match(/^[0-9a-f]{64} \d+ llama-b13683-bin-[\w.-]+\.tar\.gz$/gm) || []).length;
  if (n !== 3) problems.push(`llama-cpp-ci-manifest.txt: ${n} package lines, 3 expected`);
  const pin = (/actions\/checkout@([0-9a-f]{40})/.exec(ciYml) || [])[1];
  if (!pin) problems.push("ci.yml: no pinned checkout found to compare with");
  for (const [name, text] of Object.entries(workflows)) {
    const code = text.split("\n").filter((l) => !/^\s*#/.test(l)).join("\n");
    if (!/^on:\n {2}workflow_dispatch:/m.test(code) || /^\s+(push|pull_request|schedule|workflow_run):/m.test(code)) problems.push(`${name}: must be workflow_dispatch only`);
    if (!/^permissions:\n {2}contents: read\n/m.test(code)) problems.push(`${name}: permissions must be exactly contents: read`);
    if (/secrets\./.test(code) || /actions\/cache|upload-artifact|download-artifact/.test(code)) problems.push(`${name}: uses a secret, a cache or an artifact`);
    if (/llama-connect/.test(code)) problems.push(`${name}: names llama-connect outside a comment`);
    for (const m of code.matchAll(/uses:\s*(\S+)/g)) if (!/^actions\/checkout@[0-9a-f]{40}$/.test(m[1]) || m[1].split("@")[1] !== pin) problems.push(`${name}: action ${m[1]} is not the checkout pinned in ci.yml`);
    if (!/if: github\.event\.repository\.private == false/.test(code)) problems.push(`${name}: no public-repository condition`);
    if (!/^# RULES OF THE COMPARISON WORKFLOWS/m.test(text)) problems.push(`${name}: the rules comment is missing`);
    if (!/timeout-minutes/.test(code)) problems.push(`${name}: no timeout`);
    ok++;
  }
  return { ok, problems };
}

function load() {
  const dir = path.join(root, ".github", "workflows");
  const workflows = {};
  for (const f of fs.readdirSync(dir)) if (/^compare-llama-.*\.yml$/.test(f)) workflows[f] = fs.readFileSync(path.join(dir, f), "utf8");
  return { workflows, catalogSrc: rd("src/catalog/data.json"), modelsJson: rd("tools/ci-compare-models.json"), manifestText: rd("tools/llama-cpp-ci-manifest.txt"), ciYml: rd(".github/workflows/ci.yml") };
}
function run() {
  const r = checkCompare(load());
  console.log(`${r.ok} model files and compare-llama workflows checked`);
  for (const p of r.problems) console.log("PROBLEM " + p);
  return r.problems.length === 0;
}
function selfTest() {
  const assert = require("assert");
  // the plants below replace LF text, so the base is normalised here too
  const loaded = load();
  const base = { ...loaded, workflows: Object.fromEntries(Object.entries(loaded.workflows).map(([k, v]) => [k, lf(v)])), catalogSrc: lf(loaded.catalogSrc), modelsJson: lf(loaded.modelsJson), manifestText: lf(loaded.manifestText), ciYml: lf(loaded.ciYml) };
  assert.ok(Object.keys(base.workflows).length >= 1, "no compare-llama workflow found");
  assert.deepStrictEqual(checkCompare(base).problems, [], "the set must be clean");
  const crlf = (s) => s.replace(/\n/g, "\r\n");
  assert.deepStrictEqual(checkCompare({ ...base, workflows: Object.fromEntries(Object.entries(base.workflows).map(([k, v]) => [k, crlf(v)])), manifestText: crlf(base.manifestText) }).problems, [], "a CRLF checkout must be clean too");
  const first = Object.keys(base.workflows)[0];
  const plantWf = (f) => checkCompare({ ...base, workflows: { ...base.workflows, [first]: f(base.workflows[first]) } }).problems.length > 0;
  assert.ok(plantWf((t) => t.replace(/^  contents: read$/m, "  contents: write")), "write permission must be caught");
  assert.ok(plantWf((t) => t.replace("steps:\n", "steps:\n      - uses: actions/cache@v4\n")), "a cache must be caught");
  assert.ok(plantWf((t) => t.replace(/actions\/checkout@[0-9a-f]{40}/, "actions/checkout@" + "0".repeat(40))), "an unpinned checkout must be caught");
  assert.ok(plantWf((t) => t.replace("workflow_dispatch:", "push:\n  workflow_dispatch:")), "a push trigger must be caught");
  assert.ok(plantWf((t) => t + "\n        run: ./llama-connect --x\n"), "llama-connect in a run must be caught");
  assert.ok(plantWf((t) => t + "\n          X: ${{ secrets.TOKEN }}\n"), "a secret must be caught");
  assert.ok(plantWf((t) => t.replace("if: github.event.repository.private == false", "if: true")), "a missing public-only condition must be caught");
  const plantModels = (f) => checkCompare({ ...base, modelsJson: f(base.modelsJson) }).problems.length > 0;
  assert.ok(plantModels((t) => t.replace(/"sha256": "[0-9a-f]/, '"sha256": "z')), "a malformed hash must be caught");
  assert.ok(plantModels((t) => t.replace("74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db", "0".repeat(64))), "a catalog hash that differs must be caught");
  assert.ok(plantModels((t) => t.replace("491400032", "491400033")), "a catalog size that differs must be caught");
  assert.ok(checkCompare({ ...base, manifestText: base.manifestText.replace("tag b13683", "tag b1") }).problems.length > 0, "another llama.cpp tag must be caught");
  assert.ok(checkCompare({ ...base, manifestText: base.manifestText.replace(/^.*ubuntu-x64\.tar\.gz$/m, "") }).problems.length > 0, "a missing package line must be caught");
  console.log("check-ci-compare self-test: ok");
}

module.exports = { checkCompare, load };
if (require.main === module) { if (process.argv.includes("--self-test")) selfTest(); else process.exit(run() ? 0 : 1); }
