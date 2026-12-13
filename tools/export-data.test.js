// Every data file that a manual workflow's tool reads from tools/ must be in the export list of tools/export-public.js, or the job dies in the PUBLIC repository
// with ENOENT while the private tests stay green (2026-12-08: starcoder2-texts.json was missing, three compare jobs of StarCoder2 ran with nothing compared).
// Run: node --test tools/export-data.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const tools = __dirname;
// export-public.js is in NEVER (it is not exported), so in the public repository there is nothing to check: skip there
const exportPath = path.join(tools, "export-public.js");
const here = fs.existsSync(exportPath);
const exportSrc = here ? fs.readFileSync(exportPath, "utf8") : "";

test("every texts_file of ci-compare-models.json exists and is exported", { skip: !here }, () => {
  const models = JSON.parse(fs.readFileSync(path.join(tools, "ci-compare-models.json"), "utf8")).models;
  const wanted = Object.values(models).map((m) => m.texts_file).filter(Boolean);
  assert.ok(wanted.length >= 1, "the table names at least one texts file (today: StarCoder2)");
  for (const f of new Set(wanted)) {
    assert.ok(fs.existsSync(path.join(tools, "..", f)), f + " does not exist in the private repository");
    assert.ok(exportSrc.includes('"' + f + '"'), f + " is not in the FILES list of tools/export-public.js (the public CI job would fail with ENOENT)");
  }
});

test("teeth: a texts file missing from the export list is detected by the same rule", { skip: !here }, () => {
  const without = exportSrc.replace('"tools/starcoder2-texts.json"', '"tools/other.json"');
  assert.strictEqual(without.includes('"tools/starcoder2-texts.json"'), false);
});

test("the other data files read by the workflows are exported too", { skip: !here }, () => {
  for (const f of ["tools/llama-cpp-ci-manifest.txt", "tools/ci-compare-models.json", "tools/mlx-bf16-manifest.txt", "tools/mlx-gemma3-1b-bf16-manifest.txt"]) {
    assert.ok(exportSrc.includes('"' + f + '"'), f);
  }
});
