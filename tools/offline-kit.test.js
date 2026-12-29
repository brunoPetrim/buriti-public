// Tests of tools/offline-kit.js (node assert, no dependencies, no network). Run: node tools/offline-kit.test.js
// Optional: BURITI_KIT_JSON=<file saved from /api/offline-kit> also checks that the real dump of the app is accepted
// (the Rust test `dump_kit` writes one when BURITI_KIT_OUT is set).
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const assert = require("assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const kit = require("./offline-kit.js");

const sha = (b) => crypto.createHash("sha256").update(b).digest("hex");
const A = Buffer.from("model bytes A"), B = Buffer.from("model bytes B");
const sample = {
  files: [
    { kind: "model", id: "a", name: "Model A", file: "a.gguf", folder: "models", size: A.length, sha256: sha(A), url: "https://huggingface.co/x/a.gguf", license: "mit" },
    { kind: "mmproj", id: "b", name: "Model, \"B\"", file: "b.mmproj.gguf", folder: "models", size: B.length, sha256: sha(B).toUpperCase(), url: "https://huggingface.co/x/b.gguf", license: "" },
  ],
};

(async () => {
  // rows are validated and the hash is normalised to lower case
  const rows = kit.rowsFromKit(sample);
  assert.strictEqual(rows.length, 2);
  assert.strictEqual(rows[1].sha256, sha(B));
  for (const [what, mut] of [
    ["short hash", (f) => (f.sha256 = "abc")],
    ["no url", (f) => delete f.url],
    ["bad size", (f) => (f.size = -1)],
    ["no file", (f) => (f.file = "")],
  ]) {
    const bad = JSON.parse(JSON.stringify(sample));
    mut(bad.files[0]);
    assert.throws(() => kit.rowsFromKit(bad), Error, what);
  }
  assert.throws(() => kit.rowsFromKit({}), /files/);

  // outputs
  const t = kit.table(rows);
  assert.ok(t.includes(sha(A)) && t.includes("a.gguf") && t.includes("13 B"), t);
  assert.strictEqual(kit.sums(rows).split("\n")[0], `${sha(A)}  a.gguf`);
  const c = kit.csv(rows).split("\n");
  assert.strictEqual(c.length, 3);
  assert.ok(c[2].includes('"Model, ""B"""'), "csv quoting: " + c[2]);
  assert.strictEqual(kit.filter(rows, { kind: ["mmproj"] }).length, 1);
  assert.strictEqual(kit.filter(rows, { id: "a" }).length, 1);

  // verification of a folder: ok, missing, wrong content, wrong size
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-kit-"));
  try {
    fs.writeFileSync(path.join(dir, "a.gguf"), A);
    let r = await kit.verify(rows, dir);
    assert.deepStrictEqual(r.map((x) => x.status), ["OK", "MISSING"]);
    fs.mkdirSync(path.join(dir, "models"));
    fs.writeFileSync(path.join(dir, "models", "b.mmproj.gguf"), Buffer.from("model bytes X")); // same size, other content
    r = await kit.verify(rows, dir);
    assert.deepStrictEqual(r.map((x) => x.status), ["OK", "BAD"]);
    assert.ok(r[1].why.startsWith("sha256 "));
    fs.writeFileSync(path.join(dir, "models", "b.mmproj.gguf"), Buffer.from("short"));
    assert.ok((await kit.verify(rows, dir))[1].why.startsWith("size "));
    fs.writeFileSync(path.join(dir, "models", "b.mmproj.gguf"), B);
    assert.deepStrictEqual((await kit.verify(rows, dir)).map((x) => x.status), ["OK", "OK"]);
    // one flipped byte in a big-enough file is caught
    fs.writeFileSync(path.join(dir, "a.gguf"), Buffer.from("model bytes a"));
    assert.strictEqual((await kit.verify(rows, dir))[0].status, "BAD");
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }

  // the catalog of the source tree: the count of rows follows from the count of hashes (each hash is written once)
  const src = fs.readFileSync(path.join(__dirname, "..", "src", "catalog", "data.json"), "utf8");
  const parsed = kit.rowsFromCatalogSource(src);
  const hashes = (src.match(/"sha256": "[0-9a-f]{64}"/g) || []).length;
  const splitModels = (src.match(/"parts": \[/g) || []).length;
  assert.ok(splitModels >= 1, "the catalog has split models");
  assert.strictEqual(parsed.length, hashes - splitModels, "every hash but the first-shard duplicates of the split models is a row");
  assert.ok(parsed.every((x) => /^[0-9a-f]{64}$/.test(x.sha256) && x.url.startsWith("https://") && x.size > 0 && x.file));
  assert.strictEqual(new Set(parsed.map((x) => x.file)).size, parsed.length, "no file twice");
  assert.ok(parsed.some((x) => x.kind === "mmproj" && x.file.endsWith(".mmproj.gguf")));
  assert.ok(parsed.some((x) => x.kind === "model-part"));
  assert.throws(() => kit.rowsFromCatalogSource("nothing here"), /no catalog/);

  // a dump of the real app, when given
  if (process.env.BURITI_KIT_JSON) {
    const real = kit.rowsFromKit(JSON.parse(fs.readFileSync(process.env.BURITI_KIT_JSON, "utf8")));
    assert.ok(real.length >= parsed.length, "the app lists at least the GGUF files of the catalog");
    const files = new Set(real.map((x) => x.file));
    for (const p of parsed) assert.ok(files.has(p.file), "the app's list has " + p.file);
    for (const p of parsed) assert.strictEqual(real.find((x) => x.file === p.file).sha256, p.sha256, p.file);
  }
  console.log("offline-kit tests: ok");
})().catch((e) => { console.error(e); process.exit(1); });
