// Pure part of web/photos.js. Run: node --test tools/photos.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const src = fs.readFileSync(path.join(__dirname, "..", "web", "photos.js"), "utf8");
const a = src.indexOf("// ---- pure part"), b = src.indexOf("// ---- end of pure part");
const { phoState, phoScore } = new Function(src.slice(a, b) + "\nreturn { phoState, phoScore };")();

test("state of the photo card", () => {
  const s = (installed, running, album) => ({ model: { installed }, job: { running }, album });
  assert.strictEqual(phoState(null), "loading");
  assert.strictEqual(phoState(s(false, false, null)), "nomodel");
  assert.strictEqual(phoState(s(false, false, null), { state: "running" }), "downloading");
  assert.strictEqual(phoState(s(true, true, null)), "indexing");
  assert.strictEqual(phoState(s(true, false, null)), "noalbum");
  assert.strictEqual(phoState(s(true, false, {})), "ready");
  assert.strictEqual(phoScore(0.25), "0.250");
});
