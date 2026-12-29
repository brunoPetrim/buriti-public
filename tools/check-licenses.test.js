// node --test tools/check-licenses.test.js   (no cargo needed: fake metadata)
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const L = require("./check-licenses.js");

const status = (pkgs, edges) => L.checkMetadata(L.fakeMeta(pkgs, edges), null).status;

test("the built-in self-test passes", () => { L.selfTest(); });

test("permissive expressions pass", () => {
  for (const e of ["MIT", "Apache-2.0", "MIT OR Apache-2.0", "MIT/Apache-2.0", "BSD-3-Clause", "ISC", "Zlib", "Unicode-3.0", "CC0-1.0", "0BSD", "CDLA-Permissive-2.0",
    "Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT", "(MIT OR Apache-2.0) AND Unicode-3.0", "MIT OR Apache-2.0 OR LGPL-2.1-or-later", "Unlicense OR MIT"]) {
    assert.strictEqual(status([["x", e]]), "ok", e);
  }
});

test("copyleft, restricted and unknown licenses fail (planted bugs)", () => {
  for (const e of ["GPL-3.0-only", "GPL-2.0-or-later", "AGPL-3.0-only", "LGPL-2.1-only", "LGPL-3.0-or-later", "SSPL-1.0", "MPL-2.0", "MIT AND GPL-3.0-only", "Unknown-1.0", "MIT OR", "(MIT", "", null]) {
    assert.strictEqual(status([["x", e]]), "FAILED", String(e));
  }
});

test("a violation names the package, the license and the reason", () => {
  const r = L.checkMetadata(L.fakeMeta([["good", "MIT"], ["bad", "GPL-3.0-only"]]), null);
  assert.deepStrictEqual(r.violations.map((v) => v.name), ["bad"]);
  assert.match(r.violations[0].reason, /copyleft/);
  assert.strictEqual(r.failed, 1);
});

test("a copyleft alternative next to a permissive one is listed, not failed", () => {
  const r = L.checkMetadata(L.fakeMeta([["r-efi", "MIT OR Apache-2.0 OR LGPL-2.1-or-later"]]), null);
  assert.strictEqual(r.status, "ok");
  assert.strictEqual(r.copyleft_alternative_offered.length, 1);
});

test("a dev-only dependency is reported outside the build graph and does not fail the check", () => {
  const r = L.checkMetadata(L.fakeMeta([["a", "MIT"], ["d", "GPL-3.0-only"]], { dev: ["d"] }), null);
  assert.strictEqual(r.status, "ok");
  assert.strictEqual(r.failed_outside_build_graph, 1);
});

test("the notices check lists the packages the file does not name", () => {
  const r = L.checkMetadata(L.fakeMeta([["named-crate", "MIT"], ["other", "Zlib"]]), "named-crate is under the MIT License");
  assert.deepStrictEqual(r.notices.not_mentioned_by_name, ["other"]);
  assert.ok(r.notices.families_without_text.includes("Zlib"));
});

test("the report section round-trips through licenses.json and renders", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "lic-"));
  assert.strictEqual(L.section(dir).licenses.status, "not run");
  fs.writeFileSync(path.join(dir, "licenses.json"), JSON.stringify(L.checkMetadata(L.fakeMeta([["a", "MIT"], ["b", "GPL-3.0-only"]]), "a")));
  const s = L.section(dir);
  assert.strictEqual(s.licenses.status, "FAILED");
  const lines = [];
  L.render(lines, s);
  assert.ok(lines.join("\n").includes("VIOLATION b 1.0.0"));
});

test("SPDX parser precedence: AND binds tighter than OR", () => {
  assert.deepStrictEqual(L.parseSpdx("MIT OR Apache-2.0 AND ISC"), { or: [{ id: "MIT" }, { and: [{ id: "Apache-2.0" }, { id: "ISC" }] }] });
});
