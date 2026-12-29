#!/usr/bin/env node
// Tests of tools/lib-test-temp.js. Run: node --test tools/lib-test-temp.test.js
"use strict";
const T = require("./lib-test-temp.js");
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), os = require("os"), path = require("path"), cp = require("child_process");
test("a test process writes in its own folder and leaves nothing behind", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "base-"));
  const code = `require(${JSON.stringify(path.join(__dirname, "lib-test-temp.js"))});const fs=require("fs"),os=require("os"),p=require("path");fs.writeFileSync(p.join(fs.mkdtempSync(p.join(os.tmpdir(),"x-")),"f"),"1");console.log(os.tmpdir());process.exitCode=3`;
  const r = cp.spawnSync(process.execPath, ["-e", code], { encoding: "utf8", env: Object.assign({}, process.env, { BURITI_TEST_TMP: base }) });
  assert.strictEqual(r.status, 3, r.stderr);
  assert.strictEqual(path.dirname(r.stdout.trim()), base);
  assert.deepStrictEqual(fs.readdirSync(base), []);
});
test("the sweep removes only old folders of ours", () => {
  const base = fs.mkdtempSync(path.join(os.tmpdir(), "base-"));
  for (const n of [T.PREFIX + "old", T.PREFIX + "new", "other-old"]) fs.mkdirSync(path.join(base, n));
  const old = new Date(Date.now() - 2 * 86400000);
  for (const n of [T.PREFIX + "old", "other-old"]) fs.utimesSync(path.join(base, n), old, old);
  assert.strictEqual(T.sweep(base, Date.now()), 1);
  assert.deepStrictEqual(fs.readdirSync(base).sort(), [T.PREFIX + "new", "other-old"].sort());
});
test("every test file that uses the temporary folder loads the helper first", () => {
  const bad = [];
  for (const f of fs.readdirSync(__dirname).filter((x) => x.endsWith(".test.js"))) {
    const s = fs.readFileSync(path.join(__dirname, f), "utf8"); const use = s.search(/tmpdir\(\)/); if (use < 0) continue;
    const at = s.search(/^(?:const T = )?require\("\.\/lib-test-temp\.js"\);/m); if (at < 0 || at > use) bad.push(f);
  }
  assert.deepStrictEqual(bad, []);
});
