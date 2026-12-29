// The report records the options of a manual start (tools/ci-report.js dispatchInputs). Run: node --test tools/ci-inputs.test.js
"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const R = require("./ci-report.js");

function eventFile(obj, raw) {
  const f = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "ci-inputs-")), "event.json");
  fs.writeFileSync(f, raw != null ? raw : JSON.stringify(obj));
  return f;
}
const env = (f, ev) => ({ GITHUB_EVENT_PATH: f, GITHUB_EVENT_NAME: ev || "workflow_dispatch" });

test("the options of a manual start are recorded as plain text", () => {
  const f = eventFile({ inputs: { force_generic: "true", rope_f64: "false", models: "sea-lion-v4-4b", count: 3, on: true } });
  assert.deepEqual(R.dispatchInputs(env(f)), { force_generic: "true", rope_f64: "false", models: "sea-lion-v4-4b", count: "3", on: "true" });
});

test("a push has no inputs, an unreadable or huge event file gives null, nothing throws", () => {
  const f = eventFile({ inputs: { a: "b" } });
  assert.equal(R.dispatchInputs(env(f, "push")), null, "only a manual start has inputs");
  assert.equal(R.dispatchInputs({}), null);
  assert.equal(R.dispatchInputs(null), null);
  assert.equal(R.dispatchInputs(env(path.join(os.tmpdir(), "no-such-file-" + process.pid + ".json"))), null);
  assert.equal(R.dispatchInputs(env(eventFile(null, "{not json"))), null);
  assert.equal(R.dispatchInputs(env(eventFile({ inputs: { a: "b" }, pad: "x".repeat((1 << 20) + 10) }))), null, "a valid event file above 1 MiB is not read");
  assert.deepEqual(R.dispatchInputs(env(eventFile({ no_inputs: 1 }))), {}, "a manual start with no input is an empty object, not null");
});

test("a secret-looking key is hidden, odd keys and long or multi-line values are cleaned, the count is capped", () => {
  const big = {};
  for (let i = 0; i < 100; i++) big["k" + i] = "v";
  const r = R.dispatchInputs(env(eventFile({ inputs: Object.assign({ hf_token: "hf_SECRETVALUE", API_KEY: "x", "bad key!": "1", note: "a\nb`c", long: "x".repeat(500) }, big) })));
  assert.equal(r.hf_token, "(hidden)");
  assert.equal(r.API_KEY, "(hidden)");
  assert.ok(!("bad key!" in r));
  assert.equal(r.note, "a b c");
  assert.equal(r.long.length, 200);
  assert.ok(Object.keys(r).length <= 60);
  assert.ok(!JSON.stringify(r).includes("SECRETVALUE"));
});

test("the report and its text summary carry the inputs", () => {
  const src = fs.readFileSync(path.join(__dirname, "ci-report.js"), "utf8");
  assert.ok(/inputs: dispatchInputs\(e\)/.test(src), "the run section has the inputs");
  assert.ok(src.includes("Inputs of the run:"), "the human summary says them");
  assert.ok(typeof R.dispatchInputs === "function");
});
