// Tests of the pure parts of tools/ci-health.js: what it refuses. Nothing is started. Run: node --test tools/ci-health.test.js
const test = require("node:test");
const assert = require("node:assert");
const C = require("./ci-health.js");

const KEYS = { info: C.keysOf("info.rs"), reading: C.keysOf("reading.rs") };
const good = () => ({
  info: KEYS.info.map((k) => (/_mb|_gb|hours|cores|threads/.test(k) ? { k, v: 1000 } : { k, v: "x" })),
  reading: KEYS.reading.map((k) => (k === "heat" || k === "mem_pressure" ? { k, v: "normal" } : k === "on_battery" ? { k, v: false } : { k, v: 90 })),
  findings: [], log: { shutdowns: { v: 0 }, disk: { na: "needs_admin" } },
});
const change = (part, k, row) => { const j = good(); const i = j[part].findIndex((r) => r.k === k); assert.ok(i >= 0, k); if (row) j[part][i] = { k, ...row }; else j[part].splice(i, 1); return j; };

test("a complete reading passes on the three systems, and a value a system cannot give may be missing with its reason", () => {
  assert.ok(KEYS.info.length >= 14 && KEYS.reading.length >= 20);
  for (const p of ["win32", "linux", "darwin"]) assert.deepEqual(C.judge(good(), p), [], p);
  assert.deepEqual(C.judge(change("reading", "temp_c", { na: "needs_admin" }), "win32"), []);
  assert.deepEqual(C.judge(change("reading", "cpu_mhz", { na: "not_reported" }), "linux"), []);
});

test("a missing line, an impossible value, an unknown reason, a failed reading and a reader that went silent are refused", () => {
  for (const [j, p, what] of [
    [change("reading", "disk_queue"), "linux", "missing"],
    [change("reading", "cpu_load_pct", { v: 140 }), "linux", "impossible"],
    [change("reading", "temp_c", { v: 9000 }), "linux", "impossible"],
    [change("reading", "mem_free_mb", { v: -1 }), "linux", "impossible"],
    [change("reading", "disk_busy_pct", { v: null }), "linux", "impossible"],
    [change("reading", "gpu_temp_c", { na: "whatever" }), "linux", "unknown reason"],
    [change("reading", "disk_queue", { na: "read_failed" }), "linux", "failed"],
    [change("reading", "cpu_mhz", { na: "not_reported" }), "win32", "should give"],
    [change("reading", "heat", { na: "not_reported" }), "darwin", "should give"],
    [change("info", "cpu", { na: "not_reported" }), "linux", "should give"],
  ]) {
    const bad = C.judge(j, p);
    assert.equal(bad.length, 1, JSON.stringify(bad));
    assert.ok(bad[0].includes(what), bad[0]);
  }
  assert.ok(C.judge(null, "linux").length && C.judge({}, "linux").length > 10);
});

test("the kill check wants the stage, the engine, a reading and the right kind of stop", () => {
  const i = { kind: "killed", work: [{ stage: "prompt", engine: "own" }], readings: 2, read: { mem_free_mb: 900 } };
  assert.deepEqual(C.judgeKill({ incident: i }), []);
  for (const wrong of [null, { incident: null }, { incident: { ...i, kind: "restarted" } }, { incident: { ...i, work: [{ stage: "load", engine: "own" }] } }, { incident: { ...i, readings: 0 } }, { incident: { ...i, read: {} } }]) assert.equal(C.judgeKill(wrong).length, 1, JSON.stringify(wrong));
  assert.deepEqual(C.leaks("a Zebra here", ["zebra", "", null, "lion"]), ["zebra"]);
});
