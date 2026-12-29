// The pure parts of tools/agent-trials.js (no program is started). Run: node --test tools/agent-trials.test.js
const test = require("node:test"), assert = require("node:assert"), path = require("path");
const A = require("./agent-trials.js"), C = require("./catalog-data.js");
const data = () => { const d = C.load(path.join(__dirname, "..")); d.tried = []; return d; };
const good = (d, o = {}, s = {}) => ({ file: d.models[0].file, size: d.models[0].size, status: "done", whole_set: true, summary: { set: 1, date: "2026-12-28", runs: 3, files: [5, 6], sums: [2, 6], sheet: [3, 3], missing: [1, 3], calls: [3, 3], mistake: "wrong_sum", ...s }, ...o });

test("the options", () => {
  const o = A.options(["--exe", "x", "--model", "a.gguf", "--model", "b.gguf", "--runs", "3", "--out", "r.json"]);
  assert.deepEqual([o.model, o.runs, o.task], [["a.gguf", "b.gguf"], 3, []]);
  for (const bad of [[], ["--exe", "x"], ["--exe", "x", "--model", "a", "--out", "r", "--runs", "0"], ["--exe", "x", "--model", "a", "--out", "r", "--fast", "1"], ["--exe"]]) assert.throws(() => A.options(bad), String(bad));
});

test("a file that is too large, or too little free memory, is refused", () => {
  const GB = 2 ** 30;
  assert.equal(A.refuse(2 * GB, 7.5 * GB, 5), "");
  assert.match(A.refuse(2 * GB, 6.5 * GB, 5), /free memory/);
  assert.match(A.refuse(5.1 * GB, 60 * GB, 5), /above 5 GB/);
});

test("a complete trial goes to the catalog, and a new one takes its place", () => {
  const d = data();
  assert.deepEqual(A.record(d, [good(d)]), [d.models[0].id + ": recorded"]);
  assert.deepEqual(d.tried[0], { model_id: d.models[0].id, set: 1, date: "2026-12-28", runs: 3, files: [5, 6], sums: [2, 6], sheet: [3, 3], missing: [1, 3], calls: [3, 3], mistake: "wrong_sum" });
  A.record(d, [good(d, {}, { runs: 5 })]);
  assert.deepEqual([d.tried.length, d.tried[0].runs], [1, 5]);
  assert.deepEqual(C.parse(C.format(d)), d);
});

test("what is not a complete trial of the catalog's own file is not recorded", () => {
  const none = { files: [0, 0], sums: [0, 0], sheet: [0, 0], missing: [0, 0], calls: [0, 0] };
  for (const [o, s, why] of [[{ file: "other.gguf" }, {}, /not a file/], [{ size: 1 }, {}, /another size/], [{ status: "stopped" }, {}, /not complete/], [{ whole_set: false }, {}, /not complete/], [{}, { runs: 2 }, /fewer than 3/], [{}, none, /no run was counted/]]) {
    const d = data();
    assert.match(A.record(d, [good(d, o, s)])[0], why);
    assert.equal(d.tried.length, 0);
  }
  const d = data();
  assert.throws(() => A.record(d, [good(d, {}, { mistake: "clumsy" })]), /unknown mistake/);
});
