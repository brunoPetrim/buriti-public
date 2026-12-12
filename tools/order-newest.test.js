"use strict";
// The lists of the Models page (GGUF, MLX, Safetensors) show the newest model first: tests of byNewest() taken from web/index.html.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const html = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");
function load(src) {
  const m = src.match(/function byNewest\(list\) \{[\s\S]*?\n\}/);
  assert.ok(m, "byNewest() was not found in web/index.html");
  return new Function(m[0] + "; return byNewest;")();
}
const E = (id, released) => ({ id, released });

test("the newest model comes first", () => {
  const out = load(html)([E("a", "2024-09"), E("b", "2025-04"), E("c", "2024-07"), E("d", "2026-03")]);
  assert.deepStrictEqual(out.map((e) => e.id), ["d", "b", "a", "c"]);
});

test("equal dates keep the order of the catalog", () => {
  const out = load(html)([E("x", "2025-04"), E("y", "2025-04"), E("z", "2025-04"), E("w", "2025-08")]);
  assert.deepStrictEqual(out.map((e) => e.id), ["w", "x", "y", "z"]);
});

test("a model without a date goes last, in its catalog order", () => {
  const out = load(html)([E("n1"), E("a", "2024-01"), E("n2", ""), E("b", "2025-01")]);
  assert.deepStrictEqual(out.map((e) => e.id), ["b", "a", "n1", "n2"]);
});

test("the input list is not changed", () => {
  const input = [E("a", "2024-09"), E("b", "2025-04")];
  load(html)(input);
  assert.deepStrictEqual(input.map((e) => e.id), ["a", "b"]);
});

test("the three lists of the page use it", () => {
  assert.ok(/for \(const e of byNewest\(CATALOG\)\)/.test(html), "the GGUF catalog is not sorted");
  assert.ok(/byNewest\(MLX\.entries\)/.test(html), "the MLX list is not sorted");
  assert.ok(/byNewest\(ST\.entries\)/.test(html), "the Safetensors list is not sorted");
});

test("the check has teeth: an oldest-first sort, an unstable tie and a mutating sort are caught", () => {
  const good = html.match(/function byNewest\(list\) \{[\s\S]*?\n\}/)[0];
  const bugs = {
    oldestFirst: good.replace("(b[0].released || \"\").localeCompare(a[0].released || \"\")", "(a[0].released || \"\").localeCompare(b[0].released || \"\")"),
    tieReversed: good.replace("|| a[1] - b[1]", "|| b[1] - a[1]"),
    mutates: good.replace("list.map((e, i) => [e, i])", "list.reverse().map((e, i) => [e, i])")
  };
  const sample = () => [E("x", "2025-04"), E("y", "2025-04"), E("a", "2024-09"), E("d", "2026-03")];
  for (const [name, src] of Object.entries(bugs)) {
    assert.notStrictEqual(src, good, name + " was not planted");
    const f = new Function(src + "; return byNewest;")();
    const input = sample();
    const out = f(input).map((e) => e.id).join(",");
    const ok = out === "d,x,y,a" && input.map((e) => e.id).join(",") === "x,y,a,d";
    assert.ok(!ok, "the planted bug " + name + " was not caught");
  }
});
