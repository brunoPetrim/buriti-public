// Test of web/memory.js (A55 DS-1 and DS-6): the pure part of the "Memory of this conversation" panel and the expert view, and the wiring in
// web/index.html (the box, the script, the Help links). No browser, no server. The same checks run against MUTATED copies of the source (a planted bug
// each); every mutant must make a check fail.
// Run: node --test tools/memory-panel.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(ROOT, "web", "memory.js"), "utf8"));
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));

function load(src) {
  const m = { exports: {} };
  vm.runInNewContext(src, { module: m, console }, { filename: "memory.js" });
  return m.exports;
}

const MLA = { available: true, model: "m.gguf", engine: "native", ctx: 4096, kv: "f16", moe: true, rows: [{ kind: "latent", bytes: 2_359_296 }], total: 2_359_296, plain: 18_874_368 };

function checks(P) {
  const out = [];
  const ok = (name, cond) => { if (!cond) out.push(name); };
  ok("fmtBytes small", P.fmtBytes(512) === "512 B");
  ok("fmtBytes KB", P.fmtBytes(1500) === "1.50 KB");
  ok("fmtBytes MB", P.fmtBytes(2_359_296) === "2.36 MB");
  ok("fmtBytes GB", P.fmtBytes(12_345_678_901) === "12.3 GB");
  ok("fmtBytes bad", P.fmtBytes(-1) === "?" && P.fmtBytes(undefined) === "?");
  ok("ratio", Math.abs(P.ratio(MLA) - 8) < 1e-9);
  ok("ratio none", P.ratio({ total: 5 }) === null && P.ratio({ plain: 5, total: 0 }) === null);
  ok("compare smaller", P.compareText(MLA) === "That is 8.0 times smaller.");
  ok("compare same", P.compareText({ total: 100, plain: 101 }) === "About the same size.");
  ok("compare larger", /^That is 2\.0 times larger/.test(P.compareText({ total: 200, plain: 100 })));
  ok("compare big", P.compareText({ total: 10, plain: 1234 }) === "That is 123 times smaller.");
  const s = P.summaryText(MLA);
  ok("summary has ctx and both numbers", s.includes("4096 tokens") && s.includes("2.36 MB") && s.includes("18.9 MB") && s.endsWith("8.0 times smaller."));
  ok("summary without plain", !P.summaryText({ ctx: 10, total: 1000 }).includes("plain"));
  const rows = P.rowsModel({ total: 300, rows: [{ kind: "full", bytes: 200 }, { kind: "state", bytes: 100 }, { kind: "latent", bytes: 0 }] });
  ok("rows pct", rows[0].pct === 67 && rows[1].pct === 33 && rows[1].label === "Recurrent state" && rows[2].label === "Compressed cache (MLA)");
  ok("offer none", P.offerText(MLA) === "" && P.offerText({ total: 5, q8: null }) === "" && P.offerText(null) === "");
  const roomy = P.offerText({ total: 2e9, q8: { bytes: 1_062_500_000, short: false } }), short = P.offerText({ total: 2e9, q8: { bytes: 1_062_500_000, short: true } });
  ok("offer without a shortage", roomy.includes("1.06 GB") && !/short of memory/.test(roomy) && /approximate/.test(roomy));
  ok("offer with a shortage", short.includes("1.06 GB instead of 2.00 GB") && /short of memory/.test(short) && /approximate/.test(short));
  const e = P.expertStats({ layer: 3, tokens: 10, counts: [5, 1, 10, 4] });
  ok("expert stats", e.busiest === 2 && e.picks === 20 && e.share === 50 && e.even === 25 && e.unused === 0 && e.n === 4);
  ok("expert unused", P.expertStats({ layer: 0, tokens: 3, counts: [0, 3, 0] }).unused === 2);
  ok("expert text", P.expertText(e) === "Layer 3: 10 words, the busiest expert (2) got 50% of the picks (an even split is 25%); 0 of 4 experts were never picked.");
  const z = P.expertStats({ layer: 0, tokens: 0, counts: [0, 0] });
  ok("expert empty", z.share === 0 && z.unused === 2 && z.busiest === 0);
  ok("expert no counts", P.expertStats({ layer: 1, tokens: 0, counts: [] }).n === 0);
  return out;
}

test("the pure part gives the numbers the panel shows", () => {
  const bad = checks(load(SRC));
  assert.deepStrictEqual(bad, [], "failed: " + bad.join(", "));
});

test("every planted bug in the source is caught", () => {
  const mutants = [
    ["the shortage is told to everyone", (s) => s.replace('d.q8.short ? "mem_q8_short"', 'd.q8 ? "mem_q8_short"')],
    ["the 8-bit size is the current one", (s) => s.replace("q8: fmtBytes(d.q8.bytes)", "q8: fmtBytes(d.total)")],
    ["a megabyte of 1024 * 1024", (s) => s.replace('["MB", 1e6]', '["MB", 1048576]')],
    ["the ratio upside down", (s) => s.replace("d.plain / d.total", "d.total / d.plain")],
    ["smaller and larger swapped", (s) => s.replace("if (x >= 1.05) return fill(tx(\"mem_smaller\")", "if (x >= 1.05) return fill(tx(\"mem_larger\")")],
    ["the share over the tokens, not the picks", (s) => s.replace("share: picks ? (100 * max) / picks : 0", "share: layer.tokens ? (100 * max) / layer.tokens : 0")],
    ["unused counts the busiest", (s) => s.replace("c.filter((x) => x === 0).length", "c.filter((x) => x <= 1).length")],
    ["busiest is the least used", (s) => s.replace("Math.max(...c)", "Math.min(...c)")],
    ["percent of the rows rounded down", (s) => s.replace("Math.round((100 * r.bytes) / total)", "Math.floor((100 * r.bytes) / total)")],
  ];
  for (const [name, f] of mutants) {
    const m = f(SRC);
    assert.notStrictEqual(m, SRC, "the mutant '" + name + "' did not change the source (the pattern moved)");
    assert.ok(checks(load(m)).length > 0, "the planted bug '" + name + "' was not caught");
  }
});

test("the page has the box, the script and the Help links, and no HTML strings are built", () => {
  assert.ok(/<details id="mem-box">\s*<summary data-i18n="mem_title"><\/summary>\s*<div id="mem-body"><\/div>/.test(INDEX), "the memory box");
  assert.ok(INDEX.includes('<script src="/memory.js"></script>'), "the script tag");
  assert.ok(INDEX.indexOf('<script src="/memory.js"></script>') > INDEX.indexOf("function h(tag"), "memory.js loads after h() exists");
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(SRC.replace(/\/\/.*$/gm, "")), "no HTML strings");
  // Help: every paragraph of the section is followed by a button that goes to a screen that exists
  const help = INDEX.slice(INDEX.indexOf('data-i18n="dsh_title"'), INDEX.indexOf('data-i18n="help_gl_title"'));
  const keys = [...help.matchAll(/data-i18n="(dsh_[a-z_]+)"/g)].map((m) => m[1]);
  for (const k of ["dsh_cache", "dsh_mla", "dsh_moe", "dsh_mtp", "dsh_low", "dsh_dist", "dsh_rl"]) assert.ok(keys.includes(k), k + " missing from the Help section");
  const gotos = [...help.matchAll(/<button type="button" class="linkbtn" data-goto="(\w+)"/g)].map((m) => m[1]);
  assert.strictEqual(gotos.length, 8, "one link per paragraph, and a second one for low precision (a72)");
  for (const g of gotos) assert.ok(new RegExp('<section id="s-' + g + '"').test(INDEX), "the screen s-" + g + " exists");
  for (const id of [...help.matchAll(/data-(?:open|focus)="([\w-]+)"/g)].map((m) => m[1])) assert.ok(INDEX.includes('id="' + id + '"'), "the target #" + id + " exists");
  assert.ok(!/<section/.test(help), "no <section> inside the Help screen");
  // the glossary entries are in a group
  assert.ok(INDEX.includes('data-i18n="help_gl_kvcache"') && INDEX.includes('data-i18n="help_gl_mla"'));
});
