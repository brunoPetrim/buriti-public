// What a model tends to get wrong, on its card (web/tried.js). Run: node --test tools/tried.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").replace(/\r\n/g, "\n");
const { TRIED_KINDS, TRIED_MISTAKES, triedView } = require("../web/tried.js");
const row = (o) => ({ set: 1, date: "2026-12-28", runs: 3, files: [6, 6], sums: [6, 6], sheet: [3, 3], missing: [3, 3], calls: [3, 3], mistake: "", ...o });
const strings = (src, name) => [...src.match(new RegExp(name + ": \\[&str; \\d+\\] = \\[([^\\]]+)\\]"))[1].matchAll(/"(\w+)"/g)].map((m) => m[1]);

test("the kinds and the mistakes are the ones of the program", () => {
  const src = read("src", "agent", "trial.rs");
  assert.deepEqual(TRIED_KINDS, strings(src, "KINDS"));
  assert.deepEqual(TRIED_MISTAKES, strings(src, "MISTAKES"));
});

test("a model never tried says so, and is never called good", () => {
  for (const x of [null, undefined, {}, row({ files: [0, 0], sums: [0, 0], sheet: [0, 0], missing: [0, 0], calls: [0, 0] })]) assert.equal(triedView(x).line, "tried_none");
});

test("good, some and often wrong", () => {
  assert.deepEqual([triedView(row()).line, triedView(row()).right, triedView(row()).total], ["tried_good", 21, 21]);
  assert.equal(triedView(row({ files: [5, 6] })).line, "tried_good");
  assert.equal(triedView(row({ calls: [0, 3] })).line, "tried_some", "one kind that never works is not good");
  assert.equal(triedView(row({ files: [1, 6], sums: [0, 6], sheet: [1, 3], mistake: "wrong_sum" })).line, "tried_bad");
  assert.equal(triedView(row({ mistake: "wrong_sum" })).mistake, "tried_m_wrong_sum");
  assert.equal(triedView(row({ mistake: "constructor" })).mistake, "");
  assert.deepEqual(triedView(row({ sheet: [0, 0] })).kinds.map((k) => k.key), ["tried_k_files", "tried_k_sums", "tried_k_missing", "tried_k_calls"], "what was not counted is not shown");
});

test("the card: words, a mistake, the details with date and version; nothing for a model that does not chat", () => {
  const h = (tag, attrs, ...kids) => ({ tag, text: kids.flat().map((k) => (k && k.text) || k || "").join("") });
  const ctx = { h, t: (k) => `[${k}]`, fmt: (s, v) => s + JSON.stringify(v), NOT_CHAT: ["base"] };
  vm.runInNewContext(read("web", "tried.js") + "\nthis.box = triedBox;", ctx);
  assert.equal(ctx.box({ id: "x", tried: null }).text, "[tried_none]");
  const s = ctx.box({ id: "x", tried: row({ files: [2, 6], mistake: "other_name" }) }).text;
  for (const k of ["[tried_some]", "[tried_m_other_name]", "[tried_more]", "[tried_k_files]", "[tried_when]", "2026-12-28", '"set":1']) assert.ok(s.includes(k), k + " in " + s);
  for (const e of [{ id: "x", embedding: true }, { id: "x", translation: true }, { id: "base" }]) assert.equal(ctx.box(e), null);
});

test("the page shows it and the program serves it", () => {
  const page = read("web", "index.html");
  assert.ok(page.includes("renderCatalogInfo(e), triedBox(e)") && page.includes('<script src="/tried.js"></script>'));
  assert.ok(read("src", "server.rs").includes('"/tried.js"') && read("src", "webdev.rs").includes('"tried.js"'));
  assert.ok(read("src", "server.rs").includes('"tried": catalog::tried_for(e.id)'));
});
