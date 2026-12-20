"use strict";
// Tests of the guided Brasilia example of the Customize screen (web/lora.js): the rows (in every language) and the button against a small fake page.
// Run: node --test tools/lora-example.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const SRC = fs.readFileSync(path.join(__dirname, "..", "web", "lora.js"), "utf8").split("\r\n").join("\n");
const m = { exports: {} };
new Function("module", "window", "document", SRC)(m, undefined, undefined);
const X = m.exports;
const tables = require("./lib-i18n-en").tables().I18N;

test("the example rows exist in every language, all different, with Brasilia in the answer", () => {
  const en = tables.en;
  for (const lang of Object.keys(tables)) {
    const missing = new Set();
    const t = (k) => { const v = tables[lang][k] != null ? tables[lang][k] : en[k]; if (v == null) missing.add(k); return v == null ? k : v; };
    const rows = X.exampleRows(t);
    assert.deepStrictEqual([...missing], [], lang);
    assert.ok(rows.length >= 24 && rows.length <= 48, lang + " rows " + rows.length);
    // the server drops identical conversations: a translation that repeats a question would silently shrink the set
    assert.strictEqual(new Set(rows.map((r) => r.prompt.trim())).size, rows.length, lang + " has repeated questions");
    assert.strictEqual(rows.filter((r) => r.completion === t("lora_ex_answer")).length, 24, lang);
    // contrast rows: enough wordings of the largest-city question, none of them answered with the Brasilia sentence
    assert.strictEqual(rows.filter((r) => r.completion === t("lora_ex_city_answer")).length, 6, lang);
    assert.notStrictEqual(t("lora_ex_city_answer"), t("lora_ex_answer"), lang);
    assert.ok(/930/.test(t("lora_ex_answer").replace(/[\u00a0\u202f]/g, " ")) || /[^\x00-\x7f]/.test(t("lora_ex_answer")), lang + " distance to Rio");
  }
  assert.ok(en.lora_ex_answer.includes("Brasília") && en.lora_ex_answer.includes("Center-West") && en.lora_ex_answer.includes("930 km") && en.lora_ex_answer.includes("870 km"));
  assert.ok(en.lora_ex_city_answer.includes("São Paulo") && !en.lora_ex_city_answer.includes("Brasília"));
});

test("the file the button sends is one JSON object per line with a prompt and a completion", () => {
  const lines = X.exampleJsonl((k) => tables.en[k]).trim().split("\n");
  assert.strictEqual(lines.length, 40);
  for (const l of lines) { const o = JSON.parse(l); assert.ok(o.prompt && o.completion); }
});

test("the example settings are inside the limits of the server", () => {
  const r = X.validateAdvanced(X.EX_ADV);
  assert.deepStrictEqual(r.errors, {});
  assert.ok(r.values.epochs >= 1 && r.values.epochs <= 20 && r.values.lr <= 0.01);
});

test("the guide is wired: a toggle button, the create button, the preview route, no section, no HTML strings", () => {
  assert.ok(SRC.includes('btn("cust-ex-toggle"') && SRC.includes('btn("cust-ex-create"'));
  assert.ok(SRC.includes('doPreview({ kind: "jsonl", name: S.file.name, text: exampleJsonl(t) })'));
  assert.ok(SRC.includes('"aria-expanded", S.guideOpen'));
  assert.ok(!SRC.includes('h("section"') && !SRC.includes("innerHTML"));
});
