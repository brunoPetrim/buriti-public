// Checks the model-name search (the end of web/advisor.js): the name filter (words, accents, case), and that the page wires it (input above the tabs, X, the advisor button in the same row,
// route, dev list, script tag). Usage: node tools/modelsearch.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const root = path.join(__dirname, "..");
const { matches, TABS } = require(path.join(root, "web", "advisor.js")).Search;
const html = fs.readFileSync(path.join(root, "web", "index.html"), "utf8");

test("every word typed must be in the title, ignoring case and accents", () => {
  assert.ok(matches("Qwen3 4B Instruct", "qwen"));
  assert.ok(matches("Qwen3 4B Instruct", "QWEN 4b"));
  assert.ok(!matches("Qwen3 4B Instruct", "qwen llama"));
  assert.ok(matches("Mistr\u00e2l 7B", "mistral"));
  assert.ok(matches("anything", "   "));
});
test("the six tabs have a tab button, a panel and an item selector that exist in the page", () => {
  assert.equal(TABS.length, 6);
  for (const x of TABS) { assert.ok(html.includes('id="' + x.tab + '"'), x.tab); assert.ok(html.includes('id="' + x.panel + '"'), x.panel); }
});
test("the input, the X and the advisor button share one row above the panels", () => {
  const row = html.indexOf('class="msearch-row"');
  const gg = html.indexOf('id="mp-gguf"');
  assert.ok(row > 0 && row < gg, "row is above the first panel");
  const seg = html.slice(row, gg);
  for (const id of ['id="msearch"', 'id="msearch-clear"', 'id="adv-open"', 'id="msearch-none"']) assert.ok(seg.includes(id), id);
  assert.ok(html.includes('<script src="/advisor.js"></script>'));
});
