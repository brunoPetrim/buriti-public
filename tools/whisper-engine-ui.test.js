"use strict";
// Structure test of the Whisper engine choice in Settings (ROADMAP item 34): the select, its three values, the form read, the state text that
// follows the choice. The behaviour in a real browser was NOT driven. Run: node --test tools/whisper-engine-ui.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const HTML = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").split("\r\n").join("\n");

function between(src, a, b) { const i = src.indexOf(a), j = src.indexOf(b, i + a.length); assert.ok(i >= 0 && j > i, "markers " + a.slice(0, 30)); return src.slice(i, j); }

test("the select has the three values, a label and a hint, inside the Whisper card", () => {
  const card = between(HTML, '<div id="whisper-detail"', '<p class="hint" id="mem">');
  assert.ok(card.includes('<label for="whengine" data-i18n="wh_engine_label"></label>'));
  const sel = between(card, '<select id="whengine"', "</select>");
  assert.deepStrictEqual([...sel.matchAll(/<option value="([a-z]+)"/g)].map((m) => m[1]), ["auto", "native", "server"]);
  assert.ok(sel.includes('aria-describedby="whenginehint"') && card.includes('id="whenginehint" data-i18n="wh_engine_hint"'));
  for (const k of ["wh_engine_auto", "wh_engine_native", "wh_engine_server"]) assert.ok(sel.includes('data-i18n="' + k + '"'), k);
});

test("the setting is loaded into the select and read back with the form", () => {
  assert.ok(HTML.includes('$("whengine").value = s.whisper_engine || "auto"'));
  assert.ok(HTML.includes('whisper_engine: $("whengine").value || "auto"'));
  assert.ok(HTML.includes('$("whengine").addEventListener("change", renderWhisper)'));
});

test("only the server mode shows the package state and its install button; the Visual C++ hint is hidden for the built-in engine", () => {
  const r = between(HTML, "function renderWhisper()", "$(\"txeng\").addEventListener");
  assert.ok(r.includes('const srv = ($("whengine").value || "auto") === "server"'));
  assert.ok(r.includes('!srv ? t("wh_native_state")'));
  assert.ok(r.includes('$("whinstall").hidden = !srv || !WH.server_supported || WH.installed'));
  assert.ok(r.includes('$("whvc").hidden = ($("whengine").value || "auto") === "native"'));
  assert.ok(HTML.includes('<p class="hint" id="whvc" data-i18n="wh_vcredist"></p>'));
  // the model download is offered in every mode (only the server mode on a system with no package hides it)
  assert.ok(r.includes('$("whdl").hidden = srv && !WH.server_supported'));
});

test("the new interface keys are all written in NEW-I18N-KEYS.json form: every data-i18n of the select exists in the English table or is announced", () => {
  const used = [...between(HTML, '<label for="whengine"', '<p class="hint" id="whstate">').matchAll(/data-i18n="([a-z_]+)"/g)].map((m) => m[1]);
  assert.ok(used.length >= 5);
  // until the lead adds the English texts (round.js i18n-add-en) a key may be missing from web/i18n*.js: the app falls back to English only
  // when the key exists, so the test only checks the names are the ones announced in the round's key list
  assert.deepStrictEqual(used.sort(), ["wh_engine_auto", "wh_engine_hint", "wh_engine_label", "wh_engine_native", "wh_engine_server"]);
});
