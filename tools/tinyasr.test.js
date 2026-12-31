"use strict";
// TinyASR in Settings (web/tinyasr.js, a74): how the card is wired into the page and the server; the engine name and the languages are read from the
// server's own code. No browser was driven. Run: node --test tools/tinyasr.test.js
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { isTiny, ENGINE } = require("../web/tinyasr.js");

const read = (p) => fs.readFileSync(path.join(__dirname, "..", p), "utf8").split("\r\n").join("\n");
const HTML = read("web/index.html"), JS = read("web/tinyasr.js"), FRONT = read("src/whisper/tinyasr.rs"), MODEL = read("src/native/tinyasr/mod.rs");
const LANGS = JSON.parse(MODEL.match(/pub const LANGUAGES: \[&str; 4\] = (\[[^\]]+\]);/)[1]);

test("the engine of the server is a choice of the page, and no other choice is taken for it", () => {
  assert.strictEqual(FRONT.match(/pub const ENGINE: &str = "([a-z]+)";/)[1], ENGINE);
  assert.ok(HTML.includes('<option value="' + ENGINE + '" data-i18n="ta_option"></option>'));
  for (const other of ["auto", "whisper", "voxtral", "cohere", "qwen3-asr-0.6b", "tinyasr2", ""]) assert.ok(!isTiny(other), other);
  assert.ok(isTiny(ENGINE));
});

test("the languages of the page are those of the pack, with an empty choice first, and the choice is a setting", () => {
  assert.deepStrictEqual(LANGS, ["en", "es", "it", "pt"]);
  const select = HTML.slice(HTML.indexOf('<select id="talang"'), HTML.indexOf("</select>", HTML.indexOf('<select id="talang"')));
  assert.deepStrictEqual([...select.matchAll(/<option value="([a-z]*)"/g)].map((m) => m[1]), ["", ...LANGS]);
  // the choice is painted from the settings and saved with them
  assert.ok(HTML.includes('$("talang").value = s.tinyasr_language || "";') && HTML.includes('tinyasr_language: $("talang").value,'));
  assert.ok(read("src/config.rs").includes("pub tinyasr_language: String,"));
});

test("every element the script asks for is in the page, once, and the controls are real ones with a label", () => {
  const ids = new Set([...JS.matchAll(/\bel\("([a-z-]+)"\)/g)].map((m) => m[1]));
  assert.ok(ids.size >= 9, [...ids].join());
  for (const id of ids) assert.strictEqual(HTML.split('id="' + id + '"').length, 2, id);
  for (const id of ["tadl", "tacancel"]) assert.match(HTML, new RegExp("<button [^>]*id=\"" + id + "\""));
  assert.ok(!JS.includes("innerHTML"));
  const box = HTML.slice(HTML.indexOf('id="tasr-detail"'), HTML.indexOf('id="whisper-detail"'));
  assert.ok(box.length > 100 && !box.includes("<section") && !box.includes("onclick"));
  assert.ok(box.includes('<label for="talang" data-i18n="ta_lang_label"></label>') && box.includes('aria-describedby="talanghint"') && box.includes('id="talanghint"'));
  assert.ok(box.includes('role="group" data-i18n-aria="ta_option"') && box.includes('data-i18n="ta_hint"') && box.includes('data-i18n="ta_credit"'));
});

test("the script is served after the one it uses, and drawn with the rest", () => {
  const at = (s) => { const i = HTML.indexOf(s); assert.ok(i > 0, s); return i; };
  assert.ok(at('<script src="/cohere.js"></script>') < at('<script src="/tinyasr.js"></script>'));
  at('if (typeof TinyAsr === "object") TinyAsr.render(WH, DL);');
  const server = read("src/server.rs");
  assert.ok(server.includes('web!("tinyasr.js")') && server.includes('"tinyasr": crate::whisper::tinyasr::info(') && read("src/webdev.rs").includes('"tinyasr.js"'));
  assert.ok(server.includes("b.what == crate::whisper::tinyasr::ENGINE"));
});

test("the file of the pack is pinned to a revision and the same in the app and in the CI manifest", () => {
  const m = JSON.parse(read("tools/tinyasr-ci-manifest.json")).model;
  assert.ok(FRONT.includes('"' + m.url + '"') && FRONT.includes('"' + m.sha256 + '"') && FRONT.includes(String(m.size).replace(/\B(?=(\d{3})+$)/g, "_")));
  assert.match(m.url, /\/resolve\/[0-9a-f]{40}\//);
});
