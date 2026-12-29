"use strict";
// Qwen3-ASR in Settings (web/qwenasr.js, a71): which size the card shows and how it is wired into the page and the server; the ids are read from the
// server's own table. No browser was driven. Run: node --test tools/qwenasr.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { chosen, isQwen } = require("../web/qwenasr.js");

const read = (p) => fs.readFileSync(path.join(__dirname, "..", p), "utf8").split("\r\n").join("\n");
const HTML = read("web/index.html"), JS = read("web/qwenasr.js"), RUST = read("src/whisper/qwen_asr.rs");
const IDS = [...RUST.matchAll(/^ {8}id: "([^"]+)"/gm)].map((m) => m[1]);

test("both sizes of the server are choices of the page", () => {
  assert.strictEqual(IDS.length, 2);
  for (const id of IDS) assert.ok(isQwen(id) && HTML.includes('<option value="' + id + '" data-i18n="qa_option_'), id);
  for (const other of ["auto", "whisper", "voxtral", "cohere"]) assert.ok(!isQwen(other), other);
});

test("the card is about the size the setting names", () => {
  const list = IDS.map((id) => ({ id }));
  assert.strictEqual(chosen(list, IDS[1]), list[1]);
  assert.strictEqual(chosen(list, "cohere"), null);
  assert.strictEqual(chosen(null, IDS[0]), null);
});

test("every element the script asks for is in the page, once, and the controls are real ones", () => {
  const ids = new Set([...JS.matchAll(/\bel\("([a-z-]+)"\)/g)].map((m) => m[1]));
  assert.ok(ids.size >= 9, [...ids].join());
  for (const id of ids) assert.strictEqual(HTML.split('id="' + id + '"').length, 2, id);
  for (const id of ["qadl", "qacancel"]) assert.match(HTML, new RegExp("<button [^>]*id=\"" + id + "\""));
  assert.ok(!JS.includes("innerHTML"));
  const box = HTML.slice(HTML.indexOf('id="qasr-detail"'), HTML.indexOf('id="whisper-detail"'));
  assert.ok(box.length > 100 && !box.includes("<section"));
});

test("the script is served after the one it uses, and drawn with the rest", () => {
  const at = (s) => { const i = HTML.indexOf(s); assert.ok(i > 0, s); return i; };
  assert.ok(at('<script src="/cohere.js"></script>') < at('<script src="/qwenasr.js"></script>'));
  at('if (typeof QwenAsr === "object") QwenAsr.render(WH, DL);');
  const server = read("src/server.rs");
  assert.ok(server.includes('web!("qwenasr.js")') && server.includes('"qwen_asr": crate::whisper::qwen_asr::info(') && read("src/webdev.rs").includes('"qwenasr.js"'));
});
