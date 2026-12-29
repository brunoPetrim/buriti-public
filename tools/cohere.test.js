"use strict";
// Cohere Transcribe in Settings (web/cohere.js, ROADMAP item 149): what the card shows in each state and how it is wired into the page and the
// server. No browser was driven. Run: node --test tools/cohere.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { view, change } = require("../web/cohere.js");

const read = (p) => fs.readFileSync(path.join(__dirname, "..", p), "utf8").split("\r\n").join("\n");
const HTML = read("web/index.html"), JS = read("web/cohere.js");

test("the card: nothing here, downloading, stopped, installed", () => {
  assert.deepStrictEqual(view(null, null), { state: "co_none", download: false, going: false, percent: 0 });
  assert.deepStrictEqual(view({ installed: false }, null), { state: "co_none", download: true, going: false, percent: 0 });
  assert.deepStrictEqual(view({ installed: false }, { state: "running", done: 1, total: 3 }), { state: "co_none", download: false, going: true, percent: 33 });
  assert.deepStrictEqual(view({ installed: false }, { state: "running", done: 0, total: 0 }), { state: "co_none", download: false, going: true, percent: 0 });
  assert.deepStrictEqual(view({ installed: false }, { state: "error", done: 1, total: 3 }), { state: "co_none", download: true, going: false, percent: 0 });
  assert.deepStrictEqual(view({ installed: true }, { state: "done" }), { state: "co_have", download: false, going: false, percent: 0 });
});

test("the end and an error are said once", () => {
  assert.strictEqual(change("running", "done"), "done");
  assert.strictEqual(change("done", "done"), "");
  assert.strictEqual(change("", "done"), "", "a download that ended before the page was opened is not news");
  assert.strictEqual(change("running", "error"), "error");
  assert.strictEqual(change("error", "error"), "");
});

test("every element the script asks for is in the page, once, and the controls are real ones", () => {
  const ids = new Set([...JS.matchAll(/(?:el|getElementById)\("([a-z-]+)"\)/g)].map((m) => m[1]));
  assert.ok(ids.size >= 9, [...ids].join());
  for (const id of ids) assert.strictEqual(HTML.split('id="' + id + '"').length, 2, id);
  for (const id of ["codl", "cocancel"]) assert.match(HTML, new RegExp("<button [^>]*id=\"" + id + "\""));
  assert.match(HTML, /<label for="coclean">/);
  assert.ok(!JS.includes("innerHTML"));
  const box = HTML.slice(HTML.indexOf('id="cohere-detail"'));
  assert.ok(!box.slice(0, box.indexOf('id="whisper-detail"') > 0 ? box.indexOf('id="whisper-detail"') : 3000).includes("<section"));
});

test("the choice is saved, the script is served and the server knows the model", () => {
  assert.ok(HTML.includes('<option value="cohere" data-i18n="co_option">') && HTML.includes('<script src="/cohere.js"></script>'));
  assert.ok(HTML.includes('$("coclean").checked = !!s.cohere_clean') && HTML.includes('cohere_clean: $("coclean").checked'));
  assert.ok(HTML.includes('if (typeof Cohere === "object") Cohere.render(WH, DL);'));
  assert.ok(read("src/server.rs").includes('web!("cohere.js")') && read("src/webdev.rs").includes('"cohere.js"'));
  assert.ok(read("src/config.rs").includes("pub cohere_clean: bool"));
});
