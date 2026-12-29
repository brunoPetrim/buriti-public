// "Who spoke" page (web/diar.js): the pure helpers, the texts and the wiring. Run: node --test tools/diar.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const D = require("../web/diar.js");
const read = (...p) => fs.readFileSync(path.join(root, ...p), "utf8").replace(/\r\n/g, "\n");
const SRC = read("web", "diar.js");
const HTML = read("web", "index.html");
const word = (id) => "Speaker " + id;

const BODY = { segments: [
  { speaker: "A", start: 0, end: 2, text: " Hello. " }, { speaker: "A", start: 2.5, end: 4, text: "How are you?" },
  { speaker: "B", start: 4.2, end: 5, text: "Fine." }, { speaker: "B", start: 5, end: 5.5, text: "  " }, { speaker: "A", start: 65, end: 66, text: "Good." },
] };

test("pieces in a row of one speaker become one line, empty ones go", () => {
  assert.deepEqual(D.linesOf(BODY), [
    { speaker: "A", start: 0, end: 4, text: "Hello. How are you?" }, { speaker: "B", start: 4.2, end: 5, text: "Fine." }, { speaker: "A", start: 65, end: 66, text: "Good." }]);
  for (const bad of [null, {}, { segments: null }, { segments: [null, { text: "" }] }]) assert.deepEqual(D.linesOf(bad), []);
});

test("speakers come in the order in which they talk", () => {
  const s = D.speakersOf(D.linesOf(BODY));
  assert.deepEqual(s.map((x) => x.id), ["A", "B"]);
  assert.equal(s[0].seconds, 5);
});

test("clock", () => {
  assert.deepEqual([0, 9.9, 65, 3725, -3, NaN].map(D.clock), ["0:00", "0:09", "1:05", "1:02:05", "0:00", "0:00"]);
});

test("a typed name replaces the letter everywhere, an empty one does not", () => {
  const lines = D.linesOf(BODY);
  assert.equal(D.asText(lines, { A: "  Ana \n Lima ", B: "  " }, word), "[0:00] Ana Lima: Hello. How are you?\n[0:04] Speaker B: Fine.\n[1:05] Ana Lima: Good.");
  assert.equal(D.nameOf("A", null, word), "Speaker A");
});

test("the first reason why it cannot start", () => {
  const ok = { model: { installed: true, installing: false }, file: {} };
  assert.equal(D.whyNot(ok), "");
  assert.equal(D.whyNot({ ...ok, model: null }), "diar_why_loading");
  assert.equal(D.whyNot({ ...ok, model: { installed: false, installing: true } }), "diar_why_installing");
  assert.equal(D.whyNot({ ...ok, model: { installed: false } }), "diar_why_no_model");
  assert.equal(D.whyNot({ ...ok, file: null }), "diar_why_no_file");
});

test("a refusal of the server is told by its type, which the server really sends", () => {
  assert.equal(D.errorKey(409, { type: "speaker_model_not_ready" }), "diar_why_no_model");
  assert.equal(D.errorKey(409, { type: "model_not_ready" }), "diar_err_no_whisper");
  const msg = read("src", "transcribe.rs").match(/return bad\("(`diarized_json` is available[^"]*)"\)/);
  assert.ok(msg, "the refusal for the other engines");
  assert.equal(D.errorKey(400, { type: "invalid_request_error", message: msg[1] }), "diar_err_need_whisper");
  assert.equal(D.errorKey(413, null), "diar_err_big");
  assert.equal(D.errorKey(502, { message: "x" }), "diar_err_failed");
  assert.ok(read("src", "diar", "api.rs").includes('"speaker_model_not_ready"'));
  assert.ok(read("src", "transcribe.rs").includes('"model_not_ready"'));
});

test("the page is wired and keeps the rules of the screens", () => {
  const screen = HTML.slice(HTML.indexOf('<section id="s-aud"'), HTML.indexOf("</section>", HTML.indexOf('<section id="s-aud"')));
  assert.ok(screen.includes('<div id="diar-screen" role="group" data-i18n-aria="diar_heading"></div>'));
  assert.ok(HTML.includes('<script src="/diar.js"></script>') && HTML.includes("diarRelang()"));
  assert.ok(read("src", "server.rs").includes('.route("/diar.js"') && read("src", "webdev.rs").includes('"diar.js"'));
  assert.ok(!/innerHTML|<section|<div[^>]*onclick/.test(SRC));
});

test("the routes the page calls exist, and the card shows the credits of both models", () => {
  const api = read("src", "diar", "api.rs");
  const routes = [...new Set(SRC.match(/"\/diar\/[a-z]+"/g))];
  assert.equal(routes.length, 3);
  for (const r of routes) assert.ok(api.includes(r), r);
  assert.ok(/f\.credits/.test(SRC) && !/details/.test(SRC), "the credits are on show, not folded");
  assert.ok(/CC BY 4\.0/.test(read("src", "diar", "catalog.rs")));
});

test("every text of the page exists in English", () => {
  // before the merge of the texts the new ones are in the list next to the tree
  const next = path.join(root, "..", "NEW-I18N-KEYS.json");
  const keys = { ...require("./lib-i18n-en.js").english(), ...(fs.existsSync(next) ? JSON.parse(fs.readFileSync(next, "utf8")) : {}) };
  const has = (k) => typeof keys[k] === "string" && keys[k].length > 0;
  const used = new Set([...SRC.matchAll(/"(diar_[a-z0-9_]+)"/g)].map((m) => m[1]));
  assert.ok(used.size > 30);
  for (const k of used) assert.ok(has(k), "no text for " + k);
});
