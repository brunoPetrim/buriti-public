"use strict";
// Tests of web/chatio.js (rename and import of conversations): the pure logic, the preview text, the export file, and the wiring (script tag,
// route, web-dir list, the rename button and the import button in index.html, the server route names the page calls).
// Planted bugs: BURITI_PLANT_A24_CHATIO=<n> changes the source text here before it is loaded (always off in the program); the tests must fail.
// Run: node --test tools/chatio.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const PLANT = Number(process.env.BURITI_PLANT_A24_CHATIO || 0);

function load() {
  let src = read("web", "chatio.js");
  const mut = (a, b) => { assert.ok(src.includes(a), "plant anchor missing: " + a); src = src.replace(a, b); };
  if (PLANT === 1) mut('if (key === "Enter") return "save";', 'if (key === "Enter") return "";');
  if (PLANT === 2) mut("c.charCodeAt(0) < 32 ||", "c.charCodeAt(0) < 0 ||");
  if (PLANT === 3) mut("64 * 1024 * 1024", "640 * 1024 * 1024");
  if (PLANT === 4) mut("if (n(s.skipped_messages)) out.push", "if (true) out.push");
  if (PLANT === 5) mut("if (next === cleanTitle(current)) return { send: false, why: \"same\" };", "");
  if (PLANT === 6) mut("format: FORMAT,", "format: \"other\",");
  const m = { exports: {} };
  vm.runInNewContext(src, { module: m, console }, { filename: "chatio.js" });
  return m.exports;
}
const L = load();
const T = (k) => ({
  imp_preview: "{chats} conversations, {messages} messages.",
  imp_left_out: "Left out: {list}.",
  imp_skip_empty: "{n} without text",
  imp_skip_msgs: "{n} not text",
  imp_skip_dropped: "{n} over the limit of {max}",
  imp_skip_cut: "{n} cut",
}[k] || k);

test("cleanTitle matches the server rules", () => {
  assert.strictEqual(L.cleanTitle("  a\tb\n "), "a b");
  assert.strictEqual(L.cleanTitle("\n\t"), "");
  assert.strictEqual(L.cleanTitle(null), "");
  assert.strictEqual(Array.from(L.cleanTitle("\u00e9".repeat(200))).length, L.MAX_TITLE);
  assert.strictEqual(L.cleanTitle("  x  "), "x");
});

test("rename: empty and unchanged titles are not sent", () => {
  assert.strictEqual(JSON.stringify(L.renameDecision("Old", "   ")), JSON.stringify({ send: false, why: "empty" }));
  assert.strictEqual(JSON.stringify(L.renameDecision("Old", " Old ")), JSON.stringify({ send: false, why: "same" }));
  assert.strictEqual(JSON.stringify(L.renameDecision("Old", " New\n")), JSON.stringify({ send: true, title: "New" }));
});

test("rename keys: Enter saves, Escape cancels, others do nothing", () => {
  assert.strictEqual(L.renameKey("Enter"), "save");
  assert.strictEqual(L.renameKey("Escape"), "cancel");
  assert.strictEqual(L.renameKey("a"), "");
});

test("the file cap is the one of the server", () => {
  assert.strictEqual(L.MAX_FILE_BYTES, 64 * 1024 * 1024);
  assert.strictEqual(L.fileTooBig(64 * 1024 * 1024), false);
  assert.strictEqual(L.fileTooBig(64 * 1024 * 1024 + 1), true);
  assert.ok(read("src", "import_chats.rs").includes("pub const MAX_FILE_BYTES: usize = 64 * 1024 * 1024;"));
});

test("preview lines list only what was left out", () => {
  assert.strictEqual(JSON.stringify(L.previewLines({ chats: 3, messages: 40, empty_chats: 0, skipped_messages: 0, dropped_chats: 0, truncated_messages: 0 }, T)), JSON.stringify(["3 conversations, 40 messages."]));
  const l = L.previewLines({ chats: 1, messages: 4, empty_chats: 2, skipped_messages: 3, dropped_chats: 5, truncated_messages: 1 }, T);
  assert.strictEqual(l.length, 2);
  assert.strictEqual(l[1], "Left out: 2 without text; 3 not text; 5 over the limit of 2000; 1 cut.");
});

test("the export file has the format the server reads", () => {
  const e = L.buildExport([{ title: "T", created: 1, updated: 2, model: "m.gguf", messages: [{ role: "user", content: "q" }, { role: "assistant", content: "a", attachments: [{ name: "a.rs", size: 1, kind: "code" }] }] }, { messages: [] }]);
  assert.strictEqual(e.format, "buriti-chats");
  assert.strictEqual(e.version, 1);
  assert.strictEqual(e.chats.length, 2);
  assert.strictEqual(JSON.stringify(e.chats[0].messages[0]), JSON.stringify({ role: "user", content: "q" }));
  assert.strictEqual(e.chats[0].messages[1].attachments[0].name, "a.rs");
  assert.strictEqual(e.chats[1].title, "");
  assert.ok(read("src", "import_chats.rs").includes('pub const BURITI_FORMAT: &str = "buriti-chats";'));
});

// a text that came with an imported file ("note"): labelled on the screen and in the exported text, never in what is sent to the model
test("a63: notes of an imported file are shown with a label and never sent", () => {
  const idx = read("web", "index.html");
  const rule = idx.match(/const isNote = (.*);\n/);
  assert.ok(rule, "the rule is in the page");
  const isNote = vm.runInNewContext(rule[1]);
  assert.deepStrictEqual(["user", "assistant", "note", "system", "tool", ""].map((role) => isNote({ role })), [false, false, true, true, true, true]);
  const send = idx.split("\n").find((l) => l.includes('post("/chat", convBody('));
  assert.ok(send.includes("return o; }).filter((o) => !isNote(o)) })"), "the request leaves the notes out");
  const add = idx.slice(idx.indexOf("function addMsg("), idx.indexOf("// ---- end of chat message modes"));
  assert.ok(add.indexOf("isNote({ role })") > 0 && add.indexOf("isNote({ role })") < add.indexOf('"chat_you"'), "a note is never drawn as the person's message");
  assert.ok(add.includes('"data-i18n": "imp_note_label"'));
  assert.ok(idx.includes(': t("imp_note_label")), "", m.content'), "the exported text says it too");
  // out and in again: the role is what carries it, no label is written into the text
  const e = L.buildExport([{ title: "x", messages: [{ role: "note", content: "rules" }, { role: "user", content: "hi" }] }]);
  assert.deepStrictEqual(JSON.parse(JSON.stringify(e.chats[0].messages)), [{ role: "note", content: "rules" }, { role: "user", content: "hi" }]);
});

test("wiring: script tag, route, web-dir list, buttons and server routes", () => {
  const idx = read("web", "index.html");
  assert.ok(idx.includes('<script src="/chatio.js"></script>'));
  assert.ok(idx.includes('id="chat-import"'));
  assert.ok(idx.includes('"data-chat": c.id') && idx.includes("renameChat(c.id)"));
  assert.ok(read("src", "server.rs").includes('web!("chatio.js")'));
  assert.ok(read("src", "webdev.rs").includes('"chatio.js"'));
  const js = read("web", "chatio.js");
  assert.ok(js.includes('"/chats/" + id + "/title"') && js.includes('"/chats/import"'));
  const rs = read("src", "import_chats.rs");
  assert.ok(rs.includes('"/chats/{id}/title"') && rs.includes('"/chats/import"'));
  assert.ok(!/innerHTML/.test(js.replace(/\/\/.*$/gm, "")), "no innerHTML in chatio.js");
});
