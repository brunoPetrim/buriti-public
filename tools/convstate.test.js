// Saved conversation state (A28): which id the page sends with a chat request, and that the setting and the button are wired.
"use strict";
const fs = require("fs");
const path = require("path");
const assert = require("assert");
const html = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").split(String.fromCharCode(13)).join("");

const start = html.indexOf("var NEW_CHAT_ID = null;");
const end = html.indexOf("function newChat()", start);
assert.ok(start > 0 && end > start, "convBody not found");
const make = new Function("SETTINGS", "crypto", `let CUR = null;\n${html.slice(start, end)}\nreturn { send: (b) => convBody(b), open: (id) => { CUR = id; NEW_CHAT_ID = null; }, pending: () => NEW_CHAT_ID };`);
const rnd = { n: 0, getRandomValues(a) { this.n++; a.fill(this.n); return a; } };

const off = make({ conv_state: false }, rnd);
assert.deepStrictEqual(off.send({ messages: [] }), { messages: [] }, "off: nothing is added");
assert.strictEqual(off.pending(), null);

const on = make({ conv_state: true }, rnd);
const first = on.send({ messages: [1] });
assert.ok(/^[0-9a-f]{16}$/.test(first.conv_id), first.conv_id);
assert.deepStrictEqual(first.messages, [1]);
assert.strictEqual(on.send({}).conv_id, first.conv_id, "a new chat keeps one id until it is saved");
on.open("00112233445566aa");
assert.strictEqual(on.send({}).conv_id, "00112233445566aa", "a saved chat uses its own id");

assert.ok(html.includes("convBody(jsonAnswer.apply(wanted, thinkBody("), "the chat request carries the id");
assert.ok(html.includes("if (!CUR) CUR = NEW_CHAT_ID ||"), "the chat is saved under the id its state has");
assert.ok(html.includes('conv_state: $("convstate").checked'), "the setting is saved");
assert.ok(html.includes('api("/conv-state", { method: "DELETE" })'), "clear all");
console.log("convstate: OK");
