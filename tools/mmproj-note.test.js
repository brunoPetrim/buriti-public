"use strict";
// Item 107 / D389: the notice of the start without the vision/audio part is shown once in the chat, in the line above the input.
// renderFallback is taken from web/index.html and run against a fake line (no browser was driven). Run: node --test tools/mmproj-note.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const HTML = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8").split("\r\n").join("\n");
const START = HTML.indexOf("function fallbackText(fb)");
const FN = HTML.slice(START, HTML.indexOf("function renderStatus()", START));

function rig() {
  const said = [], state = { lastStatus: null }, box = { hidden: true, kids: [] };
  box.replaceChildren = () => { box.kids.length = 0; };
  box.append = (n) => box.kids.push(n);
  const h = (_tag, _props, text) => ({ textContent: text });
  const make = new Function("state", "$", "h", "tm", "announce",
    'let FB_SIG = "", FB_MSG = "", lastStatus; const SYS = null, DL = {}, LANG = "en"; ' + FN + "return () => { lastStatus = state.lastStatus; renderFallback(); };");
  const run = make(state, (id) => { assert.strictEqual(id, "fb-note", "only the line above the input is written"); return box; }, h, (m) => "T:" + m, (m) => said.push(m));
  const set = (fallback) => { state.lastStatus = fallback === null ? null : { fallback }; run(); };
  return { said, set, text: () => (box.hidden ? "" : box.kids.map((n) => n.textContent || "").join("")) };
}

test("the notice is in the line above the input, announced once, and goes away with the condition", () => {
  assert.ok(START > 0);
  const r = rig();
  r.set(null);
  r.set({ kind: "no_mmproj", message: "m" });
  r.set({ kind: "no_mmproj", message: "m" });
  assert.strictEqual(r.text(), "T:m");
  assert.deepStrictEqual(r.said, ["T:m"]);
  r.set(undefined);
  assert.strictEqual(r.text(), "");
});

test("with llama.cpp standing in, the second message goes in the same line", () => {
  const r = rig();
  r.set({ kind: "using_llama", message: "u" });
  r.set({ kind: "using_llama", message: "u", also: "m" });
  r.set({ kind: "using_llama", message: "u", also: "m" });
  assert.strictEqual(r.text(), "T:u T:m");
  assert.deepStrictEqual(r.said, ["T:u", "T:u T:m"]);
});

test("the conversation gets no copy of the notice", () => {
  assert.strictEqual(HTML.indexOf("mmproj-note"), -1);
  assert.strictEqual(HTML.indexOf("syncMmprojNote"), -1);
});
