"use strict";
// Tests of the function-calling hint of the Customize screen (web/lora.js, a44): the detection of tool data in a JSONL, the warning of skipped lines and the wiring
// of the two hint lines. The screen itself has no toolcheck (it is a command: `buriti lora toolcheck`), and the hint says so.
// Run: node --test tools/lora-tools.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const SRC = fs.readFileSync(path.join(__dirname, "..", "web", "lora.js"), "utf8").split("\r\n").join("\n");
const m = { exports: {} };
new Function("module", "window", "document", SRC)(m, undefined, undefined);
const X = m.exports;

const EN = {
  lora_warn_toolrows: "{n} function-calling examples were skipped (the first is row {first}): {no_tools} without tools, {unknown_tool} calling a tool that is not in the list, {bad_args} with arguments that are not a JSON object, {missing_required} missing a required argument, {bad_shape} that could not be read.",
  cust_warn_other: "Notice: {code}",
};
const t = (k) => (EN[k] != null ? EN[k] : k);

const plain = JSON.stringify({ messages: [{ role: "user", content: "Which tools do you have?" }, { role: "assistant", content: "A hammer." }] });
const openai = JSON.stringify({ messages: [{ role: "user", content: "Weather?" }, { role: "assistant", content: null, tool_calls: [{ type: "function", function: { name: "w", arguments: {} } }] }], tools: [{ type: "function", function: { name: "w" } }] });
const hermes = JSON.stringify({ conversations: [{ from: "human", value: "Weather?" }, { from: "gpt", value: "<tool_call>{}</tool_call>" }], tools: "[{\"name\":\"w\"}]" });

test("tool data is detected from a `tools` member, not from the word", () => {
  assert.strictEqual(X.hasTools(openai), true);
  assert.strictEqual(X.hasTools(hermes), true);
  assert.strictEqual(X.hasTools(plain), false, "the word `tools` inside a text is not a tools member");
  assert.strictEqual(X.hasTools(JSON.stringify({ prompt: "q", completion: "a", tools: null })), false);
  assert.strictEqual(X.hasTools(""), false);
  assert.strictEqual(X.hasTools(null), false);
});

test("the detection looks past blank and broken lines but only at the first lines", () => {
  assert.strictEqual(X.hasTools(["", "not json", "[1,2]", plain, "", openai].join("\n")), true);
  const many = Array.from({ length: 60 }, () => plain);
  assert.strictEqual(X.hasTools(many.concat([openai]).join("\n")), false, "a tools line after 40 lines is not looked for (the server still reads it)");
  assert.strictEqual(X.hasTools(many.slice(0, 10).concat([openai]).join("\n")), true);
});

test("the warning of skipped function-calling lines fills its numbers", () => {
  const w = { code: "bad_tool_rows", text_key: "lora_warn_toolrows", vars: { n: 6, first: 2, no_tools: 2, unknown_tool: 1, bad_args: 1, missing_required: 1, bad_shape: 1 } };
  const s = X.warningText(w, t);
  assert.ok(s.startsWith("6 function-calling examples were skipped (the first is row 2): 2 without tools, 1 calling a tool"), s);
  assert.ok(!/\{\w+\}/.test(s), "no placeholder is left: " + s);
  // without the text of the key (a language not yet translated falls back to English in the app; here the key is missing), the generic notice names the code
  assert.strictEqual(X.warningText({ code: "bad_tool_rows", text_key: "missing_key", vars: {} }, t), "Notice: bad_tool_rows");
});

test("the two hint lines are wired into the data step, with ids, as paragraphs (no section, no HTML string)", () => {
  assert.ok(SRC.includes('id: "cust-data-tools-hint"') && SRC.includes('T("cust_data_tools")'));
  assert.ok(SRC.includes('id: "cust-data-tools-found"') && SRC.includes('T("cust_data_tools_found")'));
  // the result of the detection is part of the signature of the block, so the screen repaints (and is not repainted without a change)
  assert.ok(SRC.includes("S.dataBusy, S.dataErr, S.toolsFound]"));
  // it is decided where every preview starts, for the file kinds that carry text only
  assert.ok(SRC.includes('S.toolsFound = body.kind === "jsonl" && hasTools(body.text);'));
  // the screen announces it with the preview, in the same status message
  assert.ok(SRC.includes('(S.toolsFound ? " " + T("cust_data_tools_found") : "")'));
  assert.ok(!SRC.includes('h("section"') && !SRC.includes("innerHTML"));
});

test("the screen has no toolcheck of its own (the command is named only in the text of the hint)", () => {
  assert.ok(!/toolcheck/.test(SRC.replace(/\/\/.*$/gm, "")), "no toolcheck code in the screen");
});
