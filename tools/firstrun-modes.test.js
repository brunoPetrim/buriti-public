"use strict";
// The mode judgement of the validate-firstrun profile step (ROADMAP item 145 a): private history folder, profile folder and chat file.
// Planted bug: BURITI_PLANT_A37_FRMODES=1 makes the judge accept anything (the test must then fail).
const test = require("node:test");
const assert = require("node:assert");
const FR = require("./firstrun-validate.js");

const planted = (n) => process.env.BURITI_PLANT_A37_FRMODES === String(n);
const judge = (f) => (planted(1) ? [] : FR.judgePrivateModes(f));

test("private modes pass", () => {
  assert.deepStrictEqual(judge({ history_folder: "700", chat_file: "600", profile_folder: "700", data_folder: "755" }), []);
});
test("a looser history folder, chat file or profile folder is reported", () => {
  assert.match(judge({ history_folder: "755" }).join(), /history_folder is 755/);
  assert.match(judge({ chat_file: "644" }).join(), /chat_file is 644/);
  assert.match(judge({ profile_folder: "775" }).join(), /profile_folder is 775/);
  assert.strictEqual(judge({ history_folder: "755", chat_file: "644" }).length, 2);
});
test("a missing mode is not judged (Windows or a step that did not run)", () => {
  assert.deepStrictEqual(judge({}), []);
});
