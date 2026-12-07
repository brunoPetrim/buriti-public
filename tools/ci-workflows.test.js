"use strict";
// Static checks of the comparison workflows (text only; nothing is run): every compare-llama workflow offers the rope_f64 diagnostic and
// hands it to the own engine as BURITI_ROPE_F64 (D176/D185). A workflow that loses either line would silently compare the f32 route only.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const dir = path.join(__dirname, "..", ".github", "workflows");
const names = ["compare-llama-dense", "compare-llama-formats", "compare-llama-moe-code", "compare-llama-embed-rerank"];
const has = (text) => ({ input: /\n {6}rope_f64:\n {8}description: "[^\n]*BURITI_ROPE_F64=1[^\n]*"\n {8}type: boolean\n {8}default: false\n/.test(text), env: /\n {10}BURITI_ROPE_F64: \$\{\{ inputs\.rope_f64 && '1' \|\| '' \}\}\n/.test(text) });
for (const n of names) {
  test(`${n}: the rope_f64 input exists and reaches the program`, () => {
    const p = path.join(dir, n + ".yml");
    if (!fs.existsSync(p)) return; // a checkout without workflows
    const t = fs.readFileSync(p, "utf8").replace(/\r\n/g, "\n");
    assert.deepStrictEqual(has(t), { input: true, env: true });
  });
}
test("the check has teeth: a workflow without the env line or the input is refused", () => {
  const good = "\n      rope_f64:\n        description: \"x BURITI_ROPE_F64=1 y\"\n        type: boolean\n        default: false\n\n          BURITI_ROPE_F64: ${{ inputs.rope_f64 && '1' || '' }}\n";
  assert.deepStrictEqual(has(good), { input: true, env: true });
  assert.strictEqual(has(good.replace("BURITI_ROPE_F64: ${{ inputs.rope_f64 && '1' || '' }}", "")).env, false);
  assert.strictEqual(has(good.replace("type: boolean", "type: string")).input, false);
});
