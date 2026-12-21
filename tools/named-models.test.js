// Test of the pure logic of the named-models card (web/named-models.js) and of its wiring in the page and the server.
// The pure functions are loaded in a vm with no DOM (the card is absent, so the script only exposes them). A planted bug in a mutated copy
// of the source (stop lines not trimmed, a blank number sent as 0) must make its check fail.
// Run: node --test tools/named-models.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const LF = String.fromCharCode(13, 10), NL = String.fromCharCode(10);
const rd = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").split(LF).join(NL);
const SRC = rd("web", "named-models.js");

function load(src) {
  const win = {};
  const ctx = { window: win, document: undefined, t: (k) => k, h: () => ({}), console };
  vm.createContext(ctx);
  vm.runInContext(src, ctx);
  // objects of the vm have another Array prototype: copy them so deepStrictEqual compares like with like
  const out = {};
  for (const [k, f] of Object.entries(win.nmPure)) out[k] = (...a) => { const r = f(...a); return r && typeof r === "object" ? JSON.parse(JSON.stringify(r)) : r; };
  return out;
}

function checks(P) {
  assert.deepStrictEqual(P.stopLines(" END \n\n  STOP\r\nx"), ["END", "STOP", "x"]);
  assert.deepStrictEqual(P.stopLines("1\n2\n3\n4\n5\n6\n7\n8\n9\n10"), ["1", "2", "3", "4", "5", "6", "7", "8"], "at most 8");
  assert.strictEqual(P.numOrNull(""), null);
  assert.strictEqual(P.numOrNull("  "), null);
  assert.strictEqual(P.numOrNull("0"), 0);
  assert.strictEqual(P.numOrNull("0,7"), 0.7);
  assert.ok(Number.isNaN(P.numOrNull("abc")));
  const ok = P.formBody({ base: " a.gguf ", system: "Be brief.", temperature: "0.5", top_p: "", top_k: "40", repeat_penalty: "1,1", stop: "END" });
  assert.deepStrictEqual(ok.body, { base: "a.gguf", system: "Be brief.", temperature: 0.5, top_p: null, top_k: 40, repeat_penalty: 1.1, stop: ["END"], ctx: null, template: null });
  // A35-DECIDE: the context size and the template of the name
  const wide = P.formBody({ base: "a", ctx: " 8192 ", template: " generic " }).body;
  assert.deepStrictEqual([wide.ctx, wide.template], [8192, "generic"]);
  assert.deepStrictEqual([P.formBody({ base: "a", ctx: "" }).body.ctx, P.formBody({ base: "a", template: "" }).body.template], [null, null], "blank = not set");
  for (const bad of ["255", "32769", "2.5", "abc", "-1"]) assert.strictEqual(P.formBody({ base: "a", ctx: bad }).bad, "ctx", bad);
  assert.strictEqual(P.formBody({ base: "a", ctx: "256" }).body.ctx, 256);
  assert.strictEqual(P.formBody({ base: "a", ctx: "32768" }).body.ctx, 32768);
  assert.strictEqual(P.formBody({ base: "a", template: "chatml" }).bad, "template");
  assert.strictEqual(P.formBody({ base: "a", temperature: "hot" }).bad, "temperature");
  assert.strictEqual(P.formBody({ base: "a", top_k: "2.5" }).bad, "top_k");
  assert.strictEqual(P.formBody({ base: "a", top_k: "-1" }).bad, "top_k");
  const back = P.fromEntry({ name: "x", base: "a", system: "s", temperature: 0, top_p: null, top_k: 40, repeat_penalty: 1.1, stop: ["A", "B"], ctx: 4096, template: "auto" });
  assert.deepStrictEqual(back, { name: "x", base: "a", system: "s", temperature: "0", top_p: "", top_k: "40", repeat_penalty: "1.1", stop: "A\nB", ctx: "4096", template: "auto" }, "a stored zero is shown, not blanked");
  assert.deepStrictEqual([P.fromEntry({ name: "x", base: "a" }).ctx, P.fromEntry({ name: "x", base: "a" }).template], ["", ""]);
}

test("pure helpers of the card", () => { checks(load(SRC)); });

test("a planted bug in a copy of the source is caught", () => {
  const plants = [
    ["stop lines not trimmed", ".map((s) => s.trim())", ".map((s) => s)"],
    ["a blank number becomes 0", 'if (v === "") return null;', 'if (v === "") return 0;'],
    ["a stored zero is blanked", '(v == null ? "" : String(v))', '(!v ? "" : String(v))'],
    ["the context range is not checked", "ctx < 256 || ctx > 32768", "false"],
    ["a blank template is sent as an empty string", 'template === "" ? null : template', "template"],
    ["an unknown template is accepted", 'if (template !== "" && !TEMPLATES.includes(template)) return { bad: "template" };', ""],
  ];
  for (const [name, a, b] of plants) {
    assert.ok(SRC.includes(a), name + ": target missing");
    assert.throws(() => checks(load(SRC.replace(a, b))), name + ": not caught");
  }
});

test("no innerHTML, real buttons and announce()", () => {
  assert.ok(!/\.innerHTML\s*=/.test(SRC));
  assert.ok(!/<div[^>]*onclick/.test(SRC));
  assert.ok(/announce\(/.test(SRC));
  assert.ok(/type: "button"/.test(SRC));
});

test("the page and the server wire the card", () => {
  const index = rd("web", "index.html");
  assert.ok(index.includes('id="nm-card"'));
  assert.ok(index.includes('<script src="/named-models.js"></script>'));
  assert.ok(index.includes('typeof nmRelang === "function"'), "language change repaints the card");
  const server = rd("src", "server.rs");
  assert.ok(server.includes('"/named-models.js"') && server.includes("named_models::routes()"));
  const lan = rd("src", "lan.rs");
  assert.ok(lan.includes("/api/named-models"), "owner only through the network gate");
});

test("every nm_ and err_nm_ key used by the script exists in NEW-I18N-KEYS.json", () => {
  const keysFile = path.join(__dirname, "..", "..", "NEW-I18N-KEYS.json");
  if (!fs.existsSync(keysFile)) return; // only in the agent folder
  const keys = JSON.parse(fs.readFileSync(keysFile, "utf8"));
  const used = new Set([...SRC.matchAll(/\b(nm_[a-z_]+)\b/g)].map((m) => m[1]));
  const en = require("./lib-i18n-en").english(); // keys already in the app, plus the ones of the round
  for (const k of used) assert.ok(k in keys || k in en, k + " missing");
});
