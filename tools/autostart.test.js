// Test of web/autostart.js (the "Start with the system" switch in Settings): the pure logic and its wiring in the page and the server.
// The pure functions are loaded in a vm with no DOM (the card is absent, so the script only exposes them). Planted bugs in mutated copies
// of the source (a moved entry shown as off, Fix not shown) must make the checks fail.
// Run: node --test tools/autostart.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const LF = String.fromCharCode(13, 10), NL = String.fromCharCode(10);
const rd = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").split(LF).join(NL);
const SRC = rd("web", "autostart.js");

function load(src) {
  const win = {};
  const ctx = { window: win, document: undefined, t: (k) => k, h: () => ({}), console };
  vm.createContext(ctx);
  vm.runInContext(src, ctx);
  const out = {};
  for (const [k, f] of Object.entries(win.asPure)) out[k] = (...a) => { const r = f(...a); return r && typeof r === "object" ? JSON.parse(JSON.stringify(r)) : r; };
  return out;
}

function checks(P) {
  assert.deepStrictEqual(P.stateLine({ supported: true, state: "off" }), ["as_state_off", {}]);
  assert.deepStrictEqual(P.stateLine({ supported: true, state: "on" }), ["as_state_on", {}]);
  assert.deepStrictEqual(P.stateLine({ supported: true, state: "moved", registered: "C:\\old\\buriti.exe" }), ["as_state_moved", { path: "C:\\old\\buriti.exe" }]);
  assert.deepStrictEqual(P.stateLine({ supported: true, state: "moved", registered: null }), ["as_state_moved_unknown", {}]);
  assert.deepStrictEqual(P.stateLine({ supported: false, state: "off" }), ["as_unsupported", {}]);
  assert.deepStrictEqual(P.stateLine(null), ["as_unsupported", {}]);
  assert.strictEqual(P.isOn({ supported: true, state: "off" }), false);
  assert.strictEqual(P.isOn({ supported: true, state: "on" }), true);
  assert.strictEqual(P.isOn({ supported: true, state: "moved" }), true, "a moved entry is registered");
  assert.strictEqual(P.isOn({ supported: false, state: "on" }), false);
  assert.strictEqual(P.needsFix({ supported: true, state: "moved" }), true);
  assert.strictEqual(P.needsFix({ supported: true, state: "on" }), false);
  assert.strictEqual(P.needsFix({ supported: true, state: "off" }), false);
  assert.deepStrictEqual(P.postBody(true), { enabled: true });
  assert.deepStrictEqual(P.postBody(false), { enabled: false });
  assert.deepStrictEqual(P.postBody(undefined), { enabled: false });
}

test("the pure logic of the switch", () => { checks(load(SRC)); });

test("planted bugs in the source are caught", () => {
  const muts = [
    ['state === "moved") return j.registered', 'state === "movedX") return j.registered'],
    ['j.state === "on" || j.state === "moved"', 'j.state === "on"'],
    ['function needsFix(j) { return !!(j && j.supported !== false && j.state === "moved"); }', 'function needsFix(j) { return !!(j && j.supported !== false && j.state === "on"); }'],
    ["{ enabled: !!checked }", "{ enabled: true }"],
  ];
  for (const [a, b] of muts) {
    assert.ok(SRC.includes(a), "mutation target missing: " + a);
    assert.throws(() => checks(load(SRC.replace(a, b))), undefined, "not caught: " + a);
  }
});

test("wiring: the card, the script, the server route, the web-dir list, no innerHTML", () => {
  const INDEX = rd("web", "index.html");
  assert.ok(INDEX.includes('id="as-card"'));
  assert.ok(INDEX.includes('<script src="/autostart.js"></script>'));
  assert.ok(INDEX.includes("asRelang") && INDEX.includes("asRefresh"));
  assert.ok(rd("src", "server.rs").includes('"/autostart.js"'));
  assert.ok(rd("src", "webdev.rs").includes('"autostart.js"'));
  assert.ok(!/innerHTML/.test(SRC));
  assert.ok(/location\.hostname/.test(SRC), "the card hides itself off the loopback host");
});
