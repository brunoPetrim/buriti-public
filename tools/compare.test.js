// Tests of the pure logic of the Compare screen (web/compare.js) and of its wiring: no browser, no server. The scenarios are plain functions that take
// the logic object, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (the second model equal to the first,
// a progress announcement on every poll, the speed that counts the first token, a results list rebuilt on every poll...). Each planted bug must make its
// scenario fail. Also checks that every text the screen asks for exists in English (in the app's own table, or in this round's NEW-I18N-KEYS.json before the
// lead merged it), that the error codes of the Rust side have texts, that the limits match src/compare/mod.rs and that the page rules hold.
// Run: node --test tools/compare.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(ROOT, "web", "compare.js"), "utf8"));
const INDEX = LF(fs.readFileSync(path.join(ROOT, "web", "index.html"), "utf8"));
const MODRS = LF(fs.readFileSync(path.join(ROOT, "src", "compare", "mod.rs"), "utf8"));
const APIRS = LF(fs.readFileSync(path.join(ROOT, "src", "compare", "api.rs"), "utf8"));

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function pickScenario(X) {
  assert.deepEqual(X.defaultPick(["a.gguf", "b.gguf", "c.gguf"], "b.gguf"), { a: "b.gguf", b: "a.gguf" }, "the loaded model first, then the first other one");
  assert.deepEqual(X.defaultPick(["a.gguf", "b.gguf"], ""), { a: "a.gguf", b: "b.gguf" });
  assert.deepEqual(X.defaultPick(["a.gguf", "b.gguf"], "zzz.gguf"), { a: "a.gguf", b: "b.gguf" }, "a loaded model that is not listed is not picked");
  assert.deepEqual(X.defaultPick(["a.gguf"], "a.gguf"), { a: "a.gguf", b: "" });
  assert.deepEqual(X.defaultPick([], ""), { a: "", b: "" });
  const d = X.defaultPick(["a.gguf", "b.gguf"], "a.gguf");
  assert.notEqual(d.a, d.b, "never the same model twice");
}

function gateScenario(X) {
  const ok = { models: ["a", "b"], a: "a", b: "b", prompt: "hi", running: false };
  assert.equal(X.whyNotStart(ok), "");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { running: true })), "cmp_why_busy");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { models: ["a"] })), "cmp_why_models");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { b: "" })), "cmp_why_pick");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { b: "a" })), "cmp_why_same");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { prompt: "  \n " })), "cmp_why_prompt");
  assert.equal(X.whyNotStart(Object.assign({}, ok, { prompt: undefined })), "cmp_why_prompt");
}

function tempScenario(X) {
  assert.equal(X.clampTemp("0"), 0);
  assert.equal(X.clampTemp(""), 0, "empty = the comparable default");
  assert.equal(X.clampTemp(null), 0);
  assert.equal(X.clampTemp("abc"), 0);
  assert.equal(X.clampTemp("0,7"), 0.7, "a decimal comma");
  assert.equal(X.clampTemp("0.7"), 0.7);
  assert.equal(X.clampTemp("5"), 2);
  assert.equal(X.clampTemp("-1"), 0);
}

function numbersScenario(X) {
  assert.equal(X.fmtMs(350), "350 ms");
  assert.equal(X.fmtMs(4200), "4.2 s");
  assert.equal(X.fmtMs(125000), "2 min 5 s");
  assert.equal(X.fmtMs(null), "");
  assert.equal(X.fmtSpeed(12.34), "12.3");
  const m = X.metrics({ status: "done", load_ms: 900, first_token_ms: 400, tok_s: 8.5, total_ms: 6000, tokens: 40 });
  assert.deepEqual(m.map((x) => x.key), ["cmp_m_load", "cmp_m_first", "cmp_m_speed", "cmp_m_total", "cmp_m_tokens"]);
  assert.equal(m[2].vars.v, "8.5");
  assert.deepEqual(X.metrics({ status: "loading", load_ms: null, first_token_ms: null, tok_s: null, total_ms: null, tokens: 0 }), [], "nothing to show before there is a number");
  assert.deepEqual(X.metrics({ status: "failed", load_ms: 500, tok_s: null, total_ms: null, tokens: 0 }).map((x) => x.key), ["cmp_m_load"]);
}

function speedNoteScenario(X) {
  const v = (a, b, st) => ({ status: st || "done", sides: [{ model: "A", tok_s: a }, { model: "B", tok_s: b }] });
  assert.deepEqual(X.speedNote(v(10, 20)), { key: "cmp_faster", vars: { name: "B", x: "2.0" } });
  assert.deepEqual(X.speedNote(v(30, 10)), { key: "cmp_faster", vars: { name: "A", x: "3.0" } });
  assert.equal(X.speedNote(v(10, 10.5)).key, "cmp_similar");
  assert.equal(X.speedNote(v(10, null)), null, "a model with no speed: no verdict");
  assert.equal(X.speedNote(v(10, 20, "running")), null, "no verdict while it runs");
  assert.equal(X.speedNote(null), null);
}

const run = (o) => Object.assign({ run: 1, status: "running", current: 0, restore: "pending", sides: [{ model: "A", status: "loading" }, { model: "B", status: "pending" }] }, o);
function announceScenario(X) {
  assert.equal(X.announceFor(null, null), null);
  assert.equal(X.announceFor(null, run()).key, "cmp_a_start");
  // a poll that changed nothing never speaks
  assert.equal(X.announceFor(run(), run()), null);
  assert.equal(X.announceFor(run(), run({ sides: [{ model: "A", status: "loading", load_ms: null }, { model: "B", status: "pending" }] })), null);
  // the model starts answering
  const asking = run({ sides: [{ model: "A", status: "running" }, { model: "B", status: "pending" }] });
  const a = X.announceFor(run(), asking);
  assert.deepEqual([a.key, a.vars.n, a.vars.name], ["cmp_a_asking", 1, "A"]);
  assert.equal(X.announceFor(asking, asking), null, "answering is said once");
  // the second model loads
  const second = run({ current: 1, sides: [{ model: "A", status: "done" }, { model: "B", status: "loading" }] });
  const b = X.announceFor(asking, second);
  assert.deepEqual([b.key, b.vars.n, b.vars.name], ["cmp_a_loading", 2, "B"]);
  // the end
  const done = run({ status: "done", current: 1, sides: [{ model: "A", status: "done" }, { model: "B", status: "done" }] });
  assert.equal(X.announceFor(second, run({ status: "restoring", current: 1 })).key, "cmp_a_restoring");
  assert.equal(X.announceFor(run({ status: "restoring" }), done).key, "cmp_a_done");
  assert.equal(X.announceFor(done, done), null, "a finished comparison is not announced again on every poll");
  assert.equal(X.announceFor(second, Object.assign({}, done, { status: "failed" })).key, "cmp_a_failed");
  assert.equal(X.announceFor(second, Object.assign({}, done, { status: "cancelled" })).key, "cmp_a_cancelled");
  // a new run after a finished one is announced
  assert.equal(X.announceFor(done, run({ run: 2 })).key, "cmp_a_start");
}

function sigScenario(X) {
  const base = run({ restore: "pending", sides: [{ model: "A", status: "done", text_chars: 5, tok_s: 3, tokens: 9, cut: false }, { model: "B", status: "pending" }] });
  assert.equal(X.viewSig(base), X.viewSig(JSON.parse(JSON.stringify(base))), "the same state, the same signature");
  const changed = JSON.parse(JSON.stringify(base)); changed.sides[1].status = "loading";
  assert.notEqual(X.viewSig(base), X.viewSig(changed));
  const r2 = JSON.parse(JSON.stringify(base)); r2.restore = "restored";
  assert.notEqual(X.viewSig(base), X.viewSig(r2), "the put-back line shows up");
  const t = JSON.parse(JSON.stringify(base)); t.sides[0].tok_s = 4;
  assert.notEqual(X.viewSig(base), X.viewSig(t));
  assert.equal(X.viewSig(null), "");
}

test("the two models the screen starts with", () => pickScenario(L));
test("the Start button says why it is off", () => gateScenario(L));
test("the temperature field", () => tempScenario(L));
test("times, speed and the lines under a model's name", () => numbersScenario(L));
test("which model wrote faster", () => speedNoteScenario(L));
test("progress is announced once per change, never per poll", () => announceScenario(L));
test("the results are rebuilt only when something changed", () => sigScenario(L));

// ------------------------------------------------------------------------------------------------ planted bugs: each must break a scenario
const PLANTS = [
  ["the second model may equal the first", `const b = list.find((m) => m !== a) || "";`, `const b = list[0] || "";`, pickScenario],
  ["a loaded model that is not installed is picked", `loaded && list.includes(loaded) ? loaded`, `loaded ? loaded`, pickScenario],
  ["the same model twice can start", `if (st.a === st.b) return "cmp_why_same";`, ``, gateScenario],
  ["an empty question can start", `if (!String(st.prompt || "").trim()) return "cmp_why_prompt";`, ``, gateScenario],
  ["one installed model can start", `if ((st.models || []).length < 2) return "cmp_why_models";`, ``, gateScenario],
  ["a temperature above 2", `Math.min(2, Math.max(0, n))`, `Math.max(0, n)`, tempScenario],
  ["a text that is not a number is not zero", `if (!isFinite(n)) return 0;`, ``, tempScenario],
  ["a decimal comma is not read", `.replace(",", ".")`, ``, tempScenario],
  ["seconds shown as milliseconds", `if (ms < 60000) return (ms / 1000).toFixed(1) + " s";`, `if (ms < 60000) return Math.round(ms) + " ms";`, numbersScenario],
  ["a line with no number is shown", `if (s.tok_s != null) out.push`, `if (true) out.push`, numbersScenario],
  ["a verdict when a model has no speed", ` || a.tok_s == null || b.tok_s == null || a.tok_s <= 0 || b.tok_s <= 0) return null;`, `) return null;`, speedNoteScenario],
  ["a verdict while it runs", `if (!v || v.status === "running" || v.status === "restoring") return null;`, `if (!v) return null;`, speedNoteScenario],
  ["near-equal speeds are called different", `if (x < 1.1) return`, `if (x < 1.0) return`, speedNoteScenario],
  ["a finished run is announced on every poll", `if (!fresh && prev.status === next.status) return null;`, ``, announceScenario],
  ["every poll announces the model", `if (prev.current !== next.current || prev.status !== "running" || (pc && cur && pc.status !== cur.status)) {`, `if (true) {`, announceScenario],
  ["the put-back is not part of the signature", `v.restore, v.restore_error || "", `, ``, sigScenario],
  ["the speed is not part of the signature", `s.total_ms, s.tok_s, s.tokens`, `s.total_ms, s.tokens`, sigScenario],
];
for (const [name, from, to, scenario] of PLANTS) {
  test("planted bug is caught: " + name, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = load(SRC.replace(from, to));
    assert.throws(() => scenario(X), undefined, "the scenario must fail on the mutated copy");
  });
}

// ------------------------------------------------------------------------------------------------ texts and wiring
function englishKeys() {
  const en = require("./lib-i18n-en").english();
  // before the lead merges the round, the new texts are only in NEW-I18N-KEYS.json of the agent's folder
  for (const p of [path.join(ROOT, "..", "NEW-I18N-KEYS.json")]) {
    if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in en)) en[k] = v;
  }
  return en;
}

test("every text the screen asks for has an English text, and the placeholders match", () => {
  const keys = englishKeys();
  assert.ok(Object.keys(keys).length > 100, "the table was found");
  const used = new Set();
  for (const m of SRC.matchAll(/\bT\("([a-z0-9_]+)"\s*[,)]/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/\bkey: "([a-z0-9_]+)"/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/return "(cmp_[a-z0-9_]+)";/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/T\(i === 0 \? "([a-z0-9_]+)" : "([a-z0-9_]+)"\)/g)) { used.add(m[1]); used.add(m[2]); }
  for (const k of ["pending", "loading", "running", "done", "failed", "cancelled"]) used.add("cmp_st_" + k);
  assert.ok(used.size > 40, "found the keys: " + used.size);
  for (const k of used) assert.ok(typeof keys[k] === "string" && keys[k].length > 0, "missing English text: " + k);
  // {placeholders} used in the code for a key are in its text
  for (const m of SRC.matchAll(/T\("([a-z0-9_]+)", \{ ([^}]*) \}\)/g)) {
    const names = m[2].split(",").map((x) => x.trim().split(":")[0].trim()).filter(Boolean);
    for (const n of names) assert.ok(keys[m[1]].includes("{" + n + "}"), `${m[1]} lacks {${n}} (the code passes it)`);
  }
  // the lines of metrics() and the notes carry the placeholders of their texts
  for (const [k, ph] of [["cmp_m_load", "v"], ["cmp_m_first", "v"], ["cmp_m_speed", "v"], ["cmp_m_total", "v"], ["cmp_m_tokens", "n"], ["cmp_faster", "name"], ["cmp_faster", "x"], ["cmp_a_loading", "n"], ["cmp_a_loading", "name"], ["cmp_a_asking", "n"], ["cmp_a_asking", "name"]]) {
    assert.ok(keys[k].includes("{" + ph + "}"), `${k} lacks {${ph}}`);
  }
});

test("every error code of the Rust side has an English text with the same placeholders", () => {
  const keys = englishKeys();
  const codes = new Set();
  for (const f of [MODRS, APIRS]) for (const m of f.matchAll(/coded\("(err_cmp_[a-z_]+)", &\[([^\]]*)\]/g)) codes.add(m[1] + "|" + (m[2].trim() ? m[2].split(",").length : 0));
  assert.ok(codes.size >= 9, "found the codes: " + [...codes]);
  for (const c of codes) {
    const [code, n] = c.split("|");
    assert.ok(typeof keys[code] === "string", "missing: " + code);
    for (let i = 0; i < Number(n); i++) assert.ok(keys[code].includes("{" + i + "}"), `${code} lacks {${i}}`);
  }
  for (const k of ["err_cmp_busy", "err_cmp_owner"]) assert.ok(keys[k]);
});

test("the limits of the screen match the Rust side", () => {
  const rs = (n) => Number(MODRS.match(new RegExp("pub const " + n + ": \\w+ = ([0-9_]+);"))[1].replace(/_/g, ""));
  assert.equal(L.DEFAULT_LIMITS.max_prompt, rs("MAX_PROMPT_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.max_system, rs("MAX_SYSTEM_CHARS"));
  assert.equal(L.DEFAULT_LIMITS.default_max_tokens, rs("DEFAULT_MAX_TOKENS"));
  assert.equal(L.DEFAULT_LIMITS.max_tokens, rs("MAX_TOKENS_LIMIT"));
});

test("wiring: the menu button, the screen, the script, the routes and the language hook", () => {
  assert.ok(INDEX.includes('<button id="t-cmp" class="btn sec sm navicon" type="button" data-i18n-aria="cmp_models_tip"'), "an icon button with a tooltip");
  assert.ok(INDEX.indexOf('id="t-aud"') < INDEX.indexOf('id="t-cmp"') && INDEX.indexOf('id="t-cmp"') < INDEX.indexOf('id="t-rec"'), "after Create audio, before Recipes");
  assert.ok(INDEX.includes('<section id="s-cmp"') && INDEX.includes('<div id="cmp-screen"></div>'));
  assert.ok(INDEX.includes('<script src="/compare.js"></script>'));
  assert.equal((INDEX.match(/\["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3);
  assert.ok(INDEX.includes('if (typeof cmpRelang === "function") cmpRelang();'));
  const server = LF(fs.readFileSync(path.join(ROOT, "src", "server.rs"), "utf8"));
  assert.ok(server.includes('.route("/compare.js", get(|| async { js(web!("compare.js")) }))'));
  assert.ok(server.includes(".merge(crate::compare::api::routes())"));
  const lan = LF(fs.readFileSync(path.join(ROOT, "src", "lan.rs"), "utf8"));
  assert.ok(lan.includes('("/api/compare", OWNER)'), "the gate treats the compare routes as owner-only (a row of the allow-list table)");
  const lanTests = LF(fs.readFileSync(path.join(ROOT, "src", "lan", "http_tests.rs"), "utf8"));
  for (const p of ["/api/compare/models", "/api/compare/run", "/api/compare/run/cancel"]) assert.ok(lanTests.includes(p), "refusal list of the gate tests: " + p);
  assert.ok(fs.readFileSync(path.join(ROOT, "src", "main.rs"), "utf8").includes("mod compare;"));
  assert.ok(fs.readFileSync(path.join(ROOT, "src", "webdev.rs"), "utf8").includes('"compare.js"'), "the web folder mode serves it");
});

test("accessibility rules of the project in the page source", () => {
  assert.ok(!/<div[^>]*onclick/.test(SRC) && !SRC.includes('h("div", { class: "btn'), "controls are buttons");
  assert.ok(!SRC.includes("innerHTML") && !SRC.includes("insertAdjacentHTML"), "the answers are plain text: no HTML is ever built from them");
  assert.ok(SRC.includes("pre.textContent = s.text;"), "the answer goes in with textContent");
  assert.ok(SRC.includes("announce("), "state goes through announce()");
  assert.ok(!/setInterval\(/.test(SRC), "no timer that repaints on its own: the poll only runs while a comparison is going");
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  const css = SRC.slice(SRC.indexOf("injectCss"), SRC.indexOf("// ----", SRC.indexOf("injectCss")));
  assert.ok(/@media \(max-width:600px\)/.test(css));
  assert.ok(/grid-template-columns:1fr 1fr/.test(css) && /grid-template-columns:1fr; \}/.test(css), "two columns, one on a phone");
});

// index.html has `section { display:none } section.on { display:block }`: a <section> inside the screen would be hidden for ever
test("no <section> inside the screen (the page CSS hides it)", () => {
  assert.ok(!/h\("section"/.test(SRC) && !/createElement\("section"\)/.test(SRC));
  assert.ok(/section \{ display:none; \}/.test(INDEX), "the CSS rule this test protects is still in index.html");
});
