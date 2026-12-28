// Tests of the "Images" tab of the Compare screen (web/compare.js, A20-CMPIMG-1) and of its Rust side (src/compare/images.rs):
//  1. the pure logic (defaults, common sizes, steps and seed fields, why Compare is off, the lines under a picture, announcements, tab keys);
//  2. the screen against a fake server with a tiny DOM and fake timers (no browser): the two tabs and their keys, the notice before the first
//     picture, the request, the polling, the two pictures, Save, the new run that frees the old pictures, a refusal of the server;
//  3. the text tab still works (the screen was refactored into two tabs);
//  4. the wiring: every text has an English text, every error code of images.rs too, the planted bugs of the Rust side are all in the tests.
// The scenarios are plain functions that take the source, so the same checks also run against a MUTATED copy with a bug planted on purpose
// (the notice skipped, the seed not sent, a picture fetched on every poll, a hidden panel left visible...): each must make its scenario fail.
// Run: node --test tools/compare-img.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const rd = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = rd("web", "compare.js");
const INDEX = rd("web", "index.html");
const IMAGES_RS = rd("src", "compare", "images.rs");

function englishKeys() {
  const en = require("./lib-i18n-en").english();
  // before the lead merges the round, the new texts are only in NEW-I18N-KEYS.json of the agent's folder
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in en)) en[k] = v;
  return en;
}
const KEYS = englishKeys();

function loadLogic(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = loadLogic(SRC);

// ------------------------------------------------------------------------------------------------ 1. pure logic
const M = (id, o) => Object.assign({ id, name: "Model " + id, family: "SD", default_size: 512, sizes: [512, 256], steps: 2, max_steps: 4, guidance: 0, fast_decoder: false, ram_mb: 1000, fit: { verdict: "fits" } }, o || {});
const M1 = M("m1"), M2 = M("m2", { default_size: 256, sizes: [256, 128], steps: 1 }), M3 = M("m3", { sizes: [1024], default_size: 1024 });

function defaultsScenario(X) {
  assert.deepEqual(X.imgDefaultPick([M1, M2, M3]), { a: "m1", b: "m2" });
  assert.deepEqual(X.imgDefaultPick([M1]), { a: "m1", b: "" });
  assert.deepEqual(X.imgDefaultPick([]), { a: "", b: "" });
  const d = X.imgDefaultPick([M1, M2]);
  assert.notEqual(d.a, d.b, "never the same model twice");
  assert.deepEqual(X.commonSizes(M1, M2), [256], "only the sizes both models draw");
  assert.deepEqual(X.commonSizes(M1, M3), []);
  assert.deepEqual(X.commonSizes(null, M1), []);
  assert.equal(X.defaultSize(M1, M2), 256, "the default of A is not drawn by B: the first common size");
  assert.equal(X.defaultSize(M2, M1), 256);
  assert.equal(X.defaultSize(M1, M("m4", { sizes: [512, 256] })), 512, "the default of A when B draws it too");
  assert.equal(X.defaultSize(M1, M3), 0);
}

function fieldsScenario(X) {
  assert.deepEqual(X.readSteps("", M1, 50), { ok: true, steps: 2, max: 4 }, "empty = the steps of the model");
  assert.deepEqual(X.readSteps("3", M1, 50), { ok: true, steps: 3, max: 4 });
  assert.equal(X.readSteps("5", M1, 50).ok, false, "more than the model is meant for");
  assert.equal(X.readSteps("0", M1, 50).ok, false);
  assert.equal(X.readSteps("1.5", M1, 50).ok, false);
  assert.equal(X.readSteps("abc", M1, 50).ok, false);
  assert.equal(X.readSteps("-1", M1, 50).ok, false);
  assert.equal(X.readSteps("60", M("big", { max_steps: 80 }), 50).ok, false, "never above the hard limit of the server");
  assert.deepEqual(X.readSeed("", 9007199254740991), { ok: true, seed: null }, "empty = random");
  assert.deepEqual(X.readSeed("42", 9007199254740991), { ok: true, seed: 42 });
  assert.equal(X.readSeed("-3", 9007199254740991).ok, false);
  assert.equal(X.readSeed("4x", 9007199254740991).ok, false);
  assert.equal(X.readSeed("9007199254740992", 9007199254740991).ok, false);
  assert.equal(X.readSeed("12345678901234567", 9007199254740991).ok, false, "17 digits");
}

function whyScenario(X) {
  const ok = { cat: { ready: true, models: [M1, M2] }, a: "m1", b: "m2", prompt: "a cat", running: false };
  assert.equal(X.whyNotStartImg(ok), "");
  const w = (o) => X.whyNotStartImg(Object.assign({}, ok, o));
  assert.equal(w({ cat: null }), "cmp_img_why_loading");
  assert.equal(w({ cat: { ready: false, models: [M1, M2] } }), "cmp_img_why_not_ready");
  assert.equal(w({ running: true }), "cmp_img_why_busy");
  assert.equal(w({ cat: { ready: true, models: [M1] } }), "cmp_img_why_models");
  assert.equal(w({ b: "" }), "cmp_img_why_pick");
  assert.equal(w({ b: "zzz" }), "cmp_img_why_pick");
  assert.equal(w({ b: "m1" }), "cmp_img_why_same");
  assert.equal(w({ prompt: "  \n " }), "cmp_img_why_prompt");
  assert.equal(w({ prompt: undefined }), "cmp_img_why_prompt");
  assert.equal(w({ cat: { ready: true, models: [M1, M3] }, b: "m3" }), "cmp_img_why_size");
  assert.equal(w({ cat: { ready: true, models: [M1, M("big", { fit: { verdict: "no_fit" } })] }, b: "big" }), "cmp_img_why_ram");
  assert.equal(w({ cat: { ready: true, models: [M1, M("tight", { fit: { verdict: "tight" } })] }, b: "tight" }), "", "a tight fit can start (the server decides)");
}

function metricsScenario(X) {
  const m = X.imgMetrics({ status: "done", total_ms: 4200, size: 256, steps: 2, seed: 42 });
  assert.deepEqual(m.map((x) => x.key), ["cmp_img_m_time", "cmp_img_m_size", "cmp_img_m_steps", "cmp_img_m_seed"]);
  assert.equal(m[0].vars.v, "4.2 s");
  assert.deepEqual([m[1].vars.n, m[2].vars.n, m[3].vars.n], [256, 2, 42]);
  assert.deepEqual(X.imgMetrics({ status: "running", total_ms: null, size: 256, steps: 2, seed: 7 }).map((x) => x.key), ["cmp_img_m_size", "cmp_img_m_steps", "cmp_img_m_seed"], "no time before the picture is over");
  assert.deepEqual(X.imgMetrics({ status: "failed", total_ms: null, size: null, steps: null, seed: null }), []);
  const v = (a, b, st) => ({ status: st || "done", sides: [{ name: "A", status: "done", total_ms: a }, { name: "B", status: "done", total_ms: b }] });
  assert.deepEqual(X.imgSpeedNote(v(10000, 5000)), { key: "cmp_img_faster", vars: { name: "B", x: "2.0" } });
  assert.deepEqual(X.imgSpeedNote(v(3000, 9000)), { key: "cmp_img_faster", vars: { name: "A", x: "3.0" } });
  assert.equal(X.imgSpeedNote(v(1000, 1050)).key, "cmp_img_similar");
  assert.equal(X.imgSpeedNote(v(1000, 5000, "running")), null, "no verdict while it runs");
  const f = v(1000, 5000); f.sides[1].status = "failed";
  assert.equal(X.imgSpeedNote(f), null, "no verdict when a picture failed");
  assert.equal(X.imgSpeedNote(null), null);
  assert.deepEqual(X.imgStage({ stage: "unet", step: 1, steps: 4 }), { key: "img_stage_unet", vars: { step: 2, steps: 4 } });
  assert.deepEqual(X.imgStage({ stage: "unet", step: 4, steps: 4 }), { key: "img_stage_unet", vars: { step: 4, steps: 4 } }, "never step 5 of 4");
  assert.equal(X.imgStage({ stage: "vae" }).key, "img_stage_vae");
  assert.equal(X.imgStage({ stage: "text" }).key, "img_stage_text");
  assert.equal(X.imgFileName({ model: "sdxs-512", seed: 42 }), "buriti-compare-sdxs-512-42.png");
  assert.equal(X.imgFileName({ model: "a/b c", seed: 0 }), "buriti-compare-a-b-c-0.png", "no path characters in a file name; seed 0 is a seed");
}

const run = (o) => Object.assign({ run: 1, status: "running", current: 0, size: 256, seed: 1, decoder: "fast", sides: [{ name: "A", status: "running" }, { name: "B", status: "pending" }] }, o);
function announceScenario(X) {
  assert.equal(X.imgAnnounceFor(null, null), null);
  assert.equal(X.imgAnnounceFor(null, run()).key, "cmp_img_a_start");
  assert.equal(X.imgAnnounceFor(run(), run()), null, "a poll that changed nothing never speaks");
  const second = run({ current: 1, sides: [{ name: "A", status: "done" }, { name: "B", status: "running" }] });
  const a = X.imgAnnounceFor(run(), second);
  assert.deepEqual([a.key, a.vars.n, a.vars.name], ["cmp_img_a_drawing", 2, "B"]);
  assert.equal(X.imgAnnounceFor(second, second), null, "drawing is said once");
  const done = run({ status: "done", current: 1, sides: [{ name: "A", status: "done" }, { name: "B", status: "done" }] });
  assert.equal(X.imgAnnounceFor(second, done).key, "cmp_img_a_done");
  assert.equal(X.imgAnnounceFor(done, done), null, "a finished comparison is not announced again on every poll");
  assert.equal(X.imgAnnounceFor(second, Object.assign({}, done, { status: "failed" })).key, "cmp_img_a_failed");
  assert.equal(X.imgAnnounceFor(second, Object.assign({}, done, { status: "cancelled" })).key, "cmp_img_a_cancelled");
  assert.equal(X.imgAnnounceFor(done, run({ run: 2 })).key, "cmp_img_a_start", "a new run is announced");
}

function sigScenario(X) {
  const base = run({ sides: [{ name: "A", status: "running", step: 0, steps: 2, stage: "text" }, { name: "B", status: "pending" }] });
  assert.equal(X.imgViewSig(base), X.imgViewSig(JSON.parse(JSON.stringify(base))));
  const stepped = JSON.parse(JSON.stringify(base)); stepped.sides[0].step = 1; stepped.sides[0].stage = "unet";
  assert.equal(X.imgViewSig(base), X.imgViewSig(stepped), "the step is written in place: it does not rebuild the cards");
  const changed = JSON.parse(JSON.stringify(base)); changed.sides[0].status = "done"; changed.sides[0].total_ms = 5;
  assert.notEqual(X.imgViewSig(base), X.imgViewSig(changed));
  const r2 = JSON.parse(JSON.stringify(base)); r2.run = 2;
  assert.notEqual(X.imgViewSig(base), X.imgViewSig(r2));
  assert.equal(X.imgViewSig(null), "");
}

function tabKeysScenario(X) {
  assert.equal(X.tabNav("ArrowRight", 0, 2, false), 1);
  assert.equal(X.tabNav("ArrowLeft", 1, 2, false), 0);
  assert.equal(X.tabNav("ArrowRight", 1, 2, false), 1, "no wrap, like the tabs of Models");
  assert.equal(X.tabNav("ArrowLeft", 0, 2, false), 0);
  assert.equal(X.tabNav("ArrowRight", 0, 2, true), 0, "right-to-left languages swap the arrows");
  assert.equal(X.tabNav("ArrowLeft", 0, 2, true), 1);
  assert.equal(X.tabNav("Home", 1, 2, false), 0);
  assert.equal(X.tabNav("End", 0, 2, false), 1);
  assert.equal(X.tabNav("Tab", 0, 2, false), -1, "other keys are not ours");
  assert.equal(X.tabNav("a", 0, 2, false), -1);
}

test("the two models and the sizes the tab starts with", () => defaultsScenario(L));
test("the steps and seed fields", () => fieldsScenario(L));
test("the Compare button says why it is off", () => whyScenario(L));
test("the lines under a picture and the speed note", () => metricsScenario(L));
test("progress is announced once per change, never per poll", () => announceScenario(L));
test("the cards are rebuilt only when something changed", () => sigScenario(L));
test("the keys of the tabs", () => tabKeysScenario(L));

// ------------------------------------------------------------------------------------------------ 2. the screen with a fake server
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.listeners = {};
    this.className = ""; this.value = ""; this.checked = false; this.disabled = false; this.style = {};
    this.onclick = null; this.onchange = null; this.oninput = null; this.rebuilt = 0;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in compare.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.rebuilt++; this.append(...ns); }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  dispatch(t, ev) { for (const f of this.listeners[t] || []) f(ev); }
  focus() { this.ownerDoc.active = this; }
  scrollIntoView(o) { (this.ownerDoc.scrolled = this.ownerDoc.scrolled || []).push({ id: this.id, o }); }
  click() { const ev = { prevented: false, preventDefault() { this.prevented = true; } }; if (this.onclick) this.onclick(ev); this.dispatch("click", ev); return ev; }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  find(pred) { let r = null; this.walk((n) => { if (!r && pred(n)) r = n; }); return r; }
  all(pred) { const r = []; this.walk((n) => { if (pred(n)) r.push(n); }); return r; }
}
function makeDoc() {
  const doc = { active: null, documentElement: { dir: "" } };
  doc.createElement = (tag) => { const e = new El(tag); e.ownerDoc = doc; return e; };
  doc.createTextNode = (s) => new Text(s);
  doc.body = doc.createElement("body");
  doc.head = doc.createElement("head");
  doc.getElementById = (id) => doc.body.find((n) => n.id === id) || doc.head.find((n) => n.id === id);
  return doc;
}
function cut(re, what) { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; }
const PAGE_FUNCS = [
  cut(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  cut(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  cut(/^const post = [^\r\n]*/m, "post()"),
].join("\n");

const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 10) { for (let i = 0; i < n; i++) await tick(); }
const coded = (code, en, args) => JSON.stringify({ code, args: args || [], en });
const side = (m, o) => Object.assign({ model: m, name: "Model " + m, status: "pending", stage: "text", step: 0, steps: 2, seed: 42, size: 256, guidance: 0, error: null, total_ms: null, png_bytes: null }, o || {});
const view = (o) => Object.assign({ run: 1, status: "running", current: 0, sides: [side("m1", { status: "running" }), side("m2")], size: 256, seed: 42, decoder: "fast", prompt_chars: 5 }, o || {});

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const screen = doc.createElement("div"); screen.setAttribute("id", "cmp-screen"); doc.body.append(screen);
  const tCmp = doc.createElement("button"); tCmp.setAttribute("id", "t-cmp"); doc.body.append(tCmp);
  const tModels = doc.createElement("button"); tModels.setAttribute("id", "t-models"); let modelsClicks = 0; tModels.onclick = () => { modelsClicks++; }; doc.body.append(tModels);
  const S = { calls: [], notice_ack: true, models: [M1, M2, M3], ready: true, run: null, runError: null, textRun: null, picBytes: 0 };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0;
  const announced = [], missing = new Set(), anchors = [], created = [], revoked = [];
  const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)), blob: async () => ({ size: 5, type: "image/png" }) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (p === "/compare/models") return resp(200, { models: ["a.gguf", "b.gguf"], loaded: "", limits: {}, running: false });
    if (p === "/compare/run") { if (method === "POST") { S.textRun = { run: 1, status: "running", current: 0, restore: "pending", sides: [{ model: "a.gguf", status: "loading" }, { model: "b.gguf", status: "pending" }] }; return resp(200, { run: S.textRun }); } return resp(200, { run: S.textRun }); }
    if (p === "/compare/images/models") return resp(200, { models: S.models, ready: S.ready, running: false, notice_ack: S.notice_ack, limits: { prompt_max: 4000, steps_max: 50, seed_max: 9007199254740991 } });
    if (p === "/compare/images/run") {
      if (method === "POST") { if (S.runError) return resp(400, S.runError); S.run = S.nextRun ? S.nextRun() : view(); return resp(200, { run: S.run }); }
      return resp(200, { run: S.run });
    }
    if (p === "/compare/images/run/cancel") { if (S.run) S.run = Object.assign({}, S.run, { status: "cancelled" }); return resp(200, { run: S.run }); }
    if (p.startsWith("/compare/images/picture")) return resp(200, "png");
    if (p === "/imagegen/notice") { S.notice_ack = true; return resp(200, { ok: true }); }
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console, LANG: "en",
    t: (k) => { if (!(k in KEYS)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => { try { const o = JSON.parse(m); if (o && o.en) return o.en; } catch (e) { /* plain text */ } return String(m); },
    announce: (m) => announced.push(m),
    setTimeout: (f, ms) => { timers.push({ id: ++tid, f, ms }); return tid; },
    clearTimeout: (id) => { const i = timers.findIndex((x) => x.id === id); if (i >= 0) timers.splice(i, 1); },
    URL: { createObjectURL: (b) => { created.push(b); return "blob:" + created.length; }, revokeObjectURL: (u) => revoked.push(u) },
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp, Infinity, isFinite,
  };
  ctx.window = ctx;
  ctx.evalsOpen = () => { ctx.ownOpened = true; }; // web/evals.js, tested in evals.test.js
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  const origAppend = doc.body.append.bind(doc.body);
  doc.body.append = (...ns) => { for (const n of ns) if (n.tag === "a") anchors.push(n); origAppend(...ns); };
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, anchors, created, revoked, screen, tCmp, modelsClicks: () => modelsClicks,
    $: (id) => doc.getElementById(id),
    calls: (prefix) => S.calls.filter((c) => c.path.startsWith(prefix)),
    async advance() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async click(id) { const e = page.$(id); assert.ok(e, "no element " + id); const ev = e.click(); await settle(); return ev; },
    async type(id, v) { const e = page.$(id); assert.ok(e, "no element " + id); e.value = v; if (e.oninput) e.oninput(); await settle(2); },
    async key(key) { const ev = { key, prevented: false, preventDefault() { this.prevented = true; } }; page.$("cmp-tablist").dispatch("keydown", ev); await settle(); return ev; },
    async open() { tCmp.click(); await settle(); },
    selected: () => page.$("cmp-tablist").all((n) => n.tag === "button").filter((b) => b.getAttribute("aria-selected") === "true").map((b) => b.id),
  };
  return page;
}

async function tabsScenario(src) {
  const p = boot(src);
  await p.open();
  const tl = p.$("cmp-tablist");
  assert.ok(tl && tl.getAttribute("role") === "tablist", "a tablist");
  assert.ok(tl.getAttribute("aria-label"), "the tablist has a name");
  const tabs = tl.all((n) => n.tag === "button");
  assert.deepEqual(tabs.map((b) => b.getAttribute("role")), ["tab", "tab", "tab", "tab"]);
  assert.deepEqual(tabs.map((b) => b.id), ["cmp-tab-text", "cmp-tab-img", "cmp-tab-vid", "cmp-tab-own"]);
  assert.deepEqual(tabs.map((b) => b.getAttribute("type")), ["button", "button", "button", "button"], "real buttons");
  assert.deepEqual(p.selected(), ["cmp-tab-text"], "the first tab is the text comparison that exists today");
  assert.deepEqual(tabs.map((b) => b.getAttribute("tabindex")), ["0", "-1", "-1", "-1"], "one tab stop");
  const tx = p.$("cmp-panel-text"), im = p.$("cmp-panel-img");
  assert.equal(tx.getAttribute("role"), "tabpanel");
  assert.equal(tx.getAttribute("aria-labelledby"), "cmp-tab-text");
  assert.equal(im.getAttribute("aria-labelledby"), "cmp-tab-img");
  assert.equal(tabs[0].getAttribute("aria-controls"), "cmp-panel-text");
  assert.equal(tabs[1].getAttribute("aria-controls"), "cmp-panel-img");
  assert.equal(tx.hidden, false); assert.equal(im.hidden, true);
  assert.ok(p.$("cmp-start"), "the text tab is the one that exists today");
  assert.equal(p.calls("/compare/images").length, 0, "the images tab loads only when it is opened");
  // arrows, End, Home move the selection and the focus
  let ev = await p.key("ArrowRight");
  assert.equal(ev.prevented, true);
  assert.deepEqual(p.selected(), ["cmp-tab-img"]);
  assert.equal(tx.hidden, true); assert.equal(im.hidden, false);
  assert.equal(p.doc.active.id, "cmp-tab-img", "the focus follows the key");
  assert.deepEqual(tabs.map((b) => b.getAttribute("tabindex")), ["-1", "0", "-1", "-1"]);
  assert.ok(p.calls("/compare/images/models").length >= 1, "opening the tab loads the models");
  await p.key("Home");
  assert.deepEqual(p.selected(), ["cmp-tab-text"]); assert.equal(p.doc.active.id, "cmp-tab-text");
  assert.equal(tx.hidden, false); assert.equal(im.hidden, true);
  await p.key("End");
  assert.deepEqual(p.selected(), ["cmp-tab-own"], "End goes to the last tab (My questions)");
  await p.key("ArrowLeft");
  await p.key("ArrowLeft");
  assert.deepEqual(p.selected(), ["cmp-tab-img"]);
  ev = await p.key("Tab");
  assert.equal(ev.prevented, false, "other keys are left alone");
  // a click works too
  p.$("cmp-tab-text").click(); await settle();
  assert.deepEqual(p.selected(), ["cmp-tab-text"]);
  p.$("cmp-tab-img").click(); await settle();
  assert.deepEqual(p.selected(), ["cmp-tab-img"]);
  // right-to-left: the arrows are swapped
  p.doc.documentElement.dir = "rtl";
  await p.key("ArrowLeft");
  assert.deepEqual(p.selected(), ["cmp-tab-vid"], "ArrowLeft goes forward in rtl");
  await p.key("ArrowRight");
  await p.key("ArrowRight");
  assert.deepEqual(p.selected(), ["cmp-tab-text"]);
  assert.deepEqual([...p.missing], [], "every text exists");
}

async function textTabScenario(src) {
  const p = boot(src);
  await p.open();
  assert.ok(p.$("cmp-a") && p.$("cmp-b"), "the two selects of the text tab");
  const inside = (el, id) => { for (let n = el; n; n = n.parent) if (n.id === id) return true; return false; };
  assert.ok(inside(p.$("cmp-start"), "cmp-panel-text"), "the text form is in the panel of the first tab");
  assert.ok(p.$("cmp-tablist"), "and the tabs are still there");
  assert.equal(p.$("cmp-start").getAttribute("aria-disabled"), "true", "no question yet");
  await p.type("cmp-prompt", "Why is the sky blue?");
  assert.equal(p.$("cmp-start").getAttribute("aria-disabled"), "false");
  await p.click("cmp-start");
  const c = p.calls("/compare/run").filter((x) => x.method === "POST");
  assert.equal(c.length, 1);
  assert.deepEqual([c[0].body.model_a, c[0].body.model_b, c[0].body.prompt], ["a.gguf", "b.gguf", "Why is the sky blue?"]);
  assert.equal(p.calls("/compare/images").length, 0, "the text comparison does not touch the image routes");
  assert.ok(p.announced.length >= 1);
}

async function imagesScenario(src) {
  const p = boot(src, { server: { notice_ack: false } });
  await p.open();
  p.$("cmp-tab-img").click(); await settle();
  // the form: the two first models, the sizes both draw, the steps of each model
  const a = p.$("cmp-img-a"), b = p.$("cmp-img-b");
  assert.deepEqual([a.value, b.value], ["m1", "m2"]);
  assert.deepEqual(a.children.map((o) => o.getAttribute("value")), ["m1", "m2", "m3"], "only installed models: the list the server gave");
  assert.deepEqual(p.$("cmp-img-size").children.map((o) => o.getAttribute("value")), ["256"], "only the sizes both models draw");
  assert.deepEqual([p.$("cmp-img-steps-a").value, p.$("cmp-img-steps-b").value], ["2", "1"], "the steps of each model");
  assert.ok(p.$("cmp-img-steps-a").parent.children[0].textContent === "Steps for Model A" && p.$("cmp-img-steps-b").parent.children[0].textContent === "Steps for Model B", "short labels: the model names are long and broke the line");
  assert.equal(p.$("cmp-img-decoder-wrap").hidden, true, "no decoder choice when neither model ships the small decoder");
  assert.equal(p.$("cmp-img-start").getAttribute("aria-disabled"), "true");
  assert.equal(p.$("cmp-img-why").textContent, KEYS.cmp_img_why_prompt || "Describe what both models should draw.");
  await p.type("cmp-img-prompt", "a red house on a green hill");
  assert.equal(p.$("cmp-img-start").getAttribute("aria-disabled"), "false");
  assert.equal(p.$("cmp-img-why").textContent, "");
  // a model change: the sizes and the untouched steps follow it; a steps field the person typed is kept
  await p.type("cmp-img-steps-b", "3");
  b.value = "m3"; b.onchange(); await settle(2);
  assert.equal(p.$("cmp-img-start").getAttribute("aria-disabled"), "true", "m1 and m3 draw no common size");
  assert.equal(p.$("cmp-img-why").textContent, KEYS.cmp_img_why_size);
  b.value = "m2"; b.onchange(); await settle(2);
  assert.equal(p.$("cmp-img-steps-b").value, "1", "a new model brings its own steps");
  await p.type("cmp-img-seed", "42");
  // the notice comes first, once per device (a bad field is typed first: "Understood" must go on with the click by itself, so the refusal below proves it)
  await p.type("cmp-img-steps-a", "9");
  await p.click("cmp-img-start");
  assert.equal(p.calls("/compare/images/run").filter((c) => c.method === "POST").length, 0, "nothing starts before the notice is read");
  assert.equal(p.$("cmp-img-notice").hidden, false);
  assert.ok(p.announced.some((m) => m.includes(KEYS.img_notice_title)));
  assert.equal(p.doc.active.id, "cmp-img-notice-ok");
  await p.click("cmp-img-notice-ok");
  assert.equal(p.calls("/imagegen/notice").length, 1, "the same flag as Create image");
  assert.equal(p.$("cmp-img-notice").hidden, true);
  assert.ok(p.announced.includes(KEYS.img_notice_done));
  // a bad field is refused on the page, with NO second click on Compare after "Understood"
  assert.equal(p.calls("/compare/images/run").filter((c) => c.method === "POST").length, 0);
  assert.equal(p.$("cmp-img-err").hidden, false);
  assert.ok(p.$("cmp-img-err").textContent.includes("1 to 4"));
  await p.type("cmp-img-steps-a", "2");
  await p.type("cmp-img-seed", "4x");
  await p.click("cmp-img-start");
  assert.equal(p.$("cmp-img-err").textContent, KEYS.img_err_seed);
  await p.type("cmp-img-seed", "42");
  // the request: the same seed and size for both, the steps of each, the prompt trimmed
  p.announced.length = 0;
  await p.click("cmp-img-start");
  assert.ok((p.doc.scrolled || []).length >= 1, "after Compare the page goes down to the results that appeared below the form");
  const posts = p.calls("/compare/images/run").filter((c) => c.method === "POST");
  assert.equal(posts.length, 1, "started once");
  assert.deepEqual(posts[0].body, { model_a: "m1", model_b: "m2", prompt: "a red house on a green hill", size: 256, steps_a: 2, steps_b: 1, seed: 42 });
  assert.equal(p.$("cmp-img-err").hidden, true);
  assert.equal(p.$("cmp-img-cancel").hidden, false);
  assert.ok(p.$("cmp-img-prompt").disabled && p.$("cmp-img-a").disabled, "the form is locked while it runs");
  assert.deepEqual(p.announced, [KEYS.cmp_img_a_start]);
  // a poll with a new step: written in place, the cards are not rebuilt and nothing is said again
  const res = p.$("cmp-img-results");
  const rebuilt = res.rebuilt;
  p.S.run = view({ sides: [side("m1", { status: "running", stage: "unet", step: 1 }), side("m2")] });
  await p.advance();
  assert.equal(p.$("cmp-img-prog-0").textContent, "Drawing step 2 of 2…");
  assert.equal(res.rebuilt, rebuilt, "the cards were not rebuilt");
  assert.deepEqual(p.announced, [KEYS.cmp_img_a_start], "no new announcement for a new step");
  // the first picture is done, the second one starts
  p.S.run = view({ current: 1, sides: [side("m1", { status: "done", total_ms: 4000, png_bytes: 900, stage: "vae", step: 2 }), side("m2", { status: "running" })] });
  await p.advance();
  assert.ok(p.announced.includes("Model 2, Model m2, is drawing."));
  assert.equal(p.calls("/compare/images/picture").length, 1, "the picture of A is fetched as soon as it is done");
  assert.ok(p.$("cmp-img-save-0"), "Save for the first picture, before the second one is done");
  assert.equal(p.$("cmp-img-save-1"), null);
  // both done
  p.S.run = view({ status: "done", current: 1, sides: [side("m1", { status: "done", total_ms: 4000, png_bytes: 900 }), side("m2", { status: "done", total_ms: 2000, png_bytes: 800, steps: 1 })] });
  await p.advance();
  await settle();
  assert.deepEqual(p.calls("/compare/images/picture").map((c) => c.path), ["/compare/images/picture?side=0", "/compare/images/picture?side=1"], "each picture is fetched ONCE");
  await p.advance(); await settle();
  assert.equal(p.calls("/compare/images/picture").length, 2, "polling again fetches nothing more");
  const imgs = p.$("cmp-img-results").all((n) => n.tag === "img");
  assert.equal(imgs.length, 2);
  assert.deepEqual(imgs.map((i) => i.getAttribute("src")), ["blob:1", "blob:2"]);
  assert.ok(imgs.every((i) => i.getAttribute("alt")), "alt text on both pictures");
  const text = p.$("cmp-img-results").textContent;
  for (const s of ["4.0 s", "2.0 s", "256 x 256 pixels", "Steps: 2", "Steps: 1", "Seed: 42"]) assert.ok(text.includes(s), s + " in " + text);
  assert.ok(p.$("cmp-img-speed-note").textContent.includes("Model m2 was about 2.0 times faster"));
  assert.ok(p.$("cmp-img-note").textContent.includes("seed 42"));
  assert.equal(p.$("cmp-img-cancel").hidden, true);
  assert.equal(p.$("cmp-img-prompt").disabled, false, "the form is free again");
  assert.ok(p.announced.includes(KEYS.cmp_img_a_done));
  assert.equal(p.announced.filter((m) => m === KEYS.cmp_img_a_done).length, 1);
  // Save: a download of the blob URL with a name that says the model and the seed; nothing is sent to the server
  const before = p.S.calls.length;
  await p.click("cmp-img-save-1");
  assert.equal(p.anchors.length, 1);
  assert.equal(p.anchors[0].getAttribute("download"), "buriti-compare-m2-42.png");
  assert.equal(p.anchors[0].getAttribute("href"), "blob:2");
  assert.equal(p.S.calls.length, before, "Save is a browser download, not a request");
  assert.equal(p.announced[p.announced.length - 1], KEYS.img_saved);
  assert.ok(p.$("cmp-img-save-0").getAttribute("aria-label").includes("Model m1"), "each Save button names its model");
  // use the seed again
  await p.type("cmp-img-seed", "");
  await p.click("cmp-img-use-seed");
  assert.equal(p.$("cmp-img-seed").value, "42");
  // a new comparison frees the old pictures
  p.S.nextRun = () => view({ run: 2 });
  p.S.run = null;
  await p.click("cmp-img-start");
  assert.deepEqual(p.revoked.sort(), ["blob:1", "blob:2"], "the old pictures are freed when a new comparison starts");
  assert.equal(p.$("cmp-img-results").all((n) => n.tag === "img").length, 0);
  // a refusal of the server reaches the screen in English (coded message)
  p.S.run = view({ run: 2, status: "cancelled", sides: [side("m1", { status: "cancelled" }), side("m2", { status: "cancelled" })] });
  await p.advance();
  p.S.runError = coded("err_cmp_img_ram", "Not enough free memory for Model m2: it needs about 4 GB and 1 GB can be used now. Close other programs and try again.", ["Model m2", "4 GB", "1 GB"]);
  await p.click("cmp-img-start");
  assert.ok(p.$("cmp-img-err").textContent.startsWith("Not enough free memory for Model m2"));
  assert.equal(p.$("cmp-img-err").hidden, false);
  // the server says the notice was not read (another browser): the notice is shown again
  p.S.runError = coded("err_cmp_img_notice", "Read the notice about what Buriti does not draw before the first picture.");
  await p.click("cmp-img-start");
  assert.equal(p.$("cmp-img-notice").hidden, false);
  assert.deepEqual([...p.missing], [], "every text exists: " + [...p.missing]);
}

async function fewScenario(src) {
  const p = boot(src, { server: { models: [M1] } });
  await p.open();
  p.$("cmp-tab-img").click(); await settle();
  assert.ok(p.$("cmp-img-few"), "one image model: the screen says so");
  assert.equal(p.$("cmp-img-start"), null);
  await p.click("cmp-img-go-models");
  assert.equal(p.modelsClicks(), 1, "the button goes to Models");
  const q = boot(src, { server: { ready: false } });
  await q.open();
  q.$("cmp-tab-img").click(); await settle();
  assert.ok(q.$("cmp-img-notready"), "an engine that is not in this build is said, not hidden");
}

test("the two tabs: roles, the first is the text comparison, arrows Home End and the focus", () => tabsScenario(SRC));
test("the text tab still works inside its tab", () => textTabScenario(SRC));
test("the images tab: form, notice, request, polling, pictures, Save, a new run, refusals", () => imagesScenario(SRC));
test("the images tab with one model or without an engine", () => fewScenario(SRC));

// ------------------------------------------------------------------------------------------------ planted bugs: each must break a scenario
const PLANTS = [
  ["the second model may equal the first", `b: ids.find((x) => x !== ids[0]) || ""`, `b: ids[0] || ""`, (X) => defaultsScenario(X)],
  ["a size only one model draws is offered", `return (ma.sizes || []).filter((s) => (mb.sizes || []).includes(s));`, `return ma.sizes || [];`, (X) => defaultsScenario(X)],
  ["the default size ignores the other model", `return c.includes(ma.default_size) ? ma.default_size : c[0];`, `return ma.default_size;`, (X) => defaultsScenario(X)],
  ["steps above the model limit", `Number(t) > max) return { ok: false, max };`, `Number(t) > 999) return { ok: false, max };`, (X) => fieldsScenario(X)],
  ["empty steps is not the default", `if (!t) return { ok: true, steps: (model && model.steps) || 1, max };`, `if (!t) return { ok: true, steps: 1, max };`, (X) => fieldsScenario(X)],
  ["a negative seed is accepted", `if (!/^\\d{1,16}$/.test(t) || Number(t) > (max || IMG_LIMITS.seed_max)) return { ok: false };`, `if (Number(t) > (max || IMG_LIMITS.seed_max)) return { ok: false };`, (X) => fieldsScenario(X)],
  ["an empty prompt can start", `if (!String(st.prompt || "").trim()) return "cmp_img_why_prompt";`, ``, (X) => whyScenario(X)],
  ["two models with no common size can start", `if (!commonSizes(ma, mb).length) return "cmp_img_why_size";`, ``, (X) => whyScenario(X)],
  ["a model that does not fit can start", `if ([ma, mb].some((m) => m.fit && m.fit.verdict === "no_fit" && !m.can_free)) return "cmp_img_why_ram";`, ``, (X) => whyScenario(X)],
  ["unloading the chat model does not help to start", `&& !m.can_free)) return "cmp_img_why_ram";`, `)) return "cmp_img_why_ram";`, (X) => memoryScenario(X)],
  ["load and draw time are one line", `s.load_ms != null && s.draw_ms != null`, `false`, (X) => memoryScenario(X)],
  ["the speed counts the load time", `const draw = a.draw_ms > 0 && b.draw_ms > 0;`, `const draw = false;`, (X) => memoryScenario(X)],
  ["the unload is said on every poll", `&& !(prev && prev.run === next.run && prev.chat_unloaded));`, `);`, (X) => memoryScenario(X)],
  ["the unload does not repaint", `v.decoder, !!v.chat_unloaded]`, `v.decoder]`, (X) => memoryScenario(X)],
  ["the same model twice can start", `if (st.a === st.b) return "cmp_img_why_same";`, ``, (X) => whyScenario(X)],
  ["a time before the picture is over", `if (s.total_ms != null) out.push({ key: "cmp_img_m_time"`, `if (true) out.push({ key: "cmp_img_m_time"`, (X) => metricsScenario(X)],
  ["a verdict when a picture failed", `a.status !== "done" || b.status !== "done" || `, ``, (X) => metricsScenario(X)],
  ["step 5 of 4", `Math.min((s.step || 0) + 1, s.steps || 1)`, `(s.step || 0) + 1`, (X) => metricsScenario(X)],
  ["a path character in the file name", `.replace(/[^A-Za-z0-9._-]+/g, "-")`, ``, (X) => metricsScenario(X)],
  ["a finished comparison is announced on every poll", `if (!fresh && prev.status === next.status) return null;\n    if (next.status === "done") return { key: "cmp_img_a_done"`, `if (next.status === "done") return { key: "cmp_img_a_done"`, (X) => announceScenario(X)],
  ["the second model is not announced", `if (prev.current !== next.current || (pc && cur && pc.status !== cur.status)) {`, `if (false) {`, (X) => announceScenario(X)],
  ["the step is part of the signature", `[s.status, s.error || "", s.total_ms, s.png_bytes, s.steps].join(",")`, `[s.status, s.error || "", s.total_ms, s.png_bytes, s.steps, s.step].join(",")`, (X) => sigScenario(X)],
  ["End does not go to the last tab", `if (key === "End") return n - 1;`, ``, (X) => tabKeysScenario(X)],
  ["right-to-left does not swap the arrows", `(key === "ArrowRight") !== !!rtl`, `(key === "ArrowRight")`, (X) => tabKeysScenario(X)],
];
// A27-E7: the chat model unloaded for memory, and the load time apart from the draw time
function memoryScenario(X) {
  const big = M("big", { fit: { verdict: "no_fit" }, can_free: true });
  assert.equal(X.whyNotStartImg({ cat: { ready: true, models: [M1, big] }, a: "m1", b: "big", prompt: "x", running: false }), "", "can start: the chat model will be unloaded");
  const s = { status: "done", total_ms: 9000, load_ms: 5000, draw_ms: 4000, size: 256, steps: 2, seed: 1 };
  assert.deepEqual(X.imgMetrics(s).slice(0, 2), [{ key: "cmp_img_m_load", vars: { v: X.fmtMs(5000) } }, { key: "cmp_img_m_draw", vars: { v: X.fmtMs(4000) } }]);
  assert.equal(X.imgMetrics(Object.assign({}, s, { load_ms: null, draw_ms: null }))[0].key, "cmp_img_m_time");
  const v = (a, b) => ({ status: "done", sides: [Object.assign({ name: "A", status: "done" }, a), Object.assign({ name: "B", status: "done" }, b)] });
  assert.deepEqual(X.imgSpeedNote(v({ total_ms: 9000, draw_ms: 2000 }, { total_ms: 6000, draw_ms: 4000 })), { key: "cmp_img_faster_draw", vars: { name: "A", x: "2.0" } });
  assert.equal(X.imgSpeedNote(v({ total_ms: 9000, draw_ms: null }, { total_ms: 3000, draw_ms: 3000 })).key, "cmp_img_faster");
  const run = { run: 1, status: "running", sides: [] };
  const freed = Object.assign({}, run, { chat_unloaded: true });
  assert.equal(X.imgUnloadedNow(null, freed), true);
  assert.equal(X.imgUnloadedNow(run, freed), true);
  assert.equal(X.imgUnloadedNow(freed, freed), false, "once per run");
  assert.equal(X.imgUnloadedNow(freed, Object.assign({}, freed, { run: 2 })), true);
  assert.equal(X.imgUnloadedNow(null, run), false);
  assert.notEqual(X.imgViewSig(run), X.imgViewSig(freed));
}
test("memory and time: the unload is said once, load and draw apart", () => memoryScenario(loadLogic(SRC)));

for (const [name, from, to, scenario] of PLANTS) {
  test("planted bug is caught: " + name, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = loadLogic(SRC.replace(from, to));
    assert.throws(() => scenario(X), undefined, "the scenario must fail on the mutated copy");
  });
}

// the same, for the behaviour of the screen (async scenarios run on a mutated copy of the whole source)
const SCREEN_PLANTS = [
  ["the notice is skipped", `if (!I.cat.notice_ack) { showImgNotice(); return; }`, ``, imagesScenario],
  ["the seed is not sent", `if (sd.seed != null) body.seed = sd.seed;`, ``, imagesScenario],
  ["the size is not sent", `size: Number(I.size), steps_a`, `steps_a`, imagesScenario],
  ["the steps of model B are the steps of model A", `steps_b: sb.steps`, `steps_b: sa.steps`, imagesScenario],
  ["a picture is fetched on every poll", `if (s.status !== "done" || I.urls[i] || I.fetching[i]) return;`, `if (s.status !== "done") return;`, imagesScenario],
  ["the old pictures are not freed", `if (I.urlRun !== v.run) { revokePics(); I.urlRun = v.run; }`, `if (I.urlRun !== v.run) { I.urlRun = v.run; I.urls = [null, null]; }`, imagesScenario],
  ["the cards are rebuilt on every poll", `if (!force && sig === I.sig) return;`, ``, imagesScenario],
  ["the page asks the server to save", `announce(T("img_saved"));\n  }\n\n  function imgSideCard`, `announce(T("img_saved")); post("/compare/images/save", {}).catch(() => {});\n  }\n\n  function imgSideCard`, imagesScenario],
  ["the saved name has no seed", `return "buriti-compare-" + id + "-" + (side && side.seed != null ? side.seed : "x") + ".png";`, `return "buriti-compare-" + id + ".png";`, imagesScenario],
  ["the form stays open while it runs", `if (e) e.disabled = imgRunning(); }\n  }\n  function showImgErr`, `if (e) e.disabled = false; }\n  }\n  function showImgErr`, imagesScenario],
  ["the hidden panel stays visible", `panelText.hidden = TAB !== "text";`, ``, tabsScenario],
  ["the tab key does not move the focus", `if (focus) ({ text: tabText, own: tabOwn, img: tabImg, vid: tabVid })[name].focus();`, ``, tabsScenario],
  ["both tabs are in the tab order", `b.setAttribute("tabindex", sel ? "0" : "-1");`, `b.setAttribute("tabindex", "0");`, tabsScenario],
  ["the tab is not marked selected", `b.setAttribute("aria-selected", String(sel));`, `b.setAttribute("aria-selected", "false");`, tabsScenario],
  ["the images load before the tab is opened", `    if (TAB === "img") activateImg();\n    if (TAB === "vid") activateVid();\n  }`, `    activateImg();\n    if (TAB === "vid") activateVid();\n  }`, tabsScenario],
  ["the text tab loses its panel", `panelText.replaceChildren(h("h3", { id: "cmp-h", class: "sr" }, T("cmp_title")), form, resultsBox);`, `root.replaceChildren(h("h3", { id: "cmp-h", class: "sr" }, T("cmp_title")), form, resultsBox);`, textTabScenario],
  ["one image model: no message", `h("p", { class: "hint", id: "cmp-img-few", role: "status" }, T("cmp_img_few"))`, `h("p", { class: "hint" })`, fewScenario],
];
for (const [name, from, to, scenario] of SCREEN_PLANTS) {
  test("planted bug is caught (screen): " + name, async () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    await assert.rejects(() => scenario(SRC.replace(from, to)), undefined, "the scenario must fail on the mutated copy");
  });
}

// ------------------------------------------------------------------------------------------------ 4. texts and wiring
test("every text the images tab asks for has an English text, and the placeholders match", () => {
  const used = new Set();
  for (const m of SRC.matchAll(/\bT\("([a-z0-9_]+)"\s*[,)]/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/\bkey: "([a-z0-9_]+)"/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/return "(cmp_img_[a-z0-9_]+)";/g)) used.add(m[1]);
  for (const k of ["pending", "loading", "running", "done", "failed", "cancelled"]) used.add("cmp_st_" + k);
  const img = [...used].filter((k) => k.startsWith("cmp_img_") || k.startsWith("cmp_tab") || k.startsWith("img_"));
  assert.ok(img.length > 40, "found the keys: " + img.length);
  for (const k of img) assert.ok(typeof KEYS[k] === "string" && KEYS[k].length > 0, "missing English text: " + k);
  for (const [k, ph] of [["cmp_img_m_time", "v"], ["cmp_img_m_size", "n"], ["cmp_img_m_steps", "n"], ["cmp_img_m_seed", "n"], ["cmp_img_faster", "name"], ["cmp_img_faster", "x"], ["cmp_img_a_drawing", "n"], ["cmp_img_a_drawing", "name"],
    ["cmp_img_note", "size"], ["cmp_img_note", "seed"], ["cmp_img_note", "decoder"], ["cmp_img_steps_for", "name"], ["cmp_img_err_steps", "name"], ["cmp_img_err_steps", "max"], ["cmp_img_save_for", "name"], ["cmp_img_alt", "name"], ["cmp_img_seed_set", "seed"], ["img_stage_unet", "step"], ["img_stage_unet", "steps"]]) {
    assert.ok(KEYS[k].includes("{" + ph + "}"), `${k} lacks {${ph}}`);
  }
  // no key of this tab is only in NEW-I18N-KEYS.json by accident: the new ones are English-only and flat
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) assert.ok(typeof v === "string" && v.length > 0, k);
});

test("every error code of images.rs has an English text with the same placeholders", () => {
  const codes = new Map();
  for (const m of IMAGES_RS.matchAll(/coded\("(err_[a-z_]+)", &\[([^\]]*)\]/g)) codes.set(m[1], m[2].trim() ? m[2].split(",").length : 0);
  assert.ok(codes.size >= 12, "found the codes: " + [...codes.keys()]);
  for (const [code, n] of codes) {
    assert.ok(typeof KEYS[code] === "string", "missing: " + code);
    for (let i = 0; i < n; i++) assert.ok(KEYS[code].includes("{" + i + "}"), `${code} lacks {${i}}`);
  }
  for (const k of ["err_cmp_img_pick", "err_cmp_img_same", "err_cmp_img_model", "err_cmp_img_size", "err_cmp_img_nosize", "err_cmp_img_steps", "err_cmp_img_notice", "err_cmp_img_busy", "err_cmp_img_owner", "err_cmp_img_ram", "err_cmp_img_timeout", "err_cmp_img_stuck", "err_cmp_img_nopic"]) assert.ok(KEYS[k], k);
});

test("wiring: routes, the owner-only gate, the busy rules of Create image and the delete guard", () => {
  const api = rd("src", "compare", "api.rs");
  assert.ok(api.includes(".merge(super::images::routes())"));
  assert.ok(rd("src", "compare", "mod.rs").includes("pub mod images;"));
  const lan = rd("src", "lan.rs");
  assert.ok(lan.includes('("/api/compare", OWNER)'), "the gate treats every compare route as owner-only (a row of the allow-list table)");
  assert.ok(lan.includes('classify("/api/compare/images/run", &Method::POST), Kind::Manage'));
  const lanTests = rd("src", "lan", "http_tests.rs");
  for (const p of ["/api/compare/images/models", "/api/compare/images/run", "/api/compare/images/run/cancel", "/api/compare/images/picture"]) assert.ok(lanTests.includes(p), "refusal list of the gate tests: " + p);
  for (const r of ['"/compare/images/models"', '"/compare/images/run"', '"/compare/images/run/cancel"', '"/compare/images/picture"']) assert.ok(IMAGES_RS.includes(r), r);
  const ig = rd("src", "imagegen", "api.rs");
  assert.ok(ig.includes("crate::compare::images::blocks_others(st.port)"), "Create image waits for a comparison");
  assert.ok(ig.includes("crate::compare::images::uses_model(e.id)"), "a model in use is not deleted");
  assert.ok(ig.includes("pub fn is_busy(port: u16)") && ig.includes("pub fn random_seed()"));
  // the image routes do not use the job system of Create image (its recipe would be stored)
  assert.ok(!/gallery\.record|\.record\(/.test(IMAGES_RS.replace(/\/\/[^\n]*/g, "")), "nothing is recorded in the picture list");
  assert.ok(IMAGES_RS.includes("imagegen::api::parse") || /igapi::parse\(/.test(IMAGES_RS), "the prompt goes through the checks and the blocklist of Create image");
  assert.ok(/notice_read\(&st, &headers\)/.test(IMAGES_RS), "the notice is enforced by the server");
  assert.ok(!SRC.includes('"/compare/images/save"'), "there is no save route: Save is a browser download");
});

test("every planted bug of the Rust side is in the code and in the list of the tests", () => {
  const unit = rd("src", "compare", "images_tests.rs");
  for (let n = 1; n <= 20; n++) {
    assert.ok(new RegExp("plant\\(" + n + "\\)").test(IMAGES_RS), "plant " + n + " is in images.rs");
    assert.ok(new RegExp("^//!\\s+" + n + " ", "m").test(unit), "plant " + n + " is listed with its test in images_tests.rs");
  }
  assert.equal((IMAGES_RS.match(/std::env::var\("BURITI_PLANT_A20_CMPIMG"\)/g) || []).length, 1, "one variable");
});

test("accessibility rules of the project in the page source", () => {
  assert.ok(!/<div[^>]*onclick/.test(SRC) && !SRC.includes('h("div", { class: "btn'), "controls are buttons");
  assert.ok(!SRC.includes("innerHTML") && !SRC.includes("insertAdjacentHTML"), "no HTML is built from text");
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  assert.ok(/role: "tablist"/.test(SRC) && /role: "tab"/.test(SRC) && /role: "tabpanel"/.test(SRC), "the tab pattern");
  assert.ok(!/h\("section"/.test(SRC), "no <section> inside the screen (the page CSS hides it)");
  assert.ok(!/setInterval\(/.test(SRC), "no timer that repaints on its own");
  assert.ok(/img\.cmp-img/.test(SRC) && /alt: T\("cmp_img_alt"/.test(SRC), "the pictures have alt text");
  assert.ok(/@media \(max-width:600px\)/.test(SRC) && /cmp-pair \{ grid-template-columns:1fr; \}/.test(SRC), "the two pictures are stacked on a phone");
});

// ------------------------------------------------------------------------------------------------ the experimental flag in the model lists (a21-s27)
async function experimentalPickerScenario(src) {
  const p = boot(src, { server: { models: [M1, M("mx", { name: "Model mx", experimental: true }), M2] } });
  await p.open();
  p.$("cmp-tab-img").click(); await settle();
  const a = p.$("cmp-img-a");
  const text = (id) => a.children.find((o) => o.getAttribute("value") === id).textContent;
  assert.equal(text("m1"), "Model m1", "a model that is not experimental has its plain name");
  assert.equal(text("mx"), "Model mx (experimental)", "the experimental model says so in the list, in words and not only by a colour");
  assert.equal(p.$("cmp-img-b").children.find((o) => o.getAttribute("value") === "mx").textContent, "Model mx (experimental)", "the second list too");
}
test("the Images tab marks an experimental model in both lists", async () => { await experimentalPickerScenario(SRC); });
test("planted bug is caught: the Images tab forgets the experimental mark", async () => {
  const from = 'm.experimental ? T("img_experimental_opt", { name: m.name }) : m.name';
  assert.ok(SRC.includes(from));
  await assert.rejects(() => experimentalPickerScenario(SRC.replace(from, "m.name")));
});
