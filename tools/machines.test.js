"use strict";
// Tests of web/machines.js (the "Machines" screen: one model on several computers, pipeline split): the pure logic (words, table rows, why Start is off,
// what to announce) and the screen against a fake server (empty state, the plan and its refusal card, start, stop, status polling, a failure).
// The planted bugs of the round (BURITI_PLANT_A23_MACHINES=<n>, read here and applied to the source text; always off in the program) are listed in MUTANTS:
// the last test runs every one of them and checks that the scenarios fail.
// Run: node --test tools/machines.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const SRC0 = read("web", "machines.js");
const INDEX = read("web", "index.html");

function englishKeys() {
  const en = require("./lib-i18n-en").english();
  // before the lead merges the round, the new texts are only in NEW-I18N-KEYS.json of the agent's folder
  try { Object.assign(en, JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8"))); } catch (e) { /* merged already */ }
  return en;
}
const KEYS = englishKeys();
const t = (k) => (KEYS[k] != null ? KEYS[k] : "MISSING:" + k);

// ------------------------------------------------------------------------------------------------ planted bugs (mutations of the source text)
const MUTANTS = [
  // 1: Start is allowed with a refused plan
  ['if (st.refusal) return "mac_why_refused";', ""],
  // 2: layers are shown from 0 (the plan counts from 0)
  ["const a = num(s.layer_start) + 1,", "const a = num(s.layer_start),"],
  // 3: the helpers are sent unsorted by selection: the unchosen devices are sent too
  ["if (!selected.has(d.id)) continue;", ""],
  // 4: a plain poll announces every time
  ['if (n === "running" && bad(prev) !== bad(next)) {', 'if (n === "running") {'],
  // 5: the refusal card loses its warning class
  ['(S.refusal || S.planErr ? " warn" : "")', '""'],
  // 6: the plan is asked with the wrong context
  ['post("/machines/plan", { model: S.model, ctx: S.ctx || 2048,', 'post("/machines/plan", { model: S.model, ctx: 1024,'],
  // 7: Stop stays on while idle
  ["stop.disabled = !running() || S.busy;", "stop.disabled = S.busy;"],
  // 8: the empty state has no way to the network window
  ["b.onclick = openNetwork;", ""],
  // 9..13 (glue to the real server, round a23): the server's spelling of a refusal, a state, the id of a helper, the pairing PIN and the forget field
    ['Object.assign({}, r, { why: WHY_MAP[r.why] || r.why })', 'Object.assign({}, r)'],
    ['ready: "running"', 'ready: "starting"'],
    ['id: String(h.device_id)', 'id: String(h.name)'],
    ['pin: P.pin.trim() };', 'pin: "" };'],
    ['post("/machines/forget", { device_id: d.id })', 'post("/machines/forget", { id: d.id })'],
];
function mutated(n) {
  const [from, to] = MUTANTS[n - 1];
  assert.ok(SRC0.includes(from), "mutant " + n + " no longer matches the source");
  return SRC0.replace(from, to);
}
const PLANT = Number(process.env.BURITI_PLANT_A23_MACHINES || 0);
const SRC = PLANT ? mutated(PLANT) : SRC0;
function pure(src) { const m = { exports: {} }; new Function("module", "window", "document", src)(m, undefined, undefined); return m.exports; }

// ------------------------------------------------------------------------------------------------ 1. the pure logic
function pureScenario(src) {
  const X = pure(src);
  const assertEq = assert.deepStrictEqual;
  // why Start is off, in order
  const ok = { model: "a.gguf", devices: [{ id: "1" }], selected: new Set(["1"]), plan: { stages: [] }, refusal: null, running: false, planBusy: false };
  assertEq(X.whyNotStart(ok), "");
  assertEq(X.whyNotStart({ ...ok, running: true }), "mac_why_busy");
  assertEq(X.whyNotStart({ ...ok, model: "" }), "mac_why_model");
  assertEq(X.whyNotStart({ ...ok, devices: [] }), "mac_why_devices");
  assertEq(X.whyNotStart({ ...ok, selected: new Set() }), "mac_why_pick");
  assertEq(X.whyNotStart({ ...ok, planBusy: true }), "mac_why_planning");
  assertEq(X.whyNotStart({ ...ok, refusal: { why: "no_fit" }, plan: null }), "mac_why_refused");
  assertEq(X.whyNotStart({ ...ok, plan: null }), "mac_why_planning");
  // helpers: only the chosen ones, in list order, with the link numbers
  const devs = [{ id: "a", link: { rtt_ms: 2, mbit: 900 } }, { id: "b" }, { id: "c", link: { rtt_ms: 5 } }];
  assertEq(X.helpersBody(devs, new Set(["c", "a"])), [{ device_id: "a", rtt_ms: 2, mbit: 900 }, { device_id: "c", rtt_ms: 5 }]);
  assertEq(X.helpersBody(devs, new Set()), []);
  // layers: 0-based exclusive end -> 1-based words
  assert.strictEqual(X.layersText({ layer_start: 0, layer_end: 16 }, t), "layers 1 to 16");
  assert.strictEqual(X.layersText({ layer_start: 16, layer_end: 17 }, t), "layer 17");
  assert.strictEqual(X.layersText({ layer_start: 5, layer_end: 5 }, t), "no layers");
  assert.strictEqual(X.fmtMb(820), "820 MB");
  assert.strictEqual(X.fmtMb(6554), "6.4 GB");
  assert.strictEqual(X.fmtNum(3.456), "3.5");
  assert.strictEqual(X.fmtNum(123.4), "123");
  // the table
  const plan = { ctx: 2048, decode_tps: 3.2, prefill_tps: 20, prefill_link_tps: 40, left_out: ["Old PC"], stages: [
    { name: "This computer", layer_start: 0, layer_end: 16, has_embedding: true, has_head: false, memory_mb: 5600, usable_mb: 6000 },
    { name: "Laptop", layer_start: 16, layer_end: 32, has_embedding: false, has_head: true, memory_mb: 3000, usable_mb: 6000 }] };
  const rows = X.planRows(plan, t);
  assert.strictEqual(rows.length, 2);
  assert.strictEqual(rows[0].layers, "layers 1 to 16"); assert.strictEqual(rows[1].layers, "layers 17 to 32");
  assert.strictEqual(rows[0].memory, "5.5 GB of 5.9 GB");
  assert.ok(rows[0].tight && !rows[1].tight, "above 90% of the usable memory is called almost full");
  assert.ok(rows[0].role.includes("start") && rows[1].role.includes("end"));
  const words = X.planWords(plan, "D:\\m\\Big-Model.gguf", t).join("\n");
  assert.ok(words.includes("Big-Model.gguf") && !words.includes("D:\\m"), "the file name only");
  assert.ok(words.includes("3.2 tokens per second") && words.includes("20 tokens per second") && words.includes("Old PC"));
  assert.ok(!words.includes("This is slow"), "3.2 tokens/s is not called slow");
  assert.ok(X.planWords({ ...plan, decode_tps: 1.2 }, "m", t).join("\n").includes("This is slow"));
  assert.ok(X.planWords({ ...plan, prefill_tps: null }, "m", t).join("\n").includes("network alone"));
  assert.ok(X.planWords({ ...plan, prefill_tps: null, prefill_link_tps: null }, "m", t).join("\n").includes("no estimate"));
  // the refusal card
  for (const why of X.WHY) assert.ok(X.refusalView({ why, message: "x" }, t).title.length > 5 && !X.refusalView({ why, message: "x" }, t).title.startsWith("MISSING"), why);
  const rv = X.refusalView({ why: "context", message: "It does not fit.", max_ctx: 1024 }, t, (m) => "<" + m + ">");
  assert.strictEqual(rv.text, "<It does not fit.>"); assert.ok(rv.hint.includes("1024"));
  assert.strictEqual(X.refusalView({ why: "weird" }, t).title, t("mac_ref_invalid_input"));
  // the link verdict and memory
  assert.strictEqual(X.linkView({}, t).level, "none");
  assert.strictEqual(X.linkView({ link: { level: "good", rtt_ms: 1.234, mbit: 940 } }, t).text, "good (1.2 ms, 940 Mbit/s)");
  assert.strictEqual(X.linkView({ link: { level: "x", rtt_ms: 1, mbit: 1 } }, t).level, "poor");
  assert.ok(X.ramText({ ram_free_mb: 4096 }, t).includes("4.0 GB") && X.ramText({}, t).includes("not reported"));
  // the status
  assert.strictEqual(X.statusView(null, t).state, "idle");
  const sv = X.statusView({ state: "running", rtt_ms: 4.5, est_tps: 2.5, stages: [{ name: "A", layer_start: 0, layer_end: 4, healthy: true, rtt_ms: 0 }, { name: "B", layer_start: 4, layer_end: 8, healthy: false, rtt_ms: 9 }] }, t);
  assert.ok(sv.headline.includes("2 computers") && sv.headline.includes("4.5 ms") && sv.headline.includes("2.5 tokens"));
  assert.ok(sv.lines[0].includes("answering") && sv.lines[1].includes("NOT answering"));
  assert.strictEqual(X.statusView({ state: "failed", error: "Helper gone" }, t, (m) => m + "!").error, "Helper gone!");
  // what to announce
  const run = (stages) => ({ state: "running", stages });
  assert.strictEqual(X.announceFor(null, null, t), "");
  assert.strictEqual(X.announceFor({ state: "starting" }, run([]), t), t("mac_ann_running"));
  assert.strictEqual(X.announceFor(run([{ name: "B", healthy: true }]), run([{ name: "B", healthy: true }]), t), "", "a plain poll says nothing");
  assert.ok(X.announceFor(run([{ name: "B", healthy: true }]), run([{ name: "B", healthy: false }]), t).includes("B"));
  assert.strictEqual(X.announceFor(run([{ name: "B", healthy: false }]), run([{ name: "B", healthy: true }]), t), t("mac_ann_stage_back"));
  assert.ok(X.announceFor(run([]), { state: "failed", error: "Helper gone" }, t).includes("Helper gone"));
  assert.strictEqual(X.announceFor(run([]), { state: "idle" }, t), t("mac_ann_stopped"));
}

// ------------------------------------------------------------------------------------------------ 2. the screen with a fake server
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.listeners = {};
    this.className = ""; this.value = ""; this.checked = false; this.disabled = false; this.style = {};
    this.onclick = null; this.onchange = null; this.oninput = null;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in machines.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.append(...ns); }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  addEventListener(tp, f) { (this.listeners[tp] = this.listeners[tp] || []).push(f); }
  focus() { this.ownerDoc.active = this; }
  click() { const ev = { preventDefault() {} }; if (this.onclick) this.onclick(ev); for (const f of this.listeners.click || []) f(ev); }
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
const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)) });
const dev = (id, o) => Object.assign({ id, label: "PC " + id, ip: "192.168.1." + id, at: 1, online: true, ram_free_mb: 6000, ram_total_mb: 8000, link: { level: "good", rtt_ms: 1.5, mbit: 900 } }, o || {});
const PLAN = { ctx: 2048, decode_tps: 3.2, pipelined_tps: 6, prefill_tps: 20, prefill_link_tps: 40, left_out: [], stages: [
  { name: "This computer", device_id: null, layer_start: 0, layer_end: 16, has_embedding: true, has_head: false, memory_mb: 5600, usable_mb: 6000 },
  { name: "PC 7", device_id: "7", layer_start: 16, layer_end: 32, has_embedding: false, has_head: true, memory_mb: 3000, usable_mb: 5800 }] };
const REFUSAL = { ok: false, refusal: { why: "no_fit", message: "The model does not fit in the memory of these computers.", max_ctx: null } };

// the shapes src/machines_api.rs really answers (the contract of the m1 report)
const REAL_PLAN = { ctx: 2048, decode_tps: 3.2, pipelined_tps: 6, prefill_tps: 20, prefill_link_tps: 40, left_out: ["h2"], stages: [
  { device_id: "self", name: "This computer", layer_start: 0, layer_end: 16, has_embedding: true, has_head: false, weights_mb: 5000, kv_mb: 100, memory_mb: 5600, usable_mb: 6000 },
  { device_id: "h1", name: "PC H1", layer_start: 16, layer_end: 32, has_embedding: false, has_head: true, weights_mb: 2800, kv_mb: 100, memory_mb: 3000, usable_mb: 5800 }] };
const helperRow = (id, o) => Object.assign({ device_id: id, name: "PC " + id.toUpperCase(), host: "192.168.1." + id.slice(1), port: 8421, online: true, rtt_ms: 2.5, ram_total_mb: 8000, ram_free_mb: 6000, threads: 4, models: [], busy: false, error: null }, o || {});
function realServer(S, p, body) {
  if (p === "/machines/devices") return resp(200, { this: { device_id: "self", name: "me", ram_total_mb: 16000, ram_free_mb: 9000, threads: 4 }, network_on: true, helpers: S.helpers, clients: [], model: S.catalogId });
  if (p === "/machines/plan") return resp(200, S.noFit ? { ok: false, refusal: { why: "NoFit", code: "err_pipe_nofit", message: "It does not fit.", max_ctx: null }, model: {}, devices: [], speed_source: "estimate" } : { ok: true, plan: REAL_PLAN, model: {}, devices: [], speed_source: "estimate" });
  if (p === "/machines/pair") { S.helpers.push(helperRow("h2")); return resp(200, { device_id: "h2", name: body.name || "PC H2", host: body.host, port: body.port }); }
  if (p === "/machines/forget") { S.helpers = S.helpers.filter((h) => h.device_id !== body.device_id); return resp(200, { removed: true }); }
  if (p === "/machines/start") { S.state = "ready"; return resp(200, { ok: true, state: "starting", plan: REAL_PLAN, model: { id: S.catalogId }, speed_source: "estimate" }); }
  if (p === "/machines/stop") { S.state = "stopped"; return resp(200, { ok: true, was_running: true }); }
  if (p === "/machines/status") return resp(200, S.state === "ready"
    ? { state: "ready", message: null, plan: REAL_PLAN, model: S.catalogId, stage_health: [{ device: "self", name: "This computer", ok: true, rtt_ms: 0 }, { device: "h1", name: "PC H1", ok: S.h1ok !== false, rtt_ms: S.h1ok === false ? null : 2.5 }], tps_estimate: 2.5, tps_last: null, answers: 0 }
    : { state: "stopped", message: null, plan: null, model: null, stage_health: [], tps_estimate: null, tps_last: null, answers: 0 });
  return resp(404, "no route " + p);
}

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const screen = doc.createElement("div"); screen.setAttribute("id", "mac-screen"); doc.body.append(screen);
  const tMac = doc.createElement("button"); tMac.setAttribute("id", "t-mac"); doc.body.append(tMac);
  const lan = doc.createElement("button"); lan.setAttribute("id", "lan-btn"); let lanClicks = 0; lan.onclick = () => { lanClicks++; }; doc.body.append(lan);
  const S = { calls: [], devices: [dev("7")], model: "D:\\models\\Big-Model.gguf", ctx: 2048, plan: PLAN, refusal: null, status: { state: "idle", stages: [] }, startError: null, enabled: true };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0;
  const announced = [], missing = new Set();
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (S.realShape) return realServer(S, p, body);
    if (p === "/machines/devices") return resp(200, { enabled: S.enabled, devices: S.devices, model: S.model, ctx: S.ctx, port: 8421 });
    if (p === "/machines/plan") return resp(200, S.refusal ? S.refusal : { ok: true, plan: S.plan });
    if (p === "/machines/start") { if (S.startError) return resp(400, S.startError); S.status = { state: "starting", stages: [] }; return resp(200, { status: S.status }); }
    if (p === "/machines/stop") { S.status = { state: "idle", stages: [] }; return resp(200, { status: S.status }); }
    if (p === "/machines/status") return resp(200, S.status);
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console, LANG: "en",
    t: (k) => { if (!(k in KEYS)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => { try { const o = JSON.parse(m); if (o && o.en) return o.en; } catch (e) { /* plain text */ } return String(m); },
    announce: (m) => announced.push(m),
    setTimeout: (f, ms) => { timers.push({ id: ++tid, f, ms }); return tid; },
    clearTimeout: (id) => { const i = timers.findIndex((x) => x.id === id); if (i >= 0) timers.splice(i, 1); },
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp, Infinity, isFinite,
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, screen, tMac, lanClicks: () => lanClicks,
    $: (id) => doc.getElementById(id),
    calls: (prefix) => S.calls.filter((c) => c.path.startsWith(prefix)),
    async advance() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async click(id) { const e = page.$(id); assert.ok(e, "no element " + id); e.click(); await settle(); },
    async check(id, on) { const e = page.$(id); assert.ok(e, "no element " + id); e.checked = on; e.onchange(); await settle(); },
    async open() { tMac.click(); await settle(); },
    text: () => screen.textContent,
  };
  return page;
}

async function emptyScenario(src) {
  const p = boot(src, { server: { devices: [] } });
  await p.open();
  assert.ok(p.$("mac-empty") && p.$("mac-empty").textContent.includes("No helper computer is connected"), "the empty state says so");
  assert.ok(p.$("mac-open-net"), "and points to the network window");
  await p.click("mac-open-net");
  assert.strictEqual(p.lanClicks(), 1, "the button opens the network window");
  assert.strictEqual(p.$("mac-start").disabled, true);
  assert.ok(p.$("mac-why").textContent.includes("No helper computer is connected"));
  assert.strictEqual(p.$("mac-stop").disabled, true, "nothing to stop");
  // the old shape with the network access off still explains itself
  const q = boot(src, { server: { devices: [], enabled: false } });
  await q.open();
  assert.ok(q.$("mac-empty").textContent.includes("No helper computer is connected"));
  // the honest text is always there
  for (const w of ["does NOT make the answer faster", "same model file", "If a helper leaves"]) assert.ok(p.text().includes(w), w);
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

// the real server: helpers are paired from this page, the model is a catalog id, the answers have their own names and states
async function realShapeScenario(src) {
  const p = boot(src, { server: { realShape: true, helpers: [helperRow("h1")], catalogId: "qwen3-8b", state: "stopped" } });
  await p.open();
  assert.ok(p.$("mac-use-h1"), "a helper of the real list is a device");
  assert.ok(p.$("mac-link-h1").textContent.includes("good (2.5 ms, ? Mbit/s)"), "the link comes from the round trip, the speed is not invented: " + p.$("mac-link-h1").textContent);
  assert.ok(p.$("mac-model").textContent.includes("qwen3-8b"), "the model is the catalog id");
  assert.strictEqual(p.$("mac-open-net"), null, "no way to the network window when helpers are paired from here");
  assert.ok(p.$("mac-pair-go") && p.$("mac-pair-addr") && p.$("mac-pair-pin"), "the pair form");
  // a plan: the model id (not a path), the helper id, the left-out ids named
  await p.check("mac-use-h1", true); await p.advance();
  const pc = p.calls("/machines/plan").pop();
  assert.strictEqual(pc.body.model, "qwen3-8b");
  assert.strictEqual(pc.body.helpers[0].device_id, "h1");
  assert.ok(p.$("mac-plan").textContent.includes("PC H2") === false && p.$("mac-plan").textContent.includes("h2"), "a left-out id that is not in the list stays as it is");
  assert.strictEqual(p.$("mac-start").disabled, false);
  // start -> the status is polled in the server's words and drawn in the page's
  await p.click("mac-start");
  assert.ok(p.calls("/machines/start").length === 1);
  await p.advance();
  assert.ok(p.$("mac-st-line").textContent.includes("2 computers"), p.$("mac-st-line").textContent);
  assert.ok(p.$("mac-st-stages").textContent.includes("layers 17 to 32"), p.$("mac-st-stages").textContent);
  p.S.h1ok = false; await p.advance();
  assert.ok(p.announced.some((a) => a.includes("PC H1")), "a stage that stops answering is announced");
  await p.click("mac-stop");
  assert.ok(p.calls("/machines/stop").length === 1);
  assert.ok(p.$("mac-st-line").textContent.includes(KEYS.mac_st_idle), "stopped is idle: " + p.$("mac-st-line").textContent);
  // a refusal keeps the page's card whatever the server's spelling of why
  p.S.noFit = true;
  await p.check("mac-use-h1", false); await p.check("mac-use-h1", true); await p.advance();
  assert.strictEqual(p.$("mac-ref-title").textContent, KEYS.mac_ref_no_fit);
  p.S.noFit = false;
  // pairing: a bad address is refused on the page, a good one is sent with the PIN and the new helper appears
  const type = (id, v) => { p.$(id).value = v; p.$(id).oninput(); };
  type("mac-pair-addr", "not an address"); await p.click("mac-pair-go");
  assert.strictEqual(p.calls("/machines/pair").length, 0);
  assert.ok(p.$("mac-pair-err"), "a bad address is explained");
  type("mac-pair-addr", "192.168.1.22:8500"); type("mac-pair-pin", "123456"); type("mac-pair-name", "Kitchen PC");
  await p.click("mac-pair-go");
  const pr = p.calls("/machines/pair")[0];
  assert.deepStrictEqual(pr.body, { host: "192.168.1.22", port: 8500, pin: "123456", name: "Kitchen PC" });
  assert.ok(p.$("mac-use-h2"), "the new helper is in the list");
  assert.ok(p.$("mac-pair-ok").textContent.includes("Kitchen PC"));
  // forget
  await p.click("mac-forget-h2");
  assert.deepStrictEqual(p.calls("/machines/forget")[0].body, { device_id: "h2" });
  assert.strictEqual(p.$("mac-use-h2"), null);
  assert.deepStrictEqual([...p.missing], [], "every text exists");
  // the pure normalizers on their own
  const X = pure(src);
  assert.strictEqual(X.normRefusal({ why: "LinkTooSlow" }).why, "link_too_slow");
  assert.strictEqual(X.normStatus({ state: "error", message: "gone", stage_health: [] }).state, "failed");
  assert.deepStrictEqual(X.parseHost("http://10.0.0.5:9000/", 8421), { host: "10.0.0.5", port: 9000 });
  assert.strictEqual(X.parseHost("10.0.0.256", 8421), null);
}

async function planScenario(src) {
  const p = boot(src, { server: { devices: [dev("7"), dev("8", { ram_free_mb: 3000 })] } });
  await p.open();
  assert.strictEqual(p.calls("/machines/devices").length, 1);
  assert.ok(p.$("mac-use-7") && p.$("mac-use-8"), "one checkbox per device");
  assert.ok(p.$("mac-ram-7").textContent.includes("5.9 GB"), "the free RAM it reports");
  assert.ok(p.$("mac-link-7").textContent.includes("good"), "the link verdict");
  assert.ok(p.$("mac-plan-pick"), "no plan before a computer is chosen");
  assert.strictEqual(p.calls("/machines/plan").length, 0);
  assert.ok(p.$("mac-model").textContent === "Big-Model.gguf", "the model is shown by its file name");
  await p.check("mac-use-7", true);
  assert.ok(p.$("mac-plan-busy"), "working out the plan");
  assert.strictEqual(p.$("mac-start").disabled, true, "off while the plan is not there");
  await p.advance();
  const pc = p.calls("/machines/plan");
  assert.strictEqual(pc.length, 1);
  assert.deepStrictEqual(pc[0].body, { model: "D:\\models\\Big-Model.gguf", ctx: 2048, helpers: [{ device_id: "7", rtt_ms: 1.5, mbit: 900 }] }, "only the chosen device is sent");
  const rows = p.$("mac-table").all((n) => n.tag === "tr");
  assert.strictEqual(rows.length, 3, "header and two machines");
  assert.ok(rows[1].textContent.includes("layers 1 to 16") && rows[2].textContent.includes("layers 17 to 32"));
  assert.ok(p.$("mac-table").find((n) => n.tag === "caption"), "a caption");
  assert.ok(p.$("mac-table").all((n) => n.tag === "th").every((n) => n.getAttribute("scope")), "header cells have a scope");
  assert.ok(p.$("mac-plan").textContent.includes("3.2 tokens per second") && p.$("mac-plan").textContent.includes("20 tokens per second"));
  assert.ok(!p.$("mac-plan").className.includes("warn"), "a plan is not a warning");
  assert.strictEqual(p.$("mac-start").disabled, false, "Start is on with a plan");
  assert.strictEqual(p.$("mac-why").textContent, "");
  // choosing the second one asks again
  await p.check("mac-use-8", true); await p.advance();
  assert.strictEqual(p.calls("/machines/plan").length, 2);
  assert.deepStrictEqual(p.calls("/machines/plan")[1].body.helpers.map((h) => h.device_id), ["7", "8"]);
  // choosing none goes back to the hint
  await p.check("mac-use-7", false); await p.check("mac-use-8", false);
  assert.ok(p.$("mac-plan-pick") && p.$("mac-start").disabled === true);
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function refusalScenario(src) {
  const p = boot(src, { server: { refusal: REFUSAL } });
  await p.open();
  await p.check("mac-use-7", true); await p.advance();
  const card = p.$("mac-plan");
  assert.ok(card.className.includes("warn"), "the refusal card has the warning colour class");
  assert.ok(p.$("mac-ref-title").textContent.includes("does not fit"));
  assert.ok(p.$("mac-ref-text").textContent.includes("The model does not fit in the memory of these computers."), "the plan's own sentence");
  assert.strictEqual(p.$("mac-table"), null, "no table for a refused plan");
  assert.strictEqual(p.$("mac-start").disabled, true, "Start is off");
  assert.ok(p.$("mac-why").textContent.includes("refused"));
  assert.ok(p.announced.some((a) => a.includes("does not fit")), "the refusal is announced once");
  const n = p.announced.length;
  await p.advance(); await p.advance();
  assert.strictEqual(p.announced.length, n, "polling does not repeat it");
  // a context refusal carries the largest context that fits
  p.S.refusal = { ok: false, refusal: { why: "context", message: "Too long.", max_ctx: 1024 } };
  await p.check("mac-use-7", false); await p.check("mac-use-7", true); await p.advance();
  assert.ok(p.$("mac-ref-hint").textContent.includes("1024"));
  // a request that fails (400 text) is a warning card too
  p.S.refusal = null;
  const old = p.ctx.fetch;
  p.ctx.fetch = async (u, i) => (String(u).endsWith("/machines/plan") ? resp(400, "The speed of PC 7 is not a positive number.") : old(u, i));
  await p.check("mac-use-7", false); await p.check("mac-use-7", true); await p.advance();
  assert.ok(p.$("mac-plan-err").textContent.includes("not a positive number") && p.$("mac-plan").className.includes("warn"));
}

async function runScenario(src) {
  const p = boot(src);
  await p.open();
  await p.check("mac-use-7", true); await p.advance();
  assert.strictEqual(p.$("mac-stop").disabled, true);
  assert.strictEqual(p.$("mac-st-line").textContent, "Not running.");
  await p.click("mac-start");
  const sc = p.calls("/machines/start");
  assert.strictEqual(sc.length, 1);
  assert.deepStrictEqual(sc[0].body, { model: "D:\\models\\Big-Model.gguf", ctx: 2048, helpers: [{ device_id: "7", rtt_ms: 1.5, mbit: 900 }] });
  assert.ok(p.announced.includes(KEYS.mac_st_starting), "starting is announced");
  assert.strictEqual(p.$("mac-start").disabled, true, "no second start while it runs");
  assert.strictEqual(p.$("mac-stop").disabled, false);
  assert.strictEqual(p.$("mac-use-7").disabled, true, "the devices are locked while it runs");
  assert.ok(p.$("mac-st-line").textContent.includes("Starting"));
  // the status is polled while it runs
  const run = (bad) => ({ state: "running", rtt_ms: 3.4, est_tps: 2.8, stages: [{ name: "This computer", layer_start: 0, layer_end: 16, healthy: true, rtt_ms: 0 }, { name: "PC 7", layer_start: 16, layer_end: 32, healthy: !bad, rtt_ms: 3.4 }] });
  p.S.status = run(false);
  const before = p.calls("/machines/status").length;
  await p.advance();
  assert.ok(p.calls("/machines/status").length > before, "polling");
  assert.ok(p.$("mac-st-line").textContent.includes("Running on 2 computers") && p.$("mac-st-line").textContent.includes("3.4 ms") && p.$("mac-st-line").textContent.includes("2.8 tokens"));
  assert.strictEqual(p.$("mac-st-stages").children.length, 2);
  assert.strictEqual(p.announced.filter((a) => a === KEYS.mac_ann_running).length, 1, "running is announced once");
  await p.advance(); await p.advance();
  assert.strictEqual(p.announced.filter((a) => a === KEYS.mac_ann_running).length, 1, "polls with no change say nothing");
  assert.ok(!p.announced.some((a) => a.includes("Not answering")));
  // a stage stops answering: said once
  p.S.status = run(true);
  await p.advance(); await p.advance();
  assert.strictEqual(p.announced.filter((a) => a.includes("Not answering: PC 7")).length, 1);
  assert.ok(p.$("mac-st-stages").children[1].textContent.includes("NOT answering"));
  // the helper left: the run failed with a clear error and Start is back
  p.S.status = { state: "failed", error: "Machine PC 7 stopped answering.", stages: [] };
  await p.advance();
  assert.ok(p.$("mac-st-err").textContent.includes("PC 7 stopped answering"));
  assert.ok(p.$("mac-status").className.includes("warn"), "a failure is a warning card");
  assert.ok(p.announced.some((a) => a.includes("PC 7 stopped answering")), "and it is announced");
  assert.strictEqual(p.$("mac-start").disabled, false);
  assert.strictEqual(p.$("mac-use-7").disabled, false);
  // stop after a new start
  p.S.status = { state: "idle", stages: [] };
  await p.click("mac-start");
  p.S.status = run(false); await p.advance();
  assert.strictEqual(p.$("mac-stop").disabled, false);
  await p.click("mac-stop");
  assert.strictEqual(p.calls("/machines/stop").length, 1);
  assert.strictEqual(p.$("mac-st-line").textContent, "Not running.");
  assert.strictEqual(p.$("mac-stop").disabled, true, "nothing to stop any more");
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function startErrorScenario(src) {
  const p = boot(src, { server: { startError: "The helper PC 7 refused: wrong model file." } });
  await p.open();
  await p.check("mac-use-7", true); await p.advance();
  await p.click("mac-start");
  assert.ok(p.$("mac-act-err").textContent.includes("wrong model file"));
  assert.strictEqual(p.$("mac-act-err").getAttribute("role"), "alert");
  assert.ok(p.announced.some((a) => a.includes("wrong model file")));
  assert.strictEqual(p.$("mac-start").disabled, false, "it can be tried again");
}

async function leftScenario(src) {
  // a device that leaves the list cannot stay chosen
  const p = boot(src, { server: { devices: [dev("7"), dev("8")] } });
  await p.open();
  await p.check("mac-use-7", true); await p.advance();
  p.S.devices = [dev("8")];
  await p.advance();
  assert.strictEqual(p.$("mac-use-7"), null);
  assert.ok(p.$("mac-plan-pick"), "no chosen device is left");
  // a device that reports no memory cannot be chosen
  const q = boot(src, { server: { devices: [dev("9", { ram_free_mb: null })] } });
  await q.open();
  assert.strictEqual(q.$("mac-use-9").disabled, true);
  assert.ok(q.$("mac-ram-9").textContent.includes("not reported"));
}

function pageWiring() {
  assert.ok(INDEX.includes('<button id="t-mac" class="btn sec sm navicon" type="button" data-i18n-aria="mac_tab"'), "an icon button with a tooltip");
  assert.ok(INDEX.indexOf('id="t-lora"') < INDEX.indexOf('id="t-mac"') && INDEX.indexOf('id="t-mac"') < INDEX.indexOf('id="lan-btn"'), "the icon is just before network access");
  assert.ok(/<section id="s-mac" aria-labelledby="t-mac">[\s\S]*?<div id="mac-screen"><\/div>[\s\S]*?<\/section>/.test(INDEX), "the screen");
  assert.ok(INDEX.includes('<script src="/machines.js"></script>'));
  assert.strictEqual((INDEX.match(/\["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3, "tab(), the click wiring and the title");
  assert.ok(INDEX.includes("macRelang"));
  const nav = INDEX.slice(INDEX.indexOf('<nav id="mainnav"'), INDEX.indexOf("</nav>", INDEX.indexOf('<nav id="mainnav"')));
  assert.ok(!nav.includes("t-cfg") && !nav.includes("t-help"), "the Settings and Help icons stay out of the menu");
  const rs = (f) => fs.readFileSync(path.join(ROOT, "src", f), "utf8");
  assert.ok(rs("webdev.rs").includes('"machines.js"'), "the web-dir list");
  assert.ok(rs("server.rs").includes('"/machines.js"') && rs("server.rs").includes('web!("machines.js")'), "the route");
  assert.ok(!/<section/.test(SRC0.replace(/\/\/.*$/gm, "")), "no <section> built inside the screen");
  assert.ok(!/innerHTML|insertAdjacentHTML/.test(SRC0.replace(/\/\/.*$/gm, "")), "no HTML strings");
}

test("the words, the table, why Start is off, what is announced", () => pureScenario(SRC));
test("the empty state points to the network window", () => emptyScenario(SRC));
test("a plan is asked for the chosen devices and shown as words and a table", () => planScenario(SRC));
test("a refused plan is a warning card with the plan's own sentence", () => refusalScenario(SRC));
test("start, polling, a stage that stops answering, failure and stop", () => runScenario(SRC));
test("a start that the server refuses shows the error and can be tried again", () => startErrorScenario(SRC));
test("a device that leaves, a device with no memory report", () => leftScenario(SRC));
test("the real server's shapes: helpers paired from the page, catalog id, states, refusal spelling", () => realShapeScenario(SRC));
test("the tab, the screen and the routes are wired", () => pageWiring());

test("every planted bug is caught by a scenario", async () => {
  if (PLANT) return; // one mutant at a time is run by the lead through the environment variable; the full sweep is below
  for (let n = 1; n <= MUTANTS.length; n++) {
    const src = mutated(n);
    let caught = false;
    for (const f of [pureScenario, emptyScenario, planScenario, refusalScenario, runScenario, startErrorScenario, leftScenario, realShapeScenario]) {
      try { await f(src); } catch (e) { caught = true; break; }
    }
    assert.ok(caught, "planted bug " + n + " was not caught");
  }
});
