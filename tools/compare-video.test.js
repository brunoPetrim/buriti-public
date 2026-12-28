// Tests of the "Video" tab of the Compare screen (web/compare.js, A23-CMPVID-1) and of its Rust side (src/compare/video.rs):
//  1. the pure logic (common sizes, the seconds field, why Compare is off, the time verdict in words, the lines under a clip, announcements, file names);
//  2. the screen against a fake server with a tiny DOM and fake timers (no browser): the third tab and its keys, the notice before the first clip,
//     the time verdict shown before the start, the question for a run that is expected to take long, the request, the polling, the two players, Save,
//     a new run that frees the old clips, a refusal of the server, one or no video model (the card with the link to Models);
//  3. the wiring: every text has an English text, every error code of video.rs too, the planted bugs of the Rust side are all in the code and in the tests.
// The scenarios are plain functions that take the source, so the same checks also run against a MUTATED copy with a bug planted on purpose
// (the confirmation skipped, the seed not sent, the two clips swapped, a hidden panel left visible...): each must make its scenario fail.
// Run: node --test tools/compare-video.test.js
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
const VIDEO_RS = rd("src", "compare", "video.rs");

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
const VM = (id, o) => Object.assign({ id, name: "Model " + id, sizes: ["512x320", "256x160"], default_size: "512x320", fps: 8, frames_default: 24, frames_max: 48, steps: 4, max_steps: 8, guidance: 5, experimental: false, ram_mb: 1000, fit: { verdict: "fits" } }, o || {});
const V1 = VM("v1"), V2 = VM("v2", { sizes: ["256x160", "128x80"], default_size: "256x160", fps: 16, frames_default: 32, frames_max: 64, steps: 1, max_steps: 2 }), V3 = VM("v3", { sizes: ["1024x576"], default_size: "1024x576" });

function sizesScenario(X) {
  assert.deepEqual(X.vidCommonSizes(V1, V2), ["256x160"], "only the sizes both models make");
  assert.deepEqual(X.vidCommonSizes(V1, V3), []);
  assert.deepEqual(X.vidCommonSizes(null, V1), []);
  assert.equal(X.vidDefaultSize(V1, V2), "256x160", "the default of A is not made by B: the first common size");
  assert.equal(X.vidDefaultSize(V2, V1), "256x160");
  assert.equal(X.vidDefaultSize(V1, VM("v4")), "512x320", "the default of A when B makes it too");
  assert.equal(X.vidDefaultSize(V1, V3), "");
}

function secondsScenario(X) {
  assert.deepEqual(X.vidSeconds(V1, V2), { def: 2, max: 4 }, "the shorter default and the shorter maximum");
  assert.deepEqual(X.vidSeconds(V2, V1), { def: 2, max: 4 });
  assert.deepEqual(X.vidSeconds(null, V1), { def: 0, max: 0 });
  assert.deepEqual(X.readSeconds("", V1, V2), { ok: true, seconds: 2, max: 4 }, "empty = the default of the pair");
  assert.deepEqual(X.readSeconds("3.5", V1, V2), { ok: true, seconds: 3.5, max: 4 });
  assert.deepEqual(X.readSeconds("3,5", V1, V2), { ok: true, seconds: 3.5, max: 4 }, "a comma is a decimal point");
  assert.deepEqual(X.readSeconds("4", V1, V2), { ok: true, seconds: 4, max: 4 });
  for (const bad of ["4.1", "0", "-1", "abc", "1.25", "1e2", "1000"]) assert.equal(X.readSeconds(bad, V1, V2).ok, false, bad);
  assert.equal(X.vidFrames(V1, 2), 16);
  assert.equal(X.vidFrames(V2, 2), 32, "the frames follow the fps of each model");
  assert.equal(X.vidFrames(V1, 0.01), 1, "at least one frame");
}

function whyScenario(X) {
  const ok = { cat: { ready: true, models: [V1, V2] }, a: "v1", b: "v2", prompt: "a boat", running: false };
  assert.equal(X.whyNotStartVid(ok), "");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { cat: null })), "cmp_vid_why_loading");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { cat: { ready: false, models: [V1, V2] } })), "cmp_vid_why_not_ready");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { running: true })), "cmp_vid_why_busy");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { cat: { ready: true, models: [V1] } })), "cmp_vid_why_models");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { b: "" })), "cmp_vid_why_pick");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { b: "v1" })), "cmp_vid_why_same");
  assert.equal(X.whyNotStartVid(Object.assign({}, ok, { prompt: "   " })), "cmp_vid_why_prompt");
  assert.equal(X.whyNotStartVid({ cat: { ready: true, models: [V1, V3] }, a: "v1", b: "v3", prompt: "x", running: false }), "cmp_vid_why_size");
  const huge = VM("vh", { fit: { verdict: "no_fit" } });
  assert.equal(X.whyNotStartVid({ cat: { ready: true, models: [V1, huge] }, a: "v1", b: "vh", prompt: "x", running: false }), "cmp_vid_why_ram");
}

function timeScenario(X) {
  assert.equal(X.fmtEta(30), "30 s");
  assert.equal(X.fmtEta(0.2), "1 s");
  assert.equal(X.fmtEta(180), "3 min");
  assert.equal(X.fmtEta(600), "10 min");
  assert.equal(X.fmtEta(7200), "2 h");
  assert.equal(X.fmtEta(7800), "2 h 10 min");
  assert.equal(X.fmtEta(null), "");
  assert.equal(X.fmtEta(-5), "");
  const est = { long: true, sides: [{ name: "A", seconds: 90 }, { name: "B", seconds: null }] };
  assert.deepEqual(X.vidEstimateLines(est), [{ key: "cmp_vid_est_line", vars: { name: "A", v: "2 min", n: 1 } }, { key: "cmp_vid_est_unknown", vars: { name: "B" } }]);
  assert.deepEqual(X.vidEstimateLines(null), []);
  assert.equal(X.vidNeedsConfirm(est), true);
  assert.equal(X.vidNeedsConfirm({ long: false, sides: [] }), false);
  assert.equal(X.vidNeedsConfirm(null), false);
  assert.equal(X.vidEstimateQuery({ a: "v1", b: "v2", size: "256x160", seconds: 2, stepsA: 4, stepsB: 1 }), "?model_a=v1&model_b=v2&size=256x160&seconds=2&steps_a=4&steps_b=1");
  assert.equal(X.vidEstimateQuery({ a: "a b", b: "v2" }), "?model_a=a%20b&model_b=v2", "empty fields are left out; values are encoded");
}

const vside = (m, o) => Object.assign({ model: m, name: "Model " + m, status: "pending", stage: "text", step: 0, steps: 2, seed: 42, width: 256, height: 160, frames: 16, fps: 8, guidance: 5, error: null, total_ms: null, bytes: null, mime: null }, o || {});
const vview = (o) => Object.assign({ run: 1, status: "running", current: 0, sides: [vside("v1", { status: "running" }), vside("v2")], width: 256, height: 160, seconds: 2, seed: 42, prompt_chars: 5 }, o || {});
const EST = (long) => ({ size: "256x160", clip_seconds: 2, long, long_secs: 600, sides: [{ model: "v1", name: "Model v1", frames: 16, steps: 4, seconds: long ? 1800 : 180, verdict: long ? "long" : "short" }, { model: "v2", name: "Model v2", frames: 32, steps: 1, seconds: 90, verdict: "short" }] });

function metricsScenario(X) {
  const lines = X.vidMetrics(vside("v1", { total_ms: 125000 }));
  assert.deepEqual(lines.map((l) => l.key), ["cmp_vid_m_time", "cmp_vid_m_size", "cmp_vid_m_frames", "cmp_vid_m_steps", "cmp_vid_m_seed"]);
  assert.deepEqual(lines[2].vars, { n: 16, fps: 8 });
  assert.deepEqual(X.vidMetrics(vside("v1")).map((l) => l.key), ["cmp_vid_m_size", "cmp_vid_m_frames", "cmp_vid_m_steps", "cmp_vid_m_seed"], "no time before the clip is over");
  const d = (a, b) => ({ status: "done", sides: [{ name: "A", status: "done", total_ms: a }, { name: "B", status: "done", total_ms: b }] });
  assert.deepEqual(X.vidSpeedNote(d(1000, 3000)), { key: "cmp_vid_faster", vars: { name: "A", x: "3.0" } });
  assert.deepEqual(X.vidSpeedNote(d(3000, 1000)), { key: "cmp_vid_faster", vars: { name: "B", x: "3.0" } });
  assert.equal(X.vidSpeedNote(d(1000, 1050)).key, "cmp_vid_similar");
  assert.equal(X.vidSpeedNote({ status: "failed", sides: [{ name: "A", status: "failed", total_ms: 5 }, { name: "B", status: "done", total_ms: 9 }] }), null, "no verdict when a clip failed");
  assert.equal(X.vidSpeedNote({ status: "running", sides: d(1, 2).sides }), null);
  assert.deepEqual(X.vidStage({ stage: "denoise", step: 3, steps: 4 }), { key: "cmp_vid_stage_denoise", vars: { step: 4, steps: 4 } });
  assert.deepEqual(X.vidStage({ stage: "denoise", step: 4, steps: 4 }).vars, { step: 4, steps: 4 }, "never step 5 of 4");
  assert.equal(X.vidStage({ stage: "decode" }).key, "cmp_vid_stage_decode");
  assert.equal(X.vidStage({ stage: "encode" }).key, "cmp_vid_stage_encode");
  assert.equal(X.vidStage({ stage: "other" }).key, "cmp_vid_stage_other");
  assert.equal(X.vidStage({}).key, "cmp_vid_stage_text");
  assert.equal(X.vidFileName({ model: "v1", seed: 42, mime: "video/mp4" }), "buriti-compare-v1-42.mp4");
  assert.equal(X.vidFileName({ model: "v1", seed: 42, mime: "image/webp" }), "buriti-compare-v1-42.webp");
  assert.equal(X.vidFileName({ model: "v1", seed: 42, mime: "image/apng" }), "buriti-compare-v1-42.png");
  assert.equal(X.vidFileName({ model: "../x y", seed: 1, mime: "video/mp4" }), "buriti-compare-..-x-y-1.mp4", "no path character in the name");
  assert.equal(X.vidIsPlayer("video/mp4"), true);
  assert.equal(X.vidIsPlayer("image/webp"), false, "an animated picture is an image, not a player");
  assert.equal(X.vidIsPlayer("image/apng"), false);
}

function announceScenario(X) {
  const a = X.vidAnnounceFor(null, vview());
  assert.equal(a.key, "cmp_vid_a_start");
  assert.equal(X.vidAnnounceFor(vview(), vview()), null, "a poll that changed nothing never speaks");
  const second = vview({ current: 1, sides: [vside("v1", { status: "done" }), vside("v2", { status: "running" })] });
  assert.deepEqual(X.vidAnnounceFor(vview(), second), { key: "cmp_vid_a_making", vars: { n: 2, name: "Model v2" } });
  const done = vview({ status: "done", sides: [vside("v1", { status: "done" }), vside("v2", { status: "done" })] });
  assert.equal(X.vidAnnounceFor(second, done).key, "cmp_vid_a_done");
  assert.equal(X.vidAnnounceFor(done, done), null, "a finished comparison is announced once");
  assert.equal(X.vidAnnounceFor(second, vview({ status: "failed" })).key, "cmp_vid_a_failed");
  assert.equal(X.vidAnnounceFor(second, vview({ status: "cancelled" })).key, "cmp_vid_a_cancelled");
  assert.equal(X.vidAnnounceFor(null, null), null);
}

function sigScenario(X) {
  const base = vview();
  const withStep = vview({ sides: [vside("v1", { status: "running", step: 1 }), vside("v2")] });
  assert.equal(X.vidViewSig(base), X.vidViewSig(withStep), "the step of a clip in progress does not rebuild the cards");
  const done = vview({ sides: [vside("v1", { status: "done", total_ms: 5, bytes: 9, mime: "video/mp4" }), vside("v2")] });
  assert.notEqual(X.vidViewSig(base), X.vidViewSig(done));
  assert.notEqual(X.vidViewSig(base), X.vidViewSig(vview({ run: 2 })));
  assert.notEqual(X.vidViewSig(base), X.vidViewSig(vview({ sides: [vside("v1", { status: "failed", error: "x" }), vside("v2")] })));
  assert.equal(X.vidViewSig(null), "");
}

test("the sizes both models make", () => sizesScenario(L));
test("the seconds field and the frames of each model", () => secondsScenario(L));
test("the Compare button says why it is off", () => whyScenario(L));
test("the time verdict in words and the question for a long run", () => timeScenario(L));
test("the lines under a clip, the speed note, the stage and the file name", () => metricsScenario(L));
test("progress is announced once per change, never per poll", () => announceScenario(L));
test("the cards are rebuilt only when something changed", () => sigScenario(L));

const PLANTS = [
  ["a size only one model makes is offered", `if (!ma || !mb) return [];\n    return (ma.sizes || []).filter((s) => (mb.sizes || []).includes(s));\n  }\n  function vidDefaultSize`, `if (!ma || !mb) return [];\n    return ma.sizes || [];\n  }\n  function vidDefaultSize`, sizesScenario],
  ["the default size ignores the other model", `if (!c.length) return "";\n    return c.includes(ma.default_size) ? ma.default_size : c[0];`, `if (!c.length) return "";\n    return ma.default_size;`, sizesScenario],
  ["the seconds above the shorter model are accepted", `Number(t) > lim.max) return { ok: false, max: lim.max };`, `Number(t) > 999) return { ok: false, max: lim.max };`, secondsScenario],
  ["zero seconds are accepted", `|| Number(t) <= 0 ||`, `||`, secondsScenario],
  ["the frames ignore the fps", `Math.max(1, Math.round(seconds * (m ? m.fps : 1)))`, `Math.max(1, Math.round(seconds))`, secondsScenario],
  ["the default length is the longer one", `def: Math.min(secs1(ma, ma.frames_default), secs1(mb, mb.frames_default))`, `def: Math.max(secs1(ma, ma.frames_default), secs1(mb, mb.frames_default))`, secondsScenario],
  ["an empty prompt can start", `if (!String(st.prompt || "").trim()) return "cmp_vid_why_prompt";`, ``, whyScenario],
  ["the same model twice can start", `if (st.a === st.b) return "cmp_vid_why_same";`, ``, whyScenario],
  ["a model that does not fit can start", `if ([ma, mb].some((m) => m.fit && m.fit.verdict === "no_fit")) return "cmp_vid_why_ram";`, ``, whyScenario],
  ["two models with no common size can start", `if (!vidCommonSizes(ma, mb).length) return "cmp_vid_why_size";`, ``, whyScenario],
  ["a long estimate needs no confirmation", `const vidNeedsConfirm = (est) => !!est && est.long === true;`, `const vidNeedsConfirm = (est) => false;`, timeScenario],
  ["an unknown estimate is shown as zero", `s.seconds == null\n      ? { key: "cmp_vid_est_unknown"`, `false\n      ? { key: "cmp_vid_est_unknown"`, timeScenario],
  ["the query values are not encoded", `"model_a=" + encodeURIComponent(st.a)`, `"model_a=" + st.a`, timeScenario],
  ["hours are written as minutes", `const h2 = Math.floor(min / 60), m2 = min % 60;\n    return h2 + " h" + (m2 ? " " + m2 + " min" : "");`, `return min + " min";`, timeScenario],
  ["a time before the clip is over", `if (s.total_ms != null) out.push({ key: "cmp_vid_m_time"`, `if (true) out.push({ key: "cmp_vid_m_time"`, metricsScenario],
  ["a verdict when a clip failed", `function vidSpeedNote(v) {\n    if (!v || v.status === "running") return null;\n    const [a, b] = v.sides || [];\n    if (!a || !b || a.status !== "done" || b.status !== "done" || `, `function vidSpeedNote(v) {\n    if (!v || v.status === "running") return null;\n    const [a, b] = v.sides || [];\n    if (!a || !b || `, metricsScenario],
  ["step 5 of 4", `key: "cmp_vid_stage_denoise", vars: { step: Math.min((s.step || 0) + 1, s.steps || 1)`, `key: "cmp_vid_stage_denoise", vars: { step: (s.step || 0) + 1`, metricsScenario],
  ["a path character in the file name", `.replace(/[^A-Za-z0-9._-]+/g, "-");\n    const ext`, `;\n    const ext`, metricsScenario],
  ["a webp is saved as mp4", `"image/webp": "webp"`, `"image/webp": "mp4"`, metricsScenario],
  ["an animated picture gets a player", `mime === "video/mp4" || mime === "video/webm"`, `true`, metricsScenario],
  ["a finished comparison is announced on every poll", `if (!fresh && prev.status === next.status) return null;\n    if (next.status === "done") return { key: "cmp_vid_a_done"`, `if (next.status === "done") return { key: "cmp_vid_a_done"`, announceScenario],
  ["the second model is not announced", `if (prev.current !== next.current || (pc && cur && pc.status !== cur.status)) {\n        if (cur && cur.status === "running") return { key: "cmp_vid_a_making"`, `if (false) {\n        if (cur && cur.status === "running") return { key: "cmp_vid_a_making"`, announceScenario],
  ["the step is part of the signature", `[s.status, s.error || "", s.total_ms, s.bytes, s.steps, s.frames, s.mime || ""].join(",")`, `[s.status, s.error || "", s.total_ms, s.bytes, s.steps, s.frames, s.mime || "", s.step].join(",")`, sigScenario],
];
for (const [name, from, to, scenario] of PLANTS) {
  test("planted bug is caught: " + name, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = loadLogic(SRC.replace(from, to));
    assert.throws(() => scenario(X), undefined, "the scenario must fail on the mutated copy");
  });
}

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

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const screen = doc.createElement("div"); screen.setAttribute("id", "cmp-screen"); doc.body.append(screen);
  const tCmp = doc.createElement("button"); tCmp.setAttribute("id", "t-cmp"); doc.body.append(tCmp);
  const tModels = doc.createElement("button"); tModels.setAttribute("id", "t-models"); let modelsClicks = 0; tModels.onclick = () => { modelsClicks++; }; doc.body.append(tModels);
  const S = { calls: [], notice_ack: true, models: [V1, V2, V3], ready: true, run: null, runError: null, textRun: null, est: EST(false), blobType: "video/mp4" };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0;
  const announced = [], missing = new Set(), anchors = [], created = [], revoked = [];
  const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)), blob: async () => ({ size: 5, type: S.blobType }) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (p === "/compare/models") return resp(200, { models: ["a.gguf", "b.gguf"], loaded: "", limits: {}, running: false });
    if (p === "/compare/run") { if (method === "POST") { S.textRun = { run: 1, status: "running", current: 0, restore: "pending", sides: [{ model: "a.gguf", status: "loading" }, { model: "b.gguf", status: "pending" }] }; return resp(200, { run: S.textRun }); } return resp(200, { run: S.textRun }); }
    if (p === "/compare/video/models") return resp(200, { models: S.models, ready: S.ready, running: false, notice_ack: S.notice_ack, limits: { prompt_max: 4000, seed_max: 9007199254740991, long_secs: 600 } });
    if (p.startsWith("/compare/video/estimate")) return resp(200, S.est);
    if (p === "/compare/video/run") { if (S.runError) return resp(S.runErrorStatus || 400, S.runError); S.run = S.nextRun ? S.nextRun() : vview(); return resp(200, { run: S.run }); }
    if (p === "/compare/video/job") return resp(200, { run: S.run });
    if (p === "/compare/video/cancel") { if (S.run) S.run = Object.assign({}, S.run, { status: "cancelled" }); return resp(200, { run: S.run }); }
    if (p.startsWith("/compare/video/result")) return resp(200, "clip");
    if (p === "/videogen/notice") { S.notice_ack = true; return resp(200, { ok: true }); }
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

const openVid = async (p) => { await p.open(); p.$("cmp-tab-vid").click(); await settle(); };
const inside = (el, id) => { for (let n = el; n; n = n.parent) if (n.id === id) return true; return false; };

async function tabsScenario(src) {
  const p = boot(src);
  await p.open();
  const tabs = p.$("cmp-tablist").all((n) => n.tag === "button");
  assert.deepEqual(tabs.map((b) => b.id), ["cmp-tab-text", "cmp-tab-img", "cmp-tab-vid", "cmp-tab-own"], "Video is the third tab");
  assert.equal(tabs[2].textContent, "Video");
  assert.equal(tabs[2].getAttribute("aria-controls"), "cmp-panel-vid");
  const vp = p.$("cmp-panel-vid");
  assert.equal(vp.getAttribute("role"), "tabpanel");
  assert.equal(vp.getAttribute("aria-labelledby"), "cmp-tab-vid");
  assert.equal(vp.hidden, true);
  assert.equal(p.calls("/compare/video").length, 0, "the video tab loads only when it is opened");
  await p.key("End");
  assert.deepEqual(p.selected(), ["cmp-tab-own"]);
  await p.key("ArrowLeft");
  assert.deepEqual(p.selected(), ["cmp-tab-vid"]);
  assert.equal(p.doc.active.id, "cmp-tab-vid", "the focus follows the key");
  assert.equal(vp.hidden, false); assert.equal(p.$("cmp-panel-text").hidden, true); assert.equal(p.$("cmp-panel-img").hidden, true);
  assert.deepEqual(tabs.map((b) => b.getAttribute("tabindex")), ["-1", "-1", "0", "-1"], "one tab stop");
  assert.ok(p.calls("/compare/video/models").length >= 1, "opening the tab loads the models");
  await p.key("ArrowRight"); await p.key("ArrowRight");
  assert.deepEqual(p.selected(), ["cmp-tab-own"], "no wrap");
  await p.key("ArrowLeft"); await p.key("ArrowLeft");
  assert.deepEqual(p.selected(), ["cmp-tab-img"]);
  assert.equal(vp.hidden, true);
  await p.key("Home");
  assert.deepEqual(p.selected(), ["cmp-tab-text"]);
  p.doc.documentElement.dir = "rtl";
  await p.key("ArrowLeft"); await p.key("ArrowLeft");
  assert.deepEqual(p.selected(), ["cmp-tab-vid"], "right-to-left: ArrowLeft goes forward");
  assert.deepEqual([...p.missing], [], "every text exists");
}

async function videoScenario(src) {
  const p = boot(src);
  await openVid(p);
  assert.ok(inside(p.$("cmp-vid-start"), "cmp-panel-vid"), "the form is in the panel of the third tab");
  // the models, the size, the length and the steps start from the two models
  assert.equal(p.$("cmp-vid-a").value, "v1"); assert.equal(p.$("cmp-vid-b").value, "v2");
  assert.deepEqual(p.$("cmp-vid-size").children.map((o) => o.getAttribute("value")), ["256x160"], "only the size both models make");
  assert.equal(p.$("cmp-vid-seconds").value, "2", "the shorter default of the pair");
  assert.equal(p.$("cmp-vid-steps-a").value, "4"); assert.equal(p.$("cmp-vid-steps-b").value, "1");
  assert.equal(p.$("cmp-vid-start").getAttribute("aria-disabled"), "true", "no description yet");
  assert.ok(p.$("cmp-vid-why").textContent.length > 0, "and it says why");
  await p.type("cmp-vid-prompt", "a boat on a lake");
  assert.equal(p.$("cmp-vid-start").getAttribute("aria-disabled"), "false");
  // the time verdict is shown before the start (after a short pause)
  assert.equal(p.calls("/compare/video/estimate").length, 0);
  await p.advance();
  const est = p.calls("/compare/video/estimate");
  assert.ok(est.length >= 1, "the estimate was asked");
  assert.equal(est[est.length - 1].path, "/compare/video/estimate?model_a=v1&model_b=v2&size=256x160&seconds=2&steps_a=4&steps_b=1");
  assert.ok(/Model v1: about 3 min/.test(p.$("cmp-vid-est").textContent) && /Model v2: about 2 min/.test(p.$("cmp-vid-est").textContent), p.$("cmp-vid-est").textContent);
  assert.equal(p.$("cmp-vid-confirm").hidden, true);
  // a seed typed by the person goes with the request
  await p.type("cmp-vid-seed", "42");
  p.S.calls.length = 0;
  await p.click("cmp-vid-start");
  const post = p.calls("/compare/video/run").find((c) => c.method === "POST");
  assert.ok(post, "the request was sent");
  assert.deepEqual(post.body, { model_a: "v1", model_b: "v2", prompt: "a boat on a lake", size: "256x160", seconds: 2, steps_a: 4, steps_b: 1, seed: 42 });
  assert.ok(p.doc.scrolled && p.doc.scrolled.some((s) => s.id === "cmp-vid-results"), "the page goes down to the results");
  assert.ok(p.announced.includes("Comparison started: the first model is making its clip."));
  assert.equal(p.$("cmp-vid-cancel").hidden, false, "Cancel while it runs");
  assert.equal(p.$("cmp-vid-prompt").disabled, true, "the form is closed while it runs");
  assert.ok(p.$("cmp-vid-prog-0"), "the progress line of the clip in progress");
  // polling: the first clip is done, then both
  p.S.run = vview({ current: 1, sides: [vside("v1", { status: "done", total_ms: 60000, bytes: 100, mime: "video/mp4" }), vside("v2", { status: "running" })] });
  await p.advance();
  assert.equal(p.calls("/compare/video/result").length, 1, "the finished clip is fetched once");
  assert.equal(p.calls("/compare/video/result")[0].path, "/compare/video/result?side=a");
  assert.ok(p.announced.includes("Model 2, Model v2, is making its clip."));
  const rebuilt = p.$("cmp-vid-results").rebuilt;
  await p.advance();
  assert.equal(p.$("cmp-vid-results").rebuilt, rebuilt, "a poll that changed nothing does not rebuild the cards");
  p.S.run = vview({ status: "done", current: 1, sides: [vside("v1", { status: "done", total_ms: 60000, bytes: 100, mime: "video/mp4" }), vside("v2", { status: "done", total_ms: 120000, bytes: 100, mime: "video/mp4" })] });
  await p.advance(); await p.advance();
  assert.deepEqual(p.calls("/compare/video/result").map((c) => c.path), ["/compare/video/result?side=a", "/compare/video/result?side=b"], "each clip once, side a then side b");
  assert.ok(p.announced.includes("Both clips are ready."));
  const v0 = p.$("cmp-vid-player-0"), v1 = p.$("cmp-vid-player-1");
  assert.ok(v0 && v0.tag === "video" && v1 && v1.tag === "video", "two players");
  assert.equal(v0.getAttribute("src"), "blob:1"); assert.equal(v1.getAttribute("src"), "blob:2");
  assert.ok("controls" in v0.attrs, "with controls");
  assert.ok(/about 2\.0 times faster/.test(p.$("cmp-vid-speed-note").textContent), "the faster model is named: " + p.$("cmp-vid-speed-note").textContent);
  assert.ok(/Frames: 16 at 8 per second/.test(p.$("cmp-panel-vid").textContent) && /Steps: 2/.test(p.$("cmp-panel-vid").textContent) && /Seed: 42/.test(p.$("cmp-panel-vid").textContent), "frames, steps and seed under the clip");
  assert.equal(p.$("cmp-vid-cancel").hidden, true);
  assert.equal(p.$("cmp-vid-prompt").disabled, false, "the form is open again");
  // Save is a browser download of the blob, with the type in the name
  const n = p.anchors.length;
  await p.click("cmp-vid-save-0");
  assert.equal(p.anchors.length, n + 1);
  const a = p.anchors[p.anchors.length - 1];
  assert.equal(a.getAttribute("download"), "buriti-compare-v1-42.mp4"); assert.equal(a.getAttribute("href"), "blob:1");
  assert.equal(p.calls("/compare/video").filter((c) => /save/.test(c.path)).length, 0, "no save route");
  // the old clips are freed when a new comparison starts
  p.S.nextRun = () => vview({ run: 2 });
  await p.click("cmp-vid-start");
  p.S.run = vview({ run: 2, status: "done", sides: [vside("v1", { status: "done", total_ms: 5, bytes: 1, mime: "video/mp4" }), vside("v2", { status: "done", total_ms: 5, bytes: 1, mime: "video/mp4" })] });
  await p.advance(); await p.advance();
  assert.deepEqual(p.revoked.slice().sort(), ["blob:1", "blob:2"], "the clips of the first comparison were released");
  assert.deepEqual([...p.missing], [], "every text exists");
}

async function longScenario(src) {
  const p = boot(src, { server: { est: EST(true) } });
  await openVid(p);
  await p.type("cmp-vid-prompt", "a boat");
  await p.advance();
  p.S.calls.length = 0;
  await p.click("cmp-vid-start");
  assert.equal(p.calls("/compare/video/run").filter((c) => c.method === "POST").length, 0, "nothing starts before the person says yes");
  assert.equal(p.$("cmp-vid-confirm").hidden, false, "the question is shown");
  assert.ok(/30 min/.test(p.$("cmp-vid-confirm").textContent) && /10 minutes/.test(p.$("cmp-vid-confirm").textContent), "with the time of each model: " + p.$("cmp-vid-confirm").textContent);
  assert.equal(p.doc.active.id, "cmp-vid-confirm-ok", "the focus goes to the answer");
  assert.ok(p.announced.some((m) => /take long/.test(m)), "and it is announced");
  await p.click("cmp-vid-confirm-ok");
  const post = p.calls("/compare/video/run").find((c) => c.method === "POST");
  assert.ok(post, "after the yes it starts");
  assert.equal(post.body.confirm_long, true);
  assert.equal(p.$("cmp-vid-confirm").hidden, true);
  // a short estimate does not ask, and the request carries no confirmation
  const q = boot(src, { server: { est: EST(false) } });
  await openVid(q);
  await q.type("cmp-vid-prompt", "a boat"); await q.advance();
  await q.click("cmp-vid-start");
  const post2 = q.calls("/compare/video/run").find((c) => c.method === "POST");
  assert.ok(post2 && !("confirm_long" in post2.body), "no confirmation without a long estimate");
  // the server says it is long when the page did not know: the page asks then
  const r = boot(src, { server: { est: EST(false), runError: coded("err_cmp_vid_confirm", "This comparison is expected to take more than 10 minutes for at least one model. Confirm it to start."), runErrorStatus: 409 } });
  await openVid(r);
  await r.type("cmp-vid-prompt", "a boat"); await r.advance();
  await r.click("cmp-vid-start");
  assert.equal(r.$("cmp-vid-confirm").hidden, false, "the question is shown after the 409");
}

async function noticeScenario(src) {
  const p = boot(src, { server: { notice_ack: false } });
  await openVid(p);
  await p.type("cmp-vid-prompt", "a boat"); await p.advance();
  p.S.calls.length = 0;
  await p.click("cmp-vid-start");
  assert.equal(p.$("cmp-vid-notice").hidden, false, "the notice before the first clip");
  assert.equal(p.calls("/compare/video/run").filter((c) => c.method === "POST").length, 0, "nothing starts before it is read");
  assert.equal(p.doc.active.id, "cmp-vid-notice-ok");
  await p.click("cmp-vid-notice-ok");
  assert.ok(p.calls("/videogen/notice").length === 1, "the same flag as Create video");
  assert.equal(p.$("cmp-vid-notice").hidden, true);
  assert.ok(p.calls("/compare/video/run").some((c) => c.method === "POST"), "Understood goes on with the comparison");
  // the server says the notice was not read (another browser): the notice is shown again
  const q = boot(src, { server: { runError: coded("err_cmp_vid_notice", "Read the notice about what Buriti does not make before the first clip.") } });
  await openVid(q);
  await q.type("cmp-vid-prompt", "a boat"); await q.advance();
  await q.click("cmp-vid-start");
  assert.equal(q.$("cmp-vid-notice").hidden, false);
  // another refusal is shown as text, with an alert
  const r = boot(src, { server: { runError: coded("err_cmp_vid_ram", "Not enough free memory for Model v1: it needs about 9 GB and 1 GB can be used now. Close other programs and try again.", ["Model v1", "9 GB", "1 GB"]) } });
  await openVid(r);
  await r.type("cmp-vid-prompt", "a boat"); await r.advance();
  await r.click("cmp-vid-start");
  assert.ok(/Not enough free memory for Model v1/.test(r.$("cmp-vid-err").textContent) && r.$("cmp-vid-err").hidden === false, "the server's refusal is shown: " + r.$("cmp-vid-err").textContent);
}

async function fewScenario(src) {
  const p = boot(src, { server: { models: [V1] } });
  await openVid(p);
  assert.ok(p.$("cmp-vid-few") && /at least two video models/.test(p.$("cmp-vid-few").textContent), "the attention card");
  assert.equal(p.$("cmp-vid-start"), null, "no form with one model");
  await p.click("cmp-vid-go-models");
  assert.equal(p.modelsClicks(), 1, "the link goes to Models");
  const q = boot(src, { server: { models: [] } });
  await openVid(q);
  assert.ok(q.$("cmp-vid-few"), "no model: the same card");
  const r = boot(src, { server: { ready: false } });
  await openVid(r);
  assert.ok(r.$("cmp-vid-notready") && r.$("cmp-vid-notready").getAttribute("role") === "status");
  assert.deepEqual([...p.missing, ...q.missing, ...r.missing], [], "every text exists");
}

async function animatedScenario(src) {
  // an animated picture is shown as an image, with the saved name of its type
  const p = boot(src, { server: { blobType: "image/webp", nextRun: () => vview({ status: "done", sides: [vside("v1", { status: "done", total_ms: 5, bytes: 1, mime: "image/webp" }), vside("v2", { status: "done", total_ms: 5, bytes: 1, mime: "image/webp" })] }) } });
  await openVid(p);
  await p.type("cmp-vid-prompt", "a boat"); await p.advance();
  await p.click("cmp-vid-start"); await p.advance();
  assert.equal(p.$("cmp-vid-player-0").tag, "img");
  assert.ok(p.$("cmp-vid-player-0").getAttribute("alt"));
  await p.click("cmp-vid-save-0");
  assert.equal(p.anchors[p.anchors.length - 1].getAttribute("download"), "buriti-compare-v1-42.webp");
}

test("the three tabs: Video is the third, arrows Home End and the focus", () => tabsScenario(SRC));
test("the video tab: form, time verdict, request, polling, players, Save, a new run", () => videoScenario(SRC));
test("a run expected to take long needs a yes before it starts", () => longScenario(SRC));
test("the notice before the first clip and the refusals of the server", () => noticeScenario(SRC));
test("the video tab with one model, none or without an engine", () => fewScenario(SRC));
test("an animated picture is an image, not a player", () => animatedScenario(SRC));

// the same, for the behaviour of the screen (async scenarios run on a mutated copy of the whole source)
const SCREEN_PLANTS = [
  ["the notice is skipped", `if (!V.cat.notice_ack) { showVidNotice(); return; }`, ``, noticeScenario],
  ["the long run starts without the question", `if (vidNeedsConfirm(est)) { showVidConfirm(est); return; }`, ``, longScenario],
  ["the yes is not sent to the server", `} else body.confirm_long = true;`, `}`, longScenario],
  ["a short run is always confirmed", `if (vidNeedsConfirm(est)) { showVidConfirm(est); return; }`, `if (true) { showVidConfirm(est || { sides: [] }); return; }`, longScenario],
  ["the question does not take the focus", `if (vConfirmOk && vConfirmOk.focus) vConfirmOk.focus();`, ``, longScenario],
  ["the server's confirm answer is not handled", `if (/err_cmp_vid_confirm/.test(msg))`, `if (false)`, longScenario],
  ["the seed is not sent", `if (f.sd.seed != null) body.seed = f.sd.seed;`, ``, videoScenario],
  ["the size is not sent", `size: V.size, seconds: f.sc.seconds,`, `seconds: f.sc.seconds,`, videoScenario],
  ["the seconds are not sent", `size: V.size, seconds: f.sc.seconds,`, `size: V.size,`, videoScenario],
  ["the steps of model B are the steps of model A", `steps_b: f.sb.steps`, `steps_b: f.sa.steps`, videoScenario],
  ["the two clips are fetched swapped", `"/compare/video/result?side=" + (i === 0 ? "a" : "b")`, `"/compare/video/result?side=" + (i === 0 ? "b" : "a")`, videoScenario],
  ["a clip is fetched on every poll", `if (s.status !== "done" || V.urls[i] || V.fetching[i]) return;`, `if (s.status !== "done") return;`, videoScenario],
  ["the old clips are not freed", `if (V.urlRun !== v.run) { revokeClips(); V.urlRun = v.run; }`, `if (V.urlRun !== v.run) { V.urlRun = v.run; V.urls = [null, null]; }`, videoScenario],
  ["the cards are rebuilt on every poll", `if (!force && sig === V.sig) return;`, ``, videoScenario],
  ["the page asks the server to save", `announce(T("cmp_vid_saved"));\n  }`, `announce(T("cmp_vid_saved")); post("/compare/video/save", {}).catch(() => {});\n  }`, videoScenario],
  ["the saved name has no type", `"." + ext;`, `".bin";`, videoScenario],
  ["the time verdict is not asked", `V.estTimer = setTimeout(async () => { V.estTimer = 0; await refreshEstimate(); }, 400);`, ``, videoScenario],
  ["the form stays open while it runs", `if (e) e.disabled = vidRunning(); }`, `if (e) e.disabled = false; }`, videoScenario],
  ["the page does not go down to the results", `scrollToResults(vRes);`, ``, videoScenario],
  ["the clip has no controls", `controls: "", playsinline: ""`, `playsinline: ""`, videoScenario],
  ["an animated picture gets a player", `vidIsPlayer(V.kinds[i] || s.mime)`, `true`, animatedScenario],
  ["the hidden panel stays visible", `panelVid.hidden = !vid;`, ``, tabsScenario],
  ["the tab key does not move the focus", `if (focus) ({ text: tabText, own: tabOwn, img: tabImg, vid: tabVid })[name].focus();`, ``, tabsScenario],
  ["End does not reach the video tab", `const j = tabNav(ev.key, TABS.indexOf(TAB), TABS.length,`, `const j = tabNav(ev.key, TABS.indexOf(TAB), 2,`, tabsScenario],
  ["the video loads before the tab is opened", `    if (TAB === "vid") activateVid();\n  }\n\n  function init`, `    activateVid();\n  }\n\n  function init`, tabsScenario],
  ["one video model: no message", `h("p", { class: "hint", id: "cmp-vid-few", role: "status" }, T("cmp_vid_few"))`, `h("p", { class: "hint" })`, fewScenario],
  ["the link to Models is missing", `h("div", { class: "cmp-row" }, goModels)));\n      return;\n    }\n    const lim = vidLim();`, `));\n      return;\n    }\n    const lim = vidLim();`, fewScenario],
];
for (const [name, from, to, scenario] of SCREEN_PLANTS) {
  test("planted bug is caught (screen): " + name, async () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    await assert.rejects(() => scenario(SRC.replace(from, to)), undefined, "the scenario must fail on the mutated copy");
  });
}

// ------------------------------------------------------------------------------------------------ 3. texts and wiring
test("every text the video tab asks for has an English text, and the placeholders match", () => {
  const used = new Set();
  for (const m of SRC.matchAll(/"(cmp_vid_[a-z_]+|cmp_tab_vid)"/g)) used.add(m[1]);
  assert.ok(used.size > 50, "found the keys: " + used.size);
  for (const k of used) assert.ok(typeof KEYS[k] === "string", "missing English text: " + k);
  const need = { cmp_vid_est_line: ["name", "v"], cmp_vid_m_size: ["w", "h"], cmp_vid_m_frames: ["n", "fps"], cmp_vid_stage_denoise: ["step", "steps"], cmp_vid_faster: ["name", "x"], cmp_vid_note: ["w", "h", "seconds", "seed"], cmp_vid_a_making: ["n", "name"], cmp_vid_seconds_hint: ["max"], cmp_vid_confirm_text: ["min"], cmp_vid_err_steps: ["name", "max"], cmp_vid_err_seconds: ["max"], cmp_vid_steps_for: ["name"], cmp_vid_save_for: ["name"], cmp_vid_alt: ["name"] };
  for (const [k, vars] of Object.entries(need)) for (const v of vars) assert.ok(KEYS[k].includes("{" + v + "}"), `${k} lacks {${v}}`);
});

test("every error code of video.rs has an English text with the same placeholders", () => {
  const codes = new Map();
  for (const m of VIDEO_RS.matchAll(/coded\("(err_[a-z_]+)", &\[([^\]]*)\]/g)) codes.set(m[1], m[2].trim() ? m[2].split(",").length : 0);
  for (const m of rd("src", "compare", "video_glue.rs").matchAll(/coded\("(err_[a-z_]+)", &\[([^\]]*)\]/g)) codes.set(m[1], m[2].trim() ? m[2].split(",").length : 0);
  assert.ok(codes.size >= 16, "found the codes: " + [...codes.keys()]);
  for (const [code, n] of codes) {
    assert.ok(typeof KEYS[code] === "string", "missing: " + code);
    for (let i = 0; i < n; i++) assert.ok(KEYS[code].includes("{" + i + "}"), `${code} lacks {${i}}`);
  }
});

test("wiring: routes, the owner-only gate, the busy rules and the seam to Create video", () => {
  const api = rd("src", "compare", "api.rs");
  assert.ok(api.includes(".merge(super::video::routes())") && api.includes("super::video::any_running_on(st.port)"), "the text comparison waits for a video comparison");
  assert.ok(rd("src", "compare", "images.rs").includes("super::video::any_running_on(st.port)"), "the image comparison waits too");
  const mod = rd("src", "compare", "mod.rs");
  assert.ok(mod.includes("pub mod video;") && mod.includes("pub mod video_glue;") && mod.includes("mod video_tests;") && mod.includes("mod video_http_tests;"));
  const lan = rd("src", "lan.rs");
  for (const p of ["models", "estimate", "job", "result"]) assert.ok(lan.includes('classify("/api/compare/video/' + p + '", &Method::GET), Kind::Manage'), p);
  for (const p of ["run", "cancel"]) assert.ok(lan.includes('classify("/api/compare/video/' + p + '", &Method::POST), Kind::Manage'), p);
  const lanTests = rd("src", "lan", "http_tests.rs");
  for (const p of ["models", "estimate", "run", "job", "cancel", "result"]) assert.ok(lanTests.includes("/api/compare/video/" + p), "refusal list of the gate tests: " + p);
  for (const r of ['"/compare/video/models"', '"/compare/video/estimate"', '"/compare/video/run"', '"/compare/video/job"', '"/compare/video/cancel"', '"/compare/video/result"']) assert.ok(VIDEO_RS.includes(r), r);
  // nothing is recorded in the Create video gallery; the file never names videogen (the seam is video_glue.rs)
  assert.ok(!/videogen/.test(VIDEO_RS.replace(/\/\/[^\n]*/g, "")), "video.rs does not name videogen");
  assert.ok(!/gallery\.record|\.record\(/.test(VIDEO_RS.replace(/\/\/[^\n]*/g, "")), "nothing is recorded in the gallery");
  assert.ok(/host\.notice_read\(&st, &headers\)/.test(VIDEO_RS) && /host\.check_prompt\(/.test(VIDEO_RS) && /ram_refusal\(&host/.test(VIDEO_RS), "notice, blocklist and memory verdict come from Create video");
  assert.ok(/if !b\.confirm_long/.test(VIDEO_RS) && /err_cmp_vid_confirm/.test(VIDEO_RS), "the server asks for the confirmation too");
  assert.ok(!SRC.includes('"/compare/video/save"'), "there is no save route: Save is a browser download");
  const glue = rd("src", "compare", "video_glue.rs");
  assert.ok(/blocks_others/.test(glue) && /uses_model/.test(glue), "the glue lists what Create video must call");
});

test("every planted bug of the Rust side is in the code and in the list of the tests", () => {
  const unit = rd("src", "compare", "video_tests.rs");
  for (let n = 1; n <= 21; n++) {
    assert.ok(new RegExp("plant\\(" + n + "\\)").test(VIDEO_RS), "plant " + n + " is in video.rs");
    assert.ok(new RegExp("^//!\\s+" + n + " ", "m").test(unit), "plant " + n + " is listed with its test in video_tests.rs");
  }
  assert.equal((VIDEO_RS.match(/std::env::var\("BURITI_PLANT_A23_CMPVID"\)/g) || []).length, 1, "one variable");
  assert.ok(!/plant\(22\)/.test(VIDEO_RS), "no plant beyond the list");
});

test("accessibility rules of the project in the video tab", () => {
  assert.ok(!SRC.includes("innerHTML") && !SRC.includes("insertAdjacentHTML"), "no HTML is built from text");
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "button without type: " + m[1]);
  assert.ok(!/h\("section"/.test(SRC), "no <section> inside the screen (the page CSS hides it)");
  assert.ok(!/setInterval\(/.test(SRC), "no timer that repaints on its own");
  assert.ok(/alt: T\("cmp_vid_alt"/.test(SRC) && /"aria-label": T\("cmp_vid_alt"/.test(SRC), "the clips have a name for a screen reader");
  assert.ok(/id: "cmp-vid-confirm", role: "group", "aria-labelledby"/.test(SRC) && /id: "cmp-vid-notice", role: "group", "aria-labelledby"/.test(SRC), "the cards are labelled groups");
  assert.ok(/role: "alert", hidden: ""/.test(SRC), "errors are alerts");
  assert.ok(/video\.cmp-vid/.test(SRC) && /@media \(max-width:600px\)/.test(SRC), "the clips fit a phone");
});
