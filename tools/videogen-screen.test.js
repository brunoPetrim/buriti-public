// Test of the Create video screen (web/videogen-create.js) against the contract of the /api/videogen/* routes (round a23 rule 21), with a small fake DOM,
// a fake fetch and fake timers: no browser, no server. The scenarios are plain functions that also run against MUTATED copies of the source with a bug
// planted on purpose (wrong frames rule, no confirmation of a long run, a notice that does not continue the click, a Cancel that is not wired, the
// wrong player for a format, ...): every planted bug must make its scenario fail. English texts come from the app itself (tools/lib-i18n-en.js).
// Run: node --test tools/videogen-screen.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..", "web");
const SRC = fs.readFileSync(path.join(WEB, "videogen-create.js"), "utf8").split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const INDEX = fs.readFileSync(path.join(WEB, "index.html"), "utf8");
const KEYS = require("./lib-i18n-en").english();
// before the lead merges the round the new texts are only in the agent's NEW-I18N-KEYS.json
// (beside the checkout, or the file named by BURITI_NEW_I18N_KEYS)
for (const p of [path.join(__dirname, "..", "..", "NEW-I18N-KEYS.json"), process.env.BURITI_NEW_I18N_KEYS].filter(Boolean)) { if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in KEYS) || p === process.env.BURITI_NEW_I18N_KEYS) KEYS[k] = v; }
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 8) { for (let i = 0; i < n; i++) await tick(); }

class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) { this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.className = ""; this.value = ""; this.checked = false; this.style = {}; this.onclick = null; this.onchange = null; this.oninput = null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get parentNode() { return this.parent; }
  get tagName() { return this.tag.toUpperCase(); }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in videogen-create.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.append(...ns); }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  focus() { this.ownerDoc.active = this; }
  click() { if (this.onclick) this.onclick({ preventDefault() {} }); }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  find(pred) { let r = null; this.walk((n) => { if (!r && pred(n)) r = n; }); return r; }
}
function makeDoc() {
  const doc = { active: null };
  doc.createElement = (tag) => { const e = new El(tag); e.ownerDoc = doc; return e; };
  doc.createTextNode = (s) => new Text(s);
  doc.body = doc.createElement("body");
  doc.getElementById = (id) => doc.body.find((n) => n.id === id);
  return doc;
}
function cut(re, what) { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; }
const PAGE_FUNCS = [
  cut(/^function safeHref\(u\) \{[\s\S]*?\n\}/m, "safeHref()"),
  cut(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  cut(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  cut(/^const post = [^\r\n]*/m, "post()"),
].join("\n");

const ENTRY = (o) => Object.assign({
  id: "wan-test", name: "Test video", family: "Wan", license: "Apache-2.0", size: 9e9, ram_mb: 12000, steps: 4, max_steps: 50, guidance: 5, fps: 16,
  frames_default: 17, frames_max: 81, sizes: ["320x192", "480x272"], default_size: "320x192", seconds_note: "", format: "mp4", experimental: false, native: true,
  installed: true, installing: false, generating: false, fit: { verdict: "fits" },
}, o || {});
const CATALOG = (o) => Object.assign({ ready: true, busy: false, entries: [ENTRY()], steps_max: 50, prompt_max: 4000, seed_max: 9007199254740991, cpu_gflops: 80 }, o || {});
const EST_OK = { seconds: 90, time_verdict: "ok", mem_mb: 6000, mem_verdict: "fits", free_mb: 10000 };
// The fixtures above are written as the screen paints them; the fake server answers GET /videogen/estimate with the names the REAL server
// sends (src/videogen/api.rs estimate_route and verdict.rs time_json: { time: { total_s, fast_total_s, class, ... }, fit: { verdict,
// needed_mb, available_mb }, size_warning }). Before a76 the fake answered a field `estimate` of the catalog that the real server never had.
const SERVER_CLASS = { ok: "minutes", slow: "hours", hopeless: "hopeless" };
const asServer = (e, warn) => ({
  time: { total_s: e.seconds, fast_total_s: e.fast_seconds != null ? e.fast_seconds : e.seconds, class: SERVER_CLASS[e.time_verdict] || e.time_verdict, lower_bound: false, words: "coded" },
  fit: { verdict: e.mem_verdict, needed_mb: e.mem_mb, available_mb: e.free_mb },
  size_warning: warn ? "coded warning" : null,
});
const IDLE = { state: "idle", stage: "", step: 0, steps: 0, elapsed_ms: 0, eta_ms: 0, error: null, seed: null, model: null, job: 0 };
const job = (o) => Object.assign({ state: "running", stage: "text", step: 0, steps: 4, elapsed_ms: 1000, eta_ms: 0, error: null, seed: 777, model: "wan-test", job: 1, format: "mp4" }, o || {});

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const root = doc.createElement("div"); root.setAttribute("id", "vid-screen"); doc.body.append(root);
  const S = { gallery: { keep_videos: false, cap_mb: 500, used_bytes: 0, notice_ack: true, items: [] }, calls: [], catalog: CATALOG(), status: Object.assign({}, IDLE), estimate: EST_OK, resultType: "video/mp4", generateError: null };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0; const tabsCalled = [], announced = [], missing = new Set(), anchors = [], created = [], revoked = [];
  const resp = (status, body, headers) => ({ ok: status < 400, status, statusText: "x", headers: { get: (k) => (headers || {})[String(k).toLowerCase()] || null }, json: async () => body, text: async () => JSON.stringify(body), blob: async () => ({ size: 5, type: (headers || {})["content-type"] || "" }) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    const base = p.split("?")[0];
    if (base === "/videogen/catalog") return resp(200, S.catalog);
    if (base === "/videogen/estimate") {
      if (S.holdFirst && !S.held) { S.held = true; await S.holdFirst; }
      const size = decodeURIComponent((/[?&]size=([^&]*)/.exec(p) || [])[1] || ""), en = S.catalog.entries.find((x) => p.includes("model=" + x.id + "&")) || S.catalog.entries[0];
      return resp(200, asServer(typeof S.estimate === "function" ? S.estimate(p) : S.estimate, (en.sizes_small || []).includes(size)));
    }
    if (base === "/videogen/job") return resp(200, S.status);
    if (base === "/videogen/generate") { if (S.generateError) return resp(409, S.generateError); S.status = job(); return resp(200, S.status); }
    if (base === "/videogen/cancel") { S.status = Object.assign({}, S.status, { state: "stopping" }); return resp(200, { stopping: true }); }
    if (base === "/videogen/result") return resp(200, "bytes", { "content-type": S.resultType });
    if (base === "/videogen/gallery") return resp(200, S.gallery);
    if (base === "/videogen/notice") { S.gallery.notice_ack = true; return resp(200, { ok: true }); }
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console, LANG: "en",
    t: (k) => { if (!(k in KEYS)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => String(m), announce: (m) => announced.push(m),
    setTimeout: (f, ms) => { timers.push({ id: ++tid, f, ms }); return tid; },
    clearTimeout: (id) => { const i = timers.findIndex((x) => x.id === id); if (i >= 0) timers.splice(i, 1); },
    URL: { createObjectURL: (b) => { created.push(b); return "blob:" + created.length; }, revokeObjectURL: (u) => revoked.push(u) },
    FileReader: class { readAsDataURL(f) { this.result = "data:" + f.type + ";base64," + f.name; this.onload(); } },
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp, Infinity, I18N: { en: KEYS }, tab: (n) => { tabsCalled.push(n); },
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  const origAppend = doc.body.append.bind(doc.body);
  doc.body.append = (...ns) => { for (const n of ns) if (n.tag === "a") anchors.push(n); origAppend(...ns); };
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, anchors, created, revoked, root, tabs: tabsCalled,
    $: (id) => doc.getElementById(id),
    calls: (prefix) => S.calls.filter((c) => c.path.startsWith(prefix)),
    async ready() { await settle(); await page.flushTimers(); return page; },
    // run the pending timers (the estimate is asked after a short delay)
    async flushTimers() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async advance() { await page.flushTimers(); },
    async click(id) { page.$(id).click(); await settle(); },
    async type(id, v) { const e = page.$(id); e.value = v; if (e.oninput) e.oninput(); await settle(2); await page.flushTimers(); },
    text: (id) => (page.$(id) ? page.$(id).textContent : null),
  };
  return page;
}
const boot0 = (src, o) => boot(src, o).ready();
const disabled = (el) => el.getAttribute("aria-disabled") === "true";
const PURE = (src) => { const ctx = { window: {}, document: { getElementById: () => null }, setTimeout() { return 1; }, clearTimeout() {}, t: (k) => k }; ctx.window = ctx; vm.createContext(ctx); vm.runInContext(src, ctx); return ctx.vidPure; };

const SCEN = {
  async framesRule(src) { // seconds -> 4k+1 frames at the fps of the model, clamped to [5, frames_max]
    const f = PURE(src);
    assert.equal(f.framesForSeconds(1, 16, 81), 17);
    assert.equal(f.framesForSeconds(5, 16, 81), 81);
    assert.equal(f.framesForSeconds(2, 24, 121), 49);
    assert.equal(f.framesForSeconds(0.1, 16, 81), 5, "never below 5 frames");
    assert.equal(f.framesForSeconds(30, 16, 81), 81, "never above the model's maximum");
    assert.equal(f.framesForSeconds(30, 16, 83), 81, "the maximum itself is rounded down to 4k+1");
    for (let s = 0.3; s < 6; s += 0.37) assert.equal((f.framesForSeconds(s, 16, 81) - 1) % 4, 0, "4k+1 for " + s);
    assert.equal(f.secondsForFrames(17, 16), 1.1);
    assert.deepEqual(Array.from(f.durParts(45)), ["vid_dur_sec", 45]);
    assert.deepEqual(Array.from(f.durParts(3600)), ["vid_dur_min", 60]);
    assert.deepEqual(Array.from(f.durParts(3 * 3600)), ["vid_dur_hour", 3]);
    assert.deepEqual(Array.from(f.durParts(5 * 86400)), ["vid_dur_day", 5]);
    assert.equal(f.formatOf("video/mp4", "webp"), "mp4"); assert.equal(f.formatOf("image/webp", "mp4"), "webp"); assert.equal(f.formatOf("", "apng"), "apng"); assert.equal(f.formatOf("", "xx"), "mp4");
  },
  async bodyAndVerdict(src) { // the request carries frames (not seconds); the verdict is in words and follows the settings
    const p = await boot0(src);
    assert.equal(p.$("vid-seconds").value, "1.1", "the default length is the model's default frames in seconds");
    assert.match(p.text("vid-frames-hint"), /17 frames at 16 frames per second/);
    assert.match(p.text("vid-verdict-time"), /Estimated time: about 90 seconds on this computer\./);
    assert.match(p.text("vid-verdict-mem"), /Memory: it fits \(5\.9 GB needed, 9\.8 GB free\)\./);
    await p.type("vid-prompt", "A red kite");
    await p.type("vid-seconds", "2");
    assert.match(p.text("vid-frames-hint"), /33 frames/);
    assert.equal(p.calls("/videogen/catalog?").length, 0, "the catalog route has no estimate: it is never asked with a question");
    const asked = p.calls("/videogen/estimate?").pop().path;
    assert.match(asked, /guidance=5/, "the guidance goes along: above 1 it doubles the work");
    assert.match(asked, /model=wan-test/); assert.match(asked, /size=320x192/); assert.match(asked, /frames=33/); assert.match(asked, /steps=4/, "the estimate is asked for the current settings");
    await p.click("vid-go");
    const g = p.calls("/videogen/generate");
    assert.equal(g.length, 1);
    assert.deepEqual(g[0].body, { model: "wan-test", prompt: "A red kite", size: "320x192", frames: 33, steps: 4, guidance: 5, keep_prompt: false, negative_prompt: "" });
    assert.ok(disabled(p.$("vid-go")) && /being made/.test(p.text("vid-why")), "while it runs Create is off");
  },
  async negativePrompt(src) { // the default negative prompt of the model is shown, editable, sent as it stands, restorable, and comes back with a recipe
    const DEF = "default negative of the family";
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ default_negative: DEF })] }) } });
    assert.equal(p.$("vid-neg").value, DEF, "the field starts with the default of the model");
    assert.ok(p.doc.body.find((n) => n.tag === "label" && n.attrs.for === "vid-neg"), "the field has a label");
    assert.ok(disabled(p.$("vid-neg-reset")), "reset is off while the text is the default");
    await p.type("vid-prompt", "A red kite");
    await p.click("vid-go");
    assert.equal(p.calls("/videogen/generate")[0].body.negative_prompt, DEF, "the default is sent when the field is left as is");
    const q = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ default_negative: DEF })] }) } });
    await q.type("vid-prompt", "A red kite");
    await q.type("vid-neg", "blurry");
    assert.ok(!disabled(q.$("vid-neg-reset")), "reset is on once the text changed");
    await q.click("vid-neg-reset");
    assert.equal(q.$("vid-neg").value, DEF, "reset restores the default");
    assert.ok(q.announced.some((m) => /default/i.test(m)), "reset is announced");
    await q.type("vid-neg", "");
    await q.click("vid-go");
    assert.equal(q.calls("/videogen/generate")[0].body.negative_prompt, "", "an emptied field is sent empty (none on purpose)");
    // a model without a default starts empty
    const r = await boot0(src);
    assert.equal(r.$("vid-neg").value, "");
    // a recipe brings its negative prompt back
    const g = { keep_videos: false, cap_mb: 500, used_bytes: 0, notice_ack: true, items: [{ id: "a1", created: 1, prompt: "p", negative: "from the recipe", seed: 5, steps: 4, guidance: 5, model: "wan-test", width: 320, height: 192, frames: 17, fps: 16, has_video: false, bytes: 0, content_type: "video/mp4" }] };
    const s = await boot0(src, { server: { gallery: g, catalog: CATALOG({ entries: [ENTRY({ default_negative: DEF })] }) } });
    const btn = s.$("vid-gal-use-a1");
    assert.ok(btn, "a button of the recipe row");
    btn.click(); await settle();
    assert.equal(s.$("vid-neg").value, "from the recipe", "the recipe negative prompt is put back");
  },
  async verdictWords(src) { // ok / slow / hopeless / unknown and the three memory verdicts, each in its own words
    const cases = [
      [{ seconds: 7200 * 2, time_verdict: "slow", mem_verdict: "tight", mem_mb: 9000, free_mb: 9500 }, /about 4 hours\. That is slow on this computer/, /Memory: tight/],
      [{ seconds: 5 * 86400, time_verdict: "hopeless", mem_verdict: "no_fit", mem_mb: 20000, free_mb: 8000 }, /about 5 days\. On this computer that is not practical/, /Memory: not enough/],
      [{ seconds: 0, time_verdict: "weird", mem_verdict: "fits", mem_mb: 1, free_mb: 2 }, /could not be estimated/, /Memory: it fits/],
    ];
    for (const [est, tre, mre] of cases) {
      const p = await boot0(src, { server: { estimate: est } });
      assert.match(p.text("vid-verdict-time"), tre); assert.match(p.text("vid-verdict-mem"), mre);
    }
    // a verdict is not trusted while the settings changed and the answer is still on its way
    const p = await boot0(src);
    await p.type("vid-prompt", "x");
    p.$("vid-seconds").value = "3"; p.$("vid-seconds").oninput();
    assert.match(p.text("vid-verdict-time"), /Estimating the time/, "old words are not shown for new settings");
    await p.flushTimers();
    assert.match(p.text("vid-verdict-time"), /about 90 seconds/);
    // memory that does not fit blocks Create and says why
    const q = await boot0(src, { server: { estimate: { seconds: 60, time_verdict: "ok", mem_verdict: "no_fit", mem_mb: 30000, free_mb: 5000 } } });
    await q.type("vid-prompt", "x");
    assert.ok(disabled(q.$("vid-go"))); assert.match(q.text("vid-why"), /not have enough free memory/);
    await q.click("vid-go"); assert.equal(q.calls("/videogen/generate").length, 0);
  },
  async stale(src) { // an answer to an older question never replaces the answer to the newer one
    let release = null; const gate = new Promise((r) => { release = r; });
    const p = await boot0(src, { server: { estimate: (url) => (/frames=33/.test(url) ? { seconds: 33, time_verdict: "ok", mem_verdict: "fits", mem_mb: 1, free_mb: 2 } : EST_OK) } });
    p.S.holdFirst = gate; p.S.held = false;
    p.$("vid-seconds").value = "1"; p.$("vid-seconds").oninput();   // question A (17 frames): its answer is held back
    await p.flushTimers();
    p.$("vid-seconds").value = "2"; p.$("vid-seconds").oninput();   // question B (33 frames): answered at once
    await p.flushTimers();
    assert.match(p.text("vid-verdict-time"), /about 33 seconds/);
    release(); await settle();
    assert.match(p.text("vid-verdict-time"), /about 33 seconds/, "the late answer to the older question is dropped");
  },
  async longRunConfirm(src) { // more than 10 minutes, or hopeless: a confirmation card first; Cancel does not start
    for (const est of [{ seconds: 3600, time_verdict: "slow", mem_verdict: "fits", mem_mb: 1, free_mb: 2 }, { seconds: 90, time_verdict: "hopeless", mem_verdict: "fits", mem_mb: 1, free_mb: 2 }]) {
      const p = await boot0(src, { server: { estimate: est } });
      await p.type("vid-prompt", "x");
      await p.click("vid-go");
      assert.equal(p.calls("/videogen/generate").length, 0, "nothing starts before the confirmation");
      assert.ok(!p.$("vid-confirm").hidden, "the confirmation card is shown");
      assert.equal(p.$("vid-confirm-go").tag, "button");
      if (est.time_verdict === "hopeless") assert.match(p.text("vid-confirm-h"), /not practical/); else assert.match(p.text("vid-confirm-t"), /about 1 hours|about 60 minutes/);
      await p.click("vid-confirm-no");
      assert.ok(p.$("vid-confirm").hidden); assert.equal(p.calls("/videogen/generate").length, 0);
      await p.click("vid-go"); await p.click("vid-confirm-go");
      assert.equal(p.calls("/videogen/generate").length, 1, "Start anyway starts");
      assert.ok(p.$("vid-confirm").hidden);
    }
    // a short run does not ask
    const q = await boot0(src); await q.type("vid-prompt", "x"); await q.click("vid-go");
    assert.equal(q.calls("/videogen/generate").length, 1); assert.ok(q.$("vid-confirm").hidden);
    // the confirmation is for ONE run: after it the next long run asks again
    const r = await boot0(src, { server: { estimate: { seconds: 3600, time_verdict: "slow", mem_verdict: "fits", mem_mb: 1, free_mb: 2 } } });
    await r.type("vid-prompt", "x"); await r.click("vid-go"); await r.click("vid-confirm-go");
    r.S.status = job({ state: "done", has_result: true }); await r.advance(); await r.advance();
    await r.click("vid-go");
    assert.ok(!r.$("vid-confirm").hidden, "asks again");
  },
  async notice(src) { // the notice shows first and "I understand" continues the click
    const p = await boot0(src, { server: { gallery: { keep_videos: false, cap_mb: 500, used_bytes: 0, notice_ack: false, items: [] } } });
    await p.type("vid-prompt", "x");
    await p.click("vid-go");
    assert.ok(!p.$("vid-notice").hidden, "the notice appears"); assert.equal(p.calls("/videogen/generate").length, 0);
    assert.equal(p.doc.active, p.$("vid-notice-ok"), "focus goes to the button");
    await p.click("vid-notice-ok");
    assert.equal(p.calls("/videogen/notice").length, 1); assert.ok(p.$("vid-notice").hidden);
    assert.equal(p.calls("/videogen/generate").length, 1, "the click goes on, no second click");
  },
  async progressAndCancel(src) { // stages, elapsed, ETA, one announcement per stage, Cancel posts and shows Stopping
    const p = await boot0(src);
    await p.type("vid-prompt", "x");
    await p.click("vid-go");
    assert.ok(!p.$("vid-stop").hidden, "Cancel is visible while it runs");
    const seq = [job({ stage: "text" }), job({ stage: "denoise", step: 0, elapsed_ms: 5000 }), job({ stage: "denoise", step: 2, elapsed_ms: 125000, eta_ms: 130000 }), job({ stage: "decode", step: 4 })];
    const lines = [];
    for (const s of seq) { p.S.status = s; await p.advance(); lines.push(p.text("vid-line")); }
    assert.match(lines[0], /Reading the text… · 1 seconds? so far/);
    assert.match(lines[1], /Making the frames: step 1 of 4 · 5 seconds so far/);
    assert.match(lines[2], /step 3 of 4 · 2 minutes so far · about 2 minutes left/, "elapsed and ETA in words");
    assert.match(lines[3], /Decoding the video…/);
    assert.deepEqual(p.announced.slice(-3), ["Reading the text…", "Making the frames (4 steps)…", "Decoding the video…"], "announced at stage changes only");
    assert.equal(p.$("vid-bar").getAttribute("aria-label"), "Video progress");
    await p.click("vid-stop");
    assert.equal(p.calls("/videogen/cancel").length, 1, "Cancel posts");
    assert.match(p.text("vid-stop"), /Stopping/); assert.ok(disabled(p.$("vid-stop")));
    p.S.status = job({ state: "stopped" }); await p.advance();
    assert.match(p.text("vid-line"), /Stopped\./); assert.equal(p.calls("/videogen/result").length, 0, "no result for a stopped job");
  },
  async resultPerFormat(src) { // mp4 -> <video controls>; webp and apng -> <img>; Save has the right extension; again fills the form
    for (const [type, fmt, ext, video] of [["video/mp4", "mp4", "mp4", true], ["image/webp", "webp", "webp", false], ["image/apng", "apng", "apng", false]]) {
      const p = await boot0(src, { server: { resultType: type } });
      await p.type("vid-prompt", "A red kite"); await p.type("vid-seconds", "2");
      await p.click("vid-go");
      p.S.status = job({ state: "done", stage: "decode", has_result: true, format: fmt, result_id: "r1" });
      await p.advance();
      assert.equal(p.calls("/videogen/result").length, 1);
      assert.match(p.calls("/videogen/result")[0].path, /id=r1/);
      assert.ok(!p.$("vid-result").hidden);
      assert.equal(!p.$("vid-video").hidden, video, "video element only for mp4"); assert.equal(!p.$("vid-anim").hidden, !video, "img element only for webp/apng");
      assert.ok((video ? p.$("vid-video") : p.$("vid-anim")).getAttribute("src") === "blob:1");
      assert.ok(video ? "controls" in p.$("vid-video").attrs : true, "the player has controls");
      assert.equal(p.$("vid-video").getAttribute("aria-label"), "A red kite");
      assert.match(p.text("vid-meta"), new RegExp("33 frames at 16 fps . " + fmt));
      await p.click("vid-save");
      assert.equal(p.anchors.length, 1); assert.equal(p.anchors[0].getAttribute("download"), "buriti-video-777." + ext, "the right extension");
      // a new run drops the old video
      p.$("vid-prompt").value = "other";
      await p.click("vid-go");
      assert.ok(p.revoked.includes("blob:1"), "the old blob is released");
      assert.ok(p.$("vid-result").hidden);
      // use these settings again
      p.S.status = Object.assign({}, IDLE); p.$("vid-seconds").value = "4"; p.$("vid-seed").value = "5";
      await p.advance();
      await p.click("vid-again");
      assert.equal(p.$("vid-seed").value, "777"); assert.equal(p.$("vid-seconds").value, "2.1"); assert.equal(p.$("vid-prompt").value, "other");
    }
  },
  async busy(src) { // a job started elsewhere: the screen follows it and Create says why it is off
    const p = await boot0(src, { server: { status: job({ job: 9 }) } });
    await p.type("vid-prompt", "x");
    assert.ok(disabled(p.$("vid-go"))); assert.match(p.text("vid-why"), /being made/);
    assert.ok(!p.$("vid-stop").hidden);
    await p.click("vid-go"); assert.equal(p.calls("/videogen/generate").length, 0);
    p.S.status = job({ job: 9, state: "done", format: "webp" }); await p.advance();
    assert.ok(!disabled(p.$("vid-go")));
  },
  async noModel(src) { // the attention card with a link to Models, the list is disabled
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } });
    assert.ok(!p.$("vid-nomodel").hidden); assert.ok(p.$("vid-nomodel").className.includes("warn"));
    assert.ok(p.$("vid-model").disabled); assert.equal(p.$("vid-model").children[0].textContent, "No model downloaded");
    assert.ok(disabled(p.$("vid-go"))); assert.match(p.text("vid-why"), /Download a video model in Models/);
    await p.click("vid-nomodel-btn"); assert.deepEqual(p.tabs, ["models"]);
    const q = await boot0(src); assert.ok(q.$("vid-nomodel").hidden);
  },
  async picture(src) { // image to video: a PNG or JPEG goes as a data URL; wrong type or size is refused; it can be removed
    const p = await boot0(src);
    assert.ok(!disabled(p.$("vid-i2v")));
    assert.equal(p.$("vid-i2v-file").getAttribute("accept"), "image/png,image/jpeg");
    assert.ok(p.$("vid-i2v-pic").hidden);
    let opened = 0; p.$("vid-i2v-file").onclick = () => opened++;
    await p.click("vid-i2v"); assert.equal(opened, 1, "the button opens the file chooser");
    const choose = async (f) => { const i = p.$("vid-i2v-file"); i.files = [f]; i.onchange(); await settle(); };
    await p.type("vid-prompt", "x");
    await choose({ name: "a.gif", type: "image/gif", size: 10 });
    assert.ok(p.$("vid-i2v-pic").hidden); assert.match(p.text("vid-err"), /not a PNG or JPEG/);
    await choose({ name: "big.png", type: "image/png", size: 6 * 1024 * 1024 });
    assert.ok(p.$("vid-i2v-pic").hidden); assert.match(p.text("vid-err"), /larger than 5 MB/);
    await choose({ name: "cat.png", type: "image/png", size: 10 });
    assert.ok(!p.$("vid-i2v-pic").hidden); assert.match(p.text("vid-i2v-name"), /cat\.png/);
    assert.equal(p.$("vid-i2v-img").getAttribute("src"), "data:image/png;base64,cat.png");
    assert.ok(p.$("vid-i2v-img").getAttribute("alt"));
    assert.ok(p.announced.includes("Picture added."));
    await p.click("vid-go");
    assert.equal(p.calls("/videogen/generate")[0].body.image, "data:image/png;base64,cat.png");
    const q = await boot0(src);
    const i = q.$("vid-i2v-file"); i.files = [{ name: "d.jpg", type: "image/jpeg", size: 10 }]; i.onchange(); await settle();
    await q.click("vid-i2v-remove");
    assert.ok(q.$("vid-i2v-pic").hidden); assert.equal(q.doc.active, q.$("vid-i2v"));
    await q.type("vid-prompt", "x"); await q.click("vid-go");
    assert.ok(!("image" in q.calls("/videogen/generate")[0].body), "a removed picture is not sent");
  },
  async pictureRecipe(src) { // a recipe says it came from a picture and asks for it again; one without drops the chosen picture
    const item = (o) => Object.assign({ id: "a1", created: 1, prompt: "p", negative: null, seed: 5, steps: 4, guidance: 5, model: "wan-test", width: 320, height: 192, frames: 17, fps: 16, has_video: false, bytes: 0, content_type: "video/mp4" }, o);
    const g = { keep_videos: false, cap_mb: 500, used_bytes: 0, notice_ack: true, items: [item({ from_picture: true }), item({ id: "b2", from_picture: false })] };
    const p = await boot0(src, { server: { gallery: g } });
    assert.match(p.text("vid-gal-a1"), /Started from a picture/);
    assert.doesNotMatch(p.text("vid-gal-b2"), /Started from a picture/);
    await p.click("vid-gal-use-a1");
    assert.match(p.text("vid-msg"), /Choose it again/);
    const i = p.$("vid-i2v-file"); i.files = [{ name: "c.png", type: "image/png", size: 1 }]; i.onchange(); await settle();
    assert.ok(p.$("vid-msg").hidden, "the request for the picture goes away");
    await p.click("vid-gal-use-a1");
    assert.ok(!p.$("vid-i2v-pic").hidden, "the chosen picture stays for a recipe that used one");
    await p.click("vid-gal-use-b2");
    assert.ok(p.$("vid-i2v-pic").hidden, "a recipe without a picture drops it");
  },
  async i2vAndOpen(src) { // openCreateVideo chooses the model and opens the screen
    const two = CATALOG({ entries: [ENTRY(), ENTRY({ id: "wan-b", name: "Second video", sizes: ["640x352"], default_size: "640x352", experimental: true })] });
    const p = await boot0(src, { server: { catalog: two } });
    assert.equal(p.$("vid-i2v").getAttribute("aria-describedby"), "vid-i2v-hint"); assert.match(p.text("vid-i2v-hint"), /first frame/);
    p.ctx.openCreateVideo("wan-b"); await settle();
    assert.equal(p.$("vid-model").value, "wan-b"); assert.deepEqual(p.tabs, ["vid"]); assert.equal(p.$("vid-size").value, "640x352");
    assert.equal(p.$("vid-model").children[1].textContent, "Second video (experimental)");
    assert.ok(!p.$("vid-exp").hidden, "the experimental note is shown");
    assert.ok(p.announced.some((m) => /Second video chosen/.test(m)));
  },
  async serverNames(src) { // a76: the answer of the estimate route is read by the names the real server sends
    const f = PURE(src);
    const real = { time: { size: "480x256", frames: 9, steps: 30, tokens: 360, total_s: 4456, fast_total_s: 1374, class: "hours", gflops: 46, gflops_source: "calibrated", lower_bound: false, words: "x" }, fit: { verdict: "tight", needed_mb: 4700, available_mb: 5000, reason: "x" }, size_warning: null };
    assert.deepStrictEqual(JSON.parse(JSON.stringify(f.estOf(real))), { seconds: 4456, fast_seconds: 1374, time_verdict: "slow", mem_verdict: "tight", mem_mb: 4700, free_mb: 5000, small: false });
    const cls = (c, s) => f.estOf({ time: { total_s: s == null ? 100 : s, class: c }, fit: {} }).time_verdict;
    assert.deepStrictEqual([cls("minutes"), cls("hours"), cls("days"), cls("hopeless"), cls("nonsense"), cls("minutes", 0)], ["ok", "slow", "hopeless", "hopeless", "unknown", "unknown"]);
    assert.equal(f.estOf({ time: { total_s: 50, fast_total_s: 50, class: "minutes" } }).fast_seconds, null, "no range when both ends are the same");
    assert.equal(f.estOf({ time: { total_s: 50, fast_total_s: 90, class: "minutes" } }).fast_seconds, null, "the fast end is never above the slow one");
    assert.equal(f.estOf({ time: { total_s: 50, class: "minutes" }, size_warning: "w" }).small, true);
    assert.equal(f.estOf(null), null); assert.equal(f.estOf({ entries: [] }), null, "an answer without a time is no estimate");
    assert.equal(f.itemSize({ width: 480, height: 256 }), "480x256"); assert.equal(f.itemSize({ size: "640x352" }), "640x352"); assert.equal(f.itemSize({}), "");
    // on the page: the range is written as "A to B" and the slow end decides the confirmation
    const p = await boot0(src, { server: { estimate: { seconds: 4456, fast_seconds: 1374, time_verdict: "slow", mem_verdict: "fits", mem_mb: 4700, free_mb: 9000 } } });
    assert.match(p.text("vid-verdict-time"), /Estimated time: about 23 minutes to 74 minutes\. That is slow on this computer/);
    await p.type("vid-prompt", "x"); await p.click("vid-go");
    assert.ok(!p.$("vid-confirm").hidden, "74 minutes asks first");
    assert.match(p.text("vid-confirm-t"), /about 23 minutes to 74 minutes/);
    // a kept clip is asked from the route the server has, under the id of its recipe, and its size is read from width and height
    const g = { keep_videos: true, cap_mb: 500, used_bytes: 9, notice_ack: true, items: [{ id: "a1b2c3d4e5f60718", created: 1, prompt: "p", negative: null, seed: 5, steps: 4, guidance: 5, model: "wan-test", width: 480, height: 272, frames: 17, fps: 16, engine: "0.9.13", has_video: true, bytes: 9, content_type: "image/webp", from_picture: false }] };
    const q = await boot0(src, { server: { gallery: g, resultType: "image/webp" } });
    assert.match(q.text("vid-gal-a1b2c3d4e5f60718"), /480 x 272/, "the size of the recipe is shown");
    await q.click("vid-gal-play-a1b2c3d4e5f60718");
    assert.equal(q.calls("/videogen/result?id=a1b2c3d4e5f60718").length, 1, "the kept clip comes from the result route");
    assert.equal(q.S.calls.filter((c) => /^no route/.test(c.path)).length, 0);
    assert.ok(!q.S.calls.some((c) => c.path.startsWith("/videogen/gallery/video")), "a route the server does not have is not asked");
    await q.click("vid-gal-use-a1b2c3d4e5f60718");
    assert.equal(q.$("vid-size").value, "480x272", "the recipe puts its size back");
  },
  async smallSizes(src) { // a76: sizes below the minimum are offered, marked in the list and warned about BEFORE the start; nothing is refused
    const f = PURE(src);
    const wan = { sizes: ["480x256", "640x352"], sizes_small: ["160x96", "320x192"], min_size: "480x256", default_size: "480x256", size_marks: [{ size: "160x96", below_min: true }, { size: "320x192", below_min: true }, { size: "480x256", below_min: false }, { size: "640x352", below_min: false }] };
    assert.deepStrictEqual(JSON.parse(JSON.stringify(f.sizeList(wan))), [{ size: "480x256", small: false }, { size: "640x352", small: false }, { size: "160x96", small: true }, { size: "320x192", small: true }], "the sizes that give a picture come first");
    assert.ok(f.isSmallSize(wan, "160x96") && f.isSmallSize(wan, "320x192") && !f.isSmallSize(wan, "480x256") && !f.isSmallSize(wan, "832x480"));
    assert.deepStrictEqual(JSON.parse(JSON.stringify(f.sizeList({ sizes: ["64x32"] }))), [{ size: "64x32", small: false }], "a catalog of before a76 has no small sizes");
    assert.deepStrictEqual(JSON.parse(JSON.stringify(f.sizeList({ sizes: ["64x32"], sizes_small: ["32x32"] }))), [{ size: "64x32", small: false }, { size: "32x32", small: true }], "without marks the small list itself says so");
    assert.equal(f.sizeList(null).length, 0);
    const cat = CATALOG({ entries: [ENTRY(Object.assign({}, wan, { frames_default: 9, fps: 24 }))] });
    const p = await boot0(src, { server: { catalog: cat } });
    const opts = p.$("vid-size").children.map((o) => [o.getAttribute("value"), o.textContent]);
    assert.deepStrictEqual(opts.map((o) => o[0]), ["480x256", "640x352", "160x96", "320x192"]);
    assert.equal(opts[0][1], "480 x 256"); assert.match(opts[2][1], /160 x 96 .*(tiles|no picture)/i, "the small size says so in the list: " + opts[2][1]);
    assert.equal(p.$("vid-size").value, "480x256", "the default is a size that gives a picture");
    assert.ok(p.$("vid-small").hidden, "no warning at a size that gives a picture");
    const before = p.announced.length;
    p.$("vid-size").value = "160x96"; p.$("vid-size").onchange(); await settle(); await p.flushTimers();
    assert.ok(!p.$("vid-small").hidden, "the warning is shown as soon as the small size is chosen, before anything starts");
    assert.match(p.text("vid-small"), /160 x 96/); assert.match(p.text("vid-small"), /480 x 256/); assert.match(p.text("vid-small"), /repeated tiles/);
    assert.equal(p.announced.slice(before).filter((m) => /repeated tiles/.test(m)).length, 1, "announced once");
    for (let i = 0; i < 4; i++) await p.advance();
    p.ctx.vidRelang(); await settle(); // the page repaints its texts (a change of language)
    assert.ok(!p.$("vid-small").hidden && /repeated tiles/.test(p.text("vid-small")), "the warning is still there after a repaint");
    assert.match(p.$("vid-size").children[2].textContent, /160 x 96 .*(tiles|no picture)/i, "and so is the mark in the list");
    assert.equal(p.announced.slice(before).filter((m) => /repeated tiles/.test(m)).length, 1, "not announced again on a repaint");
    assert.match(p.calls("/videogen/estimate?").pop().path, /size=160x96/);
    // nothing is refused: the clip starts, with the small size in the request
    await p.type("vid-prompt", "a test"); await p.click("vid-go");
    const g = p.calls("/videogen/generate");
    assert.equal(g.length, 1, "the small size is not refused by the page"); assert.equal(g[0].body.size, "160x96");
    // back at a size that gives a picture the warning goes away
    const q = await boot0(src, { server: { catalog: cat } });
    q.$("vid-size").value = "320x192"; q.$("vid-size").onchange(); await settle();
    assert.ok(!q.$("vid-small").hidden);
    q.$("vid-size").value = "640x352"; q.$("vid-size").onchange(); await settle();
    assert.ok(q.$("vid-small").hidden && q.text("vid-small") === "");
  },
};
for (const [name, fn] of Object.entries(SCEN)) test("scenario " + name + " on the real code", async () => { await fn(SRC); });

test("accessibility and structure", async () => {
  const p = await boot0(SRC);
  for (const id of ["vid-go", "vid-stop", "vid-save", "vid-again", "vid-notice-ok", "vid-confirm-go", "vid-i2v", "vid-i2v-remove"]) assert.equal(p.$(id).tag, "button", id);
  for (const id of ["vid-model", "vid-prompt", "vid-size", "vid-seconds", "vid-steps", "vid-seed", "vid-guidance", "vid-keep"]) assert.ok(p.doc.body.find((n) => n.tag === "label" && n.attrs.for === id), "a label points to " + id);
  assert.ok(!/innerHTML/.test(SRC.replace(/\/\/[^\n]*/g, "")), "no innerHTML");
  assert.ok(!/<section/.test(SRC), "no section inside a screen");
  assert.equal([...p.missing].length, 0, "texts missing: " + [...p.missing].join(","));
  for (const m of SRC.matchAll(/"((?:vid|img)_[a-z_0-9]+)"/g)) if (!m[1].endsWith("_")) assert.ok(m[1] in KEYS, "English text missing for " + m[1]);
  assert.match(INDEX, /<button id="t-vid" class="btn sec sm navicon" type="button" data-i18n-aria="vid_screen_tab"/);
  assert.ok(INDEX.indexOf('id="t-img"') < INDEX.indexOf('id="t-vid"') && INDEX.indexOf('id="t-vid"') < INDEX.indexOf('id="t-cmp"'), "the icon comes right after Create image");
  assert.match(INDEX, /<section id="s-vid" aria-labelledby="t-vid">[\s\S]*?<div id="vid-screen"><\/div>/);
  assert.match(INDEX, /<script src="\/videogen-create\.js"><\/script>/);
  assert.equal((INDEX.match(/\["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3, "the tab lists know the new screen");
  assert.match(INDEX, /typeof vidRelang === "function"/);
  assert.ok(/"videogen-create\.js"/.test(fs.readFileSync(path.join(__dirname, "..", "src", "webdev.rs"), "utf8")));
  assert.ok(/\/videogen-create\.js/.test(fs.readFileSync(path.join(__dirname, "..", "src", "server.rs"), "utf8")));
});
test("nothing is polled while the screen is hidden", async () => {
  const p = await boot0(SRC);
  const sec = p.doc.createElement("section"); sec.setAttribute("id", "s-vid"); sec.classList = { on: false, contains() { return this.on; } }; p.doc.body.append(sec);
  const n = p.S.calls.length;
  for (let i = 0; i < 10; i++) await p.advance();
  assert.equal(p.S.calls.length, n, "no requests while hidden");
  sec.classList.on = true;
  for (let i = 0; i < 6; i++) await p.advance();
  assert.ok(p.S.calls.length > n, "requests while on show");
});

// ---------- planted bugs: each must make at least one scenario fail
const PLANTS = [
  ["frames: not 4k+1", "let frames = 4 * k + 1;", "let frames = n;"],
  ["frames: no minimum", "if (!(k >= 1)) k = 1;", ""],
  ["frames: no maximum", "if (max > 0 && frames > max)", "if (false)"],
  ["seconds sent instead of frames", "size: P.size.value, frames, steps,", "size: P.size.value, frames: Number(P.seconds.value), steps,"],
  ["no confirmation for a long run", "if (needsConfirm(fresh) && !CONFIRM_OK)", "if (false)"],
  ["the confirmation is remembered", "CONFIRM_OK = false; P.confirm.hidden = true;", "P.confirm.hidden = true;"],
  ["hopeless is not confirmed", 'est.time_verdict === "hopeless" ||', ""],
  ["notice does not continue", "start(); // the person clicked", "// the person clicked"],
  ["Cancel not wired", 'await post("/videogen/cancel");', ""],
  ["announce on every tick", "if (key !== STAGE_KEY) {", "if (true) {"],
  ["stale estimate wins", "if (seq !== EST_SEQ) return;", ""],
  ["old verdict shown for new settings", "const fresh = EST && EST_KEY === estKey() ? EST : null;\n    let time", "const fresh = EST;\n    let time"],
  ["memory no_fit does not block", 'if (m === "no_fit") return "vid_why_ram";', ""],
  ["mp4 shown as picture", "const el = isVideoFormat(fmt) ? P.video : P.anim;", "const el = P.anim;"],
  ["format from the job only", 'if (c.indexOf("image/webp") >= 0) return "webp";', ""],
  ["wrong extension", '"." + RES_FORMAT,', '".mp4",'],
  ["old blob not released", "if (RES_URL) { try { URL.revokeObjectURL(RES_URL); }", "if (false) { try { URL.revokeObjectURL(RES_URL); }"],
  ["busy not respected", "if (isActive(ST) || BUSY_REQ) return \"vid_why_busy\";", ""],
  ["picture not sent", "if (PIC) body.image = PIC.url;", ""],
  ["picture type not checked", 'if (type !== "image/png" && type !== "image/jpeg") {', "if (false) {"],
  ["picture size not checked", "if (f.size > PIC_MAX_BYTES) {", "if (false) {"],
  ["removed picture stays", "function dropPicture() { PIC_SEQ++; PIC = null;", "function dropPicture() { PIC_SEQ++;"],
  ["recipe keeps another picture", 'if (!it.from_picture) { dropPicture(); msg(""); }', 'if (!it.from_picture) { msg(""); }'],
  ["recipe does not ask for the picture", 'else if (!PIC) msg(T("vid_i2v_again"));', ""],
  ["the button opens nothing", "P.i2v.onclick = () => P.file.click();", "P.i2v.onclick = () => {};"],
  ["openCreateVideo does not open the screen", 'if (typeof tab === "function") tab("vid");', ""],
  ["no model card hidden", "P.nomodel.hidden = !(CAT && none);", "P.nomodel.hidden = true;"],
  ["polls while hidden", 'if (sec && sec.classList) return sec.classList.contains("on");', "return true;"],
  ["negative prompt not sent", "negative_prompt: negBody(P.neg.value) };", "};"],
  ["negative prompt not prefilled", "if (userChange || !NEG_DIRTY) { P.neg.value = defaultNegative(e); NEG_DIRTY = false; }", ""],
  ["reset does nothing", "P.neg.value = defaultNegative(selected()); NEG_DIRTY = false; paintNeg();", "paintNeg();"],
  ["recipe forgets the negative prompt", 'P.neg.value = it.negative || ""; NEG_DIRTY = true; paintNeg();', ""],
  ["a76: the estimate is asked from the catalog route again", 'await api("/videogen/estimate?model="', 'await api("/videogen/catalog?model="'],
  ["a76: the time class of the server is not read", 'cls === "hours" ? "slow"', 'cls === "slow" ? "slow"'],
  ["a76: days are not hopeless", 'cls === "days" || cls === "hopeless" ? "hopeless"', 'cls === "hopeless" ? "hopeless"'],
  ["a76: the memory names of the server are not read", "mem_mb: fit.needed_mb != null ? Number(fit.needed_mb) : null", "mem_mb: fit.mem_mb != null ? Number(fit.mem_mb) : null"],
  ["a76: the range is not shown", "return a === b ? b : T(\"vid_dur_range\", { a, b });", "return b;"],
  ["a76: the guidance is not part of the question", '(g == null ? "" : "&guidance=" + g)', '""'],
  ["a76: the small sizes are not offered", "const normal = (e.sizes || []).map(String), small = (e.sizes_small || []).map(String)", "const normal = (e.sizes || []).map(String), small = [].map(String)"],
  ["a76: the small sizes are not marked in the list", 'x.small ? T("vid_size_small_opt", { size: sizeLabel(x.size) }) : sizeLabel(x.size)', "sizeLabel(x.size)"],
  ["a76: no warning for a small size", "P.small.hidden = !small;", "P.small.hidden = true;"],
  ["a76: the warning is announced on every repaint", "if (small && byUser && !was) announce(text);", "if (small) announce(text);"],
  ["a76: the warning is never announced", "if (small && byUser && !was) announce(text);", ""],
  ["a76: the warning stays at a good size", 'const e = selected(), small = !!e && isSmallSize(e, P.size.value);', 'const e = selected(), small = !!e && (isSmallSize(e, P.size.value) || !P.small.hidden);'],
  ["a76: the kept clip is asked from a route that does not exist", 'await showResult("/videogen/result?id=" + encodeURIComponent(it.id), formatOf(it.content_type, it.format));', 'await showResult("/videogen/gallery/video?id=" + encodeURIComponent(it.id), it.format);'],
  ["a76: the size of a recipe is not read from width and height", 'it && it.width > 0 && it.height > 0 ? it.width + "x" + it.height : ""', '""'],
  ["again drops the seed", 'P.seed.value = sameSeed && it.seed != null ? String(it.seed) : "";', 'P.seed.value = "";'],
];
for (const [name, from, to] of PLANTS) {
  test("planted bug is caught: " + name, async () => {
    assert.ok(SRC.includes(from), "plant target not found: " + from);
    const bad = SRC.replace(from, () => to);
    assert.notStrictEqual(bad, SRC);
    let caught = false;
    for (const fn of Object.values(SCEN)) { try { await fn(bad); } catch (e) { caught = true; break; } }
    if (!caught) { // the hidden-screen check lives in its own test
      try {
        const p = await boot0(bad);
        const sec = p.doc.createElement("section"); sec.setAttribute("id", "s-vid"); sec.classList = { on: false, contains() { return this.on; } }; p.doc.body.append(sec);
        const n = p.S.calls.length; for (let i = 0; i < 10; i++) await p.advance();
        assert.equal(p.S.calls.length, n);
      } catch (e) { caught = true; }
    }
    assert.ok(caught, "no scenario saw the planted bug: " + name);
  });
}
