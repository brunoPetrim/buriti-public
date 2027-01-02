// Test of the "Video generation" sub-tab of the Models page (web/videogen.js, catalog part) against the contract of the /api/videogen/*
// routes, with a small fake DOM, a fake fetch and fake timers: no browser, no server. The scenarios are plain functions, so the same checks also
// run against a MUTATED copy of the source with a bug planted on purpose (a delete that works while the model is busy, a verdict without its
// words, no experimental badge, a use button that opens nothing, ...): each planted bug must make its scenario fail. The English texts come
// from the app itself (tools/lib-i18n-en.js reads web/i18n*.js) plus, in a round that is not merged yet, NEW-I18N-KEYS.json next to the tree.
// Run: node --test tools/videogen-models.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..", "web");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(WEB, "videogen.js"), "utf8"));
const INDEX = fs.readFileSync(path.join(WEB, "index.html"), "utf8");
const KEYS = require("./lib-i18n-en").english();
for (const extra of [path.join(__dirname, "..", "..", "NEW-I18N-KEYS.json"), process.env.BURITI_NEW_I18N_KEYS].filter(Boolean)) { if (fs.existsSync(extra)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(extra, "utf8")))) if (!(k in KEYS) || extra === process.env.BURITI_NEW_I18N_KEYS) KEYS[k] = v; }
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 8) { for (let i = 0; i < n; i++) await tick(); }

// ---------------------------------------------------------------------------------------------- a tiny DOM
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null;
    this.className = ""; this.value = ""; this.checked = false; this.style = {}; this.onclick = null;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "class") this.className = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get parentNode() { return this.parent; }
  get tagName() { return this.tag.toUpperCase(); }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in videogen.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.append(...ns); }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  focus() { this.ownerDoc.active = this; }
  click() { if (this.onclick) this.onclick({ preventDefault() {} }); }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  find(pred) { let r = null; this.walk((n) => { if (!r && pred(n)) r = n; }); return r; }
  all(pred) { const r = []; this.walk((n) => { if (pred(n)) r.push(n); }); return r; }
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

// ---------------------------------------------------------------------------------------------- the fake server and the page
const ENTRY = (o) => Object.assign({
  id: "wan22-5b", name: "Wan 2.2 TI2V 5B", family: "Wan 2.2", license: "Apache-2.0", license_url: "https://example.org/l", size: 11000000000, ram_mb: 9000,
  frames_default: 25, frames_max: 81, fps: 16, sizes: ["480x320", "832x480"], seconds_note: "Up to about 5 seconds at 16 frames per second.", format: "mp4",
  experimental: false, installed: true, installing: false, generating: false, license_note: "",
  time_verdict: { level: "slow", text_key: "vid_time_slow", vars: { minutes: 95 } },
  memory_verdict: { level: "ok", text_key: "vid_mem_ok", vars: { need: "9.0 GB", free: "12.0 GB" } },
}, o || {});
const CATALOG = (o) => Object.assign({ ready: true, busy: false, entries: [ENTRY()] }, o || {});

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const root = doc.createElement("div"); root.setAttribute("id", "mp-vid"); root.setAttribute("hidden", ""); doc.body.append(root);
  const S = { calls: [], catalog: CATALOG(), confirm: true, DL: {}, installError: null, opened: [], tabs: [] };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0; const announced = [], missing = new Set();
  const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (p === "/videogen/catalog") return resp(200, S.catalog);
    if (p === "/videogen/install") { if (S.installError) return resp(409, S.installError); S.catalog.entries[0].installing = true; return resp(200, { job: "videogen:" + body.id }); }
    if (p === "/videogen/delete") { S.catalog.entries[0].installed = false; return resp(200, { removed: true }); }
    if (p === "/downloads/cancel") return resp(200, {});
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console, LANG: "en",
    t: (k) => { if (!(k in KEYS)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => { try { const o = JSON.parse(m); if (o && o.en) return o.en; } catch (e) { /* plain text */ } return String(m); },
    announce: (m) => announced.push(m),
    setTimeout: (f, ms) => { timers.push({ id: ++tid, f, ms }); return tid; },
    clearTimeout: () => {},
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp, Infinity,
    pollDownloads: async () => {}, I18N: { en: KEYS }, tab: (n) => { S.tabs.push(n); },
  };
  ctx.window = ctx;
  ctx.window.confirm = () => S.confirm;
  if (opts.openCreateVideo !== false) ctx.window.openCreateVideo = (id) => { S.opened.push(id); };
  Object.defineProperty(ctx, "DL", { get: () => S.DL });
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, root,
    $: (id) => doc.getElementById(id),
    calls: (prefix) => S.calls.filter((c) => c.path.startsWith(prefix)),
    async ready() { await settle(); return page; },
    async advance() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async click(id) { page.$(id).click(); await settle(); },
    show() { root.hidden = false; },
    text: (id) => (page.$(id) ? page.$(id).textContent : null),
  };
  return page;
}
const boot0 = (src, o) => boot(src, o).ready();
const disabled = (el) => el.getAttribute("aria-disabled") === "true";

// ---------------------------------------------------------------------------------------------- scenarios (run on the real and on mutated code)
const SCEN = {
  async catalogCard(src) { // everything the card says: name, size, licence, clip, sizes, note, format, and the two verdicts in words
    const p = await boot0(src); p.show();
    const c = p.$("vid-m-wan22-5b").textContent;
    assert.match(c, /Wan 2\.2 TI2V 5B/); assert.match(c, /Apache-2\.0/);
    assert.match(c, /Download 11\.00 GB\. Needs about 8\.8 GB of memory/, "download size and memory");
    assert.match(c, /25 frames by default \(up to 81\): about 1\.6 seconds at 16 frames per second/, "frames, seconds and fps");
    assert.match(c, /Sizes: 480x320, 832x480/);
    assert.match(c, /Up to about 5 seconds at 16 frames per second\./, "the seconds note of the server");
    assert.match(c, /mp4/);
    assert.match(c, /Read the license before any commercial use\./);
    assert.equal(p.$("vid-time-wan22-5b").getAttribute("data-level"), "slow");
    assert.match(p.text("vid-time-wan22-5b"), /Time:Slow/, "the level is a word, not only a colour");
    assert.match(p.text("vid-time-wan22-5b"), /about 95 minutes on this computer/, "the vars of the server fill the sentence");
    assert.match(p.text("vid-mem-wan22-5b"), /Memory:Fits/);
    assert.match(p.text("vid-mem-wan22-5b"), /needs about 9\.0 GB and 12\.0 GB is free/);
    assert.ok(p.$("vid-time-wan22-5b").textContent.indexOf("Time") < p.$("vid-use-wan22-5b").parent.textContent.length, "verdicts are inside the card");
    assert.equal(p.$("vid-exp-wan22-5b"), null, "no badge for a checked model");
  },
  async verdictLevels(src) { // every level of both verdicts: its own word, its own sentence; an unknown key of the server falls back to a generic sentence
    const mk = (tl, ml, key) => CATALOG({ entries: [ENTRY({ time_verdict: { level: tl, text_key: key || "vid_time_" + tl, vars: { minutes: 7, hours: 31 } }, memory_verdict: { level: ml, text_key: key || "vid_mem_" + ml, vars: { need: "9 GB", free: "3 GB" } } })] });
    const words = { time: { ok: "Reasonable", slow: "Slow", hopeless: "Hopeless", no: "Not possible" }, mem: { ok: "Fits", slow: "Tight", hopeless: "Very tight", no: "Will not fit" } };
    for (const lv of ["ok", "slow", "hopeless", "no"]) {
      const p = await boot0(src, { server: { catalog: mk(lv, lv) } }); p.show();
      assert.equal(p.$("vid-time-wan22-5b").getAttribute("data-level"), lv);
      assert.equal(p.$("vid-mem-wan22-5b").getAttribute("data-level"), lv);
      assert.ok(p.text("vid-time-wan22-5b").includes(words.time[lv]), "time word " + lv);
      assert.ok(p.text("vid-mem-wan22-5b").includes(words.mem[lv]), "memory word " + lv);
      const sentence = p.text("vid-time-wan22-5b");
      assert.ok(!/\{\w+\}/.test(sentence) && !/vid_time_/.test(sentence), "no raw placeholder or key: " + sentence);
    }
    const hl = await boot0(src, { server: { catalog: mk("hopeless", "no") } });
    assert.match(hl.text("vid-time-wan22-5b"), /31 hours/, "hours of the hopeless case");
    assert.match(hl.text("vid-mem-wan22-5b"), /only 3 GB is free/);
    const fb = await boot0(src, { server: { catalog: mk("slow", "no", "vid_unknown_key_from_server") } });
    assert.match(fb.text("vid-time-wan22-5b"), /about 7 minutes/, "unknown text_key: generic sentence of the level");
    assert.match(fb.text("vid-mem-wan22-5b"), /will not fit/i);
  },
  async experimental(src) { // the Experimental badge is a text, with a note
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ experimental: true })] }) } }); p.show();
    const b = p.$("vid-exp-wan22-5b");
    assert.ok(b && b.textContent === "Experimental", "the badge is text");
    assert.match(p.text("vid-exp-note-wan22-5b"), /has not been checked/);
    assert.match(p.$("vid-m-wan22-5b").textContent, /Experimental/);
  },
  async install(src) { // not installed: Download (no Delete, no Create); the post; the progress in place with a Cancel; a refused install shows the error
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } }); p.show();
    assert.ok(p.$("vid-dl-wan22-5b") && !p.$("vid-del-wan22-5b") && !p.$("vid-use-wan22-5b"));
    await p.click("vid-dl-wan22-5b");
    assert.deepEqual(p.calls("/videogen/install").map((c) => c.body), [{ id: "wan22-5b" }]);
    assert.ok(p.announced.some((m) => /Wan 2\.2 TI2V 5B/.test(m)), "announced");
    // the catalog now says installing; the downloads state gives the progress
    p.S.DL = { "videogen:wan22-5b": { state: "running", done: 50, total: 200 } };
    await p.advance();
    const bar = p.$("vid-m-wan22-5b").find((n) => n.tag === "progress");
    assert.ok(bar, "a progress bar"); assert.equal(bar.value, 25);
    assert.ok(p.$("vid-m-wan22-5b").find((n) => n.tag === "button" && /Cancel/i.test(n.textContent)), "a cancel button");
    // done: the catalog is refreshed and the card offers Create video
    p.S.DL = { "videogen:wan22-5b": { state: "done", done: 200, total: 200 } };
    p.S.catalog.entries[0].installed = true; p.S.catalog.entries[0].installing = false;
    await p.advance();
    assert.ok(p.$("vid-use-wan22-5b") && p.$("vid-del-wan22-5b"), "installed now");
    const e = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }), installError: JSON.stringify({ en: "Not enough disk space." }) } }); e.show();
    await e.click("vid-dl-wan22-5b");
    assert.ok(!e.$("vid-msg").hidden && /Not enough disk space|x/.test(e.text("vid-msg")), "the error is shown");
  },
  async remove(src) { // delete asks first; the post; a busy model cannot be deleted
    const p = await boot0(src); p.show();
    p.S.confirm = false; await p.click("vid-del-wan22-5b");
    assert.equal(p.calls("/videogen/delete").length, 0, "no confirmation, no delete");
    p.S.confirm = true; await p.click("vid-del-wan22-5b");
    assert.deepEqual(p.calls("/videogen/delete").map((c) => c.body), [{ id: "wan22-5b" }]);
    assert.ok(p.$("vid-dl-wan22-5b"), "the card goes back to Download");
    const b = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ generating: true })] }) } }); b.show();
    assert.ok(disabled(b.$("vid-del-wan22-5b")), "busy: aria-disabled");
    await b.click("vid-del-wan22-5b");
    assert.equal(b.calls("/videogen/delete").length, 0, "a busy model is not deleted");
    assert.ok(b.announced.some((m) => /making a video now/.test(m)));
  },
  async useModel(src) { // Create video opens the new screen with the model; a model that will not fit does nothing and says why
    const p = await boot0(src); p.show();
    await p.click("vid-use-wan22-5b");
    assert.deepEqual(p.S.opened, ["wan22-5b"]);
    const n = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ memory_verdict: { level: "no", text_key: "vid_mem_no", vars: { need: "9 GB", free: "2 GB" } } })] }) } }); n.show();
    assert.ok(disabled(n.$("vid-use-wan22-5b")), "will not fit: aria-disabled");
    await n.click("vid-use-wan22-5b");
    assert.deepEqual(n.S.opened, [], "nothing opens");
    assert.ok(n.announced.some((m) => /will not fit in this computer/.test(m)), "and it says why");
    const x = await boot0(src, { openCreateVideo: false }); x.show();
    await x.click("vid-use-wan22-5b");
    assert.ok(x.announced.some((m) => /not available in this version/.test(m)), "no screen yet: says so, no throw");
  },
  async notReady(src) {
    const p = await boot0(src, { server: { catalog: CATALOG({ ready: false }) } }); p.show();
    assert.ok(!p.$("vid-banner").hidden); assert.match(p.text("vid-banner"), /not available in this version/);
    const q = await boot0(src); q.show(); assert.ok(q.$("vid-banner").hidden);
  },
  async emptyAndHidden(src) { // an empty catalog says so; nothing polls while the tab is hidden
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [] }) } });
    assert.ok(!p.$("vid-none").hidden);
    const q = await boot0(src); const n0 = q.calls("/videogen/catalog").length;
    for (let i = 0; i < 6; i++) await q.advance();
    assert.equal(q.calls("/videogen/catalog").length, n0, "hidden: no refresh");
    q.show(); for (let i = 0; i < 4; i++) await q.advance();
    assert.ok(q.calls("/videogen/catalog").length > n0, "visible: refreshed");
  },
  async noRebuild(src) { // a refresh with the same data does not rebuild the cards (keyboard focus stays)
    const p = await boot0(src); p.show();
    const li = p.$("vid-m-wan22-5b");
    for (let i = 0; i < 4; i++) await p.advance();
    assert.equal(p.$("vid-m-wan22-5b"), li, "same card element");
  },
  async serverNames(src) { // a76: a catalog in the names the REAL server sends (`time`, `fit`, no verdict objects, no ram_mb) still shows both verdicts
    const real = (o) => { const e = ENTRY(Object.assign({ time: { size: "480x256", frames: 9, steps: 30, total_s: 4456, fast_total_s: 1374, class: "hours", lower_bound: false, words: "x" }, fit: { verdict: "tight", needed_mb: 4700, available_mb: 5000, reason: "x" }, min_size: "480x256", sizes: ["480x256", "640x352"], sizes_small: ["160x96", "320x192"] }, o || {})); delete e.time_verdict; delete e.memory_verdict; delete e.ram_mb; if (o && o.drop) for (const k of o.drop) delete e[k]; return e; };
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [real()] }) } }); p.show();
    const c = p.$("vid-m-wan22-5b").textContent;
    assert.match(c, /Needs about 4\.6 GB of memory/, "the memory the clip needs comes from fit.needed_mb");
    assert.equal(p.$("vid-time-wan22-5b").getAttribute("data-level"), "slow", "more than an hour is slow");
    assert.match(p.text("vid-time-wan22-5b"), /about 74 minutes on this computer/, "the slow end of the estimate, in minutes");
    assert.equal(p.$("vid-mem-wan22-5b").getAttribute("data-level"), "slow");
    assert.match(p.text("vid-mem-wan22-5b"), /Memory:Tight/); assert.match(p.text("vid-mem-wan22-5b"), /needs about 4\.6 GB and 4\.9 GB is free/);
    assert.match(c, /Sizes: 480x256, 640x352/);
    assert.match(p.text("vid-small-wan22-5b"), /160x96, 320x192/, "the small sizes are listed apart");
    assert.match(p.text("vid-small-wan22-5b"), /tiles/); assert.match(p.text("vid-small-wan22-5b"), /480x256/);
    // every class of the server and every memory verdict
    const lv = async (time, fit) => { const q = await boot0(src, { server: { catalog: CATALOG({ entries: [real({ time, fit })] }) } }); q.show(); return [q.$("vid-time-wan22-5b") && q.$("vid-time-wan22-5b").getAttribute("data-level"), q.$("vid-mem-wan22-5b") && q.$("vid-mem-wan22-5b").getAttribute("data-level"), q]; };
    const fits = { verdict: "fits", needed_mb: 4700, available_mb: 9000 };
    assert.deepStrictEqual((await lv({ total_s: 1300, class: "minutes" }, fits)).slice(0, 2), ["ok", "ok"]);
    assert.deepStrictEqual((await lv({ total_s: 3 * 86400, class: "days" }, fits)).slice(0, 2), ["hopeless", "ok"]);
    assert.deepStrictEqual((await lv({ total_s: 9e7, class: "hopeless" }, fits)).slice(0, 2), ["hopeless", "ok"]);
    const [tl, ml, q] = await lv({ total_s: 4456, class: "hours" }, { verdict: "no_fit", needed_mb: 90000, available_mb: 5000 });
    assert.deepStrictEqual([tl, ml], ["no", "no"], "a model that does not fit has no time");
    assert.ok(disabled(q.$("vid-use-wan22-5b")), "and cannot be used");
    const [t0, m0] = await lv({ total_s: 0, class: "minutes" }, { verdict: "unknown", needed_mb: 4700, available_mb: 0 });
    assert.deepStrictEqual([t0, m0], [null, null], "nothing is invented when the server could not say");
    // a catalog without small sizes has no such line, and an entry that already carries the verdict objects is left alone
    const r = await boot0(src, { server: { catalog: CATALOG({ entries: [real({ sizes_small: [] })] }) } }); r.show();
    assert.equal(r.$("vid-small-wan22-5b"), null);
    const f = boot(src).ctx.vidModelsPure;
    const kept = f.adapt(ENTRY({ time: { total_s: 5, class: "minutes" }, fit: { verdict: "no_fit", needed_mb: 1, available_mb: 1 } }));
    assert.equal(kept.time_verdict.level, "slow"); assert.equal(kept.memory_verdict.level, "ok"); assert.equal(kept.ram_mb, 9000);
  },
};
test("scenarios pass on the real source", async () => { for (const [name, f] of Object.entries(SCEN)) await f(SRC).catch((e) => { e.message = name + ": " + e.message; throw e; }); });

// planted bugs: every one must make its scenario fail
function plant(from, to) { assert.ok(SRC.includes(from), "plant target missing: " + from); return SRC.replace(from, () => to); }
const PLANTS = [
  ["verdictLevels", "level word dropped", `const word = T("vid_level_" + kind + "_" + lvl);`, `const word = "";`],
  ["verdictLevels", "level forced to ok", `const lvl = LEVELS.includes(v.level) ? v.level : "no";\n    const word`, `const lvl = "ok";\n    const word`],
  ["verdictLevels", "no generic fallback", `v.text_key && hasKey(v.text_key) ? v.text_key : "vid_" + kind + "_" + lvl`, `v.text_key`],
  ["verdictLevels", "vars not applied", `return T(key, v.vars || {});`, `return T(key, {});`],
  ["catalogCard", "time verdict missing", `verdictBlock("time", e.time_verdict, "vid-time-" + e.id),`, ``],
  ["catalogCard", "memory verdict missing", `verdictBlock("mem", e.memory_verdict, "vid-mem-" + e.id),`, ``],
  ["catalogCard", "seconds wrong", `(frames / fps).toFixed(1)`, `(frames * fps).toFixed(1)`],
  ["catalogCard", "sizes dropped", `sizes ? h("div", { class: "hint" }, T("vid_sizes", { sizes })) : null,`, ``],
  ["catalogCard", "badge always", `e.experimental ? h("span", { class: "chip warn vid-exp"`, `true ? h("span", { class: "chip warn vid-exp"`],
  ["experimental", "no badge", `e.experimental ? h("span", { class: "chip warn vid-exp"`, `false ? h("span", { class: "chip warn vid-exp"`],
  ["experimental", "no note", `e.experimental ? h("div", { class: "hint", id: "vid-exp-note-"`, `false ? h("div", { class: "hint", id: "vid-exp-note-"`],
  ["install", "wrong route", `post("/videogen/install", { id: e.id })`, `post("/videogen/download", { id: e.id })`],
  ["install", "wrong job id", `const jobId = "videogen:" + id, p = dls[jobId];`, `const jobId = "imagegen:" + id, p = dls[jobId];`],
  ["install", "error swallowed", `catch (x) { if (!isSession(x)) msg(errText(x), true); }\n  }\n  async function remove`, `catch (x) { /* ignore */ }\n  }\n  async function remove`],
  ["remove", "no confirmation", `if (!window.confirm(T("mlx_remove_confirm", { name: e.name }))) return;`, ``],
  ["remove", "busy delete works", `if (e.generating) { del.setAttribute("aria-disabled", "true");`, `if (false) { del.setAttribute("aria-disabled", "true");`],
  ["remove", "busy click goes through", `if (del.getAttribute("aria-disabled") === "true") { announce(T("vid_delete_busy")); return; } remove(e);`, `remove(e);`],
  ["useModel", "use opens nothing", `window.openCreateVideo(e.id);`, `void 0;`],
  ["useModel", "no-memory still opens", `use.onclick = () => { if (noMem) { announce(T("vid_use_no_memory")); return; } useModel(e); };`, `use.onclick = () => { useModel(e); };`],
  ["useModel", "no-memory not marked", `if (noMem) { use.setAttribute("aria-disabled", "true");`, `if (false) { use.setAttribute("aria-disabled", "true");`],
  ["notReady", "banner never", `P.banner.hidden = !CAT || CAT.ready !== false;`, `P.banner.hidden = true;`],
  ["emptyAndHidden", "polls while hidden", `function visible() { return !!root && !!root.parentNode && !root.hidden; }`, `function visible() { return true; }`],
  ["emptyAndHidden", "empty not announced", `P.none.hidden = CAT.entries.length > 0;`, `P.none.hidden = true;`],
  ["serverNames", "a76: the catalog of the server is not adapted", `CAT.entries = Array.isArray(CAT.entries) ? CAT.entries.map(adapt) : [];`, `CAT.entries = Array.isArray(CAT.entries) ? CAT.entries : [];`],
  ["serverNames", "a76: the memory needed is not read from fit", `if (o.ram_mb == null && fit && fit.needed_mb != null) o.ram_mb = Number(fit.needed_mb);`, ``],
  ["serverNames", "a76: hours are not slow", `tim.class === "minutes" ? "ok" : tim.class === "hours" ? "slow" : "hopeless"`, `tim.class === "minutes" ? "ok" : "hopeless"`],
  ["serverNames", "a76: everything is reasonable", `const level = tim.class === "minutes" ? "ok"`, `const level = true ? "ok"`],
  ["serverNames", "a76: tight memory reads as fits", `{ fits: "ok", tight: "slow", no_fit: "no" }`, `{ fits: "ok", tight: "ok", no_fit: "no" }`],
  ["serverNames", "a76: a model that does not fit still gets a time", `if (o.memory_verdict && o.memory_verdict.level === "no") o.time_verdict = { level: "no", text_key: "vid_time_no", vars: {} };\n      else if (s > 0) {`, `if (s > 0) {`],
  ["serverNames", "a76: a time is invented", `else if (s > 0) {`, `else {`],
  ["serverNames", "a76: the small sizes are not shown", `small ? h("div", { class: "hint", id: "vid-small-" + e.id }`, `false ? h("div", { class: "hint", id: "vid-small-" + e.id }`],
  ["serverNames", "a76: verdict objects of the server are overwritten", `if (!o.time_verdict && tim) {`, `if (tim) {`],
  ["noRebuild", "rebuild every refresh", `if (!force && sig === SIG) return;`, ``],
];
for (const [name, label, from, to] of PLANTS) {
  test("planted bug is caught (" + name + "): " + label, async () => {
    const bad = plant(from, to);
    await assert.rejects(() => SCEN[name](bad), "the scenario must fail on the planted bug");
  });
}

test("the page is built with h(): no innerHTML, every button is a real button, every text key exists in English", async () => {
  assert.ok(!/innerHTML/.test(SRC.replace(/\/\/.*$/gm, "")), "no innerHTML");
  assert.ok(!/<div[^>]*onclick/.test(SRC));
  const p = await boot0(SRC, { server: { catalog: CATALOG({ entries: [ENTRY({ experimental: true }), ENTRY({ id: "b", installed: false, memory_verdict: { level: "no", text_key: "vid_mem_no", vars: {} } })] }) } }); p.show();
  p.S.confirm = true; await p.click("vid-del-wan22-5b").catch(() => {});
  const keys = [...SRC.matchAll(/\bT\("(vid_[a-z_]+|mlx_[a-z_]+|img_family|cat_license|dl_progress|hf_cancel_for|cancel|error)"/g)].map((m) => m[1]).filter((k) => !k.endsWith("_"));
  for (const k of keys) assert.ok(k in KEYS, "English text missing for " + k);
  for (const lv of ["ok", "slow", "hopeless", "no"]) for (const kind of ["time", "mem"]) { assert.ok("vid_" + kind + "_" + lv in KEYS); assert.ok("vid_level_" + kind + "_" + lv in KEYS); }
  assert.equal([...p.missing].filter((k) => k.startsWith("vid_")).length, 0, "missing: " + [...p.missing]);
  const buttons = p.root.all((n) => n.tag === "button"); assert.ok(buttons.length >= 2);
  for (const b of buttons) assert.ok(b.getAttribute("type") === "button" && (b.textContent.trim() || b.getAttribute("aria-label")), "a labelled real button");
});

test("wiring: a fifth sub-tab in the Models page, phone order, script loaded, route served, name in the web list", () => {
  assert.match(INDEX, /id="mt-vid"[^>]*role="tab"|role="tab" id="mt-vid"/);
  assert.match(INDEX, /id="mt-vid"[^>]*aria-controls="mp-vid"[^>]*data-i18n="vid_tab"/);
  assert.match(INDEX, /<div id="mp-vid" role="tabpanel" aria-labelledby="mt-vid" hidden><\/div>/);
  assert.ok(!/<section[^>]*id="mp-vid"/.test(INDEX), "no <section> inside the screen");
  assert.match(INDEX, /const MLX_SUBS = \["gguf", "mlx", "st", "img", "vid", "aud"\]/);
  assert.match(INDEX, /\$\("mt-vid"\)\.onclick = \(\) => mlxTap\("vid"\);/);
  assert.match(INDEX, /#mt-vid \{ order:9; \} #mp-vid \{ order:10; \}/, "phone: the tab is a section after the image one");
  assert.match(INDEX, /typeof vidRelang === "function"\) vidRelang\(\)/);
  assert.ok(INDEX.indexOf('src="/videogen.js"') > INDEX.indexOf('src="/imagegen.js"') && INDEX.indexOf('src="/videogen.js"') > 0);
  const srv = fs.readFileSync(path.join(__dirname, "..", "src", "server.rs"), "utf8"), dev = fs.readFileSync(path.join(__dirname, "..", "src", "webdev.rs"), "utf8");
  assert.ok(srv.includes('.route("/videogen.js", get(|| async { js(web!("videogen.js")) }))'));
  assert.ok(dev.includes('"videogen.js"'));
  // arrows and End walk through six tabs: the tab list is MLX_SUBS (last = aud)
  assert.match(INDEX, /mlxSub\(MLX_SUBS\[MLX_SUBS\.length - 1\], true\)/);
});

test("phone: the tab bar logic of the page opens and closes the video section like the others (the real mlxSub/mlxTap from index.html)", () => {
  const sub = cut(/^function mlxSub\(name, focus\) \{[\s\S]*?\n\}/m, "mlxSub()");
  const tap = cut(/^function mlxTap\(n\) \{[\s\S]*?\n\}/m, "mlxTap()");
  const mk = (id) => ({ id, hidden: true, a: {}, tabIndex: 0, setAttribute(k, v) { this.a[k] = v; }, removeAttribute(k) { delete this.a[k]; }, focus() {} });
  const subs = ["gguf", "mlx", "st", "img", "vid", "aud"], els = {};
  for (const n of subs) { els["mt-" + n] = mk("mt-" + n); els["mp-" + n] = mk("mp-" + n); }
  const phone = { matches: true };
  const ctx = { MLX_SUBS: subs, MLX_SUB: "gguf", MLX_PHONE: phone, $: (id) => els[id] };
  vm.createContext(ctx);
  vm.runInContext(sub + "\n" + tap + "\nthis.mlxSub = mlxSub; this.mlxTap = mlxTap; this.cur = () => MLX_SUB;", ctx);
  ctx.mlxTap("vid");
  assert.equal(ctx.cur(), "vid"); assert.equal(els["mp-vid"].hidden, false); assert.equal(els["mt-vid"].a["aria-expanded"], "true"); assert.equal(els["mp-img"].hidden, true);
  ctx.mlxTap("vid");
  assert.equal(els["mp-vid"].hidden, true, "a second tap closes it on a phone"); assert.equal(els["mt-vid"].a["aria-expanded"], "false");
  phone.matches = false; ctx.mlxSub("vid");
  assert.equal(els["mp-vid"].hidden, false); assert.equal(els["mt-vid"].a["aria-selected"], "true"); assert.ok(!("aria-expanded" in els["mt-vid"].a), "wide window: no aria-expanded");
});
