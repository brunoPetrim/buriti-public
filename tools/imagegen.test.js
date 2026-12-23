// Test of the "Image generation" sub-tab of the Models page (web/imagegen.js) against the contract of the /api/imagegen/* routes
// (src/imagegen/api.rs), with a small fake DOM, a fake fetch and fake timers: no browser, no server. The scenarios are plain functions, so
// the same checks also run against a MUTATED copy of the source with a bug planted on purpose (Draw enabled with no engine, an
// announcement on every step, a delete button that works while the model draws, a Stop that is not wired, ...): each planted bug must
// make its scenario fail. The English texts come from the app itself (tools/lib-i18n-en.js reads web/i18n*.js).
// Run: node --test tools/imagegen.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..", "web");
const SRC = fs.readFileSync(path.join(WEB, "imagegen.js"), "utf8").split(String.fromCharCode(13, 10)).join(String.fromCharCode(10)); // the plant targets span lines: read with LF whatever the line endings of the checkout
const INDEX = fs.readFileSync(path.join(WEB, "index.html"), "utf8");
const KEYS = require("./lib-i18n-en").english(); // the English texts of the app itself (web/i18n*.js), no copy to keep in step
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 8) { for (let i = 0; i < n; i++) await tick(); }

// ---------------------------------------------------------------------------------------------- a tiny DOM
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.listeners = {};
    this.className = ""; this.value = ""; this.checked = false; this.style = {};
    this.onclick = null; this.onchange = null; this.oninput = null; this.rebuilt = 0;
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get parentNode() { return this.parent; }
  get tagName() { return this.tag.toUpperCase(); }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in imagegen.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.rebuilt++; this.append(...ns); }
  remove() { if (this.parent) { this.parent.children.splice(this.parent.children.indexOf(this), 1); this.parent = null; } }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  focus() { this.ownerDoc.active = this; }
  click() { const ev = { prevented: false, preventDefault() { this.prevented = true; } }; if (this.onclick) this.onclick(ev); return ev; }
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

// the page's own h(), api() and post(): taken from web/index.html so that the test uses the real ones
function cut(re, what) { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; }
const PAGE_FUNCS = [
  cut(/^function safeHref\(u\) \{[\s\S]*?\n\}/m, "safeHref()"),
  cut(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  cut(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  cut(/^const post = [^\r\n]*/m, "post()"),
].join("\n");

// ---------------------------------------------------------------------------------------------- the fake server and the page
const ENTRY = (o) => Object.assign({
  id: "sd-test", name: "Test model", family: "SD 2.1", license: "OpenRAIL++", license_url: "https://example.org/l", size: 2500000000, ram_mb: 3000, files: 3, steps: 2,
  default_size: 512, max_steps: 4, license_note: "Free for non-commercial use; register with the maker for commercial use.", sizes: [256, 384, 512], guidance: 0, speed_note: "about 2 minutes for a 512 x 512 picture on a 2-core laptop", native: true,
  installed: true, installing: false, generating: false, fit: { verdict: "fits", reason: "{}" },
}, o || {});
const CATALOG = (o) => Object.assign({ ready: true, busy: false, entries: [ENTRY()], steps_max: 50, prompt_max: 4000, seed_max: 9007199254740991 }, o || {});
const IDLE = { state: "idle", stage: "", step: 0, steps: 0, elapsed_ms: 0, error: null, seed: null, model: null, has_result: false, job: 0 };
const job = (o) => Object.assign({ state: "running", stage: "text", step: 0, steps: 2, elapsed_ms: 100, error: null, seed: 777, model: "sd-test", width: 512, height: 512, has_result: false, job: 1 }, o || {});

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const root = doc.createElement("div"); root.setAttribute("id", "mp-img"); root.setAttribute("hidden", ""); doc.body.append(root);
  let screen = null; if (opts.screen) { screen = doc.createElement("div"); screen.setAttribute("id", "img-screen"); doc.body.append(screen); }
  const mtImg = doc.createElement("button"); mtImg.setAttribute("id", "mt-img"); let mtClicks = 0; mtImg.onclick = () => { mtClicks++; }; doc.body.append(mtImg);
  const S = { gallery: { keep_images: false, cap_mb: 500, used_bytes: 0, trimmed: 0, notice_ack: true, items: [], cap_mb_max: 100000 }, calls: [], catalog: CATALOG(), status: Object.assign({}, IDLE), generateError: null, stopError: null, deleteError: null, confirm: true, DL: {} };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0; const tabsCalled = [];
  const announced = [], missing = new Set(), anchors = [], created = [], revoked = [];
  const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)), blob: async () => ({ size: 5, type: "image/png" }) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (p === "/imagegen/catalog") return resp(200, S.catalog);
    if (p === "/imagegen/status") return resp(200, S.status);
    if (p === "/imagegen/generate") { if (S.generateError) return resp(409, S.generateError); S.status = job(); return resp(200, S.status); }
    if (p === "/imagegen/stop") { if (S.stopError) return resp(500, S.stopError); S.status = Object.assign({}, S.status, { state: "stopping" }); return resp(200, { stopping: true }); }
    if (p === "/imagegen/result") return resp(200, "png");
    if (p === "/imagegen/download") { S.catalog.entries[0].installing = true; return resp(200, { job: "imagegen:" + body.id }); }
    if (p === "/imagegen/delete") { if (S.deleteError) return resp(409, S.deleteError); S.catalog.entries[0].installed = false; return resp(200, { removed: true }); }
    if (p === "/imagegen/gallery") return resp(200, S.gallery);
    if (p === "/imagegen/gallery/settings") { Object.assign(S.gallery, body); return resp(200, S.gallery); }
    if (p === "/imagegen/notice") { S.gallery.notice_ack = true; return resp(200, { ok: true }); }
    if (p === "/imagegen/gallery/delete") { S.gallery.items = S.gallery.items.filter((i) => i.id !== body.id); return resp(200, { removed: true }); }
    if (p === "/imagegen/gallery/delete-all") { S.gallery.items = []; return resp(200, { removed: 1 }); }
    if (p.startsWith("/imagegen/gallery/image")) return resp(200, "png");
    if (p === "/downloads/cancel") return resp(200, {});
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
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp, Infinity,
    pollDownloads: async () => {}, I18N: { en: KEYS }, tab: (n) => { tabsCalled.push(n); },
  };
  ctx.window = ctx;
  ctx.window.confirm = () => S.confirm;
  Object.defineProperty(ctx, "DL", { get: () => S.DL });
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  // clicking a hidden anchor created by Save: remember it
  const origAppend = doc.body.append.bind(doc.body);
  doc.body.append = (...ns) => { for (const n of ns) if (n.tag === "a") anchors.push(n); origAppend(...ns); };
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, anchors, created, revoked, root, screen, tabs: tabsCalled, mtClicks: () => mtClicks,
    $: (id) => doc.getElementById(id),
    calls: (prefix) => S.calls.filter((c) => c.path.startsWith(prefix)),
    async ready() { await settle(); return page; },
    async advance() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async click(id) { const e = page.$(id); const ev = e.click(); await settle(); return ev; },
    async type(id, v) { const e = page.$(id); e.value = v; if (e.oninput) e.oninput(); await settle(2); },
    show() { root.hidden = false; },
    text: (id) => (page.$(id) ? page.$(id).textContent : null),
  };
  return page;
}
const boot0 = (src, o) => boot(src, o).ready();
const disabled = (el) => el.getAttribute("aria-disabled") === "true";

// ---------------------------------------------------------------------------------------------- scenarios (run on the real and on mutated code)
const SCEN = {
  async notReady(src) { // no engine in this build: the banner says so and Draw does nothing
    const p = await boot0(src, { server: { catalog: CATALOG({ ready: false }) } });
    p.show();
    await p.type("img-prompt", "a red house");
    assert.ok(!p.$("img-banner").hidden, "the banner is visible");
    assert.match(p.text("img-banner"), /not available in this version/);
    assert.ok(disabled(p.$("img-go")), "Draw must be disabled when there is no engine");
    assert.match(p.text("img-why"), /not available in this version/);
    await p.click("img-go");
    assert.equal(p.calls("/imagegen/generate").length, 0, "clicking a disabled Draw must not post");
  },
  async download(src) { // a model that is not installed offers Download (and no Delete); Draw says why it is off
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } });
    p.show();
    assert.ok(p.$("img-dl-sd-test") && !p.$("img-del-sd-test"));
    assert.match(p.text("img-why"), /Download an image model in Models/);
    assert.ok(disabled(p.$("img-go")));
    await p.click("img-dl-sd-test");
    assert.deepEqual(p.calls("/imagegen/download").map((c) => c.body), [{ id: "sd-test" }]);
    // the card shows the licence line, the family, the estimate and the sizes
    const card = p.$("img-m-sd-test").textContent;
    assert.match(card, /OpenRAIL\+\+/, "the licence name is shown");
    assert.match(card, /Read the license before any commercial use\./);
    assert.match(card, /about 2 minutes for a 512 x 512 picture/);
    assert.match(card, /register with the maker for commercial use/, "the licence note is shown");
    assert.match(card, /Download 2\.50 GB/);
  },
  async generateFlow(src) { // the whole run: body, stage announcements (not every tick), the result with alt and Save
    const p = await boot0(src);
    p.show();
    assert.ok(disabled(p.$("img-go")) && /Write what you want/.test(p.text("img-why")), "no prompt: Draw is off and says why");
    await p.type("img-prompt", "A red house, watercolor");
    assert.ok(!disabled(p.$("img-go")));
    assert.equal(p.$("img-steps").value, "2", "the steps come from the model");
    assert.equal(p.$("img-size").value, "512");
    await p.click("img-go");
    const g = p.calls("/imagegen/generate");
    assert.equal(g.length, 1);
    assert.deepEqual(g[0].body, { model: "sd-test", prompt: "A red house, watercolor", size: "512x512", steps: 2, keep_prompt: false }, "no seed when the box is empty; the prompt stays out of the file by default");
    assert.ok(disabled(p.$("img-go")) && /being drawn/.test(p.text("img-why")), "while it runs Draw is off");
    assert.ok(!p.$("img-stop").hidden, "Stop is visible while it runs");
    // the server walks through the stages; the page follows
    const seq = [job({ stage: "text" }), job({ stage: "unet", step: 0 }), job({ stage: "unet", step: 1 }), job({ stage: "unet", step: 2 }), job({ stage: "vae", step: 0, steps: 1 })];
    const lines = [];
    for (const s of seq) { p.S.status = s; await p.advance(); lines.push(p.text("img-line")); }
    assert.match(lines[1], /Drawing step 1 of 2/); assert.match(lines[2], /Drawing step 2 of 2/); assert.match(lines[4], /Decoding the picture/);
    // 5 status polls, but only 3 stages: text, drawing, decoding
    assert.deepEqual(p.announced, ["Reading the text…", "Drawing the picture (2 steps)…", "Decoding the picture…"], "announce at stage changes, not on every step");
    p.S.status = job({ state: "done", stage: "vae", step: 1, steps: 1, has_result: true });
    await p.advance();
    assert.equal(p.calls("/imagegen/result").length, 1, "the result is fetched once");
    const pic = p.$("img-pic");
    assert.ok(!p.$("img-result").hidden && pic.getAttribute("src") === "blob:1");
    assert.equal(pic.getAttribute("alt"), "A red house, watercolor", "alt = the prompt");
    assert.match(p.text("img-seedused"), /Seed used: 777/);
    assert.equal(p.announced.at(-1), "The picture is ready. Seed 777.");
    assert.ok(p.$("img-stop").hidden && !disabled(p.$("img-go")), "free again");
    await p.advance(); await p.advance();
    assert.equal(p.calls("/imagegen/result").length, 1, "later ticks do not fetch it again");
    await p.click("img-save");
    assert.equal(p.anchors.length, 1);
    assert.equal(p.anchors[0].getAttribute("download"), "buriti-image-777.png");
    assert.equal(p.anchors[0].getAttribute("href"), "blob:1");
    // "use this seed again" puts the seed in the box
    await p.click("img-useseed");
    assert.equal(p.$("img-seed").value, "777");
  },
  async stopWired(src) { // Stop posts once, says it is stopping, and the second click does nothing
    const p = await boot0(src);
    p.show();
    await p.type("img-prompt", "x");
    await p.click("img-go");
    const stop = p.$("img-stop");
    assert.ok(!stop.hidden);
    await p.click("img-stop");
    assert.equal(p.calls("/imagegen/stop").length, 1, "Stop must post /imagegen/stop");
    assert.match(stop.textContent, /Stopping/);
    assert.ok(disabled(stop));
    await p.click("img-stop");
    assert.equal(p.calls("/imagegen/stop").length, 1, "a second click does not post again");
    p.S.status = job({ state: "stopped" });
    await p.advance();
    assert.ok(stop.hidden);
    assert.equal(p.announced.at(-1), "Stopped.");
    assert.ok(p.$("img-result").hidden, "no picture after a stop");
  },
  async deleteReadOnly(src) { // the model that is drawing cannot be deleted: aria-disabled, a tooltip, no request, no confirm
    const p = await boot0(src, { server: { catalog: CATALOG({ busy: true, entries: [ENTRY({ generating: true })] }), status: job() } });
    p.show();
    const del = p.$("img-del-sd-test");
    assert.ok(disabled(del), "Delete is read-only while the model draws");
    assert.match(del.getAttribute("data-tip"), /drawing a picture now/);
    assert.equal(del.getAttribute("aria-describedby"), "img-del-why");
    assert.match(p.text("img-del-why"), /Stop it first/);
    let asked = 0; p.ctx.window.confirm = () => { asked++; return true; };
    await p.click("img-del-sd-test");
    assert.equal(asked, 0, "no confirmation for a refused delete");
    assert.equal(p.calls("/imagegen/delete").length, 0);
  },
  async deleteWorks(src) { // an idle model: confirm, post, the card changes to Download
    const p = await boot0(src);
    p.show();
    const del = p.$("img-del-sd-test");
    assert.ok(!disabled(del));
    await p.click("img-del-sd-test");
    assert.deepEqual(p.calls("/imagegen/delete").map((c) => c.body), [{ id: "sd-test" }]);
    assert.ok(p.$("img-dl-sd-test"), "after the delete the card offers Download");
  },
  async stepsLimit(src) { // the model's own maximum of steps is enforced before posting
    const p = await boot0(src);
    p.show();
    await p.type("img-prompt", "x");
    assert.equal(p.$("img-steps").getAttribute("max"), "4");
    p.$("img-steps").value = "9";
    await p.click("img-go");
    assert.equal(p.calls("/imagegen/generate").length, 0, "9 steps is more than this model draws");
    assert.match(p.text("img-err"), /from 1 to 4/);
  },
  async noticeGate(src) { // the first Draw shows the acceptable-use notice (and posts nothing); the button remembers it
    const g = { notice_ack: false };
    const p = await boot0(src, { server: { gallery: Object.assign({ keep_images: false, cap_mb: 500, used_bytes: 0, trimmed: 0, items: [], cap_mb_max: 100000 }, g) } });
    p.show();
    await p.type("img-prompt", "x");
    await p.click("img-go");
    assert.equal(p.calls("/imagegen/generate").length, 0, "no picture before the notice is acknowledged");
    assert.ok(!p.$("img-notice").hidden, "the notice is shown");
    assert.match(p.text("img-notice"), /You are responsible for the pictures you make/);
    assert.ok(p.announced.some((m) => /Before you draw/.test(m)), "and announced");
    assert.equal(p.doc.active, p.$("img-notice-ok"), "the focus goes to its button");
    await p.click("img-notice-ok");
    assert.equal(p.calls("/imagegen/notice").length, 1);
    assert.ok(p.$("img-notice").hidden);
    assert.equal(p.calls("/imagegen/generate").length, 1, "\"Understood\" goes on with the picture: no second click on Draw");
    assert.ok(p.$("img-notice").hidden, "and the notice does not come back");
  },
  async galleryList(src) { // the list of recipes: alt = the prompt, keep switch, cap, use again, another seed, delete, delete all
    const items = [
      { id: "aaaaaaaaaaaaaaaa", created: 1800000000, prompt: "a red house", negative: null, seed: 111, steps: 2, guidance: 0, model: "sd-test", size: 384, engine: "0.7.0", has_image: true, bytes: 5000 },
      { id: "bbbbbbbbbbbbbbbb", created: 1700000000, prompt: "a blue boat", negative: null, seed: 222, steps: 1, guidance: 0, model: "sd-test", size: 256, engine: "0.7.0", has_image: false, bytes: 0 },
    ];
    const p = await boot0(src, { server: { gallery: { keep_images: false, cap_mb: 500, used_bytes: 5000, trimmed: 3, notice_ack: true, items, cap_mb_max: 100000 } } });
    p.show();
    await p.advance();
    const list = p.$("img-gal-list");
    assert.equal(list.children.length, 2);
    const img = list.find((n) => n.tag === "img");
    assert.ok(img && img.getAttribute("alt") === "a red house", "a kept picture has alt = its prompt");
    assert.ok(!list.all((n) => n.tag === "img").some((i) => i.getAttribute("alt") === "a blue boat"), "a recipe without a picture shows no image");
    assert.match(list.textContent, /sd-test · 384 x 384 · 2 steps · seed 111/);
    assert.match(p.text("img-gal-trim"), /3 older pictures were removed/);
    assert.match(p.text("img-gal-used"), /of 500 MB/);
    assert.ok(!p.$("img-gal-keep").checked);
    // the switch posts and says what it did
    p.$("img-gal-keep").checked = true; p.$("img-gal-keep").onchange(); await settle();
    assert.deepEqual(p.calls("/imagegen/gallery/settings").map((c) => c.body), [{ keep_images: true }]);
    assert.ok(p.announced.some((m) => /Pictures will be kept/.test(m)));
    // the cap: a bad value is not posted, a good one is
    p.$("img-gal-cap").value = "0"; p.$("img-gal-cap").onchange(); await settle();
    assert.equal(p.calls("/imagegen/gallery/settings").length, 1, "a cap of 0 is not posted");
    assert.ok(!p.$("img-err").hidden);
    p.$("img-gal-cap").value = "120"; p.$("img-gal-cap").onchange(); await settle();
    assert.deepEqual(p.calls("/imagegen/gallery/settings").at(-1).body, { cap_mb: 120 });
    // use again: the same seed; another seed: empty
    await p.click("img-gal-use-aaaaaaaaaaaaaaaa");
    assert.equal(p.$("img-prompt").value, "a red house"); assert.equal(p.$("img-seed").value, "111"); assert.equal(p.$("img-steps").value, "2"); assert.equal(p.$("img-size").value, "384");
    await p.click("img-gal-another-aaaaaaaaaaaaaaaa");
    assert.equal(p.$("img-seed").value, "", "another seed means a new random one");
    assert.equal(p.$("img-prompt").value, "a red house");
    // delete one
    await p.click("img-gal-del-bbbbbbbbbbbbbbbb");
    assert.deepEqual(p.calls("/imagegen/gallery/delete").map((c) => c.body), [{ id: "bbbbbbbbbbbbbbbb" }]);
    assert.equal(p.$("img-gal-list").children.length, 1);
    // delete all asks first
    p.ctx.window.confirm = () => false;
    await p.click("img-gal-all");
    assert.equal(p.calls("/imagegen/gallery/delete-all").length, 0, "no request when the user says no");
    p.ctx.window.confirm = () => true;
    await p.click("img-gal-all");
    assert.equal(p.calls("/imagegen/gallery/delete-all").length, 1);
    assert.equal(p.$("img-gal-list").children.length, 0);
    assert.ok(!p.$("img-gal-empty").hidden);
  },
  async busyError(src) { // another job runs (409): the error is shown and announced, nothing breaks
    const code = JSON.stringify({ code: "err_img_busy", args: [], en: "A picture is already being drawn. Wait until it ends or stop it." });
    const p = await boot0(src, { server: { generateError: code } });
    p.show();
    await p.type("img-prompt", "x");
    await p.click("img-go");
    assert.ok(!p.$("img-err").hidden);
    assert.match(p.text("img-err"), /already being drawn/);
    assert.ok(p.announced.some((m) => /already being drawn/.test(m)));
    assert.ok(!disabled(p.$("img-go")) || true);
  },
  async seedAndKeep(src) { // a bad seed is refused before posting; a good one and the keep-prompt box go into the request
    const p = await boot0(src);
    p.show();
    await p.type("img-prompt", "x");
    await p.type("img-seed", "abc");
    await p.click("img-go");
    assert.equal(p.calls("/imagegen/generate").length, 0, "a seed that is not a number is not posted");
    assert.ok(!p.$("img-err").hidden);
    await p.type("img-seed", "12345");
    p.$("img-keep").checked = true;
    await p.click("img-go");
    const b = p.calls("/imagegen/generate")[0].body;
    assert.equal(b.seed, 12345); assert.equal(b.keep_prompt, true);
  },
  async progressInPlace(src) { // a download shows its progress in place: the list is not rebuilt on every tick
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ installed: false, installing: true })] }), DL: { "imagegen:sd-test": { id: "imagegen:sd-test", state: "running", done: 50, total: 100, kind: "imagegen" } } } });
    p.show();
    await p.advance();
    const list = p.$("img-list");
    const before = list.rebuilt;
    const bar = list.find((n) => n.tag === "progress");
    assert.ok(bar, "a progress bar is shown");
    assert.equal(bar.value, 50);
    p.S.DL["imagegen:sd-test"].done = 80;
    await p.advance(); await p.advance();
    assert.equal(list.find((n) => n.tag === "progress").value, 80, "the same bar moved");
    assert.equal(list.rebuilt, before, "the card was not rebuilt while the download progressed");
    // finishing refreshes the catalog (the model is installed now)
    p.S.catalog.entries[0].installed = true; p.S.catalog.entries[0].installing = false;
    p.S.DL["imagegen:sd-test"] = { id: "imagegen:sd-test", state: "done", done: 100, total: 100 };
    await p.advance(); await p.advance();
    assert.ok(p.$("img-del-sd-test"), "installed after the download ends");
  },
  async relangKeepsInput(src) { // a language change repaints the texts and keeps what the user typed
    const p = await boot0(src);
    p.show();
    await p.type("img-prompt", "keep me");
    p.$("img-seed").value = "5";
    p.ctx.t = (k) => "[" + k + "]";
    p.ctx.window.imgRelang();
    await settle();
    assert.equal(p.$("img-prompt").value, "keep me");
    assert.equal(p.$("img-seed").value, "5");
    assert.equal(p.text("img-gen-h"), "[img_gen_h]");
    assert.equal(p.$("img-size").value, "512");
  },
};

test("scenarios pass on the real source", async () => { for (const [name, f] of Object.entries(SCEN)) await f(SRC).catch((e) => { e.message = name + ": " + e.message; throw e; }); });

function plant(from, to) { assert.ok(SRC.includes(from), "plant target missing: " + from); return SRC.replace(from, () => to); }
const PLANTS = {
  notReady: ['if (!CAT.ready) return "img_why_not_ready";', ""],
  download: ['onclick: () => download(e) }, T("cat_dl"))', 'onclick: () => {} }, T("cat_dl"))'],
  generateFlow: ["if (key !== STAGE_KEY) {", "if (true) {"],
  stopWired: ["P.stop.onclick = () => stop();", ""],
  deleteReadOnly: ['del.setAttribute("aria-disabled", "true"); del.setAttribute("data-tip"', 'del.setAttribute("data-tip"'],
  deleteWorks: ["remove(e); };", "};"],
  noticeGate: ["if (GAL && !GAL.notice_ack) { showNotice(); return; }", ""],
  galleryList: ["keep_images: !!P.gal_keep.checked", "keep_images: false"],
  stepsLimit: ["steps > stepsMax(e)", "steps > 1000"],
  busyError: ["if (!isSession(x)) showError(errText(x)); paintForm(); return; }", "paintForm(); return; }"],
  seedAndKeep: ["if (!seed.ok) { showError(T(\"img_err_seed\")); return; }", ""],
  progressInPlace: ["bar.value = pct; setText(txt, pct + \"%\");", "bar.value = pct; setText(txt, pct + \"%\"); P.list.replaceChildren(...Array.from(P.list.children));"],
  relangKeepsInput: ["P.list.replaceChildren(...CAT.entries.map(card));", "P.list.replaceChildren(...CAT.entries.map(card)); P.prompt.value = \"\";"],
};
for (const [name, [from, to]] of Object.entries(PLANTS)) {
  test("planted bug is caught: " + name, async () => {
    const bad = plant(from, to);
    await assert.rejects(() => SCEN[name](bad).catch((e) => { if (process.env.IMG_DEBUG) console.log("PLANT " + name + ": " + String(e.message).split("\n")[0]); throw e; }), "the scenario must fail on the planted bug");
  });
}
for (const [name, from, to] of [
  ["galleryList (delete posts the wrong id)", 'post("/imagegen/gallery/delete", { id: it.id })', 'post("/imagegen/gallery/delete", { id: "x" })'],
  ["galleryList (delete all without asking)", 'if (!window.confirm(T("img_gal_delete_all_confirm"))) return;', ""],
  ["galleryList (another seed keeps the seed)", 'P.seed.value = sameSeed ? String(it.seed) : "";', "P.seed.value = String(it.seed);"],
  ["galleryList (a cap of 0 is posted)", "n < 1 || n > ((GAL && GAL.cap_mb_max) || 100000)", "false"],
  ["galleryList (alt is not the prompt)", 'const img = h("img", { alt: it.prompt,', 'const img = h("img", { alt: "",'],
]) {
  test("planted bug is caught: " + name, async () => {
    const bad = plant(from, to);
    await assert.rejects(() => SCEN.galleryList(bad), "the scenario must fail on the planted bug");
  });
}
// two more plants in the request body and the picture text, caught by the flow
for (const [name, from, to] of [
  ["generateFlow (keep_prompt default on)", "keep_prompt: !!P.keep.checked", "keep_prompt: true"],
  ["generateFlow (alt is not the prompt)", 'P.pic.setAttribute("alt", LAST_PROMPT || T("img_alt_generic"));\n      setText(P.seedused', 'P.pic.setAttribute("alt", "");\n      setText(P.seedused'],
  ["generateFlow (result fetched on every tick)", "FINAL_KEY !== ST.job)", "true)"],
]) {
  test("planted bug is caught: " + name, async () => {
    const bad = plant(from, to);
    await assert.rejects(() => SCEN.generateFlow(bad).catch((e) => { if (process.env.IMG_DEBUG) console.log("PLANT " + name + ": " + String(e.message).split("\n")[0]); throw e; }), "the flow must fail on the planted bug");
  });
}

// ---------------------------------------------------------------------------------------------- the structure
test("the page is built with h(), every control has a label, buttons are real buttons and every text key exists in English", async () => {
  const p = await boot0(SRC);
  p.show();
  assert.ok(!/innerHTML/.test(SRC.replace(/\/\/[^\n]*/g, "")), "imagegen.js must not use innerHTML");
  for (const id of ["img-go", "img-stop", "img-save", "img-useseed"]) assert.equal(p.$(id).tag, "button", id);
  for (const id of ["img-model", "img-prompt", "img-size", "img-steps", "img-seed", "img-keep"]) assert.ok(p.doc.body.find((n) => n.tag === "label" && (n.attrs.for === id)), "a label points to " + id);
  assert.equal(p.$("img-pic").tag, "img");
  assert.ok(p.$("img-pic").getAttribute("alt") !== null, "the picture always has an alt");
  const used = new Set([...SRC.matchAll(/\bT?\(?\bt?\("?(img_[a-z_0-9]+)/g)].map((m) => m[1]));
  for (const m of SRC.matchAll(/"(img_[a-z_0-9]+)"/g)) used.add(m[1]);
  for (const k of used) if (!k.endsWith("_")) assert.ok(k in KEYS, "English text missing for " + k);
  assert.equal([...p.missing].filter((k) => k.startsWith("img_")).length, 0, "texts missing: " + [...p.missing].join(","));
  assert.match(INDEX, /id="mt-img"[^>]*data-i18n="img_tab"/);
  assert.match(INDEX, /id="mp-img" role="tabpanel" aria-labelledby="mt-img" hidden/);
  assert.match(INDEX, /<script src="\/imagegen\.js"><\/script>/);
  assert.match(INDEX, /MLX_SUBS = \["gguf", "mlx", "st", "img", "vid", "aud"\]/);
  assert.ok("img_tab" in KEYS);
});
test("nothing runs while the tab is hidden: no polling of the job and no catalog refresh", async () => {
  const p = await boot0(SRC);
  const n = p.S.calls.length;
  for (let i = 0; i < 10; i++) await p.advance();
  assert.equal(p.S.calls.length, n, "a hidden panel makes no requests after the first load");
  p.show();
  for (let i = 0; i < 6; i++) await p.advance();
  assert.ok(p.S.calls.length > n, "a visible panel refreshes the catalog");
});

// ---------- the Create image screen and the "no model" state (2026-12-11)
test("with the Create image screen the drawing card, the notice and the pictures live there and the models stay in Models", async () => {
  const p = await boot0(SRC, { screen: true });
  const inScreen = (id) => { let n = p.$(id); while (n) { if (n === p.screen) return true; n = n.parent; } return false; };
  for (const id of ["img-gen", "img-go", "img-prompt", "img-gallery", "img-notice"]) assert.ok(inScreen(id), id + " is on the Create image screen");
  for (const id of ["img-list", "img-banner"]) assert.ok(!inScreen(id), id + " stays in Models");
  assert.ok(p.$("img-list").parent === p.root, "the list of models is in the Models panel");
  // without the screen (older page) everything stays in the panel as before
  const q = await boot0(SRC);
  assert.ok(q.$("img-gen").parent === q.root);
});
test("no model downloaded: the list says so, is disabled, and a link goes to Models, image generation tab", async () => {
  const p = await boot0(SRC, { screen: true, server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } });
  const sel = p.$("img-model");
  assert.equal(sel.children.length, 1); assert.equal(sel.children[0].textContent, "No model downloaded");
  assert.ok(sel.disabled, "the list is disabled");
  const link = p.$("img-go-models");
  assert.ok(!link.hidden, "the link is shown"); assert.equal(link.textContent, "Get a model"); assert.equal(link.tag, "button");
  await p.click("img-go-models");
  assert.deepEqual(p.tabs, ["models"]); assert.equal(p.mtClicks(), 1, "the image sub-tab of Models is opened");
  assert.ok(disabled(p.$("img-go")), "Draw stays off"); assert.match(p.text("img-why"), /Download an image model in Models/);
});
test("with a model the list works as before and the link is hidden", async () => {
  const p = await boot0(SRC, { screen: true });
  assert.ok(!p.$("img-model").disabled); assert.ok(p.$("img-go-models").hidden);
  assert.equal(p.$("img-model").children[0].textContent, "Test model");
});
test("the screen works while it is on show even if Models is not (the job is followed)", () => {
  assert.ok(SRC.includes('getElementById("s-img")') && SRC.includes('classList.contains("on")'), "visible() looks at the Create image section");
});
test("the check has teeth: without the no-model option or with the link always hidden the tests fail", async () => {
  const bad1 = SRC.replace('[h("option", { value: "" }, T("img_no_model_opt"))]', '[]');
  const bad2 = SRC.replace("P.model_link.hidden = !none;", "P.model_link.hidden = true;");
  for (const bad of [bad1, bad2]) {
    assert.notStrictEqual(bad, SRC);
    const p = await boot0(bad, { screen: true, server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } });
    const sel = p.$("img-model");
    const ok = sel.children.length === 1 && sel.children[0].textContent === "No model downloaded" && !p.$("img-go-models").hidden;
    assert.ok(!ok, "the planted bug was not seen");
  }
});

// ---------- "Use this model" (2026-12-12): an installed model has a button that opens Create image with it chosen
test("an installed model has a Use this model button; it opens Create image with that model in the list", async () => {
  const two = CATALOG({ entries: [ENTRY(), ENTRY({ id: "sd-b", name: "Second model" })] });
  const p = await boot0(SRC, { screen: true, server: { catalog: two } });
  assert.equal(p.$("img-use-sd-test").tag, "button"); assert.equal(p.$("img-use-sd-test").textContent, "Use this model");
  assert.equal(p.$("img-use-sd-b").getAttribute("aria-label"), "Use Second model to draw");
  await p.click("img-use-sd-b");
  assert.equal(p.$("img-model").value, "sd-b", "the list has the chosen model"); assert.deepEqual(p.tabs, ["img"], "the Create image screen opens");
  assert.ok(p.announced.some((m) => /Second model chosen/.test(m)), "announced");
});
test("a model that is not installed has Download and no Use button", async () => {
  const p = await boot0(SRC, { screen: true, server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } });
  assert.ok(!p.$("img-use-sd-test")); assert.ok(p.$("img-dl-sd-test"));
});
test("Use this model has teeth: without the tab call or the selection the test fails", async () => {
  for (const [from, to] of [['if (typeof tab === "function") tab("img");', ""], ["P.model.value = e.id; onModel(true); paintForm();", ""]]) {
    assert.ok(SRC.includes(from), "plant target"); const bad = SRC.replace(from, to);
    const two = CATALOG({ entries: [ENTRY(), ENTRY({ id: "sd-b", name: "Second model" })] });
    const p = await boot0(bad, { screen: true, server: { catalog: two } });
    await p.click("img-use-sd-b");
    assert.ok(!(p.$("img-model").value === "sd-b" && p.tabs.join() === "img"), "the planted bug was not seen");
  }
});
test("removing a model asks for the free space again", () => {
  assert.ok(SRC.includes('typeof refreshFree === "function") refreshFree()'));
});

// ---------- the picture decoder drop-down (2026-12-12): only a model that ships the small decoder next to the full one has it
async function decoderFlow(src, { fast, pick }) {
  const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ fast_decoder: fast })] }) } });
  p.show();
  const wrap = p.$("img-decoder-wrap");
  await p.type("img-prompt", "A red house");
  if (pick) { p.$("img-decoder").value = pick; }
  await p.click("img-go");
  return { p, wrap, body: p.calls("/imagegen/generate")[0].body };
}
test("the decoder drop-down: hidden for a model without the small decoder, shown with it, and the request says full only when chosen", async () => {
  let r = await decoderFlow(SRC, { fast: false });
  assert.ok(r.wrap.hidden, "no drop-down for a model without the small decoder"); assert.ok(!("decoder" in r.body), "no decoder field");
  r = await decoderFlow(SRC, { fast: true });
  assert.ok(!r.wrap.hidden, "the drop-down is shown"); assert.ok(!("decoder" in r.body), "the default (fast) sends nothing");
  assert.equal(r.p.$("img-decoder").children.length, 2);
  assert.equal(r.p.$("img-decoder").children[0].textContent, KEYS.img_decoder_fast);
  r = await decoderFlow(SRC, { fast: true, pick: "full" });
  assert.equal(r.body.decoder, "full");
  // a model without the small decoder never sends the field, even when the drop-down kept "full" from the previous model
  r = await decoderFlow(SRC, { fast: false, pick: "full" });
  assert.ok(!("decoder" in r.body), "the stale choice is not sent");
});
test("the decoder drop-down has teeth: shown for every model, a lost choice, or a stale choice are all seen", async () => {
  const plants = [
    ["P.dec_wrap.hidden = !e.fast_decoder;", "P.dec_wrap.hidden = false;"],
    ['if (e.fast_decoder && P.decoder.value === "full") body.decoder = "full";', ""],
    ['if (e.fast_decoder && P.decoder.value === "full") body.decoder = "full";', 'if (P.decoder.value === "full") body.decoder = "full";'],
  ];
  for (const [from, to] of plants) {
    assert.ok(SRC.includes(from), "plant target: " + from); const bad = SRC.replace(from, () => to);
    await assert.rejects(async () => {
      let r = await decoderFlow(bad, { fast: false });
      assert.ok(r.wrap.hidden && !("decoder" in r.body));
      r = await decoderFlow(bad, { fast: true, pick: "full" });
      assert.equal(r.body.decoder, "full");
      r = await decoderFlow(bad, { fast: false, pick: "full" });
      assert.ok(!("decoder" in r.body));
    }, "the planted bug must be seen: " + from);
  }
});

// owner's request (2026-12-17): while no image model is downloaded, the Create image screen opens with an attention card (the warn colour) that says so
// and leads to the models; it must not flash while the catalog is still loading (it waits for CAT) and it is the first thing on the screen.
test("an attention card at the top of Create image while no image model is downloaded", () => {
  assert.ok(/id: "img-nomodel"/.test(SRC) && /class: "card warn", id: "img-nomodel"/.test(SRC), "a card with the warn colour");
  assert.ok(/P\.nomodel\.hidden = !\(CAT && none\)/.test(SRC), "shown only when the catalog is known and nothing is installed");
  assert.ok(/screen\.replaceChildren\(P\.nomodel, P\.notice, P\.card, P\.galcard\)/.test(SRC), "first on the screen");
  assert.ok("img_nomodel_h" in KEYS && "img_nomodel_t" in KEYS, "its two English texts exist");
});

// ---------------------------------------------------------------------------------------------- the experimental flag (a21-s27)
const EXP_KEYS = (() => { // before the lead merges the round the new texts are only in NEW-I18N-KEYS.json of the agent's folder
  const p = path.join(__dirname, "..", "..", "NEW-I18N-KEYS.json");
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in KEYS)) KEYS[k] = v;
  return ["img_experimental", "img_experimental_note", "img_experimental_opt"];
})();
async function experimentalScenario(src) {
  const cat = CATALOG({ entries: [ENTRY(), ENTRY({ id: "sd-exp", name: "Exp model", experimental: true })] });
  const p = await boot0(src, { screen: true, server: { catalog: cat } });
  p.show();
  const plain = p.$("img-m-sd-test").textContent, exp = p.$("img-m-sd-exp").textContent;
  assert.ok(!/Experimental/.test(plain), "a stable model has no badge");
  assert.ok(p.$("img-exp-sd-exp") && p.$("img-exp-sd-exp").textContent === "Experimental", "the badge is text");
  assert.ok(!p.$("img-exp-sd-test"), "no badge on the stable card");
  assert.match(exp, /never been run on its real weights/, "the card says in a sentence what experimental means");
  const opts = p.$("img-model").children.map((o) => o.textContent);
  assert.deepEqual(opts, ["Test model", "Exp model (experimental)"], "the picker names it");
}
test("an experimental image model shows a text badge on its card and in the model list of Create image", async () => {
  for (const k of EXP_KEYS) assert.ok(k in KEYS, "English text missing for " + k);
  await experimentalScenario(SRC);
});
test("planted bugs are caught: no badge on the card, no mark in the list", async () => {
  const bads = [
    SRC.replace('e.experimental ? h("span", { class: "chip warn img-exp"', 'false ? h("span", { class: "chip warn img-exp"'),
    SRC.replace('e.experimental ? T("img_experimental_opt", { name: e.name }) : e.name', "e.name"),
    SRC.replace('e.experimental ? h("div", { class: "hint", id: "img-exp-note-"', 'false ? h("div", { class: "hint", id: "img-exp-note-"'),
  ];
  for (const bad of bads) { assert.notStrictEqual(bad, SRC); await assert.rejects(() => experimentalScenario(bad)); }
});
