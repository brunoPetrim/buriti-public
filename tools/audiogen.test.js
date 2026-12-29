// Test of audio generation in the page: the top-bar button "Create audio" (next to "Create video"), the screen #s-aud, the "Audio generation"
// sub-tab of Models and web/audiogen.js, against the contract of the /api/audiogen/* routes (src/audiogen_api.rs), with a small fake DOM, a fake
// fetch and fake timers: no browser, no server. The scenarios are plain functions, so the same checks also run against a MUTATED copy of the
// source with a bug planted on purpose (Speak enabled with no text, an announcement on every tick, a Stop that is not wired, a list that is
// deleted without asking, a model that cannot be downloaded offered for download, ...): each planted bug must make its scenario fail.
// The English texts come from the app itself (tools/lib-i18n-en.js reads web/i18n*.js).
// Run: node --test tools/audiogen.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..", "web");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(WEB, "audiogen.js"), "utf8")); // the plant targets span lines: read with LF whatever the line end
const INDEX = LF(fs.readFileSync(path.join(WEB, "index.html"), "utf8"));
const KEYS = require("./lib-i18n-en").english(); // the English texts of the app itself (web/i18n*.js), no copy to keep in step
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 8) { for (let i = 0; i < n; i++) await tick(); }
const between = (s, a, b) => { const i = s.indexOf(a); assert.ok(i >= 0, "missing " + a); const j = s.indexOf(b, i); assert.ok(j > i, "missing " + b); return s.slice(i, j); };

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
  set innerHTML(v) { throw new Error("innerHTML is not allowed in audiogen.js"); }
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
const VOICES = [{ id: "juliana", label: "Juliana", gender: "female" }, { id: "caio", label: "Caio", gender: "male" }];
const ENTRY = (o) => Object.assign({
  id: "kitten-test", name: "Kitten test (Portuguese)", family: "StyleTTS 2, 17M", license: "Apache License 2.0", license_url: "https://example.org/l",
  license_note: "Free to use, including commercially, under the Apache License 2.0.", credits: ["Kitten TTS 2 by KittenML, Apache License 2.0"], maker_request: "",
  size: 20000000, ram_mb: 400, files: 4, langs: ["pt-BR"], planned: ["en", "es"], voices: VOICES, sample_rate: 24000,
  speed_note: "about half a second for ten seconds of speech", experimental: true, native: true, available: true, unavailable: "",
  installed: true, installing: false, speaking: false, fit: { verdict: "fits", reason: "{}" },
}, o || {});
const CATALOG = (o) => Object.assign({ ready: true, busy: false, entries: [ENTRY()], text_max: 4000, speed_min: 0.5, speed_max: 2, apache_url: "https://www.apache.org/licenses/LICENSE-2.0" }, o || {});
const ID = "0123456789abcdef";
const job = (o) => Object.assign({ id: ID, state: "running", done: 0, total: 0, elapsed_ms: 100, error: null, model: "kitten-test", voice: "juliana", lang: "pt-BR", speed: 1, chars: 10, seconds: 0, has_result: false, kept: false }, o || {});
const ITEM = (o) => Object.assign({ id: "aaaaaaaaaaaaaaa1", created: 1, text: "Ola, mundo.", model: "kitten-test", voice: "juliana", lang: "pt-BR", speed: 1, seconds: 1.5, engine: "0.9.0", has_audio: false, bytes: 0 }, o || {});

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const root = doc.createElement("div"); root.setAttribute("id", "mp-aud"); root.setAttribute("hidden", ""); doc.body.append(root);
  let screen = null; if (opts.screen) { screen = doc.createElement("div"); screen.setAttribute("id", "aud-screen"); doc.body.append(screen); }
  const mtAud = doc.createElement("button"); mtAud.setAttribute("id", "mt-aud"); let mtClicks = 0; mtAud.onclick = () => { mtClicks++; }; doc.body.append(mtAud);
  const S = { jobs: [], items: [], keep_audio: false, cap_mb: 200, used_bytes: 0, calls: [], catalog: CATALOG(), speakError: null, deleteError: null, fileError: null, confirm: true, DL: {} };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0; const tabsCalled = [];
  const announced = [], missing = new Set(), anchors = [], created = [], revoked = [];
  const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)), blob: async () => ({ size: 5, type: "audio/wav" }) });
  const jobsBody = () => ({ jobs: S.jobs, busy: S.jobs.some((j) => j.state === "running" || j.state === "stopping"), keep_audio: S.keep_audio, cap_mb: S.cap_mb, used_bytes: S.used_bytes, trimmed: 0, items: S.items, cap_mb_max: 100000 });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, body });
    if (p === "/audiogen/models") return resp(200, S.catalog);
    if (p === "/audiogen/jobs") return resp(200, jobsBody());
    if (p === "/audiogen/speak") { if (S.speakError) return resp(409, S.speakError); S.jobs = [job()]; return resp(200, S.jobs[0]); }
    if (p === "/audiogen/stop") { S.jobs = S.jobs.map((j) => Object.assign({}, j, { state: "stopping" })); return resp(200, { stopping: true }); }
    if (p.startsWith("/audiogen/file/")) { if (S.fileError) return resp(404, S.fileError); return resp(200, "wav"); }
    if (p === "/audiogen/download") { S.catalog.entries[0].installing = true; return resp(200, { job: "audiogen:" + body.id }); }
    if (p === "/audiogen/delete") { if (S.deleteError) return resp(409, S.deleteError); S.catalog.entries[0].installed = false; return resp(200, { removed: true }); }
    if (p === "/audiogen/settings") { if ("keep_audio" in body) S.keep_audio = body.keep_audio; if ("cap_mb" in body) S.cap_mb = body.cap_mb; return resp(200, jobsBody()); }
    if (p === "/audiogen/item/delete") { S.items = S.items.filter((i) => i.id !== body.id); return resp(200, { removed: true }); }
    if (p === "/audiogen/items/delete-all") { S.items = []; return resp(200, { removed: 1 }); }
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
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post; this.safeHref = safeHref;", ctx);
  // clicking a hidden anchor created by Download: remember it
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
  async noModel(src) { // nothing downloaded: a card on the screen sends to Models; Speak is off and says why
    const p = await boot0(src, { screen: true, server: { catalog: CATALOG({ entries: [ENTRY({ installed: false })] }) } });
    assert.ok(!p.$("aud-nomodel").hidden, "the attention card is visible when no model is installed");
    assert.match(p.text("aud-nomodel"), /No audio model yet/);
    assert.ok(p.$("aud-model").hasOwnProperty("disabled") ? p.$("aud-model").disabled : true, "the model list is disabled");
    await p.type("aud-text", "Ola, mundo.");
    assert.ok(disabled(p.$("aud-go")));
    assert.match(p.text("aud-why"), /Download a voice model first/);
    await p.click("aud-go");
    assert.equal(p.calls("/audiogen/speak").length, 0, "clicking a disabled Speak must not post");
    await p.click("aud-nomodel-btn");
    assert.deepEqual(p.tabs, ["models"], "the card sends to Models");
    assert.equal(p.mtClicks(), 1, "and opens the Audio generation tab");
  },
  async noEngine(src) { // no engine in this build: Speak says so
    const p = await boot0(src, { server: { catalog: CATALOG({ ready: false }) } });
    p.show();
    await p.type("aud-text", "Ola");
    assert.ok(disabled(p.$("aud-go")));
    assert.match(p.text("aud-why"), /not available in this build/);
  },
  async cards(src) { // the cards: download, licence, credits, voices, soon list, an entry that cannot be downloaded
    const unavailable = ENTRY({ id: "canora-test", name: "Canora test", installed: false, available: false, unavailable: "Not ready yet: its graph needs operators the engine does not have.", files: 0, credits: ["Koniwa tnc (CC BY 3.0)"], maker_request: "The maker asks that the voice is not used to impersonate a person." });
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ installed: false }), unavailable] }) } });
    p.show();
    assert.ok(p.$("aud-dl-kitten-test") && !p.$("aud-del-kitten-test"), "a model that is not installed offers Download and no Delete");
    await p.click("aud-dl-kitten-test");
    assert.deepEqual(p.calls("/audiogen/download").map((c) => c.body), [{ id: "kitten-test" }]);
    const card = p.$("aud-m-kitten-test").textContent;
    assert.match(card, /Apache License 2\.0/, "the licence name is shown");
    assert.match(card, /Experimental/, "the experimental badge");
    assert.match(card, /Download 20\.0 MB; memory about 400 MB/);
    assert.match(card, /Voices: Juliana, Caio/);
    assert.match(card, /pt-BR/);
    assert.match(card, /cannot write the sounds yet: en, es/, "the languages that will come");
    assert.match(card, /about half a second for ten seconds of speech/);
    // credits: closed first, a button opens them
    const credits = p.$("aud-credits-kitten-test");
    assert.ok(credits.hidden, "the credits are closed");
    const cb = p.$("aud-credits-btn-kitten-test");
    assert.equal(cb.getAttribute("aria-expanded"), "false");
    await p.click("aud-credits-btn-kitten-test");
    assert.ok(!credits.hidden && cb.getAttribute("aria-expanded") === "true");
    assert.match(credits.textContent, /Kitten TTS 2 by KittenML/);
    assert.match(credits.textContent, /Read the Apache License 2\.0/);
    // the entry that cannot be downloaded: a button that says why and posts nothing
    const b = p.$("aud-dl-canora-test");
    assert.ok(b && disabled(b), "its Download is aria-disabled, not removed");
    assert.match(p.$("aud-unavail-canora-test").textContent, /Not ready yet/);
    const before = p.calls("/audiogen/download").length;
    await p.click("aud-dl-canora-test");
    assert.equal(p.calls("/audiogen/download").length, before, "nothing is requested for a model that cannot be downloaded");
    await p.click("aud-credits-btn-canora-test");
    assert.match(p.$("aud-credits-canora-test").textContent, /CC BY 3\.0/);
    assert.match(p.$("aud-credits-canora-test").textContent, /impersonate/);
  },
  async speakFlow(src) { // the whole run: body, stage announcements (not every tick), the result with the player and Download .wav
    const p = await boot0(src, { screen: true });
    p.show();
    assert.ok(disabled(p.$("aud-go")) && /Write a text of 1 to 4000/.test(p.text("aud-why")), "no text: Speak is off and says why");
    assert.equal(p.$("aud-voice").value, "juliana");
    assert.equal(p.$("aud-lang").value, "pt-BR");
    assert.equal(p.$("aud-speed").value, "1");
    await p.type("aud-text", "  Ola, mundo. Isto e um teste.  ");
    assert.ok(!disabled(p.$("aud-go")));
    assert.match(p.text("aud-count"), /^\d+ of 4000 characters$/);
    await p.click("aud-go");
    const g = p.calls("/audiogen/speak");
    assert.equal(g.length, 1);
    assert.deepEqual(g[0].body, { model: "kitten-test", text: "Ola, mundo. Isto e um teste.", voice: "juliana", lang: "pt-BR", speed: 1, keep: false }, "the text is trimmed; the audio is not kept by default");
    assert.ok(disabled(p.$("aud-go")) && /being made/.test(p.text("aud-why")), "while it runs Speak is off");
    assert.ok(!p.$("aud-stop").hidden, "Stop is visible while it runs");
    // the server walks through the stages; the page follows
    const seq = [job({ done: 0, total: 0 }), job({ done: 0, total: 3 }), job({ done: 1, total: 3 }), job({ done: 2, total: 3 })];
    const lines = [];
    for (const s of seq) { p.S.jobs = [s]; await p.advance(); lines.push(p.text("aud-line")); }
    assert.match(lines[0], /Loading the voice/); assert.match(lines[1], /Speaking: part 1 of 3/); assert.match(lines[3], /Speaking: part 3 of 3/);
    assert.deepEqual(p.announced, ["Loading the voice...", "Speaking: part 1 of 3"], "announce at stage changes, not on every part");
    p.S.jobs = [job({ state: "done", done: 3, total: 3, has_result: true, seconds: 1.5 })];
    await p.advance();
    assert.equal(p.calls("/audiogen/file/").length, 1, "the audio is fetched once");
    assert.equal(p.calls("/audiogen/file/")[0].path, "/audiogen/file/" + ID);
    assert.ok(!p.$("aud-result").hidden && p.$("aud-player").getAttribute("src") === "blob:1");
    assert.equal(p.$("aud-player").getAttribute("aria-label"), "The audio that was made");
    assert.equal(p.$("aud-player").getAttribute("controls"), "", "the player has its controls");
    assert.match(p.text("aud-line"), /Done: 1\.5 seconds of speech\./);
    assert.ok(p.announced.includes("Done: 1.5 seconds of speech."), "the end is announced once");
    assert.ok(!p.$("aud-unkept").hidden && /not kept on this computer/.test(p.text("aud-unkept")), "a speech that was not kept says so, next to Download");
    assert.ok(p.announced.includes("This speech is not kept on this computer. Download it now if you want to keep it."), "and it is announced");
    assert.ok(!disabled(p.$("aud-go")) && p.$("aud-stop").hidden, "Speak is back, Stop is gone");
    // Download .wav
    const n0 = p.anchors.length;
    await p.click("aud-save");
    assert.equal(p.anchors.length, n0 + 1);
    const a = p.anchors[p.anchors.length - 1];
    assert.equal(a.getAttribute("href"), "blob:1");
    assert.equal(a.getAttribute("download"), "buriti-speech-" + ID + ".wav");
    assert.ok(p.announced.includes("File saved."));
  },
  async keptHint(src) { // a speech that WAS kept does not carry the warning
    const p = await boot0(src, { screen: true });
    p.show();
    await p.type("aud-text", "Ola");
    await p.click("aud-go");
    p.S.jobs = [job({ state: "done", done: 1, total: 1, has_result: true, seconds: 1, kept: true })];
    await p.advance();
    assert.ok(!p.$("aud-result").hidden, "the result is shown");
    assert.ok(p.$("aud-unkept").hidden, "no warning for a kept speech");
    assert.ok(!p.announced.some((m) => /not kept on this computer/.test(m)));
  },
  async stopFlow(src) { // Stop posts, is off while stopping, and the end is "Stopped." with no audio
    const p = await boot0(src, { screen: true, server: { jobs: [job({ total: 4, done: 1 })] } });
    p.show();
    await p.advance();
    assert.ok(!p.$("aud-stop").hidden, "a job that runs when the page opens is followed");
    await p.click("aud-stop");
    assert.equal(p.calls("/audiogen/stop").length, 1, "Stop posts");
    assert.ok(disabled(p.$("aud-stop")) && p.text("aud-stop") === "Stopping...");
    p.S.jobs = [job({ state: "stopped", total: 4, done: 2 })];
    await p.advance();
    assert.ok(p.announced.includes("Stopped."));
    assert.equal(p.calls("/audiogen/file/").length, 0, "a stopped job has no audio to fetch");
    assert.ok(p.$("aud-result").hidden);
  },
  async failure(src) { // a failed job shows the translated text of the server's error and no player
    const p = await boot0(src, { screen: true });
    p.show();
    await p.type("aud-text", "Ola");
    await p.click("aud-go");
    p.S.jobs = [job({ state: "failed", error: JSON.stringify({ code: "err_aud_failed", args: ["the voice file is damaged"], en: "Speech generation failed: the voice file is damaged" }) })];
    await p.advance();
    assert.match(p.text("aud-err"), /the voice file is damaged/);
    assert.ok(!p.$("aud-err").hidden && p.$("aud-result").hidden);
    assert.ok(p.announced.some((m) => /damaged/.test(m)), "the error is announced");
  },
  async refused(src) { // the server refuses (busy): the page shows the text, nothing runs
    const p = await boot0(src, { screen: true, server: { speakError: JSON.stringify({ code: "err_aud_busy", args: [], en: "A speech is already being made. Wait until it ends or stop it." }) } });
    p.show();
    await p.type("aud-text", "Ola");
    await p.click("aud-go");
    assert.match(p.text("aud-err"), /already being made/);
    assert.ok(!disabled(p.$("aud-go")), "the button works again after a refusal");
  },
  async limits(src) { // the text counter and the cap
    const p = await boot0(src, { screen: true });
    p.show();
    await p.type("aud-text", "a".repeat(4001));
    assert.equal(p.text("aud-count"), "4001 of 4000 characters");
    assert.ok(disabled(p.$("aud-go")));
    await p.type("aud-text", "a".repeat(4000));
    assert.ok(!disabled(p.$("aud-go")));
  },
  async items(src) { // the list: the text always, Play, Use again, Delete, Delete all (asks), the settings
    const p = await boot0(src, { screen: true, server: { items: [ITEM({ id: "aaaaaaaaaaaaaaa2", text: "Segundo texto", has_audio: true, bytes: 100 }), ITEM()], used_bytes: 100 } });
    p.show();
    assert.ok(p.$("aud-it-aaaaaaaaaaaaaaa1") && p.$("aud-it-aaaaaaaaaaaaaaa2"), "a card for each speech");
    assert.match(p.text("aud-it-aaaaaaaaaaaaaaa2"), /Segundo texto/);
    assert.match(p.text("aud-it-aaaaaaaaaaaaaaa2"), /audio kept/);
    assert.ok(!/audio kept/.test(p.text("aud-it-aaaaaaaaaaaaaaa1")));
    assert.match(p.text("aud-it-aaaaaaaaaaaaaaa1"), /kitten-test, voice juliana, 1\.5 s, speed 1\.00/);
    // Play fetches the file and sets the player; a speech whose audio was not kept says so
    await p.click("aud-play-aaaaaaaaaaaaaaa2");
    assert.equal(p.calls("/audiogen/file/")[0].path, "/audiogen/file/aaaaaaaaaaaaaaa2");
    assert.equal(p.$("aud-player").getAttribute("src"), "blob:1");
    p.S.fileError = JSON.stringify({ code: "err_aud_no_result", args: [], en: "There is no audio for this speech." });
    await p.click("aud-play-aaaaaaaaaaaaaaa1");
    assert.match(p.text("aud-err"), /The audio of this speech was not kept/);
    // Download: only the speech whose audio is kept has the button; it fetches that file and hands it over as a .wav
    assert.ok(p.$("aud-itemdl-aaaaaaaaaaaaaaa2") && !p.$("aud-itemdl-aaaaaaaaaaaaaaa1"), "Download only where the audio is kept");
    assert.match(p.$("aud-itemdl-aaaaaaaaaaaaaaa2").getAttribute("aria-label"), /^Download the audio of: Segundo texto$/);
    p.S.fileError = null; // the file of the first speech is there again
    const n1 = p.anchors.length;
    await p.click("aud-itemdl-aaaaaaaaaaaaaaa2");
    assert.equal(p.calls("/audiogen/file/").slice(-1)[0].path, "/audiogen/file/aaaaaaaaaaaaaaa2");
    assert.equal(p.anchors.length, n1 + 1);
    const ia = p.anchors[p.anchors.length - 1];
    assert.equal(ia.getAttribute("download"), "buriti-speech-aaaaaaaaaaaaaaa2.wav");
    assert.ok(/^blob:/.test(ia.getAttribute("href")) && p.announced.includes("File saved."));
    p.$("aud-err").textContent = ""; // the message of the earlier Play is gone: what shows next must come from the Download
    p.S.fileError = JSON.stringify({ code: "err_aud_no_result", args: [], en: "There is no audio for this speech." });
    await p.click("aud-itemdl-aaaaaaaaaaaaaaa2");
    assert.match(p.text("aud-err"), /The audio of this speech was not kept/, "a file that is gone is explained, not a silent failure");
    p.S.fileError = null;
    // Use again puts the recipe back in the form
    await p.click("aud-again-aaaaaaaaaaaaaaa2");
    assert.equal(p.$("aud-text").value, "Segundo texto");
    assert.equal(p.$("aud-voice").value, "juliana");
    // the settings
    p.$("aud-keepall").checked = true; p.$("aud-keepall").onchange(); await settle();
    assert.deepEqual(p.calls("/audiogen/settings").map((c) => c.body), [{ keep_audio: true }]);
    p.$("aud-cap").value = "50"; p.$("aud-cap").onchange(); await settle();
    assert.deepEqual(p.calls("/audiogen/settings").map((c) => c.body).pop(), { cap_mb: 50 });
    const n = p.calls("/audiogen/settings").length;
    p.$("aud-cap").value = "0"; p.$("aud-cap").onchange(); await settle();
    assert.equal(p.calls("/audiogen/settings").length, n, "a cap out of range is not sent");
    assert.match(p.text("aud-err"), /Use a whole number between 1 and 100000/);
    // Delete one
    await p.click("aud-itemdel-aaaaaaaaaaaaaaa1");
    assert.deepEqual(p.calls("/audiogen/item/delete").map((c) => c.body), [{ id: "aaaaaaaaaaaaaaa1" }]);
    // Delete all asks first
    p.S.confirm = false;
    await p.click("aud-del-all");
    assert.equal(p.calls("/audiogen/items/delete-all").length, 0, "no confirmation, no delete");
    p.S.confirm = true;
    await p.click("aud-del-all");
    assert.equal(p.calls("/audiogen/items/delete-all").length, 1);
  },
  async delete(src) { // deleting a model asks first and the model that speaks cannot be deleted
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [ENTRY({ speaking: true })] }) } });
    p.show();
    const del = p.$("aud-del-kitten-test");
    assert.ok(del && disabled(del), "the model that speaks has Delete off");
    await p.click("aud-del-kitten-test");
    assert.equal(p.calls("/audiogen/delete").length, 0);
    const q = await boot0(src, { server: { confirm: false } });
    q.show();
    await q.click("aud-del-kitten-test");
    assert.equal(q.calls("/audiogen/delete").length, 0, "no confirmation, no delete");
    q.S.confirm = true;
    await q.click("aud-del-kitten-test");
    assert.deepEqual(q.calls("/audiogen/delete").map((c) => c.body), [{ id: "kitten-test" }]);
  },
  async langFilter(src) { // the list shows the language of the filter, and always what is installed or installing
    const es = ENTRY({ id: "kitten-es", name: "Kitten es", langs: ["es-ES"], installed: false });
    const de = ENTRY({ id: "kitten-de", name: "Kitten de", langs: ["de"], installed: false });
    const have = ENTRY({ id: "kitten-de-have", name: "Kitten de installed", langs: ["de"], installed: true });
    const pt = ENTRY({ id: "kitten-pt", name: "Kitten pt", installed: false });
    const st = ENTRY({ id: "supertonic-t", name: "Supertonic t (31 languages)", langs: ["pt", "fr", "ko"], installed: false });
    const p = await boot0(src, { server: { catalog: CATALOG({ entries: [pt, es, de, have, st] }) } });
    p.show();
    assert.ok(p.$("aud-m-supertonic-t"), "a model that lists the plain code 'pt' is listed for the filter pt-BR");
    const card = p.$("aud-m-supertonic-t");
    const ct = (function walk(n) { return (n.textContent || "") + (n.children || []).map(walk).join(""); })(card);
    assert.ok(/Supertonic t \(3 languages\)/.test(ct) && !/31 languages/.test(ct), "the language count of the name is the real one of the entry: " + ct.slice(0, 80));
    const opts = Array.from(p.$("aud-langfilter").children || []).map((o) => o.getAttribute("value"));
    assert.ok(opts.includes("pt-BR") && !opts.includes("pt"), "the plain code is not offered next to its regional one: " + opts.join(","));
    assert.ok(opts.includes("fr") && opts.includes("ko"), "a plain code with no regional one stays");
    assert.ok(p.$("aud-m-kitten-pt"), "the language of the filter (the page is in English with no English voice: Portuguese) is listed");
    assert.ok(!p.$("aud-m-kitten-es") && !p.$("aud-m-kitten-de"), "the other languages are hidden");
    assert.ok(!p.$("aud-m-kitten-de-have"), "an installed model of another language is hidden too");
    const f = p.$("aud-langfilter");
    assert.ok(f && (f.children || f.options || []).length >= 4, "the filter lists all languages and the choice of all");
    f.value = "es-ES"; f.onchange(); await p.advance();
    assert.ok(p.$("aud-m-kitten-es") && !p.$("aud-m-kitten-pt") && !p.$("aud-m-supertonic-t"), "choosing a language lists its models");
    f.value = "fr"; f.onchange(); await p.advance();
    assert.ok(p.$("aud-m-supertonic-t") && !p.$("aud-m-kitten-es"), "a plain code finds the model that lists it");
    f.value = ""; f.onchange(); await p.advance();
    assert.ok(p.$("aud-m-kitten-es") && p.$("aud-m-kitten-de") && p.$("aud-m-kitten-pt"), "all languages lists everything");
  },
  async busyAtOpen(src) { // another job runs when the page opens: Speak is off and says so
    const p = await boot0(src, { screen: true, server: { jobs: [job({ total: 3 })] } });
    p.show();
    await p.advance();
    await p.type("aud-text", "Ola");
    assert.ok(disabled(p.$("aud-go")) && /being made/.test(p.text("aud-why")));
  },
};

test("the scenarios pass on the real page code", async () => {
  for (const [name, f] of Object.entries(SCEN)) {
    try { await f(SRC); } catch (e) { e.message = name + ": " + e.message; throw e; }
  }
});

// ---------------------------------------------------------------------------------------------- planted bugs: each one must break its scenario
const MUTANTS = [
  ["the list download names the wrong file", 'download: "buriti-speech-" + it.id + ".wav"', 'download: "buriti-speech-x.wav"', "items"],
  ["the list offers Download for a speech with no audio", "const dl = it.has_audio ? h(", "const dl = true ? h(", "items"],
  ["the warning also shows for a kept speech", "P.unkept.hidden = kept !== false;", "P.unkept.hidden = false;", "keptHint"],
  ["the warning never shows", "P.unkept.hidden = kept !== false;", "P.unkept.hidden = true;", "speakFlow"],
  ["a gone file is a silent failure in the list", 'showError(/err_aud_no_result/.test(String((x && x.message) || "")) ? T("aud_not_kept") : errText(x)); }\n  }\n  function save() {', 'void 0; }\n  }\n  function save() {', "items"],
  ["Speak enabled with no text", 'if (!txt || txt.length > textMax()) return "aud_why_text";', "", "speakFlow"],
  ["an announcement on every tick", "if (key !== STAGE_KEY) { STAGE_KEY = key; announce(line); }", "announce(line);", "speakFlow"],
  ["Stop is not wired", "P.stop.onclick = () => stop();", "P.stop.onclick = () => {};", "stopFlow"],
  ["Delete all without asking", 'if (!window.confirm(T("aud_delete_all_confirm"))) return;', "", "items"],
  ["the audio is always kept", "keep: !!P.keep.checked", "keep: true", "speakFlow"],
  ["a model that cannot be downloaded is offered for download", "if (!e.available) {", "if (false) {", "cards"],
  ["the downloaded file is not a wav", '".wav", style:', '".mp3", style:', "speakFlow"],
  ["a model is deleted without asking", 'if (!window.confirm(T("mlx_remove_confirm", { name: nm(e) }))) return;', "", "delete"],
  ["the model that speaks can be deleted", "if (e.speaking || (activeJob() && activeJob().model === e.id)) {", "if (false) {", "delete"],
  ["the text is not trimmed", "text: P.text.value.trim()", "text: P.text.value", "speakFlow"],
  ["the filter hides nothing", "if (e.installing) return true; // a download in progress stays in view; an installed model of another language is hidden like any other (All languages lists everything)\n    // an entry that lists a plain code (\"pt\": Supertonic) speaks every region of it (\"pt-BR\")\n    return (e.langs || []).some((l) => l === FILTER || (l.indexOf(\"-\") < 0 && l.toLowerCase() === baseLang(FILTER)));", "return true;", "langFilter"],
  ["a plain language code does not match its regions", "(l.indexOf(\"-\") < 0 && l.toLowerCase() === baseLang(FILTER))", "false", "langFilter"],
  ["the name keeps the English language note", "const note = /^\\d+/.test(m[2])", "if (true) return e.name;\n    const note = /^\\d+/.test(m[2])", "langFilter"],
  ["the plain code is listed twice", "return Array.from(seen).filter((l) => l.indexOf(\"-\") >= 0 || !Array.from(seen).some((o) => o !== l && baseLang(o) === l.toLowerCase()));", "return Array.from(seen);", "langFilter"],
  ["the credits are open from the start", 'h("div", { id: "aud-credits-" + e.id, hidden: "", class: "hint" },', 'h("div", { id: "aud-credits-" + e.id, class: "hint" },', "cards"],
  ["the cap is sent without a check", "if (!Number.isFinite(n) || n < 1 || n > max) {", "if (false) {", "items"],
  ["a refusal leaves the page waiting", "} catch (x) { BUSY_REQ = false; if (!isSession(x)) showError(errText(x)); paintForm(); return; }", "} catch (x) { if (!isSession(x)) showError(errText(x)); paintForm(); return; }", "refused"],
];
for (const [name, find, repl, scen] of MUTANTS) {
  test("planted bug: " + name + " is caught by " + scen, async () => {
    assert.ok(SRC.includes(find), "the plant target moved in web/audiogen.js: " + find.slice(0, 60));
    const mut = SRC.split(find).join(repl);
    assert.notEqual(mut, SRC);
    let failed = false;
    try { await SCEN[scen](mut); } catch (e) { failed = true; }
    assert.ok(failed, "the scenario " + scen + " must fail when: " + name);
  });
}

// ---------------------------------------------------------------------------------------------- the page: top bar, screen, tab, scripts
test("the top bar has the Create audio button right after Create video: a real button with a speaker icon, a tooltip and no text", () => {
  const panel = between(INDEX, '<div class="grow" id="morepanel">', 'id="pillbox"');
  const re = /<span class="tipbox"><button id="t-aud" class="btn sec sm navicon" type="button" data-i18n-aria="aud_screen_tab" aria-describedby="t-aud-tip"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false">([\s\S]*?)<\/svg><\/button><span id="t-aud-tip" class="tip" role="tooltip" data-i18n="aud_screen_tab"><\/span><\/span>/;
  const m = re.exec(panel);
  assert.ok(m, "the button has the same markup as the other icon buttons of the top bar");
  assert.ok(/<path d="[^"]+"\/>.*<path/.test(m[1]) && !/<text|<image/.test(m[1]), "the icon is inline SVG paths (a loudspeaker with sound waves)");
  assert.ok(!/id="t-aud"[^>]*data-i18n="/.test(panel), "no text in the icon button: the name is the aria-label");
  // right after the video button and before Compare
  const vidEnd = panel.indexOf('<span id="t-vid-tip" class="tip" role="tooltip" data-i18n="vid_screen_tab"></span></span>') + '<span id="t-vid-tip" class="tip" role="tooltip" data-i18n="vid_screen_tab"></span></span>'.length;
  assert.ok(vidEnd > 100);
  assert.equal(panel.slice(vidEnd).trimStart().indexOf('<span class="tipbox"><button id="t-aud"'), 0, "Create audio sits right next to Create video");
  assert.ok(panel.indexOf('id="t-aud"') < panel.indexOf('id="t-cmp"'));
  // not in the written menu
  assert.ok(!between(INDEX, '<nav id="mainnav"', "</nav>").includes("t-aud"));
  // its texts exist
  assert.ok(KEYS.aud_screen_tab && KEYS.aud_tab);
});

test("on a phone the top-bar buttons are the menu #morepanel, so Create audio is in it; the tab logic knows the new screen", () => {
  const panel = between(INDEX, '<div class="grow" id="morepanel">', 'id="pillbox"');
  assert.ok(panel.includes('id="t-aud"'), "the button is inside #morepanel");
  const css = between(INDEX, "<style>", "</style>");
  const phone = css.indexOf("@media (max-width:600px) {");
  assert.ok(phone > 0 && css.indexOf("body.m-more-open header .grow", phone) > 0, "the phone block shows #morepanel as the floating menu");
  assert.ok(INDEX.includes('aria-controls="morepanel"'), "and the phone button that opens it exists");
  assert.equal((INDEX.match(/\["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3, "tab(), the click wiring and the title know the audio screen");
  assert.ok(INDEX.includes('for (const n of ["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"]) $("t-" + n).onclick = () => goTab(n);'));
  // the same classes make the open screen look open and give it the focus ring as the others
  assert.ok(css.indexOf("button.navicon.on {") > 0 && css.indexOf("button.navicon:focus-visible {") > 0);
});

test("the screen #s-aud and the Models sub-tab follow the pattern of the other generation screens", () => {
  assert.match(INDEX, /<section id="s-aud" aria-labelledby="t-aud">\s*<h2 class="sr" data-i18n="aud_screen_tab"><\/h2>\s*<div id="aud-screen"><\/div>\s*<div id="diar-screen" role="group" data-i18n-aria="diar_heading"><\/div>\s*<\/section>/);
  assert.match(INDEX, /id="mt-aud"[^>]*role="tab"|role="tab" id="mt-aud"/);
  assert.match(INDEX, /id="mt-aud"[^>]*aria-controls="mp-aud"[^>]*data-i18n="aud_tab"/);
  assert.match(INDEX, /<div id="mp-aud" role="tabpanel" aria-labelledby="mt-aud" hidden><\/div>/);
  assert.ok(!/<section[^>]*id="mp-aud"/.test(INDEX) && !/<section[^>]*id="aud-screen"/.test(INDEX), "no <section> inside the screen");
  assert.match(INDEX, /const MLX_SUBS = \["gguf", "mlx", "st", "img", "vid", "aud"\]/);
  assert.match(INDEX, /\$\("mt-aud"\)\.onclick = \(\) => mlxTap\("aud"\);/);
  assert.match(INDEX, /#mt-aud \{ order:11; \} #mp-aud \{ order:12; \}/, "phone: the tab is a section after the video one");
  assert.match(INDEX, /<script src="\/audiogen\.js"><\/script>/);
  assert.match(INDEX, /if \(typeof audRelang === "function"\) audRelang\(\);/, "a language change repaints the page");
  const srv = fs.readFileSync(path.join(__dirname, "..", "src", "server.rs"), "utf8"), dev = fs.readFileSync(path.join(__dirname, "..", "src", "webdev.rs"), "utf8");
  assert.ok(srv.includes('.route("/audiogen.js", get(|| async { js(web!("audiogen.js")) }))'));
  assert.ok(srv.includes(".merge(crate::audiogen_api::routes())"));
  assert.ok(dev.includes('"audiogen.js"'));
  const opn = fs.readFileSync(path.join(__dirname, "..", "src", "openai.rs"), "utf8");
  assert.ok(opn.includes('.route("/audio/speech", post(crate::audiogen_api::v1_speech))'));
});

test("every text of the page exists in English and the code follows the accessibility rules", () => {
  const used = new Set();
  for (const m of SRC.matchAll(/["'](aud_[a-z0-9_]+)["']/g)) if (!m[1].endsWith("_")) used.add(m[1]); // a key ending in _ is a prefix completed with a model id
  for (const id of ["kitten", "canora-portuguese"]) assert.ok(("aud_license_" + id) in KEYS, "licence note of " + id);
  for (const id of ["kitten-tts-2-nano-pt", "kitten-tts-2-pico-pt", "kitten-tts-2-mini-pt", "canora-portuguese"]) assert.ok(("aud_speed_" + id) in KEYS, "speed note of " + id);
  for (const k of used) assert.ok(k in KEYS, "text missing: " + k);
  assert.ok(!/\.innerHTML\b|insertAdjacentHTML|outerHTML/.test(SRC), "no innerHTML: all DOM is built with h()");
  assert.ok(!/<div[^>]*onclick/.test(SRC) && !/h\("div"[^)]*onclick/.test(SRC), "clickable controls are buttons, never a div");
  for (const m of SRC.matchAll(/h\("button", \{([^}]*)\}/g)) assert.ok(/type: "button"/.test(m[1]), "a button without type: " + m[1].slice(0, 60));
  assert.ok(SRC.includes("announce(") && SRC.includes("aria-disabled"), "state goes through announce() and a control that cannot be used is aria-disabled");
  assert.ok(!/console\.(log|error)\(/.test(SRC), "no console output");
  // the text of a speech never goes into an address
  assert.ok(!/api\([^)]*P\.text/.test(SRC), "the text is sent in the body, never in the URL");
  // the three error messages the server sends exist as texts
  for (const c of ["err_aud_busy", "err_aud_text", "err_aud_model", "err_aud_voice", "err_aud_ram", "err_aud_failed", "err_aud_in_use", "err_aud_item", "err_aud_no_result", "err_aud_cap", "err_aud_unavailable", "err_aud_not_installed", "err_aud_unknown", "err_aud_param", "err_aud_not_ready", "err_aud_stopped", "err_tts_lang_unsupported"]) assert.ok(c in KEYS, c);
});

test("the Kokoro entries share one licence note and one speed note, the Kitten entries only the licence note", () => {
  const line = SRC.split("\n").find((l) => l.includes("const noteId ="));
  assert.ok(line, "noteId exists");
  const noteId = new Function(line + "\nreturn noteId;")();
  assert.equal(noteId("kokoro-82m-pt", "kitten"), "kokoro");
  assert.equal(noteId("kokoro-82m-ja"), "kokoro");
  assert.equal(noteId("kitten-tts-2-nano-pt", "kitten"), "kitten");
  assert.equal(noteId("kitten-tts-2-nano-pt"), "kitten-tts-2-nano-pt", "each Kitten model has its own speed");
  assert.equal(noteId("canora-portuguese", "kitten"), "canora-portuguese");
});
