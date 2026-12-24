// Test of "Connect Claude Code" in one click: the button of the Anthropic card on the API screen and web/connect.js, against the contract of
// POST /api/connect/claude-code (src/connect_api.rs), with a small fake DOM and a fake fetch: no browser, no server. The scenarios are plain
// functions, so the same checks also run against a MUTATED copy of the source with a bug planted on purpose (the preview sent as a write, a
// write button when the file cannot be written, no announcement of the result, a button that stays disabled after an error, a button
// shown on a device of the network, ...): each planted bug must make its scenario fail.
// The English texts come from the app itself (tools/lib-i18n-en.js reads web/i18n*.js); the cc_* texts below are used until they are there.
// Run: node --test tools/connect.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const WEB = path.join(__dirname, "..", "web");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const SRC = LF(fs.readFileSync(path.join(WEB, "connect.js"), "utf8"));
const INDEX = LF(fs.readFileSync(path.join(WEB, "index.html"), "utf8"));
const CC = {
  cc_btn: "Connect Claude Code", cc_title: "Connect Claude Code", cc_keys: "These variables will be set (the key is hidden):",
  cc_file_new: "File: {path}. It does not exist yet and will be created.", cc_file_exists: "File: {path}. It exists; only the \"env\" entry will be changed.",
  cc_file_has_env: "File: {path}. It exists and already has these variables in \"env\": {keys}. Only the variables below are changed.",
  cc_backup_rule: "A backup of the old file is made first, next to it. Every other setting stays as it is.", cc_cannot: "The settings cannot be written.",
  cc_write: "Write the settings", cc_cancel: "Cancel", cc_close: "Close", cc_intro: "Claude Code will use Buriti as its model.",
  cc_done: "Done. Claude Code is connected: {path}", cc_done_backup: "Done. Claude Code is connected: {path}. Backup of the old file: {backup}",
  cc_done_same: "Nothing to change: {path} already has these settings.", error: "Error",
};
const KEYS = Object.assign({}, CC, require("./lib-i18n-en").english()); // the real texts win once they are in web/i18n*.js
const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 8) { for (let i = 0; i < n; i++) await tick(); }

// ---------------------------------------------------------------------------------------------- a tiny DOM
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) { this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.className = ""; this.value = ""; this.style = {}; this.onclick = null; this.disabled = false; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  get id() { return this.attrs.id || ""; }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get open() { return "open" in this.attrs; }
  showModal() { this.attrs.open = ""; this.ownerDoc.modal = this; }
  close() { delete this.attrs.open; this.closed = (this.closed || 0) + 1; }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in connect.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.append(...ns); }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  focus() { this.ownerDoc.active = this; }
  click() { if (this.disabled) return; if (this.onclick) return this.onclick({}); }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  find(pred) { let r = null; this.walk((n) => { if (!r && pred(n)) r = n; }); return r; }
}
function makeDoc() {
  const doc = { active: null, modal: null };
  doc.createElement = (tag) => { const e = new El(tag); e.ownerDoc = doc; return e; };
  doc.createTextNode = (s) => new Text(s);
  doc.body = doc.createElement("body");
  doc.getElementById = (id) => doc.body.find((n) => n.id === id);
  return doc;
}
const INDEX_FUNCS = (re, what) => { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; };
const PAGE_FUNCS = [
  INDEX_FUNCS(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  INDEX_FUNCS(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  INDEX_FUNCS(/^const post = [^\n]*/m, "post()"),
].join("\n");

// ---------------------------------------------------------------------------------------------- the fake server and the page
const PATH = "/example/user/.claude/settings.json";
const PREVIEW = (o) => Object.assign({ path: PATH, exists: true, valid_json: true, problem: null, existing_env_keys: ["FOO"],
  will_set: { ANTHROPIC_BASE_URL: "http://127.0.0.1:8421", ANTHROPIC_AUTH_TOKEN: "sk-b...", ANTHROPIC_MODEL: "buriti", ANTHROPIC_SMALL_FAST_MODEL: "buriti" } }, o || {});
function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const btn = doc.createElement("button"); btn.setAttribute("id", "cc-connect"); doc.body.append(btn);
  const note = doc.createElement("p"); note.setAttribute("id", "cc-note"); note.setAttribute("hidden", ""); doc.body.append(note);
  const S = { calls: [], preview: PREVIEW(), previewStatus: 200, write: { path: PATH, backup: PATH + ".buriti-backup-1000", keys_written: ["A"], changed: true }, writeStatus: 200 };
  Object.assign(S, opts.server || {});
  const announced = [], missing = new Set(), closeX = [];
  const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => body, text: async () => (typeof body === "string" ? body : JSON.stringify(body)) });
  const fakeFetch = async (url, init) => {
    init = init || {};
    const p = String(url).replace(/^\/api/, "");
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method: init.method || "GET", path: p, body });
    if (p === "/connect/claude-code") {
      if (body && body.write) return S.writeStatus >= 400 ? resp(S.writeStatus, S.writeError) : resp(200, S.write);
      return S.previewStatus >= 400 ? resp(S.previewStatus, S.previewError) : resp(200, S.preview);
    }
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console, location: { hostname: opts.host || "127.0.0.1" },
    t: (k) => { if (!(k in KEYS)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => { try { const o = JSON.parse(m); if (o && o.en) return o.en; } catch (e) { /* plain text */ } return String(m); },
    announce: (m) => announced.push(m), addCloseX: (d) => closeX.push(d),
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp,
  };
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, btn, note, announced, missing, closeX,
    $: (id) => doc.getElementById(id),
    async click(id) { const e = page.$(id); e.click(); await settle(); },
    text: (id) => (page.$(id) ? page.$(id).textContent : null),
  };
  return page;
}
const SECRET = "sk-buriti-0123456789abcdef-SECRET";

// ---------------------------------------------------------------------------------------------- scenarios (run on the real and on mutated code)
const SCEN = {
  async preview(src) { // the click asks for a preview, writes nothing and opens the dialog with the file, the variables (key hidden) and the backup rule
    const p = boot(src);
    assert.ok(typeof p.btn.onclick === "function");
    await p.click("cc-connect");
    assert.deepEqual(p.S.calls.map((c) => c.body), [{ write: false }], "one call, a preview, no write");
    const d = p.$("ccdlg");
    assert.ok(d && d.open, "the dialog is open");
    assert.equal(d.tag, "dialog");
    assert.equal(d.getAttribute("aria-labelledby"), "cc-title");
    assert.equal(p.closeX.length, 1, "the close X helper is applied to the dialog");
    assert.equal(p.doc.active, p.$("cc-title"), "the focus goes to the title");
    assert.match(p.text("cc-file"), /\/example\/user\/\.claude\/settings\.json/);
    assert.match(p.text("cc-file"), /already has these variables in "env": FOO/);
    const keys = p.text("cc-keys");
    assert.match(keys, /ANTHROPIC_BASE_URL=http:\/\/127\.0\.0\.1:8421/);
    assert.match(keys, /ANTHROPIC_AUTH_TOKEN=sk-b\.\.\./);
    assert.ok(!keys.includes(SECRET));
    assert.match(p.text("cc-backup"), /backup of the old file is made first/);
    assert.ok(p.$("cc-write") && !p.$("cc-write").hidden && p.$("cc-write").tag === "button" && p.$("cc-cancel").tag === "button");
    assert.equal(p.$("cc-write").textContent, "Write the settings");
    assert.equal(p.btn.disabled, false, "the button is usable again");
    assert.equal(p.S.calls.length, 1, "nothing is written before the confirmation");
  },
  async write(src) { // Write: one write call, the result with the backup path is shown and announced, the button turns into Close
    const p = boot(src);
    await p.click("cc-connect");
    await p.click("cc-write");
    assert.deepEqual(p.S.calls.map((c) => c.body), [{ write: false }, { write: true }]);
    const r = p.text("cc-result");
    assert.match(r, /Done\. Claude Code is connected: \/example\/user\/\.claude\/settings\.json\./);
    assert.match(r, /Backup of the old file: \/example\/user\/\.claude\/settings\.json\.buriti-backup-1000/);
    assert.ok(!p.$("cc-result").hidden);
    assert.deepEqual(p.announced, [r], "the result is announced once");
    assert.ok(p.$("cc-write").hidden, "no second write from the same dialog");
    assert.equal(p.text("cc-cancel"), "Close");
    assert.equal(p.doc.active, p.$("cc-cancel"));
  },
  async writeNoBackup(src) { // a new file has no backup: the line says so by not naming one; an unchanged file says nothing to change
    const p = boot(src, { server: { write: { path: PATH, backup: null, keys_written: ["A"], changed: true } } });
    await p.click("cc-connect"); await p.click("cc-write");
    assert.ok(!/Backup/.test(p.text("cc-result")) && /Done\./.test(p.text("cc-result")));
    const q = boot(src, { server: { write: { path: PATH, backup: null, keys_written: ["A"], changed: false } } });
    await q.click("cc-connect"); await q.click("cc-write");
    assert.match(q.text("cc-result"), /Nothing to change/);
  },
  async cancel(src) { // Cancel closes and never writes
    const p = boot(src);
    await p.click("cc-connect");
    await p.click("cc-cancel");
    assert.ok(!p.$("ccdlg").open);
    assert.equal(p.S.calls.length, 1);
    await p.click("cc-connect"); // reopening reuses one dialog and starts clean
    assert.ok(p.$("ccdlg").open);
    assert.equal(p.doc.body.children.filter((c) => c.id === "ccdlg").length, 1, "one dialog, not one per click");
    assert.equal(p.text("cc-result"), "");
  },
  async reopen(src) { // after a write, closing and opening again starts clean: no old result, Write is back
    const p = boot(src);
    await p.click("cc-connect"); await p.click("cc-write"); await p.click("cc-cancel");
    await p.click("cc-connect");
    assert.equal(p.text("cc-result"), "");
    assert.ok(p.$("cc-result").hidden);
    assert.ok(!p.$("cc-write").hidden);
    assert.equal(p.text("cc-cancel"), "Cancel");
  },
  async problem(src) { // a file that cannot be written: the reason is shown, there is no Write button
    const e = JSON.stringify({ code: "err_connect_invalid_json", args: [PATH], en: PATH + " is not valid JSON; it was left as it is." });
    const p = boot(src, { server: { preview: PREVIEW({ valid_json: false, problem: e, existing_env_keys: [], will_set: PREVIEW().will_set }) } });
    await p.click("cc-connect");
    assert.ok(p.$("ccdlg").open);
    assert.match(p.text("cc-problem"), /is not valid JSON/);
    assert.ok(!p.$("cc-problem").hidden);
    assert.ok(p.$("cc-write").hidden, "no Write button when the file must not be touched");
    assert.equal(p.S.calls.length, 1);
  },
  async previewError(src) { // the preview fails: a visible note and an announcement, no dialog, the button works again
    const e = JSON.stringify({ code: "err_connect_nohome", args: [], en: "Cannot find the home folder of this user." });
    const p = boot(src, { server: { previewStatus: 400, previewError: e } });
    await p.click("cc-connect");
    assert.equal(p.$("ccdlg"), null);
    assert.ok(!p.note.hidden);
    assert.match(p.note.textContent, /Cannot find the home folder/);
    assert.equal(p.announced.length, 1);
    assert.match(p.announced[0], /Cannot find the home folder/);
    assert.equal(p.btn.disabled, false, "the button is usable again after an error");
  },
  async writeError(src) { // the write fails: the message is shown and announced, Write stays available for another try
    const e = JSON.stringify({ code: "err_connect_io", args: [PATH, "denied"], en: "Could not read or write " + PATH + ": denied" });
    const p = boot(src, { server: { writeStatus: 400, writeError: e } });
    await p.click("cc-connect"); await p.click("cc-write");
    assert.match(p.text("cc-result"), /Could not read or write .*denied/);
    assert.equal(p.announced.length, 1);
    assert.ok(!p.$("cc-write").hidden && !p.$("cc-write").disabled, "Write can be tried again");
    assert.equal(p.$("cc-write").textContent, "Write the settings");
  },
  async network(src) { // a device of the network: the route is owner only, so the button is hidden and does nothing
    const p = boot(src, { host: "192.168.1.20" });
    assert.ok(p.btn.hidden);
    assert.equal(p.btn.onclick, null);
  },
};
test("the scenarios pass on the real page code", async () => {
  for (const [name, f] of Object.entries(SCEN)) {
    try { await f(SRC); } catch (e) { e.message = name + ": " + e.message; throw e; }
  }
});
test("pure helpers", () => {
  const w = vm.runInNewContext("window = {}; document = undefined; t = () => ''; " + SRC + "; window.ccPure", { location: { hostname: "x" } });
  assert.deepEqual(Array.from(w.keyLines({ will_set: { A: "1", B: "2" } })), ["A=1", "B=2"]);
  assert.equal(w.canWrite(PREVIEW()), true);
  assert.equal(w.canWrite(PREVIEW({ valid_json: false })), false);
  assert.equal(w.canWrite(PREVIEW({ problem: "x" })), false);
  assert.equal(w.canWrite(null), false);
  assert.equal(w.fileLine(PREVIEW({ exists: false }))[0], "cc_file_new");
  assert.equal(w.fileLine(PREVIEW({ existing_env_keys: [] }))[0], "cc_file_exists");
  assert.equal(w.fileLine(PREVIEW())[0], "cc_file_has_env");
  assert.equal(w.resultLine({ path: "p", backup: "b" })[0], "cc_done_backup");
  assert.equal(w.resultLine({ path: "p", backup: null, changed: false })[0], "cc_done_same");
  assert.equal(w.resultLine({ path: "p", backup: null, changed: true })[0], "cc_done");
  assert.deepEqual(JSON.parse(JSON.stringify(w.body(true))), { write: true });
  assert.deepEqual(JSON.parse(JSON.stringify(w.body(false, "  "))), { write: false }, "a blank folder means the global file");
  assert.deepEqual(JSON.parse(JSON.stringify(w.body(true, " /example/proj "))), { write: true, project: "/example/proj" });
});

// ---------------------------------------------------------------------------------------------- planted bugs: each one must break its scenario
const MUTANTS = [
  ["the preview is sent as a write", 'post("/connect/claude-code", body(false))', 'post("/connect/claude-code", body(true))', "preview"],
  ["the dialog is built again on every click", "if (dlg) return;", "", "cancel"],
  ["Write is offered although the file cannot be written", "E.write.hidden = !ok;", "E.write.hidden = false;", "problem"],
  ["the reason is not shown", "E.problem.hidden = ok;", "E.problem.hidden = true;", "problem"],
  ["the result is not announced", "announce(m); E.cancel.focus();", "E.cancel.focus();", "write"],
  ["the backup path is not shown", "if (r && r.backup) return", "if (false) return", "write"],
  ["Cancel writes", "onclick: () => dlg.close() }", "onclick: doWrite }", "cancel"],
  ["the button stays disabled after an error", "} finally { busy = false; btn.disabled = false; }", "} finally { }", "previewError"],
  ["an error is not announced", "setNote(m); announce(m);", "setNote(m);", "previewError"],
  ["Write cannot be tried again after an error", "E.result.hidden = false; E.write.disabled = false;", "E.result.hidden = false;", "writeError"],
  ["the button shows on a device of the network", "btn.hidden = true; return;", "return;", "network"],
  ["the dialog gets no close X", 'if (typeof addCloseX === "function") addCloseX(dlg);', "", "preview"],
  ["Write stays after the write", "E.write.hidden = true; E.cancel.textContent", "E.cancel.textContent", "write"],
  ["the old result stays on reopening", 'E.result.textContent = ""; E.result.hidden = true;', "", "reopen"],
];
for (const [name, find, repl, scen] of MUTANTS) {
  test("planted bug: " + name + " is caught by " + scen, async () => {
    assert.ok(SRC.includes(find), "the plant target moved in web/connect.js: " + find.slice(0, 60));
    const mut = SRC.split(find).join(repl);
    assert.notEqual(mut, SRC);
    let failed = false;
    try { await SCEN[scen](mut); } catch (e) { failed = true; }
    assert.ok(failed, "the scenario " + scen + " must fail when: " + name);
  });
}

// ---------------------------------------------------------------------------------------------- the page and the server wiring
test("the button, the script and the routes are wired", () => {
  assert.match(INDEX, /<button class="btn sm" type="button" id="cc-connect" data-i18n="cc_btn"[^>]*><\/button>/, "a real <button> in the Anthropic card");
  const card = INDEX.slice(INDEX.indexOf('id="anth-card"'), INDEX.indexOf('id="anth-card"') + 3000);
  assert.ok(card.includes('id="cc-connect"') && card.includes('id="cc-note"'));
  assert.ok(!/<div[^>]*onclick/.test(card));
  assert.ok(INDEX.includes('<script src="/connect.js"></script>'));
  assert.match(INDEX, /id="api-copy-yaml"/, "the Continue YAML has a Copy button");
  assert.match(INDEX, /\$\("api-copy-yaml"\)\.onclick = \(ev\) => copyText\(real\.yaml/, "and it copies the real key");
  const server = fs.readFileSync(path.join(__dirname, "..", "src", "server.rs"), "utf8");
  assert.ok(server.includes('web!("connect.js")'));
  assert.ok(server.includes("crate::connect_api::routes()"));
  assert.ok(fs.readFileSync(path.join(__dirname, "..", "src", "webdev.rs"), "utf8").includes('"connect.js"'));
  assert.match(fs.readFileSync(path.join(__dirname, "..", "src", "lan.rs"), "utf8"), /\("\/api\/connect", OWNER\)/);
});
test("the texts the script uses exist", () => {
  const used = new Set([...SRC.matchAll(/\b(cc_[a-z_]+)\b/g)].map((m) => m[1]));
  for (const k of used) assert.ok(KEYS[k], "missing English text " + k);
});
