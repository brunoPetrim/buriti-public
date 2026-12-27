// Test of the card "Tools from MCP servers" (web/mcp.js, a64) against the contract of /api/mcp (src/mcp/api.rs), with a small fake DOM and a fake
// server: no browser and no MCP server. The scenarios are plain functions, so each also runs against a MUTATED copy of the source with a defect planted on
// purpose: every planted defect must make its scenario fail. Texts: the table of the app, or NEW-I18N-KEYS.json before the lead merges it.
// Run: node --test tools/mcp.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const read = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = read("web", "mcp.js");
const INDEX = read("web", "index.html");
let extra = {};
try { extra = JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8")); } catch { /* merged already */ }
const KEYS = Object.assign({}, extra, require("./lib-i18n-en").english());
const settle = async (n = 12) => { for (let i = 0; i < n; i++) await new Promise((r) => setImmediate(r)); };

// ------------------------------------------------------------------------------------------ a tiny DOM
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag, doc) { this.nodeType = 1; this.tag = tag; this.doc = doc; this.attrs = {}; this.kids = []; this.parent = null; this.className = ""; this.value = ""; this.checked = false; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  get id() { return this.attrs.id || ""; }
  get children() { return this.kids.filter((k) => k.nodeType === 1); }
  get hidden() { return "hidden" in this.attrs; }
  set hidden(v) { if (v) this.attrs.hidden = ""; else delete this.attrs.hidden; }
  get disabled() { return "disabled" in this.attrs; }
  set disabled(v) { if (v) this.attrs.disabled = ""; else delete this.attrs.disabled; }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in mcp.js"); }
  append(...ns) { for (const n of ns) { if (n.parent) n.parent.kids.splice(n.parent.kids.indexOf(n), 1); n.parent = this; this.kids.push(n); } }
  replaceChildren(...ns) { for (const c of this.kids) c.parent = null; this.kids = []; this.append(...ns); }
  remove() { if (this.parent) { this.parent.kids.splice(this.parent.kids.indexOf(this), 1); this.parent = null; } }
  get textContent() { return this.kids.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.kids) c.parent = null; this.kids = s === "" ? [] : [new Text(s)]; }
  focus() { this.doc.active = this; }
  showModal() { this.attrs.open = ""; }
  close() { if ("open" in this.attrs) { delete this.attrs.open; if (this.onclose) this.onclose(); } }
  click() { if (!this.disabled && this.onclick) return this.onclick({}); }
  walk(f) { f(this); for (const c of this.children) c.walk(f); }
  all(p) { const r = []; this.walk((n) => { if (p(n)) r.push(n); }); return r; }
}
const fromIndex = (re, what) => { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; };
const PAGE = [
  fromIndex(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  fromIndex(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  fromIndex(/^const post = [^\n]*/m, "post()"),
].join("\n");

const EVIL = "<img src=x onerror=alert(1)>";
const TOOL = (o) => Object.assign({ name: "read_file", description: "Reads. " + EVIL, schema: { type: "object", required: ["path"], properties: { path: { type: "string", description: "The file" }, max: { type: "integer" }, all: { type: "boolean" } } }, fingerprint: "f1", permission: "off", changed: false }, o || {});
const PROG = (o) => Object.assign({ id: "files", name: "Files", kind: "stdio", program: "/usr/bin/node", args: ["/srv/npx-cli.js", "a b"], env_names: ["TOKEN"], runner: "npx-cli.js", state: "off" }, o || {});
const CONFIRM = { program: "/usr/bin/node", resolved: "/opt/node/bin/node", args: ["/srv/npx-cli.js", "a b"], arg_files: ["/srv/npx-cli.js"], env_names: ["TOKEN"], sha256: "ab".repeat(32), runner: "npx-cli.js", hash: "h-1" };

function boot(src, o) {
  o = o || {};
  const doc = { active: null };
  doc.createElement = (t) => new El(t, doc);
  doc.createTextNode = (s) => new Text(s);
  doc.body = doc.createElement("body");
  doc.getElementById = (id) => doc.body.all((n) => n.id === id)[0] || null;
  Object.defineProperty(doc, "activeElement", { get: () => doc.active });
  const card = doc.createElement("div"); card.setAttribute("id", "mcp-card"); doc.body.append(card);
  const S = { view: { enabled: true, servers: [PROG()], error: null }, calls: [], confirm: { confirm: CONFIRM, agreed: false }, fail: {}, answer: { text: EVIL, is_error: false, truncated: true } };
  Object.assign(S, o.server || {});
  const said = [], missing = new Set();
  const resp = (status, b) => ({ ok: status < 400, status, json: async () => JSON.parse(JSON.stringify(b)), text: async () => (typeof b === "string" ? b : JSON.stringify(b)) });
  const ctx = {
    document: doc, location: { hostname: o.host || "127.0.0.1" }, window: {}, LANG: "en", TOKEN: "x", console, AbortController, JSON, setTimeout,
    fetch: async (url, init) => {
      const p = String(url).replace(/^\/api\/mcp/, ""), body = init && init.body ? JSON.parse(init.body) : null;
      S.calls.push({ m: (init && init.method) || "GET", p, body });
      if (S.fail[p]) return resp(409, S.fail[p]);
      if (p.endsWith("/confirm")) return resp(200, S.confirm);
      if (p.endsWith("/call")) return resp(200, S.answer);
      if (p.endsWith("/start")) S.view.servers[0] = PROG({ state: "on", version: "2026-07-28", about: "x 1", tools: [TOOL()], skipped: [{ name: "bad", why: "schema_big" }], tail: "hello " + EVIL });
      if (p.endsWith("/permission")) S.view.servers[0].tools[0].permission = body.permission;
      if (p === "/servers") return resp(200, { id: "new" });
      return resp(200, S.view);
    },
    announce: (m) => said.push(m),
    tm: (m) => { try { const j = JSON.parse(m); return j.en || m; } catch { return m; } },
    t: (k) => { if (!(k in KEYS)) { missing.add(k); return k; } return KEYS[k]; },
  };
  vm.createContext(ctx);
  vm.runInContext(PAGE + "\n" + src, ctx);
  const $ = (id) => doc.getElementById(id);
  return { $, S, said, missing, card, doc, ctx, pure: ctx.window.mcpPure, posts: (p) => S.calls.filter((c) => c.m === "POST" && c.p === p) };
}

// ------------------------------------------------------------------------------------------ the scenarios (each gets a source)
const CASES = {
  async "a start needs the confirmation that shows everything"(src) {
    const b = boot(src); await settle();
    b.$("mcp-s-files-start").click(); await settle();
    assert.equal(b.posts("/servers/files/start").length, 0, "it started before the person agreed");
    const text = b.$("mcp-confirm").textContent;
    for (const x of [CONFIRM.program, CONFIRM.resolved, "a b", CONFIRM.sha256, "TOKEN", "all the rights of your user", "npx-cli.js, which can download", "does not check what is inside"]) assert.ok(text.includes(x), "the dialog does not show: " + x);
    assert.equal(b.$("mcp-c-args").children.length, 2, "one line for each argument");
    b.$("mcp-c-no").click(); await settle();
    assert.equal(b.posts("/servers/files/start").length, 0, "Cancel started it");
    b.$("mcp-s-files-start").click(); await settle();
    b.$("mcp-c-yes").click(); await settle();
    assert.deepEqual(b.posts("/servers/files/start").map((c) => c.body), [{ consent: "h-1" }]);
    assert.ok(b.said.some((m) => m.includes("Files is connected")));
  },
  async "a program that was agreed to starts without a dialog"(src) {
    const b = boot(src, { server: { confirm: { confirm: CONFIRM, agreed: true } } }); await settle();
    b.$("mcp-s-files-start").click(); await settle();
    assert.equal(b.$("mcp-confirm"), null);
    assert.deepEqual(b.posts("/servers/files/start").map((c) => c.body), [{}]);
  },
  async "nothing can start while the switch is off"(src) {
    const b = boot(src, { server: { view: { enabled: false, servers: [PROG()], error: null } } }); await settle();
    assert.ok(b.$("mcp-s-files-start").disabled);
    assert.equal(b.$("mcp-on").checked, false);
    assert.ok(b.$("mcp-s-files-need"));
  },
  async "a permission is for the tool that was shown"(src) {
    const b = boot(src); await settle();
    b.$("mcp-s-files-start").click(); await settle(); b.$("mcp-c-yes").click(); await settle();
    const sel = b.$("mcp-s-files-t0");
    assert.equal(sel.value, "off");
    assert.ok(b.$("mcp-s-files-t0-try").disabled, "a tool that is off cannot be tried");
    sel.value = "ask"; sel.onchange(); await settle();
    assert.deepEqual(b.posts("/servers/files/permission")[0].body, { tool: "read_file", permission: "ask", fingerprint: "f1" });
    assert.ok(!b.$("mcp-s-files-t0-try").disabled);
    assert.ok(b.card.textContent.includes(EVIL), "the text of the server is shown as text");
    assert.ok(b.card.textContent.includes("description of the parameters is too long"), "the reason of a tool left out");
  },
  async "a tool that changed says why it asks again"(src) {
    const on = PROG({ state: "on", tools: [TOOL({ permission: "ask", changed: true })], skipped: [], tail: "" });
    const b = boot(src, { server: { view: { enabled: true, servers: [on], error: null } } }); await settle();
    assert.ok(b.$("mcp-s-files-t0-c").textContent.includes("changed"));
    assert.ok(b.$("mcp-s-files-t0").getAttribute("aria-describedby").includes("mcp-s-files-t0-c"));
  },
  async "a tool can be tried with a form"(src) {
    const on = PROG({ state: "on", tools: [TOOL({ permission: "ask" })], skipped: [], tail: "" });
    const b = boot(src, { server: { view: { enabled: true, servers: [on], error: null } } }); await settle();
    b.$("mcp-s-files-t0-try").click(); await settle();
    b.$("mcp-try-go").click(); await settle();
    assert.equal(b.posts("/servers/files/call").length, 0, "a required field was empty");
    b.$("mcp-try-0").value = "/a"; b.$("mcp-try-1").value = "3";
    b.$("mcp-try-go").click(); await settle();
    assert.deepEqual(b.posts("/servers/files/call")[0].body, { tool: "read_file", args: { path: "/a", max: 3 }, fingerprint: "f1" });
    assert.equal(b.$("mcp-try-out").textContent, EVIL);
    assert.ok(b.$("mcp-try-note").textContent.includes("was cut"));
  },
  async "the tokens do not stay on the page"(src) {
    const b = boot(src); await settle();
    b.$("mcp-add").click();
    b.$("mcp-name").value = "N"; b.$("mcp-program").value = " /usr/bin/node "; b.$("mcp-args").value = "one two\n--x=\"y\"\n"; b.$("mcp-env").value = "TOKEN=a=b";
    b.$("mcp-save").click(); await settle();
    assert.deepEqual(b.posts("/servers")[0].body, { name: "N", kind: "stdio", program: "/usr/bin/node", args: ["one two", "--x=\"y\""], env: { TOKEN: "a=b" } });
    assert.equal(b.$("mcp-env").value, "");
    assert.equal(b.posts("/servers/new/start").length, 0, "adding started it");
    assert.equal(b.S.calls.some((c) => /start$/.test(c.p)), false);
  },
  async "an error is shown on the card of its server"(src) {
    const b = boot(src, { server: { fail: { "/servers/files/confirm": { code: "err_mcp_missing", args: ["x"], en: "The program was not found: x" } } } }); await settle();
    b.$("mcp-s-files-start").click(); await settle();
    assert.ok(b.$("mcp-list").textContent.includes("The program was not found: x"));
    assert.ok(b.said.includes("The program was not found: x"));
  },
  async "the card is hidden on a device of the network"(src) {
    const b = boot(src, { host: "192.168.0.7" }); await settle();
    assert.ok(b.card.hidden);
    assert.equal(b.S.calls.length, 0);
  },
  async "nothing is drawn again without a change"(src) {
    const b = boot(src); await settle();
    const before = b.$("mcp-s-files-start");
    before.focus();
    await b.ctx.window.mcpRefresh(); await settle();
    assert.equal(b.$("mcp-s-files-start"), before);
    b.S.view.servers[0].name = "Other";
    await b.ctx.window.mcpRefresh(); await settle();
    assert.equal(b.doc.active, b.$("mcp-s-files-start"), "the focus was lost");
  },
};
for (const [name, f] of Object.entries(CASES)) test(name, () => f(SRC));

// ------------------------------------------------------------------------------------------ planted defects
const MUTANTS = [
  ["a start needs the confirmation that shows everything", "if (!c.confirm || c.agreed)", "if (true)"],
  ["a start needs the confirmation that shows everything", "no.onclick = () => d.close(); // nothing starts", "no.onclick = () => { act(s, \"start\"); };"],
  ["a start needs the confirmation that shows everything", "{ consent: c.hash }", "{}"],
  ["a start needs the confirmation that shows everything", "if (c.runner) w.push", "if (false) w.push"],
  ["a start needs the confirmation that shows everything", "const w = [[\"mcp_c_warn\", {}]];", "const w = [];"],
  ["a program that was agreed to starts without a dialog", "if (!c.confirm || c.agreed)", "if (!c.confirm)"],
  ["nothing can start while the switch is off", "D.enabled ? {} : { disabled", "true ? {} : { disabled"],
  ["a permission is for the tool that was shown", "permission, fingerprint: x.fingerprint }", "permission }"],
  ["a permission is for the tool that was shown", "x.permission === \"off\" ? { disabled: \"\" } : {}", "{}"],
  ["a tool that changed says why it asks again", "x.changed ? h(\"p\"", "false ? h(\"p\""],
  ["a tool can be tried with a form", "if (f.required) return { error: [\"mcp_try_missing\", { name: f.name }] }; continue; }\n      if (f.type", "continue; }\n      if (f.type"],
  ["the tokens do not stay on the page", "R.f[k].value = \"\";", ";"],
  ["the card is hidden on a device of the network", "{ card.hidden = true; return; }", "{ }"],
  ["nothing is drawn again without a change", "if (sig === SIG) return;", ""],
  ["nothing is drawn again without a change", "!el.disabled) el.focus();", "!el.disabled) ;"],
  ["an error is shown on the card of its server", "ERR[s.id] = errText(e); paint(); say(ERR[s.id]); return;", "return;"],
];
for (const [name, a, b] of MUTANTS) {
  test("planted: " + a.slice(0, 50).replace(/\s+/g, " ") + " -> " + name, async () => {
    assert.equal(SRC.split(a).length, 2, "the text to change is not there exactly once: " + a);
    await assert.rejects(async () => CASES[name](SRC.replace(a, () => b)), "the planted defect was not noticed");
  });
}

// ------------------------------------------------------------------------------------------ pure helpers, texts, wiring
test("the lines of the form and the arguments of a call", () => {
  const p = boot(SRC).pure;
  const same = (a, b) => assert.deepEqual(JSON.parse(JSON.stringify(a)), b);
  same(p.parsePairs("A=1\n\nB=x=y", "="), { map: { A: "1", B: "x=y" } });
  same(p.parsePairs("A=1\nA=2", "="), { bad: 2 });
  same(p.parsePairs("nothing", ":"), { bad: 1 });
  same(p.parsePairs("__proto__=1", "=").bad === undefined, true);
  same(p.addBody({ kind: "http", name: "n", url: " https://a/ ", headers: "Authorization: Bearer x:y" }).body, { name: "n", kind: "http", url: "https://a/", headers: { Authorization: "Bearer x:y" } });
  assert.equal(p.fieldsOf({ properties: { a: { type: "object" } } }), null, "a nested value is written as JSON");
  same(p.fieldsOf({}), []);
  const f = p.fieldsOf({ properties: { n: { type: "integer" }, e: { enum: ["a", "b"] }, b: { type: "boolean" } } });
  same(p.argsOf(f, { n: "2", e: "a", b: "false" }), { args: { n: 2, e: "a", b: false } });
  same(p.argsOf(f, { n: "2.5" }).error[0], "mcp_try_number");
  same(p.argsOf(f, {}), { args: {} });
  same(p.argsOfJson("[1]").error[0], "mcp_try_json_bad");
  same(p.argsOfJson("{\"a\":1}"), { args: { a: 1 } });
});

test("every text exists in English, also every error of the server", () => {
  const p = boot(SRC).pure;
  const want = new Set([...SRC.matchAll(/"(mcp_[a-z0-9_]+)"/g)].map((m) => m[1]).filter((k) => !k.endsWith("_")));
  for (const w of p.WHY) want.add("mcp_why_" + w);
  for (const w of p.PERMS) want.add("mcp_perm_" + w);
  for (const f of fs.readdirSync(path.join(ROOT, "src", "mcp"))) for (const m of read("src", "mcp", f).matchAll(/"(err_mcp_[a-z_]+)"/g)) want.add(m[1]);
  assert.ok(want.size > 100);
  assert.deepEqual([...want].filter((k) => !(k in KEYS)), []);
  // the reasons the program gives for a tool that is left out
  const rust = new Set([...(read("src", "mcp", "clean.rs") + read("src", "mcp", "client.rs")).matchAll(/(?:Err\(|ok_or\(|skip\()"([a-z_]+)"\)/g)].map((m) => m[1]));
  assert.deepEqual([...rust].filter((k) => !p.WHY.includes(k)), []);
});

test("the page and the program know the file", () => {
  assert.ok(INDEX.includes('<script src="/mcp.js"></script>') && INDEX.includes('id="mcp-card"') && INDEX.includes("mcpRelang()") && INDEX.includes("mcpRefresh()"));
  assert.ok(read("src", "server.rs").includes('.route("/mcp.js"') && read("src", "server.rs").includes("crate::mcp::api::routes()"));
  assert.ok(read("src", "webdev.rs").includes('"mcp.js"'));
  assert.ok(read("src", "lan.rs").includes('("/api/mcp", OWNER)'));
  assert.ok(!/innerHTML|insertAdjacentHTML|<section/.test(SRC));
});

test("no text is missing on the screens that were shown", async () => {
  const on = PROG({ state: "on", tools: [TOOL({ permission: "ask", changed: true })], skipped: [{ name: "x", why: "twice" }], tail: "x" });
  const b = boot(SRC, { server: { view: { enabled: true, servers: [on], error: null } } }); await settle();
  b.$("mcp-s-files-remove").click(); b.$("mcp-s-files-t0-try").click(); await settle();
  assert.deepEqual([...b.missing], []);
});
