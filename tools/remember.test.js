// Test of web/remember.js (ROADMAP 40, A64-MEMORY): the pure part, the wiring in web/index.html, and the behaviour of the screen against a small
// fake page (no browser, no server, no model: layout, focus and a screen reader are NOT covered). The checks also run against MUTATED copies of
// the source (a planted bug each); every mutant must make a check fail.
// Run: node --test tools/remember.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const read = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = read("web", "remember.js");
const INDEX = read("web", "index.html");
const A = "a".repeat(16), B = "b".repeat(16), C = "c".repeat(16);
const same = (x, y) => JSON.stringify(x) === JSON.stringify(y);

function pure(src) {
  const m = { exports: {} };
  vm.runInNewContext(src, { module: m, console }, { filename: "remember.js" });
  return m.exports;
}

function pureChecks(P) {
  const out = [];
  const ok = (name, cond) => { if (!cond) out.push(name); };
  ok("counts characters, not units", P.check("  \u{1F600} a  ", 3).n === 3 && P.check("\u{1F600} a", 3).state === "ok");
  ok("empty and long", P.check(" \n ", 5).state === "empty" && P.check("abcdef", 5).state === "long" && P.check("abcde", 5).state === "ok");
  ok("only ids of the server", same(P.idList(A + ",x," + B), [A, B]) && same(P.idList(null), []));
  const facts = [{ id: A, text: "I live in São Paulo", updated: 1, created: 0, on: true }, { id: B, text: "I like tea", updated: 2, created: 0, on: false }];
  ok("newest first", same(P.find(facts, "").map((f) => f.id), [B, A]));
  ok("search without accents, every word", same(P.find(facts, "sao LIVE").map((f) => f.id), [A]) && P.find(facts, "live tea").length === 0);
  const hist = [{ role: "user", content: "q", _remember: [A] }, { role: "assistant", content: "x" }, { role: "user", content: "r" }];
  const rec = P.recordOf(hist, true);
  ok("the record has ids by position", same(rec, { off: true, used: { 0: [A] } }));
  const back = [{ role: "user", content: "q" }, { role: "assistant", content: "x" }, { role: "user", content: "r", _remember: [C] }];
  P.restoreInto(back, rec);
  ok("the record goes back, old ids leave", same(back[0]._remember, [A]) && !("_remember" in back[2]));
  const body = { messages: [1] };
  ok("off = the request as it was", P.markBody(body, "q", false) === body && same(body, { messages: [1] }) && same(P.markMessage({ a: 1 }, hist[0], false), { a: 1 }));
  ok("on = the question and the ids", same(P.markBody(body, "q", true), { messages: [1], remember: { question: "q" } }) && same(P.markMessage({ a: 1 }, hist[0], true), { a: 1, remember: [A] }));
  ok("a message without ids is not marked", same(P.markMessage({ a: 1 }, hist[2], true), { a: 1 }));
  ok("used by an answer", same(P.usedBy({ role: "user", _remSeen: [A, B], _remember: [B] }), [A, B]) && same(P.usedBy(hist[0]), [A]) && same(P.usedBy(hist[1]), []));
  const ex = JSON.parse(P.exportText(facts, new Date(0)));
  ok("export has every fact, no ids", ex.facts.length === 2 && ex.facts[1].in_use === false && !JSON.stringify(ex).includes(A));
  ok("only the ticked ones", same(P.ticked([{ text: "a", checked: false }, { text: "b", checked: true }]), ["b"]));
  return out;
}

// ---------------------------------------------------------------- a fake page

class El {
  constructor(tag) { this.tag = tag; this.kids = []; this.attrs = {}; this.className = ""; this.parent = null; this.on = {}; this.value = ""; this.checked = false; this.disabled = false; this.hidden = false; this.open = false; }
  get nodeType() { return 1; }
  get id() { return this.attrs.id || ""; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  append(...ks) { for (const k of ks) { const n = typeof k === "string" ? { text: k, nodeType: 3 } : k; n.parent = this; this.kids.push(n); } }
  prepend(k) { k.parent = this; this.kids.unshift(k); }
  before(k) { const i = this.parent.kids.indexOf(this); k.parent = this.parent; this.parent.kids.splice(i, 0, k); }
  remove() { if (this.parent) this.parent.kids = this.parent.kids.filter((x) => x !== this); this.parent = null; }
  replaceChildren(...ks) { this.kids = []; this.append(...ks); }
  get textContent() { return this.kids.map((k) => (k.nodeType === 3 ? k.text : k.textContent)).join(""); }
  set textContent(v) { this.kids = []; this.append(String(v)); }
  addEventListener(n, f, o) { (this.on[n] = this.on[n] || []).push({ f, once: !!(o && o.once) }); }
  fire(n) { const l = this.on[n] || []; this.on[n] = l.filter((x) => !x.once); l.forEach((x) => x.f({ preventDefault() {} })); }
  showModal() { this.open = true; }
  close() { this.open = false; this.fire("close"); }
  focus() {}
  click() { if (this.onclick) return this.onclick({ preventDefault() {} }); }
  all() { return this.kids.filter((k) => k.nodeType === 1).flatMap((k) => [k, ...k.all()]); }
  has(s) { return s[0] === "." ? this.className.split(" ").includes(s.slice(1)) : s[0] === "#" ? this.id === s.slice(1) : this.tag === s; }
  querySelectorAll(sel) {
    return sel.split(",").flatMap((one) => { const s = one.trim(), direct = s.startsWith(":scope > "), w = s.replace(":scope > ", ""); return (direct ? this.kids.filter((k) => k.nodeType === 1) : this.all()).filter((e) => e.has(w)); });
  }
  querySelector(s) { return this.querySelectorAll(s)[0] || null; }
}

const tick = () => new Promise((r) => setTimeout(r, 0));
const settle = async () => { for (let i = 0; i < 8; i++) await tick(); };

async function page(src, { state, history = [], cur = null, chats = [], suggest = [], refuse = null } = {}) {
  const calls = [], root = new El("body"), said = [];
  const mk = (id) => { const e = new El("div"); e.setAttribute("id", id); root.append(e); return e; };
  mk("rem-cfg"); mk("mem-box");
  const log = mk("log");
  const h = (tag, props = {}, ...kids) => {
    const e = new El(tag);
    for (const [k, v] of Object.entries(props)) { if (k === "class") e.className = v; else if (k.startsWith("on")) e[k] = v; else e.setAttribute(k, v); }
    for (const k of kids.flat()) { if (k == null || k === false) continue; e.append(k); }
    return e;
  };
  const api = async (p, o = {}) => {
    const method = o.method || "GET", body = o.body ? JSON.parse(o.body) : null;
    calls.push({ method, p, body });
    if (p === "/remember" && method === "GET") { if (!state) throw new Error("403"); return { json: async () => JSON.parse(JSON.stringify(state)) }; }
    if (refuse && p === "/remember/facts") throw new Error(refuse);
    if (p === "/remember/suggest") return { json: async () => ({ facts: suggest }) };
    if (p === "/remember/enable") state.on = body.on;
    if (p === "/remember" && method === "DELETE") { state.facts = []; state.chats = {}; }
    return { json: async () => ({ ok: true }) };
  };
  const ctx = {
    console, setTimeout, Blob, URL, AbortController, JSON, h, api, history, CUR: cur, BUSY: false, CHATS: chats, LANG: "en", confirm: () => true,
    alert: (m) => said.push(m), announce: (m) => said.push(m), t: (k) => k, tm: (m) => m, quiet: (f) => f(), $: (id) => root.all().find((e) => e.id === id) || null,
    post: (p, b) => api(p, { method: "POST", body: JSON.stringify(b || {}) }),
    document: { createElement: (x) => new El(x), head: new El("head"), body: root },
    saveChat: async () => { if (!ctx.CUR) ctx.CUR = C; },
  };
  ctx.renderLog = () => { log.kids = []; for (const m of ctx.history) { const d = new El("div"); d.className = "msg " + m.role; log.append(d); } };
  ctx.window = ctx;
  ctx.renderLog();
  vm.runInNewContext(src, ctx, { filename: "remember.js" });
  await settle();
  const btn = (key, from = root) => from.all().find((e) => e.tag === "button" && e.textContent === pure(SRC).EN[key]);
  return { ctx, calls, said, root, log, btn, saves: () => calls.filter((c) => c.p === "/remember/facts" && c.method === "POST") };
}

const STATE = (o) => Object.assign({ on: true, facts: [{ id: A, text: "I like tea", created: 5, updated: 5, chat: "", on: true }], chats: {}, limits: { text: 300, facts: 200 }, problem: null }, o);
const TALK = () => [{ role: "user", content: "I am a nurse" }, { role: "assistant", content: "ok" }];
const headers = (o) => ({ get: (k) => (k in o ? o[k] : null) });

async function pageChecks(src) {
  const out = [];
  const ok = (name, cond) => { if (!cond) out.push(name); };
  // a device of the network: nothing at all
  let p = await page(src, { state: null, history: TALK() });
  ok("not the owner: hidden", p.ctx.$("rem-cfg").hidden && !p.ctx.$("rem-bar") && !p.btn("rem_this"));
  ok("not the owner: the request as it was", !("remember" in p.ctx.Remember.body({}, "q")));
  // switched off: the setting is there, the rest is not
  p = await page(src, { state: STATE({ on: false }), history: TALK() });
  ok("off: only the setting", !p.ctx.$("rem-cfg").hidden && !p.ctx.$("rem-on").checked && !p.ctx.$("rem-bar") && !p.btn("rem_this"));
  ok("off: the request as it was", !("remember" in p.ctx.Remember.body({}, "q")) && !("remember" in p.ctx.Remember.mark({}, { _remember: [A] })));
  // on
  p = await page(src, { state: STATE(), history: TALK(), cur: B });
  ok("on: the request asks", p.ctx.Remember.body({}, "q").remember.question === "q");
  p.btn("rem_this").click();
  await settle();
  const ta = p.ctx.$("rem-edit-in");
  ok("remember this: opens the text, saves nothing", ta && ta.value === "I am a nurse" && p.saves().length === 0);
  p.btn("rem_cancel").click();
  await settle();
  ok("cancel saves nothing", p.saves().length === 0 && !p.ctx.$("rem-edit").open);
  p.btn("rem_this").click();
  p.ctx.$("rem-edit-in").value = "I work as a nurse";
  p.ctx.$("rem-edit").querySelector("form").onsubmit({ preventDefault() {} });
  await settle();
  ok("save sends the EDITED text and the conversation", p.saves().length === 1 && same(p.saves()[0].body, { text: "I work as a nurse", chat: B }));
  // the server refuses: the window stays with the text
  p = await page(src, { state: STATE(), history: TALK(), cur: B, refuse: "looks like a card" });
  p.btn("rem_this").click();
  p.ctx.$("rem-edit").querySelector("form").onsubmit({ preventDefault() {} });
  await settle();
  ok("a refusal keeps the window", p.ctx.$("rem-edit").open && p.ctx.$("rem-edit").textContent.includes("looks like a card"));
  // suggestions: boxes that start empty
  p = await page(src, { state: STATE(), history: TALK(), cur: B, suggest: ["Is a nurse", "Likes night shifts"] });
  p.ctx.$("rem-suggest").click();
  await settle();
  const d = p.ctx.$("rem-sug"), boxes = d.querySelectorAll("input");
  ok("suggestions are not ticked", boxes.length === 2 && boxes.every((b) => !b.checked) && p.saves().length === 0);
  d.querySelector("form").onsubmit({ preventDefault() {} });
  await settle();
  ok("save without a tick saves nothing", p.saves().length === 0 && d.open);
  if (out.length) return out; // the window is gone: the next steps have nothing to press
  boxes[1].checked = true;
  d.querySelector("form").onsubmit({ preventDefault() {} });
  await settle();
  ok("only the ticked one is saved", p.saves().length === 1 && p.saves()[0].body.text === "Likes night shifts" && !d.open);
  // the ids of the answer: shown, sent again, kept with the conversation
  p = await page(src, { state: STATE(), history: TALK() });
  const asked = p.ctx.history[0];
  p.ctx.Remember.took(headers({ "x-buriti-remembered": A + "," + B, "x-buriti-remembered-new": A }), asked);
  await p.ctx.saveChat();
  await settle();
  const put = p.calls.filter((c) => c.method === "PUT");
  ok("the ids are kept with the conversation", put.length === 1 && put[0].p === "/remember/chats/" + C && same(put[0].body, { off: false, used: { 0: [A] } }));
  const used = p.log.querySelector(".rem-used");
  ok("the facts are shown under the answer", used && used.textContent.includes("I like tea") && used.textContent.includes("A fact that was deleted") && used.parent.className.includes("assistant"));
  ok("the ids go again with the old message", same(p.ctx.Remember.mark({}, asked), { remember: [A] }));
  await p.ctx.saveChat();
  await settle();
  ok("nothing changed = nothing sent", p.calls.filter((c) => c.method === "PUT").length === 1);
  // a new conversation that is not saved yet: its switch survives a new reading of the list
  p = await page(src, { state: STATE(), history: TALK() });
  p.ctx.$("rem-here").checked = false;
  await p.ctx.$("rem-here").onchange();
  p.ctx.$("rem-all").click();
  await settle();
  ok("the switch of a new conversation stays", !("remember" in p.ctx.Remember.body({}, "q")) && !p.ctx.$("rem-here").checked);
  // another conversation has its own switch and ids
  p = await page(src, { state: STATE({ chats: { [B]: { off: true, used: { 0: [A] } } } }), history: TALK(), cur: B });
  ok("the record comes back", !p.ctx.$("rem-here").checked && same(p.ctx.history[0]._remember, [A]) && !("remember" in p.ctx.Remember.body({}, "q")));
  p.ctx.CUR = null; p.ctx.history.length = 0; p.ctx.renderLog();
  ok("a new conversation starts on", p.ctx.$("rem-here").checked);
  // the file could not be read
  p = await page(src, { state: STATE(), history: TALK(), cur: B });
  p.ctx.Remember.took(headers({ "x-buriti-remember-failed": "1" }), p.ctx.history[0]);
  p.ctx.renderLog();
  ok("a failure is said", p.log.textContent.includes("could not be read") && p.said.some((x) => x.includes("could not be read")));
  p = await page(src, { state: STATE({ facts: [], problem: "damaged file" }) });
  p.ctx.$("rem-open").click();
  await settle();
  ok("a damaged file is shown, and nothing can be added to it", p.ctx.$("rem-list").textContent.includes("damaged file") && !p.btn("rem_add") && !!p.btn("rem_delete_all"));
  return out;
}

test("the pure part", () => assert.deepStrictEqual(pureChecks(pure(SRC)), []));
test("the screen, in a fake page", async () => assert.deepStrictEqual(await pageChecks(SRC), []));

test("every planted bug in the source is caught", async () => {
  const mutants = [
    ["the length counts UTF-16 units", "Array.from(clean).length", "clean.length"],
    ["any id is taken from a header", ".filter((x) => /^[0-9a-f]{16}$/.test(x))", ""],
    ["one word of the search is enough", "want.every(", "want.some("],
    ["the oldest first", "b.updated - a.updated", "a.updated - b.updated"],
    ["old ids stay", "delete m._remember;", ""],
    ["an unticked box counts", "rows.filter((r) => r.checked)", "rows"],
    ["the request changes when off", "(on ? Object.assign", "(true ? Object.assign"],
    ["old messages are marked when off", "if (on && m._remember", "if (m._remember"],
    ["the switch of the conversation is ignored", "ready() && !OFF", "ready()"],
    ["the original text is saved, not the edited one", '{ text: ta.value, chat }', "{ text, chat }"],
    ["the suggestions start ticked", 'rows = facts.map((text) => ({ text, box: h("input", { type: "checkbox" }) }));', 'rows = facts.map((text) => ({ text, box: h("input", { type: "checkbox" }) })); rows.forEach((r) => (r.box.checked = true));'],
    ["the record is sent each time", "if (JSON.stringify(now) ===", "if (false && JSON.stringify(now) ==="],
    ["a reload loses the switch of a new conversation", "if (first) SHOWN = null;", "SHOWN = null;"],
    ["a damaged file accepts new facts", "R.on && !R.problem ?", "R.on ?"],
  ];
  for (const [name, a, b] of mutants) {
    assert.strictEqual(SRC.split(a).length, 2, "the mutant '" + name + "': its text must be there once");
    const src = SRC.replace(a, () => b);
    let bad = pureChecks(pure(src));
    if (!bad.length) bad = await pageChecks(src);
    assert.ok(bad.length > 0, "the planted bug '" + name + "' was not caught");
  }
});

test("the page loads the script and calls it in the send code", () => {
  const at = INDEX.indexOf('<script src="/remember.js"></script>');
  assert.ok(at > INDEX.indexOf('<script src="/organize.js"></script>'), "after organize.js");
  assert.ok(INDEX.includes('<div id="rem-cfg" hidden></div>'), "the block of the settings, hidden until the server says owner");
  assert.ok(INDEX.includes("if (window.Remember) window.Remember.mark(o, m); return o;"), "the ids of the old messages");
  assert.ok(INDEX.includes("window.Remember ? window.Remember.body : (b) => b"), "the question");
  assert.ok(INDEX.includes("if (window.Remember) window.Remember.took(r.headers, entry);"), "what was used");
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write|<section|localStorage/.test(SRC.replace(/^\s*\/\/.*$/gm, "")), "no HTML strings, no <section>, nothing kept by the browser");
});

test("every text used exists, no text calls these facts a memory, and the limits come from the server", () => {
  const EN = pure(SRC).EN;
  const code = SRC.slice(SRC.indexOf("// ---------------------------------------------------------------- pure part"));
  const used = new Set([...code.matchAll(/"(rem_[a-z_]+)"/g)].map((m) => m[1]));
  for (const k of used) assert.ok(k in EN, k + " has no English text");
  for (const k of Object.keys(EN)) { assert.ok(used.has(k), k + " is never used"); assert.ok(!/\bmemor(y|ies)\b/i.test(EN[k]), k); }
});
