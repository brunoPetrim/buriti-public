// Test of the raw/formatted choice of a chat message (n1, 2026-12-09): it must survive renderLog(), which applyLang() calls on a change of
// the interface language (and a chat switch). web/index.html is one big inline script, so the test cuts out the block between the
// markers `// ---- chat message modes` and `// ---- end of chat message modes` plus the one-line renderLog(), and runs them against a tiny
// fake page (fake elements, a fake renderer). Run: node --test tools/chat-mode.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const SRC = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");

function cut(src) {
  const a = src.indexOf("// ---- chat message modes"), e = "// ---- end of chat message modes", b = src.indexOf(e);
  assert.ok(a >= 0 && b > a, "the chat-mode markers are missing from web/index.html");
  const m = /^function renderLog\(\)[^\r\n]*/m.exec(src);
  assert.ok(m, "renderLog() is missing");
  return src.slice(a, b + e.length) + "\n" + m[0] + "\n";
}

// a fake page: elements are objects; h() builds them; the renderer records what it drew
function makePage(src = SRC) {
  const log = { kids: [], set innerHTML(v) { this.kids = []; }, append(d) { this.kids.push(d); } };
  const el = (tag, props = {}, ...kids) => ({
    tag, props, kids: kids.flat(), classList: { add() {}, remove() {} }, textContent: kids[0] || "", after(x) { this.next = x; }, append() {}, onclick: null,
  });
  const box = {
    history: [],
    $: (id) => (id === "log" ? log : { scrollTop: 0, scrollHeight: 0 }),
    h: el,
    t: (k) => k, announce() {}, quiet: (f) => f(), msgAtts: () => null, copyMd() {},
    window: { BuritiMd: { renderRich(b, text) { b.drawn = "fmt:" + text; b._md = true; } } },
  };
  vm.createContext(box);
  vm.runInContext("let FOLLOW = true; function scrollChatToEnd() {}\n" + cut(src) + "\nthis.addMsg = addMsg; this.addTools = addTools; this.renderLog = renderLog; this.showRich = showRich;", box);
  box.log = log;
  return box;
}
// what the person sees for a message: formatted or raw text
const shown = (d) => (d.body.drawn && d.mode !== "raw" ? "fmt" : "raw");

function answer(p, text) {
  const entry = { role: "assistant", content: text };
  p.history.push(entry);
  const d = p.addMsg("assistant", text, "", entry);
  return { entry, d };
}
const toggle = (d) => d.tools.kids[0].onclick();

test("a message switched to raw stays raw after renderLog (a language change)", () => {
  const p = makePage();
  const a = answer(p, "**one**"), b = answer(p, "**two**");
  assert.strictEqual(a.d.mode, "fmt");
  toggle(a.d);
  assert.strictEqual(a.d.mode, "raw");
  p.renderLog(); // what applyLang() does
  const [da, db] = p.log.kids;
  assert.strictEqual(da.mode, "raw", "the raw choice was lost");
  assert.strictEqual(shown(da), "raw");
  assert.strictEqual(da.body.textContent, "**one**");
  assert.strictEqual(db.mode, "fmt", "the other message must stay formatted");
  assert.strictEqual(shown(db), "fmt");
  assert.strictEqual(da.tools.kids[0].textContent, "md_fmt", "the button offers the way back");
});

test("switching back to formatted is remembered too, and a streamed reply (entry set after the answer) works", () => {
  const p = makePage();
  const d = p.addMsg("assistant", "."); // the streaming path: no entry yet
  const reply = { role: "assistant", content: "hi" };
  p.history.push(reply); d.entry = reply;
  p.showRich(d, "hi"); p.addTools(d);
  toggle(d); p.renderLog();
  assert.strictEqual(p.log.kids[0].mode, "raw");
  toggle(p.log.kids[0]); p.renderLog();
  assert.strictEqual(p.log.kids[0].mode, "fmt");
  assert.strictEqual(shown(p.log.kids[0]), "fmt");
});

test("the history entries are not changed (nothing extra would be sent or saved)", () => {
  const p = makePage();
  const a = answer(p, "x");
  toggle(a.d);
  assert.deepStrictEqual(Object.keys(a.entry), ["role", "content"]);
});

test("the test has teeth: without the memory the raw choice is lost", () => {
  const broken = SRC.replace('d.mode = (m && MSGMODE.get(m)) || "fmt";', 'd.mode = "fmt";');
  assert.notStrictEqual(broken, SRC, "the planted bug did not apply");
  const p = makePage(broken);
  const a = answer(p, "**one**");
  toggle(a.d);
  p.renderLog();
  assert.strictEqual(p.log.kids[0].mode, "fmt", "the planted bug must lose the choice");
});
