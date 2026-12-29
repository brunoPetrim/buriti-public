// Test of web/api-files.js (the list "Stored files" of Settings, a70): the pure helpers, the behaviour on a small stand-in for the page, and the wiring.
// Planted bugs in copies of the source must make the checks fail. No browser. Run: node --test tools/api-files.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const LF = String.fromCharCode(13, 10), NL = String.fromCharCode(10);
const rd = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").split(LF).join(NL);
const SRC = rd("web", "api-files.js");
const tick = () => new Promise((r) => setTimeout(r, 0));

// a page with just what the script uses
class El {
  constructor(tag) { this.tag = tag; this.kids = []; this.attrs = {}; this.hidden = false; this._t = ""; this.up = null; this.writes = 0; }
  get textContent() { return this.kids.length ? this.kids.map((k) => k.textContent).join("|") : this._t; }
  set textContent(v) { this.writes++; this.kids = []; this._t = String(v); }
  setAttribute(k, v) { this.attrs[k] = String(v); if (k === "hidden") this.hidden = true; }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  add(k, top) { if (k.up) k.remove(); k.up = this; if (top) this.kids.unshift(k); else this.kids.push(k); }
  prepend(k) { this.add(k, true); }
  replaceChildren(...ks) { this.kids = []; ks.forEach((k) => this.add(k)); }
  remove() { if (this.up) this.up.kids = this.up.kids.filter((k) => k !== this); this.up = null; }
  focus() { El.focused = this; }
  find(f) { return f(this) ? this : this.kids.reduce((a, k) => a || k.find(f), null); }
}
function h(tag, props, ...kids) {
  const e = new El(tag);
  for (const [k, v] of Object.entries(props || {})) e.setAttribute(k, v);
  if (kids.length === 1 && typeof kids[0] === "string") e.textContent = kids[0]; else kids.forEach((k) => e.add(k));
  return e;
}

const file = (n) => ({ id: "file-" + n, name: n + ".txt", bytes: 10, sent: 1000 + n.charCodeAt(0), ends: 90000 });

function page(src, names, o = {}) {
  const S = { files: names.map(file), extra: 0, calls: [], said: [], asked: [], yes: true, fail: null };
  const box = new El("div");
  const state = () => ({ files: JSON.parse(JSON.stringify(S.files)), count: S.files.length + S.extra, bytes: 10 * S.files.length, max_count: 200, max_bytes: 500 });
  const win = {};
  const ctx = {
    window: win, document: { getElementById: (i) => (i === "apif" ? box : null) }, location: { hostname: o.host || "127.0.0.1" }, LANG: "en", console, h,
    t: (k) => k + " {name} {n} {max_n}", fmt: (s, v) => s.replace(/\{(\w+)\}/g, (_, k) => (k in v ? v[k] : "")), tm: (s) => "tm:" + s, fmtSize: (b) => b + " B",
    announce: (s) => S.said.push(s), confirm: (s) => { S.asked.push(s); return S.yes; },
    api: async (p, q = {}) => {
      const m = q.method || "GET";
      S.calls.push(m + " " + p);
      if (m === "DELETE") {
        if (S.fail) throw new Error(S.fail);
        if (p === "/files-store") { S.files = []; S.extra = 0; } else S.files = S.files.filter((f) => p !== "/files-store/" + f.id);
      }
      return { json: async () => state() };
    },
  };
  vm.createContext(ctx);
  vm.runInContext(src, ctx);
  const rows = () => (box.find((e) => e.tag === "ul") || { kids: [] }).kids;
  const button = (name) => box.find((e) => e.tag === "button" && (e.attrs["aria-label"] || "").includes(name));
  return { S, win, box, rows, button, all: () => box.find((e) => e.attrs.id === "apif-all"), err: () => box.find((e) => e.attrs.id === "apif-err"), title: () => box.find((e) => e.attrs.id === "apif-t") };
}

async function checks(src) {
  const P = page(src, []);
  const pure = P.win.apifPure;
  assert.strictEqual(pure.neighbour(["a", "b", "c"], "b"), "c");
  assert.strictEqual(pure.neighbour(["a", "b", "c"], "c"), "b");
  assert.strictEqual(pure.neighbour(["a"], "a"), null);
  await tick();
  assert.ok(P.all().hidden, "nothing to delete");

  const p = page(src, ["c", "b", "a"]);
  await tick();
  assert.deepStrictEqual(p.rows().map((r) => r.kids[0].textContent), ["c.txt", "b.txt", "a.txt"], "the order of the server");
  assert.ok(!p.all().hidden);
  // read again with nothing new: the same rows, and no text is written
  const before = p.rows().slice(), writes = () => { let n = 0; p.box.find((e) => { n += e.writes; return false; }); return n; };
  const w = writes();
  await p.win.apifRefresh();
  assert.ok(p.rows().every((r, i) => r === before[i]), "the rows were made again");
  assert.strictEqual(writes(), w, "a text was written again");
  // a new file goes on top and the others stay
  p.S.files.unshift(file("d"));
  await p.win.apifRefresh();
  assert.strictEqual(p.rows()[0].kids[0].textContent, "d.txt");
  assert.ok(p.rows()[1] === before[0]);

  // the question first; no answer, no request
  p.S.yes = false;
  await p.button("b.txt").onclick();
  assert.ok(!p.S.calls.some((c) => c.startsWith("DELETE")));
  p.S.yes = true;
  await p.button("b.txt").onclick();
  assert.ok(p.S.calls.includes("DELETE /files-store/file-b"));
  assert.ok(!p.button("b.txt") && p.S.said.some((s) => s.includes("b.txt")), "the row is gone and it was said");
  assert.strictEqual(El.focused, p.button("a.txt"), "the focus goes to the next file");

  // an error is shown, and the list stays
  p.S.fail = "boom";
  await p.button("a.txt").onclick();
  assert.strictEqual(p.err().textContent, "tm:boom");
  assert.ok(p.button("a.txt"));
  p.S.fail = null;

  p.S.extra = 2; // two that do not open
  await p.win.apifRefresh();
  p.S.yes = false;
  await p.all().onclick();
  assert.ok(!p.S.calls.includes("DELETE /files-store"), "delete all asks first");
  assert.ok(p.S.asked[p.S.asked.length - 1].includes("5"), "the question counts the ones that do not open");
  p.S.yes = true;
  await p.all().onclick();
  assert.strictEqual(p.rows().length, 0);
  assert.ok(p.all().hidden);
  assert.strictEqual(El.focused, p.title(), "the button is gone: the focus goes to the title");

  const net = page(src, ["a"], { host: "192.168.1.9" });
  await tick();
  assert.ok(net.box.hidden && !net.S.calls.length, "a device of the network sees nothing and asks nothing");
}

test("the list, the buttons, the focus and the messages", () => checks(SRC));

test("planted bugs in the source are caught", async () => {
  const muts = [
    ["ids[i + 1] || ids[i - 1] || null", "ids[i - 1] || null"],
    ["!ids.includes(f.id)", "true"],
    ["c.fresh.reverse()", "c.fresh"],
    ['if (!confirm(fmt(t("apif_delete_confirm"), { name: f.name }))) return;', ""],
    ['if (!confirm(fmt(t("apif_delete_all_confirm"), { n: DATA.count }))) return;', ""],
    ["{ n: DATA.count }))) return;", "{ n: DATA.files.length }))) return;"],
    ["if (el.textContent !== text) el.textContent = text;", "el.textContent = text;"],
    ["announce(done);", ""],
    ["put(R.err, said);", 'put(R.err, "");'],
    ["{ box.hidden = true; return; }", "{ box.hidden = true; }"],
  ];
  for (const [a, b] of muts) {
    assert.ok(SRC.includes(a), "mutation target missing: " + a);
    await assert.rejects(checks(SRC.replace(a, () => b)), undefined, "not caught: " + a);
  }
});

test("wiring: the page, the settings form, the server and the web-dir list", () => {
  const INDEX = rd("web", "index.html");
  for (const s of ['<div id="apif" role="group" aria-labelledby="apif-t"></div>', '<script src="/api-files.js"></script>', 'id="apifdays" type="number" min="1" max="90"', '$("apifdays").value = s.api_file_days', "apifRelang()", "apifRefresh()"]) assert.ok(INDEX.includes(s), s);
  const form = INDEX.split(NL).find((l) => l.startsWith("const readForm ="));
  const expr = /api_file_days: (.*?), resident_models/.exec(form)[1];
  const days = (v) => new Function("$", "return " + expr)(() => ({ value: v }));
  assert.deepStrictEqual([days("7"), days("0"), days(""), days("-5"), days("91"), days("1e30"), days("x")], [7, 0, 0, 0, 91, 9999, 0], "a wrong value reaches the server as a number it refuses");
  assert.ok(rd("src", "server.rs").includes('"/api-files.js"') && rd("src", "webdev.rs").includes('"api-files.js"'));
  assert.ok(!/innerHTML/.test(SRC) && !/testkey|X-Api-Key|Bearer/i.test(SRC));
});
