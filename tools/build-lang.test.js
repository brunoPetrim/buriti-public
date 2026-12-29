"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const vm = require("vm");
const B = require("./build-lang.js");
const web = path.join(__dirname, "..", "web");

test("web/lang is what the sources give now", () => {
  const s = B.stale(web, B.files(B.tables(web)));
  assert.deepStrictEqual(s, { old: [], extra: [] }, "run: node tools/build-lang.js");
});

test("the page shows the same text with one language file as with all of them", () => {
  const t = B.tables(web);
  const f = B.files(t);
  for (const code of Object.keys(t.LANG_NAMES)) {
    const g = new Function(f["base.js"] + f["en.js"] + (code === "en" ? "" : f[code + ".js"]) + "; return I18N;")();
    for (const k of new Set([...Object.keys(t.I18N.en), ...Object.keys(t.I18N[code])])) {
      assert.strictEqual((g[code] && g[code][k]) || g.en[k] || k, t.I18N[code][k] || t.I18N.en[k] || k, `${code} ${k}`);
    }
  }
});

test("a changed source is reported, and a file that should not be there too", () => {
  const d = fs.mkdtempSync(path.join(os.tmpdir(), "buriti-lang-"));
  for (const n of ["i18n2.js", "i18n3.js", "i18n4.js"]) fs.writeFileSync(path.join(d, n), "");
  fs.writeFileSync(path.join(d, "i18n.js"), 'const RTL=["ar"]; const LANG_NAMES={en:"English",pt:"Português"}; const I18N={en:{a:"A \\",\\"b\\":",c:"C"},pt:{a:"Á",c:"C"}};');
  fs.writeFileSync(path.join(d, "i18n5.js"), "");
  B.build(d);
  assert.deepStrictEqual(B.stale(d, B.files(B.tables(d))), { old: [], extra: [] });
  assert.ok(!/"c"/.test(fs.readFileSync(path.join(d, "lang", "pt.js"), "utf8")), "a text equal to the English is left out");
  fs.writeFileSync(path.join(d, "i18n5.js"), 'I18N.pt.c = "Cê";');
  fs.writeFileSync(path.join(d, "lang", "xx.js"), "");
  assert.deepStrictEqual(B.stale(d, B.files(B.tables(d))), { old: ["pt.js"], extra: ["xx.js"] });
  fs.rmSync(d, { recursive: true, force: true });
});

// the inline script of the page that picks the language, run alone
function pageScript(o) {
  const html = fs.readFileSync(path.join(web, "index.html"), "utf8").replace(/\r\n/g, "\n");
  const at = html.indexOf('<script src="/lang/en.js"></script>\n<script>\n');
  assert.ok(at > 0, "base.js and en.js come first, then the script that picks");
  const src = html.slice(html.indexOf("<script>\n", at) + 9, html.indexOf("\n</script>", at + 50));
  const wrote = [], added = [];
  const c = { navigator: { languages: o.langs }, localStorage: { getItem: () => o.saved || null }, LANG_NAMES: { en: 1, pt: 1, fil: 1 }, I18N: { en: {} },
    document: { write: (s) => wrote.push(s), createElement: () => ({}), head: { append: (e) => added.push(e) } } };
  vm.createContext(c);
  vm.runInContext(src + "\nthis.LANG = LANG;", c);
  return { c, wrote, added };
}

test("the page asks for its own language only", () => {
  assert.deepStrictEqual(pageScript({ langs: ["pt-BR", "en"] }).wrote, ['<script src="/lang/pt.js"></script>']);
  assert.deepStrictEqual(pageScript({ langs: ["tl-PH"] }).wrote, ['<script src="/lang/fil.js"></script>']);
  assert.deepStrictEqual(pageScript({ langs: ["en-US"] }).wrote, []);
  assert.deepStrictEqual(pageScript({ langs: ["xx"] }).wrote, []);
  assert.strictEqual(pageScript({ langs: ["en"], saved: "pt" }).c.LANG, "pt");
  // a saved value that is not a language never becomes part of an address
  for (const bad of ["__proto__", "constructor", '"><script>', "../x"]) assert.deepStrictEqual(pageScript({ langs: ["en"], saved: bad }).wrote, []);
});

test("changing the language loads its file once, and a failure still ends", () => {
  const { c, added } = pageScript({ langs: ["en"] });
  let n = 0;
  c.loadLang("pt", () => n++);
  assert.strictEqual(added[0].src, "/lang/pt.js");
  assert.strictEqual(n, 0);
  added[0].onerror();
  assert.strictEqual(n, 1);
  c.I18N.pt = {};
  c.loadLang("pt", () => n++);
  assert.strictEqual(added.length, 1);
  c.loadLang("nope", () => n++);
  assert.deepStrictEqual([n, added.length], [3, 1]);
});
