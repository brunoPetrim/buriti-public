// The web page is ONE big inline script: a single syntax error (as in the Ollama card of 2026-12-08, a lone backslash before a closing
// quote) stops the whole page, which then shows raw translation keys and no controls. `tools/check-i18n.js` only evaluates the
// translation files, so this test parses EVERY inline script of web/index.html and every web/*.js file (parse only, nothing runs).
// Run: node --test tools/web-syntax.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const web = path.join(__dirname, "..", "web");

function inlineScripts(html) {
  const out = [];
  for (const m of html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)) out.push(m[1]);
  return out;
}
function syntaxError(code, name) {
  try { new vm.Script(code, { filename: name }); return null; } catch (e) { return e.message; }
}

test("every inline script of web/index.html parses", () => {
  const html = fs.readFileSync(path.join(web, "index.html"), "utf8");
  const scripts = inlineScripts(html);
  assert.ok(scripts.length >= 2, "the page has its inline scripts");
  scripts.forEach((code, i) => {
    const err = syntaxError(code, "index.html#" + (i + 1));
    assert.strictEqual(err, null, "syntax error in inline script " + (i + 1) + ": " + err);
  });
});

test("every web/*.js file parses", () => {
  for (const f of fs.readdirSync(web).filter((x) => x.endsWith(".js"))) {
    const err = syntaxError(fs.readFileSync(path.join(web, f), "utf8"), f);
    assert.strictEqual(err, null, "syntax error in web/" + f + ": " + err);
  }
});

test("the syntax check has teeth: the lone-backslash bug of the Ollama card is caught", () => {
  const BS = String.fromCharCode(92);
  const bad = "const a = ['x' + key + '\" " + BS + "', 'y'];"; // '" \'  : the quote after the backslash is escaped, the string never closes
  assert.notStrictEqual(syntaxError(bad, "planted.js"), null);
  const good = "const a = ['x' + key + '\" " + BS + BS + "', 'y'];";
  assert.strictEqual(syntaxError(good, "ok.js"), null);
  assert.notStrictEqual(syntaxError("function f( {", "planted2.js"), null);
});
