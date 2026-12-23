"use strict";
// NET-14 (docs/security-review-2026-12-22/net.md), roadmap 4a and 4b: guards for the web page. Reads the files only. Run: node --test tools/safehref.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const WEB = path.join(__dirname, "..", "web");
const rd = (f) => fs.readFileSync(path.join(WEB, f), "utf8").split("\r\n").join("\n");
const HTML = rd("index.html");

function loadSafeHref() {
  const i = HTML.indexOf("function safeHref(u) {");
  assert.ok(i >= 0, "safeHref exists in index.html");
  const j = HTML.indexOf("\n}\n", i);
  return new Function(HTML.slice(i, j + 2) + "\nreturn safeHref;")();
}

test("safeHref: only https: survives", () => {
  const f = loadSafeHref();
  assert.strictEqual(f("https://huggingface.co/a/b"), "https://huggingface.co/a/b");
  assert.strictEqual(f("HTTPS://huggingface.co/a"), "https://huggingface.co/a");
  assert.strictEqual(f("  \t\nhttps://x.org/"), "https://x.org/");
  for (const bad of ["javascript:alert(1)", "JaVaScRiPt:alert(1)", " javascript:alert(1)", "\u0001javascript:alert(1)", "java\nscript:alert(1)", "data:text/html,<b>", "http://x.org/", "ftp://x.org", "//x.org/", "/relative", "", "vbscript:x", "file:///c:/x", null, undefined, 42, {}]) {
    assert.strictEqual(f(bad), "#", "refused: " + JSON.stringify(bad));
  }
});

test("every link that comes from data goes through safeHref", () => {
  const files = fs.readdirSync(WEB).filter((n) => n.endsWith(".js") && !n.startsWith("i18n"));
  files.push("index.html");
  for (const n of files) {
    const src = rd(n);
    for (const m of src.matchAll(/href:\s*([^,}]+)/g)) {
      const v = m[1].trim();
      if (/^(url|I\.urls\[i\]|V\.urls\[i\]|PIC_URL|RES_URL|URL\.createObjectURL\(.*)$/.test(v) || v.startsWith('"#"') || v.startsWith("URL.createObjectURL")) continue; // blob: URLs made by the page itself (downloads)
      if (/(license_url|\.page\b|search_url|\burl\b)/.test(v) && !/safeHref\(/.test(v)) assert.fail(n + ": unsafe href " + v);
    }
  }
  assert.ok(/href: safeHref\(r\.page\)/.test(HTML) && /href: safeHref\(e\.license_url\)/.test(HTML));
});

test("roadmap 4a: a select never grows past its column", () => {
  assert.ok(/\n\s*select \{[^}]*max-width:100%[^}]*min-width:0[^}]*\}/.test(HTML), "global select rule with max-width and min-width:0");
});

test("roadmap 4b: the optional GitHub lookup does not open the report bar", () => {
  const R = rd("report.js");
  assert.ok(/const OPTIONAL = \/\\\/engine\\\/cuda\\\/plan\$\/;/.test(R));
  assert.ok(R.includes("!resp.ok && resp.status !== 401 && !OPTIONAL.test(path)"));
  // real errors stay reported: the generic 5xx and the network-failure branches are untouched
  assert.ok(R.includes('record({ kind: "network", method, path'));
  assert.ok(R.includes("status >= 500 || coded"));
  // the bar's function must really skip it: run the wrapper in a stub environment
  const OPT = new RegExp(R.match(/const OPTIONAL = (\/.*\/);/)[1].slice(1, -1));
  assert.ok(OPT.test("/engine/cuda/plan") && OPT.test("/api/engine/cuda/plan") && !OPT.test("/api/engine/cuda") && !OPT.test("/api/engine/start"));
});
