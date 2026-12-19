// Test of tools/gen-tray-i18n.js (the generator of src/tray_texts.rs): the Rust literals, the missing-translation report and the
// consistency of the committed file with the generator. Run: node --test tools/gen-tray-i18n.test.js
// The "release gate" itself (every language translated) is `node tools/gen-tray-i18n.js --check`, run by `round.js preflight --release`
// and by the Rust test `every_language_has_every_tray_text`; this test proves the machinery, not the translations.
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const cp = require("node:child_process");
const { KEYS, rustStr, build } = require("./gen-tray-i18n.js");

const full = (s) => Object.fromEntries(KEYS.map((k) => [k, s + k]));

test("rustStr writes valid Rust literals", () => {
  assert.strictEqual(rustStr("Open"), '"Open"');
  assert.strictEqual(rustStr('a"b\\c'), '"a\\"b\\\\c"');
  assert.strictEqual(rustStr("افتح"), '"افتح"'); // non-ASCII stays as is
  assert.strictEqual(rustStr("a\nb\u0001"), '"a\\nb\\u{1}"');
});

test("build: a complete set has no missing text and keeps the language order", () => {
  const r = build(["en", "pt", "ar"], { en: full("E:"), pt: full("P:"), ar: full("A:") }, {});
  assert.deepStrictEqual(r.missing, []);
  const i = (s) => r.text.indexOf('("' + s + '"');
  assert.ok(i("en") > 0 && i("en") < i("pt") && i("pt") < i("ar"));
  assert.ok(r.text.includes('"P:tray_quit"'));
});

test("build: a language that lacks a key is reported and written empty (never filled with English)", () => {
  const pt = full("P:"); delete pt.tray_quit;
  const r = build(["en", "pt", "es"], { en: full("E:"), pt }, {});
  assert.deepStrictEqual(r.missing.sort(), ["es:tray_autostart", "es:tray_open", "es:tray_quit", "es:tray_tooltip", "pt:tray_quit"]);
  assert.ok(r.text.includes('("es", ["", "", "", ""])'));
});

test("build: the extra English file fills only English, only the keys the table lacks", () => {
  const r = build(["en", "pt"], { en: {}, pt: {} }, full("X:"));
  assert.deepStrictEqual(r.missing.sort(), ["pt:tray_autostart", "pt:tray_open", "pt:tray_quit", "pt:tray_tooltip"]);
  assert.ok(r.text.includes('"X:tray_open"'));
  const r2 = build(["en"], { en: full("E:") }, full("X:"));
  assert.ok(r2.text.includes('"E:tray_open"') && !r2.text.includes("X:"));
});

test("build: a blank text counts as missing", () => {
  const e = full("E:"); e.tray_open = "   ";
  assert.deepStrictEqual(build(["en"], { en: e }, {}).missing, ["en:tray_open"]);
});

test("the committed src/tray_texts.rs equals what the generator writes now (apart from the translations still missing)", () => {
  const gen = path.join(__dirname, "gen-tray-i18n.js");
  const r = cp.spawnSync(process.execPath, [gen, "--check"], { encoding: "utf8" });
  // exit 1 for a difference OR for a missing translation: the message tells which
  const err = (r.stderr || "");
  assert.ok(!/is not what tools\/gen-tray-i18n.js generates/.test(err), "src/tray_texts.rs is stale: run node tools/gen-tray-i18n.js\n" + err);
});

test("the Rust side reads the table and names the same keys as the generator", () => {
  const rs = fs.readFileSync(path.join(__dirname, "..", "src", "tray_texts.rs"), "utf8");
  for (const k of KEYS) assert.ok(rs.includes('"' + k + '"'), k);
});

// a planted bug in a copy of the generator (English leaks into every language) must make the build checks fail
test("planted bug: a generator that fills any language with the English extra text is caught", () => {
  const src = fs.readFileSync(path.join(__dirname, "gen-tray-i18n.js"), "utf8").replace('lang === "en" && enExtra', "enExtra");
  assert.notStrictEqual(src, fs.readFileSync(path.join(__dirname, "gen-tray-i18n.js"), "utf8"), "the mutation must change the source");
  const m = { exports: {} };
  new Function("require", "module", "exports", "__dirname", src.replace(/^#!.*\n/, "").replace("if (require.main === module) process.exit(main(process.argv.slice(2)));", ""))(require, m, m.exports, __dirname);
  const r = m.exports.build(["en", "pt"], { en: {}, pt: {} }, full("X:"));
  assert.notDeepStrictEqual(r.missing.sort(), ["pt:tray_autostart", "pt:tray_open", "pt:tray_quit", "pt:tray_tooltip"], "the real checks would see no missing pt text: the mutant is detected by the test above");
});
