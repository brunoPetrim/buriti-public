// Picture tools page (web/imgtools.js): the pure helpers and the wiring. Run: node --test tools/imgtools.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const J = require("../web/imgtools.js");
const SRC = fs.readFileSync(path.join(root, "web", "imgtools.js"), "utf8");
const HTML = fs.readFileSync(path.join(root, "web", "index.html"), "utf8");

test("isImagePath accepts PNG and JPEG by name, any case, and nothing else", () => {
  for (const p of ["C:\\a\\b.PNG", "/x/y.jpg", "z.jpeg", "a b.JPEG"]) assert.ok(J.isImagePath(p), p);
  for (const p of ["a.gif", "a.png.txt", "", null, undefined, "png", "C:\\folder\\"]) assert.ok(!J.isImagePath(p), String(p));
});

test("baseName takes the last part of a Windows or a Unix path", () => {
  assert.equal(J.baseName("C:\\pics\\My Photo.png"), "My Photo.png");
  assert.equal(J.baseName("/home/me/p.jpg"), "p.jpg");
  assert.equal(J.baseName(""), "");
});

test("percent is clamped and safe without a total", () => {
  assert.equal(J.percent(null), 0);
  assert.equal(J.percent({ done: 3, total: 0 }), 0);
  assert.equal(J.percent({ done: 1, total: 4 }), 25);
  assert.equal(J.percent({ done: 9, total: 4 }), 100);
});

test("whyNot gives the first reason, in order, and nothing when the tool can start", () => {
  const ok = { entry: { installed: true, installing: false }, busy: false, path: "/a.png", outDir: "/out" };
  assert.equal(J.whyNot(ok), "");
  assert.equal(J.whyNot({ ...ok, entry: null }), "imgt_why_loading");
  assert.equal(J.whyNot({ ...ok, entry: { installed: false, installing: true } }), "imgt_why_installing");
  assert.equal(J.whyNot({ ...ok, entry: { installed: false } }), "imgt_why_no_model");
  assert.equal(J.whyNot({ ...ok, busy: true }), "imgt_why_busy");
  assert.equal(J.whyNot({ ...ok, path: "" }), "imgt_why_no_picture");
  assert.equal(J.whyNot({ ...ok, outDir: "" }), "imgt_why_no_folder");
});

test("chooseEntry: the chosen model, else an installed one, else the first", () => {
  const list = [{ id: "a" }, { id: "b", installed: true }, { id: "c" }];
  assert.equal(J.chooseEntry(list, "c").id, "c");
  assert.equal(J.chooseEntry(list, "").id, "b");
  assert.equal(J.chooseEntry([{ id: "a" }, { id: "c" }], "zz").id, "a");
  assert.equal(J.chooseEntry([], ""), null);
});

test("stageKey changes with the state and not with the progress", () => {
  assert.equal(J.stageKey(null), "");
  assert.equal(J.stageKey({ id: "a", state: "running", done: 1 }), J.stageKey({ id: "a", state: "running", done: 7 }));
  assert.notEqual(J.stageKey({ id: "a", state: "running" }), J.stageKey({ id: "a", state: "done" }));
  assert.notEqual(J.stageKey({ id: "a", state: "done" }), J.stageKey({ id: "b", state: "done" }));
});

test("fmtSeconds", () => {
  assert.equal(J.fmtSeconds(4.4), "4 s");
  assert.equal(J.fmtSeconds(125), "2 min 5 s");
  assert.equal(J.fmtSeconds(-3), "0 s");
});

test("the page is wired: a div and a script in index.html, no div onclick, no innerHTML", () => {
  assert.ok(HTML.includes('<div id="imgtools-screen"'));
  assert.ok(HTML.includes('<script src="/imgtools.js"></script>'));
  assert.ok(HTML.includes("imgtRelang"));
  assert.ok(!/<div[^>]*onclick/.test(SRC));
  assert.ok(!/innerHTML/.test(SRC), "all DOM must be built with h()");
  assert.ok(!/<section/.test(SRC), "a <section> inside a screen is hidden by the page CSS");
  assert.ok(/role: "group"/.test(SRC));
});

test("the routes the page calls exist in the Rust router", () => {
  const api = fs.readFileSync(path.join(root, "src", "imgtools", "api.rs"), "utf8");
  const routes = SRC.match(/\/imgtools\/[a-z]+/g) || [];
  assert.ok(routes.length >= 4);
  for (const r of routes) assert.ok(api.includes('"' + r), r);
});

test("every text key the page uses is listed for translation (checked when the list file sits next to the tree)", () => {
  const list = path.join(root, "..", "NEW-I18N-KEYS.json");
  if (!fs.existsSync(list)) return; // in the repository the keys live in the translation files
  const added = JSON.parse(fs.readFileSync(list, "utf8"));
  const keys = { ...require("./lib-i18n-en").english(), ...added }; // a later round lists only its new keys
  const used = new Set([...SRC.matchAll(/\b(imgt_[a-z0-9_]*[a-z0-9])\b/g)].map((m) => m[1]));
  for (const kind of ["removebg", "upscale"]) for (const x of ["title", "intro", "start", "alt"]) used.add(x === "alt" ? "imgt_alt_" + kind : "imgt_" + kind + "_" + x);
  for (const k of used) assert.ok(k in keys, "missing in NEW-I18N-KEYS.json: " + k);
  for (const [k, v] of Object.entries(added)) assert.ok(typeof v === "string" && v.length > 0, k);
});
