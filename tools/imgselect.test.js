// "Select an object" (web/imgselect.js): the pure helpers and the wiring. Run: node --test tools/imgselect.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");

const root = path.join(__dirname, "..");
const J = require("../web/imgselect.js");
const read = (...p) => fs.readFileSync(path.join(root, ...p), "utf8");
const SRC = read("web", "imgselect.js");
const HTML = read("web", "index.html");

test("the arrow keys move the cross and it stays inside the photo", () => {
  const near = (a, b) => assert.ok(Math.abs(a.x - b.x) < 1e-9 && Math.abs(a.y - b.y) < 1e-9, JSON.stringify([a, b]));
  const c = { x: 0.5, y: 0.5 };
  near(J.moved(c, "ArrowRight", false), { x: 0.5 + J.STEP, y: 0.5 });
  near(J.moved(c, "ArrowLeft", true), { x: 0.5 - J.SMALL, y: 0.5 });
  near(J.moved(c, "ArrowUp", false), { x: 0.5, y: 0.5 - J.STEP });
  near(J.moved(c, "ArrowDown", false), { x: 0.5, y: 0.5 + J.STEP });
  near(J.moved({ x: 1, y: 0 }, "ArrowRight", false), { x: 1, y: 0 });
  near(J.moved({ x: 1, y: 0 }, "ArrowUp", false), { x: 1, y: 0 });
  assert.equal(J.moved(c, "Enter", false), null);
  assert.equal(J.moved(c, "constructor", false), null);
});

test("a click becomes a place of the photo, whatever the size on the screen", () => {
  const rect = { left: 100, top: 50, width: 200, height: 100 };
  assert.deepEqual(J.placeOf(150, 125, rect), { x: 0.25, y: 0.75 });
  assert.deepEqual(J.placeOf(0, 900, rect), { x: 0, y: 1 });
  assert.deepEqual(J.placeOf(5, 5, { left: 0, top: 0, width: 0, height: 0 }), { x: 0, y: 0 });
});

test("the points go to the server in pixels of the photo", () => {
  assert.deepEqual(J.toPixels([{ x: 0.5, y: 0.25, on: true }, { x: 1, y: 1, on: false }], 4000, 3000), [{ x: 2000, y: 750, on: true }, { x: 4000, y: 3000, on: false }]);
});

test("fitSize keeps the proportions and never enlarges", () => {
  assert.deepEqual(J.fitSize(4000, 3000, 1024), { w: 1024, h: 768 });
  assert.deepEqual(J.fitSize(10, 20, 1024), { w: 10, h: 20 });
  assert.deepEqual(J.fitSize(5000, 1, 1024), { w: 1024, h: 1 });
});

test("the veil: nothing inside, a bright line on the edge with a dark one beside it, a veil outside", () => {
  // a 3 x 3 object in the middle of a 7 x 7 picture
  const w = 7, g = new Uint8Array(w * w);
  for (let y = 2; y < 5; y++) for (let x = 2; x < 5; x++) g[y * w + x] = 255;
  const v = J.veil(g, w, w), px = (x, y) => [...v.slice((y * w + x) * 4, (y * w + x) * 4 + 4)];
  assert.deepEqual(px(3, 3), [0, 0, 0, 0]);
  assert.deepEqual(px(2, 3), [255, 255, 255, 255]);
  assert.deepEqual(px(1, 3), [0, 0, 0, 255]);
  assert.deepEqual(px(0, 0), [0, 0, 0, 150]);
});

test("whyNot gives the first reason", () => {
  assert.equal(J.whyNot({ entry: { installed: true }, busy: false }), "");
  assert.equal(J.whyNot({ entry: null }), "imgt_why_loading");
  assert.equal(J.whyNot({ entry: { installing: true } }), "imgt_why_installing");
  assert.equal(J.whyNot({ entry: {} }), "imgt_why_no_model");
  assert.equal(J.whyNot({ entry: { installed: true }, busy: true }), "imgt_why_busy");
});

test("the page, the server and the development mode know the file; the DOM is built safely", () => {
  assert.ok(HTML.includes('<div id="imgsel-screen"'));
  assert.ok(HTML.indexOf('<script src="/imgtools.js">') < HTML.indexOf('<script src="/imgselect.js">'), "it uses window.ImgTools");
  assert.ok(HTML.includes("imgselRelang()"));
  assert.ok(read("src", "server.rs").includes('.route("/imgselect.js"'));
  assert.ok(read("src", "webdev.rs").includes('"imgselect.js"'));
  assert.ok(!/innerHTML|<div[^>]*onclick|<section/.test(SRC));
  // the arrow keys, Enter and a click all end in the same function; every action has a button
  assert.ok(/ev\.key === "Enter"[^\n]*addPoint\(\)/.test(SRC) && /CROSS = p; addPoint\(\)/.test(SRC));
  assert.ok(/tabindex: "0"/.test(SRC) && /@media \(max-width:600px\)/.test(SRC));
});

test("the routes exist in Rust and the limit of points is the same", () => {
  const api = read("src", "imgtools", "api.rs");
  const routes = [...new Set(SRC.match(/\/imgtools\/(?:select\/)?[a-z]+(?=["\/])/g))].filter((r) => r !== "/imgtools/select");
  assert.ok(routes.length >= 6, routes.join(" "));
  for (const r of routes) assert.ok(api.includes('"' + r), r);
  assert.ok(read("src", "imgtools", "select.rs").includes("MAX_POINTS: usize = " + J.MAX_POINTS + ";"));
});

test("every text of the screen exists in English", () => {
  const list = path.join(root, "..", "NEW-I18N-KEYS.json");
  const keys = { ...require("./lib-i18n-en").english(), ...(fs.existsSync(list) ? JSON.parse(fs.readFileSync(list, "utf8")) : {}) };
  const used = new Set([...SRC.matchAll(/"(img(?:t|sel)_[a-z0-9_]+)"/g)].map((m) => m[1]));
  assert.ok(used.size > 25, String(used.size));
  assert.deepEqual([...used].filter((k) => !(k in keys)), []);
});
