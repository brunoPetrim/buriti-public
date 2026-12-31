// Tests of the "Check for a new version" part of the page (web/update.js) and of its wiring: no browser, no server.
// Run: node --test tools/update-screen.test.js
"use strict";
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const U = require("../web/update.js");
const en = require("./lib-i18n-en.js").english();
const t = (k) => en[k] || k;

test("every text the screen uses exists in English", () => {
  const src = fs.readFileSync(path.join(__dirname, "..", "web", "update.js"), "utf8") + fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");
  const keys = new Set([...src.matchAll(/["'](upd_[a-z_]+)["']/g)].map((m) => m[1]));
  assert.ok(keys.size >= 12, [...keys].join(","));
  for (const k of keys) assert.notStrictEqual(t(k), k, k + " has no English text");
});

test("the answer of the check becomes the right words", () => {
  const none = U.view({ state: "current", current: "0.9.10" }, t, "en");
  assert.strictEqual(none.kind, "none");
  assert.ok(none.line.includes("0.9.10") && !none.canApply);
  assert.strictEqual(U.view({ state: "no_build", current: "0.9.10" }, t, "en").kind, "nobuild");
  const f = U.view({ state: "available", current: "0.9.10", version: "0.9.11", date: "2027-01-05", size_mb: 21.3, can_apply: true }, t, "en");
  assert.strictEqual(f.kind, "found");
  assert.ok(f.canApply && f.version === "0.9.11");
  assert.ok(f.lines[0].includes("0.9.11") && f.lines[0].includes("0.9.10") && f.lines[0].includes("21.3") && /January 5, 2027/.test(f.lines[0]), f.lines[0]);
  assert.ok(f.lines.some((l) => /Proof of origin/.test(l) && /not a Windows or Apple signature/.test(l)), "the window says what is checked and what it is not");
  assert.ok(f.lines.some((l) => /models, chats and settings are not touched/.test(l)));
  const dev = U.view({ state: "available", current: "0.9.10", version: "0.9.11", date: "2027-01-05", size_mb: 21, can_apply: false, why: "dev" }, t, "en");
  assert.ok(!dev.canApply && dev.lines.some((l) => /development build/.test(l)));
});

test("the day of the list does not move with the time zone, and a strange day is shown as it came", () => {
  assert.ok(/31/.test(U.day("2026-12-31", "en")) && /2026/.test(U.day("2026-12-31", "en")));
  assert.strictEqual(U.day("soon", "en"), "soon");
});

function harness(answers) {
  const log = [];
  const io = {
    t, tm: (m) => m, lang: () => "en",
    check: async () => { log.push("check"); if (answers.check instanceof Error) throw answers.check; return answers.check; },
    apply: async (v) => { log.push("apply " + v); if (answers.apply instanceof Error) throw answers.apply; return { ok: true }; },
    busy: (b) => log.push("busy " + b), say: (s) => log.push("say " + s), open: (v) => log.push("open " + v.version),
    working: (on, s) => log.push("working " + on + " " + s), done: (s) => log.push("done " + s),
  };
  return { u: U.createUpdate(io), log };
}

test("nothing is downloaded before the person confirms, and only the version that was shown is asked for", async () => {
  const h = harness({ check: { state: "available", current: "0.9.10", version: "0.9.11", date: "2027-01-05", size_mb: 21, can_apply: true } });
  await h.u.apply();
  assert.deepStrictEqual(h.log, [], "apply before any check does nothing");
  await h.u.check();
  assert.ok(h.log.includes("open 0.9.11") && !h.log.some((l) => l.startsWith("apply")), h.log.join(" | "));
  await h.u.apply();
  assert.ok(h.log.includes("apply 0.9.11") && h.log.some((l) => l.startsWith("done ")), h.log.join(" | "));
});

test("no newer version: no window; a failure is said and the button comes back", async () => {
  const a = harness({ check: { state: "current", current: "0.9.10" } });
  await a.u.check();
  assert.ok(!a.log.some((l) => l.startsWith("open")) && a.log.includes("busy false"));
  await a.u.apply();
  assert.ok(!a.log.some((l) => l.startsWith("apply")), "nothing to apply");
  const b = harness({ check: new Error("no network") });
  await b.u.check();
  assert.ok(b.log.some((l) => /no network/.test(l)) && b.log[b.log.length - 1] === "busy false");
  const c = harness({ check: { state: "available", current: "0.9.10", version: "0.9.11", date: "2027-01-05", size_mb: 21, can_apply: true }, apply: new Error("SHA-256 does not match") });
  await c.u.check(); await c.u.apply();
  assert.ok(c.log.some((l) => /^working false .*SHA-256/.test(l)) && !c.log.some((l) => l.startsWith("done")), c.log.join(" | "));
  const d = harness({ check: { state: "available", current: "0.9.10", version: "0.9.11", date: "2027-01-05", size_mb: 21, can_apply: false, why: "dev" } });
  await d.u.check(); await d.u.apply();
  assert.ok(!d.log.some((l) => l.startsWith("apply")), "a copy that cannot replace itself never asks for it");
});

test("the page: the button is a button, the window has a title, and the routes are for the owner only", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");
  assert.ok(/<button[^>]*id="upd-check"[^>]*data-i18n="upd_check"/.test(html));
  assert.ok(/<dialog id="upddlg" aria-labelledby="upd-title">/.test(html) && /<script src="\/update\.js"><\/script>/.test(html));
  const lan = fs.readFileSync(path.join(__dirname, "..", "src", "lan.rs"), "utf8");
  assert.ok(/\("\/api\/update", OWNER\)/.test(lan));
  const js = fs.readFileSync(path.join(__dirname, "..", "web", "update.js"), "utf8");
  assert.ok(!/setInterval|setTimeout|DOMContentLoaded|addEventListener\("load"/.test(js), "the page never checks by itself");
});
