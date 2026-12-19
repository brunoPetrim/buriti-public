"use strict";
// Tests of web/linktest.js (the link test of the network window: the address typed by the owner, the words of the result) and of how it is
// wired into the page. The measuring itself is in src/linktest.rs (its tests are in that file and in src/lan/http_tests.rs).
// Run: node --test tools/linktest.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { english } = require("./lib-i18n-en.js");

const ROOT = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const SRC = read("web", "linktest.js");
const LT = require("../web/linktest.js");

// The texts of this round are English-only until the lead appends them to web/i18n5.js; before that they sit next to the tree.
const EN = english();
try { Object.assign(EN, JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8"))); } catch {}
const t = (k) => (k in EN ? EN[k] : "MISSING:" + k);

function load(src) {
  const m = { exports: {} };
  new Function("module", "window", src)(m, undefined);
  return m.exports;
}

function addressChecksPass(api) {
  const ok = (s, d, want) => { const r = api.parseAddress(s, d); return r && r.host === want.host && r.port === want.port; };
  return (
    ok("192.168.1.20", 8421, { host: "192.168.1.20", port: 8421 }) &&
    ok(" 192.168.1.20:9000 ", 8421, { host: "192.168.1.20", port: 9000 }) &&
    ok("http://10.0.0.5:8421/", 1, { host: "10.0.0.5", port: 8421 }) &&
    ok("010.000.000.005", 8421, { host: "10.0.0.5", port: 8421 }) &&
    ["", "pc.local", "192.168.1", "192.168.1.256", "1.2.3.4.5", "192.168.1.20:0", "192.168.1.20:65536", "192.168.1.20:abc", "::1", "192.168.1.20 x", "-1.2.3.4"].every((s) => api.parseAddress(s, 8421) === null) &&
    api.parseAddress("192.168.1.20:65535", 1).port === 65535 &&
    api.parseAddress("255.255.255.255", 1).host === "255.255.255.255"
  );
}

test("the address of the other computer: IPv4 with an optional port, nothing else", () => {
  assert.ok(addressChecksPass(LT));
});

const RES = { ok: true, rtt_ms: 2.4, down_mbps: 612.3, up_mbps: 580, level: "good", rtt_level: "good", speed_level: "good", prompt_secs: 0.3, link_tps: 410.2 };

test("the words of a result: verdict, round trip, speed, and no placeholder left over", () => {
  for (const [res, level] of [[RES, "good"], [Object.assign({}, RES, { level: "usable", rtt_level: "usable", rtt_ms: 18 }), "usable"], [Object.assign({}, RES, { level: "poor", rtt_level: "poor", speed_level: "poor", rtt_ms: 90, down_mbps: 4, up_mbps: 3, prompt_secs: 44 }), "poor"]]) {
    const d = LT.describe(res, t);
    assert.strictEqual(d.level, level);
    assert.strictEqual(d.headline, EN["lt_" + level]);
    for (const s of [d.headline, d.rtt, d.speed, d.tps, d.note, d.spoken]) {
      assert.ok(!/MISSING|\{\w+\}/.test(s), "text left unfilled: " + s);
    }
    assert.ok(d.rtt.includes(String(res.rtt_ms)), "the round trip number is in the sentence: " + d.rtt);
    assert.ok(d.spoken.includes(d.headline) && d.spoken.includes(d.rtt), "the screen reader gets verdict and detail");
  }
  assert.ok(LT.describe(RES, t).speed.includes("612") && LT.describe(RES, t).speed.includes("580"));
  // big numbers are rounded to whole numbers, small ones keep one decimal
  assert.strictEqual(LT._internals.num(612.34), "612");
  assert.strictEqual(LT._internals.num(2.449), "2.4");
});

test("a result without a known level is shown as poor, never as good", () => {
  assert.strictEqual(LT.describe({}, t).level, "poor");
  assert.strictEqual(LT.describe({ level: "excellent" }, t).level, "poor");
  assert.strictEqual(LT.describe(null, t).level, "poor");
  assert.ok(!/MISSING/.test(LT.describe(null, t).spoken));
});

test("every text the panel and the server use exists in English", () => {
  const keys = new Set();
  for (const m of SRC.matchAll(/t\("((?:lt|err_linktest)_[a-z_]+)"\)/g)) keys.add(m[1]);
  for (const l of ["good", "usable", "poor"]) { keys.add("lt_" + l); keys.add("lt_rtt_" + l); keys.add("lt_speed_" + l); }
  for (const c of ["owner", "busy", "addr", "unreachable", "notburiti", "refused", "pin", "locked", "off", "size"]) keys.add("err_linktest_" + c);
  const rs = read("src", "linktest.rs");
  for (const m of rs.matchAll(/"(err_linktest_[a-z]+)"/g)) keys.add(m[1]);
  assert.ok(keys.size >= 25, "found " + keys.size);
  for (const k of keys) assert.ok(k in EN && EN[k].length > 3, "no English text for " + k);
});

test("wiring: the page loads linktest.js before lan.js, the server serves it, the network window uses it, the path is owner only", () => {
  const html = read("web", "index.html"), srv = read("src", "server.rs"), lan = read("web", "lan.js"), dev = read("src", "webdev.rs"), rs = read("src", "lan.rs");
  assert.ok(html.indexOf('src="/linktest.js"') > 0 && html.indexOf('src="/linktest.js"') < html.indexOf('src="/lan.js"'));
  assert.ok(srv.includes('.route("/linktest.js"') && srv.includes("crate::linktest::routes()"));
  assert.ok(dev.includes('"linktest.js"'));
  assert.ok(lan.includes("lt.toggleButton(d, name, ltx)") && lan.includes("lt.panel(d, ltx)"));
  assert.ok(rs.includes('path == "/api/linktest/run"'), "the gate lists the run path as a management path");
  assert.ok(read("src", "main.rs").includes("mod linktest;"));
});

test("accessibility: buttons are buttons, state goes through announce(), no innerHTML, labels name the device, the result gets the focus", () => {
  assert.ok(!/innerHTML|<div[^>]*onclick/.test(SRC));
  assert.ok(/h\("button", \{ class: "btn sec sm", type: "button", "aria-expanded"/.test(SRC), "the toggle is a button with aria-expanded");
  assert.ok(SRC.includes('"aria-controls": "lt-" + d.id') && SRC.includes('"aria-label": t("lt_btn") + ": " + name + " " + d.ip'));
  assert.ok(SRC.includes("announce(describe(s.result, t).spoken)") && SRC.includes("announce(t(\"lt_running\"))") && SRC.includes("announce(s.err)"));
  assert.ok(SRC.includes('role: "alert"'), "an error is an alert");
  assert.ok(SRC.includes("o.focus()"), "the result gets the focus");
  assert.ok(SRC.includes("go.disabled = !!s.busy"), "no second click while it measures");
});

test("planted bugs of the UI logic are caught (the checks have teeth)", () => {
  assert.ok(addressChecksPass(load(SRC)), "the real file passes");
  for (const [a, b] of [["Number(p) <= 255", "Number(p) <= 256"], ["port >= 1 && port <= 65535", "port >= 1 && port <= 65536"], ["parts.length !== 4", "parts.length < 3"], [`.replace(/^https?:\\/\\//i, "")`, ""]]) {
    assert.ok(SRC.includes(a), "mutation site missing: " + a);
    assert.ok(!addressChecksPass(load(SRC.replace(a, b))), "not caught: " + a);
  }
  const bad = load(SRC.replace('LEVELS.includes(x) ? x : "poor"', 'LEVELS.includes(x) ? x : "good"'));
  assert.strictEqual(bad.describe({}, t).level, "good", "the mutant really changes the default");
  assert.notStrictEqual(LT.describe({}, t).level, bad.describe({}, t).level);
});
