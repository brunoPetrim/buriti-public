"use strict";
// Tests of the "Measure towards this computer" button of the remote page (A35-BTN): the pure parts of web/linktest.js (median, Mbit/s, the
// summary of the samples, the body sent to the host, the words) and the measuring routine with a fake clock and a fake network, plus how it
// is wired (lan.js, the routes of src/linktest.rs, the interface texts). NO browser was used: how the window looks and works with a keyboard
// or a screen reader is NOT covered here. The routes themselves are tested in src/lan/http_tests.rs and src/linktest.rs.
// Run: node --test tools/linkself.test.js
// Planted bugs: BURITI_PLANT_A35_BTN=<n> changes the source text here before it is loaded (always off in the program); the tests must fail.
//   11 the median of an odd list takes the first   12 Mbit/s counts bytes, not bits   13 the speed adds the rounds instead of taking the best
//   14 the round trip is not limited before it is sent   15 the warm-up request is counted   16 a wrong download size is not noticed
//   17 the words always say the numbers were sent to the owner
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { english } = require("./lib-i18n-en.js");

const ROOT = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const PLANT = Number(process.env.BURITI_PLANT_A35_BTN || 0);
function planted(n, src, from, to) {
  if (PLANT !== n) return src;
  assert.ok(src.includes(from), "plant " + n + ": text not found: " + from);
  return src.replace(from, to);
}

let SRC = read("web", "linktest.js");
SRC = planted(11, SRC, "n % 2 ? a[(n - 1) / 2]", "n % 2 ? a[0]");
SRC = planted(12, SRC, "(bytes * 8) / (ms / 1000) / 1e6", "bytes / (ms / 1000) / 1e6");
SRC = planted(13, SRC, "Math.max(m, mbps(x.bytes, x.ms))", "m + mbps(x.bytes, x.ms)");
SRC = planted(14, SRC, "clamp(m && m.rtt_ms, 0, MAX_RTT)", "Number(m && m.rtt_ms)");
SRC = planted(15, SRC, "if (i > 0) s.pings.push(r.ms);", "s.pings.push(r.ms);");
SRC = planted(16, SRC, 'if (r.bytes !== SELF_BYTES) throw new Error("err_linktest_notburiti");\n      s.downs', "s.downs");
SRC = planted(17, SRC, 't(sent ? "lt_self_sent" : "lt_self_notsent")', 't("lt_self_sent")');

function load(src) {
  const m = { exports: {} };
  new Function("module", "window", src)(m, undefined);
  return m.exports;
}
const LT = load(SRC);

const EN = english();
try { Object.assign(EN, JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8"))); } catch {}
const t = (k) => (k in EN ? EN[k] : "MISSING:" + k);

test("median: odd, even, empty and not-a-number entries", () => {
  assert.strictEqual(LT.median([5, 1, 3]), 3);
  assert.strictEqual(LT.median([4, 1, 2, 3]), 2.5);
  assert.strictEqual(LT.median([7]), 7);
  assert.ok(Number.isNaN(LT.median([])));
  assert.strictEqual(LT.median([1, NaN, 3, Infinity, 2]), 2);
});

test("mbps: bits per second, zero when the time is not positive", () => {
  assert.ok(Math.abs(LT.mbps(1250000, 1000) - 10) < 1e-9);
  assert.strictEqual(LT.mbps(1000, 0), 0);
  assert.strictEqual(LT.mbps(1000, -5), 0);
  assert.strictEqual(LT.mbps(1000, NaN), 0);
});

test("summarize: median round trip, best round for each direction", () => {
  const r = LT.summarize({ pings: [4, 90, 5, 4, 6], ttfb: [10, 20, 30], downs: [{ bytes: 262144, ms: 300 }, { bytes: 262144, ms: 100 }, { bytes: 262144, ms: 200 }], ups: [{ bytes: 262144, ms: 50 }, { bytes: 262144, ms: 80 }] });
  assert.strictEqual(r.rtt_ms, 5);
  assert.strictEqual(r.ttfb_ms, 20);
  assert.ok(Math.abs(r.down_mbps - 262144 * 8 / 0.1 / 1e6) < 1e-9, String(r.down_mbps));
  assert.ok(Math.abs(r.up_mbps - 262144 * 8 / 0.05 / 1e6) < 1e-9, String(r.up_mbps));
  assert.strictEqual(r.ok, true);
  const none = LT.summarize({ pings: [], ttfb: [], downs: [], ups: [] });
  assert.strictEqual(none.ok, false);
  assert.strictEqual(none.rtt_ms, 0);
});

test("reportBody: three numbers, rounded and inside the bounds the server accepts, nothing else", () => {
  const b = LT.reportBody({ rtt_ms: 3.456, down_mbps: 240.04, up_mbps: 12.96, ttfb_ms: 9, secret: "x" });
  assert.deepStrictEqual(b, { rtt_ms: 3.5, down_mbps: 240, up_mbps: 13 });
  assert.deepStrictEqual(Object.keys(b).sort(), ["down_mbps", "rtt_ms", "up_mbps"]);
  const w = LT.reportBody({ rtt_ms: 1e9, down_mbps: -4, up_mbps: 1e12 });
  assert.deepStrictEqual(w, { rtt_ms: 60000, down_mbps: 0, up_mbps: 100000 });
  assert.deepStrictEqual(LT.reportBody(null), { rtt_ms: 0, down_mbps: 0, up_mbps: 0 });
  assert.deepStrictEqual(LT.reportBody({ rtt_ms: NaN, down_mbps: "abc", up_mbps: undefined }), { rtt_ms: 0, down_mbps: 0, up_mbps: 0 });
});

test("describeSelf: the numbers in words, the verdict of the server, whether the owner can see it", () => {
  const m = { rtt_ms: 3.2, ttfb_ms: 5.5, down_mbps: 240.4, up_mbps: 99.96 };
  const good = LT.describeSelf(m, { level: "good" }, t, true);
  assert.strictEqual(good.level, "good");
  assert.ok(good.numbers.includes("3.2 ms") && good.numbers.includes("5.5 ms") && good.numbers.includes("240 Mbit/s") && good.numbers.includes("100 Mbit/s"), good.numbers);
  assert.ok(good.headline.includes("good") && good.share === t("lt_self_sent") && good.spoken.includes(good.numbers));
  const poor = LT.describeSelf(m, { level: "poor" }, t, true);
  assert.ok(poor.headline.includes("poor"), poor.headline);
  const unsent = LT.describeSelf(m, { level: "good" }, t, false);
  assert.strictEqual(unsent.share, t("lt_self_notsent"), "numbers that were not sent must not claim the owner can see them");
  const nores = LT.describeSelf(m, null, t, false);
  assert.strictEqual(nores.level, "");
  assert.strictEqual(nores.headline, "");
  assert.ok(nores.numbers.length > 10 && nores.spoken === nores.numbers);
  assert.strictEqual(LT.describeSelf(m, { level: "nonsense" }, t, true).level, "poor", "an unknown level counts as poor");
  const short = LT.describeSelf({ rtt_ms: 3, down_mbps: 50, up_mbps: 20 }, { level: "usable" }, t, true);
  assert.ok(!short.numbers.includes("first byte"), "the owner's list has no time to first byte");
  assert.ok(!/MISSING|\{/.test(good.numbers + good.headline + good.share + short.numbers), "no placeholder is left");
});

// A fake clock and network: every call advances the clock by what the "network" would take.
function fakeIO(opts) {
  const clock = { t: 0 };
  const calls = [];
  const o = Object.assign({ pingHead: 3, pingBody: 1, firstPingExtra: 0, downHead: [10, 10, 10], downBody: [90, 190, 290], downBytes: 262144, upMs: [50, 80, 120], received: 262144 }, opts || {});
  let pings = 0, downs = 0, ups = 0;
  return {
    calls,
    now: () => clock.t,
    payload: (n) => new Uint8Array(n),
    async api(p, init) {
      calls.push(p);
      if (p.startsWith("/linktest/ping")) { clock.t += o.pingHead + (pings++ === 0 ? o.firstPingExtra : 0); return { arrayBuffer: async () => { clock.t += o.pingBody; return new ArrayBuffer(4); } }; }
      if (p.startsWith("/linktest/down")) { const i = downs++; clock.t += o.downHead[i]; return { arrayBuffer: async () => { clock.t += o.downBody[i]; return new ArrayBuffer(o.downBytes); } }; }
      if (p === "/linktest/up") { assert.strictEqual(init.method, "POST"); assert.strictEqual(init.body.length, 262144); clock.t += o.upMs[ups++]; return { json: async () => ({ received: o.received }) }; }
      throw new Error("unexpected " + p);
    },
  };
}

test("measureSelf: nine pings (the first is a warm-up), three downloads, three uploads, the best rounds", async () => {
  const io = fakeIO({ firstPingExtra: 500 });
  const r = await LT.measureSelf(io);
  assert.strictEqual(io.calls.filter((c) => c.startsWith("/linktest/ping")).length, 9);
  assert.strictEqual(r.samples.pings.length, 8, "the warm-up is not counted");
  assert.strictEqual(r.rtt_ms, 4);
  assert.strictEqual(r.ttfb_ms, 10);
  assert.ok(Math.abs(r.down_mbps - 262144 * 8 / 0.1 / 1e6) < 1e-6, String(r.down_mbps));
  assert.ok(Math.abs(r.up_mbps - 262144 * 8 / 0.05 / 1e6) < 1e-6, String(r.up_mbps));
  assert.strictEqual(r.ok, true);
  assert.deepStrictEqual(io.calls.slice(9, 12), ["/linktest/down?bytes=262144", "/linktest/down?bytes=262144", "/linktest/down?bytes=262144"]);
});

test("measureSelf: a host that sends or counts the wrong number of bytes is not Buriti", async () => {
  await assert.rejects(LT.measureSelf(fakeIO({ downBytes: 1000 })), /err_linktest_notburiti/);
  await assert.rejects(LT.measureSelf(fakeIO({ received: 5 })), /err_linktest_notburiti/);
});

test("the routes the page calls exist in the server and the page is wired", () => {
  const rs = read("src", "linktest.rs");
  for (const p of ["/linktest/ping", "/linktest/down", "/linktest/up", "/linktest/report", "/linktest/reports"]) {
    assert.ok(rs.includes('"' + p + '"'), p + " in src/linktest.rs");
    assert.ok(SRC.includes(p), p + " in web/linktest.js");
  }
  assert.ok(rs.includes("MAX_REPORT_BODY: usize = 1024"));
  assert.ok(rs.includes("MAX_REPORT_RTT_MS: f64 = 60_000.0") && SRC.includes("MAX_RTT = 60000"), "the bounds of the page and the server agree");
  assert.ok(rs.includes("MAX_REPORT_MBPS: f64 = 100_000.0") && SRC.includes("MAX_MBPS = 100000"));
  const lan = read("web", "lan.js");
  assert.ok(/if \(REMOTE\) \{[\s\S]*remoteBox\(\)/.test(lan), "the remote page gets the button");
  assert.ok(!/else \{[^}]*remoteBox/.test(lan.split("if (REMOTE) {")[1].split("} else {")[1] || ""), "the owner's page does not");
  assert.ok(/reportLine\(d, t\)/.test(lan) && /loadReports/.test(lan), "the owner's list shows the reports");
  assert.ok(read("web", "index.html").includes('<script src="/linktest.js"></script>'));
});

test("the button, the window and the texts follow the accessibility rules", () => {
  const box = SRC.slice(SRC.indexOf("function remoteBox"), SRC.indexOf("document.body.append(dlg)"));
  assert.ok(/h\("button", \{ id: "ltself-btn"[^}]*type: "button"/.test(box), "a real <button>");
  assert.ok(box.includes('"data-i18n-aria": "lt_self_btn"'), "label through data-i18n-aria");
  assert.ok(box.includes("announce(t(\"lt_self_running\"))") && box.includes("announce(words.spoken || words.numbers)") && box.includes("announce(msg)"), "status through announce()");
  assert.ok(box.includes('role: "alert"'));
  assert.ok(box.includes('h("dialog"') && box.includes("aria-labelledby"));
  assert.ok(!/innerHTML/.test(SRC), "no HTML strings");
  const keys = new Set([...SRC.matchAll(/"((?:lt_self_|err_linktest_report_)[a-z_]+)"/g)].map((m) => m[1]));
  for (const lv of ["good", "usable", "poor"]) keys.add("lt_self_" + lv);
  // the texts are in web/i18n5.js now (EN); the agent file next to the tree exists only while a round is being written
  let have = {};
  try { have = JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8")); } catch {}
  for (const k of keys) if (!k.startsWith("err_")) assert.ok(k in have || k in EN, "text for " + k);
  for (const k of ["err_linktest_report_bad", "err_linktest_report_device"]) assert.ok(k in have || k in EN, k);
});
