// Tests of the forecast window (web/forecast.js, ROADMAP 95): the pure logic, the texts and the wiring, no browser and no server. The scenarios take the logic
// object, so they also run against copies of the source with a bug planted on purpose. Run: node --test tools/forecast.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const rd = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const SRC = rd("web", "forecast.js");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
function englishKeys() {
  const en = require("./lib-i18n-en").english();
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json"); // before the lead merges the round
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in en)) en[k] = v;
  return en;
}

const info = { id: "1", columns: [{ name: "When", type: "date" }, { name: "Shop", type: "text" }, { name: "Sold", type: "integer" }, { name: "Price", type: "decimal" }] };
const model = { installed: true, installing: false, max_steps: 365 };
// the shape of the answer of src/forecast/api.rs
const answer = () => ({
  column: "Sold", decimals: 1, rule: "season", season: 2, history: [["a", 10], ["b", null], ["c", 12], ["d", null], ["e", 14], ["f", 11]],
  forecast: [{ label: "g", low: -1, mid: 12, high: 15, simple: 14 }, { label: "=h", low: 8.25, mid: 13, high: 20, simple: 11 }],
  check: { model: 2, last: 3, season: 1, verdict: "simple" },
});

function whyScenario(X) {
  assert.deepEqual(X.columnsOf(info).numbers.map((c) => [c.i, c.name]), [[2, "Sold"], [3, "Price"]]);
  assert.deepEqual(X.columnsOf(info).dates.map((c) => c.i), [0]);
  const st = (o) => X.whyNot(Object.assign({ info, model, busy: false, steps: "12", season: "" }, o));
  assert.equal(st({}), "");
  assert.equal(st({ busy: true }), "sheet_why_busy");
  assert.equal(st({ info: null }), "fc_why_table");
  assert.equal(st({ info: { columns: [{ name: "x", type: "text" }] } }), "fc_why_number");
  for (const s of ["", "0", "366", "1.5", "-3", "many"]) assert.equal(st({ steps: s }), "fc_why_steps", s);
  for (const s of ["1", "365", " 7 "]) assert.equal(st({ steps: s }), "", s);
  for (const s of ["1", "x", "2.5"]) assert.equal(st({ season: s }), "fc_why_season", s);
  assert.equal(st({ season: "7" }), "");
  assert.equal(st({ model: null }), "fc_why_loading");
  assert.equal(st({ model: { installed: false, installing: true } }), "fc_why_installing");
  assert.equal(st({ model: { installed: false } }), "fc_why_model");
}
function bodyScenario(X) {
  assert.deepEqual(X.bodyOf({ id: "1", value: "2", date: "0", repeat: "sum", steps: "12", season: " 7 " }), { id: "1", value: 2, steps: 12, date: 0, repeat: "sum", season: 7 });
  assert.deepEqual(X.bodyOf({ id: "1", value: "2", date: "", repeat: "sum", steps: "3", season: "" }), { id: "1", value: 2, steps: 3 }, "without dates nothing can be repeated");
}
function verdictScenario(X) {
  assert.deepEqual(X.verdictOf(answer()), { key: "fc_v_simple", best: 1 });
  assert.deepEqual(X.verdictOf({ rule: "last", check: { verdict: "model", model: 1, last: 3, season: 4 } }), { key: "fc_v_model", best: 3 });
  assert.equal(X.verdictOf({ rule: "last", check: { verdict: "same", last: 3 } }).key, "fc_v_same");
  assert.equal(X.verdictOf({ rule: "last", check: null }).key, "fc_v_none");
}
function chartScenario(X) {
  assert.deepEqual(X.ticks(0, 100), [0, 25, 50, 75, 100]);
  for (const [lo, hi] of [[-3.2, 7.1], [0.001, 0.0042], [5, 5], [0, 0], [-1e6, 3e7], [99.9, 100.1]]) {
    const k = X.ticks(lo, hi);
    assert.ok(k[0] <= lo && k[k.length - 1] >= hi && k.length >= 3 && k.length <= 8, lo + ".." + hi + ": " + k);
    assert.ok(k.every((v, i) => !i || v > k[i - 1]));
  }
  const r = answer(), c = X.chartOf(r);
  assert.equal(c.points.length, 8);
  assert.equal(c.past.split("M").length - 1, 3, "a gap breaks the line: " + c.past);
  assert.equal(c.dots.length, 2, "a value alone between gaps is a dot");
  assert.equal(c.split, c.points[5].x, "the forecast starts at the last known value");
  assert.ok(c.mid.startsWith("M" + c.split + " ") && c.simple.startsWith("M" + c.split + " ") && c.band.endsWith("Z"));
  // everything is inside the drawing: the low line is below zero here
  const ys = [c.past, c.band, c.mid, c.simple].join("").match(/ -?[\d.]+/g).map(Number);
  assert.ok(ys.every((y) => y >= 0 && y <= X.H) && !/NaN|undefined/.test(JSON.stringify(c)), JSON.stringify(ys));
  assert.deepEqual([c.from, c.to], ["a", "=h"]);
  assert.equal(X.nearest(c.points, c.points[6].x + 2).label, "g");
  // a long past is cut, so that the forecast can be seen
  r.history = Array.from({ length: 300 }, (_, i) => [String(i), i]);
  assert.equal(X.chartOf(r).points.length, 62);
  // one value again and again
  r.history = [["a", 5], ["b", 5]]; r.forecast = [{ label: "c", low: 5, mid: 5, high: 5, simple: 5 }];
  assert.ok(!/NaN|Infinity/.test(X.chartOf(r).past + X.chartOf(r).band));
}
function csvScenario(X) {
  const words = { step: "Step", low: "Low", mid: "Middle", high: "High", simple: 'Simple rule: "x", y' };
  const csv = X.csvOf(answer(), words);
  assert.equal(csv.charCodeAt(0), 0xfeff);
  assert.deepEqual(csv.slice(1).split("\r\n"), ['Step,Low,Middle,High,"Simple rule: ""x"", y"', "g,-1.0,12.0,15.0,14.0", "'=h,8.3,13.0,20.0,11.0".replace("8.3", (8.25).toFixed(1)), ""]);
  assert.equal(X.cell("+1+1", true), "'+1+1");
  assert.equal(X.cell("-5", false), "-5", "a negative number stays a number");
  assert.equal(X.codeOf('{"code":"err_fc_repeated","args":[]}'), "err_fc_repeated");
  assert.equal(X.codeOf("plain"), "");
}

test("why the button is off, the request, the verdict, the chart, the file", () => {
  const L = load(SRC);
  for (const s of [whyScenario, bodyScenario, verdictScenario, chartScenario, csvScenario]) s(L);
});

test("planted bugs are caught", () => {
  const plants = [
    ['c.type === "integer" || c.type === "decimal"', 'c.type === "integer"', whyScenario],
    ["+x >= min && +x <= max", "+x >= min", whyScenario],
    ['if (st.model.installing) return "fc_why_installing";', "", whyScenario],
    ["b.date = Number(f.date); if (f.repeat) b.repeat = f.repeat; }", "b.date = Number(f.date); } if (f.repeat) b.repeat = f.repeat;", bodyScenario],
    ['res.rule === "season" ? c.season : c.last', "c.last", verdictScenario],
    ['simple: "fc_v_simple"', 'simple: "fc_v_model"', verdictScenario],
    ["[f.low, f.mid, f.high, f.simple]", "[f.mid]", chartScenario],
    ["if (p[1] == null) { open = false; return; }", "if (p[1] == null) return;", chartScenario],
    ["res.history.slice(-Math.max(60, 3 * res.forecast.length))", "res.history", chartScenario],
    ["i < past.length - 1) dots", "false) dots", chartScenario],
    ['if (isText && /^[=+\\-@\\t\\r]/.test(s)) s = "\'" + s;', "", csvScenario],
    ["if (isText && /^", "if (/^", csvScenario],
    ['"\\ufeff" + rows', "rows", csvScenario],
  ];
  for (const [from, to, scenario] of plants) {
    assert.equal(SRC.split(from).length, 2, "the plant finds its line: " + from);
    assert.throws(() => scenario(load(SRC.replace(from, () => to))), undefined, "not caught: " + to);
  }
});

test("every text exists in English, with the same marks as the code", () => {
  const en = englishKeys(), used = new Set();
  for (const m of (SRC + rd("web", "sheets.js")).matchAll(/"(fc_[a-z_]+)"/g)) used.add(m[1]);
  for (const u of ["row", "day", "business", "week", "month", "year"]) { used.add("fc_u_" + u); assert.ok(rd("src", "forecast", "series.rs").includes('("' + u + '"'), u); }
  for (const u of ["you", "calendar", "found"]) { used.add("fc_season_" + u); assert.ok(rd("src", "forecast", "api.rs").includes('"' + u + '"'), u); }
  used.delete("fc_u_"); used.delete("fc_season_");
  assert.ok(used.size > 60, "the scan found the keys: " + used.size);
  for (const k of used) assert.ok(en[k], "no English text: " + k);
  for (const k of Object.keys(en)) if (k.startsWith("fc_")) assert.ok(used.has(k), "a text nobody shows: " + k);
  assert.match(en.fc_promise, /not a promise/);
  assert.match(en.fc_v_simple, /simple rule is better/);
  assert.match(en.fc_check_how, /luck/);
  const rust = ["series.rs", "api.rs"].map((f) => rd("src", "forecast", f)).join("");
  const codes = new Set([...rust.matchAll(/"(err_fc_[a-z_]+)"/g)].map((m) => m[1]));
  assert.ok(codes.size >= 10);
  for (const c of codes) assert.ok(en[c], "no English text: " + c);
});

test("the wiring: script, route, development list, network class, button", () => {
  const index = rd("web", "index.html"), server = rd("src", "server.rs"), sheets = rd("web", "sheets.js");
  assert.ok(index.indexOf('<script src="/forecast.js"></script>') > index.indexOf('<script src="/sheets.js"></script>') && index.includes("forecastRelang()"));
  assert.ok(server.includes('.route("/forecast.js"') && server.includes("crate::forecast::api::routes()") && rd("src", "webdev.rs").includes('"forecast.js"'));
  assert.ok(rd("src", "lan.rs").includes('("/api/forecast", OWNER)') && rd("src", "main.rs").includes("mod forecast;"));
  assert.ok(sheets.includes("window.forecastOpen(S.info)"));
  for (const r of ["model", "download", "delete", "run"]) assert.ok(SRC.includes('"/forecast/' + r + '"') && rd("src", "forecast", "api.rs").includes('"/forecast/' + r + '"'), r);
});

test("the page rules: no section, no HTML from text, the promise and the table are always there", () => {
  assert.ok(!/<section|h\("section"/.test(SRC) && !/innerHTML|insertAdjacentHTML/.test(SRC));
  assert.ok(SRC.includes('role: "img", "aria-label": label') && SRC.includes('T("fc_promise")') && SRC.includes('h("table"'));
  assert.ok(/#fcdlg \.fc-simple \{[^}]*stroke-dasharray/.test(SRC), "the simple rule is not told by colour alone");
});
