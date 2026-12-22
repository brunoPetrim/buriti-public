// Tests of the run log window (web/runlog.js) and of its wiring: no browser, no server. The logic (createLog) runs with a fake answer of
// GET /api/runlog and fake io; the scenarios take the logic object, so they also run against a MUTATED copy of the source with a bug planted on
// purpose; each planted bug must make its scenario fail. Also: every text the window asks for exists in English (the app's own table), the combo
// values equal the route's, the page rules (button, dialog, no <section>, script registered) and the privacy rule (no content shown or sent).
// Run: node --test tools/runlog-screen.test.js
// Planted bugs: BURITI_PLANT_RLSCREEN=<n> changes the source before it is loaded (always off in the program); the tests must fail.
//   1 the delete skips the confirm   2 "all" sends "24h"   3 the median ignores the filters (uses every row)   4 a row shows the model path field
//   5 the switch does not save   6 Load more pages from the newest   7 24h counts the older side
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { english } = require("./lib-i18n-en");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const rd = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const PLANT = Number(process.env.BURITI_PLANT_RLSCREEN || 0);
function planted(n, src, from, to) {
  if (PLANT !== n) return src;
  assert.ok(src.includes(from), "plant " + n + ": text not found");
  return src.replace(from, to);
}
let SRC = rd("web", "runlog.js");
SRC = planted(1, SRC, "if (!io.confirm(text)) return null;", "");
SRC = planted(2, SRC, 'io.post("/runlog/clear", { range })', 'io.post("/runlog/clear", { range: "24h" })');
SRC = planted(3, SRC, "const r = rows();\n      let empty", "const r = S.entries;\n      let empty");
SRC = planted(4, SRC, "String(e.model || \"-\")", "String(e.model || e.path || \"-\")");
SRC = planted(5, SRC, "try { await io.putSetting(!!on); }", "try { await 0; }");
SRC = planted(6, SRC, "append && S.entries.length ? Math.min", "false && S.entries.length ? Math.min");
SRC = planted(7, SRC, "e.ts > cut)", "e.ts < cut)");
const INDEX = rd("web", "index.html");
const REPORT = rd("web", "report.js");
const EN = english();

const X = (() => { const m = { exports: {} }; new Function("module", SRC)(m); return m.exports; })();

// fake element builder: a tree of plain objects with the little API the table code uses
function h(tag, props = {}, ...kids) {
  const n = { tag, props: { ...props }, kids: kids.flat().filter((k) => k != null && k !== false), hidden: "hidden" in props };
  n.setAttribute = (k, v) => { n.props[k] = v; };
  n.getAttribute = (k) => (k in n.props ? n.props[k] : null);
  if (typeof props.onclick === "function") n.onclick = props.onclick;
  return n;
}
const walk = (n, out = []) => { if (typeof n === "object") { out.push(n); n.kids.forEach((k) => walk(k, out)); } return out; };
const textOf = (n) => (typeof n === "string" ? n : n.kids.map(textOf).join(" "));
const t = (k) => (k in EN ? EN[k] : "<" + k + ">");

const NOW = 1_800_000_000;
const E = (o) => Object.assign({ ts: NOW - 100, source: "chat", kind: "text", route: "chat", model: "qwen.gguf", model_id: "qwen2.5-0.5b", engine: "own", processor: "cpu", prompt_tokens: 10, output_tokens: 20, first_ms: 300, tps: 12.5, total_ms: 2500, ctx: 4096, extra: {}, outcome: "ok", error_code: "", machine: { ram_total_mb: 16000, ram_used_mb: 9000, ram_free_mb: 7000, swap_used_mb: 10, cpu_load_pct: 40, cpu_mhz: 2400, app_rss_mb: 800, on_battery: false } }, o);
const ROWS = [
  E({ ts: NOW - 10, tps: 10 }),
  E({ ts: NOW - 3600, source: "code", tps: 20, model: "llama.gguf", model_id: "" }),
  E({ ts: NOW - 3 * 86400, kind: "image", tps: null, outcome: "error", error_code: "err_out_of_memory", extra: { steps: 4, width: 512, height: 512 } }),
  E({ ts: NOW - 20 * 86400, source: "cli", tps: 30 }),
  E({ ts: NOW - 60 * 86400, source: "network", tps: 40, outcome: "cancelled" }),
];

function rig(over = {}, mod = X) {
  const calls = [], said = [];
  const st = { enabled: true, entries: ROWS, more: false, ...over.answer };
  const io = {
    t, announce: (s) => said.push(s), now: () => NOW,
    api: async (p) => { calls.push(["GET", p]); if (over.fail) throw new Error("x"); return { json: async () => ({ enabled: st.enabled, entries: st.entries, more: st.more, total_files_bytes: 2048, dropped: 0, write_errors: 0 }) }; },
    post: async (p, body) => { calls.push(["POST", p, body]); return { json: async () => ({ removed: 3 }) }; },
    putSetting: async (on) => { calls.push(["SET", on]); },
    confirm: (m) => { calls.push(["CONFIRM", m]); return over.confirm !== false; },
    copy: async (s) => { calls.push(["COPY", s]); },
    toast: (m) => { calls.push(["TOAST", m]); },
  };
  return { L: mod.createLog(io), calls, said, st };
}

// ------------------------------------------------------------------------------------------------ scenarios
async function deleteScenario(X2) {
  const mk = (confirmAnswer) => { return rig({ confirm: confirmAnswer }, X2); };
  let r = mk(true);
  await r.L.load(false);
  // the combo values are exactly the four of the route
  assert.deepEqual(X2.RANGES, ["24h", "week", "month", "all"]);
  assert.equal(await r.L.clear("24h"), 3);
  assert.ok(r.calls.some((c) => c[0] === "CONFIRM"), "a delete asks first");
  assert.deepEqual(r.calls.find((c) => c[0] === "POST"), ["POST", "/runlog/clear", { range: "24h" }]);
  assert.ok(/2 log entries/.test(r.calls.find((c) => c[0] === "CONFIRM")[1]), "the confirm says how many entries (2 are newer than 24 hours): " + r.calls.find((c) => c[0] === "CONFIRM")[1]);
  assert.ok(r.said.some((s) => /Deleted 3/.test(s)), "the result is announced");
  // "all" says it plainly and sends "all"
  r = mk(true); await r.L.load(false);
  await r.L.clear("all");
  assert.deepEqual(r.calls.find((c) => c[0] === "POST"), ["POST", "/runlog/clear", { range: "all" }]);
  assert.ok(/whole history/.test(r.calls.find((c) => c[0] === "CONFIRM")[1]));
  // the week and the month counts
  r = mk(true); await r.L.load(false); await r.L.clear("week");
  assert.ok(/3 log entries/.test(r.calls.find((c) => c[0] === "CONFIRM")[1]));
  r = mk(true); await r.L.load(false); await r.L.clear("month");
  assert.ok(/4 log entries/.test(r.calls.find((c) => c[0] === "CONFIRM")[1]));
  // a "no" sends nothing
  r = mk(false); await r.L.load(false);
  assert.equal(await r.L.clear("all"), null);
  assert.ok(!r.calls.some((c) => c[0] === "POST"), "nothing is sent when the user says no");
  // a value that is not a range never reaches the route
  r = mk(true); await r.L.load(false);
  assert.equal(await r.L.clear("year"), null);
  assert.ok(!r.calls.some((c) => c[0] === "POST"));
  // more rows than loaded: "at least"
  r = rig({ answer: { more: true } }, X2); await r.L.load(false); await r.L.clear("week");
  assert.ok(/At least 3/.test(r.calls.find((c) => c[0] === "CONFIRM")[1]));
}

async function viewScenario() {
  const r = rig();
  await r.L.load(false);
  assert.equal(r.L.view().rows.length, 5);
  assert.equal(r.L.view().median, 25, "median of 10, 20, 30, 40");
  r.L.S.filters.source = "code";
  assert.equal(r.L.view().rows.length, 1);
  assert.equal(r.L.view().median, 20, "the median follows the filters");
  r.L.S.filters.source = ""; r.L.S.filters.outcome = "error";
  assert.equal(r.L.view().median, null, "no speed figure: no median, not zero");
  r.L.S.filters.outcome = ""; r.L.S.filters.text = "LLAMA";
  assert.equal(r.L.view().rows.length, 1, "the model text matches the file name in any case");
  r.L.S.filters.text = "qwen2.5";
  assert.equal(r.L.view().rows.length, 4, "...and the catalog id");
  r.L.S.filters.text = "zzz";
  assert.equal(r.L.view().empty, "rl_empty_filter");
}

async function emptyScenario() {
  let r = rig({ answer: { enabled: false, entries: [] } });
  await r.L.load(false);
  assert.equal(r.L.view().empty, "rl_empty_off", "off and empty says how to turn it on");
  r = rig({ answer: { enabled: true, entries: [] } });
  await r.L.load(false);
  assert.equal(r.L.view().empty, "rl_empty_on");
  r = rig({ fail: true });
  assert.equal(await r.L.load(false), false);
  assert.equal(r.L.S.err, t("rl_error"), "a refused read shows the error line");
}

async function switchScenario() {
  const r = rig({ answer: { enabled: false, entries: [] } });
  await r.L.load(false);
  assert.equal(r.L.S.enabled, false);
  r.st.enabled = true;
  assert.equal(await r.L.setEnabled(true), true);
  assert.ok(r.calls.some((c) => c[0] === "SET" && c[1] === true), "the switch saves the setting run_log");
  assert.ok(r.calls.filter((c) => c[0] === "GET").length >= 2, "the list is read again after the switch");
  assert.ok(r.said.some((s) => /turned on/.test(s)));
}

async function pagingScenario() {
  const r = rig({ answer: { more: true, entries: ROWS.slice(0, 2) } });
  await r.L.load(false);
  assert.equal(r.calls[0][1], "/runlog?limit=200");
  r.st.entries = ROWS.slice(1, 4); // the page overlaps by one row (same second): no duplicate
  await r.L.load(true);
  assert.equal(r.calls[1][1], "/runlog?limit=200&before=" + (ROWS[1].ts + 1), "pages backwards from the oldest loaded row");
  assert.equal(r.L.S.entries.length, 4, "the overlapping row is not repeated");
  assert.equal(r.L.S.entries[0].ts, ROWS[0].ts, "newest stays first");
}

test("the delete combo: the four values, the confirm with the count, 'all' said plainly, a no sends nothing", () => deleteScenario(X));
test("the table rows, the filters and the median of the filtered rows", () => viewScenario());
test("empty states and a refused read", () => emptyScenario());
test("the switch posts the setting and reads again", () => switchScenario());
test("Load more pages backwards without repeating a row", () => pagingScenario());

test("the table: caption, header cells, a button per row that opens the detail without re-rendering", () => {
  const copied = [];
  const tbl = X.renderTable(ROWS, h, t, "en", { icon: () => "ICON", copy: (e) => copied.push(e) });
  const all = walk(tbl);
  assert.equal(all.filter((n) => n.tag === "caption").length, 1);
  assert.equal(all.filter((n) => n.tag === "th" && n.props.scope === "col").length, X.COLS.length);
  const btns = all.filter((n) => n.tag === "button" && n.props["aria-controls"]);
  assert.equal(btns.length, ROWS.length);
  // one copy button per row: an icon, a tooltip and a label that names the row; a click hands over exactly that row
  const cps = all.filter((n) => n.tag === "button" && /rl-copy1/.test(n.props.class || ""));
  assert.equal(cps.length, ROWS.length);
  assert.ok(cps.every((b) => b.props.type === "button" && b.props["data-rl-tip"] === t("rl_copy_row") && b.props.title === undefined && /: /.test(b.props["aria-label"])));
  cps[3].onclick();
  assert.deepEqual(copied, [ROWS[3]], "the click copies that row and no other");
  assert.ok(btns.every((b) => b.props["aria-expanded"] === "false" && b.props["aria-controls"] && b.props.type === "button"));
  const det = all.find((n) => n.props.id === btns[2].props["aria-controls"]);
  assert.equal(det.hidden, true);
  btns[2].onclick();
  assert.equal(btns[2].props["aria-expanded"], "true");
  assert.equal(det.hidden, false);
  assert.ok(/Memory in use: 9,000 of 16,000 MB/.test(textOf(det)), textOf(det));
  assert.ok(/Error code: err_out_of_memory/.test(textOf(det)));
  assert.ok(/steps 4/.test(textOf(det)), "the extra numbers are shown");
  btns[2].onclick();
  assert.equal(det.hidden, true);
  const row0 = textOf(tbl);
  assert.ok(row0.includes("qwen.gguf") && row0.includes("10"), "model name and speed");
  assert.ok(all.some((n) => n.tag === "td" && n.props.title === "qwen2.5-0.5b"), "the catalog id is in the tooltip of the model cell");
});

test("copy one row: exactly that run as pretty JSON, and the window says so", async () => {
  const r = rig();
  await r.L.load(false);
  const e = r.L.rows()[1];
  await r.L.copyOne(e);
  const c = r.calls.find((x) => x[0] === "COPY");
  assert.deepEqual(JSON.parse(c[1]), e);
  assert.ok(/\n  "/.test(c[1]), "pretty printed");
  assert.ok(r.said.some((s) => /^Copied!$/.test(s)));
  assert.ok(r.calls.some((x) => x[0] === "TOAST" && x[1] === "Copied!"), "the toast shows the same short text");
});

test("copy as JSON copies exactly the filtered rows", async () => {
  const r = rig();
  await r.L.load(false);
  r.L.S.filters.source = "code";
  assert.equal(await r.L.copyJson(), 1);
  const c = r.calls.find((x) => x[0] === "COPY");
  assert.equal(JSON.parse(c[1]).length, 1);
  assert.ok(r.said.some((s) => /Copied 1 entries/.test(s)));
  assert.ok(r.calls.some((x) => x[0] === "TOAST" && /Copied 1 entries/.test(x[1])), "the toast is shown for the whole copy too");
});

test("privacy: nothing but the fields of the contract is shown (a hostile field is never printed)", () => {
  const hostile = E({ model: "", prompt: "SECRET PROMPT", answer: "SECRET ANSWER", path: ["C:", "Users", "x", "m.gguf"].join("\\"), text: "SECRET" });
  const tbl = X.renderTable([hostile], h, t, "en");
  assert.ok(!/SECRET/.test(textOf(tbl)) && !textOf(tbl).includes(["C:", "Users"].join("\\")), textOf(tbl));
  assert.ok(!/\b(prompt|answer|content|messages)\b/i.test(SRC.replace(/\/\/.*$/gm, "")), "the script never names a content field");
});

test("pure helpers", () => {
  assert.equal(X.median([1, 3, 2]), 2);
  assert.equal(X.median([1, 2, 3, 4]), 2.5);
  assert.equal(X.median([null, "x"]), null);
  assert.equal(X.dur(null, "en"), "-", "an unknown time is never shown as zero");
  assert.equal(X.dur(250, "en"), "250 ms");
  assert.equal(X.dur(2500, "en"), "2.5 s");
  assert.equal(X.sparkPoints([1], 100, 20), "");
  assert.equal(X.sparkPoints([1, 3], 100, 20).split(" ").length, 2);
  assert.deepEqual(X.mergeEntries([{ a: 1 }], [{ a: 1 }, { a: 2 }]), [{ a: 1 }, { a: 2 }]);
});

// ------------------------------------------------------------------------------------------------ the wiring and the rules of the page
test("every text the window asks for exists in English, and the page rules hold", () => {
  const keys = new Set();
  for (const m of SRC.matchAll(/\bt\("(rl_[a-z0-9_]+)"\)/g)) keys.add(m[1]);
  for (const m of SRC.matchAll(/"(rl_[a-z0-9_]+)"/g)) keys.add(m[1]);
  for (const m of (INDEX + REPORT).matchAll(/data-i18n(?:-aria)?="(rl_[a-z0-9_]+)"|"(rl_report_include)"/g)) keys.add(m[1] || m[2]);
  for (const w of ["src", "kind", "out"]) { for (const v of { src: X.SOURCES, kind: X.KINDS, out: X.OUTCOMES }[w]) keys.add("rl_" + w + "_" + v); }
  for (const c of X.COLS) keys.add("rl_col_" + c);
  for (const r of X.RANGES) keys.add("rl_rng_" + r);
  keys.delete("rl_"); // a prefix used to build the others
  const missing = [...keys].filter((k) => !(k in EN) && !/^rl_(src|kind|out|col|rng)_$/.test(k));
  assert.deepEqual(missing, [], "texts without an English entry");
});

test("the page: a button at the top of Settings, a wide modal dialog, the combo values, no section inside, buttons only", () => {
  const cfg = INDEX.slice(INDEX.indexOf('<section id="s-cfg"'), INDEX.indexOf("</section>", INDEX.indexOf('<section id="s-cfg"')));
  assert.ok(/<button[^>]*id="rl-open"[^>]*aria-haspopup="dialog"[^>]*data-i18n="rl_open"/.test(cfg), "the button is in the Settings screen");
  assert.ok(cfg.indexOf('id="rl-open"') < cfg.indexOf('id="sys"'), "and it comes first (top right by CSS)");
  assert.ok(/\.rl-top \{[^}]*justify-content:flex-end/.test(INDEX));
  const d = INDEX.slice(INDEX.indexOf('<dialog id="rldlg"'), INDEX.indexOf("</dialog>", INDEX.indexOf('<dialog id="rldlg"')));
  assert.ok(d.includes('aria-labelledby="rl-title"') && d.includes('id="rl-title" tabindex="-1"'));
  assert.ok(!/<section/.test(d), "no <section> inside a screen or dialog");
  assert.ok(!/<div[^>]*onclick/.test(d));
  assert.ok(/#rldlg \{ width:min\(1180px/.test(INDEX), "wide dialog");
  assert.deepEqual([...d.matchAll(/<select id="rl-range">(.*?)<\/select>/g)][0][1].match(/value="([^"]+)"/g), X.RANGES.map((v) => 'value="' + v + '"'), "the combo values are the route's");
  assert.ok(/<input type="checkbox" id="rl-sw" role="switch"/.test(d), "the switch");
  assert.ok(/h\("caption"/.test(SRC) && /role="region" tabindex="0"/.test(d), "table caption and a focusable scroll region");
  assert.ok(/for \(const id of \[[^\]]*"rldlg"\]\) addCloseX/.test(INDEX), "the X close button every window has");
  assert.ok(INDEX.includes('<script src="/runlog.js"></script>'));
  // no clock repaints the table; the only timer is the one that hides the toast
  assert.ok(!/setInterval/.test(SRC), "no interval: the table is not re-rendered on a clock");
  assert.equal((SRC.match(/setTimeout/g) || []).length, 1, "one timeout only: the toast");
  assert.ok(/toastTimer = setTimeout\(\(\) => \{ el\.hidden = true; \}, 2200\)/.test(SRC), "and it only hides the toast");
  assert.ok(!/innerHTML|insertAdjacentHTML/.test(SRC), "no HTML built from text");
});

test("the script is registered in the server and in the development list", () => {
  const server = rd("src", "server.rs"), dev = rd("src", "webdev.rs");
  assert.ok(server.includes('.route("/runlog.js", get(|| async { js(web!("runlog.js")) }))'));
  assert.ok(/"runlog\.js"/.test(dev));
});

test("the report dialog: the box is hidden until the log is on and not empty, unticked by default, and sends include_runlog", () => {
  assert.ok(/id: "rp-runlog-l", for: "rp-i-runlog", hidden: ""/.test(REPORT), "hidden by default");
  assert.ok(/type: "checkbox", id: "rp-i-runlog" \}/.test(REPORT) && !/id: "rp-i-runlog"[^)]*checked/.test(REPORT), "not ticked by default");
  assert.ok(/j\.enabled && Array\.isArray\(j\.entries\) && j\.entries\.length/.test(REPORT), "shown only when on and not empty");
  assert.ok(/include_runlog: !val\("rp-runlog-l"\)\.hidden && val\("rp-i-runlog"\)\.checked/.test(REPORT), "sent only when visible and ticked");
  assert.ok(/#rpdlg label\.rp-l\[hidden\] \{ display:none/.test(REPORT), "the hidden attribute is not overridden by the label style");
});

test("this test has teeth: with a bug planted the scenarios fail (checked only when no plant is active)", async () => {
  if (PLANT) return;
  const bad = (from, to) => { const m = { exports: {} }; assert.ok(SRC.includes(from)); new Function("module", SRC.replace(from, to))(m); return m.exports; };
  await assert.rejects(deleteScenario(bad("if (!io.confirm(text)) return null;", "")));
  await assert.rejects(deleteScenario(bad('io.post("/runlog/clear", { range })', 'io.post("/runlog/clear", { range: "24h" })')));
  await assert.rejects(deleteScenario(bad("e.ts > cut)", "e.ts < cut)")));
});
