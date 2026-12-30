// Tests of the hardware health part of the page (web/health.js) and of its wiring: no browser, no server. The answers of GET /api/health and of
// GET /api/health/last are made here. Not proven here: how it looks, the focus order, a screen reader, a real phone.
// Run: node --test tools/health-screen.test.js      (before the new English texts are in web/i18n5.js: BURITI_EXTRA_EN=<file with {"key": "text"}>)
// Planted bugs: BURITI_PLANT_A72_HLSCREEN=<n> changes the source before it is loaded; the tests must fail.
//   1 a value that is not available is left out   2 a restarted computer is told as a closed program   3 the copy button copies nothing
//   4 the card stays after "Do not show again"   5 the switch of the recorder sends the opposite   6 a missing answer of the system reads as "no stop"
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { english } = require("./lib-i18n-en");

const ROOT = path.join(__dirname, "..");
const rd = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split(String.fromCharCode(13, 10)).join("\n");
const PLANT = Number(process.env.BURITI_PLANT_A72_HLSCREEN || 0);
function planted(n, src, from, to) {
  if (PLANT !== n) return src;
  assert.ok(src.includes(from), "plant " + n + ": text not found");
  return src.replace(from, to);
}
let SRC = rd("web", "health.js");
SRC = planted(1, SRC, "...rows.map((x)", '...rows.filter((x) => !("na" in x)).map((x)');
SRC = planted(2, SRC, 'i.kind === "restarted"', 'i.kind !== "restarted"');
SRC = planted(3, SRC, 'io.copy(S.data.text || "")', 'io.copy("")');
SRC = planted(4, SRC, "if (j) S.incident = null;", "");
SRC = planted(5, SRC, "{ on: !!on }, ()", "{ on: !on }, ()");
SRC = planted(6, SRC, "confirmed === false", "confirmed !== true");
const INDEX = rd("web", "index.html");
const EN = english();
if (process.env.BURITI_EXTRA_EN) Object.assign(EN, JSON.parse(fs.readFileSync(process.env.BURITI_EXTRA_EN, "utf8")));
const X = (() => { const m = { exports: {} }; new Function("module", SRC)(m); return m.exports; })();
const t = (k) => (k in EN ? EN[k] : "<" + k + ">");
const h = (tag, props, ...kids) => ({ tag, props: props || {}, kids: kids.flat() });
const textOf = (n) => (typeof n === "string" ? n : n.kids.map(textOf).join(" | "));

// the keys and the codes, read from the Rust source, so that a new one without a text fails here
const list = (file, name) => { const s = rd("src", "health", file); const at = s.indexOf(name); assert.ok(at >= 0, name); const a = s.indexOf("[", s.indexOf("=", at)); return [...s.slice(a, s.indexOf("]", a)).matchAll(/"([a-z_0-9]+)"/g)].map((m) => m[1]); };
const READING = list("reading.rs", "pub const KEYS"), INFO = list("info.rs", "pub const KEYS"), CODES = list("findings.rs", "pub const CODES"), STAGES = list("recorder.rs", "pub const STAGES");
const REASONS = [...rd("src", "health", "value.rs").matchAll(/pub const [A-Z_]+: &str = "([a-z_]+)"/g)].map((m) => m[1]);

const DATA = () => ({ on: true, gentle: false, pending: false, text: "Buriti hardware report\n- cpu: Some CPU\n", findings: [{ code: "mem_low", n: "512" }],
  info: [{ k: "cpu", v: "Some CPU" }, { k: "gpu", na: "not_reported" }], reading: [{ k: "mem_free_mb", v: 512 }, { k: "temp_c", na: "needs_admin" }, { k: "on_battery", v: false }, { k: "heat", v: "serious" }],
  log: { days: 30, shutdowns: { v: 3 }, disk: { na: "needs_admin" }, times: [] } });
const INCIDENT = () => ({ id: "ab", kind: "restarted", at: 1800000000, readings: 9, work: [{ stage: "prompt", engine: "own", model: "qwen2.5-0.5b", mb: 400, threads: 0, gpu: false, secs: 20 }], read: { mem_free_mb: 300, temp_c: 97, on_battery: true } });

function rig({ data = DATA(), incident = INCIDENT(), confirmed = null, fail = false } = {}) {
  const calls = [], said = [];
  const H = X.createHealth({ t, announce: (s) => said.push(s),
    api: async (p) => { calls.push(["GET", p]); if (fail) throw new Error("x"); return { json: async () => (p === "/health" ? data : { incident, confirmed }) }; },
    post: async (p, b) => { calls.push(["POST", p, b]); if (fail) throw new Error("x"); return { json: async () => ({ on: b.on, gentle: b.on, reloaded: !!b.reload }) }; },
    copy: async (s) => { calls.push(["COPY", s]); } });
  return { H, calls, said };
}

test("every key, code, stage and reason of the program has an English text, and so has everything the page asks for", () => {
  assert.ok(READING.length > 15 && INFO.length > 10 && CODES.length > 10 && STAGES.length === 9 && REASONS.length === 7, "the lists were read from the source");
  const want = [...READING.map((k) => "hl_r_" + k), ...INFO.map((k) => "hl_i_" + k), ...CODES.map((k) => "hl_f_" + k), ...STAGES.map((k) => "hl_s_" + k), ...REASONS.map((k) => "hl_na_" + k), ...X.WORDS.map((k) => "hl_w_" + k), "hl_l_shutdowns", "hl_l_disk", "err_hl_owner", "help_f_health"];
  for (const m of SRC.matchAll(/"(hl_[a-z0-9_]*[a-z0-9])"/g)) want.push(m[1]);
  for (const m of INDEX.matchAll(/data-i18n(?:-aria)?="(hl_[a-z0-9_]+)"/g)) want.push(m[1]);
  assert.deepEqual([...new Set(want)].filter((k) => !EN[k]), [], "texts without an English entry (see BURITI_EXTRA_EN)");
  for (const c of CODES) assert.equal(/\{n\}/.test(EN["hl_f_" + c]), !["heat", "mem_pressure", "battery"].includes(c), "the number of " + c);
});

test("what a system does not give is shown, with the reason", () => {
  const all = X.render(DATA(), h, t, "en").map(textOf).join(" || ");
  assert.ok(all.includes("Processor temperature | not available: only an administrator can read it"), all);
  assert.ok(all.includes("Graphics card | not available: this computer does not report it"));
  assert.ok(all.includes("Free memory | 512 MB") && all.includes("Running on battery | no") && all.includes("hot, slowing down"));
  assert.ok(all.includes("Unexpected stops of the computer | 3") && all.includes("Memory is nearly full: 512 MB free."));
  const quiet = X.render({ ...DATA(), findings: [], log: null }, h, t, "en").map(textOf).join(" || ");
  assert.ok(quiet.includes("Nothing unusual was read.") && quiet.includes("Unexpected stops of the computer | not available: still reading"));
});

test("the card says what was running and does not say more than the system does", () => {
  const i = INCIDENT();
  assert.equal(X.title(i, t), EN.hl_card_restarted);
  assert.equal(X.title({ ...i, kind: "killed" }, t), EN.hl_card_killed);
  const s = X.story(i, null, t, "en").join(" ");
  assert.ok(s.includes("reading the text") && s.includes("qwen2.5-0.5b") && s.includes("400 MB") && s.includes("Free memory: 300 MB") && s.includes("97 °C"), s);
  assert.ok(!s.includes(EN.hl_card_sure) && !s.includes(EN.hl_card_not_sure), "the system did not answer: nothing about it");
  assert.ok(X.story(i, true, t, "en").includes(EN.hl_card_sure) && X.story(i, false, t, "en").includes(EN.hl_card_not_sure));
  assert.ok(X.story({ ...i, work: [{ ...i.work[0], model: "", threads: 2 }] }, null, t, "en")[0].includes(EN.hl_card_model));
});

test("the buttons: copy, fewer threads, dismiss, the switches; a failure is said and changes nothing", async () => {
  const a = rig();
  assert.ok(await a.H.last());
  assert.equal(await a.H.copy(), true); // from the card, with nothing loaded yet
  assert.deepEqual(a.calls.at(-1), ["COPY", DATA().text]);
  await a.H.gentle(true, true);
  assert.deepEqual(a.calls.at(-1), ["POST", "/health/gentle", { on: true, reload: true }]);
  assert.equal(a.said.at(-1), EN.hl_gentle_now);
  assert.equal(a.H.S.data.gentle, true);
  await a.H.recorder(false);
  assert.deepEqual(a.calls.at(-1), ["POST", "/health/recorder", { on: false }]);
  assert.equal(a.H.S.data.on, false);
  await a.H.dismiss();
  assert.deepEqual(a.calls.at(-1), ["POST", "/health/dismiss", {}]);
  assert.equal(a.H.S.incident, null);
  const b = rig({ fail: true });
  assert.equal(await b.H.last(), null, "a device of the network is refused: no card, no message");
  assert.deepEqual(b.said, []);
  assert.equal(await b.H.copy(), false);
  assert.equal(await b.H.gentle(true), null);
  assert.equal(b.said.at(-1), EN.hl_err);
});

test("the wiring and the rules of the page", () => {
  const d = INDEX.slice(INDEX.indexOf('<dialog id="rldlg"'), INDEX.indexOf("</dialog>", INDEX.indexOf('<dialog id="rldlg"')));
  assert.ok(/<div id="hl-box" role="group" aria-labelledby="hl-title">/.test(d), "inside the run log window");
  const card = INDEX.slice(INDEX.indexOf('id="hl-card"') - 20, INDEX.indexOf("<!-- CHAT -->"));
  assert.ok(/id="hl-card" role="region" aria-labelledby="hl-card-title" hidden/.test(card), "hidden until there is something to say");
  for (const part of [d, card]) assert.ok(!/<section|<div[^>]*onclick/.test(part));
  for (const id of ["hl-refresh", "hl-copy", "hl-card-copy", "hl-card-gentle", "hl-card-dismiss"]) assert.ok(new RegExp('<button class="[^"]+" type="button" id="' + id + '" data-i18n="').test(INDEX), id);
  for (const id of ["hl-rec", "hl-gentle"]) assert.ok(new RegExp('<label class="row" for="' + id + '"><input type="checkbox" id="' + id + '" role="switch" aria-describedby="' + id + '-hint">').test(d), id);
  assert.ok(INDEX.includes('<script src="/health.js"></script>') && INDEX.indexOf('src="/health.js"') > INDEX.indexOf('src="/runlog.js"'));
  assert.ok(!/innerHTML|insertAdjacentHTML|setInterval/.test(SRC));
  assert.ok(rd("src", "server.rs").includes('.route("/health.js", get(|| async { js(web!("health.js")) }))') && /"health\.js"/.test(rd("src", "webdev.rs")));
  assert.ok(/\("\/api\/health", OWNER\)/.test(rd("src", "lan.rs")), "owner only");
});
