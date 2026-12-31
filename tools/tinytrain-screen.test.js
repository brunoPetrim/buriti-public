// Tests of the card "Train a tiny model from zero" (web/tinytrain.js) and of its wiring: no browser, no program. The controller of the page is driven
// against a FAKE server written here; the names of its routes, of the fields of a run and of the start request are READ from src/tinytrain/api.rs and
// compared, so the page and the program cannot drift apart in silence (0.9.7: a screen sent `chat_ids` and the server read `ids`).
// Not proven here: how it looks, the focus order, a screen reader, a real phone, the real program.
// Run: node --test tools/tinytrain-screen.test.js   (before the new English texts are in web/i18n5.js: BURITI_EXTRA_EN=<file with {"key": "text"}>)
// Planted bugs: BURITI_PLANT_A72_TSSCREEN=<n> changes the source before it is loaded; the tests must fail.
//   1 the start request names the text `text`, not `file`   2 the end of a run is announced again at every poll   3 the curve is drawn upside down
//   4 Start is offered while a training runs   5 "Show in folder" sends no id   6 a new step does not change what is painted
//   7 the estimate forgets the number of steps   8 Pause asks the server to stop and discard
//   9 a run found on disk after a restart (interrupted) cannot be continued from the page   10 the number of damaged saved trainings is not taken
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const { english } = require("./lib-i18n-en");

const ROOT = path.join(__dirname, "..");
const rd = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split(String.fromCharCode(13, 10)).join("\n");
const PLANT = Number(process.env.BURITI_PLANT_A72_TSSCREEN || 0);
function planted(n, src, from, to) {
  if (PLANT !== n) return src;
  assert.ok(src.includes(from), "plant " + n + ": text not found");
  return src.replace(from, to);
}
let SRC = rd("web", "tinytrain.js");
SRC = planted(1, SRC, "return { file: st.file, size:", "return { text: st.file, size:");
SRC = planted(2, SRC, "if (prev.status === next.status) return null;", "");
SRC = planted(3, SRC, "((y1 - l) / (y1 - y0))", "((l - y0) / (y1 - y0))");
SRC = planted(4, SRC, 'if (st.busy) return { key: "tt_why_busy", vars: {} };', "");
SRC = planted(5, SRC, 'io.post("/tinytrain/reveal", { id })', 'io.post("/tinytrain/reveal", {})');
SRC = planted(6, SRC, "r.paused_for || \"\", r.step, r.steps, progressPct(r), r.loss,", "r.paused_for || \"\", r.steps, r.loss,");
SRC = planted(7, SRC, "num(size.seconds_per_step) * steps", "num(size.seconds_per_step)");
SRC = planted(8, SRC, 'io.post("/tinytrain/" + what, {})', 'io.post("/tinytrain/" + (what === "pause" ? "stop" : what), {})');
SRC = planted(9, SRC, 'r.status === "paused" || r.status === "interrupted" || (r.status === "failed"', 'r.status === "paused" || (r.status === "failed"');
SRC = planted(10, SRC, 'if ("damaged" in j) S.damaged = num(j.damaged);', "");
// the code of the page without its comment lines (the comments speak of <section> and of run.rs)
const CODE = SRC.split("\n").filter((l) => !/^\s*\/\//.test(l)).join("\n");
const RUST = rd("src", "tinytrain", "api.rs");
const INDEX = rd("web", "index.html");
const EN = english();
if (process.env.BURITI_EXTRA_EN) Object.assign(EN, JSON.parse(fs.readFileSync(process.env.BURITI_EXTRA_EN, "utf8")));
const X = (() => { const m = { exports: {} }; new Function("module", SRC)(m); return m.exports; })();
const t = (k) => (k in EN ? EN[k] : "<" + k + ">");
const fill = (s, a) => String(s).replace(/\{(\w+)\}/g, (m, k) => (a && a[k] != null ? a[k] : m));
// what the page does with an error of the program: {code, args, en} becomes the text of the language
const tm = (m) => { try { const o = JSON.parse(m); if (o && o.code) return fill(EN[o.code] || o.en, o.args); } catch (e) { /* plain text */ } return String(m); };

// ------------------------------------------------------------------------------------------------ what the program says (read from the Rust source)
const body = (name) => { const at = RUST.indexOf("struct " + name + " {"); assert.ok(at >= 0, name); return RUST.slice(at, RUST.indexOf("\n}", at)); };
const fields = (name) => [...body(name).matchAll(/\n\s+pub (\w+):/g)].map((m) => m[1]);
const VIEW = fields("View"), START = fields("StartBody"), SAMPLE = fields("SampleView");
const ROUTES = [...RUST.matchAll(/\.route\("(\/tinytrain\/[a-z]+)", (get|post)\(/g)].map((m) => m[2].toUpperCase() + " " + m[1]).sort();
const STATUSES = (RUST.match(/\/\/\/ `starting`[^\n]*\n\s+pub status:/) || [""])[0].match(/`([a-z]+)`/g).map((s) => s.slice(1, -1));
const CODES = [...new Set([...RUST.matchAll(/coded\("(err_tt_[a-z_]+)"/g)].map((m) => m[1]))];

// ------------------------------------------------------------------------------------------------ the fake server
const SIZES = [
  { id: "tiny", params: 355904, vocab: 1024, seq: 64, batch: 16, layers: 4, hidden: 64, experts: 4, steps: 300, seconds_per_step: 0.5, memory_bytes: 31 * 1048576, sample_every: 100, min_bytes: 1025 },
  { id: "small", params: 25630464, vocab: 4096, seq: 256, batch: 8, layers: 6, hidden: 384, experts: 8, steps: 2000, seconds_per_step: 40, memory_bytes: 1100 * 1048576, sample_every: 100, min_bytes: 2049 },
];
const newView = (o) => Object.assign({ run: 0, status: "starting", phase: "", phase_done: 0, phase_total: 0, wanted: null, paused_for: null, size: "tiny", file: "", name: "", seed: 1, step: 0, steps: 0,
  loss: null, heldout: null, tokens_per_s: null, eta_s: null, curve: [], heldout_curve: [], stride: 1, samples: [], can_resume: false, error: null, model_id: null, params: null, bytes: null, vocab: null, restored: false }, o);
function fakeServer() {
  const calls = [];
  let seq = 0, run = null, damaged = 0;
  const models = [];
  const waits = () => !!run && (run.status === "paused" || run.status === "interrupted" || (run.status === "failed" && run.can_resume));
  const working = () => !!run && ["starting", "preparing", "training", "exporting"].includes(run.status);
  const refuse = (code, en) => { throw new Error(JSON.stringify({ code, args: [], en })); };
  const res = (j) => ({ json: async () => JSON.parse(JSON.stringify(j)) });
  const handlers = {
    "GET /tinytrain/status": () => ({ run, sizes: SIZES, cores: 2, limits: { steps: [1, 1000000] }, free_mb: 8000, keep_free_mb: 1024, models, damaged }),
    "GET /tinytrain/models": () => ({ models }),
    "POST /tinytrain/start": (b) => {
      for (const k of Object.keys(b)) assert.ok(START.includes(k), "the program has no field `" + k + "` in its start request (it has " + START.join(", ") + ")");
      if (!String(b.file || "").trim()) refuse("err_tt_no_file", "Choose the text file the model will learn from.");
      if (!SIZES.some((z) => z.id === b.size)) refuse("err_tt_size", "Choose the size: tiny or small.");
      if (working()) refuse("err_tt_busy", "A training from zero is already going on. Wait for it to finish, pause it or stop it.");
      assert.ok(Number.isInteger(b.steps) && b.steps >= 1 && Number.isInteger(b.seed) && b.seed >= 0, "steps and seed are whole numbers: " + JSON.stringify(b));
      run = newView({ run: ++seq, file: b.file, size: b.size, steps: b.steps, seed: b.seed, name: b.size + " 17122026_145335" });
      return { run };
    },
    "POST /tinytrain/pause": () => { if (working() && !run.wanted) run.wanted = "pause"; return { run }; },
    "POST /tinytrain/stop": () => {
      if (working()) run.wanted = "stop";
      else if (waits()) { run.status = "stopped"; run.can_resume = false; run.paused_for = null; run.restored = false; }
      return { run };
    },
    "POST /tinytrain/resume": () => {
      if (!waits()) { if (working()) return { run }; refuse("err_tt_nothing", "There is no paused training to continue."); }
      run.status = "starting"; run.paused_for = null; run.wanted = null; run.restored = false;
      return { run };
    },
    "POST /tinytrain/reveal": (b) => { if (!models.some((m) => m.id === b.id)) refuse("err_tt_model_gone", "This model was not found. It may have been deleted."); return { ok: true }; },
  };
  const call = (method, p, b) => { calls.push(b === undefined ? [method, p] : [method, p, b]); const f = handlers[method + " " + p]; if (!f) throw new Error("404 " + method + " " + p); return res(f(b)); };
  return {
    calls, models, routes: Object.keys(handlers).sort(), run: () => run,
    api: async (p) => call("GET", p), post: async (p, b) => call("POST", p, b),
    // what the program finds on disk when it starts again: a run of an earlier session, and state files it could not read
    found(o, bad) { run = newView(Object.assign({ run: ++seq, restored: true, can_resume: true }, o)); damaged = bad || 0; },
    // what the child process would tell
    phase(name, done, total) { run.status = name === "training" ? "training" : name === "exporting" ? "exporting" : "preparing"; run.phase = name; run.phase_done = done; run.phase_total = total; },
    step(n, loss, heldout) { run.status = "training"; run.phase = "training"; run.step = n; run.loss = loss; run.tokens_per_s = 2000; run.eta_s = (run.steps - n) * 0.5; run.curve.push([n, loss]); if (heldout != null) { run.heldout = heldout; run.heldout_curve.push([n, heldout]); } },
    sample(n, greedy, sampled) { run.samples.push({ step: n, greedy, sampled }); },
    // the child ends after a pause or a stop
    settle() { if (run.wanted === "pause") { run.status = "paused"; run.paused_for = "user"; run.can_resume = true; } else if (run.wanted === "stop") { run.status = "stopped"; } run.wanted = null; run.eta_s = null; run.tokens_per_s = null; },
    finish() { run.status = "done"; run.step = run.steps; run.model_id = "00112233445566aa"; run.params = 355904; run.bytes = 1500000; run.vocab = 700; run.eta_s = null;
      models.unshift({ id: run.model_id, name: run.name, size: run.size, steps: run.steps, loss: run.loss, heldout: run.heldout, params: run.params, bytes: run.bytes, vocab: run.vocab, text: "stories.txt", created: 1800000000, file: "tinytrain-tiny.gguf" }); },
  };
}
function rig() {
  const srv = fakeServer(), said = [];
  let changes = 0;
  const C = X.createTiny({ api: srv.api, post: srv.post, t, tm, announce: (s) => said.push(s), changed: () => { changes++; } });
  return { srv, said, C, changes: () => changes };
}

// ------------------------------------------------------------------------------------------------ the names
test("the fake server of this test uses the routes and the field names of the program", () => {
  assert.ok(VIEW.length >= 20 && START.length >= 4 && ROUTES.length === 7 && STATUSES.length === 9 && STATUSES.includes("interrupted"), "the lists were read from src/tinytrain/api.rs: " + JSON.stringify([VIEW.length, START.length, ROUTES, STATUSES]));
  assert.deepEqual(fakeServer().routes, ROUTES, "the routes of the fake server are the routes of the program");
  assert.deepEqual(Object.keys(newView({})).sort(), VIEW.slice().sort(), "a run of the fake server has the fields of `View`");
  assert.deepEqual(SAMPLE.slice().sort(), ["greedy", "sampled", "step"]);
  // what the page asks for, by literal path, exists in the program with that method
  for (const m of SRC.matchAll(/io\.(api|post)\("(\/tinytrain\/[a-z]+)"/g)) assert.ok(ROUTES.includes((m[1] === "api" ? "GET " : "POST ") + m[2]), m[0]);
  for (const w of ["pause", "resume", "stop"]) assert.ok(ROUTES.includes("POST /tinytrain/" + w), w);
  // what the page reads of a run, of a size and of the status exists in the program
  for (const m of CODE.matchAll(/\b(?:r|run|next|prev)\.([a-z_]+)\b/g)) assert.ok(VIEW.includes(m[1]), "the page reads `" + m[1] + "` of a run; the program has no such field");
  for (const k of Object.keys(SIZES[0])) assert.ok(RUST.includes('"' + k + '":'), "the size field " + k);
  for (const k of ["run", "sizes", "cores", "limits", "free_mb", "models", "damaged"]) assert.ok(new RegExp('"' + k + '": ').test(RUST), "the status field " + k);
  for (const k of ["id", "name", "size", "steps", "loss", "created", "file"]) assert.ok(RUST.includes('"' + k + '": pick("' + k + '")') || RUST.includes('"' + k + '": id'), "the model field " + k);
  // the start request of the page: exactly fields of `StartBody`
  const b = X.startBody({ file: "C:\\texts\\a.txt", steps: "", seed: "" }, SIZES[0], { steps: [1, 1000000] });
  for (const k of Object.keys(b)) assert.ok(START.includes(k), "start field " + k);
  assert.deepEqual(b, { file: "C:\\texts\\a.txt", size: "tiny", steps: 300, seed: 1 });
});

test("every text the page and the program can show has an English entry", () => {
  const want = [...X.ST_KEYS, ...Object.values(X.SIZE_KEYS), ...CODES];
  for (const m of SRC.matchAll(/"(tt_[a-z0-9_]*[a-z0-9])"/g)) want.push(m[1]);
  assert.ok(CODES.length >= 12 && want.length > 60, "the keys were found");
  assert.deepEqual([...new Set(want)].filter((k) => !EN[k]), [], "texts without an English entry (see BURITI_EXTRA_EN)");
  // every state the program can be in has a line
  for (const s of STATUSES) for (const wanted of [null, "pause", "stop"]) for (const can_resume of [false, true]) {
    const k = X.stateKey(newView({ status: s, wanted, can_resume, phase: "vocabulary", paused_for: "memory" }));
    assert.ok(X.ST_KEYS.includes(k.key) && EN[k.key], s + ": " + k.key);
  }
  assert.equal(X.stateKey(newView({ status: "preparing", phase: "tokenizing", phase_done: 50, phase_total: 200 })).vars.pct, 25);
  // the placeholders the page fills are in the texts
  for (const [k, names] of [["tt_est", ["time", "steps", "mem"]], ["tt_tinystories", ["name", "licence"]], ["tt_st_training", ["step", "steps"]], ["tt_curve_text", ["s0", "l0", "s1", "l1", "min", "smin"]], ["tt_model_line", ["name", "size", "steps", "loss", "date"]]])
    for (const n of names) assert.ok(EN[k].includes("{" + n + "}"), k + " {" + n + "}");
  for (const c of CODES) { const args = (RUST.match(new RegExp('coded\\("' + c + '", &\\[([^\\]]*)\\]')) || ["", ""])[1].split(",").filter((x) => x.trim()).length; for (let i = 0; i < args; i++) assert.ok(EN[c].includes("{" + i + "}"), c + " {" + i + "}"); }
});

// ------------------------------------------------------------------------------------------------ the flow
test("a whole training: start, steps, pause, continue, done, show in folder", async () => {
  const { srv, said, C } = rig();
  assert.equal(await C.load(), true);
  assert.equal(C.S.sizes.length, 2);
  assert.equal(C.why().key, "tt_why_file", "no text chosen: the button says why");
  assert.equal(await C.start(), false);
  assert.ok(said.pop() === EN.tt_why_file && !srv.calls.some((c) => c[1] === "/tinytrain/start"), "nothing was asked of the program");
  C.S.file = "D:\\texts\\stories.txt"; C.S.steps = "40"; C.S.seed = "7";
  assert.equal(C.why(), null);
  assert.equal(await C.start(), true);
  assert.deepEqual(srv.calls.pop(), ["POST", "/tinytrain/start", { file: "D:\\texts\\stories.txt", size: "tiny", steps: 40, seed: 7 }]);
  assert.deepEqual(said, [EN.tt_ann_started]);
  assert.equal(C.why().key, "tt_why_busy", "no second start while it runs");
  assert.equal(await C.start(), false);
  assert.ok(!srv.calls.some((c, i) => c[1] === "/tinytrain/start" && i > 2), "the second start never reached the program");
  said.length = 0;
  // the child prepares the text, then trains
  srv.phase("vocabulary", 10, 40); await C.tick();
  assert.equal(fill(t(X.stateKey(C.S.run).key), X.stateKey(C.S.run).vars), "Learning the vocabulary from the text (25%)...");
  srv.step(1, 6.9); srv.step(2, 6.5); await C.tick();
  srv.step(10, 4.2, 4.4); srv.sample(10, "the the the", "the cat a"); await C.tick();
  assert.equal(C.S.run.step, 10);
  assert.deepEqual(said, [], "steps are not announced one by one");
  // pause: asked, then obeyed
  assert.equal(await C.control("pause"), true);
  assert.deepEqual(srv.calls.pop(), ["POST", "/tinytrain/pause", {}]);
  assert.equal(X.stateKey(C.S.run).key, "tt_st_pausing");
  srv.settle(); await C.tick();
  assert.equal(C.S.run.status, "paused", "a pause keeps the run");
  assert.deepEqual(said, [fill(EN.tt_st_paused_user, { step: 10, steps: 40 })]);
  assert.equal(C.why().key, "tt_why_waiting", "a paused run is continued or discarded first");
  assert.ok(X.canResume(C.S.run) && !X.isActive(C.S.run));
  said.length = 0;
  assert.equal(await C.control("resume"), true);
  assert.deepEqual(said, [EN.tt_ann_resumed]);
  said.length = 0;
  srv.step(40, 2.1, 2.3); srv.finish(); await C.tick(); await C.tick(); await C.tick();
  assert.deepEqual(said, [EN.tt_ann_done], "the end is announced once, not at every poll");
  assert.equal(C.S.models.length, 1);
  assert.equal(C.why(), null, "another training can start");
  assert.equal(await C.reveal(C.S.run.model_id), true);
  assert.deepEqual(srv.calls.pop(), ["POST", "/tinytrain/reveal", { id: "00112233445566aa" }]);
  assert.equal(said.pop(), EN.tt_revealed);
  assert.equal(await C.reveal("ffffffffffffffff"), false);
  assert.equal(said.pop(), EN.err_tt_model_gone);
});

test("stop discards: while it runs and while it is paused", async () => {
  const { srv, said, C } = rig();
  await C.load(); C.S.file = "/texts/a.txt";
  await C.start(); srv.step(3, 5.0); await C.tick();
  await C.control("stop");
  assert.deepEqual(srv.calls.pop(), ["POST", "/tinytrain/stop", {}]);
  assert.equal(X.stateKey(C.S.run).key, "tt_st_stopping");
  srv.settle(); await C.tick();
  assert.equal(C.S.run.status, "stopped");
  assert.equal(said.pop(), EN.tt_ann_stopped);
  assert.equal(C.why(), null);
  await C.start(); srv.step(2, 5.0); await C.control("pause"); srv.settle(); await C.tick();
  assert.equal(C.S.run.status, "paused");
  await C.control("stop");
  assert.equal(C.S.run.status, "stopped", "a paused run is discarded at once");
  assert.equal(said.pop(), EN.tt_ann_stopped);
});

test("a refusal of the program is shown in words and the form works again", async () => {
  const { srv, said, C } = rig();
  await C.load(); C.S.file = "/texts/a.txt";
  await C.start();
  // another window started a run in between: this page still thinks it can resume nothing
  const other = X.createTiny({ api: srv.api, post: srv.post, t, tm, announce: (s) => said.push(s), changed: () => {} });
  other.S.sizes = SIZES; other.S.file = "/texts/b.txt";
  assert.equal(await other.start(), false);
  assert.equal(other.S.startErr, EN.err_tt_busy);
  assert.equal(said.pop(), EN.err_tt_busy);
  assert.equal(other.S.busyStart, false);
  srv.finish();
  assert.equal(await other.control("resume"), false);
  assert.equal(other.S.actErr, EN.err_tt_nothing);
  // the server is gone: the load says so, nothing throws
  const dead = X.createTiny({ api: async () => { throw new Error("offline"); }, post: async () => { throw new Error("offline"); }, t, tm, announce: () => {}, changed: () => {} });
  assert.equal(await dead.load(), false);
  assert.equal(dead.S.loadErr, "offline");
  const expired = X.createTiny({ api: async () => { const e = new Error("x"); e.name = "SessionError"; throw e; }, post: async () => ({}), t, tm, announce: () => {}, changed: () => {} });
  assert.equal(await expired.load(), false);
  assert.equal(expired.S.loadErr, "", "an expired session is told by the page itself");
});

// ------------------------------------------------------------------------------------------------ the form
test("the steps, the seed and the estimate", () => {
  const lim = { steps: [1, 1000000] };
  assert.equal(X.stepsOf("", SIZES[0], lim), 300);
  assert.equal(X.stepsOf(" 50 ", SIZES[0], lim), 50);
  for (const bad of ["0", "1000001", "1.5", "-3", "abc", "1e3"]) assert.equal(X.stepsOf(bad, SIZES[0], lim), null, bad);
  assert.equal(X.whyNotStart({ file: "a", steps: null, limits: lim }).key, "tt_why_steps");
  assert.deepEqual([X.seedOf(""), X.seedOf("x"), X.seedOf("12"), X.seedOf("-1")], [1, 1, 12, 1]);
  const e = X.estimate(SIZES[0], 300);
  assert.equal(e.seconds, 150);
  assert.equal(X.estimate(SIZES[0], 600).seconds, 300, "twice the steps, twice the time");
  assert.equal(X.estimate(SIZES[1], 2000).seconds, 80000);
  assert.equal(e.mem_mb, "31");
  assert.equal(X.estimate(null, 10), null);
  assert.ok(/estimate/i.test(EN.tt_est) && /not a measurement/.test(EN.tt_est), "the text calls it an estimate");
  assert.equal(X.fmtDur(150), "3 min");
  assert.equal(X.fmtDur(80000), "22 h 13 min");
  assert.equal(X.fmtMillions(355904), "0.36");
  assert.equal(X.fmtMillions(25630464), "26");
  assert.equal(X.randomLoss(SIZES[0]), "6.9");
});

// ------------------------------------------------------------------------------------------------ the curve
test("the loss curve: a lower loss is drawn lower, and the same facts are told in words", () => {
  const pad = { l: 40, r: 10, t: 10, b: 20 };
  const g = X.curveGeom([[1, 6.0], [50, 4.0], [100, 2.0]], [[50, 4.5], [100, 2.5]], 600, 220, pad);
  const pts = g.path.split(/[ML]/).filter(Boolean).map((s) => s.trim().split(" ").map(Number));
  assert.equal(pts.length, 3);
  assert.deepEqual(pts[0], [40, 10], "the first and highest loss is at the top left");
  assert.deepEqual(pts[2], [590, 200], "the last and lowest loss is at the bottom right");
  assert.ok(pts[0][0] < pts[1][0] && pts[1][0] < pts[2][0] && pts[0][1] < pts[1][1] && pts[1][1] < pts[2][1]);
  assert.equal(g.held.length, 2);
  assert.ok(g.held[0].y < g.held[1].y && g.held[1].y < pts[2][1], "the held-out loss above the training loss of the same step");
  assert.deepEqual([g.x0, g.x1, g.y0, g.y1], [1, 100, 2.0, 6.0]);
  assert.equal(X.curveGeom([], [], 600, 220, pad), null);
  assert.equal(X.curveGeom(null, null, 600, 220, pad), null);
  // one point, and numbers that are not numbers: nothing divides by zero
  const one = X.curveGeom([[5, 3.0], [6, null], [7, "x"]], [], 600, 220, pad);
  assert.ok(/^M[\d.]+ [\d.]+$/.test(one.path), one.path);
  const facts = X.curveFacts({ curve: [[1, 6.0], [50, 1.5], [100, 2.0]], heldout_curve: [[100, 2.5]] });
  assert.deepEqual(facts.map((f) => f.key), ["tt_curve_text", "tt_curve_held"]);
  assert.equal(fill(EN.tt_curve_text, facts[0].vars), "Loss at step 1: 6.000. Loss at step 100: 2.000. Lowest so far: 1.500 at step 50.");
  assert.equal(fill(EN.tt_curve_held, facts[1].vars), "On text it never saw: 2.500 at step 100.");
  assert.deepEqual(X.curveFacts({ curve: [] }).map((f) => f.key), ["tt_curve_none"]);
});

// ------------------------------------------------------------------------------------------------ painting
test("a poll that changed nothing repaints nothing, and each part follows its own data", () => {
  const r = newView({ run: 3, status: "training", step: 10, steps: 40, loss: 4.2, curve: [[1, 6.9], [10, 4.2]], samples: [{ step: 10, greedy: "a", sampled: "b" }] });
  const a = X.sigs(r), same = X.sigs(JSON.parse(JSON.stringify(r)));
  assert.deepEqual(a, same);
  const next = X.sigs(Object.assign({}, r, { step: 11, loss: 4.1, curve: r.curve.concat([[11, 4.1]]) }));
  assert.notEqual(next.state, a.state, "a new step repaints the state line");
  assert.notEqual(next.curve, a.curve, "and the curve");
  assert.notEqual(X.sigs(Object.assign({}, r, { step: 11 })).state, a.state, "the step alone is enough (the loss can stay the same)");
  assert.equal(next.samples, a.samples, "the boxes of text (which can hold the focus) are left alone");
  assert.equal(next.done, a.done);
  const sampled = X.sigs(Object.assign({}, r, { samples: r.samples.concat([{ step: 20, greedy: "c", sampled: "d" }]) }));
  assert.notEqual(sampled.samples, a.samples);
  assert.notEqual(X.sigs(Object.assign({}, r, { status: "done", model_id: "ab" })).done, a.done);
  assert.deepEqual(X.sigs(null), { state: "", curve: "", samples: "", done: "" });
  // what is announced: a state change, never a step
  assert.equal(X.announceRun(r, Object.assign({}, r, { step: 11 })), null);
  assert.equal(X.announceRun(null, r).key, "tt_ann_started");
  assert.equal(X.announceRun(null, Object.assign({}, r, { status: "done" })), null, "an old finished run found at the load is not news");
  assert.equal(X.announceRun(r, Object.assign({}, r, { status: "failed" })).key, "tt_ann_failed");
  assert.equal(X.announceRun(r, Object.assign({}, r, { status: "paused", paused_for: "memory" })).key, "tt_st_paused_memory");
});

// ------------------------------------------------------------------------------------------------ what the card must not do
test("the card is wired into the Customize screen and keeps the rules of the page", () => {
  assert.ok(INDEX.includes('<div id="tiny-screen"></div>') && INDEX.includes('<script src="/tinytrain.js"></script>'), "the card is in the page");
  const sec = INDEX.slice(INDEX.indexOf('<section id="s-lora"'), INDEX.indexOf("</section>", INDEX.indexOf('<section id="s-lora"')));
  assert.ok(sec.includes('id="tiny-screen"') && sec.indexOf('id="tiny-screen"') > sec.indexOf('id="grpo-screen"'), "inside the Customize screen, after the rewards card");
  assert.ok(INDEX.indexOf('src="/tinytrain.js"') > INDEX.indexOf('src="/lora.js"'), "after the Customize script (the language change is chained)");
  for (const f of [["src", "server.rs"], ["src", "webdev.rs"]]) assert.ok(rd(...f).includes('"tinytrain.js"'), f.join("/"));
  assert.ok(rd("src", "lan.rs").includes('("/api/tinytrain", OWNER)'), "the routes are the owner's");
  assert.ok(!/h\("section"/.test(CODE) && !/<section/.test(CODE), "no <section> inside a screen (the page hides it)");
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(SRC), "built with h() and text only");
  assert.ok(!/onclick="|<div[^>]*onclick/.test(SRC) && !/h\("div", \{[^}]*onclick/.test(SRC), "what can be clicked is a button");
  // nothing is downloaded or uploaded, and the chat is never pointed at the model
  assert.ok(!/fetch\(|XMLHttpRequest|FormData|type: "file"|\/download|\/pull/.test(SRC), "no download and no upload");
  assert.ok(!/\/settings|model_path|chooseFile|tab\("chat"\)/.test(SRC), "no button sends the model to the chat");
  assert.ok(/cannot use this model/.test(EN.tt_no_chat) && /no button/.test(EN.tt_no_chat), "the card says so in words");
  assert.ok(/not an assistant/.test(EN.tt_not_assistant));
  assert.ok(SRC.includes("browseDocs(") && /nothing is uploaded or copied/.test(EN.tt_text_hint), "the text is chosen by its path with the file browser of the app");
  assert.ok(SRC.includes("CDLA-Sharing-1.0") && /does not download/.test(EN.tt_tinystories) && /same licence/.test(EN.tt_tinystories), "TinyStories is named with its licence and its limit");
  assert.ok(SRC.includes('role: "img"') && SRC.includes("tt_curve_aria") && SRC.includes("createElementNS"), "the curve is a hand-made SVG with a text alternative");
  assert.ok(SRC.includes("if (!isOpen()) return;"), "the polling stops when the screen is not shown");
});

// ------------------------------------------------------------------------------------------------ after a restart of the program (round a74)
test("a run found on disk after a restart is shown with its curve and can be continued or discarded", async () => {
  // interrupted: Buriti was closed or died while the run was at work
  const { srv, said, C } = rig();
  srv.found({ status: "interrupted", size: "tiny", file: "C:\\texts\\stories.txt", name: "tiny 30122026_101500", seed: 7, step: 10, steps: 40, loss: 4.2, curve: [[1, 6.9], [10, 4.2]] }, 2);
  assert.equal(await C.load(), true);
  const r = C.S.run;
  assert.equal(r.status, "interrupted");
  assert.equal(said.length, 0, "a run that only waits is not announced as started");
  assert.equal(X.isActive(r), false, "an interrupted run is not at work");
  assert.equal(X.canResume(r), true, "an interrupted run can be continued");
  assert.equal(C.S.damaged, 2, "the page takes the number of saved trainings that could not be read");
  const sk = X.stateKey(r);
  assert.equal(sk.key, "tt_st_interrupted");
  const line = fill(t(sk.key), sk.vars);
  assert.ok(line.includes("10") && line.includes("40") && !/[{}<>]/.test(line), line);
  assert.ok(fill(t("tt_damaged"), { n: 2 }).includes("2") && t("tt_restored_note").length > 20 && /clos|restart|open/i.test(t("tt_paused_note")), "the notes of a restored run");
  // Start is off while a run waits, with the reason in words
  C.S.file = "C:\\texts\\other.txt";
  assert.equal(C.why().key, "tt_why_waiting");
  // the curve of before the restart is drawn
  assert.equal(X.curveFacts(r)[0].key, "tt_curve_text");
  assert.ok(X.curveGeom(r.curve, r.heldout_curve, 600, 220, { l: 46, r: 10, t: 10, b: 24 }));
  // the restored mark is part of what repaints the state
  assert.notEqual(X.sigs(r).state, X.sigs(Object.assign({}, r, { restored: false })).state);
  // continue: one request, the run works again and this is said
  assert.equal(await C.control("resume"), true);
  assert.deepEqual(srv.calls[srv.calls.length - 1], ["POST", "/tinytrain/resume", {}]);
  assert.ok(X.isActive(C.S.run) && C.S.run.restored === false);
  assert.equal(said[said.length - 1], t("tt_ann_resumed"));

  // a paused run found again, discarded
  const b = rig();
  b.srv.found({ status: "paused", paused_for: "user", step: 7, steps: 20 });
  await b.C.load();
  assert.equal(X.stateKey(b.C.S.run).key, "tt_st_paused_user");
  assert.equal(b.C.S.damaged, 0);
  assert.equal(await b.C.control("stop"), true);
  assert.equal(b.C.S.run.status, "stopped");
  assert.equal(X.canResume(b.C.S.run), false);
  assert.equal(b.said[b.said.length - 1], t("tt_ann_stopped"));
});
