"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
// The sampler setting of the recorded answers (round a76; tools/ci-models.js and tools/models-run.js): the 3 fixed prompts are asked with
// the PLAIN FIRST CHOICE (no repeat, frequency or presence penalty), a golden and a run say which setting they were made with, the two
// are never compared across settings (a named state, not a difference), a new recording takes the place of an old one only when a second
// run reproduced it, and the old alternates are then moved aside. The same scenarios run against MUTATED copies of the two sources (a
// planted bug each): every mutant must make a check fail. The Rust side of the same rules is src/helpme/golden.rs (tests in
// golden_plain_tests.rs, plants BURITI_PLANT_A76_GOLD).
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const Module = require("module");

const FILE = path.join(__dirname, "ci-models.js");
const SRC = fs.readFileSync(FILE, "utf8");
const RFILE = path.join(__dirname, "models-run.js");
const RSRC = fs.readFileSync(RFILE, "utf8");
function load(src, file = FILE) {
  const m = new Module(file, module);
  m.filename = file;
  m.paths = Module._nodeModulePaths(path.dirname(file));
  m._compile(src, file);
  return m.exports;
}
const REAL = load(SRC);
const tmp = (p) => fs.mkdtempSync(path.join(os.tmpdir(), p));

// 24 tokens of 8 hex digits; each is its own first choice, the second choice is far below except at token 6 (0.03 below)
const key = (p, i) => (p + String(i).padStart(2, "0") + "00000000").slice(0, 8);
const entry = (k, second, gap) => [k, -0.01, [[k, -0.01], [second, -0.01 - gap]]];
const prompt = (id, p, n = 24) => ({ id, prompt_tokens: 20, finish_reason: "length", excerpt_40: "x", digest: "d", tokens: Array.from({ length: n }, (_, i) => entry(key(p, i), key("e" + p, i), i === 6 ? 0.03 : 5)) });
const SHA = "ab".repeat(32);
const goldenObj = (plain, over = {}) => ({
  schema: "buriti-model-golden/1",
  model: { file: "t.gguf", size: 1234, sha256: SHA, label: "tiny", catalog_id: "tiny" },
  recorded: { date: "2027-01-02", platform: "win32/x64", processor: "cpu", variant: "default", how: "test", source: "abcdef1", executable_sha256: "cd".repeat(32) },
  settings: { n_tokens: 24, temperature: 0, ...(plain ? { sampler: "plain", sampler_request: { repeat_penalty: 1, frequency_penalty: 0, presence_penalty: 0 } } : {}), top_logprobs: 5 },
  prompts: [prompt("capital", "a"), prompt("code", "b")],
  ...over,
});
const norm = (M, g) => { const j = JSON.parse(JSON.stringify(g)); for (const p of j.prompts) p.tokens = M.normTokens(p.tokens); return j; };
const runOf = (M, g, sampler, change) => ({ sampler, sha256: SHA, runs: g.prompts.map((p) => ({ prompt_id: p.id, ok: true, tokens: M.normTokens(p.tokens).map((t, i) => (change && change(p.id, i) ? { ...t, k: "ffffffff" } : t)) })) });
// a golden file as the recorder writes it (the layout `alt` and `adopt` depend on)
function fileText(g) {
  const R = load(RSRC, RFILE);
  return R.compactGolden({ ...g, prompts: g.prompts.map((p) => ({ ...p, tokens: REAL.normTokens(p.tokens) })) });
}

// every scenario; returns the names of the checks that failed
function checks(M) {
  const bad = [];
  const ok = (name, cond) => { if (!cond) bad.push(name); };
  const thrown = (f) => { try { f(); return ""; } catch (e) { return String(e.message); } };

  // ---- the request
  const sp = M.samplerOfPrompts(M.loadPrompts());
  ok("prompts.json asks for the plain first choice with the three penalties off", sp.name === "plain" && JSON.stringify(sp.request) === JSON.stringify({ repeat_penalty: 1, frequency_penalty: 0, presence_penalty: 0 }));
  ok("a prompts file of the old kind asks for nothing", JSON.stringify(M.samplerOfPrompts({ prompts: [] })) === JSON.stringify({ name: "default", request: {} }));
  ok("a plain setting whose request keeps a penalty is refused", /sampler_request/.test(thrown(() => M.samplerOfPrompts({ sampler: "plain", sampler_request: { repeat_penalty: 1.05, frequency_penalty: 0, presence_penalty: 0 } }))));

  // ---- a golden and a run of different settings are a named state, never a difference
  const oldG = norm(M, goldenObj(false)), newG = norm(M, goldenObj(true));
  const differs = (id, i) => id === "code" && i === 3;
  const a = M.compareRun(oldG, runOf(M, oldG, "plain", differs));
  ok("old recording, plain run: the named state", a.verdict === "recorded with the old setting, not compared" && a.status === "not compared" && a.golden_sampler === "default" && a.run_sampler === "plain");
  ok("old recording, plain run: no prompt is compared and no divergence is reported", Array.isArray(a.prompts) && a.prompts.length === 0 && a.first_divergence === undefined && !/diverges/.test(a.verdict));
  const b = M.compareRun(newG, runOf(M, newG, undefined));
  ok("plain recording, run of an old tool: the other named state", b.verdict === "asked with the old setting, not compared" && b.prompts.length === 0);
  ok("same setting on both sides is compared (plain)", M.compareRun(newG, runOf(M, newG, "plain")).verdict === "same" && M.compareRun(newG, runOf(M, newG, "plain", differs)).verdict === "diverges early");
  ok("same setting on both sides is compared (old, as before round a76)", M.compareRun(oldG, runOf(M, oldG, undefined)).verdict === "same");
  ok("no golden stays 'no golden'", M.compareRun(null, runOf(M, newG, "plain")).verdict === "no golden");

  // ---- the report: the state is said in words and counted apart; the keys are short lines
  const L = [];
  const section = (cmp, run) => ({ status: "measured", summary: { runs: 1, same: 0, diverges_late: 0, diverges_early: 0, no_golden: 0, old_setting: cmp.status === "not compared" ? 1 : 0, failed: 0 }, runs: [{ kind: "family", label: "tiny", variant: "default", file: "t.gguf", size: 1234, sha256: SHA, platform: "linux", arch: "x64", status: "ok", verdict: cmp.verdict, comparison: cmp, digests: [], cpu_path: [] }], batch_checks: [], convert: [], disk_notes: [], not_covered: [] });
  M.renderModelsMd(L, section(a));
  const md = L.join("\n");
  ok("the report says the state and why", /recorded with the old setting, not compared: golden 'default' \(2027-01-02\), this run 'plain'/.test(md) && /NOT COMPARED because the recording or the run has the old sampler setting 1/.test(md));
  const L2 = [];
  M.renderModelsMd(L2, section(M.compareRun(newG, runOf(M, newG, "plain", differs))));
  const kl = L2.filter((l) => /^\s*- keys /.test(l));
  ok("the keys of a differing run are 2 short lines", kl.length === 2 && kl.every((l) => l.length <= M.KEYS_LINE_MAX) && / 1\/2: /.test(kl[0]) && / 2\/2: /.test(kl[1]) && kl.every((l) => l.includes("keys " + SHA.slice(0, 12) + " code ")));
  const want = runOf(M, newG, "plain", differs).runs[1].tokens.map((t) => t.k);
  ok("put together the short lines are the 24 keys in order", kl.map((l) => l.split(": ")[1]).join(",") === want.join(","));
  ok("keysLines: short answers and none", M.keysLines(SHA, "pt", want.slice(0, 5)).length === 1 && / 1\/1: /.test(M.keysLines(SHA, "pt", want.slice(0, 5))[0]) && M.keysLines(SHA, "pt", []).length === 0);

  // ---- a token that is not its own first choice
  ok("first choices pass", M.notFirstChoice(newG.prompts[0].tokens) === -1);
  ok("what a repeat penalty does is seen", M.notFirstChoice([["aaaaaaaa", -0.1, [["aaaaaaaa", -0.1]]], ["bbbbbbbb", -1.4, [["cccccccc", -0.3], ["bbbbbbbb", -1.4]]]]) === 1);
  ok("a tie of the rounded numbers and a key-only token pass", M.notFirstChoice([["bbbbbbbb", -0.6931, [["cccccccc", -0.6931], ["bbbbbbbb", -0.6931]]], "dddddddd"]) === -1);

  // ---- alternates: exact tokens of ONE setting
  const altKeys = newG.prompts[0].tokens.map((t, i) => (i === 6 ? key("ea", 6) : i > 6 ? key("9", i) : t.k));
  const alt = (over = {}) => ({ family: "ARM64", machines: "Linux ARM64", source: "validate-models run 40", note: "token 6 flips", threshold: 0.05, prompts: [{ id: "capital", tokens: altKeys }], ...over });
  ok("old file: an alternate is judged as before", M.altProblems(oldG, alt()).length === 0);
  ok("plain file: an alternate of the old setting is refused", M.altProblems(newG, alt()).some((w) => /old sampler setting/.test(w)));
  ok("plain file: an alternate taken the same way is accepted", M.altProblems(newG, alt({ sampler: "plain" })).length === 0);
  const withLeftover = { ...newG, alternatives: [alt()] };
  const r3 = M.compareRun(withLeftover, { sampler: "plain", runs: [{ prompt_id: "capital", ok: true, tokens: altKeys.map((k) => ({ k, lp: -0.02, top: [] })) }, runOf(M, newG, "plain").runs[1]] });
  ok("plain file: a run equal to the leftover alternate stays a finding, and the refusal is listed", r3.verdict !== "same" && (r3.refused_alternatives || []).some((x) => /old sampler setting/.test(x)));

  // ---- the alt command: two --keys parts, the mark in a plain file, the warning in an old one
  const d = tmp("cms-alt-");
  const pf = path.join(d, "golden-tiny-" + SHA.slice(0, 12) + ".json");
  fs.writeFileSync(pf, fileText({ ...goldenObj(true), reproduced: undefined }));
  const args = (f) => [f, "--family", "ARM64", "--machines", "Linux ARM64", "--source", "run 40", "--note", "token 6 flips", "--threshold", "0.05", "--prompt", "capital", "--keys", altKeys.slice(0, 12).join(","), "--keys", altKeys.slice(12).join(","), "--write"];
  const w1 = thrown(() => M.altCommand(args(pf)));
  const after = JSON.parse(fs.readFileSync(pf, "utf8"));
  ok("alt: the two parts of the keys make the 24 tokens, and the alternate of a plain file is marked plain", w1 === "" && after.alternatives.length === 1 && after.alternatives[0].sampler === "plain" && after.alternatives[0].prompts[0].tokens.join(",") === altKeys.join(",") && M.altProblems(norm(M, after), after.alternatives[0]).length === 0);
  const of = path.join(d, "old.json");
  fs.writeFileSync(of, fileText(goldenObj(false)));
  let warn = [];
  const w2 = thrown(() => { warn = M.altCommand(args(of)).lines; });
  ok("alt: an old recording still takes it, with the warning", w2 === "" && warn.some((l) => /^WARNING: this file is an OLD recording/.test(l)) && JSON.parse(fs.readFileSync(of, "utf8")).alternatives[0].sampler === undefined);
  ok("alt: --keys without its --prompt is refused", /--keys comes right after/.test(thrown(() => M.altCommand([pf, "--family", "x", "--keys", altKeys.join(",")]))));

  // ---- adopt: a new recording replaces the old one only when a second run reproduced it
  const gd = tmp("cms-gold-");
  const oldFile = goldenObj(false, { alternatives: [alt()] });
  fs.writeFileSync(path.join(gd, "golden-tiny-" + SHA.slice(0, 12) + ".json"), fileText(oldFile));
  const first = fileText(goldenObj(true)), second = fileText(goldenObj(true, { recorded: { ...goldenObj(true).recorded, date: "2027-01-03" } }));
  let ad = null;
  const e1 = thrown(() => { ad = M.adoptText(first, second, gd); });
  const adj = ad ? JSON.parse(ad.text) : {};
  ok("adopt: reproduced, so it may replace the file of the same SHA-256", e1 === "" && ad.name === "golden-tiny-" + SHA.slice(0, 12) + ".json" && adj.reproduced && adj.reproduced.same_tokens === true && adj.reproduced.second_run.date === "2027-01-03" && adj.settings.sampler === "plain");
  ok("adopt: the old alternate is moved aside, verbatim, and is not an alternate any more", adj.alternatives === undefined && JSON.stringify(adj.stale_alternatives) === JSON.stringify([alt()]) && ad.lines.some((l) => /old alternate 'ARM64'.*moved to stale_alternatives/.test(l)));
  ok("adopt: the rest of the recording is byte for byte the first file", ad && ad.text.replace(/ "reproduced": .*\n/, "").replace(/ "stale_alternatives": \[\n.*\n \],\n/, "") === first);
  ok("adopt: the adopted file passes the check of a plain file", ad && M.checkSampler("f", adj).length === 0);
  const flipped = goldenObj(true);
  flipped.prompts[1].tokens[20] = entry("ffffffff", key("eb", 20), 5);
  ok("adopt: a second run that differs replaces nothing", /NOT REPRODUCED: prompt code differs between the two runs at token 20/.test(thrown(() => M.adoptText(first, fileText(flipped), gd))));
  ok("adopt: a recording of the old setting is refused", /not made with the plain first choice/.test(thrown(() => M.adoptText(fileText(goldenObj(false)), second, gd))));
  const pen = goldenObj(true);
  pen.prompts[0].tokens[4] = ["bbbbbbbb", -1.4, [["cccccccc", -0.3], ["bbbbbbbb", -1.4]]];
  ok("adopt: a file that says plain and holds a penalized token is refused", /token 4 of prompt capital is not the first/.test(thrown(() => M.adoptText(fileText(pen), fileText(pen), gd))));
  ok("adopt: another model file is refused", /not of the same model file/.test(thrown(() => M.adoptText(first, fileText(goldenObj(true, { model: { ...goldenObj(true).model, sha256: "ef".repeat(32) } })), gd))));
  ok("adopt: another label than the file it replaces is refused", /record with the same --label/.test(thrown(() => M.adoptText(fileText(goldenObj(true, { model: { ...goldenObj(true).model, label: "other" } })), fileText(goldenObj(true, { model: { ...goldenObj(true).model, label: "other" } })), gd))));

  // ---- the check of the files
  ok("check: a plain file without a second run is a problem", M.checkSampler("f", goldenObj(true)).some((p) => /second run reproduced/.test(p)));
  ok("check: a plain file with a penalized token is a problem", M.checkSampler("f", { ...pen, reproduced: { same_tokens: true } }).some((p) => /token 4 of prompt capital/.test(p)));
  ok("check: an unknown setting is a problem, an old file is not", M.checkSampler("f", goldenObj(false, { settings: { sampler: "greedy" } })).length === 1 && M.checkSampler("f", goldenObj(false)).length === 0);

  // ---- the list of the files by setting
  const facts = M.samplerFacts(goldenObj(false));
  ok("an old file whose tokens are all first choices and full is provably unchanged", facts.sampler === "default" && facts.holds_first_choices && facts.full);
  ok("an old file with a penalized token names it", M.samplerFacts({ ...pen, settings: {} }).not_first.join() === "capital token 4");
  const sc = M.samplerCommand(["--golden-dir", gd]);
  ok("sampler: one line per file and the counts", sc.code === 0 && sc.lines.length === 2 && /OLD setting/.test(sc.lines[0]) && /1 files: 0 recorded with the plain first choice, 1 with the old setting/.test(sc.lines[1]));

  // ---- where the model files are
  const md2 = tmp("cms-models-");
  fs.mkdirSync(path.join(md2, "sub"));
  fs.writeFileSync(path.join(md2, "sub", "T.gguf"), Buffer.alloc(1234));
  fs.writeFileSync(path.join(md2, "t.gguf"), Buffer.alloc(99)); // the same name, another size: not this file
  const rl = M.regoldList([md2], gd);
  ok("regold-list: the file is found by name and exact size", rl.length === 1 && rl[0].state === "present" && rl[0].path === path.join(md2, "sub", "T.gguf") && rl[0].label === "tiny" && rl[0].sampler === "default");
  ok("regold-list: a file that is not on the disk is 'missing'", M.regoldList([d], gd)[0].state === "missing");
  const md3 = tmp("cms-models3-");
  fs.writeFileSync(path.join(md3, "renamed.gguf"), Buffer.alloc(1234));
  ok("regold-list: under another name, the one file of exactly that size is taken", M.regoldList([md3], gd)[0].path === path.join(md3, "renamed.gguf"));
  fs.writeFileSync(path.join(md3, "another.gguf"), Buffer.alloc(1234));
  ok("regold-list: two candidates of that size under other names are not guessed", M.regoldList([md3], gd)[0].state === "missing");
  return bad;
}

test("the sampler setting: the request, the named state, the short keys, alternates, adopt and the check", () => {
  assert.deepStrictEqual(checks(REAL), []);
});

test("the recorded files of the repository: none is compared across settings, and the tables pass their check", () => {
  const r = REAL.checkAll(path.join(__dirname, ".."));
  assert.deepStrictEqual(r.problems.filter((p) => /plain|sampler|reproduced|stale/.test(p)), []);
  for (const f of fs.readdirSync(REAL.FIXTURES).filter((x) => x.startsWith("golden-"))) {
    const g = JSON.parse(fs.readFileSync(path.join(REAL.FIXTURES, f), "utf8"));
    const c = REAL.compareRun(g, { sampler: "plain", runs: [] });
    if (REAL.samplerOfGolden(g) === "plain") assert.notStrictEqual(c.status, "not compared", f);
    else assert.strictEqual(c.verdict, REAL.VERDICT_OLD, f);
  }
});

const MUTANTS = [
  ["an old recording is compared anyway", "  if (gs === rs) return null;\n", "  return null;\n"],
  ["the keys go on one long line", "const KEYS_LINE_MAX = 150, KEYS_PER_LINE = 12;", "const KEYS_LINE_MAX = 150, KEYS_PER_LINE = 24;"],
  ["an alternate of the old setting is used in a plain file", "if (samplerOfGolden(golden) === SAMPLER_PLAIN && alt.sampler !== SAMPLER_PLAIN) bad.push(", "if (false) bad.push("],
  ["a penalized token is not seen", "t.top[0][0] !== t.k && typeof t.lp === \"number\" && t.top[0][1] > t.lp);", "false);"],
  ["a second run that differs still replaces the file", "    if (!c.same) throw new Error(`NOT REPRODUCED: prompt ${pa.id} differs", "    if (false) throw new Error(`NOT REPRODUCED: prompt ${pa.id} differs"],
  ["the old alternates are dropped without a trace", "...(Array.isArray(old.alternatives) ? old.alternatives : [])];", "];"],
  ["the alternate of a plain file is not marked", "alt = { ...head, sampler: SAMPLER_PLAIN, prompts };", "alt = { ...head, prompts };"],
  ["a recording of the old setting is adopted", "    if (samplerOfGolden(g) !== SAMPLER_PLAIN) throw new Error(", "    if (false) throw new Error("],
  ["a plain file needs no second run", "  if (!(g.reproduced && g.reproduced.same_tokens === true)) p.push(", "  if (false) p.push("],
  ["the request of prompts.json is not checked", "throw new Error(\"prompts.json says sampler 'plain' but its sampler_request is not \"", "void (\"prompts.json says sampler 'plain' but its sampler_request is not \""],
];
test("teeth: every planted bug in tools/ci-models.js makes a check fail", () => {
  for (const [name, from, to] of MUTANTS) {
    assert.strictEqual(SRC.split(from).length, 2, "the text of the mutant '" + name + "' must be in the source exactly once");
    let failed = [];
    try { failed = checks(load(SRC.replace(from, () => to))); } catch (e) { failed = ["threw: " + e.message]; }
    assert.ok(failed.length > 0, "the planted bug '" + name + "' was not caught");
  }
});

// ---------------------------------------------------------------- the driver against a FAKE program that has the chat default
// The fake applies "the penalty" at token 5 unless the request says repeat_penalty 1: it then emits the SECOND of its own raw list.
const FAKE = `
const http = require("http"), fs = require("fs"), path = require("path"), crypto = require("crypto");
const home = process.env.BURITI_HOME;
const TOKEN = crypto.randomBytes(12).toString("hex");
const KEY = "buriti-" + crypto.randomBytes(16).toString("hex");
fs.writeFileSync(path.join(home, "api-key.txt"), KEY + "\\n");
let settings = {}, state = "stopped";
const tokens = (text, n, plain) => Array.from({ length: n }, (_, i) => {
  const mk = (s, lp) => ({ token: s, logprob: lp, bytes: Array.from(Buffer.from(s)) });
  const first = mk("w" + i + ":" + text.length, -0.1), second = mk("alt" + i, -2);
  const out = !plain && i === 5 ? second : first;
  return { ...out, top_logprobs: [first, second] };
});
http.createServer((req, res) => {
  let body = ""; req.on("data", (d) => (body += d)); req.on("end", () => {
    const send = (c, o) => { res.writeHead(c, { "content-type": "application/json" }); res.end(JSON.stringify(o)); };
    const u = req.url.split("?")[0], j = body ? JSON.parse(body) : {};
    if (u.startsWith("/v1/")) {
      if (req.headers.authorization !== "Bearer " + KEY) return send(401, { error: "no key" });
      const plain = !process.env.FAKE_IGNORES_THE_REQUEST && j.repeat_penalty === 1 && j.frequency_penalty === 0 && j.presence_penalty === 0;
      return send(200, { choices: [{ message: { content: "answer" }, finish_reason: "length", logprobs: { content: tokens(j.messages[0].content, j.max_tokens, plain) } }], usage: { prompt_tokens: 5 } });
    }
    if (req.headers["x-buriti-token"] !== TOKEN) return send(401, "no");
    if (u === "/api/settings" && req.method === "GET") return send(200, settings);
    if (u === "/api/settings") { settings = j; return send(200, { settings: j }); }
    if (u === "/api/engine/start") { state = "ready"; return send(200, { ok: true }); }
    if (u === "/api/engine/status") return send(200, { state, message: "" });
    if (u === "/api/engine/stop") { state = "stopped"; return send(200, { ok: true }); }
    send(404, "none");
  });
}).listen(0, "127.0.0.1", function () { console.log("Open http://127.0.0.1:" + this.address().port + "/#token=" + TOKEN); });
`;
function fakeSetup() {
  const d = tmp("cms-fake-");
  const script = path.join(d, "fake.js");
  fs.writeFileSync(script, FAKE);
  const model = path.join(d, "tiny.gguf");
  fs.writeFileSync(model, Buffer.from("GGUF" + "x".repeat(300)));
  const sha = crypto.createHash("sha256").update(fs.readFileSync(model)).digest("hex");
  for (const x of ["gold1", "gold2", "fixtures"]) fs.mkdirSync(path.join(d, x));
  return { d, script, model, sha };
}
// the whole procedure of a new recording; returns the names of the checks that failed
async function driverChecks(R, M) {
  const bad = [];
  const ok = (name, cond) => { if (!cond) bad.push(name); };
  const f = fakeSetup();
  const base = (extra = {}) => ({ exe: process.execPath, args: [f.script], file: f.model, label: "tiny", id: "tiny", sha256: f.sha, out: path.join(f.d, "out"), goldenDir: path.join(f.d, "fixtures"), pollMs: 20, engineTimeoutMs: 5000, source: "abcdef1", ...extra });
  // two recordings into two scratch folders
  const r1 = await R.runModel(base({ record: true, goldenDir: path.join(f.d, "gold1") }));
  const r2 = await R.runModel(base({ record: true, goldenDir: path.join(f.d, "gold2") }));
  const name = "golden-tiny-" + f.sha.slice(0, 12) + ".json";
  const have = fs.existsSync(path.join(f.d, "gold1", name)) && fs.existsSync(path.join(f.d, "gold2", name));
  ok("the driver asks for the plain first choice and records it", r1.status === "ok" && r2.status === "ok" && r1.sampler === "plain" && have);
  if (!have) return bad;
  const g1 = JSON.parse(fs.readFileSync(path.join(f.d, "gold1", name), "utf8"));
  ok("the recorded file names its setting and holds only first choices", g1.settings.sampler === "plain" && JSON.stringify(g1.settings.sampler_request) === JSON.stringify(M.PLAIN_REQUEST) && g1.prompts.every((p) => M.notFirstChoice(p.tokens) === -1));
  // adopt, then a run of the current tools is "same"
  let lines = [];
  try { lines = M.adoptCommand([path.join(f.d, "gold1", name), path.join(f.d, "gold2", name), "--write", "--golden-dir", path.join(f.d, "fixtures")]).lines; } catch (e) { lines = ["threw " + e.message]; }
  ok("the second run reproduced the first and the file is adopted", lines.some((l) => /^reproduced: 3 prompts/.test(l)) && lines.some((l) => /^written: /.test(l)));
  const run = await R.runModel(base());
  ok("a run against the adopted file is compared and is the same", run.status === "ok" && run.comparison && run.comparison.verdict === "same" && run.comparison.prompts_same === 3);
  // a program that ignores the request gives the penalized token: never recorded
  const gx = path.join(f.d, "goldx");
  fs.mkdirSync(gx);
  const rx = await R.runModel(base({ record: true, goldenDir: gx, env: { FAKE_IGNORES_THE_REQUEST: "1" } }));
  ok("a recording whose tokens are not all first choices is refused", rx.status === "error" && /not the first of its own list of choices/.test(rx.error || "") && fs.readdirSync(gx).length === 0);
  // and as a plain run it is a finding at the token, with a warning note, not an error
  const ry = await R.runModel(base({ env: { FAKE_IGNORES_THE_REQUEST: "1" } }));
  ok("the same program in a comparison: a divergence at token 5 and a warning", ry.status === "ok" && ry.comparison.first_divergence === 5 && ry.notes.some((n) => /token 5 is not the first of its own list/.test(n)));
  // an old recording in the fixtures: the named state
  const old = JSON.parse(fs.readFileSync(path.join(f.d, "fixtures", name), "utf8"));
  delete old.settings.sampler; delete old.settings.sampler_request; delete old.reproduced;
  fs.writeFileSync(path.join(f.d, "fixtures", name), JSON.stringify(old));
  const rz = await R.runModel(base());
  ok("against an old recording the run says the named state", rz.status === "ok" && rz.comparison.verdict === M.VERDICT_OLD && rz.comparison.prompts.length === 0);
  return bad;
}

test("the driver: plain request, two recordings, adopt, then 'same'; a program that keeps the penalty is never recorded", async () => {
  assert.deepStrictEqual(await driverChecks(load(RSRC, RFILE), REAL), []);
});

const RMUTANTS = [
  ["the driver does not send the request fields", "temperature: 0, ...sampler.request, logprobs: true", "temperature: 0, logprobs: true"],
  ["a penalized answer is recorded", "      if (nf) throw new Error(`not recorded: prompt", "      if (false) throw new Error(`not recorded: prompt"],
  ["the run does not say its setting", "variant: o.variant || \"default\", sampler: sampler.name,", "variant: o.variant || \"default\","],
  ["the recorded file does not name its setting", "...(sampler.name === M.SAMPLER_PLAIN ? { sampler: sampler.name, sampler_request: sampler.request } : {}), top_logprobs", "top_logprobs"],
];
test("teeth: every planted bug in tools/models-run.js makes a check fail", async () => {
  for (const [name, from, to] of RMUTANTS) {
    assert.strictEqual(RSRC.split(from).length, 2, "the text of the mutant '" + name + "' must be in the source exactly once");
    let failed = [];
    try { failed = await driverChecks(load(RSRC.replace(from, () => to), RFILE), REAL); } catch (e) { failed = ["threw: " + e.message]; }
    assert.ok(failed.length > 0, "the planted bug '" + name + "' was not caught");
  }
});
