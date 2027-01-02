"use strict";
require("./lib-test-temp.js"); // its own temporary folder, removed at the end
// Other accepted answers of a golden (round a74; tools/ci-models.js `altProblems`, `compareRun`, `alt`): a run equal to the main answer,
// equal to an alternate, equal to neither; an alternate without its note or its facts is refused; an alternate is exact tokens and must
// leave the main answer at a near-tie. The same scenarios run against MUTATED copies of the source (a planted bug each): every mutant must
// make a check fail. The Rust side of the same rules is src/helpme/golden.rs (tests in golden_alt_tests.rs, plants BURITI_PLANT_A74_ALTGOLD).
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const os = require("os");
const path = require("path");
const Module = require("module");

const FILE = path.join(__dirname, "ci-models.js");
const SRC = fs.readFileSync(FILE, "utf8");
function load(src) {
  const m = new Module(FILE, module);
  m.filename = FILE;
  m.paths = Module._nodeModulePaths(path.dirname(FILE));
  m._compile(src, FILE);
  return m.exports;
}
const REAL = load(SRC);

// 8 tokens <p>0..<p>7; each lists a second choice <p>x<i> far below it, except at token 6, where the gap is 0.03
const mainPrompt = (id, p) => ({ id, prompt_tokens: 20, tokens: Array.from({ length: 8 }, (_, i) => [p + i, -0.01, [[p + i, -0.01], [p + "x" + i, i === 6 ? -0.04 : -5]]]) });
const ALT_KEYS = ["c0", "c1", "c2", "c3", "c4", "c5", "cx6", "z7"];
const goodAlt = (over = {}) => {
  const a = { family: "ARM64", machines: "Linux ARM64 and macOS Apple Silicon", source: "validate-models run 34, 2026-12-30", note: "token 6 of 'capital' flips between two close choices", threshold: 0.05, prompts: [{ id: "capital", tokens: ALT_KEYS }], ...over };
  for (const k of Object.keys(a)) if (a[k] === undefined) delete a[k];
  return a;
};
const golden = (alts) => ({ schema: "buriti-model-golden/1", recorded: { platform: "win32/x64", date: "2026-12-30" }, prompts: [mainPrompt("capital", "c"), mainPrompt("code", "d")], alternatives: alts });
const norm = (M, g) => { const j = JSON.parse(JSON.stringify(g)); for (const p of j.prompts) p.tokens = M.normTokens(p.tokens); return j; };
const runOf = (capital, code) => ({ runs: [{ prompt_id: "capital", ok: true, tokens: capital.map((k) => ({ k, lp: -0.02, top: [] })) }, { prompt_id: "code", ok: true, tokens: code.map((k) => ({ k, lp: -0.02, top: [] })) }] });
const MAIN_C = ["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"], MAIN_D = ["d0", "d1", "d2", "d3", "d4", "d5", "d6", "d7"];

// every scenario; returns the names of the checks that failed
function checks(M) {
  const bad = [];
  const ok = (name, cond) => { if (!cond) bad.push(name); };
  const cmp = (alts, run) => M.compareRun(norm(M, golden(alts)), run, 8);
  const refusedAlt = (name, alt, words) => {
    try {
      const why = M.altProblems(norm(M, golden([])), alt);
      ok(name + ": refused", why.length > 0 && why.some((w) => w.includes(words)));
      // the run that equals this alternate (its own keys where it lists the prompt)
      const own = (id, main) => { const p = (alt.prompts || []).find((x) => x.id === id); return p && p.tokens.length ? p.tokens.map((x) => (Array.isArray(x) ? x[0] : x)) : main; };
      const r = cmp([alt], runOf(own("capital", ALT_KEYS), own("code", MAIN_D)));
      ok(name + ": a run equal to it stays a finding", r.matched_family === undefined);
      ok(name + ": the report lists it as refused", Array.isArray(r.refused_alternatives) && r.refused_alternatives.length === 1);
    } catch (e) { bad.push("threw: " + name + ": " + e.message); }
  };
  try {
    // equal to the main answer
    let r = cmp([goodAlt()], runOf(MAIN_C, MAIN_D));
    ok("main: same and no class named", r.verdict === "same" && r.matched_family === undefined && r.refused_alternatives === undefined);
    ok("the good alternate has no problem", M.altProblems(norm(M, golden([])), goodAlt()).length === 0);
    // equal to the alternate
    r = cmp([goodAlt()], runOf(ALT_KEYS, MAIN_D));
    ok("alternate: same", r.verdict === "same" && r.prompts_same === 2 && r.prompts_total === 2);
    ok("alternate: the class and its facts", r.matched_family === "ARM64" && r.family_threshold === 0.05 && /Linux ARM64/.test(r.family_machines) && /run 34/.test(r.family_source) && /close choices/.test(r.family_note));
    ok("alternate: what the main answer said", r.main_verdict === "diverges late" && r.main_first_divergence === 6);
    const words = r.matched_family ? M.altWords(r) : "";
    ok("alternate: the words of the report", words.startsWith("same as the accepted answer for ARM64 (") && words.includes("below 0.05") && words.includes("validate-models run 34"));
    const md = [];
    M.renderModelsMd(md, { status: "measured", summary: {}, runs: [{ kind: "family", label: "t", verdict: r.verdict, comparison: r, digests: [] }], batch_checks: [], convert: [], disk_notes: [], not_covered: [] });
    ok("alternate: the report line", md.some((l) => l.startsWith("- same as the accepted answer for ARM64 (") && l.endsWith("the main golden differs at position 6")));
    // equal to neither
    const finding = (name, run) => { const x = cmp([goodAlt()], run); ok("neither: " + name, x.verdict !== "same" && x.matched_family === undefined); return x; };
    const third = finding("a third token at 6", runOf(ALT_KEYS.map((k, i) => (i === 6 ? "q6" : k)), MAIN_D));
    ok("neither: the keys of the run are in the report", third.prompts[0].run_keys === ALT_KEYS.map((k, i) => (i === 6 ? "q6" : k)).join(",") && third.prompts[1].run_keys === undefined);
    finding("the prompt the alternate does not list must equal the main answer", runOf(ALT_KEYS, MAIN_D.map((k, i) => (i === 2 ? "zz" : k))));
    finding("the last token differs from the alternate", runOf(ALT_KEYS.map((k, i) => (i === 7 ? "w7" : k)), MAIN_D));
    finding("a shorter run", runOf(ALT_KEYS.slice(0, 7), MAIN_D));
    // refused alternates
    refusedAlt("no note", goodAlt({ note: undefined }), "no note");
    refusedAlt("a blank note", goodAlt({ note: "   " }), "no note");
    refusedAlt("no machines", goodAlt({ machines: undefined }), "which machines");
    refusedAlt("no source", goodAlt({ source: "" }), "which machines");
    refusedAlt("no family", goodAlt({ family: undefined }), "class of machines");
    refusedAlt("no threshold", goodAlt({ threshold: undefined }), "threshold");
    refusedAlt("a threshold of 0.6", goodAlt({ threshold: 0.6 }), "threshold");
    refusedAlt("a threshold as text", goodAlt({ threshold: "0.05" }), "threshold");
    refusedAlt("a threshold at the gap", goodAlt({ threshold: 0.03 }), "gap of 0.0300");
    refusedAlt("not a near-tie", goodAlt({ prompts: [{ id: "capital", tokens: ["c0", "c1", "c2", "cx3", "z4"] }] }), "gap of 4.9900");
    refusedAlt("a token the main answer does not list", goodAlt({ prompts: [{ id: "capital", tokens: ALT_KEYS.map((k, i) => (i === 6 ? "nowhere" : k)) }] }), "cannot be read");
    refusedAlt("only shorter", goodAlt({ prompts: [{ id: "capital", tokens: MAIN_C.slice(0, 5) }] }), "cannot be read");
    refusedAlt("a sampler decision", goodAlt({ prompts: [{ id: "capital", tokens: ALT_KEYS.map((k, i) => (i === 6 ? ["cx6", -3, [["c6", -0.5], ["cx6", -3]]] : k)) }] }), "gap of -2.5000");
    refusedAlt("equal to the main answer", goodAlt({ prompts: [{ id: "capital", tokens: MAIN_C }] }), "equals the main answer");
    refusedAlt("no prompt", goodAlt({ prompts: [] }), "lists no prompt");
    refusedAlt("an unknown prompt", goodAlt({ prompts: [{ id: "poem", tokens: ALT_KEYS }] }), "not a prompt of this file");
    refusedAlt("a prompt twice", goodAlt({ prompts: [{ id: "capital", tokens: ALT_KEYS }, { id: "capital", tokens: ALT_KEYS }] }), "listed twice");
    refusedAlt("no tokens", goodAlt({ prompts: [{ id: "capital", tokens: [] }] }), "no tokens");
    ok("a threshold just above the gap is taken", M.altProblems(norm(M, golden([])), goodAlt({ threshold: 0.0301 })).length === 0);
    ok("the limit itself is taken", M.altProblems(norm(M, golden([])), goodAlt({ threshold: M.ALT_THRESHOLD_MAX })).length === 0 && M.ALT_THRESHOLD_MAX === 0.5);
    // two classes, and a refused one between them
    const other = goodAlt({ family: "x86 without AVX2", prompts: [{ id: "code", tokens: ["d0", "d1", "d2", "d3", "d4", "d5", "dx6", "y7"] }] });
    r = cmp([goodAlt(), goodAlt({ note: undefined }), other], runOf(MAIN_C, ["d0", "d1", "d2", "d3", "d4", "d5", "dx6", "y7"]));
    ok("two classes: the one the run equals", r.verdict === "same" && r.matched_family === "x86 without AVX2" && r.refused_alternatives.length === 1);
    r = cmp([goodAlt(), other], runOf(ALT_KEYS, ["d0", "d1", "d2", "d3", "d4", "d5", "dx6", "y7"]));
    ok("two classes: both flipped at once is neither", r.verdict !== "same" && r.matched_family === undefined);
  } catch (e) {
    bad.push("threw: " + e.message);
  }
  return bad;
}

test("main answer, alternate, neither, and every refusal", () => assert.deepStrictEqual(checks(REAL), []));

test("every planted bug is caught", () => {
  const mutants = [
    ['if (!str(alt.note)) bad.push("it has no note', 'if (false) bad.push("it has no note'],
    ["if (!str(alt.machines) || !str(alt.source)) bad.push", "if (!str(alt.machines) && !str(alt.source)) bad.push"],
    ["if (!str(alt.machines) || !str(alt.source)) bad.push", "if (false) bad.push"],
    ["if (!str(alt.family)) bad.push", "if (false) bad.push"],
    ["alt.threshold > 0 && alt.threshold <= ALT_THRESHOLD_MAX", "alt.threshold > 0"],
    ['typeof alt.threshold === "number" && alt.threshold > 0', "alt.threshold > 0"],
    ["else if (!(g >= 0 && g < alt.threshold)) bad.push", "else if (false) bad.push"],
    ["else if (!(g >= 0 && g < alt.threshold)) bad.push", "else if (!(g < alt.threshold)) bad.push"],
    ["else if (!(g >= 0 && g < alt.threshold)) bad.push", "else if (!(g >= 0 && g <= alt.threshold)) bad.push"],
    ['if (typeof g !== "number") bad.push', "if (false) bad.push"],
    ["if (!differs && ps.length && !bad.length) bad.push", "if (false) bad.push"],
    ["if (ps.slice(0, i).some((q) => q && q.id === id)) bad.push", "if (false) bad.push"],
    ['if (!ps.length) bad.push("it lists no prompt");', ""],
    ["return p ? { ...p, tokens: normTokens(p.tokens) } : m; });", "return p ? { ...p, tokens: normTokens(p.tokens) } : { ...m, tokens: (run.runs.find((x) => x.prompt_id === m.id) || m).tokens }; });"],
    ["continue; }\n    if (hit || main.verdict", "}\n    if (hit || main.verdict"],
    ['if (r.verdict === "same") hit = {', 'if (r.verdict !== "diverges early") hit = {'],
    ["same as the accepted answer for ${c.matched_family} (", "same as another accepted answer ("],
    ["if (refused.length) out.refused_alternatives = refused;", ""],
    ['if (!one.same) one.run_keys = rp.tokens.map((x) => x.k).join(",");', ""],
    ["if (c.matched_family) L.push(`- ${altWords(c)}; the main golden differs at position ${c.main_first_divergence}`);", ""],
  ];
  for (const [from, to] of mutants) {
    assert.ok(SRC.replace(/\r\n/g, "\n").includes(from), "not in the source: " + from);
    let src = SRC.replace(/\r\n/g, "\n").replace(from, () => to);
    // the mutant that stops comparing an unlisted prompt needs the run in scope
    if (to.includes("run.runs.find")) src = src.replace("const altPrompts = (golden, alt) =>", "const altPrompts = (golden, alt, run) =>").replace("altPrompts(golden, alt), recorded", "altPrompts(golden, alt, run), recorded");
    const got = checks(load(src));
    assert.ok(got.some((x) => !x.startsWith("threw: ")), "not caught by a check (" + got.join("; ") + "): " + from + " -> " + to);
  }
});

test("every golden of the repository keeps the rules, and the one alternate that exists says its facts", () => {
  let seen = 0;
  for (const dir of ["models", "models-ropef64"]) {
    const d = path.join(__dirname, "fixtures", dir);
    for (const f of fs.readdirSync(d).filter((n) => n.startsWith("golden-") && n.endsWith(".json"))) {
      const g = JSON.parse(fs.readFileSync(path.join(d, f), "utf8"));
      for (const a of g.alternatives || []) { seen++; assert.deepStrictEqual(REAL.altProblems(g, a), [], f + " / " + a.family); }
    }
  }
  // since round a76 the answers are recorded with the plain first choice and the old alternates became stale_alternatives:
  // the set may hold no alternate until the first CI run after the new recording derives them again
  assert.deepStrictEqual(REAL.checkAll().problems.filter((p) => /alternate|alternatives/.test(p)), []);
  // findGolden gives the alternate in the shape the comparison uses, and a run equal to it is the accepted answer of its class
  const g = REAL.findGolden(REAL.FIXTURES, "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a");
  if (!seen || !g || !(g.alternatives || []).length) return;
  const alt = g.alternatives[0];
  const run = { runs: g.prompts.map((m) => ({ prompt_id: m.id, ok: true, tokens: (alt.prompts.find((p) => p.id === m.id) || m).tokens })) };
  const r = REAL.compareRun(g, run, 24);
  assert.deepStrictEqual([r.verdict, r.matched_family, r.main_first_divergence], ["same", "non-avx2 float order", 13]);
  assert.strictEqual(REAL.compareRun(g, { runs: g.prompts.map((m) => ({ prompt_id: m.id, ok: true, tokens: m.tokens })) }, 24).matched_family, undefined);
});

test("the two sides state the same rules: the limit, the refusals and the words of the report", () => {
  const rs = fs.readFileSync(path.join(__dirname, "..", "src", "helpme", "golden.rs"), "utf8");
  assert.ok(rs.includes("pub const ALT_THRESHOLD_MAX: f64 = " + REAL.ALT_THRESHOLD_MAX + ";"));
  for (const words of ["it has no note that says why it is accepted", "it does not say which machines gave it (machines) and in which run or on which day (source)", "it does not name its class of machines (family)", "it lists no prompt", "it equals the main answer on every prompt it lists", "is not a prompt of this file", "is listed twice", "has no tokens or an empty token", "the gap between the two choices cannot be read", "which is not between 0 and its threshold", "same as the accepted answer for "]) {
    assert.ok(rs.includes(words) && SRC.includes(words), "one side lacks: " + words);
  }
});

test("alt command: adds the alternate from the keys of a report, keeps the rest of the file byte for byte, and refuses what the rules refuse", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "alt-"));
  const R = require("./models-run.js");
  // a golden file exactly as the recorder writes it (compactGolden), with keys of 8 hex digits: token 6 has a second choice 0.03 below
  const key = (p, i) => p + "00000" + i + "0", near = (p, i) => p + "00000" + i + "e";
  const prompt = (id, p) => ({ id, prompt_tokens: 20, finish_reason: "length", excerpt_40: "x", digest: "0000000000000000", tokens: Array.from({ length: 8 }, (_, i) => ({ k: key(p, i), lp: -0.01, top: [[key(p, i), -0.01], [near(p, i), i === 6 ? -0.04 : -5]] })) });
  const real = R.compactGolden({ schema: REAL.SCHEMA_GOLDEN, model: { file: "t.gguf", size: 1, sha256: "00", label: "t" }, recorded: { date: "2026-12-30", platform: "win32/x64" }, settings: { n_tokens: 8 }, prompts: [prompt("capital", "c"), prompt("code", "d")] });
  assert.ok(real.trimEnd().endsWith("\n ]\n}"), "the layout the command expects");
  const g = JSON.parse(real);
  const keys = [...[0, 1, 2, 3, 4, 5].map((i) => key("c", i)), near("c", 6), "0badc0de"];
  const file = path.join(dir, "golden-test.json");
  fs.writeFileSync(file, real);
  const args = (threshold, extra = []) => [file, "--family", "ARM64", "--machines", "a test machine", "--source", "a test, 2026-12-30", "--note", "a stand-in for the test", "--threshold", String(threshold), "--prompt", "capital", "--keys", keys.join(","), ...extra];
  // dry run: nothing written
  const dry = REAL.altCommand(args(0.05));
  assert.strictEqual(dry.code, 0);
  assert.match(dry.lines.join("\n"), /not written \(add --write\)/);
  assert.match(dry.lines.join("\n"), /prompt 'capital': leaves the main answer at token 6 of 8\/8; gap 0\.03 /);
  assert.strictEqual(fs.readFileSync(file, "utf8"), real);
  const w = REAL.altCommand(args(0.05, ["--write"]));
  assert.match(w.lines.join("\n"), /written: golden-test\.json now has an accepted answer for 'ARM64'/);
  const out = fs.readFileSync(file, "utf8");
  assert.ok(out.startsWith(real.trimEnd().slice(0, -"\n ]\n}".length)), "everything before the alternate is untouched");
  const j = JSON.parse(out);
  assert.deepStrictEqual({ ...j, alternatives: undefined }, { ...g, alternatives: undefined });
  assert.deepStrictEqual(j.alternatives, [{ family: "ARM64", machines: "a test machine", source: "a test, 2026-12-30", threshold: 0.05, note: "a stand-in for the test", prompts: [{ id: "capital", tokens: keys }] }]);
  assert.deepStrictEqual(REAL.altProblems(j, j.alternatives[0]), []);
  // the file is found and compared like any golden: a run with those keys is the accepted answer for ARM64
  const found = (() => { const x = JSON.parse(out); for (const p of x.prompts) p.tokens = REAL.normTokens(p.tokens); return x; })();
  const run = { runs: [{ prompt_id: "capital", ok: true, tokens: keys.map((k) => ({ k, lp: -0.02, top: [] })) }, { prompt_id: "code", ok: true, tokens: found.prompts[1].tokens }] };
  assert.strictEqual(REAL.compareRun(found, run, 8).matched_family, "ARM64");
  // the same class twice is refused; a second class goes after the first; a file with Windows line ends keeps them
  assert.throws(() => REAL.altCommand(args(0.05, ["--write"])), /already has an accepted answer for 'ARM64'/);
  const again = args(0.05, ["--write"]);
  again[2] = "another class";
  REAL.altCommand(again);
  assert.deepStrictEqual(JSON.parse(fs.readFileSync(file, "utf8")).alternatives.map((a) => a.family), ["ARM64", "another class"]);
  fs.writeFileSync(file, real.replace(/\n/g, "\r\n"));
  REAL.altCommand(args(0.05, ["--write"]));
  const crlf = fs.readFileSync(file, "utf8");
  assert.ok(!/[^\r]\n/.test(crlf) && JSON.parse(crlf).alternatives.length === 1);
  fs.writeFileSync(file, real);
  // a threshold at the real gap, above the limit, no note, keys that are not keys, a prompt the file does not have
  assert.throws(() => REAL.altCommand(args(0.03, ["--write"])), /would be refused: .*gap of 0\.0300/);
  assert.throws(() => REAL.altCommand(args(0.6, ["--write"])), /would be refused: .*threshold/);
  const noNote = args(0.05, ["--write"]);
  noNote[8] = "  ";
  assert.throws(() => REAL.altCommand(noNote), /no note/);
  const badKeys = args(0.05, ["--write"]);
  badKeys[badKeys.indexOf("--keys") + 1] = "Paris,London";
  assert.throws(() => REAL.altCommand(badKeys), /8 hex digit/);
  const badPrompt = args(0.05, ["--write"]);
  badPrompt[badPrompt.indexOf("--prompt") + 1] = "poem";
  assert.throws(() => REAL.altCommand(badPrompt), /not a prompt of this file/);
  assert.throws(() => REAL.altCommand([file, "--keys", "5dd272b4"]), /right after its --prompt/);
  assert.throws(() => REAL.altCommand([file, "--frobnicate", "x"]), /unknown option/);
  assert.strictEqual(fs.readFileSync(file, "utf8"), real, "a refused command writes nothing");
  fs.rmSync(dir, { recursive: true, force: true });
});
