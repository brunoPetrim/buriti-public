// Tests of the third slice of the Recipes screen (web/recipes-steps.js): what each step takes and gives, the model of a step, the preview of an import,
// the news of a loop, and the agreement with the Rust side. No browser. Planted bugs are made on a copy of the source and each must be caught.
// Run: node --test tools/recipes-a63.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const read = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = read("web", "recipes-steps.js");
const load = (src) => { const mod = { exports: {} }; new Function("module", src)(mod); return mod.exports; };
const L = load(SRC);

const input = (source) => ({ kind: "input", source });
const ask = (prompt) => ({ kind: "ask", prompt: prompt || "{previous}" });
const save = (name) => ({ kind: "save", name });
const N = (X, k, o) => Object.assign(X.newStep(k), o || {});
const keys = (X, steps) => X.flow(steps).problems.map((p) => p.key);

function flowScenario(X) {
  assert.deepEqual(keys(X, [input("image"), N(X, "describe"), N(X, "speak"), save("a.wav")]), []);
  assert.deepEqual(X.flow([input("folder"), N(X, "for_each", { what: "audio" }), N(X, "transcribe"), N(X, "join"), save("a.txt")]).kinds, ["files", "audio", "text", "text", "text"]);
  assert.deepEqual(keys(X, [input("text"), N(X, "find_photos"), N(X, "for_each", { what: "image" }), N(X, "describe")]), []);
  assert.deepEqual(keys(X, [input("text"), N(X, "describe")]), ["rec_p_fit"]);
  assert.deepEqual(keys(X, [input("audio"), ask()]), ["rec_p_fit"]);
  assert.deepEqual(keys(X, [input("text"), N(X, "image"), save("a.txt")]), ["rec_p_ext"]);
  assert.deepEqual(keys(X, [input("text"), save("a.wav")]), ["rec_p_ext"]);
  assert.deepEqual(keys(X, [input("image"), N(X, "describe"), ask("{input}")]), ["rec_p_no_input_text"]);
}
function loopScenario(X) {
  const each = N(X, "for_each");
  assert.deepEqual(keys(X, [input("folder"), each]), ["rec_p_loop_last"]);
  assert.deepEqual(keys(X, [input("folder"), each, N(X, "ask_person")]), ["rec_p_loop_ask"]);
  assert.deepEqual(keys(X, [input("folder"), each, ask(), N(X, "join"), N(X, "ask_person")]), []);
  assert.deepEqual(keys(X, [input("text"), { kind: "if" }, N(X, "image")]), ["rec_p_if_kind"]);
  assert.deepEqual(X.loopOf([input("folder"), each, ask(), N(X, "join")]), [1, 3]);
  assert.deepEqual(X.loopOf([input("folder"), each, ask()]), [1, 3]);
}
function pickerScenario(X) {
  const make = (k) => X.newStep(k) || (k === "save" ? save("result.txt") : k === "sheet" ? { kind: k, question: "q" } : k === "translate" ? { kind: k, language: "French" } : k === "if" ? { kind: k } : ask());
  const all = ["ask", "translate", "if", "sheet", "save"].concat(X.NEW_KINDS);
  assert.deepEqual(X.compatible([input("image")], all, make), ["save", "describe"]);
  assert.deepEqual(X.compatible([input("audio")], all, make), ["save", "transcribe"]);
  assert.deepEqual(X.compatible([input("folder")], all, make), ["for_each"]);
  assert.ok(!X.compatible([input("folder"), N(X, "for_each")], all, make).includes("ask_person"), "no question inside the loop");
  assert.ok(!X.compatible([input("text")], all, make).includes("sheet"));
  assert.equal(X.fitted(save("result.txt"), "image", "text").name, "result.png");
  assert.equal(X.fitted(ask("{input}"), "text", "image").prompt, "{previous}");
}
function modelScenario(X) {
  for (const ok of [undefined, "loaded", "can:code", "model:a.gguf", "model:mlx/x"]) assert.ok(X.validModel(ok), String(ok));
  for (const bad of ["", "a.gguf", "can:fly", "model:", "model:../a", "model:a/b", "model:C:x", 5]) assert.ok(!X.validModel(bad), String(bad));
  const offer = { loaded: "a.gguf", best: { vision: "v.gguf" }, chat: [{ name: "a.gguf", title: "A" }, { name: "v.gguf", title: "V", vision: true }, { name: "h.gguf", title: "H", verdict: "no_fit" }] };
  const o = X.modelOptions({ kind: "ask", model: "model:gone.gguf" }, offer);
  assert.deepEqual(o[0], { value: "loaded", key: "rec_m_loaded", vars: { name: "A" } });
  assert.ok(o.some((x) => x.key === "rec_m_can_code_none") && o.some((x) => x.key === "rec_m_nofit"));
  assert.deepEqual(o[o.length - 1], { value: "model:gone.gguf", key: "rec_m_missing", vars: { name: "gone.gguf" } }, "a missing model stays in the list");
  assert.deepEqual(X.modelOptions({ kind: "describe", model: "can:vision" }, offer).map((x) => x.value), ["loaded", "can:vision", "model:v.gguf"]);
  assert.equal(X.needsLoaded({ steps: [ask()] }), true);
  assert.equal(X.needsLoaded({ steps: [{ kind: "describe", prompt: "x", model: "can:vision" }] }), false);
  const s = { kind: "ask", model: "can:code" }; X.setModel(s, "loaded"); assert.ok(!("model" in s));
}
function fieldScenario(X) {
  const k = (s) => X.stepProblems(s, 2, {}).map((p) => p.key);
  for (const kind of X.NEW_KINDS.filter((x) => x !== "rank" && x !== "ask_person")) assert.deepEqual(k(X.newStep(kind)), [], kind);
  assert.deepEqual(k(X.newStep("rank")), ["rec_p_question"]);
  assert.deepEqual(k(X.newStep("ask_person")), ["rec_p_question"]);
  for (const limit of [0, 201, 1.5, NaN]) assert.deepEqual(k(N(X, "for_each", { limit })), ["rec_p_number"], String(limit));
  assert.deepEqual(k(N(X, "speak", { speed: 3 })), ["rec_p_speed"]);
  assert.deepEqual(k({ kind: "ask", model: "model:../x" }), ["rec_p_model"]);
}
function importScenario(X) {
  for (const kind of X.NEW_KINDS) assert.ok(X.preview(X.newStep(kind)), "a step is not shown: " + kind);
  assert.equal(X.preview({ kind: "image", prompt: "P <b>" }).text, "P <b>");
  assert.equal(X.preview({ kind: "ask_person", question: "Q" }).text, "Q");
  assert.equal(X.namedModel({ kind: "ask", model: "model:x.gguf" }), "x.gguf");
  assert.equal(X.namedModel({ kind: "ask" }), "");
  const r = X.reach({ steps: [input("folder"), N(X, "for_each"), N(X, "find_photos"), save("a.txt"), save("b.png")] });
  assert.deepEqual(r, { reads: "rec_pv_input_folder", photos: true, writes: ["a.txt", "b.png"], many: true });
}
function newsScenario(X) {
  const v = (current, each, status) => ({ run: 1, status: status || "running", current, each: each === null ? null : { step: 1, done: each, total: 40 } });
  assert.deepEqual(X.loopNews(v(1, null), v(2, 0)), { key: "rec_a_file", vars: { k: 1, total: 40 } });
  assert.equal(X.loopNews(v(2, 1), v(2, 2)), null, "not every file is read aloud");
  assert.deepEqual(X.loopNews(v(2, 3), v(2, 4)), { key: "rec_a_file", vars: { k: 5, total: 40 } });
  assert.equal(X.loopNews(v(2, 3), v(2, 3)), null);
  assert.equal(X.loopNews(v(3, 40), v(4, 40)), undefined, "after the loop the normal rules are back");
  assert.equal(X.loopNews(v(2, 3), v(2, 3, "failed")), undefined);
  const s = { steps: [], each: { done: 1, total: 2, file: "a", failed: 0 } };
  assert.notEqual(X.sig(s), X.sig(Object.assign({}, s, { each: Object.assign({}, s.each, { done: 2 }) })), "the progress is painted again");
  assert.notEqual(X.sig(s), X.sig(Object.assign({}, s, { swaps: 1 })));
  assert.deepEqual(X.minutes([4, 200]), [1, 4]);
}

const SCENARIOS = { flowScenario, loopScenario, pickerScenario, modelScenario, fieldScenario, importScenario, newsScenario };
for (const [name, f] of Object.entries(SCENARIOS)) test(name, () => f(L));

const BUGS = [
  ["a wrong link is accepted", 'if (step.kind === "describe") return prev === "image";', 'if (step.kind === "describe") return true;', flowScenario],
  ["any extension fits a picture", "if (prev === \"image\") return IMAGE_EXT.includes(e);", "if (prev === \"image\") return true;", flowScenario],
  ["a loop with nothing to repeat", "lp[0] + 1 >= steps.length", "false", loopScenario],
  ["a question inside the loop", 's.kind === "ask_person") problems', 's.kind === "x") problems', loopScenario],
  ["the picker offers everything", "=== base;", ">= 0;", pickerScenario],
  ["a path as a model", '!name.includes("..") && !/[/\\\\:]/.test(name)', "true", modelScenario],
  ["a missing model disappears", "if (!out.some((x) => x.value === cur)) out.push", "if (false) out.push", modelScenario],
  ["a loop without a limit", "Number.isInteger(x) && x >= 1 && x <= max", "true", fieldScenario],
  ["the import hides a step", 'if (s.kind === "find_photos") return p(', 'if (s.kind === "nope") return p(', importScenario],
  ["the import hides the saved files", 's.kind === "save").map((s) => s.name)', 's.kind === "nope").map((s) => s.name)', importScenario],
  ["every file is announced", "Math.ceil(e.total / 10)", "0", newsScenario],
];
for (const [name, from, to, scenario] of BUGS) {
  test("planted bug is caught: " + name, () => {
    assert.equal(SRC.split(from).length, 2, "the text to change is there once");
    const bad = load(SRC.replace(from, () => to));
    assert.throws(() => scenario(bad), assert.AssertionError);
  });
}

test("the page and the server agree", () => {
  const types = read("src", "recipes", "types.rs"), mod = read("src", "recipes", "mod.rs"), models = read("src", "recipes", "models.rs"), server = read("src", "server.rs");
  const list = (src, name) => JSON.parse(new RegExp("const " + name + ": \\[&str; \\d+\\] = (\\[[^\\]]*\\]);").exec(src)[1]);
  assert.deepEqual(L.TEXT_EXT, list(types, "TEXT_EXT"));
  assert.deepEqual(L.IMAGE_EXT, list(types, "IMAGE_EXT"));
  assert.deepEqual(L.AUDIO_EXT, list(types, "AUDIO_EXT"));
  assert.deepEqual(L.CAPS, list(models, "CAPS"));
  assert.deepEqual(list(mod, "SAVE_EXTENSIONS"), [...L.TEXT_EXT, ...L.IMAGE_EXT, ...L.AUDIO_EXT]);
  for (const k of L.NEW_KINDS) assert.ok(mod.includes('=> "' + k + '",'), "the server does not know " + k);
  for (const [name, js] of [["MAX_EACH", L.DEFAULT_LIMITS.max_each], ["MAX_PHOTOS", L.DEFAULT_LIMITS.max_photos], ["MAX_TOP", L.DEFAULT_LIMITS.max_top]]) assert.ok(mod.includes(`${name}: u32 = ${js};`), name);
  assert.ok(server.includes('"/recipes-steps.js"') && read("src", "webdev.rs").includes('"recipes-steps.js"'), "the file is served");
});

test("the ready-made recipes fit together", () => {
  for (const r of JSON.parse(read("src", "recipes", "builtin.json"))) {
    assert.deepEqual(L.flow(r.steps).problems, [], r.id);
    r.steps.forEach((s, i) => assert.deepEqual(L.stepProblems(s, i + 1, {}), [], r.id));
  }
});

test("every text of the new part has an English text with the same marks", () => {
  const en = require("./lib-i18n-en.js").english();
  const used = new Set();
  for (const m of SRC.matchAll(/"(rec_[a-z0-9_]+[a-z0-9])"/g)) used.add(m[1]);
  for (const k of L.NEW_KINDS) for (const p of ["rec_s_", "rec_d_", "rec_add_"]) used.add(p + k);
  for (const k of ["text", "image", "audio", "table", "files", "photos"]) used.add("rec_k_" + k);
  for (const k of L.FILE_KINDS) { used.add("rec_fk_" + k); used.add("rec_pv_for_each_" + k); }
  for (const k of L.CAPS) { used.add("rec_m_can_" + k); used.add("rec_m_can_" + k + "_none"); }
  for (const k of ["loading", "restoring"]) used.add("rec_phase_" + k);
  for (const k of ["image", "audio", "folder"]) { used.add("rec_src_" + k); used.add("rec_pv_input_" + k); used.add("rec_in_" + k + "_hint"); used.add("rec_in_choose_" + k); }
  for (const k of used) assert.ok(typeof en[k] === "string" && en[k], "missing English text: " + k);
  for (const m of SRC.matchAll(/T\("([a-z0-9_]+)", \{ ([^}]*) \}\)/g)) for (const n of m[2].split(",").map((x) => x.trim().split(":")[0].trim())) assert.ok(en[m[1]].includes("{" + n + "}"), m[1] + " lacks {" + n + "}");
});
