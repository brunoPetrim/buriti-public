// The "make a model smaller" window (A33-UI): the pure helpers of web/quantize.js, the race of the estimates in index.html (the function is
// taken from the page and run with stubs), and the structure of the page (ids, scripts, routes, interface texts). NO browser was used: what the
// window looks like and how it behaves with a keyboard or a screen reader is NOT covered here.
// Run: node --test tools/quantize-ui.test.js
// Planted bugs: BURITI_PLANT_A33_UI=<n> changes the source text here before it is loaded (always off in the program); the tests must fail.
//   11 a chosen preset is dropped   12 the free lines are dropped   13 a name: line with no name is accepted   14 the estimates address has no overrides
//   15 a format with nothing to convert stays selected   16 an old answer of the estimates is applied   17 no warning when an importance matrix is chosen
//   18 the badge hides the importance matrix   19 the debounce runs every call   20 the start body has no overrides   21 the start body has no importance matrix
//   22 the numbers of the importance matrix are not limited   23 a change of options does not ask for the new sizes   24 the start button does not send the options
//   25 the list of models shows no badge
//   26 the override list lacks the last IQ types   27 a chosen matrix does not enable a type that needs one   28 a type that needs a matrix is not blocked
//   29 the folder conversion keeps the types that need a matrix   30 Start is not blocked by the missing matrix   31 the folder row ignores the filter
//   32 the state change is not announced   33 the format list has no hint line   34 the reason line is not filled
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { english } = require("./lib-i18n-en");

const root = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(root, ...p), "utf8").replace(/\r\n/g, "\n");
const PLANT = Number(process.env.BURITI_PLANT_A33_UI || 0);
function planted(n, src, from, to) {
  if (PLANT !== n) return src;
  assert.ok(src.includes(from), "plant " + n + ": text not found: " + from);
  return src.replace(from, to);
}

let SRC = read("web", "quantize.js");
SRC = planted(11, SRC, "(chosenIds || []).indexOf(p.id) >= 0", "(chosenIds || []).indexOf(p.id) < 0");
SRC = planted(12, SRC, "for (const c of custom || []) add(c);", "");
SRC = planted(13, SRC, 'if (!n || /[=,\\s]/.test(n)) return "";', 'if (/[=,\\s]/.test(n)) return "";');
SRC = planted(14, SRC, 'base + "&overrides="', 'base + "&x="');
SRC = planted(15, SRC, "if (sel && ok(sel)) return", "if (sel) return");
SRC = planted(16, SRC, "return requestId !== currentId;", "return false;");
SRC = planted(17, SRC, "&& !imatrix;", ";");
SRC = planted(18, SRC, "if (p.imatrix) s +=", "if (false) s +=");
SRC = planted(19, SRC, "if (id !== null) cl(id); id = st(", "id = st(");
SRC = planted(20, SRC, "overrides: overrides || []", "overrides: []");
SRC = planted(21, SRC, 'imatrix: imatrix || ""', 'imatrix: ""');
SRC = planted(26, SRC, '"IQ1_M", "IQ1_S"]', '"IQ1_M"]');
SRC = planted(27, SRC, "x.needs_imatrix === true && !imatrix", "x.needs_imatrix === true");
SRC = planted(28, SRC, "x.needs_imatrix === true && !imatrix", "false && !imatrix");
SRC = planted(29, SRC, "return !(x && x.needs_imatrix === true);", "return true;");
SRC = planted(22, SRC, "chunks: qzClamp(chunks, 1, 400, 40)", "chunks: Number(chunks)");

let INDEX = read("web", "index.html");
INDEX = planted(23, INDEX, "  qzUpdate();\n  qzReestimate();\n}", "  qzUpdate();\n}");
INDEX = planted(24, INDEX, "post(\"/quantize/start\", qzStartBody(QZ.m, QZ.sel, ", "post(\"/quantize/start\", ({ ...(QZ.m.path ? { path: QZ.m.path } : { model: QZ.m.name }), type: QZ.sel }), (");
INDEX = planted(30, INDEX, "|| !!QZ_IMJOB || need;", "|| !!QZ_IMJOB;");
INDEX = planted(31, INDEX, 'const want = qzConvertOffered(["keep", "F16", "Q8_0", "Q4_K_M"], types);', 'const want = ["keep", "F16", "Q8_0", "Q4_K_M"];');
INDEX = planted(32, INDEX, 'announce(need ? t("qz_needs_matrix") : t("qz_matrix_chosen"))', "0");
INDEX = planted(33, INDEX, 'x.needs_imatrix === true ? h("span", { class: "hint qz-needs" }', 'false ? h("span", { class: "hint qz-needs" }');
INDEX = planted(34, INDEX, 'need ? t("qz_needs_matrix") : warn', "warn");
INDEX = planted(25, INDEX, 'm.quantized ? h("span", { class: "qz-badge" }', 'false ? h("span", { class: "qz-badge" }');

const Q = new Function("module", SRC + "\nreturn { qzPlanBpw, qzPlanUrl, qzPlanMark, qzPlanFormats, QZ_TARGETS, QZ_OV_TYPES, qzOvString, qzCollect, qzEstimatesUrl, qzStartBody, qzImatrixBody, qzClamp, qzApplyEstimate, qzIsStale, qzDebounce, qzBitsNumber, qzLowBitWarn, qzNeedsMatrix, qzConvertOffered, qzBadgeParts, qzBadgeText };")(undefined);

const PRESETS = [
  { id: "keep_output_embd_q8", label: "Keep", overrides: ["output=Q8_0", "token_embd=Q8_0"] },
  { id: "more_bits_sensitive", label: "More", overrides: ["attn_v=Q6_K", "ffn_down=Q6_K"] },
];

test("a free line is built from a target, a part of a name and a format, or refused", () => {
  assert.strictEqual(Q.qzOvString("output", "", "Q8_0"), "output=Q8_0");
  assert.strictEqual(Q.qzOvString("name:", "blk.0.ffn_down", "Q6_K"), "name:blk.0.ffn_down=Q6_K");
  assert.strictEqual(Q.qzOvString("name:", "  ", "Q6_K"), "", "a name: line needs a name");
  assert.strictEqual(Q.qzOvString("name:", "a,b", "Q6_K"), "", "a comma would split the list");
  assert.strictEqual(Q.qzOvString("name:", "a=b", "Q6_K"), "");
  assert.strictEqual(Q.qzOvString("bogus", "", "Q8_0"), "", "an unknown target is not sent");
  assert.strictEqual(Q.qzOvString("output", "", ""), "");
  assert.strictEqual(Q.qzOvString("output", "", "Q8_0,Q4_0"), "");
  for (const t of Q.QZ_TARGETS) assert.ok(Q.qzOvString(t, "", "Q8_0").startsWith(t + "="));
});

test("the presets come first in the order of the server, then the free lines, nothing twice", () => {
  assert.deepStrictEqual(Q.qzCollect(PRESETS, ["more_bits_sensitive", "keep_output_embd_q8"], ["output=Q6_K", "name:x=Q4_K"]), ["output=Q8_0", "token_embd=Q8_0", "attn_v=Q6_K", "ffn_down=Q6_K", "output=Q6_K", "name:x=Q4_K"]);
  assert.deepStrictEqual(Q.qzCollect(PRESETS, ["keep_output_embd_q8"], ["output=Q8_0"]), ["output=Q8_0", "token_embd=Q8_0"], "a line that repeats a preset is not sent twice");
  assert.deepStrictEqual(Q.qzCollect(PRESETS, [], []), []);
  assert.deepStrictEqual(Q.qzCollect(PRESETS, ["unknown"], ["a=B"]), ["a=B"]);
  assert.deepStrictEqual(Q.qzCollect(undefined, undefined, undefined), []);
});

test("the estimates address carries the overrides as one comma list, only when there are some", () => {
  assert.strictEqual(Q.qzEstimatesUrl({ name: "a b.gguf" }, []), "/quantize/estimates?model=a%20b.gguf");
  assert.strictEqual(Q.qzEstimatesUrl({ name: "a.gguf", path: "C:\\m\\x.gguf" }, []), "/quantize/estimates?path=C%3A%5Cm%5Cx.gguf", "a local file goes by path");
  const u = Q.qzEstimatesUrl({ name: "a.gguf" }, ["output=Q8_0", "name:blk.0.ffn_down=Q6_K"]);
  assert.strictEqual(u, "/quantize/estimates?model=a.gguf&overrides=" + encodeURIComponent("output=Q8_0,name:blk.0.ffn_down=Q6_K"));
});

test("the start body has the options and the importance matrix", () => {
  assert.deepStrictEqual(Q.qzStartBody({ name: "a.gguf" }, "Q4_K_M", true, ["output=Q8_0"], "m.imatrix.gguf"), { model: "a.gguf", type: "Q4_K_M", allow_requantize: true, overrides: ["output=Q8_0"], imatrix: "m.imatrix.gguf" });
  assert.deepStrictEqual(Q.qzStartBody({ name: "a.gguf", path: "/x/a.gguf" }, "Q8_0", false, undefined, undefined), { path: "/x/a.gguf", type: "Q8_0", allow_requantize: false, overrides: [], imatrix: "" });
  const b = Q.qzImatrixBody({ name: "a.gguf" }, "40", "512", "");
  assert.deepStrictEqual(b, { model: "a.gguf", chunks: 40, ctx: 512 }, "no text file, no text_path");
  assert.strictEqual(Q.qzImatrixBody({ name: "a.gguf" }, 5, 256, "/t/n.txt").text_path, "/t/n.txt");
  assert.deepStrictEqual([Q.qzImatrixBody({ name: "a" }, 0, 10, "").chunks, Q.qzImatrixBody({ name: "a" }, 9999, 99999, "").chunks, Q.qzImatrixBody({ name: "a" }, "x", "y", "")], [1, 400, { model: "a", chunks: 40, ctx: 512 }], "the numbers are kept inside what the server accepts");
  assert.deepStrictEqual([Q.qzImatrixBody({ name: "a" }, 1, 10, "").ctx, Q.qzImatrixBody({ name: "a" }, 1, 99999, "").ctx], [64, 2048]);
});

test("a fresh answer keeps the chosen format while it can still be used", () => {
  const fresh = { types: [{ type: "Q8_0" }, { type: "Q5_K_M", nothing_to_do: true }, { type: "Q4_K_M" }, { type: "Q2_K" }] };
  assert.strictEqual(Q.qzApplyEstimate(null, fresh, "Q2_K").sel, "Q2_K");
  assert.strictEqual(Q.qzApplyEstimate(null, fresh, "Q5_K_M").sel, "Q4_K_M", "a format with nothing to convert is not kept: Q4_K_M first");
  assert.strictEqual(Q.qzApplyEstimate(null, fresh, "Q9").sel, "Q4_K_M", "a format that is gone is not kept");
  assert.strictEqual(Q.qzApplyEstimate(null, fresh, null).sel, "Q4_K_M");
  assert.strictEqual(Q.qzApplyEstimate(null, { types: [{ type: "Q8_0" }] }, null).sel, "Q8_0", "without Q4_K_M the first usable one");
  assert.strictEqual(Q.qzApplyEstimate(null, { types: [{ type: "Q8_0", nothing_to_do: true }] }, null).sel, null);
  assert.strictEqual(Q.qzApplyEstimate(null, fresh, "Q2_K").est, fresh);
});

test("only the answer of the last request counts", () => {
  assert.strictEqual(Q.qzIsStale(3, 4), true);
  assert.strictEqual(Q.qzIsStale(4, 4), false);
});

test("the debounce runs once, after the last call, with the last arguments", () => {
  const timers = new Map();
  let n = 0;
  const set = (fn, ms) => { timers.set(++n, { fn, ms }); return n; };
  const clear = (id) => timers.delete(id);
  const calls = [];
  const d = Q.qzDebounce((x) => calls.push(x), 350, set, clear);
  d(1); d(2); d(3);
  assert.strictEqual(timers.size, 1, "the earlier waits were cancelled");
  assert.strictEqual([...timers.values()][0].ms, 350);
  const fire = [...timers.values()][0].fn; timers.clear(); fire();
  assert.deepStrictEqual(calls, [3]);
  d(4); d.cancel();
  assert.strictEqual(timers.size, 0, "cancel stops a wait that is running");
});

test("bits, the low-bit warning and the badge text", () => {
  assert.strictEqual(Q.qzBitsNumber("about 4.8 bits"), "4.8");
  assert.strictEqual(Q.qzBitsNumber("8 bits"), "8");
  assert.strictEqual(Q.qzBitsNumber(""), "");
  assert.strictEqual(Q.qzBitsNumber(undefined), "");
  for (const ty of ["Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "IQ4_NL"]) assert.strictEqual(Q.qzLowBitWarn(ty, ""), true, ty);
  for (const ty of ["Q4_K_M", "Q5_0", "Q6_K", "Q8_0", "Q4_K_S"]) assert.strictEqual(Q.qzLowBitWarn(ty, ""), false, ty);
  assert.strictEqual(Q.qzLowBitWarn("Q2_K", "m.imatrix.gguf"), false, "with a matrix there is no warning");
  const t = (k) => ({ qz_badge: "Quantized in Buriti: {type} from {from}", qz_badge_im: "importance matrix {name}", qz_badge_ov: "per-tensor: {list}", qz_badge_re: "from a quantized model" })[k];
  const fmt = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => o[k]);
  assert.strictEqual(Q.qzBadgeText({ qtype: "Q4_K_M", from: "m-f16.gguf", imatrix: "", overrides: "", requantized: false }, t, fmt), "Quantized in Buriti: Q4_K_M from m-f16.gguf");
  assert.strictEqual(Q.qzBadgeText({ qtype: "Q4_K_M", from: "m.gguf", imatrix: "x.imatrix.gguf", overrides: "output=Q8_0,token_embd=Q8_0", requantized: true }, t, fmt),
    "Quantized in Buriti: Q4_K_M from m.gguf · importance matrix x.imatrix.gguf · per-tensor: output=Q8_0, token_embd=Q8_0 · from a quantized model");
  assert.strictEqual(Q.qzBadgeText(null, t, fmt), "");
  assert.strictEqual(Q.qzBadgeText({ from: "x" }, t, fmt), "", "no type, no badge");
  assert.strictEqual(Q.qzBadgeParts({ qtype: "Q8_0", from: "a".repeat(500) }).from.length, 200, "a text of the file is cut");
});

// ---- the race of the estimates, with the function of the page run on stubs
function pageFunction(name) {
  const m = new RegExp("(?:async )?function " + name + "\\(\\) \\{[\\s\\S]*?\\n\\}\\n").exec(INDEX);
  assert.ok(m, name + " not found in index.html");
  return m[0];
}
function env() {
  const log = { updates: 0, renders: 0, said: [] };
  const pending = [];
  const api = (url) => new Promise((res, rej) => pending.push({ url, res: (v) => res({ json: async () => v }), rej }));
  const src = "let QZ = null, QZ_REQ = 0;\n" + pageFunction("qzFetchEstimate") + "\nreturn { set: (q) => (QZ = q), get: () => QZ, run: qzFetchEstimate, req: () => QZ_REQ };";
  const f = new Function("api", "qzEstimatesUrl", "qzIsStale", "qzApplyEstimate", "qzOverrides", "tm", "announce", "qzUpdate", "renderQz",
    src)(api, Q.qzEstimatesUrl, Q.qzIsStale, Q.qzApplyEstimate, () => (f.get() ? f.get().custom : []), (m) => "tm:" + m, (m) => log.said.push(m), () => log.updates++, () => log.renders++);
  return { f, pending, log };
}
const answer = (n) => ({ types: [{ type: "Q4_K_M", output_bytes: n }], tag: n });

test("the answer of an old request does not replace the answer of the last one", async () => {
  const { f, pending, log } = env();
  const q = { m: { name: "a.gguf" }, est: answer(1), sel: "Q4_K_M", custom: ["output=Q8_0"], pending: true, optErr: "" };
  f.set(q);
  const first = f.run(), second = f.run();
  assert.strictEqual(pending.length, 2);
  assert.ok(pending[0].url.includes("overrides=output%3DQ8_0"), pending[0].url);
  pending[1].res(answer(22));
  await second;
  pending[0].res(answer(11));
  await first;
  assert.strictEqual(f.get().est.tag, 22, "the old answer arrived last and was ignored");
  assert.strictEqual(f.get().pending, false);
  assert.strictEqual(log.renders, 1);
});

test("a refused option keeps the old sizes, shows the error and stops the start", async () => {
  const { f, pending, log } = env();
  const q = { m: { name: "a.gguf" }, est: answer(1), sel: "Q4_K_M", custom: ["x=y"], pending: true, optErr: "" };
  f.set(q);
  const p = f.run();
  pending[0].rej(new Error("boom"));
  await p;
  assert.strictEqual(f.get().est.tag, 1, "the sizes of before stay");
  assert.strictEqual(f.get().optErr, "tm:boom");
  assert.strictEqual(f.get().pending, false);
  assert.deepStrictEqual(log.said, ["tm:boom"], "announced");
  // a window that was closed meanwhile (QZ is null) does nothing
  const e2 = env();
  e2.f.set(q);
  const p2 = e2.f.run();
  e2.f.set(null);
  e2.pending[0].res(answer(5));
  await p2;
  assert.strictEqual(e2.log.renders, 0);
});

// ---- the page: ids, scripts, routes, texts
test("the page loads the script, the server and the dev folder know it", () => {
  assert.ok(INDEX.includes('<script src="/quantize.js"></script>'));
  assert.ok(read("src", "server.rs").includes('"/quantize.js"'));
  assert.ok(read("src", "webdev.rs").includes('"quantize.js"'));
  assert.ok(INDEX.indexOf('<script src="/quantize.js"></script>') < INDEX.indexOf("function openQuant"), "the helpers load before the window");
});

test("the window has the new controls as real buttons, selects and labels, inside the dialog and no <section>", () => {
  const dlg = /<dialog id="qzdlg"[\s\S]*?<\/dialog>/.exec(INDEX)[0];
  assert.ok(!dlg.includes("<section"), "index.html hides every <section> that is not the screen");
  assert.ok(!/<div[^>]*onclick/.test(dlg), "no div with onclick");
  for (const id of ["qz-adv", "qz-presets", "qz-custom", "qz-ov-target", "qz-ov-name", "qz-ov-type", "qz-ov-add", "qz-ov-list", "qz-im-sel", "qz-im-warn", "qz-im-new", "qz-im-panel", "qz-im-chunks", "qz-im-ctx", "qz-im-text", "qz-im-textx", "qz-im-bar", "qz-im-pct", "qz-im-status", "qz-im-go", "qz-im-stop", "qz-opt-status"]) assert.ok(dlg.includes('id="' + id + '"'), id);
  for (const id of ["qz-ov-add", "qz-im-new", "qz-im-text", "qz-im-textx", "qz-im-go", "qz-im-stop"]) assert.ok(new RegExp('<button[^>]*id="' + id + '"[^>]*type="button"|<button[^>]*type="button"[^>]*id="' + id + '"').test(dlg), id + " is a button of type button");
  for (const id of ["qz-ov-target", "qz-ov-name", "qz-ov-type", "qz-im-sel", "qz-im-chunks", "qz-im-ctx"]) assert.ok(dlg.includes('for="' + id + '"'), id + " has a label");
  assert.ok(/<progress id="qz-im-bar"[^>]*data-i18n-aria="qz_im_progress"/.test(dlg), "the bar has an accessible name");
  assert.ok(/id="qz-im-new"[^>]*aria-expanded="false"[^>]*aria-controls="qz-im-panel"/.test(dlg), "the button that opens the panel says so");
  assert.ok(/<details id="qz-adv"[^>]*>\s*<summary data-i18n="qz_adv">/.test(dlg), "the options are a native collapsed group");
  assert.ok(!/<details id="qz-adv"[^>]* open/.test(dlg), "collapsed");
  // a warning that must be seen is outside the collapsed group
  const adv = /<details id="qz-adv"[\s\S]*?<\/details>/.exec(dlg)[0];
  assert.ok(!adv.includes('id="qz-im-warn"') && !adv.includes('id="qz-opt-status"'), "the warning and the error are not inside the closed group");
  assert.ok(!INDEX.includes("QZ_ORDER"), "the formats come from the API");
});

test("a change of the options asks for the sizes again, and the start sends them", () => {
  const body = /function qzOptsChanged\(\) \{[\s\S]*?\n\}\n/.exec(INDEX)[0];
  assert.ok(body.includes("qzReestimate()") && body.includes("QZ.pending = true"), "debounced call and the start waits");
  assert.ok(INDEX.includes("const qzReestimate = qzDebounce(qzFetchEstimate, 350);"));
  assert.ok(INDEX.includes('post("/quantize/start", qzStartBody(QZ.m, QZ.sel, '), "the start body is built by qzStartBody");
  assert.ok(INDEX.includes("qzOverrides(), QZ.im))"), "with the overrides and the chosen matrix");
  assert.ok(/\$\("qz-start"\)\.disabled = [^;]*QZ\.pending[^;]*QZ\.optErr|\$\("qz-start"\)\.disabled = [^;]*QZ\.optErr[^;]*QZ\.pending/.test(INDEX), "Start waits for the new sizes and stops on a refused option");
  assert.ok(INDEX.includes('post("/imatrix/start", qzImatrixBody('), "the importance matrix job is started through the helper");
  assert.ok(INDEX.includes('"/imatrix/cancel"') && INDEX.includes('api("/imatrix")'));
  assert.ok(INDEX.includes('p.kind === "imatrix"') || INDEX.includes('kind === "imatrix"'), "the progress is read from the downloads list");
});

test("the list of models shows the badge as text and remembers it in the signature", () => {
  assert.ok(INDEX.includes('m.quantized ? h("span", { class: "qz-badge" }, qzBadgeText(m.quantized, t, fmt)) : null'));
  assert.ok(INDEX.includes("m.quantized && [m.quantized.qtype"), "a change of the provenance rebuilds the list");
  assert.ok(INDEX.includes("quantized: x.quantized || null"), "qzModels keeps the field");
  assert.ok(/\.qz-badge \{[^}]*border:1px solid var\(--accent\)/.test(INDEX));
});

test("every interface text the window uses exists in English (the app, or the new keys of the round)", () => {
  const have = new Set(Object.keys(english()));
  let extra = {};
  try { extra = JSON.parse(fs.readFileSync(path.join(root, "..", "NEW-I18N-KEYS.json"), "utf8")); } catch { /* after the merge they are in web/i18n5.js */ }
  if (process.env.BURITI_NEW_KEYS) extra = { ...extra, ...JSON.parse(fs.readFileSync(process.env.BURITI_NEW_KEYS, "utf8")) }; // keys not merged yet (a round in progress)
  for (const k of Object.keys(extra)) have.add(k);
  const block = INDEX.slice(INDEX.indexOf("// ---------- make a model smaller"), INDEX.indexOf("// ---------- Whisper (whisper.cpp)"));
  const dlg = /<dialog id="qzdlg"[\s\S]*?<\/dialog>/.exec(INDEX)[0];
  const used = new Set();
  for (const src of [block, SRC, dlg]) for (const m of src.matchAll(/["'](qz_[a-z0-9_]*[a-z0-9])["']/g)) used.add(m[1]);
  for (const m of dlg.matchAll(/data-i18n(?:-aria)?="([a-z0-9_]+)"/g)) used.add(m[1]);
  const missing = [...used].filter((k) => !have.has(k));
  assert.deepStrictEqual(missing, [], "texts without an English entry");
  assert.ok(used.size > 30, "the scan found the keys (" + used.size + ")");
});

// ---- the formats that need an importance matrix (the IQ types of the server)
test("the per-tensor list offers the IQ types after IQ4_NL, from more bits to fewer", () => {
  const l = Q.QZ_OV_TYPES;
  assert.deepStrictEqual(l.slice(l.indexOf("IQ4_NL")), ["IQ4_NL", "IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ1_M", "IQ1_S"]);
  for (const ty of l) assert.ok(Q.qzOvString("ffn_down", "", ty).endsWith("=" + ty), ty);
});

test("a type that needs a matrix keeps Start off until one is chosen", () => {
  assert.strictEqual(Q.qzNeedsMatrix({ type: "IQ2_XS", needs_imatrix: true }, ""), true);
  assert.strictEqual(Q.qzNeedsMatrix({ type: "IQ2_XS", needs_imatrix: true }, undefined), true);
  assert.strictEqual(Q.qzNeedsMatrix({ type: "IQ2_XS", needs_imatrix: true }, "m.imatrix.gguf"), false, "choosing one enables it");
  assert.strictEqual(Q.qzNeedsMatrix({ type: "IQ3_S", needs_imatrix: false }, ""), false, "IQ3_S works without one (a warning only)");
  assert.strictEqual(Q.qzNeedsMatrix({ type: "Q4_K_M" }, ""), false, "an old answer without the field blocks nothing");
  assert.strictEqual(Q.qzNeedsMatrix(undefined, ""), false);
});

test("the folder conversion never offers a type that needs a matrix", () => {
  const types = [{ type: "F16" }, { type: "Q8_0" }, { type: "Q4_K_M" }, { type: "IQ2_XS", needs_imatrix: true }];
  assert.deepStrictEqual(Q.qzConvertOffered(["keep", "F16", "IQ2_XS", "Q8_0", "Q4_K_M"], types), ["keep", "F16", "Q8_0", "Q4_K_M"]);
  assert.deepStrictEqual(Q.qzConvertOffered(["keep", "Q4_K_M"], []), ["keep", "Q4_K_M"], "without sizes nothing is hidden");
});

test("the window wires the matrix rule: hint line, reason line, announce, Start and the folder row", () => {
  const upd = /function qzUpdate\(\) \{[\s\S]*?\n\}\n/.exec(INDEX)[0];
  assert.ok(upd.includes("qzNeedsMatrix(x, QZ.im)"));
  assert.ok(upd.includes('lw.textContent = need ? t("qz_needs_matrix") : warn'), "the reason sits in qz-im-warn, outside the closed group and in aria-describedby of Start");
  assert.ok(/announce\(need \? t\("qz_needs_matrix"\) : t\("qz_matrix_chosen"\)\)/.test(upd), "a change of state is announced");
  assert.ok(/\$\("qz-start"\)\.disabled = [^;]*\|\| need;/.test(upd), "Start is off while the matrix is missing");
  assert.ok(upd.includes('"qz-note qz-space qz-im-warn qz-opt-status"'));
  assert.ok(INDEX.includes('x.needs_imatrix === true ? h("span", { class: "hint qz-needs" }, t("qz_needs_matrix"))'), "the format list says it");
  assert.ok(INDEX.includes('const want = qzConvertOffered(["keep", "F16", "Q8_0", "Q4_K_M"], types);'), "the folder row filters");
});

// ---- the plan by measured error (A55-QUANT, P16): pure helpers and the wiring in the page (no browser was used)
test("the size target is read as bits per weight between 1.5 and 16", () => {
  assert.strictEqual(Q.qzPlanBpw("4.5"), 4.5);
  assert.strictEqual(Q.qzPlanBpw(" 4,56 "), 4.6, "a comma is a decimal point; one decimal is kept");
  assert.strictEqual(Q.qzPlanBpw(16), 16);
  assert.strictEqual(Q.qzPlanBpw("1.4"), null);
  assert.strictEqual(Q.qzPlanBpw("16.1"), null);
  assert.strictEqual(Q.qzPlanBpw(""), null);
  assert.strictEqual(Q.qzPlanBpw("abc"), null);
});

test("the plan address carries the model, the target and the chosen matrix", () => {
  assert.strictEqual(Q.qzPlanUrl({ name: "a b.gguf" }, 4.5, ""), "/quantize/errplan?model=a%20b.gguf&bpw=4.5");
  assert.strictEqual(Q.qzPlanUrl({ path: "C:\\m\\x.gguf", name: "x" }, 3, "m.imatrix.gguf"), "/quantize/errplan?path=C%3A%5Cm%5Cx.gguf&bpw=3&imatrix=m.imatrix.gguf");
});

test("a plan travels as the first override, once, and only with an id the server makes", () => {
  assert.strictEqual(Q.qzPlanMark("0123456789abcdef"), "plan_id=0123456789abcdef");
  for (const bad of ["", "xyz", "0123456789ABCDEF", "0123456789abcde", "0123456789abcdef0", null, undefined]) assert.strictEqual(Q.qzPlanMark(bad), "", String(bad));
  const mark = Q.qzPlanMark("0123456789abcdef");
  assert.deepStrictEqual(Q.qzCollect(PRESETS, ["keep_output_embd_q8"], ["name:x=Q4_K"], mark), [mark, "output=Q8_0", "token_embd=Q8_0", "name:x=Q4_K"]);
  assert.deepStrictEqual(Q.qzCollect(PRESETS, [], [], ""), [], "no plan: nothing is added");
  assert.deepStrictEqual(Q.qzCollect(PRESETS, [], ["a=B"]), ["a=B"], "the old three-argument call still works");
  assert.deepStrictEqual(Q.qzCollect(PRESETS, [], [mark], mark), [mark], "never sent twice");
});

test("the summary of a plan is shown as a list of formats", () => {
  assert.strictEqual(Q.qzPlanFormats({ formats: [{ type: "Q4_K", tensors: 120 }, { type: "Q6_K", tensors: 30 }] }), "Q4_K \u00d7 120, Q6_K \u00d7 30");
  assert.strictEqual(Q.qzPlanFormats({}), "");
  assert.strictEqual(Q.qzPlanFormats(null), "");
});

test("the window has the plan panel and sends the plan with the other options", () => {
  for (const id of ["qz-plan", "qz-plan-bpw", "qz-plan-go", "qz-plan-off", "qz-plan-out"]) assert.ok(INDEX.includes('id="' + id + '"'), id);
  assert.ok(/<button class="btn sec sm" id="qz-plan-go" type="button"/.test(INDEX), "controls are buttons");
  assert.ok(INDEX.includes("qzCollect(QZ.presets, QZ.chosen, QZ.custom, QZ.planId ? qzPlanMark(QZ.planId) : \"\")"), "the options sent (estimates and start) include the plan");
  assert.ok(INDEX.includes("qzPlanUrl(mine.m, bpw, mine.im)"), "the plan is asked for the chosen matrix");
  assert.ok(INDEX.includes('announce(t("qz_plan_working"))'), "the wait is announced");
  assert.ok(/QZ\.planId = s\.id;[\s\S]*?qzOptsChanged\(\)/.test(INDEX), "a new plan asks for the new sizes");
});
