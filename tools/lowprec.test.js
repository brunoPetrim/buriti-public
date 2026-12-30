// Test of web/lowprec.js (round a72, DS-7): the pure part of the "Low precision" panel and its wiring in web/index.html (the box, the script, the
// Help link) and in the server (the route, its owner-only row, the script route). No browser, no server. The answer used here has the field names
// of `measure::to_json` (src/lowprec/measure.rs); a check below reads that file and fails when a name the page reads is not written there.
// The same checks run against MUTATED copies of the source (a planted bug each); every mutant must make a check fail.
// Run: node --test tools/lowprec.test.js
require("./lib-test-temp.js");
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const read = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = read("web", "lowprec.js");
const INDEX = read("web", "index.html");

function load(src) {
  const m = { exports: {} };
  vm.runInNewContext(src, { module: m, console }, { filename: "lowprec.js" });
  return m.exports;
}

// a quantized file: 1.2 GB at 4.8 bits per weight; FP8 would be larger
const QUANT = {
  available: true, model: "m-Q4_K_M.gguf", tensors: 310, measured: 198, skipped: 0, partial: false, ms: 1234,
  elements: 2_000_000_000, file_bytes: 1_200_000_000, bpw: 4.8, fp8_bytes: 2_000_800_000, e4m3: 0.0234, e5m2: 0.0471,
  worst: { name: "blk.3.attn_q.weight", e4m3: 0.031, e5m2: 0.06 },
  sample: { runs: 2, rows: 12 },
  rows: [
    { format: "Q4_K", reference: "dequantized", tensors: 150, elements: 1_500_000_000, bytes: 843_750_000, bpw: 4.5, fp8_bytes: 1_500_000_600, e4m3: 0.0231, e5m2: 0.047 },
    { format: "Q6_K", reference: "dequantized", tensors: 48, elements: 499_000_000, bytes: 409_335_937, bpw: 6.5625, fp8_bytes: 499_000_192, e4m3: 0.0242, e5m2: 0.0473 },
    { format: "F32", reference: "file", tensors: 112, elements: 1_000_000, bytes: 4_000_000, bpw: 32, fp8_bytes: 4_000_000, e4m3: null, e5m2: null },
  ],
};
// a floating-point file: FP8 would be half the size
const FLOAT = {
  available: true, model: "m-f16.gguf", tensors: 3, measured: 2, skipped: 1, partial: true, ms: 10000,
  elements: 1000, file_bytes: 2000, bpw: 16, fp8_bytes: 1008, e4m3: 0.02, e5m2: 0.05, worst: null, sample: { runs: 2, rows: 12 },
  rows: [{ format: "F16", reference: "file", tensors: 2, elements: 1000, bytes: 2000, bpw: 16, fp8_bytes: 1008, e4m3: 0.02, e5m2: 0.05 }],
};

function checks(P) {
  const out = [];
  const ok = (name, cond) => { if (!cond) out.push(name); };
  ok("fmtBytes", P.fmtBytes(512) === "512 B" && P.fmtBytes(1_200_000_000) === "1.20 GB" && P.fmtBytes(-1) === "?");
  ok("pct one decimal", P.pct(0.0234) === "2.3" && P.pct(0.0471) === "4.7");
  ok("pct large", P.pct(0.25) === "25" && P.pct(1) === "100");
  ok("pct small", P.pct(0.0014) === "0.14" && P.pct(0.00014) === "0.014" && P.pct(0) === "0");
  ok("pct not measured", P.pct(null) === "?" && P.pct(undefined) === "?" && P.pct(-0.1) === "?");
  ok("bpw", P.bpwText(4.8) === "4.80" && P.bpwText(6.5625) === "6.56" && P.bpwText(null) === "?");
  ok("ratio", Math.abs(P.sizeRatio(QUANT) - 2_000_800_000 / 1_200_000_000) < 1e-12 && P.sizeRatio({ fp8_bytes: 0, file_bytes: 5 }) === null && P.sizeRatio(null) === null);
  ok("FP8 larger than a quantized file", P.sizeText(QUANT) === "Stored in FP8 (8 bits per weight) they would take 2.00 GB: 1.7 times larger than this file.");
  ok("FP8 smaller than a float file", P.sizeText(FLOAT) === "Stored in FP8 (8 bits per weight) they would take 1.01 KB: 2.0 times smaller than this file.");
  ok("FP8 about the same", /about the same/.test(P.sizeText({ fp8_bytes: 1000, file_bytes: 1010 })));
  const g = P.refGroups(QUANT);
  ok("reference groups", g.dequantized.join() === "Q4_K,Q6_K" && g.file.length === 0);
  ok("reference groups of a float file", P.refGroups(FLOAT).file.join() === "F16" && P.refGroups(FLOAT).dequantized.length === 0);
  const rows = P.rowsModel(QUANT);
  ok("row numbers", rows.length === 3 && rows[0].format === "Q4_K" && rows[0].tensors === "150" && rows[0].bpw === "4.50" && rows[0].size === "844 MB" && rows[0].fp8 === "1.50 GB");
  ok("row errors", rows[0].e4m3 === "2.3%" && rows[0].e5m2 === "4.7%" && rows[1].e4m3 === "2.4%");
  ok("row reference", rows[0].ref === "the stored weights (extra error)" && P.rowsModel(FLOAT)[0].ref === "the file's numbers");
  ok("row not measured", rows[2].e4m3 === "?" && rows[2].e5m2 === "?" && rows[2].ref === "" && rows[2].bpw === "32.00");
  const l = P.lines(QUANT);
  ok("file line", l[0] === "m-Q4_K_M.gguf: the weights take 1.20 GB, 4.80 bits per weight on average.");
  ok("size line second", /times larger/.test(l[1]));
  ok("error line", /E4M3 moves them by 2\.3%, and to E5M2 by 4\.7%/.test(l[2]));
  ok("a quantized file says the error is extra", l.length === 4 && /Q4_K, Q6_K are already quantized/.test(l[3]) && /extra error on top of the file's own error/.test(l[3]) && /cannot be measured/.test(l[3]));
  ok("a quantized file is never said to be compared with floats", !l.some((s) => /compared with the file's own numbers/.test(s)));
  const f = P.lines(FLOAT);
  ok("a float file says what it was compared with", f.some((s) => /\(F16\) were compared with the file's own numbers/.test(s)) && !f.some((s) => /already quantized/.test(s)));
  ok("partial is told", /time limit/.test(f[f.length - 1]) && !l.some((s) => /time limit/.test(s)));
  const none = P.lines(Object.assign({}, QUANT, { e4m3: null, e5m2: null }));
  ok("no error measured", none.some((s) => /could not be measured/.test(s)) && !none.some((s) => /moves them/.test(s)));
  const n = P.notes(QUANT);
  ok("notes: layouts first", /448/.test(n[0]) && /57344/.test(n[0]));
  ok("notes: worst tensor", n[1] === "The tensor that moves most: blk.3.attn_q.weight (3.1% with E4M3, 6.0% with E5M2).");
  ok("notes: sample", n[2] === "198 of 310 tensors were sampled (about 24 rows each) in 1234 ms. The model was not run.");
  ok("notes: nothing skipped", n.length === 3);
  const nf = P.notes(FLOAT);
  ok("notes: skipped and no worst", nf.length === 3 && /^1 tensors have a type/.test(nf[2]) && !nf.some((s) => /moves most/.test(s)));
  ok("reasons", P.reasonKey({ reason: "no_model" }) === "lowp_none" && P.reasonKey({ reason: "not_gguf" }) === "lowp_not_gguf" && P.reasonKey({ reason: "busy" }) === "lowp_busy" && P.reasonKey({ reason: "cancelled" }) === "lowp_failed" && P.reasonKey(null) === "lowp_failed");
  // the three plain sentences: what FP8 is for, that nothing here computes in it, that this is no speed claim
  ok("sentence: what for", /training/i.test(P.EN.lowp_what) && /graphics cards/.test(P.EN.lowp_what));
  ok("sentence: no processor", /No processor Buriti is made for computes in FP8/.test(P.EN.lowp_nocpu) && /no FP8 engine/.test(P.EN.lowp_nocpu));
  ok("sentence: not a speed claim", /explanation, not a speed test/.test(P.EN.lowp_noclaim));
  return out;
}

test("the pure part gives the texts and numbers the panel shows", () => {
  const bad = checks(load(SRC));
  assert.deepStrictEqual(bad, [], "failed: " + bad.join(", "));
});

test("every planted bug in the source is caught", () => {
  const mutants = [
    ["a quantized file is said to be compared with floats", (s) => s.replace('(r.reference === "file" ? out.file : out.dequantized)', '(r.reference !== "missing" ? out.file : out.dequantized)')],
    ["the extra-error sentence is dropped", (s) => s.replace('if (g.dequantized.length) out.push(', 'if (false) out.push(')],
    ["the size ratio upside down", (s) => s.replace("d.fp8_bytes / d.file_bytes : null", "d.file_bytes / d.fp8_bytes : null")],
    ["larger and smaller swapped", (s) => s.replace('if (x >= 1.05) return fill(tx("lowp_fp8_larger")', 'if (x >= 1.05) return fill(tx("lowp_fp8_smaller")')],
    ["the error shown as a fraction, not a percentage", (s) => s.replace("const p = 100 * x;", "const p = x;")],
    ["E4M3 and E5M2 swapped in the sentence", (s) => s.replace("{ e4m3: pct(d.e4m3), e5m2: pct(d.e5m2) }", "{ e4m3: pct(d.e5m2), e5m2: pct(d.e4m3) }")],
    ["E5M2 column shows E4M3", (s) => s.replace('e5m2: typeof r.e5m2 === "number" ? pct(r.e5m2)', 'e5m2: typeof r.e5m2 === "number" ? pct(r.e4m3)')],
    ["the FP8 column shows the size in the file", (s) => s.replace("fp8: fmtBytes(r.fp8_bytes),", "fp8: fmtBytes(r.bytes),")],
    ["a megabyte of 1024 * 1024", (s) => s.replace('["MB", 1e6]', '["MB", 1048576]')],
    ["partial is not told", (s) => s.replace('if (d.partial) out.push(tx("lowp_partial"));', "")],
    ["a row that was not measured shows a reference", (s) => s.replace('ref: typeof r.e4m3 !== "number" ? "" : tx(', 'ref: false ? "" : tx(')],
    ["busy reads as a failure", (s) => s.replace('r === "busy" ? "lowp_busy"', 'r === "busy" ? "lowp_failed"')],
    ["the sample counts one run", (s) => s.replace("d.sample.runs * d.sample.rows", "d.sample.rows")],
  ];
  for (const [name, f] of mutants) {
    const m = f(SRC);
    assert.notStrictEqual(m, SRC, "the mutant '" + name + "' did not change the source (the pattern moved)");
    assert.ok(checks(load(m)).length > 0, "the planted bug '" + name + "' was not caught");
  }
});

test("the field names the page reads are the ones the server writes", () => {
  const rs = read("src", "lowprec", "measure.rs");
  const body = rs.slice(rs.indexOf("pub fn to_json"), rs.indexOf("pub fn unavailable"));
  const written = new Set([...body.matchAll(/"([a-z0-9_]+)":/g)].map((m) => m[1]));
  for (const k of ["available", "model", "tensors", "measured", "skipped", "partial", "ms", "elements", "file_bytes", "bpw", "fp8_bytes", "e4m3", "e5m2", "worst", "sample", "rows", "format", "reference", "bytes", "name", "runs"]) {
    assert.ok(written.has(k), "to_json does not write '" + k + "'");
  }
  // every field of the answers used above exists in the server's answer, and every field the page reads from `d.` or `r.` too
  for (const k of [...Object.keys(QUANT), ...Object.keys(QUANT.rows[0]), ...Object.keys(QUANT.worst), ...Object.keys(QUANT.sample)]) assert.ok(written.has(k), "the test uses a field the server does not write: " + k);
  // (the pure part only: below it `r` is a row already turned into texts)
  const code = SRC.slice(0, SRC.indexOf("// ---- the page")).replace(/\/\/.*$/gm, "");
  assert.ok(code.length > 2000);
  for (const m of code.matchAll(/\b(?:d|r)\.([a-z0-9_]+)\b/g)) {
    if (m[1] === "reason") continue; // the answer of `measure::unavailable`
    assert.ok(written.has(m[1]), "the page reads '" + m[1] + "', which the server does not write");
  }
  assert.ok(/"available": false, "reason": reason/.test(rs), "the shape of an unavailable answer");
  // the two reference words
  assert.ok(rs.includes('"file"') && rs.includes('"dequantized"'));
  // the reasons the route can give all have a text
  const apiRs = read("src", "lowprec", "api.rs");
  const reasons = new Set([...apiRs.matchAll(/unavailable\("([a-z_]+)"\)/g)].map((m) => m[1]));
  assert.deepStrictEqual([...reasons].sort(), ["busy", "cancelled", "failed", "no_model", "not_gguf"]);
});

test("the page has the box, the script and the Help link; the server has the routes; no HTML strings are built", () => {
  assert.ok(/<details id="lowp-box">\s*<summary data-i18n="lowp_title"><\/summary>\s*<div id="lowp-body"><\/div>\s*<\/details>/.test(INDEX), "the box");
  assert.ok(INDEX.indexOf('<details id="lowp-box">') > INDEX.indexOf('<details id="mem-box">') && INDEX.indexOf('<details id="lowp-box">') < INDEX.indexOf('<details id="js-box">'), "right after the memory box");
  assert.ok(INDEX.includes('<script src="/lowprec.js"></script>'), "the script tag");
  assert.ok(INDEX.indexOf('<script src="/lowprec.js"></script>') > INDEX.indexOf('<script src="/memory.js"></script>'), "after memory.js, which owns the data-goto links");
  assert.ok(!/innerHTML|insertAdjacentHTML|document\.write/.test(SRC.replace(/\/\/.*$/gm, "")), "no HTML strings");
  // Help: the paragraph on low precision is followed by a link that opens the box of the Chat screen
  const help = INDEX.slice(INDEX.indexOf('data-i18n="dsh_low"'), INDEX.indexOf('data-i18n="dsh_dist_h"'));
  assert.ok(/<button type="button" class="linkbtn" data-goto="chat" data-open="lowp-box" data-i18n="dsh_go_low"><\/button>/.test(help), "the Help link");
  assert.ok(/<section id="s-chat"/.test(INDEX));
  // every text the script asks for has an English fallback, and every fallback is used
  const P = load(SRC);
  const asked = new Set([...SRC.matchAll(/tx\("([a-z0-9_]+)"/g)].map((m) => m[1]));
  for (const k of ["lowp_fp8_larger", "lowp_fp8_smaller", "lowp_fp8_same", "lowp_ref_s_file", "lowp_ref_s_dequant", "lowp_none", "lowp_not_gguf", "lowp_busy", "lowp_failed"]) asked.add(k);
  for (const k of asked) assert.ok(typeof P.EN[k] === "string" && P.EN[k].length > 0, "no English text for " + k);
  for (const k of Object.keys(P.EN)) assert.ok(asked.has(k) || SRC.split('"' + k + '"').length > 1, "the text " + k + " is never used");
  // placeholders of every text are filled by a caller that names them
  for (const [k, v] of Object.entries(P.EN)) for (const m of v.matchAll(/\{(\w+)\}/g)) assert.ok(new RegExp("\\b" + m[1] + "\\b").test(SRC.replace(v, "")), k + ": nobody fills {" + m[1] + "}");
  // the server: the API route, its owner-only row, the script route and the development list
  assert.ok(read("src", "lowprec", "api.rs").includes('.route("/lowprec/model", get(model))'));
  assert.ok(/\("\/api\/lowprec", OWNER\)/.test(read("src", "lan.rs")), "the owner-only row of ROUTE_CLASSES");
  const server = read("src", "server.rs");
  assert.ok(server.includes(".merge(crate::lowprec::api::routes())") && server.includes('.route("/lowprec.js", get(|| async { js(web!("lowprec.js")) }))'));
  assert.ok(read("src", "webdev.rs").includes('"lowprec.js"'));
  assert.ok(/^mod lowprec;/m.test(read("src", "main.rs")));
});
