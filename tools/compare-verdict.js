// P11: ONE verdict for a comparison of the own engine with the pinned llama.cpp (tokens, chat prompt ids, logits).
// Pure reading of files: nothing is started here. tools/compare-model.ps1 runs the two existing scripts and then calls this.
//   node tools/compare-verdict.js --log FILE [--model FILE.gguf | --kind float|quant] [--dumps DIR --tag T --float-tag U] [--no-chat] [--json]
// FILE is the saved output of tools/compare-tokens.ps1 and tools/compare-logits.ps1.
// Exit: 0 same or within noise, 1 mismatch, 2 undecided, 3 incomplete, 4 wrong usage.
"use strict";
const fs = require("fs");
const path = require("path");
const C = require("./ci-compare.js");

// Thresholds, from the practice recorded in docs/DECISIONS.md. They are printed with every verdict.
const TH = {
  STRICT_MAX: 0.0035, // F16 control: max |dlogprob| 0.0006 to 0.0034 accepted as "matches" (bar "~0.003", top-10 in the same order)
  FLOAT_ROUNDING_MEAN: 0.02, // float file read by a second path: mean 0.0187 (Gemma 3 bf16) was accepted; D167 0.013 to 0.027 was not the strict bar
  QUANT_MEAN: 0.25, // quantised file, direct comparison: usual range 0.05 to 0.2 (activation quantisation, D39)
  QUANT_MEAN_UPPER: 0.7, // D53: 0.65 seen with equal errors in both engines; only the float model can judge
  RATIO: 1.25, // error against the float model, own / llama.cpp: about 1.0 expected
  RATIO_FLOOR: 0.05, // smallest excess of mean |dlogprob| the method can resolve (0.05 to 0.15, D323)
  MIN_TEXTS: 4,
  CONVERSATIONS: 3,
};
const SEVERITY = { same: 0, noise: 1, undecided: 2, incomplete: 3, mismatch: 4 };
const worst = (list) => list.reduce((a, b) => (SEVERITY[b] > SEVERITY[a] ? b : a), "same");

const num = (s) => (s === undefined ? null : Number(s.replace(",", ".")));

function decode(buf) {
  let t = buf.length > 1 && buf[0] === 0xff && buf[1] === 0xfe ? buf.toString("utf16le") : buf.toString("utf8");
  if (t.charCodeAt(0) === 0xfeff) t = t.slice(1);
  return t.split(String.fromCharCode(0)).join("");
}

// ---------------------------------------------------------------- the saved log
const ROW_RE = /^\s*(t\d\w*)\s+(\d+)\s+(\d+)\s+(True|False)\s+(True|False)(?:\s+([\d.,E-]+)\s+([\d.,E-]+))?\s*$/;
function parseLog(text) {
  const out = { tokens: null, textDiffs: [], chats: {}, sections: [], errors: [] };
  let section = null;
  const chat = (c) => (out.chats[c] = out.chats[c] || { text: null, ids: null });
  for (const line of String(text).split(/\r?\n/)) {
    let m;
    if ((m = /^Tokenizacao identica em (\d+) de (\d+) textos/.exec(line))) out.tokens = { identical: +m[1], total: +m[2] };
    else if ((m = /^texto (\d+): DIFERENTE/.exec(line))) out.textDiffs.push(+m[1]);
    else if ((m = /^conversa (\d+): prompt de chat (IDENTICO|DIFERENTE)/.exec(line))) chat(+m[1]).text = m[2] === "IDENTICO" ? "same" : "diff";
    else if ((m = /^conversa (\d+): ids do prompt (IDENTICOS|DIFERENTES)/.exec(line))) chat(+m[1]).ids = m[2] === "IDENTICOS" ? "same" : "diff";
    else if ((m = /^=== (\S+) \(/.exec(line))) { section = { tag: m[1], rows: [] }; out.sections.push(section); }
    else if ((m = ROW_RE.exec(line))) {
      if (!section) { section = { tag: "?", rows: [] }; out.sections.push(section); }
      section.rows.push({ name: m[1], tokens: +m[2], llamaTokens: +m[3], top1: m[4] === "True", order: m[5] === "True", max: num(m[6]), mean: num(m[7]) });
    } else if (/^(ERROR:|error(\[E\d+\])?:|thread .* panicked)/.test(line)) out.errors.push(line.slice(0, 300));
  }
  return out;
}

// the section to judge: the one of --tag, else the first that is neither the float reference nor the float-activation diagnostic
function primarySection(log, tag) {
  if (tag) return log.sections.find((s) => s.tag === tag) || null;
  return log.sections.find((s) => s.rows.length && !/-(float|floatact)$/.test(s.tag)) || null;
}

const isFloatName = (file) => /(^|[-_.])(f16|fp16|bf16|f32|float16|float32)(?=[-_.]|$)/i.test(path.basename(String(file)).replace(/\.gguf$/i, ""));

// ---------------------------------------------------------------- errors against the float model, from the dumps of compare-logits.ps1
function parseDump(text) {
  const ids = (/^IDS (\S+)/m.exec(text) || [])[1] || null;
  const top = [];
  for (const m of text.matchAll(/^TOP (\d+) (-?[\d.]+(?:E-?\d+)?)\s*$/gm)) top.push({ token: m[1], lp: Number(m[2]) });
  return { ids, top };
}
function errorsAgainstFloat(dir, tag, floatTag) {
  let names;
  try { names = fs.readdirSync(dir); } catch (_) { return { why: "the dump folder cannot be read" }; }
  const head = "buriti_" + tag + "_";
  const texts = names.filter((n) => n.startsWith(head) && /^t\d\w*\.txt$/.test(n.slice(head.length))).map((n) => n.slice(head.length, -4)).sort();
  if (!texts.length) return { why: "no dump of the own engine for tag " + tag };
  const own = [], llama = [];
  const read = (n) => parseDump(decode(fs.readFileSync(path.join(dir, n))));
  for (const t of texts) {
    let a, q, f, fo;
    try {
      a = read(`buriti_${tag}_${t}.txt`); q = read(`llama_${tag}_${t}.txt`); f = read(`llama_${floatTag}_${t}.txt`); fo = read(`buriti_${floatTag}_${t}.txt`);
    } catch (_) { return { why: "a dump of text " + t + " is missing" }; }
    if (a.ids !== fo.ids) return { why: "the prompt ids of text " + t + " differ between the quantised and the float run" };
    const s1 = C.positionStats(a.top, f.top, { k: 10, mode: "s" }), s2 = C.positionStats(q.top, f.top, { k: 10, mode: "s" });
    if (!s1 || !s2) return { why: "an empty top list in text " + t };
    own.push(s1); llama.push(s2);
  }
  const o = C.aggregate(own), l = C.aggregate(llama);
  return { texts: texts.length, own: o.mean_abs_dlogprob, llama: l.mean_abs_dlogprob, ratio: C.errorRatio(o, l) };
}

// ---------------------------------------------------------------- verdicts of the three parts
function judgeTokens(log) {
  if (!log.tokens || !log.tokens.total) return { status: "incomplete", why: "no tokenizer result in the log" };
  const t = log.tokens;
  if (t.identical < t.total || log.textDiffs.length) return { status: "mismatch", why: `token ids differ in ${t.total - t.identical} of ${t.total} texts` };
  return { status: "same", why: `token ids identical in ${t.identical} of ${t.total} texts` };
}
function judgeChat(log, { noChat = false } = {}) {
  if (noChat) return { status: "same", why: "not compared (--no-chat)", skipped: true };
  const ids = Object.keys(log.chats).map((c) => log.chats[c].ids);
  const differ = ids.filter((x) => x === "diff").length;
  if (differ) return { status: "mismatch", why: `prompt ids differ in ${differ} of ${ids.length} conversations` };
  const same = ids.filter((x) => x === "same").length;
  if (same < TH.CONVERSATIONS) return { status: "incomplete", why: `prompt ids compared in ${same} of ${TH.CONVERSATIONS} conversations` };
  const textOnly = Object.values(log.chats).filter((c) => c.text === "diff").length;
  return { status: "same", why: `prompt ids identical in ${same} conversations` + (textOnly ? ` (the TEXT differs in ${textOnly}: the ids decide)` : "") };
}
function judgeLogits(section, { float = false, floatErrors = null } = {}) {
  if (!section || section.rows.length < TH.MIN_TEXTS) return { status: "incomplete", why: `logits of fewer than ${TH.MIN_TEXTS} texts in the log` };
  const rows = section.rows;
  const other = rows.filter((r) => r.llamaTokens !== r.tokens);
  if (other.length) return { status: "incomplete", why: `llama.cpp evaluated another number of tokens in ${other.map((r) => r.name).join(", ")} (a BOS?): not the same prompt` };
  const none = rows.filter((r) => r.mean === null || !isFinite(r.mean) || r.max === null || !isFinite(r.max));
  if (none.length) return { status: "mismatch", why: `no token shared by the two top-10 lists (or unreadable numbers) in ${none.map((r) => r.name).join(", ")}` };
  const mean = rows.reduce((a, r) => a + r.mean, 0) / rows.length;
  const max = Math.max(...rows.map((r) => r.max));
  const top1 = rows.filter((r) => r.top1).length;
  const nums = `mean |dlogprob| ${mean.toFixed(4)}, max ${max.toFixed(4)}, top-1 equal in ${top1} of ${rows.length} texts`;
  const allTop1 = top1 === rows.length;
  if (allTop1 && max <= TH.STRICT_MAX && rows.every((r) => r.order)) return { status: "same", why: nums + ", top-10 in the same order" };
  if (float) {
    if (allTop1 && mean <= TH.FLOAT_ROUNDING_MEAN) return { status: "noise", why: nums + ": float rounding level, NOT the strict F16 bar, so it does not prove the architecture by itself" };
    return { status: "mismatch", why: nums + ": too large for a float file" };
  }
  if (floatErrors) {
    if (floatErrors.why) return { status: "incomplete", why: "float reference asked but not usable: " + floatErrors.why };
    const e = `${nums}; error against the float model: own ${floatErrors.own}, llama.cpp ${floatErrors.llama}, ratio ${floatErrors.ratio}`;
    if (floatErrors.ratio === null) return { status: "incomplete", why: e + " (ratio not computable)" };
    if (floatErrors.ratio <= TH.RATIO) return { status: "noise", why: e };
    if (floatErrors.own - floatErrors.llama <= TH.RATIO_FLOOR) return { status: "noise", why: e + ` (the excess is below the ${TH.RATIO_FLOOR} the method resolves)` };
    return { status: "mismatch", why: e };
  }
  if (allTop1 && mean <= TH.QUANT_MEAN) return { status: "noise", why: nums };
  if (mean <= TH.QUANT_MEAN_UPPER) return { status: "undecided", why: nums + ": run again with the F16 file (-FloatModel) and compare each engine against it" };
  return { status: "mismatch", why: nums + ": larger than any quantisation noise seen" };
}

const LABEL = { same: "SAME", noise: "WITHIN QUANTISATION NOISE", undecided: "UNDECIDED", incomplete: "INCOMPLETE", mismatch: "MISMATCH" };
const EXIT = { same: 0, noise: 0, mismatch: 1, undecided: 2, incomplete: 3 };

function judge(text, opts = {}) {
  const log = parseLog(text);
  const section = primarySection(log, opts.tag);
  const float = !!opts.float;
  const tokens = judgeTokens(log), chat = judgeChat(log, opts), logits = judgeLogits(section, { float, floatErrors: float ? null : opts.floatErrors || null });
  const parts = { tokens, chat, logits };
  let status = worst([tokens.status, chat.status, logits.status]);
  if (log.errors.length && SEVERITY[status] < SEVERITY.incomplete) status = "incomplete";
  const label = float && status === "noise" ? "WITHIN FLOAT ROUNDING" : LABEL[status];
  return { status, label, exit: EXIT[status], kind: float ? "float" : "quantised", parts, errors: log.errors };
}

function thresholdsText(float) {
  return float
    ? `Thresholds (float file): SAME = token and prompt ids identical, max |dlogprob| <= ${TH.STRICT_MAX}, top-10 in the same order; WITHIN ROUNDING = top-1 equal and mean <= ${TH.FLOAT_ROUNDING_MEAN}; otherwise MISMATCH. Any id difference = MISMATCH.`
    : `Thresholds (quantised file): SAME = max |dlogprob| <= ${TH.STRICT_MAX} and same top-10 order; with a float reference: noise when own/llama.cpp error <= ${TH.RATIO} or the excess <= ${TH.RATIO_FLOOR}; without one: noise when every top-1 is equal and mean <= ${TH.QUANT_MEAN}, UNDECIDED up to ${TH.QUANT_MEAN_UPPER}, above it MISMATCH. Any id difference = MISMATCH.`;
}
function render(v) {
  const L = [`VERDICT: ${v.label} (${v.kind} file)`];
  L.push(`  tokenizer : ${v.parts.tokens.status} - ${v.parts.tokens.why}`);
  L.push(`  chat ids  : ${v.parts.chat.status} - ${v.parts.chat.why}`);
  L.push(`  logits    : ${v.parts.logits.status} - ${v.parts.logits.why}`);
  for (const e of v.errors) L.push("  error in the log: " + e);
  L.push(thresholdsText(v.kind === "float"));
  L.push("Scope: a few fixed texts, one position each. It finds decoding errors; it does not measure answer quality or speed.");
  return L.join("\n");
}

function main(argv) {
  const arg = (n) => { const i = argv.indexOf("--" + n); return i >= 0 && i + 1 < argv.length ? argv[i + 1] : ""; };
  const logFile = arg("log"), model = arg("model"), kind = arg("kind");
  if (!logFile || (!model && !kind) || (kind && kind !== "float" && kind !== "quant")) {
    console.error("usage: node tools/compare-verdict.js --log FILE (--model FILE.gguf | --kind float|quant) [--dumps DIR --tag T --float-tag U] [--no-chat] [--json]");
    return 4;
  }
  let text;
  try { text = decode(fs.readFileSync(logFile)); } catch (_) { console.error("cannot read the log"); return 4; }
  const tag = arg("tag"), floatTag = arg("float-tag"), dumps = arg("dumps");
  const floatErrors = floatTag ? (dumps && tag ? errorsAgainstFloat(dumps, tag, floatTag) : { why: "--float-tag needs --dumps and --tag" }) : null;
  const v = judge(text, { float: kind ? kind === "float" : isFloatName(model), tag, noChat: argv.includes("--no-chat"), floatErrors });
  console.log(argv.includes("--json") ? JSON.stringify(v, null, 1) : render(v));
  return v.exit;
}

module.exports = { TH, decode, parseLog, primarySection, isFloatName, parseDump, errorsAgainstFloat, judge, render };
if (require.main === module) process.exit(main(process.argv.slice(2)));
