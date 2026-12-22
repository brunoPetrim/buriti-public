// Tests of the pure logic of the "Ask a spreadsheet" panel (web/sheets.js) and of its wiring: no browser, no server. The scenarios take the logic object, so
// the same checks also run against a MUTATED copy of the source with a bug planted on purpose (an .xls that is let through, a file of exactly the size limit
// that is refused, a Ask button that works while busy, numbers aligned to the wrong side, a result repainted/not repainted by mistake, a file name that is not
// encoded in the address...). Each planted bug must make its scenario fail. Also checks that every text the panel asks for exists in English (the app's own
// table, or this round's NEW-I18N-KEYS.json before the lead merged it), that the error codes of the Rust side have texts, that the limits match the Rust
// constants and that the page rules hold (no <section> inside the screen, no HTML built from text, the wiring in the page and the server).
// Run: node --test tools/sheets.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const rd = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = rd("web", "sheets.js");
const INDEX = rd("web", "index.html");

function load(src) {
  const mod = { exports: {} };
  new Function("module", src)(mod);
  return mod.exports;
}
const L = load(SRC);

// ------------------------------------------------------------------------------------------------ scenarios (take the logic object)
function kindScenario(X) {
  assert.equal(X.fileKind("data.CSV"), "csv");
  assert.equal(X.fileKind("a.tsv"), "csv");
  assert.equal(X.fileKind("notes.txt"), "csv");
  assert.equal(X.fileKind("book.xlsx"), "xlsx");
  assert.equal(X.fileKind("book.xlsm"), "xlsx");
  assert.equal(X.fileKind("old.xls"), "xls", "an old Excel file is known as such");
  assert.equal(X.fileKind("photo.png"), "");
  assert.equal(X.fileKind("noext"), "");
  assert.equal(X.fileKind(""), "");
}

function openScenario(X) {
  assert.equal(X.whyNotOpen(null), "sheet_why_file");
  assert.equal(X.whyNotOpen({ name: "old.xls", size: 10 }), "err_sheet_xls", "old .xls is refused before it is sent");
  assert.equal(X.whyNotOpen({ name: "x.png", size: 10 }), "sheet_why_kind");
  assert.equal(X.whyNotOpen({ name: "a.csv", size: X.MAX_FILE_BYTES }), "", "a file of exactly the limit is fine");
  assert.equal(X.whyNotOpen({ name: "a.csv", size: X.MAX_FILE_BYTES + 1 }), "err_sheet_big");
  assert.equal(X.whyNotOpen({ name: "a.xlsx", size: 1000 }), "");
}

function pathScenario(X) {
  assert.equal(X.openPath("a b&c.csv", "", null), "/sheets/open?name=a%20b%26c.csv");
  assert.equal(X.openPath("x.xlsx", "Q1 2024", true), "/sheets/open?name=x.xlsx&sheet=Q1%202024&header=true");
  assert.equal(X.openPath("x.csv", null, false), "/sheets/open?name=x.csv&header=false", "false is sent, it is not the same as not saying");
}

function askScenario(X) {
  const info = { id: "abc" };
  assert.equal(X.whyNotAsk({ info: null, question: "q", busy: false }), "sheet_why_file");
  assert.equal(X.whyNotAsk({ info, question: "   ", busy: false }), "sheet_why_question");
  assert.equal(X.whyNotAsk({ info, question: "total?", busy: true }), "sheet_why_busy", "a second question while one is running is refused");
  assert.equal(X.whyNotAsk({ info, question: "x".repeat(X.MAX_QUESTION_CHARS + 1), busy: false }), "sheet_why_long");
  assert.equal(X.whyNotAsk({ info, question: "x".repeat(X.MAX_QUESTION_CHARS), busy: false }), "");
  assert.equal(X.whyNotAsk({ info, question: " total per region ", busy: false }), "");
}

function alignScenario(X) {
  assert.equal(X.alignOf("integer"), "end");
  assert.equal(X.alignOf("decimal"), "end");
  assert.equal(X.alignOf("text"), "start");
  assert.equal(X.alignOf("date"), "start");
  const m = X.tableModel([{ name: "Region", type: "text" }, { name: "total", type: "decimal" }], [["North", "15.20"], ["South", ""], ["East", null]]);
  assert.deepEqual(m.head, [{ text: "Region", align: "start" }, { text: "total", align: "end" }]);
  assert.equal(m.body.length, 3);
  assert.deepEqual(m.body[0][1], { text: "15.20", align: "end", empty: false });
  assert.equal(m.body[1][1].empty, true, "an empty cell is marked, the page writes a dash");
  assert.equal(m.body[2][1].empty, true);
  assert.deepEqual(X.tableModel(null, null), { head: [], body: [] });
}

function schemaScenario(X) {
  const info = { columns: [{ name: "Date", type: "date" }, { name: "Qty", type: "integer" }], sample: [["2024-01-05", "2"], ["2024-01-17", ""], ["2024-02-03", "5"]] };
  const r = X.schemaRows(info);
  assert.equal(r.length, 2);
  assert.deepEqual(r[0], { name: "Date", type: "date", examples: ["2024-01-05", "2024-01-17", "2024-02-03"] });
  assert.deepEqual(r[1].examples, ["2", "5"], "empty examples are left out");
  assert.deepEqual(X.schemaRows(null), []);
}

function noteScenario(X) {
  assert.deepEqual(X.usedNote({ used: new Array(20).fill({}), matched: 134 }), { key: "sheet_used_part", vars: { shown: "20", total: "134" } });
  assert.deepEqual(X.usedNote({ used: new Array(5).fill({}), matched: 5 }), { key: "sheet_used_all", vars: { shown: "5", total: "5" } });
  assert.equal(X.resultNote({ rows: [1, 2], total_rows: 2 }), null);
  assert.deepEqual(X.resultNote({ rows: new Array(100).fill([]), total_rows: 340 }), { key: "sheet_result_cut", vars: { shown: "100", total: "340" } });
}

function sigScenario(X) {
  const a = { answer: "x", plain: ["p"], columns: [], rows: [["1"]], total_rows: 1, matched: 1, retried: false, used: [] };
  assert.equal(X.resultSig(a), X.resultSig(JSON.parse(JSON.stringify(a))), "the same result has the same signature (no repaint)");
  assert.notEqual(X.resultSig(a), X.resultSig({ ...a, rows: [["2"]] }), "a different result row repaints");
  assert.notEqual(X.resultSig(a), X.resultSig({ ...a, answer: "y" }));
  assert.equal(X.resultSig(null), "");
  assert.deepEqual(X.planLines({ plain: ["Show: a", 5] }), ["Show: a", "5"]);
  assert.deepEqual(X.planLines(null), []);
}

function smallScenario(X) {
  const GB = 1024 * 1024 * 1024;
  // the notice goes with every refusal of the checks, and only with those (not with a file or engine error)
  assert.equal(X.isRefusal(JSON.stringify({ code: "err_sheet_query", args: ["x"], en: "e" })), true);
  assert.equal(X.isRefusal(JSON.stringify({ code: "err_sheet_model", args: [], en: "e" })), true);
  assert.equal(X.isRefusal(JSON.stringify({ code: "err_sheet_big", args: ["10"], en: "e" })), false);
  assert.equal(X.isRefusal("The engine is not ready."), false);
  assert.equal(X.isRefusal(null), false);
  assert.equal(X.showSmallNote({ refused: true }), true);
  assert.equal(X.showSmallNote({ refused: false }), false);
  // on the first attach only a model under 2.5 GB when the catalog does not know it (exactly 2.5 GB is not small); an unknown size says nothing
  assert.equal(X.showSmallNote({ firstAttach: true, bytes: 1.2 * GB }), true);
  assert.equal(X.showSmallNote({ firstAttach: true, bytes: 2.2 * GB }), true);
  assert.equal(X.showSmallNote({ firstAttach: true, bytes: 2.5 * GB }), false);
  assert.equal(X.showSmallNote({ firstAttach: true, bytes: 4.5 * GB }), false);
  assert.equal(X.showSmallNote({ firstAttach: true, bytes: null }), false);
  assert.equal(X.showSmallNote({ firstAttach: false, bytes: 1 * GB }), false);
  // the size of the model that is set: from the list, not from a path, not when unknown
  const list = [{ name: "a.gguf", size: 700 * 1024 * 1024 }, { name: "b.gguf", size: 5 * GB }];
  assert.equal(X.modelBytes({ model: "a.gguf" }, list), 700 * 1024 * 1024);
  assert.equal(X.modelBytes({ model: "b.gguf" }, list), 5 * GB);
  assert.equal(X.modelBytes({ model: "a.gguf", model_path: "C:/x/y.gguf" }, list), null);
  assert.equal(X.modelBytes({ model: "c.gguf" }, list), null);
  assert.equal(X.modelBytes({ model: "a.gguf" }, null), null);
  assert.equal(X.modelBytes(null, list), null);
  // the parameters from the catalog decide when it knows the model (3 billion or fewer is small), whatever the file size says
  assert.equal(X.showSmallNote({ firstAttach: true, paramsB: 0.6, bytes: 5 * GB }), true);
  assert.equal(X.showSmallNote({ firstAttach: true, paramsB: 3, bytes: 5 * GB }), true);
  assert.equal(X.showSmallNote({ firstAttach: true, paramsB: 3.1, bytes: 1 * GB }), false);
  assert.equal(X.showSmallNote({ firstAttach: true, paramsB: 7.89, bytes: null }), false);
  assert.equal(X.showSmallNote({ firstAttach: false, paramsB: 0.5 }), false);
  assert.equal(X.parseParamsB("4.2B"), 4.2);
  assert.equal(X.parseParamsB("258M"), 0.258);
  assert.equal(X.parseParamsB("35B-A3B"), 35);
  assert.equal(X.parseParamsB(""), null);
  assert.equal(X.parseParamsB(null), null);
  assert.equal(X.parseParamsB("many"), null);
  const cat = [{ file: "Small-0.6B-Q4_K_M.gguf", params: "0.6B" }, { file: "Big-8B-Q4_K_M.gguf", params: "8B" }, { file: "NoParams.gguf" }];
  assert.equal(X.modelParamsB({ model: "Small-0.6B-Q4_K_M.gguf" }, cat), 0.6);
  assert.equal(X.modelParamsB({ model: "x", model_path: "C:/models/Big-8B-Q4_K_M.GGUF" }, cat), 8, "a file picked by path is found by its file name");
  assert.equal(X.modelParamsB({ model: "NoParams.gguf" }, cat), null);
  assert.equal(X.modelParamsB({ model: "other.gguf" }, cat), null);
  assert.equal(X.modelParamsB({ model: "Small-0.6B-Q4_K_M.gguf" }, null), null);
  assert.equal(X.modelParamsB(null, cat), null);
  // what the program repaired
  assert.deepEqual(X.repairLines({ repairs: ["a", 5] }), ["a", "5"]);
  assert.deepEqual(X.repairLines({}), []);
  assert.deepEqual(X.repairLines(null), []);
  const a = { answer: "x", plain: ["p"], columns: [], rows: [["1"]], total_rows: 1, matched: 1, retried: false, used: [], repairs: [] };
  assert.notEqual(X.resultSig(a), X.resultSig({ ...a, repairs: ["fixed"] }), "a repaired result repaints so the repairs are shown");
}

// A34: the evidence that comes with every answer, the warning when the query leaves out what the question names, the choice of a column
function evidenceScenario(X) {
  assert.deepEqual(X.warningLines({ warnings: ["a", 5] }), ["a", "5"]);
  assert.deepEqual(X.warningLines({}), []);
  assert.deepEqual(X.warningLines(null), []);
  const res = { cols_used: [{ name: "Amount", type: "decimal", roles: ["aggregate"] }, { name: "Region", type: "text", roles: ["filter", "group", "unknown"] }, { name: "Product", type: "text", roles: ["shown"] }] };
  assert.deepEqual(X.colsUsedModel(res), [
    { name: "Amount", type: "decimal", roleKeys: ["sheet_role_aggregate"] },
    { name: "Region", type: "text", roleKeys: ["sheet_role_filter", "sheet_role_group"] },
    { name: "Product", type: "text", roleKeys: ["sheet_role_shown"] },
  ]);
  assert.deepEqual(X.colsUsedModel(null), []);
  assert.deepEqual(X.matchedNote({ matched: 2, table_rows: 4 }), { key: "sheet_matched", vars: { matched: "2", total: "4" } });
  assert.deepEqual(X.matchedNote({ matched: 4, table_rows: 4 }), { key: "sheet_matched_all", vars: { matched: "4", total: "4" } });
  assert.equal(X.matchedNote({ matched: 0, table_rows: 4 }).key, "sheet_matched", "zero rows matched is a number too");
  assert.equal(X.matchedNote({ matched: 2 }), null);
  assert.equal(X.matchedNote(null), null);
  assert.equal(X.chooseOf({ choose: null }), null);
  assert.equal(X.chooseOf({}), null);
  assert.equal(X.chooseOf({ choose: { word: "date", options: [] } }), null, "no options, no choice to show");
  assert.deepEqual(X.chooseOf({ choose: { word: "date", options: [{ name: "Order Date", type: "date" }, { name: "Ship Date", type: "date" }] } }), { word: "date", options: [{ name: "Order Date", type: "date" }, { name: "Ship Date", type: "date" }] });
  assert.equal(X.chooseQuestion(" latest date ", "date", "Order Date"), 'latest date (date: "Order Date")');
  assert.equal(X.whyNotAsk({ info: { id: "a" }, question: X.chooseQuestion("latest date", "date", "Order Date"), busy: false }), "", "the amended question can be asked");
  const a = { answer: "x", plain: ["p"], columns: [], rows: [["1"]], total_rows: 1, matched: 1, retried: false, used: [], repairs: [], warnings: [], cols_used: [], table_rows: 1, choose: null };
  assert.notEqual(X.resultSig(a), X.resultSig({ ...a, warnings: ["w"] }), "a warning repaints the card");
  assert.notEqual(X.resultSig(a), X.resultSig({ ...a, cols_used: [{ name: "A", type: "text", roles: [] }] }));
  assert.notEqual(X.resultSig(a), X.resultSig({ ...a, choose: { word: "d", options: [{ name: "A", type: "date" }] } }));
}

const SCENARIOS = { kindScenario, openScenario, pathScenario, askScenario, alignScenario, schemaScenario, noteScenario, sigScenario, smallScenario, evidenceScenario };
for (const [name, fn] of Object.entries(SCENARIOS)) test("the logic: " + name, () => fn(L));

// ------------------------------------------------------------------------------------------------ planted bugs (each must be caught)
const PLANTS = [
  ["an .xls is let through", 'if (ext === "xls") return "xls";', 'if (ext === "xls") return "csv";', "kindScenario"],
  ["the size limit is off by one", "if (file.size > MAX_FILE_BYTES) return", "if (file.size >= MAX_FILE_BYTES) return", "openScenario"],
  ["the file name is not encoded", 'encodeURIComponent(String(name || ""))', 'String(name || "")', "pathScenario"],
  ["false is not sent for the header", 'if (header === true || header === false) q.push("header=" + header);', "if (header) q.push(\"header=\" + header);", "pathScenario"],
  ["the Ask button works while busy", 'if (st.busy) return "sheet_why_busy";', "", "askScenario"],
  ["the question limit is off by one", "if (q.length > MAX_QUESTION_CHARS)", "if (q.length >= MAX_QUESTION_CHARS)", "askScenario"],
  ["numbers are aligned to the start", 'isNumType(ty) ? "end" : "start"', 'isNumType(ty) ? "start" : "start"', "alignScenario"],
  ["an empty cell is not marked", 'empty: r[i] == null || r[i] === ""', "empty: false", "alignScenario"],
  ["empty examples are kept", '.filter((x) => x !== "")', "", "schemaScenario"],
  ["the used note never says all", "shown < total ?", "shown <= total ?", "noteScenario"],
  ["a cut result is not announced", "res.total_rows > shown", "res.total_rows < shown", "noteScenario"],
  ["a refusal of another kind gets the notice", 'o.code === "err_sheet_query" || o.code === "err_sheet_model"', 'o.code === "err_sheet_query" || o.code === "err_sheet_model" || o.code === "err_sheet_big"', "smallScenario"],
  ["a model of exactly 3 billion parameters is not small", "return o.paramsB <= SMALL_MODEL_PARAMS_B;", "return o.paramsB < SMALL_MODEL_PARAMS_B;", "smallScenario"],
  ["the size of the file wins over the catalog parameters", "if (typeof o.paramsB === \"number\")", "if (false)", "smallScenario"],
  ["millions of parameters are read as billions", 'm[2].toLowerCase() === "m" ? v / 1000 : v', "v", "smallScenario"],
  ["a file picked by path is not found by its name", 'String(settings.model_path || settings.model || "")', 'String(settings.model || "")', "smallScenario"],
  ["exactly 2.5 GB counts as small","o.bytes < SMALL_MODEL_BYTES", "o.bytes <= SMALL_MODEL_BYTES", "smallScenario"],
  ["a model chosen by path is measured by name", "settings.model_path ||", "", "smallScenario"],
  ["the notice shows on every attach, not only the first", "!!o.firstAttach &&", "", "smallScenario"],
  ["repairs do not repaint", "res.matched, res.retried, res.repairs,", "res.matched, res.retried,", "smallScenario"],
  ["warnings are not read", "((res && res.warnings) || [])", "((res && res.warning) || [])", "evidenceScenario"],
  ["a filter column is called a group column", 'filter: "sheet_role_filter"', 'filter: "sheet_role_group"', "evidenceScenario"],
  ["a role that is not known breaks the table", ".filter(Boolean) }))", " }))", "evidenceScenario"],
  ["all rows matched is never said", "res.matched === res.table_rows ?", "res.matched !== res.table_rows ?", "evidenceScenario"],
  ["a missing row count is made up", "res.matched == null || res.table_rows == null", "res.matched == null", "evidenceScenario"],
  ["a choice without options is shown", "|| !c.options.length) return null", ") return null", "evidenceScenario"],
  ["the amended question names the word, not the column", "+ col + '\")'", "+ word + '\")'", "evidenceScenario"],
  ["warnings do not repaint", "(res.used || []).length, res.warnings, res.cols_used,", "(res.used || []).length, res.cols_used,", "evidenceScenario"],
  ["a choice does not repaint", "res.table_rows, res.choose]", "res.table_rows]", "evidenceScenario"],
  ["a different row does not repaint", "res.columns, res.rows, res.total_rows", "res.columns, res.total_rows", "sigScenario"],
];
for (const [name, from, to, scen] of PLANTS) {
  test("planted bug is caught: " + name, () => {
    assert.ok(SRC.includes(from), "the text to mutate is in the source: " + from);
    const X = load(SRC.replace(from, to));
    assert.throws(() => SCENARIOS[scen](X), undefined, "the scenario must fail on the mutated copy");
  });
}

// ------------------------------------------------------------------------------------------------ texts and wiring
function englishKeys() {
  const en = require("./lib-i18n-en").english();
  // before the lead merges the round, the new texts are only in NEW-I18N-KEYS.json of the agent's folder
  const p = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  // the keys of the agent of round a37 before the lead merged them: SHEETS_EXTRA_KEYS=<file>
  const x = process.env.SHEETS_EXTRA_KEYS;
  if (x && fs.existsSync(x)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(x, "utf8")))) if (!(k in en)) en[k] = v;
  if (fs.existsSync(p)) for (const [k, v] of Object.entries(JSON.parse(fs.readFileSync(p, "utf8")))) if (!(k in en)) en[k] = v;
  return en;
}

test("every text the panel asks for has an English text, and the placeholders match", () => {
  const keys = englishKeys();
  assert.ok(Object.keys(keys).length > 100, "the table was found");
  const used = new Set();
  for (const m of SRC.matchAll(/\b[tT]\("([a-z0-9_]+)"/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/"(sheet_[a-z0-9_]+|err_sheet_[a-z0-9_]+)"/g)) used.add(m[1]);
  for (const m of SRC.matchAll(/data-i18n(?:-aria)?": "([a-z0-9_]+)"/g)) used.add(m[1]);
  assert.ok(used.size > 25, "found the keys: " + used.size);
  for (const k of used) assert.ok(typeof keys[k] === "string" && keys[k].length > 0, "missing English text: " + k);
  for (const m of SRC.matchAll(/T\("([a-z0-9_]+)", \{ ([^}]*) \}\)/g)) {
    const names = m[2].split(",").map((x) => x.trim().split(":")[0].trim()).filter(Boolean);
    for (const n of names) assert.ok(keys[m[1]].includes("{" + n + "}"), `${m[1]} lacks {${n}} (the code passes it)`);
  }
  // the notes built by usedNote/resultNote carry their placeholders
  for (const [k, ph] of [["sheet_used_part", "shown"], ["sheet_used_part", "total"], ["sheet_used_all", "total"], ["sheet_result_cut", "shown"], ["sheet_result_cut", "total"], ["sheet_matched", "matched"], ["sheet_matched", "total"], ["sheet_matched_all", "total"], ["sheet_choose", "word"], ["sheet_choose_use", "name"], ["sheet_size", "rows"], ["sheet_size", "cols"], ["sheet_opened", "rows"], ["sheet_done", "n"]]) {
    assert.ok(keys[k].includes("{" + ph + "}"), `${k} lacks {${ph}}`);
  }
});

test("the error codes of the Rust side have texts with the right placeholders", () => {
  const keys = englishKeys();
  const rs = ["src/sheets/mod.rs", "src/sheets/ask.rs", "src/sheets/api.rs", "src/sheetq.rs"].map((f) => rd(...f.split("/"))).join("\n");
  const codes = new Set([...rs.matchAll(/"(err_sheet_[a-z0-9_]+)"/g)].map((m) => m[1]));
  assert.ok(codes.size >= 12, "found the codes: " + [...codes].join(", "));
  for (const c of codes) assert.ok(typeof keys[c] === "string", "missing English text for the error code " + c);
  assert.ok(keys.err_sheet_scan.includes("{0}") && keys.err_sheet_scan.includes("{1}"));
  assert.ok(keys.err_sheet_big.includes("{0}") && keys.err_sheet_bad.includes("{0}") && keys.err_sheet_query.includes("{0}"));
});

test("the limits match the Rust constants", () => {
  const mod = rd("src", "sheets", "mod.rs"), askrs = rd("src", "sheets", "ask.rs"), q = rd("src", "sheetq.rs");
  assert.ok(mod.includes("pub const MAX_FILE_BYTES: usize = " + L.MAX_FILE_BYTES / (1024 * 1024) + " * 1024 * 1024;"));
  assert.ok(askrs.includes("pub const MAX_QUESTION_CHARS: usize = " + L.MAX_QUESTION_CHARS + ";"));
  assert.ok(q.includes("pub const USED_ROWS: usize = " + L.USED_ROWS + ";"));
});

test("the page rules hold", () => {
  assert.ok(!/<section/.test(SRC), "no <section> inside the screen: the page CSS hides it");
  assert.equal((SRC.match(/innerHTML/g) || []).length, 1, "innerHTML only for the fixed icon");
  assert.ok(/btn\.innerHTML = ICON;/.test(SRC));
  assert.ok(!/onclick=|<div[^>]*onclick/.test(SRC), "controls are buttons");
  assert.ok(/h\("button", \{ class: "btn sec", id: "sheet-btn"/.test(SRC), "the entry is a real button");
  assert.ok(/aria-label/.test(SRC) && /announce/.test(SRC), "labelled controls and announce()");
  assert.ok(/role: "region", tabindex: "0"/.test(SRC), "a table is in a scroll region the keyboard can reach");
  assert.ok(/caption/.test(SRC) && /scope: "col"/.test(SRC), "tables have a caption and column headers");
  assert.ok(/@media \(max-width:600px\)/.test(SRC), "the phone layout is there");
  assert.ok(SRC.includes("sheet_computed"), "the answer says it is computed by the program");
  assert.ok(/h\("p", \{ class: "hint", id: "sheet-small", hidden: "" \}\)/.test(SRC), "the small-model notice is a paragraph, hidden until needed");
  assert.ok(SRC.includes('t("sheet_small_note")') && SRC.includes('t("sheet_repairs_h")'), "the new texts are used");
  assert.ok(SRC.includes('t("sheet_warn_h")') && SRC.includes('t("sheet_cols_cap")') && SRC.includes('t("sheet_role_h")'), "the evidence texts are used (A34)");
  assert.ok(/h\("button", \{ class: "btn sec sm", type: "button" \}, o\.name/.test(SRC), "the choice of a column is made of real buttons");
});

test("the answer shows the query that ran, says a small model often fails and the checks do not prove the meaning (item 92)", () => {
  assert.ok(SRC.includes("JSON.stringify(res.query, null, 2)"), "the query text of the answer is shown");
  assert.ok(SRC.includes('t("sheet_query_used")') && SRC.includes('t("sheet_query_note")'), "disclosure and note");
  assert.ok(/h\("details", \{ id: "sheet-query-used" \}/.test(SRC), "it is collapsed (a details without open)");
  assert.ok(!/sheet-query-used", open/.test(SRC));
  assert.ok(SRC.includes("navigator.clipboard.writeText(qText)") && SRC.includes('t("sheet_query_copied")'), "copy button says it copied");
  const en = englishKeys();
  assert.ok(/small model/i.test(en.sheet_query_note) && /valid/i.test(en.sheet_query_note) && /mean/i.test(en.sheet_query_note), "the note is honest about the strict reading");
});

test("the wiring: script tag, route, development list, language change", () => {
  assert.ok(INDEX.includes('<script src="/sheets.js"></script>'));
  assert.ok(INDEX.includes("sheetsRelang"));
  assert.ok(rd("src", "server.rs").includes('.route("/sheets.js"'));
  assert.ok(rd("src", "server.rs").includes("crate::sheets::api::routes()"));
  assert.ok(rd("src", "webdev.rs").includes('"sheets.js"'));
  assert.ok(rd("src", "main.rs").includes("mod sheets;") && rd("src", "main.rs").includes("mod sheetq;"));
  assert.ok(!/<section[^>]*id="s-sheet/.test(INDEX), "the panel lives in the chat, not in a new screen");
});
