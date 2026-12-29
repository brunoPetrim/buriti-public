// The dedicated translation models in the Translate window (web/translate-models.js) and their wiring. Run: node tools/translate-models.test.js
// Every rule is also run against broken copies of the file (mutants), which must fail.
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").replace(/\r\n/g, "\n");
const SRC = read("web", "translate-models.js");
const load = (src) => { const m = { exports: {} }; new Function("module", src)(m); return m.exports; };

const BASE = [{ code: "en" }, { code: "pt-BR" }, { code: "pt-PT" }, { code: "xx" }, { code: "om" }];
const mt = { seq2seq: true, langs: ["en", "pt-BR", "pt-PT", "om", "pap"], weak_langs: ["om", "pap"] };
// Hy-MT3 (a70): its own list too, but a chat model (`seq2seq` false, `plain` true)
const hy = { seq2seq: false, plain: true, langs: ["en", "pt-BR", "pt-PT", "fr", "fr-CA", "nb"], weak_langs: null };
// Opus-MT (a71): reads other languages than it writes
const opus = { seq2seq: true, langs: ["pt-BR", "pt-PT"], src_langs: ["en"], weak_langs: null, opus: { download: 5e7 } };
const chat = { seq2seq: false, langs: null, weak_langs: null };

function rules(T) {
  const codes = (m) => T.langs(m, BASE).map((l) => l.code);
  assert.deepEqual(codes(mt), ["en", "pt-BR", "pt-PT", "om", "pap"], "only what the model has, plus its extra ones");
  assert.deepEqual(codes(chat), BASE.map((l) => l.code), "the other models keep the list of the page");
  assert.deepEqual(codes(hy), ["en", "pt-BR", "pt-PT", "nb"], "what Hy-MT3 has, plus its extra ones");
  assert.deepEqual(T.notes(hy, "en", "nb"), [{ key: "tr_hymt_note" }]);
  assert.ok(T.sameLang(hy, "pt-PT", "pt-BR") && T.sameLang(hy, "fr", "fr-CA") && !T.sameLang(hy, "en", "nb") && !T.sameLang(mt, "fr", "fr-CA"));
  assert.deepEqual([codes(opus), T.langs(opus, BASE, "src").map((l) => l.code), T.langs(mt, BASE, "src").length], [["pt-BR", "pt-PT"], ["en"], 5], "each side of an Opus-MT model has its own list");
  assert.deepEqual([T.notes(opus, "en", "pt-BR"), T.notes({ ...opus, opus: { download: 9e8 } }, "en", "pt-BR")], [[{ key: "tr_opus_note" }, { key: "tr_opus_tiny" }], [{ key: "tr_opus_note" }]]);
  assert.ok(T.sameLang(opus, "fr", "fr-CA") && T.sameLang(opus, "pt-PT", "pt-BR") && !T.sameLang(opus, "en", "pt-BR"));
  assert.deepEqual(codes(null), BASE.map((l) => l.code));
  assert.deepEqual(T.notes(mt, "en", "pt-BR"), [{ key: "tr_seq_note" }]);
  assert.deepEqual(T.notes(mt, "om", "pap").map((n) => n.code), [undefined, "om", "pap"]);
  assert.ok(T.sameLang(mt, "pt-PT", "pt-BR") && T.sameLang(chat, "en", "en") && !T.sameLang(chat, "pt-PT", "pt-BR") && !T.sameLang(mt, "en", "pt-BR"));
  assert.equal(T.progress({ done: 0, total: 1 }), null, "one sentence: nothing to count");
  assert.equal(T.progress(undefined), null);
  assert.deepEqual([T.progress({ done: 0, total: 3 }), T.progress({ done: 3, total: 3 })], [{ n: 1, total: 3 }, { n: 3, total: 3 }]);
  assert.ok(T.onlyTranslates({ translation: true, embedding: true }) && !T.onlyTranslates({ translation: true, embedding: false }) && !T.onlyTranslates({ embedding: true }));
}

test("the rules of the dedicated models", () => rules(load(SRC)));

test("broken copies are noticed", () => {
  const mutants = [
    ["if (!model || !model.langs) return base;", "if (!model) return base;"],
    ["if (!model || !model.langs) return base;", "if (!model || !model.seq2seq) return base;"],
    ["if (model.plain) return", "if (model.nothing) return"],
    ["(side === \"src\" && model.src_langs) || ", ""],
    ["side === \"src\" && ", ""],
    ["if (model.opus) return", "if (model.nothing) return"],
    ["model.opus.download < 100e6", "model.opus.download"],
    ["model.opus ? SAME_PLAIN : ", ""],
    ["model.plain ? SAME_PLAIN : ", ""],
    [", [\"fr\", \"fr-CA\"]]", "]"],
    ["[...base, ...EXTRA].filter((l) => has.has(l.code))", "[...base, ...EXTRA]"],
    ["c === tgt || c === src", "c === tgt"],
    ["model.seq2seq ? SAME : []", "SAME"],
    ["p.total > 1", "p.total > 0"],
    ["Math.min(p.done + 1, p.total)", "p.done + 1"],
    ["e.translation && e.embedding", "e.translation"],
  ];
  for (const [a, b] of mutants) {
    assert.equal(SRC.split(a).length, 2, "the mutant no longer applies: " + a);
    assert.throws(() => rules(load(SRC.replace(a, () => b))), undefined, "not noticed: " + b);
  }
});

test("the page, the server and the development mode know the file", () => {
  const index = read("web", "index.html");
  assert.ok(index.indexOf('<script src="/translate-models.js"></script>') > 0);
  assert.ok(read("src", "server.rs").includes('.route("/translate-models.js"') && read("src", "webdev.rs").includes('"translate-models.js"'));
  // a card of such a model opens the window with that model chosen; a real button
  assert.ok(index.includes('TrSeq.onlyTranslates(e) ? h("button", { class: "btn sm", onclick: () => openTranslate(e.id) }'));
  // the limits of the chat context apply only to the chat kind
  assert.ok(index.includes("if (!mdl.seq2seq && (inTok > msgLimit()") && index.includes("if (!mdl.seq2seq && used >= maxTok) cut = true;"));
});

test("the languages of the model are ones the page can name, and every interface language is there", () => {
  const index = read("web", "index.html"), at = index.indexOf("const TR_LANGS = [");
  assert.ok(at > 0);
  const page = [...index.slice(at, index.indexOf("].map(", at)).matchAll(/\["([A-Za-z-]+)", "/g)].map((m) => m[1]).concat(load(SRC).EXTRA.map((l) => l.code));
  const rust = read("src", "native", "seq2seq", "langs.rs"), a = rust.indexOf("LANGS: ");
  const codes = [...rust.slice(a, rust.indexOf("];", a)).matchAll(/\("([A-Za-z-]+)",/g)].map((m) => m[1]);
  assert.ok(codes.length >= 34, "read " + codes.length);
  assert.deepEqual(codes.filter((c) => !page.includes(c)), []);
  // Hy-MT3: the page can name all of its languages, and what it lacks of the interface is exactly what its texts say
  const hyRust = read("src", "translate_hymt.rs"), b = hyRust.indexOf("pub const LANGS");
  const hyCodes = [...hyRust.slice(b, hyRust.indexOf("\n];", b)).matchAll(/\("([A-Za-z-]+)", "/g)].map((m) => m[1]);
  assert.ok(hyCodes.length >= 102, "read " + hyCodes.length);
  assert.deepEqual(hyCodes.filter((c) => !page.includes(c)), []);
  // the interface codes, through the same mapping as trOfInterface
  const ui = Object.keys(require("./lib-i18n-en.js").tables().LANG_NAMES);
  assert.ok(ui.length >= 34, "read " + ui.length);
  const win = (l) => ({ pt: "pt-BR", zh: "zh-Hans", fil: "fil-PH" }[l] || l);
  for (const l of ui) assert.ok(codes.includes(win(l)), l);
  assert.deepEqual(ui.filter((l) => !hyCodes.includes(win(l))).sort(), ["ha", "ig", "om", "pap", "sn", "yo", "zu"]);
  assert.ok(index.includes("if (m && m.langs) for (const n of TrSeq.notes("));
});
