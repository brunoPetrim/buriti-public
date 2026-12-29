// The Opus-MT models in the Translate window (web/opus-mt.js, a71): what the box shows in each state and how it is wired into the page and the
// server. No browser was driven. Run: node --test tools/opus-mt.test.js
// Broken copies of the file (mutants) must fail the rules.
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const read = (f) => fs.readFileSync(path.join(__dirname, "..", f), "utf8").replace(/\r\n/g, "\n");
const SRC = read("web/opus-mt.js"), HTML = read("web/index.html");
const load = (src) => { const m = { exports: {} }; new Function("module", src)(m); return m.exports; };

const m = (installed) => ({ id: "x", installed, opus: { download: 9e8, job: "translate:x" } });
const run = (done) => ({ state: "running", done, total: 100 });

function rules(O) {
  assert.equal(O.view(null, null), null);
  assert.equal(O.view({ id: "madlad", installed: false, opus: null }, null), null, "the box belongs to these models only");
  const pick = (v) => [v.download, v.remove, v.going, v.percent, v.preparing];
  assert.deepEqual(pick(O.view(m(false), null)), [true, false, false, 0, false]);
  assert.deepEqual(pick(O.view(m(false), run(40))), [false, false, true, 40, false]);
  assert.deepEqual(pick(O.view(m(false), run(100))), [false, false, true, 100, true], "all bytes are here, the conversion is running");
  assert.deepEqual(pick(O.view(m(false), { state: "running", done: 0, total: 0 })), [false, false, true, 0, false]);
  assert.deepEqual(pick(O.view(m(true), { state: "done", done: 100, total: 100 })), [false, true, false, 0, false]);
  assert.deepEqual(pick(O.view(m(false), { state: "error" })), [true, false, false, 0, false], "after an error it can be tried again");
  assert.deepEqual([O.change("running", "done"), O.change("running", "error"), O.change("", "done"), O.change("", "error"), O.change("running", "running")], ["done", "error", "", "", ""], "an old result is not announced again");
}

test("the states of the box", () => rules(load(SRC)));

test("broken copies are noticed", () => {
  for (const [a, b] of [
    ["if (!m || !m.opus) return null;", "if (!m) return null;"],
    ["download: !m.installed && !going", "download: !m.installed"],
    ["remove: !!m.installed && !going", "remove: true"],
    ["going && !!p.total && p.done >= p.total", "going"],
    ['was === "running" && now === "done"', 'now === "done"'],
    ['was === "running" && now === "error"', 'now === "error"'],
  ]) {
    assert.equal(SRC.split(a).length, 2, "the mutant no longer applies: " + a);
    assert.throws(() => rules(load(SRC.replace(a, () => b))), undefined, "not noticed: " + b);
  }
});

test("the page has the box, every control is a named button and the server knows the file and the routes", () => {
  const box = HTML.slice(HTML.indexOf('<div id="opus-box"'), HTML.indexOf('<p id="tr-why"'));
  assert.ok(HTML.indexOf('<dialog id="trdlg"') < HTML.indexOf('<div id="opus-box"') && !box.includes("<section"));
  for (const id of ["opus-dl", "opus-cancel", "opus-del"]) assert.match(box, new RegExp('<button [^>]*id="' + id + '" type="button" data-i18n='), id);
  assert.ok(box.includes('<progress id="opus-bar"') && box.includes('data-i18n-aria="dl_progress"'));
  for (const id of SRC.matchAll(/el\("([a-z-]+)"\)/g)) assert.ok(HTML.includes('id="' + id[1] + '"'), id[1]);
  assert.ok(HTML.includes('<script src="/opus-mt.js"></script>') && HTML.includes("OpusMt.sync(m, DL, TR.running);") && HTML.includes("OpusMt.sync(trModel(), DL, TR.running);"));
  assert.ok(HTML.includes('!missing || !!m.opus') && HTML.includes("return OpusMt.why(m);"));
  const server = read("src/server.rs"), rust = read("src/translate_opus.rs");
  assert.ok(server.includes('web!("opus-mt.js")') && server.includes("translate_opus::routes()") && read("src/webdev.rs").includes('"opus-mt.js"'));
  for (const r of ["download", "delete"]) assert.ok(rust.includes('"/translate/opus/' + r + '"') && SRC.includes('"/translate/opus/' + r + '"'), r);
  assert.ok(read("src/lan.rs").includes('("/api/translate/opus", OWNER)'), "downloads are the owner's");
});

test("every model is pinned to a revision, with whole hashes, and names languages the page has", () => {
  const rust = read("src/translate_opus.rs"), at = HTML.indexOf("const TR_LANGS = [");
  const page = [...HTML.slice(at, HTML.indexOf("].map(", at)).matchAll(/\["([A-Za-z-]+)", "/g)].map((x) => x[1]).concat(require("../web/translate-models.js").EXTRA.map((l) => l.code));
  const list = rust.slice(rust.indexOf("pub static MODELS"), rust.indexOf("\n];", rust.indexOf("pub static MODELS")));
  assert.equal([...list.matchAll(/rev: "[0-9a-f]{40}"/g)].length, 5);
  assert.equal(new Set([...list.matchAll(/"([0-9a-f]{64})"/g)].map((x) => x[1])).size, 19, "4 files each; the two tiny models share config.json");
  const codes = [...list.matchAll(/\("([A-Za-z-]+)", "(?:>>[a-z]+<<)?"\)/g)].map((x) => x[1]);
  assert.ok(codes.length >= 25, "read " + codes.length);
  assert.deepEqual(codes.filter((c) => !page.includes(c)), []);
});
