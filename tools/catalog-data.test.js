// Tests of tools/catalog-data.js and of the file it guards. Run: node --test tools/catalog-data.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path");
const C = require("./catalog-data.js");
const root = path.join(__dirname, "..");
const rd = (...p) => fs.readFileSync(path.join(root, ...p), "utf8").replace(/\r\n/g, "\n");
const real = () => JSON.parse(rd("src", "catalog", "data.json"));

test("the real catalog has no problem, is in the one layout and its hash is stored", () => {
  const d = C.load(root);
  assert.ok(d.models.length > 100);
  assert.equal(C.format(d), rd("src", "catalog", "data.json"), "run: node tools/catalog-data.js stamp");
  assert.equal(rd("src", "catalog", "rows-hash.txt").trim(), C.hash(d), "run: node tools/catalog-data.js stamp");
});

test("the fields are the ones of the Rust structs, in the same order", () => {
  const src = rd("src", "catalog.rs");
  const fields = (name) => { const a = src.indexOf("pub struct " + name + " {"); return [...src.slice(a, src.indexOf("\n}\n", a)).matchAll(/^ {4}pub (\w+):/gm)].map((m) => m[1]); };
  assert.deepEqual(fields("CatalogEntry"), Object.keys(C.MODEL));
  assert.deepEqual(fields("SplitPart"), ["file", "url", "size", "sha256"]);
  assert.deepEqual(fields("MmprojFile"), ["model_id", "url", "size", "sha256", "audio_languages"]);
  assert.deepEqual(fields("Tried"), Object.keys(C.TRIED));
  const list = rd("src", "agent", "trial.rs").match(/MISTAKES: \[&str; \d+\] = \[([^\]]+)\]/)[1];
  assert.deepEqual([...list.matchAll(/"(\w+)"/g)].map((m) => m[1]), C.MISTAKES, "the mistakes of src/agent/trial.rs");
});

test("every field changes the hash; a note does not", () => {
  const h = C.hash(real());
  for (const k of Object.keys(C.MODEL)) {
    const d = real(), v = d.models[3][k];
    d.models[3][k] = typeof v === "boolean" ? !v : typeof v === "number" ? v + 1 : v + "x";
    assert.notEqual(C.hash(d), h, k);
  }
  const d = real();
  d.models[3].note = "another reason";
  assert.equal(C.hash(d), h);
  d.models.reverse();
  assert.notEqual(C.hash(d), h, "the order of the rows counts");
});

test("a tried model: its numbers count, and they are written in the one layout", () => {
  const d = real(), h = C.hash(d);
  d.tried = [{ model_id: d.models[0].id, set: 1, date: "2026-12-28", runs: 3, files: [5, 6], sums: [2, 6], sheet: [3, 3], missing: [0, 0], calls: [3, 3], mistake: "wrong_sum" }];
  assert.deepEqual(C.problems(d), []);
  assert.notEqual(C.hash(d), h);
  assert.ok(C.format(d).includes(`"files": [5, 6], "sums": [2, 6]`));
  assert.deepEqual(C.parse(C.format(d)), d);
});

test("each mistake is found", () => {
  const T = (o) => (d) => { d.tried = [{ model_id: d.models[0].id, set: 1, date: "2026-12-28", runs: 1, files: [1, 2], sums: [0, 0], sheet: [0, 0], missing: [0, 0], calls: [0, 0], mistake: "", ...o }]; };
  const cases = [
    [(d) => { d.models[0].thinkin = true; }, /unknown field thinkin/],
    [(d) => { delete d.models[0].non_commercial; }, /missing field non_commercial/],
    [(d) => { d.models[0].native = "yes"; }, /wrong type of native/],
    [(d) => { d.models[0].size = 1.5; }, /wrong type of size/],
    [(d) => { d.models[1].id = d.models[0].id; }, /the id .* appears twice/],
    [(d) => { d.models[1].file = d.models[0].file; }, /the file .* appears twice/],
    [(d) => { d.models[0].sha256 = d.models[0].sha256.slice(1); }, /sha256 is not/],
    [(d) => { d.models[0].url = d.models[0].url.replace("https", "http"); }, /url is not https/],
    [(d) => { d.models[0].file = "../x.gguf"; }, /not a plain file name/],
    [(d) => { d.splits[0].parts[1].size++; }, /do not add up/],
    [(d) => { d.splits[0].parts.reverse(); }, /first part is not the file/],
    [(d) => { d.native_experimental.push({ id: "nothing" }); }, /nothing is not a model/],
    [(d) => { delete d.mmproj; }, /missing section mmproj/],
    [(d) => { d.extra = []; }, /unknown section extra/],
    [T({ files: [3, 2] }), /numbers are wrong/],
    [T({ files: [0, 0] }), /numbers are wrong/],
    [T({ date: "today" }), /numbers are wrong/],
    [T({ files: [1] }), /wrong type of files/],
    [T({ mistake: "clumsy" }), /unknown mistake clumsy/],
    [T({ model_id: "nothing" }), /nothing is not a model/],
  ];
  for (const [edit, says] of cases) {
    const d = real();
    edit(d);
    assert.ok(C.problems(d).some((p) => says.test(p)), String(says) + " in " + C.problems(d).slice(0, 3).join(" | "));
    assert.throws(() => C.parse(JSON.stringify(d)));
  }
});

test("lenient gives empty lists for a text that is not the catalog", () => {
  assert.deepEqual(C.lenient("nothing here").models, []);
  assert.deepEqual(C.lenient("[1]").mmproj, []);
});

test("nothing of the page or of the catalog is compiled in except through src/embed.rs", () => {
  const bad = [];
  const walk = (d) => {
    for (const e of fs.readdirSync(path.join(root, d), { withFileTypes: true })) {
      const p = d + "/" + e.name;
      if (e.isDirectory()) walk(p);
      else if (p.endsWith(".rs") && /include(?:_str|_bytes)?!\([^;]*?(?:\bweb\/|catalog\/data)/.test(rd(p))) bad.push(p);
    }
  };
  walk("src");
  assert.deepEqual(bad, [], "use crate::embed::embed_text! or embed_bytes!");
  assert.match(rd("build.rs"), /cargo:rustc-check-cfg=cfg\(buriti_no_embed\)/);
  assert.match(rd("build.rs"), /rerun-if-env-changed=BURITI_NO_EMBED/);
  // a file route that is not in the list would show the copy of the first read for ever in a BURITI_NO_EMBED program
  const names = rd("src", "webdev.rs");
  for (const m of rd("src", "server.rs").matchAll(/web!\("([^"]+)"\)/g)) assert.ok(names.includes(`"${m[1]}"`), m[1] + " is not in NAMES of src/webdev.rs");
});
