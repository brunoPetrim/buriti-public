// Licence limits (web/licence.js): every licence string of every catalog is classified, and every screen that offers a model shows the
// limit. Run: node --test tools/licence.test.js
// Planted bugs: BURITI_PLANT_A29_LIC=<n> changes the source text here before it is loaded (always off in the program); the tests must fail.
//   1 a catalog licence loses its entry   2 the revenue-cap licence says "no limit"   3 the gpt-oss policy rule is gone
//   4 the badge is no longer written as text   5 a screen stops showing the block (MLX card)   6 the link is shown without a URL
const test = require("node:test");
const assert = require("node:assert");
const fs = require("fs");
const path = require("path");
const { english } = require("./lib-i18n-en");

const root = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(root, ...p), "utf8").replace(/\r\n/g, "\n");
const PLANT = Number(process.env.BURITI_PLANT_A29_LIC || 0);
function planted(n, src, from, to) {
  if (PLANT !== n) return src;
  assert.ok(src.includes(from), "plant " + n + ": text not found");
  return src.replace(from, to);
}

let SRC = read("web", "licence.js");
SRC = planted(1, SRC, '"qwen community 1.0": ["lic_qwen"],', "");
SRC = planted(2, SRC, '["lic_lfm"],\n  "apache 2.0 + usage policy"', '[],\n  "apache 2.0 + usage policy"');
SRC = planted(3, SRC, '[/^gpt-oss/, ["lic_gptoss"]],', "");
SRC = planted(4, SRC, 't("lic_badge")) : null,', '"") : null,');
SRC = planted(6, SRC, "url ? h(", "true ? h(");

function h(tag, props = {}, ...kids) {
  return { tag, props, kids: kids.flat().filter((k) => k != null && k !== false) };
}
const textOf = (n) => (typeof n === "string" ? n : n.kids.map(textOf).join(" "));
const find = (n, tag) => (typeof n === "string" ? [] : [...(n.tag === tag ? [n] : []), ...n.kids.flatMap((k) => find(k, tag))]);
const load = (catalog, mlx) => new Function("h", "t", "CATALOG", "MLX", "module", "safeHref", SRC + "\nreturn { licenceNotices, licenceBox, licenceOfCatalog };")(h, (k) => "<" + k + ">", catalog, mlx, undefined, (u) => u);
const { licenceNotices, licenceBox, licenceOfCatalog } = load([{ id: "lfm3-1.7b", license: "LFM Open License v1.0 (USD 10M revenue cap)" }], { entries: [] });

const CATALOGS = ["src/catalog_mlx.rs", "src/catalog_st.rs", "src/audiogen_catalog.rs", "src/audiogen_catalog_gen.rs", "src/audiogen_catalog_kokoro.rs", "src/audiogen_catalog_vits.rs", "src/imagegen/catalog.rs", "src/imgtools/catalog.rs", "src/diar/catalog.rs", "src/forecast/catalog.rs", "src/imagegen/zimage/mod.rs", "src/videogen/catalog.rs", "src/photos/mod.rs", "src/whisper/models.rs"];
// every (id, licence) pair a catalog literally writes; the test-only entries are left out
function pairs() {
  const data = "src/catalog/data.json";
  const out = JSON.parse(read(data)).models.map((m) => ({ file: data, id: m.id, license: m.license }));
  for (const f of CATALOGS) {
    let id = "";
    for (const m of read(f).matchAll(/^\s*id: "([^"]*)"|^\s*license: "((?:[^"\\]|\\.)*)"|MODEL_LICENSE: &str = "([^"]*)"/gm)) {
      if (m[1] !== undefined) id = m[1];
      else if ((m[2] || m[3]) !== "Test licence") out.push({ file: f, id, license: m[2] || m[3] });
    }
  }
  return out;
}

test("every catalog licence string has a classification", () => {
  const all = pairs();
  assert.ok(all.length > 140, "the catalogs were not read: " + all.length);
  const unknown = all.filter((p) => licenceNotices(p.license, p.id).status === "unchecked" && p.license !== "To be confirmed");
  assert.deepEqual(unknown.map((p) => p.file + " " + p.id + ": " + p.license), [], "read the licence and add it to web/licence.js");
  // an id rule must not hide a licence string nobody classified
  const bare = all.filter((p) => licenceNotices(p.license, "").status === "unchecked" && p.license !== "To be confirmed");
  assert.deepEqual(bare.map((p) => p.license), []);
});

test("no source file with catalog licences is left out of the scan", () => {
  const seen = [];
  const walk = (d) => {
    for (const e of fs.readdirSync(path.join(root, d), { withFileTypes: true })) {
      const p = d + "/" + e.name;
      if (e.isDirectory()) walk(p);
      else if (p.endsWith(".rs") && !/test/.test(e.name) && /^\s*license: "|MODEL_LICENSE: &str/m.test(read(p))) seen.push(p);
    }
  };
  walk("src");
  assert.deepEqual(seen.filter((f) => !CATALOGS.includes(f)), []);
});

test("licences with limits are told apart from those without", () => {
  const limited = ["LFM Open License v1.0 (USD 10M revenue cap)", "Gemma Terms of Use", "Llama 3.2 Community", "Llama 3.1 Community License", "MIT + Llama 3.1 Community",
    "BigCode OpenRAIL-M v1", "CreativeML Open RAIL++-M", "Stability AI Community License", "DeepSeek Model License (use restrictions)", "Apache 2.0 + usage policy",
    "Qwen Community 1.0", "GLM-5.3 (MIT-style)", "Kimi K3 (MIT-style)"];
  for (const l of limited) assert.equal(licenceNotices(l, "x").status, "limits", l);
  for (const l of ["Apache 2.0", "Apache-2.0", "Apache License 2.0", "MIT", "OpenMDW-1.1"]) assert.equal(licenceNotices(l, "x").status, "none", l);
  // limits the string does not say
  assert.deepEqual(licenceNotices("Apache 2.0", "gpt-oss-20b").keys, ["lic_gptoss"]);
  assert.deepEqual(licenceNotices("Apache 2.0", "minicpm5-2b").keys, ["lic_minicpm"]);
  assert.deepEqual(licenceNotices("Apache License 2.0", "wan2.2-ti2v-5b").keys, ["lic_wan"]);
  assert.deepEqual(licenceNotices("MIT", "sea-lion-v4-4b").keys, ["lic_sealion", "lic_gemma"]);
  assert.equal(licenceNotices("MIT", "qwen-sea-lion-v5-9b").status, "none");
  // tags of a repository added by address
  assert.equal(licenceNotices("gemma", "").status, "limits");
  assert.deepEqual(licenceNotices("cc-by-nc-4.0", "").keys, ["lic_noncommercial"]);
  assert.deepEqual(licenceNotices("other", ""), { status: "unchecked", keys: ["lic_unchecked"] });
  assert.equal(licenceNotices("constructor", "").status, "unchecked");
});

test("every notice has an English text", () => {
  const en = english();
  const keys = new Set([...SRC.matchAll(/"(lic_[a-z_]+)"/g)].map((m) => m[1]).concat(["cat_license"]));
  assert.deepEqual([...keys].filter((k) => !en[k]), []);
});

test("the block says it in words, and links only to a licence the catalog has", () => {
  const box = licenceBox("Gemma Terms of Use", "gemma3-1b", "https://ai.google.dev/gemma/terms");
  assert.equal(box.props.role, "group");
  assert.match(textOf(box), /<lic_badge>/);
  assert.match(textOf(box), /<lic_gemma>/);
  assert.equal(find(box, "a")[0].props.href, "https://ai.google.dev/gemma/terms");
  assert.equal(find(licenceBox("Gemma Terms of Use", "gemma3-1b"), "a").length, 0);
  assert.equal(licenceBox("Apache 2.0", "qwen3-4b", "https://example.org"), null);
  assert.doesNotMatch(textOf(licenceBox("other", "")), /<lic_badge>/, "an unchecked licence is not called limited");
  assert.match(textOf(licenceOfCatalog("lfm3-1.7b")), /<lic_lfm>/);
  assert.equal(licenceOfCatalog("nothing"), null);
});

test("every screen that offers a model shows the block", () => {
  let index = read("web", "index.html");
  index = planted(5, index, "licenceBox(e.license, e.id, e.license_url),\n    e.fit ? fitBlock(e.fit, \"mlx:\"", "e.fit ? fitBlock(e.fit, \"mlx:\"");
  const body = (name) => {
    const a = index.indexOf("function " + name + "(");
    assert.ok(a >= 0, name);
    return index.slice(a, index.indexOf("\n}\n", a));
  };
  for (const f of ["renderCatalogInfo", "showModelInfo", "mlxCard", "mlxAddedCard", "stCard", "stAddedCard", "hfSourceBox", "renderHfRes", "mlxhRender", "sthRender"]) assert.match(body(f), /licenceBox\(/, f);
  assert.match(read("web", "imagegen.js"), /licenceBox\(e\.license, e\.id, e\.license_url\)/);
  assert.match(read("web", "videogen.js"), /licenceBox\(e\.license, e\.id, e\.license_url\)/);
  assert.match(read("web", "photos.js"), /licenceBox\(m\.license, m\.id, m\.license_url\)/);
  assert.match(read("web", "search.js"), /licenceOfCatalog\(e\.catalog_id\)/);
  assert.equal((read("web", "helpme.js").match(/licenceOfCatalog\(x\.id/g) || []).length, 2);
  assert.ok(index.includes('<script src="/licence.js"></script>'));
  assert.ok(read("src", "server.rs").includes('"/licence.js"'));
  assert.ok(read("src", "webdev.rs").includes('"licence.js"'));
});
