// Tests of the model advisor dialog (web/advisor.js): its pure logic, the dialog driven with a small fake page, and its wiring. The matching itself is
// Rust (src/advisor.rs, src/advisor_tests.rs). The same scenarios run against a MUTATED copy of the source with a bug planted on purpose: each must fail.
// Run: node --test tools/advisor.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");

const ROOT = path.join(__dirname, "..");
const LF = (s) => s.split(String.fromCharCode(13, 10)).join(String.fromCharCode(10));
const read = (...p) => LF(fs.readFileSync(path.join(ROOT, ...p), "utf8"));
const SRC = read("web", "advisor.js");
const INDEX = read("web", "index.html");

// a page with just what the script touches
function page(src, answer) {
  const said = [], calls = [];
  function el(tag, props = {}, ...kids) {
    const e = { tag, attrs: {}, kids: [], textContent: "", value: "", classList: { add() {}, remove() {} } };
    for (const [k, v] of Object.entries(props)) { if (k.startsWith("on")) e[k] = v; else e.attrs[k] = v; }
    for (const k of kids.flat()) if (k != null && k !== false) e.kids.push(typeof k === "object" ? k : String(k));
    e.getAttribute = (n) => e.attrs[n];
    e.setAttribute = (n, v) => { e.attrs[n] = v; };
    e.replaceChildren = (...c) => { e.kids = c; };
    e.focus = () => { calls.push(["focus", e.id || e.tag]); };
    e.scrollIntoView = () => {};
    return e;
  }
  const ids = {};
  const $ = (id) => ids[id] || (ids[id] = Object.assign(el("div"), { id }));
  const tasks = ["chat", "docs", "img", "audio", "code", "translate"].map((x) => el("button", { "data-task": x }));
  $("adv-tasks").querySelectorAll = () => tasks;
  const dlg = $("advdlg");
  dlg.open = false;
  dlg.showModal = () => { dlg.open = true; };
  dlg.close = () => { dlg.open = false; };
  const catalog = [{ id: "a", name: "Model A", desc: "d", size: 1e9, min_ram_gb: 2, installed: false, file: "a.gguf" }, { id: "b", name: "Model B", desc: "d", size: 1e9, min_ram_gb: 2, installed: true, file: "b.gguf" }];
  const env = {
    $, h: el, t: (k) => k, fmt: (s, o) => s + " " + JSON.stringify(o), tm: (s) => s, fmtGB: () => "1 GB",
    announce: (s) => said.push(s), post: async (p, body) => { calls.push([p, body]); return { json: async () => answer }; },
    document: { getElementById: (id) => (id === "advdlg" ? dlg : $(id)) }, window: {},
    CATALOG: catalog, DL: {}, CAT_USES: [], catOn: new Set(),
    loadCatalog: async () => {}, renderCatalog: () => {}, catShows: () => true, mlxSub: () => {}, tab: (n) => calls.push(["tab", n]),
    fitBlock: () => null, modelText: () => null, pollDownloads: () => calls.push(["poll"]), useModel: async (f) => calls.push(["use", f]),
  };
  new Function(...Object.keys(env), src)(...Object.values(env));
  return { $, dlg, tasks, said, calls };
}
const tick = () => new Promise((r) => setTimeout(r, 0));
const walk = (n, out = []) => { if (typeof n === "object") { out.push(n); n.kids.forEach((k) => walk(k, out)); } return out; };
const textOf = (n) => (typeof n === "string" ? n : n.kids.map(textOf).join(" ") + " " + n.textContent);
const button = (p, label) => walk(p.$("adv-results")).filter((n) => n.tag === "button" && n.kids.includes(label));
async function submit(p, text) {
  p.$("adv-text").value = text;
  p.$("adv-form").onsubmit({ preventDefault() {} });
  for (let i = 0; i < 5; i++) await tick();
}

const OK = { status: "ok", stated_gb: null, suggestions: [{ id: "ghost", reasons: [] }, { id: "a", reasons: ["code"] }, { id: "b", reasons: ["general"] }] };

async function scenarioResults(src) {
  const p = page(src, OK);
  p.$("adv-open").onclick();
  assert.ok(p.dlg.open);
  assert.deepEqual(p.calls.at(-1), ["focus", "adv-text"], "the focus goes to the field");
  await submit(p, "  write code  ");
  const sent = p.calls.find((c) => c[0] === "/advisor");
  assert.deepEqual(sent[1], { text: "write code", tasks: [] });
  const shown = textOf(p.$("adv-results"));
  assert.ok(shown.includes("Model A") && shown.includes("Model B") && shown.includes("adv_r_code"));
  assert.ok(!shown.includes("ghost"), "a model that is not in the catalog is never shown");
  assert.ok(p.said.some((s) => s.includes("adv_st_ok") && s.includes("Model A")), "the result is announced");
  assert.equal(button(p, "cat_dl").length, 1);
  assert.equal(button(p, "cat_use").length, 1);
}

async function scenarioEmpty(src) {
  const p = page(src, OK);
  p.$("adv-open").onclick();
  await submit(p, "   ");
  assert.ok(!p.calls.some((c) => c[0] === "/advisor"), "nothing is asked with nothing to ask");
  assert.ok(p.said.includes("adv_st_empty"));
  p.tasks[4].onclick();
  assert.equal(p.tasks[4].attrs["aria-pressed"], "true");
  await submit(p, "");
  assert.deepEqual(p.calls.find((c) => c[0] === "/advisor")[1], { text: "", tasks: ["code"] });
}

async function scenarioActions(src) {
  const p = page(src, OK);
  p.$("adv-open").onclick();
  await submit(p, "x");
  await button(p, "cat_dl")[0].onclick();
  assert.ok(p.calls.some((c) => c[0] === "/catalog/download" && c[1].id === "a"));
  assert.ok(!p.dlg.open, "the dialog closes and the card of the list shows the progress");
  p.$("adv-open").onclick();
  await button(p, "cat_use")[0].onclick({ currentTarget: {} });
  assert.ok(p.calls.some((c) => c[0] === "use" && c[1] === "b.gguf"));
  p.$("adv-open").onclick();
  p.$("adv-close").onclick();
  assert.ok(!p.dlg.open);
}

async function scenarioImage(src) {
  const p = page(src, { status: "image", stated_gb: null, suggestions: [] });
  p.$("adv-open").onclick();
  await submit(p, "draw a cat");
  button(p, "adv_go_image")[0].onclick();
  assert.ok(!p.dlg.open && p.calls.some((c) => c[0] === "tab" && c[1] === "img"));
}

const SCENARIOS = [scenarioResults, scenarioEmpty, scenarioActions, scenarioImage];
for (const s of SCENARIOS) test(s.name, () => s(SRC));

const PLANTS = [
  [scenarioResults, ".filter((x) => x.e)", ".map((x) => (x.e ? x : { e: { id: \"ghost\", name: \"ghost\" }, reasons: [] }))"],
  [scenarioResults, "announce(render());", "render();"],
  [scenarioResults, "$(\"adv-text\").focus();\n  };", "\n  };"],
  [scenarioEmpty, "return tx || tasks.length ?", "return true ?"],
  [scenarioActions, "showCard(e); // the card", "// the card"],
  [scenarioImage, "dlg.close(); tab(to);", "tab(to);"],
];
test("every planted bug is caught", async () => {
  for (const [scenario, from, to] of PLANTS) {
    assert.ok(SRC.includes(from), "plant text not found: " + from);
    await assert.rejects(async () => scenario(SRC.replace(from, to)), "not caught: " + from);
  }
});

test("wiring", () => {
  assert.ok(INDEX.includes('<script src="/advisor.js"></script>'));
  assert.ok(read("src", "server.rs").includes('.route("/advisor.js", get(|| async { js(web!("advisor.js")) }))'));
  assert.ok(read("src", "server.rs").includes('.route("/advisor", post(crate::advisor::handler))'));
  assert.ok(read("src", "webdev.rs").includes('"advisor.js"'));
  const dlg = INDEX.slice(INDEX.indexOf('<dialog id="advdlg"'), INDEX.indexOf("</dialog>", INDEX.indexOf('<dialog id="advdlg"')));
  assert.ok(dlg.includes('aria-labelledby="adv-title"') && !dlg.includes("<section") && !dlg.includes("onclick"));
  assert.ok(INDEX.indexOf('id="adv-open"') > INDEX.indexOf('<section id="s-models"'), "the button is on the Models screen");
  assert.ok(!SRC.includes("innerHTML"));
});

test("every text exists in English and every code of the Rust side has one", () => {
  const extra = path.join(ROOT, "..", "NEW-I18N-KEYS.json");
  const en = Object.assign(require("./lib-i18n-en.js").english(), fs.existsSync(extra) ? JSON.parse(fs.readFileSync(extra, "utf8")) : {});
  const rust = read("src", "advisor.rs");
  const codes = new Set([...rust.matchAll(/add\([^;]*?"([a-z]+)"\);/g), ...rust.matchAll(/why\.push\("([a-z]+)"\)/g)].map((m) => m[1]));
  assert.ok(codes.size >= 16, [...codes].join());
  const used = [...codes].map((c) => "adv_r_" + c)
    .concat(["ok", "general", "empty", "image", "video", "unsupported", "none_fits"].map((s) => "adv_st_" + s))
    .concat([...(SRC + INDEX).matchAll(/(?:t\(|data-i18n(?:-ph|-aria)?=)"((?:adv|flt|cat)_[a-z_]*[a-z])"/g)].map((m) => m[1]));
  assert.deepEqual(used.filter((k) => !en[k]), []);
});
