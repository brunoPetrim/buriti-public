// The limit of the thinking and the "Answer now" button (web/index.html, src/native/think_limit.rs). Run: node --test tools/think-limit.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("fs"), path = require("path"), vm = require("vm");
const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").replace(/\r\n/g, "\n");
const page = read("web", "index.html");

/** The real functions of the page over a few fake elements. */
function make() {
  const from = page.indexOf("let THINK = false;"), to = page.indexOf('try { const v = localStorage.getItem("buriti-think-limit")');
  assert.ok(from > 0 && to > from, "the block is where the test looks for it");
  const els = {}, focused = [];
  const el = (id) => (els[id] ??= { id, checked: true, value: "0", hidden: true, disabled: false, options: [{}, { value: "512" }, { value: "2048" }, { value: "8192" }], addEventListener() {}, focus() { focused.push(id); } });
  const document = { activeElement: null };
  const ctx = vm.createContext({ $: el, document, localStorage: { getItem: () => null, setItem() {} }, crypto: require("crypto").webcrypto, t: (k) => k + " {n}", fmt: (s, a) => s.replace("{n}", a.n), LANG: "en", Uint8Array });
  vm.runInContext(page.slice(from, to) + "\nglobalThis.api = { body: thinkBody, now: thinkingNow, show: thinkNowShow, labels: thinkLimLabels, set: (a, b) => { THINK = a; THINK_LIM = b; }, id: () => ANSWER_ID };", ctx);
  return { ...ctx.api, el, document, focused };
}
const plain = (o) => JSON.parse(JSON.stringify(o));

test("only what differs from the default is sent", () => {
  const p = make();
  assert.deepStrictEqual(plain(p.body({})), {}, "an engine or a model without the option gets nothing");
  p.set(false, true);
  const b = plain(p.body({}));
  assert.deepStrictEqual(Object.keys(b), ["answer_id"], "no limit chosen: only the name for the button");
  assert.match(b.answer_id, /^[0-9a-f]{32}$/);
  assert.notStrictEqual(plain(p.body({})).answer_id, b.answer_id, "a new name for each request");
  p.el("think-lim").value = "2048";
  assert.strictEqual(plain(p.body({})).thinking_limit, 2048);
  p.set(true, true);
  p.el("think-on").checked = false;
  assert.deepStrictEqual(plain(p.body({})), { enable_thinking: false }, "no thinking, so no limit");
});

test("the button shows only while the model thinks", () => {
  const p = make();
  p.set(false, true);
  assert.strictEqual(p.now("<think>a", false), false, "no request is running");
  p.body({});
  assert.strictEqual(p.now("", false), false, "nothing was written yet");
  assert.strictEqual(p.now("<think>a", false), true);
  assert.strictEqual(p.now("\n<think>a</think> b", false), false);
  assert.strictEqual(p.now("An answer about <think>", false), false);
  assert.strictEqual(p.now("", true), true, "gpt-oss sends the reasoning apart");
  assert.strictEqual(p.now("The answer", true), false);
  p.set(true, true);
  assert.strictEqual(p.now("Let me see", false), true, "the prompt of this model opens the thinking");
  p.el("think-on").checked = false;
  assert.strictEqual(p.now("Let me see", false), false);
  p.set(false, false);
  assert.strictEqual(p.now("<think>a", false), false, "the engine cannot do it");
});

test("the keyboard focus is not lost when the button goes away", () => {
  const p = make();
  p.show(true);
  assert.strictEqual(p.el("think-now").hidden, false);
  p.document.activeElement = p.el("think-now");
  p.show(false);
  assert.deepStrictEqual(p.focused, ["stopgen"]);
  assert.strictEqual(p.el("think-now").hidden, true);
  p.document.activeElement = null;
  p.show(true); p.show(false);
  assert.strictEqual(p.focused.length, 1);
});

test("the choices say how many tokens they allow, and the server and the page agree on the names", () => {
  const p = make();
  p.labels();
  assert.deepStrictEqual([1, 2, 3].map((i) => p.el("think-lim").options[i].textContent), ["think_lim_short 512", "think_lim_medium 2,048", "think_lim_long 8,192"]);
  for (const v of ["512", "2048", "8192"]) assert.ok(page.includes(`<option value="${v}">`));
  assert.ok(read("src", "openai.rs").includes('v.get("thinking_limit")') && read("src", "answer_now.rs").includes('body.get("answer_id")'));
  assert.ok(read("src", "lan.rs").includes('("/api/answer-now", API)') && page.includes('post("/answer-now", { id: ANSWER_ID })'));
  assert.ok(page.includes('<select id="think-lim" aria-describedby="think-lim-hint">') && page.includes('for="think-lim"'));
});
