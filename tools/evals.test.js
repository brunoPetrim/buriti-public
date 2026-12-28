// The "My questions" tab of the Compare screen (web/evals.js, ROADMAP 90): the logic and the wiring. Run: node --test tools/evals.test.js
const test = require("node:test"), assert = require("node:assert"), fs = require("node:fs"), path = require("node:path");
const read = (...p) => fs.readFileSync(path.join(__dirname, "..", ...p), "utf8").replace(/\r\n/g, "\n");
const SRC = read("web", "evals.js"), INDEX = read("web", "index.html"), CMP = read("web", "compare.js"), RS = read("src", "compare", "evals.rs");
const load = (s) => { const m = { exports: {} }; new Function("module", s)(m); return m.exports; };
const row = (verdict, ms, text) => ({ status: verdict ? "done" : "failed", verdict, ms, text: text || "" });
const view = (o) => ({ run: 1, status: "running", current: 0, cases: [{ question: "Q1", expected: "=1+1" }, { question: 'say "hi", now', expected: "-5" }], sides: [{ model: "a", rows: [row("right", 1000, "x\ny"), row("check", 500, "@cmd")] }, { model: "b", rows: [row("wrong", 100), row(null, null)] }], ...o });

const countCase = (X) => { const v = view(); assert.deepEqual(v.sides.map((s) => X.count(s)), [{ right: 1, wrong: 0, check: 1, none: 0, all: 2, ms: 1500 }, { right: 0, wrong: 1, check: 0, none: 1, all: 2, ms: 100 }]); };
const whyCase = (X) => {
  const ok = { running: false, models: ["a"], a: "a", cases: 2 };
  assert.deepEqual([{}, { running: true }, { models: [] }, { a: "" }, { cases: 0 }].map((o) => X.whyNot({ ...ok, ...o })), ["", "cmp_why_busy", "ev_why_models", "ev_why_models", "err_ev_none"]);
};
const sayCase = (X) => {
  assert.deepEqual(X.sayFor(null, view()), { key: "ev_say_model", vars: { name: "a" } });
  assert.equal(X.sayFor(view(), view()), null, "nothing at every look");
  assert.equal(X.sayFor(view(), view({ current: 1 })).vars.name, "b");
  assert.equal(X.sayFor(view(), view({ status: "done" })).key, "ev_say_done");
  assert.equal(X.sayFor(view({ status: "done" }), view({ status: "done" })), null);
};
const csvCase = (X) => {
  const t = X.csv(view(), { question: "Question", expected: "Expected", verdict: "Result", time: "Seconds", right: "Right", wrong: "Wrong", check: "You" });
  const lines = t.split("\r\n");
  assert.equal(lines[0], '\uFEFF"Question","Expected","a","Result","Seconds","b","Result","Seconds"');
  assert.equal(lines[1], '"Q1","\'=1+1","x\ny","Right","1.0","","Wrong","0.1"', "a formula is only text");
  assert.equal(lines[2], '"say ""hi"", now","-5","\'@cmd","You","0.5","","",""');
};
test("evals: the logic", () => { const X = load(SRC); for (const c of [countCase, whyCase, sayCase, csvCase]) c(X); });
test("evals: planted defects are caught", () => {
  for (const [a, b, c] of [['n[r.verdict || "none"]++', "n.right++", countCase], ['if (!st.cases) return "err_ev_none";', "", whyCase], ["if (prev && prev.run === next.run && prev.current === next.current) return null;", "", sayCase], ['s = "\'" + s;', "", csvCase], ['.replace(/"/g, \'""\')', "", csvCase]]) {
    assert.ok(SRC.includes(a), a);
    assert.throws(() => c(load(SRC.replace(a, () => b))), undefined, a);
  }
});
test("evals: the page is wired, its texts exist and nothing of an answer becomes HTML", () => {
  assert.ok(INDEX.includes('<script src="/evals.js"></script>') && read("src", "server.rs").includes('.route("/evals.js"') && read("src", "webdev.rs").includes('"evals.js"'));
  assert.ok(CMP.includes("window.evalsOpen(panelOwn)") && !SRC.includes("innerHTML"));
  const table = require("./lib-i18n-en.js").english();
  const keys = new Set([...SRC.matchAll(/T\("([a-z_0-9]+)"/g)].map((m) => m[1]).concat(["ev_right", "ev_wrong", "ev_check", "ev_say_done", "ev_say_failed", "ev_say_cancelled", "ev_say_model", "ev_why_models", "help_f_evals"], [...RS.matchAll(/coded\("(err_[a-z_]+)"/g)].map((m) => m[1])));
  for (const k of keys) if (!k.endsWith("_")) assert.ok(table[k], "no English text for " + k);
});
