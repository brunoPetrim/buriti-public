"use strict";
// Tests of web/lora.js (the "Customize" screen: teach a model your style and format with a LoRA adapter, six steps): the pure logic (file kinds, warnings,
// advanced-field validation, the verdict levels, the curve, why Start is off, what to announce) and the screen against a fake server (the six steps, the
// preview and its warnings, the estimate, start / pause / resume / stop, resuming from a checkpoint, polling that stops when the tab is hidden, the result actions).
// The planted bugs of the round (BURITI_PLANT_A24_LORASCREEN=<n>, read here and applied to the source text; always off in the program) are in MUTANTS: the last
// test runs every one of them and checks that a scenario fails.
// Run: node --test tools/lora-screen.test.js
const test = require("node:test");
const assert = require("node:assert");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const read = (...p) => fs.readFileSync(path.join(ROOT, ...p), "utf8").split("\r\n").join("\n");
const SRC0 = read("web", "lora.js");
const INDEX = read("web", "index.html");

function englishKeys() {
  const en = require("./lib-i18n-en").english();
  // before the lead merges the round, the new texts are only in NEW-I18N-KEYS.json of the agent's folder
  try { Object.assign(en, JSON.parse(fs.readFileSync(path.join(ROOT, "..", "NEW-I18N-KEYS.json"), "utf8"))); } catch (e) { /* merged already */ }
  return en;
}
const KEYS = englishKeys();
const t = (k) => (KEYS[k] != null ? KEYS[k] : k);

// ------------------------------------------------------------------------------------------------ planted bugs (mutations of the source text)
const MUTANTS = [
  // 1: a run that "would take days" starts without the person saying they understand
  ['if (st.est.level === "hopeless" && !st.ack) return "cust_why_ack";', ""],
  // 2: a run that does not fit is allowed to start
  ['if (st.est.level === "no") return "cust_why_no";', ""],
  // 3: every poll announces progress
  ["if (b(next) > b(prev)) return", "if (true) return"],
  // 4: the file text is not sent
  ["await doPreview({ kind, name: f.name, text });", "await doPreview({ kind, name: f.name });"],
  // 5: the advanced settings are not sent to the estimate
  ['if (a) body.advanced = a;\n      const j = await (await post("/lora/estimate"', 'const j = await (await post("/lora/estimate"'],
  // 6: the poll timer keeps asking while the tab is hidden
  ["if (!isOpen()) { S.polling = false; return; }", ""],
  // 7: Stop acts at once, without the confirmation
  ['() => { S.confirm = "stop"; paintCtl(); const b = document.getElementById("cust-stop-yes"); if (b && b.focus) b.focus(); }', '() => act("stop")'],
  // 8: Delete acts at once
  ['() => { S.confirm = "del:" + id; S.sigs.res = null; paintResult(); }', "() => doDelete(id)"],
  // 9: Export skips the privacy warning
  ['() => askExport(id, "gguf")', '() => doExport(id, "gguf")'],
  // 10: no range check on the advanced fields
  ['if (n < min || n > max) { errors[k] = "range"; continue; }', ""],
  // 11: resume from a checkpoint forgets which one
  ['act("resume", { checkpoint_id: cid })', 'act("resume")'],
  // 12: the overfitting warning needs a 10x rise
  ["num(last.valid) > num(best.valid) * 1.1", "num(last.valid) > num(best.valid) * 10"],
  // 13: a model the trainer cannot use is selectable
  ["inp.disabled = true;", ""],
  // 14: the proposal to shorten the context does nothing
  ["S.adv.ctx = String(ev.proposal);", ""],
  // 15: Start is allowed while the chat is busy
  ["busyOther: chatBusy() ||", "busyOther: false ||"],
  // 16: the chats chosen are not sent
  ["ids: [...S.chatPick] });", "chat_ids: [...S.chatPick] });"],
  // 17: the curve is drawn outside its box
  ["const X = (s) => (num(s) / xmax) * W,", "const X = (s) => (num(s) / xmax) * H,"],
  // 18: a deleted adapter stays in the list
  ["S.adapters = (S.adapters || []).filter((a) => a.id !== id);", ""],
  // 19: more than 48 hours are not shown in days
  ["return sub(t(\"cust_dur_days\"), { n: Math.round(s / 86400) });", "return sub(t(\"cust_dur_days\"), { n: Math.round(s / 3600) });"],
  // 20: the current step is not marked for a screen reader
  ['if (n === S.step) b.setAttribute("aria-current", "step");', ""],
  // 21: the recommended model is the biggest one
  ["if (sized.length > 1) sized.reduce((a, b) => (b.size < a.size ? b : a)).rec = true;", "if (sized.length > 1) sized.reduce((a, b) => (b.size > a.size ? b : a)).rec = true;"],
  // 22: a failed training is not announced
  ['if (n === "failed") return t("cust_st_failed")', 'if (n === "failed") return ""; if (false) return t("cust_st_failed")'],
  // 23: the screen does not say which epoch is in the adapter that was just made
  ['if (state === "done" && s.kept_epoch != null) {', "if (false) {"],
  // 24: the epoch count is shown as the epoch that was kept
  ['sub(t("cust_ad_kept"), { kept: num(a.kept_epoch)', 'sub(t("cust_ad_kept"), { kept: num(a.epochs_run)'],
  // 25: a run that ended early looks unfinished
  ['const pct = state === "done" ? 100 : steps > 0', "const pct = steps > 0"],
  // 26: the checkpoint is read by a name the server does not send
  ["const cid = c.checkpoint_id;", "const cid = c.id;"],
  // 27: the date is cut out of a number
  ["if (!isFinite(n)) return", "if (true) return"],
  // 28: the format chosen for the joined file is not sent
  ["type: j.type };", "};"],
  // 29: a join starts with no room on the disk
  ["if (!v || !v.fits || j.busy || joinRunning()) { announce", "if (!v || j.busy || joinRunning()) { announce"],
  // 30: the licence of the base is not said
  ['lines.push(l.license ? sub(t("cust_join_licence")', 'if (false) lines.push(l.license ? sub(t("cust_join_licence")'],
  // 31: the join is not followed after it starts
  ["if (joinRunning() && isOpen()) S.timers.join = setTimeout(fetchJoin, POLL_MS);", ""],
  // 32: what the rounding lost is not shown
  ["for (const w of v.warnings) card.append(", "for (const w of []) card.append("],
  // 33: the plan of an older choice replaces the newer one
  ["if (S.join !== j || j.seq !== n) return;", ""],
];
function mutated(n) {
  const [from, to] = MUTANTS[n - 1];
  assert.ok(SRC0.includes(from), "mutant " + n + " no longer matches the source");
  return SRC0.replace(from, to);
}
const PLANT = Number(process.env.BURITI_PLANT_A24_LORASCREEN || 0);
const SRC = PLANT ? mutated(PLANT) : SRC0;
function pure(src) { const m = { exports: {} }; new Function("module", "window", "document", src)(m, undefined, undefined); return m.exports; }

// ------------------------------------------------------------------------------------------------ 1. the pure logic
function pureScenario(src) {
  const X = pure(src);
  const eq = assert.deepStrictEqual;
  // file kinds
  eq(["a.jsonl", "A.JSON", "x.ndjson", "t.csv", "t.tsv", "n.txt", "n.md", "p.pdf", "noext", ""].map(X.kindFromName), ["jsonl", "jsonl", "jsonl", "csv", "csv", "text", "text", "", "", ""]);
  // durations
  assert.strictEqual(X.fmtDur(45, t), "45 s");
  assert.strictEqual(X.fmtDur(1200, t), "20 min");
  assert.strictEqual(X.fmtDur(3 * 3600 + 20 * 60, t), "3 h 20 min");
  assert.strictEqual(X.fmtDur(3 * 86400, t), "3 days");
  assert.strictEqual(X.fmtMb(820), "820 MB"); assert.strictEqual(X.fmtMb(6554), "6.4 GB");
  // the models: the unsupported one says why (its own key, else a generic reason); the smallest supported one is recommended
  const rows = X.modelRows([{ id: "a", name: "A", ok: true, size_bytes: 900 }, { id: "b", name: "B", ok: true, size_bytes: 400 }, { id: "c", name: "C", ok: false, why_key: "nope_not_a_key" }, { id: "d", name: "D", ok: false, why_key: "cust_why_busy" }], t);
  eq(rows.map((r) => r.rec), [false, true, false, false]);
  assert.strictEqual(rows[2].why, t("cust_why_generic")); assert.strictEqual(rows[3].why, t("cust_why_busy")); assert.strictEqual(rows[0].why, "");
  assert.ok(!X.modelRows([{ id: "a", ok: true, size_bytes: 900 }], t)[0].rec, "one model is not 'the smallest'");
  // warnings
  assert.strictEqual(X.warningText({ code: "duplicates", text_key: "x_unknown" }, t), t("cust_warn_duplicates"));
  assert.strictEqual(X.warningText({ code: "zzz" }, t), "Warning from the data check: zzz.");
  assert.strictEqual(X.warningText({ code: "few_examples", text_key: "cust_ann_epoch", vars: { epoch: 2, epochs: 3 } }, t), "Epoch 2 of 3.");
  const pv = X.previewView({ examples: 3, tokens: 90, train: 2, valid: 1, sample: [1, 2, 3, 4, 5, 6, 7].map((i) => ({ prompt: "p" + i, answer: "a".repeat(400) })), warnings: [{ code: "few_examples" }] }, t);
  assert.strictEqual(pv.sample.length, 5, "five examples at most"); assert.ok(pv.sample[0].answer.length < 310 && pv.sample[0].answer.endsWith("..."));
  assert.ok(pv.counts.includes("3 examples") && pv.counts.includes("90 tokens") && pv.counts.includes("2 to learn") && pv.counts.includes("1 kept aside"));
  assert.strictEqual(pv.warnings.length, 1); assert.strictEqual(pv.empty, false);
  assert.strictEqual(X.previewView({ examples: 0 }, t).empty, true); assert.strictEqual(X.previewView(null, t), null);
  // the advanced fields
  eq(X.validateAdvanced({ rank: "16", alpha: "", lr: "0.0002", epochs: "3", ctx: "", seed: "7" }), { values: { rank: 16, lr: 0.0002, epochs: 3, seed: 7 }, errors: {} });
  eq(X.validateAdvanced({ rank: "999", epochs: "1.5", lr: "abc", ctx: "8", alpha: "0" }).errors, { rank: "range", epochs: "int", lr: "number", ctx: "range", alpha: "range" });
  eq(X.validateAdvanced({}), { values: {}, errors: {} });
  assert.ok(X.advErrorText("rank", "range", t).includes("between 1 and 256") && X.advErrorText("epochs", "int", t).includes("whole number"));
  // the estimate: four levels in words, with the generic sentence when the server's key is unknown
  const est = (level, o) => Object.assign({ seconds: 600, mem_mb: 3000, free_mb: 8000, verdict: { level, text_key: "lora_unknown_key", vars: {} } }, o || {});
  const lv = ["ok", "slow", "hopeless", "no"].map((l) => X.estimateView(est(l, l === "hopeless" ? { seconds: 4 * 86400, ctx_proposal: 256 } : {}), t));
  eq(lv.map((v) => v.level), ["ok", "slow", "hopeless", "no"]);
  eq(lv.map((v) => v.word), ["It fits", "It will be slow", "It would take days", "It does not fit"]);
  assert.ok(lv[0].text.includes("10 min") && lv[2].text.includes("4 days") && lv[2].text.includes("not practical") && lv[3].text.includes("does not fit"));
  assert.strictEqual(lv[2].proposal, 256); assert.strictEqual(lv[0].proposal, 0);
  assert.ok(lv[0].line.includes("2.9 GB") && lv[0].line.includes("7.8 GB free"));
  assert.strictEqual(X.estimateView(est("ok", { mem_mb: 7500 }), t).tight, true);
  assert.strictEqual(X.estimateView(est("weird"), t).level, "no", "an unknown level is the careful one");
  assert.strictEqual(X.estimateView(null, t), null);
  // why Start is off, in order
  const ok = { busyOther: false, live: false, model: "m", data: { empty: false }, advErrors: {}, name: "x", est: { level: "ok" }, ack: false, estimating: false };
  assert.strictEqual(X.whyNotStart(ok), "");
  const why = (o) => X.whyNotStart(Object.assign({}, ok, o));
  assert.strictEqual(why({ live: true }), "cust_why_running"); assert.strictEqual(why({ busyOther: true }), "cust_why_busy");
  assert.strictEqual(why({ model: "" }), "cust_why_model"); assert.strictEqual(why({ data: null }), "cust_why_data"); assert.strictEqual(why({ data: { empty: true } }), "cust_why_data");
  assert.strictEqual(why({ advErrors: { rank: "range" } }), "cust_why_adv"); assert.strictEqual(why({ name: "  " }), "cust_why_name");
  assert.strictEqual(why({ estimating: true }), "cust_why_estimating"); assert.strictEqual(why({ est: null }), "cust_why_estimating");
  assert.strictEqual(why({ est: { level: "no" } }), "cust_why_no");
  assert.strictEqual(why({ est: { level: "hopeless" } }), "cust_why_ack"); assert.strictEqual(why({ est: { level: "hopeless" }, ack: true }), "");
  assert.strictEqual(why({ est: { level: "slow" } }), "");
  // the curve
  const m = X.curveModel([{ step: 0, train: 4 }, { step: 100, train: 2, valid: 3 }, { step: 200, train: 1, valid: 2 }], 200, 400, 160);
  assert.strictEqual(m.train, "0,0 200,80 400,120"); assert.strictEqual(m.valid, "200,40 400,80"); assert.strictEqual(m.n, 3);
  assert.strictEqual(X.curveModel([], 10, 400, 160).n, 0);
  assert.ok(X.curveModel([{ step: 5, train: 1 }], 0, 400, 160).train.startsWith("400,"), "no total: the last step is the right edge");
  // overfitting: validation rises while training falls (needs three validation points)
  const ov = [{ step: 1, train: 3, valid: 3 }, { step: 2, train: 2, valid: 2 }, { step: 3, train: 1, valid: 2.5 }];
  assert.strictEqual(X.overfitting(ov), true);
  assert.strictEqual(X.overfitting([{ step: 1, train: 3, valid: 3 }, { step: 2, train: 2, valid: 2.1 }, { step: 3, train: 1, valid: 1.5 }]), false);
  assert.strictEqual(X.overfitting(ov.slice(0, 2)), false);
  const sumTxt = X.curveSummary({ curve: ov }, t);
  assert.ok(sumTxt.includes("from 3.00 to 1.00 at step 3") && sumTxt.includes("Validation loss is 2.50") && sumTxt.includes("memorise"));
  assert.strictEqual(X.curveSummary({ curve: [] }, t), t("cust_curve_none"));
  assert.ok(X.curveSummary({ curve: [{ step: 1, train: 2 }] }, t).includes("no validation loss yet"));
  // the status
  const sv = X.statusView({ state: "running", step: 50, steps: 200, epoch: 1, epochs: 3, tokens_per_s: 12.34, eta_s: 5400, mem_mb: 2048, loss_train: 1.234, loss_valid: 1.5 }, t);
  assert.strictEqual(sv.pct, 25); assert.strictEqual(sv.headline, "Training.");
  const all = sv.lines.join("|");
  for (const w of ["Step 50 of 200", "epoch 1 of 3", "12.3 tokens per second", "Time left: about 1 h 30 min", "2.0 GB", "Training loss 1.23, validation loss 1.50"]) assert.ok(all.includes(w), w);
  assert.ok(!X.statusView({ state: "paused", step: 1, steps: 2, eta_s: 5 }, t).lines.join("").includes("Time left"), "no time left while paused");
  assert.strictEqual(X.statusView(null, t).state, "idle");
  assert.strictEqual(X.statusView({ state: "failed", error: "Out of memory" }, t, (m2) => m2 + "!").error, "Out of memory!");
  // the epoch that is kept: the best one so far while it runs, the one in the file at the end
  const bestRun = X.statusView({ state: "running", step: 50, steps: 200, epoch: 4, epochs: 9, best_epoch: 2, best_loss: 1.25, loss_train: 1 }, t).lines.join("|");
  assert.ok(bestRun.includes("Best epoch so far: 2 (validation loss 1.25)"), bestRun);
  assert.ok(!X.statusView({ state: "running", step: 1, steps: 200, epoch: 1, epochs: 9, best_epoch: 0, best_loss: null }, t).lines.join("").includes("Best epoch"));
  const kd = X.statusView({ state: "done", step: 100, steps: 200, epoch: 5, epochs: 9, kept_epoch: 2, epochs_run: 5, stopped_early: true, loss_train: 0.5, loss_valid: 1.25 }, t);
  assert.strictEqual(kd.pct, 100, "a run that ended early is finished");
  assert.ok(kd.lines.join("|").includes("Epoch 2 of the 5") && kd.lines.join("|").includes("stopped early after epoch 5"), kd.lines.join("|"));
  const kl = X.statusView({ state: "done", step: 200, steps: 200, kept_epoch: 0, epochs_run: 3, stopped_early: false }, t).lines.join("|");
  assert.ok(kl.includes("last epoch") && !kl.includes("stopped early"), kl);
  assert.ok(X.curveSummary({ curve: ov, best_epoch: 2 }, t).includes("epoch 2") && !X.curveSummary({ curve: ov, best_epoch: 2 }, t).includes("Consider stopping"));
  assert.strictEqual(X.keptText({ kept_epoch: 2, epochs_run: 5 }, t), "Holds epoch 2 of the 5 that were run (the lowest validation loss)");
  assert.strictEqual(X.keptText({}, t), ""); assert.strictEqual(X.keptText({ kept_epoch: 0, epochs_run: 3 }, t), t("cust_ad_kept_last"));
  eq([X.dayOf(1797588000), X.dayOf("2026-12-18T10:00:00Z"), X.dayOf(null)], ["2026-12-18", "2026-12-18", "-"]);
  // the joined file
  const gb = 1073741824;
  const jp = X.joinPlanView({ output: "b-joined.gguf", input_bytes: 2 * gb, output_bytes: 3 * gb, need_bytes: 4 * gb, free_bytes: gb, fits: false, lossy: true, licence: { license: "L1", catalog_id: "c" } }, t);
  assert.ok(jp.lines[0].includes("b-joined.gguf, 3.0 GB") && jp.lines[0].includes("2.0 GB") && jp.lines.includes(t("cust_join_lossy")) && jp.lines.join("|").includes("L1"), jp.lines.join("|"));
  assert.ok(!jp.fits && jp.space.includes("4.0 GB needed, 1.0 GB free") && jp.catalogId === "c");
  eq(X.joinPlanView({ output: "x", fits: true, licence: {} }, t).lines.slice(1), [t("cust_join_licence_unknown")]);
  assert.strictEqual(X.joinPlanView(null, t), null); assert.strictEqual(X.joinStatusView({ state: "idle" }, t), null);
  assert.strictEqual(X.joinStatusView({ state: "running", phase: "joining", done: 1, total: 4, output: "o" }, t).line, "Writing o: 25%");
  const jd = X.joinStatusView({ state: "done", output: "o", kept: 0.914, noise: 0.3, warnings: ["w"] }, t, (m2) => m2 + "!");
  assert.ok(jd.kept.startsWith("91% ") && jd.kept.includes("30%")); eq(jd.warnings, ["w!"]);
  assert.ok(X.joinStatusView({ state: "failed", error: "Broken" }, t).line.includes("Broken"));
  // what to announce
  const run = (step, epoch) => ({ state: "running", step, steps: 200, epoch: epoch || 1, epochs: 3 });
  assert.strictEqual(X.announceFor(null, null, t), "");
  assert.strictEqual(X.announceFor({ state: "idle" }, run(0), t), t("cust_ann_started"));
  assert.strictEqual(X.announceFor({ state: "paused" }, run(0), t), t("cust_ann_resumed"));
  assert.strictEqual(X.announceFor(run(5), run(8), t), "", "a plain poll says nothing");
  assert.strictEqual(X.announceFor(run(15), run(20), t), "10 percent done.");
  assert.strictEqual(X.announceFor(run(100), run(100, 2), t), "Epoch 2 of 3.");
  assert.strictEqual(X.announceFor(run(5), { state: "paused" }, t), t("cust_ann_paused"));
  assert.strictEqual(X.announceFor(run(5), { state: "done" }, t), t("cust_ann_done"));
  assert.strictEqual(X.announceFor(run(5), { state: "cancelled" }, t), t("cust_ann_cancelled"));
  assert.ok(X.announceFor(run(5), { state: "failed", error: "Out of memory" }, t).includes("Out of memory"));
  // the steps
  assert.strictEqual(X.stepReady(2, { model: "" }), false); assert.strictEqual(X.stepReady(2, { model: "m" }), true);
  assert.strictEqual(X.stepReady(3, { data: { empty: true } }), false); assert.strictEqual(X.stepReady(3, { data: { empty: false } }), true);
  const rc = (o) => [3, 4, 5, 6].map((n) => X.reachable(n, o));
  eq(rc({}), [false, false, false, false]);
  eq(rc({ model: "m" }), [true, false, false, false]);
  eq(rc({ model: "m", data: { empty: false } }), [true, true, false, false]);
  eq(rc({ model: "m", data: { empty: false }, live: true }), [true, true, true, false]);
  eq(rc({ checkpoints: 1 }), [false, false, true, false]);
  eq(rc({ adapters: 2 }), [false, false, false, true]);
  // the error of a call
  assert.strictEqual(X.errorView(new Error(JSON.stringify({ error: "Busy.", code: "cust_why_busy" })), t), t("cust_why_busy"));
  assert.strictEqual(X.errorView(new Error(JSON.stringify({ error: "Busy.", code: "err_unknown" })), t, (m2) => "<" + m2 + ">"), "<Busy.>");
  assert.strictEqual(X.errorView(new Error("plain text"), t), "plain text");
  const withArgs = JSON.stringify({ error: "x", code: "cust_why_busy", args: ["exit code 1"] });
  assert.strictEqual(X.errorView(new Error(withArgs), t, (m2) => "filled:" + JSON.parse(m2).args[0]), "filled:exit code 1");
  assert.strictEqual(X.errorView(null, t), t("cust_err_generic"));
}

// ------------------------------------------------------------------------------------------------ 2. the screen with a fake server
class Text { constructor(s) { this.nodeType = 3; this.data = String(s); this.parent = null; } get textContent() { return this.data; } }
class El {
  constructor(tag) {
    this.nodeType = 1; this.tag = tag; this.attrs = {}; this.children = []; this.parent = null; this.listeners = {};
    this.className = ""; this.value = ""; this.checked = false; this.disabled = false; this.style = {}; this.files = null;
    this.onclick = null; this.onchange = null; this.oninput = null;
    this.classes = new Set();
    const self = this;
    this.classList = { contains: (c) => self.classes.has(c), add: (c) => self.classes.add(c), remove: (c) => self.classes.delete(c) };
  }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  get id() { return this.attrs.id || ""; }
  set innerHTML(v) { throw new Error("innerHTML is not allowed in lora.js"); }
  _adopt(n) { if (n.parent) n.parent.children.splice(n.parent.children.indexOf(n), 1); n.parent = this; return n; }
  append(...ns) { for (const n of ns) this.children.push(this._adopt(n)); }
  replaceChildren(...ns) { for (const c of this.children) c.parent = null; this.children = []; this.append(...ns); }
  get textContent() { return this.children.map((c) => c.textContent).join(""); }
  set textContent(s) { for (const c of this.children) c.parent = null; this.children = []; if (s !== "") this.append(new Text(s)); }
  addEventListener(tp, f) { (this.listeners[tp] = this.listeners[tp] || []).push(f); }
  focus() { this.ownerDoc.active = this; }
  contains(n) { let r = false; this.walk((x) => { if (x === n) r = true; }); return r; }
  click() { const ev = { preventDefault() {} }; if (this.onclick) this.onclick(ev); for (const f of this.listeners.click || []) f(ev); }
  walk(f) { f(this); for (const c of this.children) if (c.nodeType === 1) c.walk(f); }
  find(pred) { let r = null; this.walk((n) => { if (!r && pred(n)) r = n; }); return r; }
  all(pred) { const r = []; this.walk((n) => { if (pred(n)) r.push(n); }); return r; }
}
function makeDoc() {
  const doc = { active: null, documentElement: { dir: "" } };
  Object.defineProperty(doc, "activeElement", { get() { return doc.active; } });
  doc.createElement = (tag) => { const e = new El(tag); e.ownerDoc = doc; return e; };
  doc.createElementNS = (ns, tag) => { const e = doc.createElement(tag); e.ns = ns; return e; };
  doc.createTextNode = (s) => new Text(s);
  doc.body = doc.createElement("body");
  doc.head = doc.createElement("head");
  doc.getElementById = (id) => doc.body.find((n) => n.id === id) || doc.head.find((n) => n.id === id);
  return doc;
}
function cut(re, what) { const m = re.exec(INDEX); assert.ok(m, what + " is missing from web/index.html"); return m[0]; }
const PAGE_FUNCS = [
  cut(/^function h\(tag, props = \{\}, \.\.\.kids\) \{[\s\S]*?\n\}/m, "h()"),
  cut(/^async function api\(path, opts = \{\}\) \{[\s\S]*?\n\}/m, "api()"),
  cut(/^const post = [^\r\n]*/m, "post()"),
].join("\n");

const tick = () => new Promise((r) => setImmediate(r));
async function settle(n = 12) { for (let i = 0; i < n; i++) await tick(); }
const resp = (status, body) => ({ ok: status < 400, status, statusText: "x", json: async () => (typeof body === "string" ? JSON.parse(body) : body), text: async () => (typeof body === "string" ? body : JSON.stringify(body)), blob: async () => ({ size: 3, body }) });

const MODELS = [{ id: "m2", name: "Qwen 1.5B", ok: true, size_bytes: 1.1e9 }, { id: "m1", name: "Qwen 0.5B", ok: true, size_bytes: 4e8 }, { id: "m3", name: "Gemma 3 4B", ok: false, why_key: "lora_why_arch" }];
const SAMPLE = [1, 2, 3, 4, 5].map((i) => ({ prompt: "question " + i, answer: "answer " + i }));
const PREVIEW = { data_id: "d1", examples: 120, tokens: 30000, train: 108, valid: 12, sample: SAMPLE, warnings: [{ code: "duplicates", text_key: "lora_warn_dup", vars: {} }] };
const ADAPTER = { id: "a1", name: "My style", base_sha256: "0123456789abcdef0123", base_name: "Qwen 0.5B", created: 1797588000, settings: { rank: 8, epochs: 3 }, size_bytes: 2097152, kept_epoch: 2, epochs_run: 3 };
const estFor = (body) => {
  const ctx = body.advanced && body.advanced.ctx;
  if (body.mode === "fast") return { seconds: 600, mem_mb: 2000, free_mb: 8000, verdict: { level: "ok", text_key: "lora_v_ok", vars: {} }, settings: { rank: 4 } };
  if (body.mode === "balanced") return { seconds: 7200, mem_mb: 3000, free_mb: 8000, verdict: { level: "slow", text_key: "lora_v_slow", vars: {} }, settings: { rank: 8 } };
  if (ctx) return { seconds: 3600, mem_mb: 3000, free_mb: 8000, verdict: { level: "slow", text_key: "lora_x", vars: {} }, settings: { rank: 16, ctx } };
  return { seconds: 3 * 86400, mem_mb: 9000, free_mb: 8000, verdict: { level: "hopeless", text_key: "lora_x", vars: {} }, ctx_proposal: 256, settings: { rank: 16 } };
};

function boot(src, opts) {
  opts = opts || {};
  const doc = makeDoc();
  const screen = doc.createElement("div"); screen.setAttribute("id", "cust-screen"); doc.body.append(screen);
  const sec = doc.createElement("section"); sec.setAttribute("id", "s-lora"); sec.classes.add("on"); doc.body.append(sec);
  const tab = doc.createElement("button"); tab.setAttribute("id", "t-lora"); doc.body.append(tab);
  const S = { calls: [], models: MODELS, chats: [{ id: "c1", title: "Trip plan" }, { id: "c2", title: "" }], preview: PREVIEW, status: { state: "idle" }, checkpoints: [], adapters: [], startError: null, estimate: estFor };
  Object.assign(S, opts.server || {});
  const timers = []; let tid = 0;
  const announced = [], missing = new Set(), anchors = [];
  const fakeFetch = async (url, init) => {
    init = init || {};
    const method = init.method || "GET", full = String(url).replace(/^\/api/, ""), p = full.split("?")[0];
    const body = init.body ? JSON.parse(init.body) : null;
    S.calls.push({ method, path: p, full, body });
    if (p === "/lora/models") return resp(200, S.models);
    if (p === "/chats") return resp(200, S.chats);
    if (p === "/lora/data/preview") { if (S.previewError) return resp(400, S.previewError); return resp(200, S.preview); }
    if (p === "/lora/estimate") return resp(200, S.estimate(body));
    if (p === "/lora/train/start") { if (S.startError) return resp(400, S.startError); S.status = { state: "running", step: 0, steps: 200, epoch: 1, epochs: 3, curve: [] }; return resp(200, { job: "j1" }); }
    if (p === "/lora/train/status") return resp(200, S.status);
    if (p === "/lora/train/pause") { S.status = Object.assign({}, S.status, { state: "paused" }); return resp(200, {}); }
    if (p === "/lora/train/resume") { S.status = Object.assign({}, S.status, { state: "running" }); return resp(200, {}); }
    if (p === "/lora/train/stop") { S.status = Object.assign({}, S.status, { state: "cancelled" }); return resp(200, {}); }
    if (p === "/lora/checkpoints") return resp(200, S.checkpoints);
    if (p === "/lora/adapters") return resp(200, S.adapters);
    if (p === "/lora/adapters/use") return resp(200, {});
    if (p === "/lora/adapters/delete") return resp(200, {});
    if (p === "/lora/adapters/export") return resp(200, "bytes");
    if (p === "/imatrix") return resp(200, { items: S.matrices || [] });
    if (p === "/lora/join/plan") { if (S.planGate) await S.planGate(body); if (S.planError) return resp(400, S.planError); return resp(200, Object.assign({ output: "Qwen-joined-My-style" + (body.type === "same" ? "" : "-" + body.type) + ".gguf", input_bytes: 4e8, output_bytes: 4e8, need_bytes: 5e8, free_bytes: 9e9, fits: true, lossy: body.type === "same", licence: { license: "Apache 2.0", catalog_id: "qwen" } }, S.plan)); }
    if (p === "/lora/join") { S.join = { state: "running", phase: "joining", done: 1, total: 4, output: "Qwen-joined.gguf", warnings: [] }; return resp(200, { ok: true }); }
    if (p === "/lora/join/status") return resp(200, S.join || { state: "idle" });
    if (p === "/lora/join/cancel") { S.join = { state: "cancelled", warnings: [] }; return resp(200, {}); }
    if (p === "/lora/compare") return resp(200, { base: "Plain answer.", adapted: "Styled answer." });
    return resp(404, "no route " + p);
  };
  const ctx = {
    document: doc, fetch: fakeFetch, TOKEN: "tok", sessionExpired() {}, console, LANG: "en",
    t: (k) => { if (!(k in KEYS) && !/^(err_)?lora_/.test(k)) missing.add(k); return KEYS[k] != null ? KEYS[k] : k; },
    tm: (m) => String(m),
    announce: (m) => announced.push(m),
    setTimeout: (f, ms) => { timers.push({ id: ++tid, f, ms }); return tid; },
    clearTimeout: (id) => { const i = timers.findIndex((x) => x.id === id); if (i >= 0) timers.splice(i, 1); },
    URL: { createObjectURL: (b) => { anchors.push(b); return "blob:x"; }, revokeObjectURL() {} },
    Date, JSON, Math, Set, Promise, Error, String, Number, Array, Object, Map, RegExp, Infinity, isFinite,
  };
  if (opts.chatBusy) ctx.BUSY = true;
  ctx.window = ctx;
  vm.createContext(ctx);
  vm.runInContext(PAGE_FUNCS + "\nthis.h = h; this.api = api; this.post = post;", ctx);
  vm.runInContext(src, ctx);
  const page = {
    ctx, doc, S, timers, announced, missing, screen, sec, tab, anchors,
    $: (id) => doc.getElementById(id),
    calls: (prefix) => S.calls.filter((c) => c.path.startsWith(prefix)),
    async advance() { const ts = timers.splice(0); for (const x of ts) await x.f(); await settle(); },
    async click(id) { const e = page.$(id); assert.ok(e, "no element " + id); e.click(); await settle(); },
    async check(id, on) { const e = page.$(id); assert.ok(e, "no element " + id); e.checked = on; e.onchange(); await settle(); },
    async type(id, v) { const e = page.$(id); assert.ok(e, "no element " + id); e.value = v; e.oninput(); await settle(); },
    async open() { tab.click(); await settle(); },
    async pickFile(name, text, size) { const f = page.$("cust-file"); assert.ok(f, "no file input"); f.files = [{ name, size: size == null ? text.length : size, text: async () => text }]; f.onchange(); await settle(); },
    text: () => screen.textContent,
    off: (id) => page.$(id).getAttribute("aria-disabled") === "true",
  };
  return page;
}

// the first three steps up to the settings
async function toSettings(p) {
  await p.open();
  await p.click("cust-next");
  await p.check("cust-model-m1", true);
  await p.click("cust-next");
  await p.pickFile("talk.jsonl", '{"messages":[]}');
  await p.click("cust-next");
}

async function stepsScenario(src) {
  const p = boot(src);
  await p.open();
  for (const c of ["/lora/models", "/lora/train/status", "/lora/checkpoints", "/lora/adapters"]) assert.strictEqual(p.calls(c).length, 1, c);
  // the six steps in an ordered list of buttons; the current one is marked
  const nav = p.$("cust-steps");
  assert.strictEqual(nav.tag, "ol"); assert.ok(nav.getAttribute("aria-label"));
  const btns = nav.all((n) => n.tag === "button");
  assert.deepStrictEqual(btns.map((b) => b.textContent), ["1. Goal", "2. Model", "3. Data", "4. Settings", "5. Training", "6. Result"]);
  assert.strictEqual(p.$("cust-step-1").getAttribute("aria-current"), "step");
  assert.strictEqual(p.$("cust-step-2").getAttribute("aria-current"), null);
  assert.strictEqual(p.off("cust-step-4"), true, "a step with no model and no data cannot be reached");
  assert.strictEqual(p.off("cust-step-2"), false);
  // the honest notice and the goals
  const honest = p.$("cust-honest").textContent;
  assert.ok(honest.includes("style and format") && honest.includes("not facts") && honest.includes("document search") && honest.includes("validation loss"));
  assert.ok(p.$("cust-goal-format").checked && p.$("cust-goal-need").textContent.includes("at least 50"));
  await p.check("cust-goal-tone", true);
  assert.ok(p.$("cust-goal-need").textContent.includes("your tone"), "the hint follows the goal");
  // step 2: the model that cannot be trained is greyed with its reason; the smallest is recommended
  await p.click("cust-next");
  assert.strictEqual(p.$("cust-step-2").getAttribute("aria-current"), "step");
  assert.strictEqual(p.$("cust-model-m3").disabled, true);
  assert.ok(p.$("cust-model-m3-why").textContent.includes("Not supported yet") && (p.$("cust-model-m3-why").textContent.includes(t("cust_why_generic")) || p.$("cust-model-m3-why").textContent.includes("Only dense Llama")));
  assert.strictEqual(p.$("cust-model-m1").disabled, false);
  assert.ok(p.$("cust-models").textContent.includes("Qwen 0.5B (recommended") && !p.$("cust-models").textContent.includes("Qwen 1.5B (recommended"));
  assert.strictEqual(p.off("cust-next"), true); assert.ok(p.$("cust-next-why"));
  await p.click("cust-next");
  assert.strictEqual(p.$("cust-step-2").getAttribute("aria-current"), "step", "Next does nothing without a model");
  await p.check("cust-model-m1", true);
  assert.strictEqual(p.off("cust-next"), false);
  assert.strictEqual(p.off("cust-step-3"), false, "the step opens once a model is chosen");
  await p.click("cust-back");
  assert.strictEqual(p.$("cust-step-1").getAttribute("aria-current"), "step");
  assert.ok(p.announced.some((a) => a.startsWith("Step 2: Model")), "the step change is announced");
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function dataScenario(src) {
  const p = boot(src);
  await p.open(); await p.click("cust-next"); await p.check("cust-model-m1", true); await p.click("cust-next");
  assert.strictEqual(p.off("cust-next"), true, "no data yet");
  // a file the program does not read
  await p.pickFile("book.pdf", "x");
  assert.ok(p.$("cust-data-err").textContent.includes("book.pdf") && p.$("cust-data-err").getAttribute("role") === "alert");
  assert.strictEqual(p.calls("/lora/data/preview").length, 0);
  await p.pickFile("big.jsonl", "x", 30 * 1024 * 1024);
  assert.ok(p.$("cust-data-err").textContent.includes("too large"));
  assert.strictEqual(p.calls("/lora/data/preview").length, 0, "a huge file is not sent");
  // a good file: its TEXT is sent (no path), kind from the extension
  await p.pickFile("talk.jsonl", '{"a":1}\n{"a":2}');
  const pc = p.calls("/lora/data/preview");
  assert.strictEqual(pc.length, 1);
  assert.deepStrictEqual(pc[0].body, { kind: "jsonl", name: "talk.jsonl", text: '{"a":1}\n{"a":2}' });
  assert.ok(p.$("cust-prev-counts").textContent.includes("120 examples") && p.$("cust-prev-counts").textContent.includes("108 to learn"));
  assert.strictEqual(p.$("cust-sample").all((n) => n.tag === "li").length, 5, "five examples");
  assert.ok(p.$("cust-sample").textContent.includes("question 1") && p.$("cust-sample").textContent.includes("answer 5"));
  assert.ok(p.$("cust-warnings").textContent.includes("Some examples are repeated"), "the warning in words");
  assert.ok(p.$("cust-file-name").textContent.includes("talk.jsonl"));
  assert.ok(p.announced.some((a) => a.includes("120 examples") && a.includes("1 warnings")));
  assert.strictEqual(p.off("cust-next"), false);
  // csv and text kinds
  await p.pickFile("t.csv", "q,a"); assert.strictEqual(p.calls("/lora/data/preview")[1].body.kind, "csv");
  await p.pickFile("t.txt", "hello"); assert.strictEqual(p.calls("/lora/data/preview")[2].body.kind, "text");
  // a server error
  p.S.previewError = JSON.stringify({ error: "The data is not valid JSON on line 3.", code: "err_lora_data" });
  await p.pickFile("bad.jsonl", "{"); assert.ok(p.$("cust-data-err").textContent.includes("line 3"));
  assert.ok(!p.$("cust-preview"), "an old preview does not stay");
  assert.strictEqual(p.off("cust-next"), true);
  p.S.previewError = null;
  // an empty result does not let the person go on
  p.S.preview = { data_id: "d0", examples: 0, tokens: 0, train: 0, valid: 0, sample: [], warnings: [{ code: "few_examples" }] };
  await p.pickFile("e.txt", "");
  assert.ok(p.$("cust-prev-empty")); assert.strictEqual(p.off("cust-next"), true);
  // from the saved chats: a list to tick, the chosen ids are sent
  p.S.preview = PREVIEW;
  await p.click("cust-chats-btn");
  assert.strictEqual(p.calls("/chats").length, 1);
  assert.ok(p.$("cust-chat-c1") && p.$("cust-chat-c2"));
  assert.ok(p.$("cust-chats").textContent.includes("Trip plan") && p.$("cust-chats").textContent.includes("(untitled chat)"));
  await p.check("cust-chat-c2", false);
  await p.click("cust-chats-build");
  const cb = p.calls("/lora/data/preview").pop().body;
  assert.deepStrictEqual(cb, { kind: "chats", name: "Saved chats", ids: ["c1"] });
  await p.click("cust-chats-all"); await p.click("cust-chats-all");
  assert.strictEqual(p.off("cust-chats-build"), true, "none ticked: build is off");
  const n0 = p.calls("/lora/data/preview").length;
  await p.click("cust-chats-build"); assert.strictEqual(p.calls("/lora/data/preview").length, n0);
  // no saved chats
  const q = boot(src, { server: { chats: [] } });
  await q.open(); await q.click("cust-next"); await q.check("cust-model-m1", true); await q.click("cust-next"); await q.click("cust-chats-btn");
  assert.ok(q.$("cust-chats-none"));
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function settingsScenario(src) {
  const p = boot(src);
  await toSettings(p);
  assert.strictEqual(p.$("cust-step-4").getAttribute("aria-current"), "step");
  // the estimate is asked at once for the chosen mode, with no advanced fields
  let ec = p.calls("/lora/estimate");
  assert.strictEqual(ec.length, 1);
  assert.deepStrictEqual(ec[0].body, { model: "m1", data_id: "d1", mode: "balanced" });
  assert.strictEqual(p.$("cust-est-verdict").getAttribute("data-level"), "slow");
  assert.ok(p.$("cust-est-verdict").textContent.includes("It will be slow") && p.$("cust-est-line").textContent.includes("2 h") && p.$("cust-est-line").textContent.includes("2.9 GB"));
  assert.ok(p.$("cust-est").textContent.includes("an estimate"), "it says that it is an estimate");
  assert.strictEqual(p.off("cust-start"), false, "slow still starts");
  assert.strictEqual(p.$("cust-name").value, "My adapter");
  // Fast: ok
  await p.check("cust-mode-fast", true); await p.advance();
  ec = p.calls("/lora/estimate"); assert.strictEqual(ec[ec.length - 1].body.mode, "fast");
  assert.strictEqual(p.$("cust-est-verdict").getAttribute("data-level"), "ok"); assert.ok(p.$("cust-est-verdict").textContent.includes("It fits"));
  // Quality: days. Start is off until the person says they understand; a shorter context is proposed
  await p.check("cust-mode-quality", true); await p.advance();
  assert.strictEqual(p.$("cust-est-verdict").getAttribute("data-level"), "hopeless");
  assert.ok(p.$("cust-est-verdict").textContent.includes("It would take days") && p.$("cust-est-verdict").textContent.includes("3 days") && p.$("cust-est-verdict").textContent.includes("not practical"));
  assert.ok(p.$("cust-est").className.includes("warn"));
  assert.strictEqual(p.off("cust-start"), true); assert.ok(p.$("cust-why").textContent.includes("understand how long"));
  const n0 = p.calls("/lora/train/start").length;
  await p.click("cust-start"); assert.strictEqual(p.calls("/lora/train/start").length, n0, "not without the box");
  assert.ok(p.announced.some((a) => a.includes("understand how long")), "and it says why");
  await p.check("cust-ack", true);
  assert.strictEqual(p.off("cust-start"), false);
  assert.ok(p.$("cust-ack").parent.textContent.includes("3 days"));
  // the proposal re-estimates with the new context
  assert.ok(p.$("cust-ctx-propose").textContent.includes("256"));
  await p.click("cust-ctx-propose");
  ec = p.calls("/lora/estimate");
  assert.deepStrictEqual(ec[ec.length - 1].body.advanced, { ctx: 256 });
  assert.strictEqual(p.$("cust-est-verdict").getAttribute("data-level"), "slow");
  assert.ok(p.$("cust-adv-ctx").value === "256", "the advanced fold-out shows it");
  // advanced fields validate
  await p.type("cust-adv-rank", "999");
  assert.ok(p.$("cust-adv-rank-err").textContent.includes("between 1 and 256")); assert.strictEqual(p.$("cust-adv-rank").getAttribute("aria-invalid"), "true");
  assert.strictEqual(p.off("cust-start"), true); assert.ok(p.$("cust-why").textContent.includes("advanced settings"));
  await p.type("cust-adv-epochs", "2.5"); assert.ok(p.$("cust-adv-epochs-err").textContent.includes("whole number"));
  await p.type("cust-adv-rank", "16"); await p.type("cust-adv-epochs", "2");
  assert.strictEqual(p.$("cust-adv-rank-err").textContent, ""); assert.strictEqual(p.$("cust-adv-rank").getAttribute("aria-invalid"), null);
  await p.advance();
  ec = p.calls("/lora/estimate");
  assert.deepStrictEqual(ec[ec.length - 1].body.advanced, { rank: 16, epochs: 2, ctx: 256 });
  // the toggle
  assert.strictEqual(p.$("cust-adv-toggle").getAttribute("aria-expanded"), "true");
  await p.click("cust-adv-toggle");
  assert.ok(!p.$("cust-adv-rank")); assert.strictEqual(p.$("cust-adv-toggle").getAttribute("aria-expanded"), "false");
  // a name is required
  await p.type("cust-name", "  "); assert.strictEqual(p.off("cust-start"), true); assert.ok(p.$("cust-why").textContent.includes("name"));
  await p.type("cust-name", "Tone v1");
  // "does not fit": no start
  p.S.estimate = () => ({ seconds: 60, mem_mb: 12000, free_mb: 8000, verdict: { level: "no", text_key: "lora_x", vars: {} }, settings: {} });
  await p.check("cust-mode-fast", true); await p.advance();
  assert.strictEqual(p.$("cust-est-verdict").getAttribute("data-level"), "no"); assert.ok(p.$("cust-est-line").textContent.includes("almost all the free memory"));
  assert.strictEqual(p.off("cust-start"), true); assert.ok(p.$("cust-why").textContent.includes("does not fit"));
  // an estimate that fails
  p.S.estimate = () => { throw new Error("boom"); };
  await p.check("cust-mode-balanced", true); await p.advance();
  assert.ok(p.$("cust-est-err")); assert.strictEqual(p.off("cust-start"), true);
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function busyScenario(src) {
  const p = boot(src, { chatBusy: true });
  await toSettings(p);
  assert.strictEqual(p.off("cust-start"), true);
  assert.ok(p.$("cust-why").textContent.includes("busy with another task"));
  // the server refuses a start (another job): the answer is shown and the person can try again
  const q = boot(src, { server: { startError: JSON.stringify({ error: "Another job is running.", code: "err_lora_busy" }) } });
  await toSettings(q);
  await q.click("cust-start");
  assert.ok(q.$("cust-act-err").textContent.includes("already running"));
  assert.strictEqual(q.$("cust-act-err").getAttribute("role"), "alert");
  assert.ok(q.announced.some((a) => a.includes("already running")));
  assert.strictEqual(q.$("cust-step-4").getAttribute("aria-current"), "step", "it stays on the settings");
  assert.strictEqual(q.off("cust-start"), false);
}

async function trainScenario(src) {
  const p = boot(src);
  await toSettings(p);
  await p.type("cust-name", "Tone v1");
  await p.click("cust-start");
  const sc = p.calls("/lora/train/start");
  assert.strictEqual(sc.length, 1);
  assert.deepStrictEqual(sc[0].body, { model: "m1", data_id: "d1", mode: "balanced", name: "Tone v1" });
  assert.strictEqual(p.$("cust-step-5").getAttribute("aria-current"), "step");
  assert.strictEqual(p.off("cust-step-5"), false);
  // progress: bar, numbers, curve and its text
  const run = (step, o) => Object.assign({ state: "running", step, steps: 200, epoch: 1, epochs: 3, loss_train: 2.5, loss_valid: 2.8, tokens_per_s: 9.5, eta_s: 3600, mem_mb: 2500, curve: [{ step: 0, train: 4 }, { step, train: 2.5, valid: 2.8 }] }, o || {});
  p.S.status = run(20); await p.advance();
  assert.strictEqual(p.$("cust-progress").value, 10);
  const lines = p.$("cust-st-lines").textContent;
  for (const w of ["Step 20 of 200", "9.5 tokens per second", "Time left: about 60 min", "2.4 GB", "validation loss 2.80"]) assert.ok(lines.includes(w), w);
  assert.ok(p.$("cust-curve-svg").getAttribute("aria-hidden") === "true", "the picture is decorative");
  assert.ok(p.$("cust-curve-train") && p.$("cust-curve-valid"));
  assert.strictEqual(p.$("cust-curve-train").getAttribute("points"), "0,0 40,60");
  assert.ok(p.$("cust-curve-text").textContent.includes("from 4.00 to 2.50 at step 20") && p.$("cust-curve-text").textContent.includes("Validation loss is 2.80"));
  assert.ok(p.announced.includes("10 percent done."), "ten percent announced");
  const na = p.announced.length;
  p.S.status = run(25); await p.advance();
  p.S.status = run(28); await p.advance();
  assert.strictEqual(p.announced.length, na, "a plain poll says nothing");
  p.S.status = run(45); await p.advance();
  assert.ok(p.announced.includes("20 percent done."));
  // the overfitting warning
  p.S.status = run(60, { curve: [{ step: 10, train: 3, valid: 3 }, { step: 20, train: 2, valid: 2 }, { step: 30, train: 1, valid: 2.6 }] }); await p.advance();
  assert.ok(p.$("cust-curve-text").textContent.includes("memorise"));
  // pause, resume
  assert.ok(!p.$("cust-resume")); assert.ok(p.$("cust-pause"));
  await p.click("cust-pause");
  assert.strictEqual(p.calls("/lora/train/pause").length, 1);
  assert.ok(p.$("cust-resume") && !p.$("cust-pause")); assert.ok(p.$("cust-st-line").textContent === "Paused.");
  assert.ok(!p.$("cust-st-lines").textContent.includes("Time left"));
  assert.ok(p.announced.includes(t("cust_ann_paused")));
  await p.click("cust-resume");
  assert.strictEqual(p.calls("/lora/train/resume").length, 1); assert.deepStrictEqual(p.calls("/lora/train/resume")[0].body, {});
  assert.ok(p.announced.includes(t("cust_ann_resumed")));
  // stop asks first
  await p.click("cust-stop");
  assert.strictEqual(p.calls("/lora/train/stop").length, 0); assert.ok(p.$("cust-stop-confirm"));
  await p.click("cust-stop-no");
  assert.ok(!p.$("cust-stop-confirm")); assert.strictEqual(p.calls("/lora/train/stop").length, 0);
  await p.click("cust-stop"); await p.click("cust-stop-yes");
  assert.strictEqual(p.calls("/lora/train/stop").length, 1);
  assert.strictEqual(p.$("cust-st-line").textContent, "Stopped.");
  assert.ok(p.announced.includes(t("cust_ann_cancelled")));
  assert.ok(!p.$("cust-pause"));
  // a failure is an alert with the server's words
  p.S.status = { state: "running", step: 5, steps: 200, epoch: 1, epochs: 3 }; await p.click("cust-step-5"); await p.advance();
  p.S.status = { state: "failed", error: "Out of memory while training.", step: 5, steps: 200 }; await p.advance();
  assert.ok(p.$("cust-st-err").textContent.includes("Out of memory") && p.$("cust-st-err").getAttribute("role") === "alert");
  assert.ok(p.announced.some((a) => a.includes("training failed") && a.includes("Out of memory")));
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function hiddenScenario(src) {
  const p = boot(src, { server: { status: { state: "running", step: 5, steps: 200, epoch: 1, epochs: 3 } } });
  await p.open();
  // a training that runs shows its own step at once
  assert.strictEqual(p.$("cust-step-5").getAttribute("aria-current"), "step", "an open screen goes to the running training");
  assert.ok(p.timers.length >= 1, "it polls while it is shown");
  const n0 = p.calls("/lora/train/status").length;
  await p.advance();
  assert.ok(p.calls("/lora/train/status").length > n0, "polling goes on while shown");
  // the tab is hidden: the timer that is already waiting asks nothing and does not schedule another
  p.sec.classes.delete("on");
  const n1 = p.calls("/lora/train/status").length;
  await p.advance();
  assert.strictEqual(p.calls("/lora/train/status").length, n1, "no request while hidden");
  assert.strictEqual(p.timers.length, 0, "and no timer is left");
  // shown again: it starts again
  p.sec.classes.add("on");
  await p.open();
  assert.ok(p.calls("/lora/train/status").length > n1); assert.ok(p.timers.length >= 1);
}

async function checkpointScenario(src) {
  const p = boot(src, { server: { checkpoints: [{ checkpoint_id: "c1", name: "Tone v1", step: 50, steps: 200 }, { checkpoint_id: "c2", name: "Old", step: 10, steps: 100 }] } });
  await p.open();
  assert.strictEqual(p.$("cust-step-1").getAttribute("aria-current"), "step");
  assert.strictEqual(p.off("cust-step-5"), false, "a saved checkpoint opens the training step");
  await p.click("cust-step-5");
  assert.ok(p.$("cust-ckpts").textContent.includes("Tone v1: step 50 of 200") && p.$("cust-ckpts").textContent.includes("Old"));
  assert.ok(!p.$("cust-pause"));
  await p.click("cust-ckpt-c2");
  const rc = p.calls("/lora/train/resume");
  assert.strictEqual(rc.length, 1); assert.deepStrictEqual(rc[0].body, { checkpoint_id: "c2" });
}

async function resultScenario(src) {
  const done = { state: "done", step: 200, steps: 200, epoch: 3, epochs: 3, adapter_id: "a1", curve: [{ step: 200, train: 1, valid: 1.2 }] };
  const p = boot(src, { server: { status: done, adapters: [ADAPTER, Object.assign({}, ADAPTER, { id: "a2", name: "Other" })] } });
  await p.open();
  await p.click("cust-step-5");
  assert.strictEqual(p.$("cust-st-line").textContent, "Finished: the adapter was saved.");
  assert.strictEqual(p.$("cust-progress").value, 100);
  // the side chat: the same prompt for the base model and the adapter
  assert.ok(p.$("cust-cmp-cmp5"));
  await p.click("cust-cmp-go-cmp5");
  assert.strictEqual(p.calls("/lora/compare").length, 0, "no question, no call"); assert.ok(p.announced.includes(t("cust_cmp_empty")));
  await p.type("cust-cmp-prompt-cmp5", "Write a greeting");
  await p.click("cust-cmp-go-cmp5");
  assert.deepStrictEqual(p.calls("/lora/compare")[0].body, { id: "a1", prompt: "Write a greeting" });
  assert.ok(p.$("cust-cmp-base-cmp5").textContent === "Plain answer." && p.$("cust-cmp-adapted-cmp5").textContent === "Styled answer.");
  // the result step
  await p.click("cust-next");
  assert.strictEqual(p.$("cust-step-6").getAttribute("aria-current"), "step");
  const li = p.$("cust-ad-a1").textContent;
  for (const w of ["My style", "Qwen 0.5B", "0123456789ab", "2.0 MB", "rank 8", "3 epochs", "2026-12-18", "Holds epoch 2 of the 3"]) assert.ok(li.includes(w), w);
  assert.ok(!li.includes("0123456789abcdef"), "only the start of the hash");
  // use in chat and stop using
  await p.click("cust-use-a1");
  assert.deepStrictEqual(p.calls("/lora/adapters/use")[0].body, { id: "a1" });
  assert.ok(p.$("cust-ad-a1").textContent.includes("in use in the chat")); assert.ok(p.$("cust-unuse-a1") && !p.$("cust-use-a1")); assert.ok(p.$("cust-use-a2"));
  await p.click("cust-unuse-a1");
  assert.deepStrictEqual(p.calls("/lora/adapters/use")[1].body, { id: null });
  assert.ok(p.$("cust-use-a1"));
  // export: the privacy warning first
  await p.click("cust-exp-gguf-a1");
  assert.ok(p.$("cust-exp-ask").textContent.includes("leak")); assert.strictEqual(p.calls("/lora/adapters/export").length, 0);
  await p.click("cust-exp-no"); assert.ok(!p.$("cust-exp-ask")); assert.strictEqual(p.calls("/lora/adapters/export").length, 0);
  await p.click("cust-exp-peft-a1"); await p.click("cust-exp-yes");
  const ex = p.calls("/lora/adapters/export");
  assert.strictEqual(ex.length, 1); assert.strictEqual(ex[0].full, "/lora/adapters/export?id=a1&format=peft");
  assert.strictEqual(p.anchors.length, 1, "the bytes were handed to a download"); assert.ok(p.announced.includes(t("cust_ann_exported")));
  await p.click("cust-exp-gguf-a1"); await p.click("cust-exp-yes");
  assert.strictEqual(p.calls("/lora/adapters/export")[1].full, "/lora/adapters/export?id=a1&format=gguf");
  // delete asks first
  await p.click("cust-del-a1");
  assert.ok(p.$("cust-del-ask").textContent.includes("Delete My style?")); assert.strictEqual(p.calls("/lora/adapters/delete").length, 0);
  await p.click("cust-del-no"); assert.ok(!p.$("cust-del-ask")); assert.strictEqual(p.calls("/lora/adapters/delete").length, 0);
  await p.click("cust-del-a1"); await p.click("cust-del-yes");
  assert.deepStrictEqual(p.calls("/lora/adapters/delete")[0].body, { id: "a1" });
  assert.ok(!p.$("cust-ad-a1")); assert.ok(p.$("cust-ad-a2"));
  assert.ok(p.announced.includes(t("cust_ann_deleted")));
  await p.click("cust-del-a2"); await p.click("cust-del-yes");
  assert.ok(p.$("cust-res-none"));
  // start again
  await p.click("cust-again");
  assert.strictEqual(p.$("cust-step-1").getAttribute("aria-current"), "step");
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

async function joinScenario(src) {
  const p = boot(src, { server: { adapters: [ADAPTER], matrices: [{ name: "m.imatrix.gguf" }] } });
  p.ctx.licenceOfCatalog = (id) => { const e = p.doc.createElement("div"); e.setAttribute("id", "lic-" + id); return e; };
  const set = async (id, v) => { const e = p.$(id); assert.ok(e, "no element " + id); e.value = v; e.onchange(); await settle(); };
  await p.open();
  await p.click("cust-step-6");
  assert.ok(!p.$("cust-join-card") && !p.$("cust-join-st"));
  await p.click("cust-join-a1");
  const plans = () => p.calls("/lora/join/plan");
  assert.deepStrictEqual(plans()[0].body, { adapters: [{ id: "a1", scale: 1 }], type: "Q8_0" });
  const card = () => p.$("cust-join-card").textContent;
  await set("cust-join-type", "same");
  assert.ok(card().includes("My style") && card().includes("Qwen 0.5B") && card().includes("Qwen-joined-My-style.gguf") && card().includes("Apache 2.0") && card().includes(t("cust_join_lossy")), card());
  assert.ok(p.$("lic-qwen"), "the limits of the licence of the base");
  for (const id of ["cust-join-scale", "cust-join-type", "cust-join-im"]) assert.ok(p.screen.find((n) => n.tag === "label" && n.getAttribute("for") === id), "label of " + id);
  // every choice asks the server again
  await set("cust-join-scale", "0,5"); await set("cust-join-type", "Q8_0"); await set("cust-join-im", "m.imatrix.gguf");
  const want = { adapters: [{ id: "a1", scale: 0.5 }], type: "Q8_0", imatrix: "m.imatrix.gguf" };
  assert.deepStrictEqual(plans()[plans().length - 1].body, want);
  assert.ok(card().includes("-Q8_0.gguf") && !card().includes(t("cust_join_lossy")));
  // a strength that makes no sense is refused here
  const n = plans().length;
  await set("cust-join-scale", "7");
  assert.strictEqual(plans().length, n); assert.strictEqual(p.$("cust-join-err").textContent, t("cust_join_scale_bad")); assert.ok(p.off("cust-join-go"));
  await p.click("cust-join-go");
  assert.strictEqual(p.calls("/lora/join").filter((c) => c.path === "/lora/join").length, 0);
  await set("cust-join-scale", "0.5");
  // no room on the disk: said, and Start does nothing
  p.S.plan = { fits: false, free_bytes: 1e6 }; await set("cust-join-type", "F16");
  assert.ok(p.$("cust-join-space") && p.off("cust-join-go"));
  await p.click("cust-join-go");
  const starts = () => p.calls("/lora/join").filter((c) => c.path === "/lora/join");
  assert.strictEqual(starts().length, 0);
  // the answer of an older choice does not replace the newer one
  p.S.plan = null; let free = null;
  p.S.planGate = (b) => (b.type === "F16" ? new Promise((r) => { free = r; }) : null);
  await set("cust-join-type", "same"); await set("cust-join-type", "F16"); await set("cust-join-type", "Q8_0");
  free(); await settle();
  assert.ok(card().includes("-Q8_0.gguf"), card());
  p.S.planGate = null;
  // a refusal of the server is an alert
  p.S.planError = { error: "This model uses a format.", code: "err_lora_new_code" }; await set("cust-join-type", "same");
  assert.strictEqual(p.$("cust-join-err").getAttribute("role"), "alert"); assert.ok(p.$("cust-join-err").textContent.includes("uses a format"));
  p.S.planError = null; await set("cust-join-type", "Q8_0");
  // the job
  await p.click("cust-join-go");
  assert.deepStrictEqual(starts()[0].body, want);
  assert.ok(!p.$("cust-join-card")); assert.strictEqual(p.$("cust-join-progress").value, 25);
  assert.strictEqual(p.doc.active.id, "cust-join-cancel"); assert.ok(p.announced.includes(t("cust_join_started")));
  // one at a time
  await p.click("cust-join-a1"); assert.ok(p.off("cust-join-go")); await p.click("cust-join-go"); assert.strictEqual(starts().length, 1);
  await p.click("cust-join-close"); assert.ok(!p.$("cust-join-card")); assert.strictEqual(p.doc.active.id, "cust-join-a1");
  p.S.join = { state: "done", output: "Qwen-joined.gguf", kept: 0.42, noise: 0.9, done: 4, total: 4, warnings: ["Only 42% is there."] }; await p.advance();
  const st = p.$("cust-join-st").textContent;
  assert.ok(st.includes("Ready: Qwen-joined.gguf") && st.includes("42% of what") && st.includes("Only 42% is there."), st);
  assert.ok(p.announced.some((a) => a.includes("Ready: Qwen-joined.gguf") && a.includes("Only 42%")));
  assert.strictEqual(p.timers.length, 0, "it stops asking at the end");
  // cancel
  await p.click("cust-join-a1"); await p.click("cust-join-go"); await p.click("cust-join-cancel");
  assert.strictEqual(p.calls("/lora/join/cancel").length, 1); assert.strictEqual(p.$("cust-join-line").textContent, t("cust_join_cancelled"));
  assert.deepStrictEqual([...p.missing], [], "every text exists");
}

function keysScenario() {
  // the texts that are picked by a word at run time exist for every word
  const need = [];
  for (const g of ["format", "tone", "task"]) need.push("cust_goal_" + g, "cust_goal_" + g + "_d", "cust_goal_" + g + "_need");
  for (const m of ["fast", "balanced", "quality"]) need.push("cust_mode_" + m, "cust_mode_" + m + "_d");
  for (const l of ["ok", "slow", "hopeless", "no"]) need.push("cust_level_" + l, "cust_verdict_" + l);
  for (const s of ["idle", "running", "paused", "done", "failed", "cancelled"]) need.push("cust_st_" + s);
  for (const s of ["paused", "done", "cancelled", "started", "resumed"]) need.push("cust_ann_" + s);
  for (const s of ["goal", "model", "data", "settings", "training", "result"]) need.push("cust_step_" + s);
  for (const k of ["rank", "alpha", "lr", "epochs", "early_stop", "ctx", "seed"]) need.push("cust_adv_" + k, "cust_adv_" + k + "_d");
  for (const c of ["few_examples", "duplicates", "truncated", "empty_answers", "too_long", "other"]) need.push("cust_warn_" + c);
  // and every key written in the source
  for (const m of SRC0.matchAll(/["'](cust_[a-z0-9_]+)["']/g)) if (!m[1].endsWith("_")) need.push(m[1]);
  const lost = [...new Set(need)].filter((k) => KEYS[k] == null);
  assert.deepStrictEqual(lost, [], "missing English texts");
  assert.ok(KEYS.cust_tab);
}

function pageWiring() {
  assert.ok(INDEX.includes('<button id="t-lora" class="btn sec sm navicon" type="button" data-i18n-aria="cust_tab"'), "the icon button");
  assert.ok(INDEX.indexOf('id="morepanel"') < INDEX.indexOf('id="t-lora"') && INDEX.indexOf('id="t-lora"') < INDEX.indexOf('id="t-cfg"'), "the icon is in #morepanel, before Settings");
  assert.ok(/<section id="s-lora" aria-labelledby="t-lora">[\s\S]*?<div id="cust-screen"><\/div>[\s\S]*?<\/section>/.test(INDEX), "the screen");
  assert.ok(INDEX.includes('<script src="/lora.js"></script>'));
  assert.strictEqual((INDEX.match(/\["chat", "img", "vid", "aud", "rec", "agent", "cmp", "models", "cfg", "api", "cli", "mac", "lora", "help"\]/g) || []).length, 3, "tab(), the click wiring and the title");
  assert.ok(INDEX.includes("loraRelang"));
  const nav = INDEX.slice(INDEX.indexOf('<nav id="mainnav"'), INDEX.indexOf("</nav>", INDEX.indexOf('<nav id="mainnav"')));
  assert.ok(!nav.includes('id="t-lora"') && !nav.includes("t-cfg") && !nav.includes("t-help"));
  const rs = (f) => fs.readFileSync(path.join(ROOT, "src", f), "utf8");
  assert.ok(rs("webdev.rs").includes('"lora.js"'), "the web-dir list");
  assert.ok(rs("server.rs").includes('"/lora.js"') && rs("server.rs").includes('web!("lora.js")'), "the route");
  const code = SRC0.replace(/\/\/.*$/gm, "");
  assert.ok(!/<section/.test(code), "no <section> built inside the screen");
  assert.ok(!/innerHTML|insertAdjacentHTML/.test(code), "no HTML strings");
  assert.ok(!/<div onclick|<span onclick/.test(code), "clickable things are buttons");
  // the phone layout is only in a media query
  assert.ok(/@media \(max-width:600px\) \{[^`]*cust-row \.btn/.test(SRC0), "a phone layout exists");
}

test("the words, the verdict levels, the curve, why Start is off, what is announced", () => pureScenario(SRC));
test("six steps, the honest notice, the greyed model with its reason", () => stepsScenario(SRC));
test("data: file kinds, the text is sent, preview, warnings, saved chats", () => dataScenario(SRC));
test("settings: the estimate for each mode, the verdict in words, the advanced fields", () => settingsScenario(SRC));
test("a busy computer or a refused start", () => busyScenario(SRC));
test("training: progress, curve, announcements, pause, resume, stop, failure", () => trainScenario(SRC));
test("polling stops when the tab is hidden and a running training opens its step", () => hiddenScenario(SRC));
test("a checkpoint can be resumed after the program was closed", () => checkpointScenario(SRC));
test("result: compare, use, export with a warning, delete with a confirmation", () => resultScenario(SRC));
test("join an adapter and its model into one file: the plan, the job, cancel", () => joinScenario(SRC));
test("every text exists in English", () => keysScenario());
test("the tab, the screen and the routes are wired", () => pageWiring());

test("every planted bug is caught by a scenario", async () => {
  if (PLANT) return; // one mutant at a time is run by the lead through the environment variable; the full sweep is below
  const uncaught = [];
  for (let n = 1; n <= MUTANTS.length; n++) {
    const src = mutated(n);
    let caught = false;
    for (const f of [pureScenario, stepsScenario, dataScenario, settingsScenario, busyScenario, trainScenario, hiddenScenario, checkpointScenario, resultScenario, joinScenario]) {
      try { await f(src); } catch (e) { caught = true; break; }
    }
    if (!caught) uncaught.push(n);
  }
  assert.deepStrictEqual(uncaught, [], "planted bugs not caught");
});

test("the guided example: one press creates the data and the settings, and the question is already asked in the comparison", async () => {
  const p = boot(SRC, { server: { preview: Object.assign({}, PREVIEW, { examples: 40 }), adapters: [ADAPTER] } });
  await p.open();
  assert.strictEqual(p.$("cust-ex-toggle").getAttribute("aria-expanded"), "false");
  await p.click("cust-ex-toggle");
  await p.click("cust-ex-create");
  const sent = p.calls("/lora/data/preview")[0].body;
  assert.strictEqual(sent.kind, "jsonl");
  assert.strictEqual(sent.text.trim().split("\n").length, 40);
  assert.ok(sent.text.includes("Brasília"));
  assert.ok(p.$("cust-models"), "with no model yet it goes to the model step");
  assert.ok(p.announced.some((a) => a.includes("40 questions")));
  await p.check("cust-model-m1", true);
  await p.click("cust-next");
  await p.click("cust-next");
  await p.advance();
  const est = p.calls("/lora/estimate").pop().body;
  assert.deepStrictEqual(est.advanced, { lr: 0.0005, epochs: 5 });
  await p.click("cust-step-6");
  await p.click("cust-cmpbtn-a1");
  assert.strictEqual(p.$("cust-cmp-prompt-cmp6").value, KEYS.lora_ex_q1);
  await p.click("cust-cmp-go-cmp6");
  assert.strictEqual(p.calls("/lora/compare")[0].body.prompt, KEYS.lora_ex_q1);
  // own data afterwards: the settings of the example do not stay behind
  await p.click("cust-step-3");
  await p.pickFile("mine.csv", "prompt,answer\na,b\n");
  await p.click("cust-next");
  await p.advance();
  assert.strictEqual(p.calls("/lora/estimate").pop().body.advanced, undefined);
  assert.deepStrictEqual([...p.missing], []);
});
