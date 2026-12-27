// "Teach a small model, step by step" (A55-TEACH, DS-9 of docs/ROADMAP-DEEPSEEK.md): a guided card at the bottom of the Customize screen that ties
// the pieces together. Every step is a button and nothing starts by itself: (1) choose a teacher and a student (the student must be a model the trainer
// covers, and the memory verdict of the training screen decides whether it fits), (2) the teacher answers a task file (a TSV: prompt, a tab, the
// expected answer) and the filter keeps what passes, (3) a look at the FIRST example as the student's own chat template writes it, with the tokens that
// count for the loss, (4) the memory check and the training (the routes of the Customize screen: /api/lora/estimate, /api/lora/train/*), (5) the same
// held-back questions asked before and after the training, as a table. The work is done by the server (src/distill/, src/native/lora_teach.rs) and by
// the routes that already exist; this file is only the page. The licence of both models is shown, the teacher's limit stays in front of the person,
// and no text here says the small model got better in general: the table says how many of THESE questions were right.
// The pure logic (why a button is off, the request bodies, the result sentence, what to announce) is at the top and is exported for tools/teach.test.js;
// the DOM part starts after the `module.exports` guard.
// Accessibility: real buttons (aria-disabled when a step is not ready, with the reason in words next to it), labelled native fields, no <section> inside the
// screen (the page CSS hides it: groups are div role="group"), the page is built with h() and textContent only, status goes through announce() only when
// a state changes, the result is a real table with a caption and header cells, polling stops when the tab is not shown.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  // the defaults of the server (src/distill/filter.rs and mod.rs); tools/teach.test.js compares them with the Rust constants
  const DEFAULTS = { min_chars: 1, max_chars: 8000, max_chars_limit: 60000, max_prompts: 1000, max_prompts_limit: 5000, max_tokens: 256, max_tokens_limit: 2048, seed: 1 };

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));
  const num = (x) => { const n = Number(x); return isFinite(n) ? n : 0; };
  const baseName = (p) => String(p || "").split(/[\\/]/).pop();

  // a whole number inside [lo, hi]; an empty or invalid field gives `def`
  function clampInt(v, lo, hi, def) {
    const s = String(v == null ? "" : v).trim();
    if (!s) return def;
    const n = Math.floor(Number(s.replace(",", ".")));
    if (!isFinite(n)) return def;
    return Math.min(hi, Math.max(lo, n));
  }

  const fmtMb = (mb) => { const n = num(mb); return n >= 1024 ? (n / 1024).toFixed(1) + " GB" : Math.round(n) + " MB"; };
  function fmtDur(sec) {
    const s = Math.max(0, Math.round(num(sec)));
    if (s < 90) return s + " s";
    const m = Math.round(s / 60);
    if (m < 90) return m + " min";
    if (s < 48 * 3600) { const h = Math.floor(m / 60); return m - h * 60 === 0 ? h + " h" : h + " h " + (m - h * 60) + " min"; }
    return Math.round(s / 86400) + " d";
  }

  // the training fits when the memory verdict of the Customize screen says "ok" or "slow"; "hopeless" and "no" do not start
  const canTrain = (level) => level === "ok" || level === "slow";

  // the filter part of the start request (the same rules the server checks again)
  function filterBody(o) {
    return {
      min_chars: clampInt(o.minChars, 0, DEFAULTS.max_chars_limit, DEFAULTS.min_chars),
      max_chars: clampInt(o.maxChars, 1, DEFAULTS.max_chars_limit, DEFAULTS.max_chars),
      require_think: !!o.requireThink, keep_think: !!o.keepThink, check_expected: !!o.checkExpected,
    };
  }

  // the whole start request of the data step: a task file, the filter, a seed (the same seed takes the same sample of a long file)
  function makeBody(o) {
    return {
      model: o.teacher, source: "tasks", file: o.taskFile, out_dir: o.outDir, name: String(o.name || "").trim(),
      max_prompts: clampInt(o.maxPrompts, 1, DEFAULTS.max_prompts_limit, DEFAULTS.max_prompts),
      max_tokens: clampInt(o.maxTokens, 16, DEFAULTS.max_tokens_limit, DEFAULTS.max_tokens),
      temperature: 0.5, licence_ack: !!o.ack, filter: filterBody(o), seed: clampInt(o.seed, 0, 2147483647, DEFAULTS.seed),
    };
  }

  const isActive = (v) => !!v && (v.status === "running" || v.status === "paused" || v.status === "restoring");
  const isLive = (s) => !!s && (s.state === "running" || s.state === "paused");
  const isHeldActive = (v) => !!v && (v.status === "running" || v.status === "restoring");

  // why a step's button is off ("" = it can run); st = the page state described at each function
  // st = { busy, teacher, student, taskFile, outDir, ack, minChars, maxChars }
  function whyNotMake(st) {
    if (st.busy) return "tch_why_busy";
    if (!st.teacher) return "tch_why_teacher";
    if (!st.student) return "tch_why_student";
    if (!st.taskFile) return "tch_why_taskfile";
    if (!st.outDir) return "tch_why_folder";
    if (!st.ack) return "tch_why_ack";
    const f = filterBody(st);
    if (f.min_chars > f.max_chars) return "tch_why_bounds";
    return "";
  }
  // st = { busy, student, dataFile }
  function whyNotRender(st) {
    if (st.busy) return "tch_why_busy";
    if (!st.student) return "tch_why_student";
    if (!st.dataFile) return "tch_why_data";
    return "";
  }
  function whyNotEstimate(st) { return whyNotRender(st); }
  // st = { busy, student, dataFile, estLevel, name }
  function whyNotTrain(st) {
    if (st.busy) return "tch_why_busy";
    if (!st.student) return "tch_why_student";
    if (!st.dataFile) return "tch_why_data";
    if (!st.estLevel) return "tch_why_estimate";
    if (!canTrain(st.estLevel)) return "tch_why_level";
    if (!String(st.name || "").trim()) return "tch_why_name";
    return "";
  }
  // st = { busy, student, heldFile, adapterId }
  function whyNotCompare(st) {
    if (st.busy) return "tch_why_busy";
    if (!st.student) return "tch_why_student";
    if (!st.heldFile) return "tch_why_held";
    if (!st.adapterId) return "tch_why_adapter";
    return "";
  }

  // the answers that each rule of the filter left out, as the lines under the progress: [{ key, vars }]
  function dropLines(v) {
    const d = (v && v.drops) || {};
    const out = [];
    if (num(d.no_think) > 0) out.push({ key: "tch_drop_no_think", vars: { n: d.no_think } });
    if (num(d.wrong_answer) > 0) out.push({ key: "tch_drop_wrong", vars: { n: d.wrong_answer } });
    if (num(d.too_short) > 0) out.push({ key: "tch_drop_short", vars: { n: d.too_short } });
    if (num(d.too_long) > 0) out.push({ key: "tch_drop_long", vars: { n: d.too_long } });
    return out;
  }

  // what became of the think block in the student's rendering: the key of the note ("" = nothing to say)
  function thinkKey(state) {
    return { trained: "tch_think_trained", shown_not_trained: "tch_think_shown", hidden: "tch_think_hidden" }[state] || "";
  }

  // the sentence under the held-back table: it counts answers on THESE questions and never says "better"
  function resultLine(run) {
    if (!run || run.status !== "done" || !run.table) return null;
    const t = run.table;
    if (!run.has_after) return { key: "tch_result_before", vars: { n: t.prompts, before: t.correct_before } };
    return { key: "tch_result", vars: { n: t.prompts, before: t.correct_before, after: t.correct_after } };
  }

  // the memory verdict in words, from the answer of /api/lora/estimate (`t` = the text function of the page)
  function verdictView(est, t) {
    if (!est) return null;
    const v = est.verdict || {};
    const level = ["ok", "slow", "hopeless", "no"].includes(v.level) ? v.level : "no";
    const vars = Object.assign({ time: fmtDur(est.seconds), mem: fmtMb(est.mem_mb), free: fmtMb(est.free_mb) }, v.vars || {});
    const key = v.text_key && t(v.text_key) !== v.text_key ? v.text_key : "cust_verdict_" + level;
    return { level, word: t("cust_level_" + level), text: sub(t(key), vars), fits: canTrain(level) };
  }

  const progressPct = (done, total) => (num(total) > 0 ? Math.min(100, Math.max(0, Math.floor((num(done) / num(total)) * 100))) : 0);

  // what to announce when the data job moves from `prev` to `next` (null = nothing)
  function announceRun(prev, next) {
    if (!next) return null;
    if (!prev || prev.run !== next.run) return next.status === "running" ? { key: "dst_ann_started", vars: {} } : null;
    if (prev.status === next.status) return null;
    if (next.status === "done") return { key: "dst_ann_done", vars: { n: next.written } };
    if (next.status === "failed") return { key: "dst_ann_failed", vars: {} };
    if (next.status === "cancelled") return { key: "dst_ann_cancelled", vars: {} };
    return null;
  }
  function announceTrain(prev, next) {
    if (!next || !prev || prev.state === next.state) return null;
    if (next.state === "done") return { key: "tch_ann_trained", vars: {} };
    if (next.state === "failed") return { key: "tch_ann_train_failed", vars: {} };
    if (next.state === "cancelled") return { key: "tch_ann_train_cancelled", vars: {} };
    return null;
  }
  function announceHeld(prev, next) {
    if (!next) return null;
    if (!prev || prev.run !== next.run) return null;
    if (prev.status === next.status) return null;
    if (next.status === "done") return { key: "tch_ann_held_done", vars: {} };
    if (next.status === "failed") return { key: "tch_ann_held_failed", vars: {} };
    if (next.status === "cancelled") return { key: "tch_ann_held_cancelled", vars: {} };
    return null;
  }

  // what makes the live part of a job change: a poll that changed nothing never repaints or speaks
  function runSig(v) {
    if (!v) return "";
    const d = v.drops || {};
    return [v.run, v.status, v.handled, v.written, v.skipped_empty, v.cut, d.too_short, d.too_long, d.no_think, d.wrong_answer, v.error || "", v.restore].join("|");
  }
  function heldSig(v) {
    if (!v) return "";
    const t = v.table || {};
    return [v.run, v.status, v.phase, v.handled, v.steps_total, t.correct_before, t.correct_after, v.error || "", v.restore_error || ""].join("|");
  }

  const Logic = { DEFAULTS, clampInt, filterBody, makeBody, canTrain, isActive, isLive, isHeldActive, whyNotMake, whyNotRender, whyNotEstimate, whyNotTrain, whyNotCompare, dropLines, thinkKey, resultLine, verdictView, progressPct, announceRun, announceTrain, announceHeld, runSig, heldSig, fmtMb, fmtDur, baseName };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 1500;
  const S = {
    models: null, students: null, loadErr: "",
    teacher: "", student: "", taskFile: "", outDir: "", name: "", ack: false, maxPrompts: "", maxTokens: "", seed: "", minChars: "", maxChars: "",
    requireThink: true, keepThink: true, checkExpected: true,
    run: null, startedRun: 0, dataFile: "", makeErr: "",
    render: null, renderErr: "", rendering: false,
    dataId: "", est: null, estErr: "", estimating: false, trainName: "", train: null, trainStarted: false, adapterId: "", trainErr: "",
    heldFile: "", heldPrev: null, heldErr: "", held: null, heldStarted: false,
    timer: 0, sigs: {},
  };
  let root = null, boxes = {};

  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const isSession = (e) => !!e && e.name === "SessionError";
  const isOpen = () => { const s = document.getElementById("s-lora"); return !!s && s.classList.contains("on"); };
  const modelOf = (name) => (S.models || []).find((m) => m.name === name) || null;
  const busy = () => isActive(S.run) || isLive(S.train) || isHeldActive(S.held) || S.estimating || S.rendering;

  function injectCss() {
    if (document.getElementById("tch-css")) return;
    document.head.append(h("style", { id: "tch-css" }, `
      #teach-screen .tch-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:16px; }
      #teach-screen .tch-card h4 { margin:0 0 4px; }
      #teach-screen .tch-step { border-top:1px solid var(--line); margin-top:14px; padding-top:8px; }
      #teach-screen .tch-step h5 { margin:0 0 4px; font-size:1rem; }
      #teach-screen .tch-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; }
      #teach-screen .tch-field select, #teach-screen .tch-field input[type=text], #teach-screen .tch-field input[type=number] { width:100%; box-sizing:border-box; }
      #teach-screen .tch-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
      #teach-screen .tch-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(11rem,1fr)); gap:0 12px; }
      /* label, input and note sit on lines shared by the whole row, so a label that wraps never pushes one input down */
      #teach-screen .tch-grid > .tch-field { display:grid; grid-template-rows:subgrid; grid-row:span 3; row-gap:4px; margin-top:12px; min-width:0; }
      #teach-screen .tch-grid > .tch-field > label { align-self:end; margin:0; }
      #teach-screen .tch-check { display:flex; gap:8px; align-items:center; margin-top:6px; }
      #teach-screen .tch-check > label { margin:0; }
      #teach-screen .tch-state { font-weight:600; margin:10px 0 0; }
      #teach-screen .tch-err { color:var(--err); overflow-wrap:anywhere; }
      #teach-screen .tch-warn { background:var(--warn); border:1px solid var(--warn-line); border-radius:8px; padding:8px 12px; margin-top:10px; }
      #teach-screen .tch-note { margin:6px 0 0; }
      #teach-screen progress { width:100%; height:1rem; margin-top:8px; }
      #teach-screen pre { white-space:pre-wrap; overflow-wrap:anywhere; max-height:16rem; overflow:auto; border:1px solid var(--line); border-radius:8px; padding:8px; margin:6px 0 0; }
      #teach-screen table { border-collapse:collapse; margin-top:8px; }
      #teach-screen th, #teach-screen td { border:1px solid var(--line); padding:4px 10px; text-align:left; }
      @media (max-width:600px) { #teach-screen .tch-row .btn { flex:1 1 auto; } #teach-screen .tch-card { padding:10px 12px; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- data
  async function fetchJson(path) {
    try { return await (await api(path)).json(); } catch (e) { return null; }
  }
  async function load() {
    try {
      const j = await (await api("/compare/distill/models")).json();
      S.models = j.models || [];
      const ls = await (await api("/lora/models")).json();
      S.students = (Array.isArray(ls) ? ls : []).filter((m) => m.ok);
      S.loadErr = "";
      if (!modelOf(S.teacher)) S.teacher = (S.models.find((m) => m.name === j.loaded) || S.models[0] || {}).name || "";
      if (!S.students.some((m) => m.name === S.student)) S.student = (S.students[0] || {}).name || "";
    } catch (e) { if (!isSession(e)) S.loadErr = errText(e); }
  }

  // ---------------------------------------------------------------------------------------- small builders
  function btn(id, key, onclick, why, cls) {
    const b = h("button", { type: "button", class: "btn" + (cls ? " " + cls : ""), id }, T(key));
    b.setAttribute("aria-disabled", why ? "true" : "false");
    b.onclick = onclick;
    return b;
  }
  function field(id, labelKey, input, hintKey) {
    return h("div", { class: "tch-field" }, h("label", { for: id }, T(labelKey)), input, hintKey ? h("div", { class: "hint", id: id + "-hint" }, T(hintKey)) : "");
  }
  function numInput(id, prop, placeholder, min, max) {
    const i = h("input", { type: "number", id, min: String(min), max: String(max), step: "1", inputmode: "numeric", placeholder: String(placeholder) });
    i.value = S[prop]; i.oninput = () => { S[prop] = i.value; paintMake(); };
    return i;
  }
  function checkbox(id, labelKey, prop) {
    const c = h("input", { type: "checkbox", id }); c.checked = !!S[prop];
    c.onchange = () => { S[prop] = c.checked; paintMake(); };
    return h("div", { class: "tch-check" }, c, h("label", { for: id }, T(labelKey)));
  }
  const say = (x) => { if (x) announce(T(x.key, x.vars)); };
  // repaints a block of buttons without losing the keyboard focus: the button that had it gets it back (same id)
  function setBlock(box, kids) {
    const ae = document.activeElement;
    const id = ae && box.contains(ae) ? ae.id : "";
    box.replaceChildren(...kids);
    if (id) { const n = document.getElementById(id); if (n) n.focus(); }
  }

  // ---------------------------------------------------------------------------------------- the card
  function render() {
    if (!root) return;
    injectCss();
    const top = [h("h4", { id: "tch-h" }, T("tch_title")), h("p", { class: "hint" }, T("tch_intro")), h("p", { class: "hint" }, T("dst_quality")), h("p", { class: "hint", id: "tch-scope" }, T("tch_scope"))];
    if (S.loadErr) top.push(h("p", { class: "tch-err", role: "alert" }, S.loadErr));
    if (!S.models || !S.students) { root.replaceChildren(h("div", { class: "tch-card", role: "group", "aria-labelledby": "tch-h" }, ...top, h("p", { class: "hint" }, T("dst_loading")))); return; }
    if (!S.models.length || !S.students.length) {
      root.replaceChildren(h("div", { class: "tch-card", role: "group", "aria-labelledby": "tch-h" }, ...top, h("p", { class: "hint", id: "tch-few", role: "status" }, T(!S.models.length ? "dst_few" : "tch_student_none"))));
      return;
    }
    boxes = {};
    const mk = (id) => { boxes[id] = h("div", { id: "tch-" + id }); return boxes[id]; };
    const STEP_KEYS = ["tch_s1", "tch_s2", "tch_s3", "tch_s4", "tch_s5"];
    const step = (n, kids) => h("div", { class: "tch-step", role: "group", "aria-labelledby": "tch-s" + n }, h("h5", { id: "tch-s" + n }, T(STEP_KEYS[n - 1])), ...kids);

    // 1. the two models
    const tsel = h("select", { id: "tch-teacher", "aria-describedby": "tch-lic" }, ...S.models.map((m) => h("option", { value: m.name }, m.title || m.name)));
    tsel.value = S.teacher; tsel.onchange = () => { S.teacher = tsel.value; S.ack = false; paintLicence(); paintMake(); };
    const ssel = h("select", { id: "tch-student" }, ...S.students.map((m) => h("option", { value: m.name }, m.name)));
    ssel.value = S.student; ssel.onchange = () => { S.student = ssel.value; S.render = null; S.est = null; S.dataId = ""; S.adapterId = ""; paintAll(); };

    // 2. the data
    const fileOut = h("p", { class: "hint", id: "tch-task-chosen" }, S.taskFile ? T("dst_file_chosen", { name: baseName(S.taskFile) }) : "");
    const fileBtn = h("button", { type: "button", class: "btn sec", id: "tch-task-choose" }, T("tch_task_choose"));
    fileBtn.onclick = () => browseDocs((p) => { S.taskFile = p; fileOut.textContent = T("dst_file_chosen", { name: baseName(p) }); announce(fileOut.textContent); paintMake(); });
    const dirOut = h("p", { class: "hint", id: "tch-folder-chosen" }, S.outDir ? T("dst_folder_chosen", { path: S.outDir }) : "");
    const dirBtn = h("button", { type: "button", class: "btn sec", id: "tch-folder-choose" }, T("dst_folder_choose"));
    dirBtn.onclick = () => pickDir((p) => { S.outDir = p; dirOut.textContent = T("dst_folder_chosen", { path: p }); announce(dirOut.textContent); paintMake(); });
    const nameI = h("input", { type: "text", id: "tch-name", maxlength: "60", autocomplete: "off" }); nameI.value = S.name; nameI.oninput = () => { S.name = nameI.value; };
    const filt = h("fieldset", { class: "tch-fs" }, h("legend", {}, T("tch_filter_h")),
      checkbox("tch-think", "tch_require_think", "requireThink"), checkbox("tch-keep", "tch_keep_think", "keepThink"), checkbox("tch-expected", "tch_check_expected", "checkExpected"),
      h("div", { class: "tch-grid" },
        field("tch-min", "tch_min_chars", numInput("tch-min", "minChars", DEFAULTS.min_chars, 0, DEFAULTS.max_chars_limit)),
        field("tch-max", "tch_max_chars", numInput("tch-max", "maxChars", DEFAULTS.max_chars, 1, DEFAULTS.max_chars_limit))));
    const opts = h("div", { class: "tch-grid" },
      field("tch-mp", "dst_max_prompts", numInput("tch-mp", "maxPrompts", DEFAULTS.max_prompts, 1, DEFAULTS.max_prompts_limit)),
      field("tch-mt", "dst_max_tokens", numInput("tch-mt", "maxTokens", DEFAULTS.max_tokens, 16, DEFAULTS.max_tokens_limit)),
      field("tch-seed", "tch_seed", numInput("tch-seed", "seed", DEFAULTS.seed, 0, 2147483647), "tch_seed_hint"));

    // 4. the name of the adapter (built once: typing in it never rebuilds the field)
    const trainNameI = h("input", { type: "text", id: "tch-train-name", maxlength: "80", autocomplete: "off" });
    trainNameI.value = S.trainName; trainNameI.oninput = () => { S.trainName = trainNameI.value; paintTrain(); };

    // 5. the held-back questions
    const heldOut = h("p", { class: "hint", id: "tch-held-chosen" }, S.heldFile ? T("dst_file_chosen", { name: baseName(S.heldFile) }) : "");
    const heldBtn = h("button", { type: "button", class: "btn sec", id: "tch-held-choose" }, T("tch_held_choose"));
    heldBtn.onclick = () => browseDocs((p) => { S.heldFile = p; S.heldPrev = null; S.heldErr = ""; heldOut.textContent = T("dst_file_chosen", { name: baseName(p) }); announce(heldOut.textContent); previewHeld(); paintAll(); });

    const card = h("div", { class: "tch-card", role: "group", "aria-labelledby": "tch-h" }, ...top,
      step(1, [field("tch-teacher", "tch_teacher", tsel), field("tch-student", "tch_student", ssel), mk("lic")]),
      step(2, [h("p", { class: "hint" }, T("tch_task_hint")), h("div", { class: "tch-row" }, fileBtn), fileOut, h("div", { class: "tch-row" }, dirBtn), dirOut,
        field("tch-name", "dst_name", nameI), opts, filt, mk("makeact"), mk("make")]),
      step(3, [h("p", { class: "hint" }, T("tch_render_hint")), mk("renderact"), mk("render")]),
      step(4, [h("p", { class: "hint" }, T("tch_train_hint")), field("tch-train-name", "tch_train_name", trainNameI), mk("trainact"), mk("train")]),
      step(5, [h("p", { class: "hint" }, T("tch_held_hint")), h("div", { class: "tch-row" }, heldBtn), heldOut, mk("heldprev"), mk("heldact"), mk("held")]));
    root.replaceChildren(card);
    S.sigs = {};
    paintAll();
  }

  function paintAll() { paintLicence(); paintMake(); paintRender(); paintTrain(); paintHeld(); }

  // ---------------------------------------------------------------------------------------- step 1: licences
  function paintLicence() {
    const b = boxes.lic; if (!b) return;
    const kids = [];
    const line = (hKey, m) => {
      const g = h("div", { role: "group" }, h("p", { class: "hint tch-note" }, h("strong", {}, T(hKey) + ": "), m && m.license ? T("dst_lic_is", { license: m.license }) : T("dst_lic_unknown")));
      if (m && m.license && typeof licenceBox === "function") { const x = licenceBox(m.license, m.id || "", null); if (x) g.append(x); }
      return g;
    };
    kids.push(h("p", { class: "tch-warn", id: "tch-lic" }, h("strong", {}, T("dst_lic_h") + ": "), T("dst_lic_warn")));
    kids.push(line("tch_lic_teacher", modelOf(S.teacher)), line("tch_lic_student", modelOf(S.student)));
    const cb = h("input", { type: "checkbox", id: "tch-ack" }); cb.checked = S.ack;
    cb.onchange = () => { S.ack = cb.checked; paintMake(); };
    kids.push(h("div", { class: "tch-check" }, cb, h("label", { for: "tch-ack" }, T("dst_ack"))));
    b.replaceChildren(...kids);
  }

  // ---------------------------------------------------------------------------------------- step 2: the data
  const makeState = () => ({ busy: busy(), teacher: S.teacher, student: S.student, taskFile: S.taskFile, outDir: S.outDir, ack: S.ack, minChars: S.minChars, maxChars: S.maxChars });

  function paintMake() {
    const a = boxes.makeact, b = boxes.make; if (!a || !b) return;
    const why = whyNotMake(makeState());
    const sig = "a|" + why + "|" + (isActive(S.run) ? 1 : 0);
    if (S.sigs.makeact !== sig) {
      S.sigs.makeact = sig;
      const kids = [h("div", { class: "tch-row" }, btn("tch-make", "tch_make", () => makeData(), why))];
      if (isActive(S.run) && S.run.status !== "restoring") kids[0].append(btn("tch-make-cancel", "dst_cancel", () => controlRun("cancel"), "", "sec"));
      if (why && why !== "tch_why_busy") kids.push(h("p", { class: "hint", id: "tch-make-why" }, T(why)));
      setBlock(a, kids);
    }
    const v = S.run && (isActive(S.run) || S.startedRun === S.run.run) ? S.run : null;
    const rsig = runSig(v) + "|" + S.makeErr + "|" + S.dataFile;
    if (S.sigs.make === rsig) return;
    S.sigs.make = rsig;
    const kids = [];
    if (S.makeErr) kids.push(h("p", { class: "tch-err", role: "alert", id: "tch-make-err" }, S.makeErr));
    if (v) {
      const pr = h("progress", { max: "100", id: "tch-progress", "aria-label": T("dst_progress_aria") }); pr.value = progressPct(v.handled, v.total);
      kids.push(h("p", { class: "tch-state", id: "tch-state" }, T("dst_st_" + (v.status === "paused" && v.paused_for === "memory" ? "paused_memory" : v.status))), pr,
        h("p", { class: "hint tch-note", id: "tch-count" }, T("dst_progress", { done: v.handled, total: v.total, written: v.written })));
      for (const d of dropLines(v)) kids.push(h("p", { class: "hint tch-note", "data-drop": d.key }, T(d.key, d.vars)));
      if (v.skipped_empty) kids.push(h("p", { class: "hint tch-note" }, T("dst_skipped", { n: v.skipped_empty })));
      if (v.cut) kids.push(h("p", { class: "hint tch-note" }, T("dst_cut", { n: v.cut })));
      if (v.error) kids.push(h("p", { class: "tch-err", role: "alert" }, typeof tm === "function" ? tm(v.error) : v.error));
    }
    if (S.dataFile) { const p = h("p", { class: "tch-state", id: "tch-data-file" }); p.textContent = T("tch_data_file", { path: S.dataFile }); kids.push(p); }
    b.replaceChildren(...kids);
  }

  async function makeData() {
    const why = whyNotMake(makeState());
    if (why) { announce(T(why)); return; }
    S.makeErr = ""; S.dataFile = ""; S.render = null; S.est = null; S.dataId = ""; S.adapterId = ""; S.train = null; S.trainStarted = false; S.held = null; S.sigs = {};
    try {
      const j = await (await post("/compare/distill/start", makeBody({ teacher: S.teacher, taskFile: S.taskFile, outDir: S.outDir, name: S.name, maxPrompts: S.maxPrompts, maxTokens: S.maxTokens, ack: S.ack, requireThink: S.requireThink, keepThink: S.keepThink, checkExpected: S.checkExpected, minChars: S.minChars, maxChars: S.maxChars, seed: S.seed }))).json();
      S.startedRun = j.run.run; setRun(j.run);
    } catch (e) { if (!isSession(e)) { S.makeErr = errText(e); announce(S.makeErr); } }
    paintAll();
  }

  async function controlRun(what) {
    try { const j = await (await post("/compare/distill/" + what, {})).json(); if (j.run) setRun(j.run); } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  function setRun(run) {
    const prev = S.run;
    S.run = run;
    say(announceRun(prev, run));
    if (run && !isActive(run) && S.startedRun === run.run && num(run.written) > 0 && run.file) S.dataFile = run.file;
    paintAll();
    poll();
  }

  // ---------------------------------------------------------------------------------------- step 3: the student's rendering
  async function doRender() {
    const why = whyNotRender({ busy: busy(), student: S.student, dataFile: S.dataFile });
    if (why) { announce(T(why)); return; }
    S.rendering = true; S.renderErr = ""; S.render = null; paintRender();
    try {
      S.render = await (await post("/compare/distill/render", { student: S.student, file: S.dataFile })).json();
      announce(T("tch_render_done"));
    } catch (e) { if (!isSession(e)) { S.renderErr = errText(e); announce(S.renderErr); } }
    S.rendering = false; paintAll();
  }

  function paintRender() {
    const a = boxes.renderact, b = boxes.render; if (!a || !b) return;
    const why = whyNotRender({ busy: busy(), student: S.student, dataFile: S.dataFile });
    const asig = "r|" + why + "|" + (S.rendering ? 1 : 0);
    if (S.sigs.renderact !== asig) {
      S.sigs.renderact = asig;
      const kids = [h("div", { class: "tch-row" }, btn("tch-render", "tch_render", () => doRender(), why, "sec"))];
      if (why && why !== "tch_why_busy") kids.push(h("p", { class: "hint", id: "tch-render-why" }, T(why)));
      setBlock(a, kids);
    }
    const r = S.render;
    const sig = (r ? r.ids.length + "|" + r.counted.length + "|" + r.think : "") + "|" + S.renderErr + "|" + (S.rendering ? 1 : 0);
    if (S.sigs.render === sig) return;
    S.sigs.render = sig;
    const kids = [];
    if (S.rendering) kids.push(h("p", { class: "hint", role: "status" }, T("tch_rendering")));
    if (S.renderErr) kids.push(h("p", { class: "tch-err", role: "alert", id: "tch-render-err" }, S.renderErr));
    if (r) {
      kids.push(h("p", { class: "tch-state", id: "tch-render-counts" }, T("tch_render_counts", { counted: r.counted.length, total: r.ids.length, turns: r.turns, arch: r.arch })));
      const k = thinkKey(r.think);
      if (k) kids.push(h("p", { class: "hint tch-note", id: "tch-think-note" }, T(k)));
      if (r.cut_to) kids.push(h("p", { class: "tch-warn", id: "tch-render-cut" }, T("tch_render_cut", { n: r.cut_to })));
      const pre1 = h("pre", { id: "tch-render-text", tabindex: "0", "aria-label": T("tch_render_text_h") }); pre1.textContent = r.text;
      const pre2 = h("pre", { id: "tch-render-counted", tabindex: "0", "aria-label": T("tch_render_counted_h") }); pre2.textContent = r.counted_text;
      kids.push(h("p", { class: "hint tch-note" }, T("tch_render_text_h")), pre1, h("p", { class: "hint tch-note" }, T("tch_render_counted_h")), pre2);
    }
    b.replaceChildren(...kids);
  }

  // ---------------------------------------------------------------------------------------- step 4: memory and training
  async function doEstimate() {
    const why = whyNotEstimate({ busy: busy(), student: S.student, dataFile: S.dataFile });
    if (why) { announce(T(why)); return; }
    S.estimating = true; S.estErr = ""; S.est = null; paintAll();
    try {
      const d = await (await post("/compare/distill/dataset", { file: S.dataFile })).json();
      S.dataId = d.data_id;
      S.est = await (await post("/lora/estimate", { model: S.student, data_id: S.dataId, mode: "balanced" })).json();
      const v = verdictView(S.est, t);
      announce(v.word + ". " + v.text);
    } catch (e) { if (!isSession(e)) { S.estErr = errText(e); announce(S.estErr); } }
    S.estimating = false; paintAll();
  }

  async function doTrain() {
    const st = { busy: busy(), student: S.student, dataFile: S.dataFile, estLevel: S.est ? (verdictView(S.est, t) || {}).level : "", name: S.trainName };
    const why = whyNotTrain(st);
    if (why) { announce(T(why)); return; }
    S.trainErr = "";
    try {
      await post("/lora/train/start", { model: S.student, data_id: S.dataId, mode: "balanced", name: S.trainName.trim() });
      S.trainStarted = true; S.adapterId = "";
      announce(T("tch_ann_train_started"));
      const s = await fetchJson("/lora/train/status"); if (s) setTrain(s);
    } catch (e) { if (!isSession(e)) { S.trainErr = errText(e); announce(S.trainErr); } }
    paintAll(); poll();
  }

  async function stopTrain() {
    try { await post("/lora/train/stop", {}); } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  function setTrain(s) {
    const prev = S.train;
    S.train = s;
    if (S.trainStarted) {
      say(announceTrain(prev, s));
      if (s.state === "done" && s.adapter_id) S.adapterId = s.adapter_id;
    }
    paintAll();
  }

  function paintTrain() {
    const a = boxes.trainact, b = boxes.train; if (!a || !b) return;
    const lv = S.est ? (verdictView(S.est, t) || {}).level : "";
    const why = whyNotTrain({ busy: busy(), student: S.student, dataFile: S.dataFile, estLevel: lv, name: S.trainName });
    const ewhy = whyNotEstimate({ busy: busy(), student: S.student, dataFile: S.dataFile });
    const asig = "t|" + why + "|" + ewhy + "|" + (isLive(S.train) && S.trainStarted ? 1 : 0);
    if (S.sigs.trainact !== asig) {
      S.sigs.trainact = asig;
      const kids = [h("div", { class: "tch-row" }, btn("tch-estimate", "tch_estimate", () => doEstimate(), ewhy, "sec"), btn("tch-train", "tch_train", () => doTrain(), why))];
      if (isLive(S.train) && S.trainStarted) kids[0].append(btn("tch-train-stop", "tch_train_stop", () => stopTrain(), "", "sec"));
      const w = why || ewhy;
      if (w && w !== "tch_why_busy") kids.push(h("p", { class: "hint", id: "tch-train-why" }, T(w)));
      setBlock(a, kids);
    }
    const ev = verdictView(S.est, t);
    const tr = S.trainStarted ? S.train : null;
    const sig = (ev ? ev.level + ev.text : "") + "|" + S.estErr + "|" + S.trainErr + "|" + (tr ? [tr.state, tr.step, tr.steps].join(",") : "") + "|" + S.adapterId + "|" + (S.estimating ? 1 : 0);
    if (S.sigs.train === sig) return;
    S.sigs.train = sig;
    const kids = [];
    if (S.estimating) kids.push(h("p", { class: "hint", role: "status" }, T("tch_estimating")));
    if (S.estErr) kids.push(h("p", { class: "tch-err", role: "alert", id: "tch-est-err" }, S.estErr));
    if (ev) kids.push(h("p", { class: "tch-state", id: "tch-verdict", "data-level": ev.level }, ev.word + ". " + ev.text));
    if (S.trainErr) kids.push(h("p", { class: "tch-err", role: "alert", id: "tch-train-err" }, S.trainErr));
    if (tr) {
      const key = tr.state === "running" || tr.state === "paused" ? "tch_train_running" : "tch_train_" + (["done", "failed", "cancelled"].includes(tr.state) ? tr.state : "idle");
      kids.push(h("p", { class: "tch-state", id: "tch-train-state" }, T(key, { step: tr.step || 0, steps: tr.steps || 0 })));
      if (isLive(tr)) { const pr = h("progress", { max: "100", id: "tch-train-progress", "aria-label": T("tch_train_progress_aria") }); pr.value = progressPct(tr.step, tr.steps); kids.push(pr); }
    }
    b.replaceChildren(...kids);
  }

  // ---------------------------------------------------------------------------------------- step 5: held-back questions
  async function previewHeld() {
    try { S.heldPrev = await (await post("/compare/distill/heldout/preview", { file: S.heldFile })).json(); S.heldErr = ""; }
    catch (e) { if (!isSession(e)) { S.heldPrev = null; S.heldErr = errText(e); announce(S.heldErr); } }
    paintAll();
  }

  const heldState = () => ({ busy: busy(), student: S.student, heldFile: S.heldFile, adapterId: S.adapterId });

  async function doHeld() {
    const why = whyNotCompare(heldState());
    if (why) { announce(T(why)); return; }
    S.heldErr = ""; S.held = null; S.heldStarted = true;
    try {
      const j = await (await post("/compare/distill/heldout/start", { model: S.student, file: S.heldFile, adapter_id: S.adapterId })).json();
      announce(T("tch_ann_held_started")); setHeld(j.run);
    } catch (e) { if (!isSession(e)) { S.heldErr = errText(e); announce(S.heldErr); } }
    paintAll();
  }

  async function cancelHeld() {
    try { const j = await (await post("/compare/distill/heldout/cancel", {})).json(); if (j.run) setHeld(j.run); } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  function setHeld(run) {
    const prev = S.held;
    S.held = run;
    say(announceHeld(prev, run));
    paintAll(); poll();
  }

  function paintHeld() {
    const p = boxes.heldprev, a = boxes.heldact, b = boxes.held; if (!p || !a || !b) return;
    const hp = S.heldPrev;
    const psig = (hp ? [hp.prompts, hp.no_expected, hp.capped].join(",") : "") + "|" + S.heldErr;
    if (S.sigs.heldprev !== psig) {
      S.sigs.heldprev = psig;
      const kids = [];
      if (S.heldErr) kids.push(h("p", { class: "tch-err", role: "alert", id: "tch-held-err" }, S.heldErr));
      if (hp) {
        kids.push(h("p", { class: "tch-state", id: "tch-held-found" }, T("tch_held_found", { n: hp.prompts })));
        if (hp.no_expected) kids.push(h("p", { class: "hint tch-note" }, T("tch_held_skipped", { n: hp.no_expected })));
        if (hp.capped) kids.push(h("p", { class: "hint tch-note" }, T("tch_held_capped", { n: hp.max })));
      }
      p.replaceChildren(...kids);
    }
    const why = whyNotCompare(heldState());
    const asig = "h|" + why + "|" + (isHeldActive(S.held) ? 1 : 0);
    if (S.sigs.heldact !== asig) {
      S.sigs.heldact = asig;
      const kids = [h("div", { class: "tch-row" }, btn("tch-held", "tch_held", () => doHeld(), why))];
      if (isHeldActive(S.held) && S.held.status === "running") kids[0].append(btn("tch-held-cancel", "dst_cancel", () => cancelHeld(), "", "sec"));
      if (why && why !== "tch_why_busy") kids.push(h("p", { class: "hint", id: "tch-held-why" }, T(why)));
      setBlock(a, kids);
    }
    const v = S.heldStarted ? S.held : null;
    const sig = heldSig(v);
    if (S.sigs.held === sig) return;
    S.sigs.held = sig;
    const kids = [];
    if (v) {
      const stateKey = v.status === "running" ? (v.phase === "after" ? "tch_held_phase_after" : "tch_held_phase_before") : "tch_held_st_" + v.status;
      kids.push(h("p", { class: "tch-state", id: "tch-held-state" }, T(stateKey)));
      if (isHeldActive(v)) { const pr = h("progress", { max: "100", id: "tch-held-progress", "aria-label": T("tch_held_progress_aria") }); pr.value = progressPct(v.handled, v.steps_total); kids.push(pr, h("p", { class: "hint tch-note" }, T("tch_held_progress", { done: v.handled, total: v.steps_total }))); }
      if (v.error) kids.push(h("p", { class: "tch-err", role: "alert" }, typeof tm === "function" ? tm(v.error) : v.error));
      if (v.restore_error) kids.push(h("p", { class: "tch-err", role: "alert" }, T("dst_restore_failed", { why: typeof tm === "function" ? tm(v.restore_error) : v.restore_error })));
      const line = resultLine(v);
      if (line) {
        const tb = h("table", { id: "tch-held-table" }, h("caption", {}, T("tch_table_caption")),
          h("thead", {}, h("tr", {}, h("th", { scope: "col" }, T("tch_col_questions")), h("th", { scope: "col" }, T("tch_col_before")), v.has_after ? h("th", { scope: "col" }, T("tch_col_after")) : "")),
          h("tbody", {}, h("tr", {}, h("td", {}, String(v.table.prompts)), h("td", {}, String(v.table.correct_before)), v.has_after ? h("td", {}, String(v.table.correct_after)) : "")));
        kids.push(tb, h("p", { class: "tch-state", id: "tch-result" }, T(line.key, line.vars)), h("p", { class: "hint tch-note", id: "tch-noise" }, T("tch_noise")));
        const m = modelOf(S.teacher);
        const keep = h("p", { class: "tch-warn", id: "tch-keep-note" });
        keep.textContent = T("tch_keep_note", { teacher: (m && m.title) || S.teacher, license: (m && m.license) || T("tch_lic_unknown_short") });
        kids.push(keep);
      }
    }
    b.replaceChildren(...kids);
  }

  // ---------------------------------------------------------------------------------------- polling and start
  function poll() {
    if (S.timer) return;
    if (!(isActive(S.run) || (S.trainStarted && isLive(S.train)) || isHeldActive(S.held))) return;
    S.timer = setTimeout(async function tick() {
      S.timer = 0;
      if (!isOpen()) return;
      if (isActive(S.run)) { const r = await fetchJson("/compare/distill/job"); if (r && r.run) setRun(r.run); }
      if (S.trainStarted && isLive(S.train)) { const s = await fetchJson("/lora/train/status"); if (s) setTrain(s); }
      if (isHeldActive(S.held)) { const r = await fetchJson("/compare/distill/heldout/job"); if (r && r.run) setHeld(r.run); }
      if ((isActive(S.run) || (S.trainStarted && isLive(S.train)) || isHeldActive(S.held)) && !S.timer) S.timer = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function activate() {
    if (!root) return;
    if (!S.models) render();
    await load();
    // a data job that is still going (the page was reloaded) is followed, but its file is not adopted: only a job started here feeds the next steps
    const r = await fetchJson("/compare/distill/job"); if (r && r.run) S.run = r.run;
    render();
    poll();
  }

  function init() {
    root = document.getElementById("teach-screen");
    const tabBtn = document.getElementById("t-lora");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: painted again from the state (what was typed stays in S); chained after the Customize screen's and the data card's own
  const prevRelang = window.loraRelang;
  window.loraRelang = function () { if (typeof prevRelang === "function") prevRelang(); if (root && S.models) render(); };
  init();
})();
