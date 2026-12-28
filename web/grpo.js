// "Learn from rewards" (A56-GRPO, DS-4 of docs/ROADMAP-DEEPSEEK.md): a card in the Customize screen, next to the teaching card. A small model writes
// several answers to each task of a file, a fixed rule gives every answer a score, and the model is nudged toward the answers that scored higher than
// the others of the same group (GRPO). The work is done by the server (src/grpo/, src/native/lora_grpo.rs) in a child process; this file is only the page.
// What the page promises: a tiny model learning a tiny task, slowly on a computer without a graphics card. It never says the model got better in general;
// the table says how the mean reward of the tries moved. Nothing starts by itself, the scoring rules are shown exactly as they are applied, and a run
// that is cancelled or fails leaves nothing behind.
// The pure logic (what each button needs, the start request, the sentence about the result, what to announce) is at the top and is exported for
// tools/grpo.test.js; the DOM part starts after the `module.exports` guard.
// Accessibility: real buttons (aria-disabled with the reason in words next to them), labelled native fields, no <section> inside the screen (the page CSS
// hides it: groups are div role="group"), built with h() and textContent only, status goes through announce() only when a state changes, the progress is a
// real table with a caption and header cells, polling stops when the tab is not shown.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  // the limits and defaults of the server (src/grpo/spec.rs); tools/grpo.test.js compares them with the Rust constants, and the server sends them
  // again in GET /api/grpo/status (those win)
  const FALLBACK = {
    defaults: { group_size: 4, steps: 20, tasks_per_step: 2, max_new: 96, lr: 0.0001, temperature: 0.9, rank: 8, exact_weight: 1.0, format_weight: 0.5, length_penalty: true },
    limits: { group_size: [2, 16], steps: [1, 200], tasks_per_step: [1, 8], max_new: [8, 256], lr: [0.000001, 0.001], temperature: [0.3, 1.5], rank: [1, 64], tasks: 200 },
  };

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));
  // the rules come from the program in English (`reward::describe`): the text of the page and its numbers, or null for a line of another form
  const RULES = [
    [/^\+(\S+) when the text inside /, "grp_rule_exact", ["w"]],
    [/^\+(\S+) when the answer is a non-empty /, "grp_rule_format", ["w"]],
    [/^-(\S+) for each token beyond (\d+), at most -(\S+)$/, "grp_rule_length", ["w", "n", "max"]],
  ];
  function ruleOf(l) {
    for (const [re, key, names] of RULES) {
      const m = String(l).match(re);
      if (m) return { key, o: Object.assign({ answer: "<answer>...</answer>", think: "<think>...</think>" }, Object.fromEntries(names.map((n, i) => [n, m[i + 1]]))) };
    }
    return null;
  }
  const num = (x) => { const n = Number(x); return isFinite(n) ? n : 0; };
  const baseName = (p) => String(p || "").split(/[\\/]/).pop();

  // a number inside [lo, hi]; an empty or invalid field gives `def`; `int` rounds down
  function clampNum(v, lo, hi, def, int) {
    const s = String(v == null ? "" : v).trim().replace(",", ".");
    if (!s) return def;
    let n = Number(s);
    if (!isFinite(n)) return def;
    if (int) n = Math.floor(n);
    return Math.min(hi, Math.max(lo, n));
  }

  function fmtDur(sec) {
    const s = Math.max(0, Math.round(num(sec)));
    if (s < 90) return s + " s";
    const m = Math.round(s / 60);
    if (m < 90) return m + " min";
    const h = Math.floor(m / 60);
    if (s < 48 * 3600) return m - h * 60 === 0 ? h + " h" : h + " h " + (m - h * 60) + " min";
    return Math.round(s / 86400) + " d";
  }
  const fmt3 = (x) => (x == null || !isFinite(Number(x)) ? "-" : Number(x).toFixed(3));

  const isActive = (r) => !!r && (r.status === "loading" || r.status === "running" || r.status === "paused" || r.status === "saving");

  // why the Start button is off ("" = it can start); st = { busy, model, file }
  function whyNotStart(st) {
    if (st.busy) return "grp_why_busy";
    if (!st.model) return "grp_why_model";
    if (!st.file) return "grp_why_file";
    return "";
  }

  // the request of the start button, every number inside the limits of the server (which checks them again)
  function startBody(st, lim) {
    const L = lim || FALLBACK.limits, D = FALLBACK.defaults;
    const body = {
      model: st.model, file: st.file,
      group_size: clampNum(st.group, L.group_size[0], L.group_size[1], D.group_size, true),
      steps: clampNum(st.steps, L.steps[0], L.steps[1], D.steps, true),
      tasks_per_step: clampNum(st.tasksPerStep, L.tasks_per_step[0], L.tasks_per_step[1], D.tasks_per_step, true),
      max_new: clampNum(st.maxNew, L.max_new[0], L.max_new[1], D.max_new, true),
      lr: clampNum(st.lr, L.lr[0], L.lr[1], D.lr, false),
      temperature: clampNum(st.temperature, L.temperature[0], L.temperature[1], D.temperature, false),
      exact_weight: clampNum(st.exactWeight, 0.1, 10, D.exact_weight, false),
      format_weight: clampNum(st.formatWeight, 0, 10, D.format_weight, false),
      length_penalty: st.lengthPenalty !== false,
    };
    return body;
  }

  // the rows of the progress table: the last `max` steps, newest last, numbers as text
  function tableRows(rows, max) {
    const r = Array.isArray(rows) ? rows : [];
    return r.slice(Math.max(0, r.length - (max || 12))).map((x) => ({ step: String(x.step), reward: fmt3(x.mean_reward), kl: fmt3(x.mean_kl) }));
  }

  // the sentence under the table: it counts the tries of the run and never says "better"
  function resultLine(run) {
    if (!run || run.status !== "done" || run.first_mean == null || run.last_mean == null) return null;
    const vars = { first: fmt3(run.first_mean), last: fmt3(run.last_mean), steps: run.steps };
    return { key: num(run.last_mean) > num(run.first_mean) ? "grp_result" : "grp_result_flat", vars };
  }

  // how many steps each of the two numbers averages: a quarter of the run (the rule of `ends_mean` in src/grpo/mod.rs); one step needs no note
  function resultNote(run) {
    const k = Math.floor(num(run && run.steps) / 4);
    return resultLine(run) && k > 1 ? { key: "grp_result_avg", vars: { k } } : null;
  }

  // the key of the state line and its variables
  function stateKey(run) {
    if (!run) return null;
    if (run.status === "paused") return { key: run.paused_for === "memory" ? "grp_st_paused_memory" : "grp_st_paused_user", vars: {} };
    if (run.status === "running" && run.pause_requested) return { key: "grp_pausing", vars: {} };
    if (run.status === "running") return { key: "grp_st_running", vars: { step: run.step, steps: run.steps } };
    return { key: "grp_st_" + run.status, vars: { name: run.adapter_name || "" } };
  }

  const progressPct = (done, total) => (num(total) > 0 ? Math.min(100, Math.max(0, Math.floor((num(done) / num(total)) * 100))) : 0);

  // what to announce when the run moves from `prev` to `next` (null = nothing)
  function announceRun(prev, next) {
    if (!next) return null;
    if (!prev || prev.run !== next.run) return isActive(next) ? { key: "grp_ann_started", vars: {} } : null;
    if (prev.status === next.status) return null;
    if (next.status === "done") return { key: "grp_ann_done", vars: {} };
    if (next.status === "failed") return { key: "grp_ann_failed", vars: {} };
    if (next.status === "cancelled") return { key: "grp_ann_cancelled", vars: {} };
    if (next.status === "paused") return { key: next.paused_for === "memory" ? "grp_st_paused_memory" : "grp_st_paused_user", vars: {} };
    return null;
  }

  // what makes the live part of a run change: a poll that changed nothing never repaints or speaks
  function runSig(r) {
    if (!r) return "";
    return [r.run, r.status, r.paused_for || "", r.pause_requested ? 1 : 0, r.step, (r.rows || []).length, r.no_signal ? 1 : 0, r.error || "", r.adapter_id || ""].join("|");
  }

  const Logic = { ruleOf, FALLBACK, clampNum, fmtDur, fmt3, isActive, whyNotStart, startBody, tableRows, resultLine, resultNote, stateKey, progressPct, announceRun, runSig, baseName, sub };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 1500;
  const S = {
    students: null, loadErr: "",
    model: "", file: "", group: "", steps: "", tasksPerStep: "", maxNew: "", lr: "", temperature: "", exactWeight: "", formatWeight: "", lengthPenalty: true,
    defaults: FALLBACK.defaults, limits: FALLBACK.limits, rewardLines: [], form: "",
    run: null, startedRun: 0, startErr: "", skipped: 0, busyStart: false,
    timer: 0, sigs: {},
  };
  let root = null, boxes = {};

  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const ruleText = (l) => { const r = ruleOf(l); return r ? T(r.key, r.o) : l; };
  const isSession = (e) => !!e && e.name === "SessionError";
  const isOpen = () => { const s = document.getElementById("s-lora"); return !!s && s.classList.contains("on"); };
  const busy = () => isActive(S.run) || S.busyStart;

  function injectCss() {
    if (document.getElementById("grp-css")) return;
    document.head.append(h("style", { id: "grp-css" }, `
      #grpo-screen .grp-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:16px; }
      #grpo-screen .grp-card h4 { margin:0 0 4px; }
      #grpo-screen .grp-block { border-top:1px solid var(--line); margin-top:14px; padding-top:8px; }
      #grpo-screen .grp-block h5 { margin:0 0 4px; font-size:1rem; }
      #grpo-screen .grp-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; }
      #grpo-screen .grp-field select, #grpo-screen .grp-field input[type=text], #grpo-screen .grp-field input[type=number] { width:100%; box-sizing:border-box; }
      #grpo-screen .grp-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
      #grpo-screen .grp-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(11rem,1fr)); gap:0 12px; }
      /* label, input and note sit on lines shared by the whole row, so a label that wraps never pushes one input down */
      #grpo-screen .grp-grid > .grp-field { display:grid; grid-template-rows:subgrid; grid-row:span 3; row-gap:4px; margin-top:12px; min-width:0; }
      #grpo-screen .grp-grid > .grp-field > label { align-self:end; margin:0; }
      #grpo-screen .grp-check { display:flex; gap:8px; align-items:center; margin-top:6px; }
      #grpo-screen .grp-check > label { margin:0; }
      #grpo-screen .grp-state { font-weight:600; margin:10px 0 0; }
      #grpo-screen .grp-err { color:var(--err); overflow-wrap:anywhere; }
      #grpo-screen .grp-warn { background:var(--warn); border:1px solid var(--warn-line); border-radius:8px; padding:8px 12px; margin-top:10px; }
      #grpo-screen .grp-note { margin:6px 0 0; }
      #grpo-screen ul.grp-rules { margin:6px 0 0; padding-left:1.2rem; }
      #grpo-screen .grp-best { white-space:pre-wrap; overflow-wrap:anywhere; max-height:10rem; overflow:auto; margin:4px 0 0; padding:8px; border:1px solid var(--line); border-radius:8px; }
      #grpo-screen progress { width:100%; height:1rem; margin-top:8px; }
      #grpo-screen .grp-tablebox { max-height:16rem; overflow:auto; }
      #grpo-screen table { border-collapse:collapse; margin-top:8px; }
      #grpo-screen th, #grpo-screen td { border:1px solid var(--line); padding:4px 10px; text-align:left; font-variant-numeric:tabular-nums; }
      @media (max-width:600px) { #grpo-screen .grp-row .btn { flex:1 1 auto; } #grpo-screen .grp-card { padding:10px 12px; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- data
  async function fetchJson(path) {
    try { return await (await api(path)).json(); } catch (e) { return null; }
  }
  async function load() {
    try {
      const ls = await (await api("/lora/models")).json();
      S.students = (Array.isArray(ls) ? ls : []).filter((m) => m.ok);
      S.loadErr = "";
      if (!S.students.some((m) => m.id === S.model || m.name === S.model)) S.model = ((S.students[0] || {}).id || (S.students[0] || {}).name || "");
    } catch (e) { if (!isSession(e)) S.loadErr = errText(e); }
    const st = await fetchJson("/grpo/status");
    if (st) {
      if (st.defaults) S.defaults = st.defaults;
      if (st.limits) S.limits = st.limits;
      if (Array.isArray(st.reward_lines)) S.rewardLines = st.reward_lines;
      if (st.form) S.form = String(st.form);
      if (st.run) S.run = st.run;
    }
  }

  // ---------------------------------------------------------------------------------------- small builders
  function btn(id, key, onclick, why, cls) {
    const b = h("button", { type: "button", class: "btn" + (cls ? " " + cls : ""), id }, T(key));
    b.setAttribute("aria-disabled", why ? "true" : "false");
    b.onclick = onclick;
    return b;
  }
  function field(id, labelKey, input, hint) {
    return h("div", { class: "grp-field" }, h("label", { for: id }, T(labelKey)), input, hint ? h("div", { class: "hint", id: id + "-hint" }, hint) : "");
  }
  function numInput(id, prop, placeholder, min, max, step) {
    const i = h("input", { type: "number", id, min: String(min), max: String(max), step: String(step), inputmode: "decimal", placeholder: String(placeholder) });
    i.value = S[prop]; i.oninput = () => { S[prop] = i.value; paintAct(); };
    return i;
  }
  function checkbox(id, labelKey, prop) {
    const c = h("input", { type: "checkbox", id }); c.checked = !!S[prop];
    c.onchange = () => { S[prop] = c.checked; };
    return h("div", { class: "grp-check" }, c, h("label", { for: id }, T(labelKey)));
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
    const D = S.defaults, L = S.limits;
    const top = [h("h4", { id: "grp-h" }, T("grp_title")), h("p", { class: "hint" }, T("grp_intro")), h("p", { class: "grp-warn", id: "grp-slow", role: "note" }, T("grp_slow"))];
    if (S.loadErr) top.push(h("p", { class: "grp-err", role: "alert" }, S.loadErr));
    if (!S.students) { root.replaceChildren(h("div", { class: "grp-card", role: "group", "aria-labelledby": "grp-h" }, ...top, h("p", { class: "hint" }, T("dst_loading")))); return; }
    if (!S.students.length) { root.replaceChildren(h("div", { class: "grp-card", role: "group", "aria-labelledby": "grp-h" }, ...top, h("p", { class: "hint", id: "grp-few", role: "status" }, T("grp_no_model")))); return; }
    boxes = {};
    const mk = (id) => { boxes[id] = h("div", { id: "grp-" + id }); return boxes[id]; };

    const msel = h("select", { id: "grp-model" }, ...S.students.map((m) => h("option", { value: m.id || m.name }, m.name || m.id)));
    msel.value = S.model; msel.onchange = () => { S.model = msel.value; paintAct(); };

    const fileOut = h("p", { class: "hint", id: "grp-file-chosen" }, S.file ? T("grp_file_chosen", { name: baseName(S.file) }) : "");
    const fileBtn = h("button", { type: "button", class: "btn sec", id: "grp-file-choose" }, T("grp_file_choose"));
    fileBtn.onclick = () => browseDocs((p) => { S.file = p; fileOut.textContent = T("grp_file_chosen", { name: baseName(p) }); announce(fileOut.textContent); paintAct(); });

    // the scoring rules, in words, exactly as the server applies them
    const rules = h("ul", { class: "grp-rules", id: "grp-rules" }, ...S.rewardLines.map((l) => h("li", {}, ruleText(l))));
    const weights = h("div", { class: "grp-grid" },
      field("grp-exact", "grp_exact_w", numInput("grp-exact", "exactWeight", D.exact_weight, 0.1, 10, 0.1)),
      field("grp-format", "grp_format_w", numInput("grp-format", "formatWeight", D.format_weight, 0, 10, 0.1)));

    const settings = h("div", { class: "grp-grid" },
      field("grp-group", "grp_group", numInput("grp-group", "group", D.group_size, L.group_size[0], L.group_size[1], 1)),
      field("grp-steps", "grp_steps", numInput("grp-steps", "steps", D.steps, L.steps[0], L.steps[1], 1)),
      field("grp-tps", "grp_tasks_step", numInput("grp-tps", "tasksPerStep", D.tasks_per_step, L.tasks_per_step[0], L.tasks_per_step[1], 1)),
      field("grp-lr", "grp_lr", numInput("grp-lr", "lr", D.lr, L.lr[0], L.lr[1], "any"), T("grp_lr_hint", { min: L.lr[0], max: L.lr[1] })),
      field("grp-maxnew", "grp_max_new", numInput("grp-maxnew", "maxNew", D.max_new, L.max_new[0], L.max_new[1], 1)),
      field("grp-temp", "grp_temp", numInput("grp-temp", "temperature", D.temperature, L.temperature[0], L.temperature[1], 0.05)));

    const block = (id, key, kids) => h("div", { class: "grp-block", role: "group", "aria-labelledby": "grp-b-" + id }, h("h5", { id: "grp-b-" + id }, T(key)), ...kids);
    const card = h("div", { class: "grp-card", role: "group", "aria-labelledby": "grp-h" }, ...top,
      block("model", "grp_b_model", [field("grp-model", "grp_model", msel), h("p", { class: "hint" }, T("grp_file_hint")), S.form ? h("p", { class: "hint", id: "grp-form" }, T("grp_form", { form: S.form })) : "", h("div", { class: "grp-row" }, fileBtn), fileOut]),
      block("reward", "grp_reward_h", [h("p", { class: "hint" }, T("grp_reward_hint")), rules, weights, checkbox("grp-len", "grp_length", "lengthPenalty"), h("p", { class: "hint grp-note", id: "grp-hack" }, T("grp_hack"))]),
      block("set", "grp_set_h", [settings, mk("act"), mk("run")]));
    root.replaceChildren(card);
    S.sigs = {};
    paintAct();
    paintRun();
  }

  // ---------------------------------------------------------------------------------------- the buttons
  function paintAct() {
    const a = boxes.act; if (!a) return;
    const why = whyNotStart({ busy: busy(), model: S.model, file: S.file });
    const r = S.run;
    const sig = "a|" + why + "|" + (isActive(r) ? r.status + (r.pause_requested ? "p" : "") : "") + "|" + (S.busyStart ? 1 : 0) + "|" + S.startErr;
    if (S.sigs.act === sig) return;
    S.sigs.act = sig;
    const row = h("div", { class: "grp-row" }, btn("grp-start", "grp_start", () => start(), why));
    if (isActive(r)) {
      if (r.status === "paused" || r.pause_requested) row.append(btn("grp-resume", "grp_resume", () => control("resume"), "", "sec"));
      else row.append(btn("grp-pause", "grp_pause", () => control("pause"), "", "sec"));
      row.append(btn("grp-cancel", "grp_cancel", () => control("cancel"), "", "sec"));
    }
    const kids = [row];
    if (S.startErr) kids.push(h("p", { class: "grp-err", role: "alert", id: "grp-start-err" }, S.startErr));
    if (why && why !== "grp_why_busy") kids.push(h("p", { class: "hint", id: "grp-start-why" }, T(why)));
    setBlock(a, kids);
  }

  // ---------------------------------------------------------------------------------------- the progress
  function paintRun() {
    const b = boxes.run; if (!b) return;
    const r = S.run && (isActive(S.run) || S.startedRun === S.run.run) ? S.run : null;
    const sig = runSig(r) + "|" + S.skipped;
    if (S.sigs.run === sig) return;
    S.sigs.run = sig;
    const kids = [];
    if (r) {
      const sk = stateKey(r);
      if (sk) kids.push(h("p", { class: "grp-state", id: "grp-state" }, T(sk.key, sk.vars)));
      if (isActive(r)) {
        const pr = h("progress", { max: "100", id: "grp-progress", "aria-label": T("grp_progress_aria") }); pr.value = progressPct(r.step, r.steps);
        kids.push(pr);
        if (r.eta_s != null) kids.push(h("p", { class: "hint grp-note", id: "grp-eta" }, T("grp_eta", { time: fmtDur(r.eta_s) })));
      }
      if (S.skipped) kids.push(h("p", { class: "hint grp-note" }, T("grp_skipped", { n: S.skipped })));
      if (r.error) kids.push(h("p", { class: "grp-err", role: "alert", id: "grp-run-err" }, typeof tm === "function" ? tm(r.error) : r.error));
      const rows = tableRows(r.rows, 12);
      if (rows.length) {
        const tb = h("table", { id: "grp-table" }, h("caption", {}, T("grp_table_caption")),
          h("thead", {}, h("tr", {}, h("th", { scope: "col" }, T("grp_col_step")), h("th", { scope: "col" }, T("grp_col_reward")), h("th", { scope: "col" }, T("grp_col_kl")))),
          h("tbody", {}, ...rows.map((x) => h("tr", {}, h("td", {}, x.step), h("td", {}, x.reward), h("td", {}, x.kl)))));
        kids.push(h("div", { class: "grp-tablebox", tabindex: "0", role: "group", "aria-label": T("grp_table_caption") }, tb));
      }
      if (r.no_signal) kids.push(h("p", { class: "grp-warn", id: "grp-nosignal", role: "note" }, T("grp_no_signal")));
      if (Array.isArray(r.best) && r.best[1]) kids.push(h("p", { class: "hint grp-note" }, T("grp_best", { score: fmt3(r.best[0]) })), h("pre", { class: "grp-best", id: "grp-best", tabindex: "0", dir: "auto" }, r.best[1]));
      const line = resultLine(r);
      if (line) kids.push(h("p", { class: "grp-state", id: "grp-result" }, T(line.key, line.vars)), resultNote(r) ? h("p", { class: "hint grp-note" }, T("grp_result_avg", resultNote(r).vars)) : "", h("p", { class: "hint grp-note", id: "grp-where" }, T("grp_where")));
    }
    b.replaceChildren(...kids);
  }

  // ---------------------------------------------------------------------------------------- actions
  function setRun(run) {
    const prev = S.run;
    S.run = run;
    say(announceRun(prev, run));
    paintAct();
    paintRun();
    poll();
  }

  async function start() {
    const why = whyNotStart({ busy: busy(), model: S.model, file: S.file });
    if (why) { announce(T(why)); return; }
    S.startErr = ""; S.skipped = 0; S.busyStart = true; paintAct();
    try {
      const j = await (await post("/grpo/start", startBody(S, S.limits))).json();
      S.skipped = num(j.skipped_without_answer);
      S.startedRun = j.run.run; S.busyStart = false; setRun(j.run);
    } catch (e) { S.busyStart = false; if (!isSession(e)) { S.startErr = errText(e); announce(S.startErr); } paintAct(); }
  }

  async function control(what) {
    try { const j = await (await post("/grpo/" + what, {})).json(); if (j.run) setRun(j.run); } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  function poll() {
    if (S.timer) return;
    if (!isActive(S.run)) return;
    S.timer = setTimeout(async function tick() {
      S.timer = 0;
      if (!isOpen()) return;
      const j = await fetchJson("/grpo/status");
      if (j && j.run) setRun(j.run);
      if (isActive(S.run) && !S.timer) S.timer = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function activate() {
    if (!root) return;
    if (!S.students) render();
    await load();
    render();
    poll();
  }

  function init() {
    root = document.getElementById("grpo-screen");
    const tabBtn = document.getElementById("t-lora");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: painted again from the state (what was typed stays in S); chained after the Customize screen's and the teaching card's own
  const prevRelang = window.loraRelang;
  window.loraRelang = function () { if (typeof prevRelang === "function") prevRelang(); if (root && S.students) render(); };
  init();
})();
