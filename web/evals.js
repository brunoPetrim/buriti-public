// My questions (ROADMAP 90): the "My questions" tab of the Compare screen. The person pastes their own questions, each with the answer they expect; one or
// two installed models answer all of them and a table says right, wrong or "you decide". The work and the verdicts are the server's
// (`/api/compare/evals*`, src/compare/evals.rs, loopback owner only); this file is only the page.
// Accessibility: labelled fields, real buttons, a real table with headers, every verdict in words (never only a colour), progress goes through
// announce() only when a model starts or everything ends, and the table is rebuilt only when something in it changed (the focus is kept).
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const count = (side) => {
    const n = { right: 0, wrong: 0, check: 0, none: 0, all: side.rows.length, ms: 0 };
    for (const r of side.rows) { n[r.verdict || "none"]++; n.ms += r.ms || 0; }
    return n;
  };
  const isRunning = (v) => !!v && (v.status === "running" || v.status === "restoring");
  // why Start is off: a text key, "" = it can start
  function whyNot(st) {
    if (st.running) return "cmp_why_busy";
    if (!st.models || !st.models.length) return "ev_why_models";
    if (!st.a) return "ev_why_models";
    if (!st.cases) return "err_ev_none";
    return "";
  }
  // what changed since the last look, for a screen reader: { key, vars } or null
  function sayFor(prev, next) {
    if (!next) return null;
    if (isRunning(next)) {
      if (prev && prev.run === next.run && prev.current === next.current) return null;
      return { key: "ev_say_model", vars: { name: next.sides[next.current].model } };
    }
    return prev && prev.run === next.run && isRunning(prev) ? { key: "ev_say_" + next.status, vars: {} } : null;
  }
  // CSV for a spreadsheet: a cell that a spreadsheet would run as a formula gets a quote in front
  function csv(v, words) {
    const cell = (x) => { let s = String(x == null ? "" : x); if (/^[=+\-@\t\r]/.test(s) && !/^-?\d+([.,]\d+)?$/.test(s)) s = "'" + s; return '"' + s.replace(/"/g, '""') + '"'; };
    const head = [words.question, words.expected].concat(v.sides.flatMap((s) => [s.model, words.verdict, words.time]));
    const rows = v.cases.map((c, k) => [c.question, c.expected].concat(v.sides.flatMap((s) => { const r = s.rows[k]; return [r.text, r.verdict ? words[r.verdict] : "", r.ms == null ? "" : (r.ms / 1000).toFixed(1)]; })));
    return "\uFEFF" + [head].concat(rows).map((r) => r.map(cell).join(",")).join("\r\n") + "\r\n";
  }
  const sig = (v) => JSON.stringify(v);

  if (typeof module !== "undefined" && module.exports) { module.exports = { count, isRunning, whyNot, sayFor, csv }; return; }

  // ============================================================================================ the page
  const E = { models: null, loaded: "", a: "", b: "", text: null, system: null, cases: [], bad: [], run: null, err: "", sig: "", timer: 0, saving: 0 };
  let box = null, out = null, start = null, stop = null, why = null, read = null;
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const session = (e) => !!e && e.name === "SessionError";
  const words = () => ({ question: T("ev_question"), expected: T("ev_expected"), verdict: T("ev_verdict"), time: T("ev_seconds"), right: T("ev_right"), wrong: T("ev_wrong"), check: T("ev_check") });

  function css() {
    if (document.getElementById("ev-css")) return;
    document.head.append(h("style", { id: "ev-css" }, `
      #cmp-screen .ev-wrap { overflow-x:auto; margin-top:10px; }
      #cmp-screen table.ev { border-collapse:collapse; width:100%; }
      #cmp-screen table.ev th, #cmp-screen table.ev td { border:1px solid var(--line); padding:6px 8px; text-align:start; vertical-align:top; overflow-wrap:anywhere; min-width:8rem; }
      #cmp-screen table.ev .ev-text { white-space:pre-wrap; max-height:9rem; overflow:auto; }
      #cmp-screen table.ev .ev-v { font-weight:600; }
      #cmp-screen table.ev td.ev-right { background:#e1f2e6; } #cmp-screen table.ev td.ev-wrong { background:#fde7e5; } #cmp-screen table.ev td.ev-check { background:var(--warn); }
      :root[data-theme="dark"] #cmp-screen table.ev td.ev-right { background:#1d3526; } :root[data-theme="dark"] #cmp-screen table.ev td.ev-wrong { background:#3b201e; }
      #cmp-screen .ev-mark { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
    `));
  }

  async function load() {
    try {
      const j = await (await api("/compare/models")).json();
      E.models = j.models || []; E.loaded = j.loaded || "";
      if (!E.models.includes(E.a)) E.a = E.models.includes(E.loaded) ? E.loaded : E.models[0] || "";
      if (E.b && !E.models.includes(E.b)) E.b = "";
      if (E.text === null) took(await (await api("/compare/evals")).json(), true);
      E.run = (await (await api("/compare/evals/run")).json()).run || null;
      E.err = "";
    } catch (e) { if (!session(e)) E.err = errText(e); }
  }
  function took(j, withText) { E.cases = j.cases || []; E.bad = j.bad || []; if (withText) E.text = j.text || ""; }

  // the list is saved by itself a moment after the last key (the server says how it read each line)
  function typed() {
    clearTimeout(E.saving);
    E.saving = setTimeout(save, 700);
  }
  async function save() {
    clearTimeout(E.saving); E.saving = 0;
    const text = E.text;
    try { const j = await (await api("/compare/evals", { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }) })).json(); if (E.text === text) took(j, false); E.err = ""; } catch (e) { if (!session(e)) E.err = errText(e); }
    paintForm();
  }

  function render() {
    if (!box) return;
    css();
    if (!E.models) { box.replaceChildren(h("div", { class: "cmp-card" }, h("h3", {}, T("cmp_tab_own")), h("p", { class: "hint" }, E.err || T("cmp_loading")))); return; }
    const pick = (id, label, key, none) => {
      const s = h("select", { id }, ...(none ? [h("option", { value: "" }, T("ev_only_one"))] : []), ...E.models.map((m) => h("option", { value: m }, m + (m === E.loaded ? " (" + T("cmp_loaded_tag") + ")" : ""))));
      s.value = E[key];
      s.onchange = () => { E[key] = s.value; paintForm(); };
      return h("div", { class: "cmp-field" }, h("label", { for: id }, label), s);
    };
    const list = h("textarea", { id: "ev-list", rows: "9", placeholder: T("ev_placeholder"), "aria-describedby": "ev-list-hint ev-read" });
    list.value = E.text || ""; list.oninput = () => { E.text = list.value; typed(); };
    const system = h("textarea", { id: "ev-system", rows: "2", maxlength: "2000" });
    if (E.system === null) E.system = T("ev_system_default");
    system.value = E.system; system.oninput = () => { E.system = system.value; };
    start = h("button", { type: "button", class: "btn", id: "ev-start" }, T("ev_start")); start.onclick = go;
    stop = h("button", { type: "button", class: "btn sec", id: "ev-stop" }, T("cmp_cancel")); stop.onclick = cancel;
    why = h("p", { class: "hint", id: "ev-why" });
    read = h("div", { id: "ev-read" });
    out = h("div", { id: "ev-out" });
    box.replaceChildren(h("div", { class: "cmp-card" }, h("h3", {}, T("cmp_tab_own")), h("p", { class: "hint" }, T("ev_intro")),
      h("div", { class: "cmp-field" }, h("label", { for: "ev-list" }, T("ev_list")), list, h("div", { class: "hint", id: "ev-list-hint" }, T("ev_list_hint"))), read,
      h("div", { class: "cmp-pair" }, pick("ev-a", T("cmp_model_a"), "a", false), pick("ev-b", T("cmp_model_b"), "b", true)),
      h("div", { class: "cmp-field" }, h("label", { for: "ev-system" }, T("cmp_system")), system),
      why, h("div", { class: "cmp-row" }, start, stop)), out);
    E.sig = "";
    paintForm(); paintRun();
  }

  const reason = () => whyNot({ running: isRunning(E.run), models: E.models, a: E.a, cases: E.cases.length });
  function paintForm() {
    if (!start) return;
    const w = reason();
    start.setAttribute("aria-disabled", w ? "true" : "false");
    stop.hidden = !isRunning(E.run);
    why.textContent = E.err || (w && w !== "cmp_why_busy" ? T(w) : "");
    for (const id of ["ev-list", "ev-a", "ev-b", "ev-system"]) { const e = document.getElementById(id); if (e) e.disabled = isRunning(E.run); }
    const kids = [h("p", { class: "hint" }, T("ev_read", { n: E.cases.length }))];
    if (E.bad.length) kids.push(h("p", { class: "cmp-err" }, T("ev_bad", { n: E.bad.length })), h("ul", { class: "hint" }, ...E.bad.slice(0, 5).map((l) => h("li", {}, l))));
    read.replaceChildren(...kids);
  }

  function cell(s, i, k) {
    const r = s.rows[k];
    if (r.status === "failed") return h("td", {}, h("p", { class: "cmp-err" }, typeof tm === "function" ? tm(r.error) : r.error));
    if (r.status !== "done") return h("td", {}, h("span", { class: "hint" }, T(r.status === "pending" ? (isRunning(E.run) ? "ev_waiting" : "cmp_st_cancelled") : "cmp_st_cancelled")));
    const text = h("div", { class: "ev-text", tabindex: "0" }); text.textContent = r.text || T("cmp_empty"); // plain text, never HTML
    const mark = (v) => { const b = h("button", { type: "button", class: "btn sec", id: `ev-m-${i}-${k}-${v}`, "aria-pressed": String(r.by_person && r.verdict === v), "aria-label": T("ev_mark_aria", { verdict: T("ev_" + v), n: k + 1, name: s.model }) }, T("ev_" + v)); b.onclick = () => setMark(i, k, v); return b; };
    return h("td", { class: "ev-" + r.verdict }, h("p", { class: "ev-v" }, T("ev_" + r.verdict) + (r.by_person ? " (" + T("ev_by_you") + ")" : "")), text,
      h("p", { class: "hint" }, T("ev_time", { v: ((r.ms || 0) / 1000).toFixed(1) })), h("div", { class: "ev-mark" }, mark("right"), mark("wrong")));
  }

  function paintRun() {
    if (!out) return;
    const v = E.run, now = sig(v);
    if (now === E.sig) return;
    E.sig = now;
    if (!v) { out.replaceChildren(); return; }
    const focus = document.activeElement && out.contains(document.activeElement) ? document.activeElement.id : "";
    const at = out.querySelector(".ev-wrap"), x = at ? at.scrollLeft : 0;
    const sum = v.sides.map((s) => { const n = count(s); return h("li", {}, h("strong", {}, s.model), ": " + T("ev_score", { right: n.right, all: n.all, wrong: n.wrong, check: n.check, s: (n.ms / 1000).toFixed(1) })); });
    const table = h("table", { class: "ev" }, h("caption", { class: "sr" }, T("ev_table")),
      h("thead", {}, h("tr", {}, h("th", { scope: "col" }, T("ev_question")), h("th", { scope: "col" }, T("ev_expected")), ...v.sides.map((s) => h("th", { scope: "col" }, s.model)))),
      h("tbody", {}, ...v.cases.map((c, k) => h("tr", {}, h("th", { scope: "row" }, c.question), h("td", {}, c.expected), ...v.sides.map((s, i) => cell(s, i, k))))));
    const kids = [h("h4", { class: "cmp-h" }, T("cmp_res_h")), h("ul", { class: "cmp-metrics", id: "ev-score" }, ...sum), h("p", { class: "hint" }, T("ev_how")), h("div", { class: "ev-wrap" }, table)];
    if (v.status === "restoring") kids.push(h("p", { class: "cmp-state" }, T("cmp_restoring", { name: v.loaded_before || "" })));
    if (v.restore_error) kids.push(h("p", { class: "cmp-err", role: "alert" }, T("cmp_restore_failed", { name: v.loaded_before || "", why: typeof tm === "function" ? tm(v.restore_error) : v.restore_error })));
    if (!isRunning(v)) { const b = h("button", { type: "button", class: "btn sec", id: "ev-save" }, T("ev_save")); b.onclick = download; kids.push(h("div", { class: "cmp-row" }, b)); }
    out.replaceChildren(...kids);
    out.querySelector(".ev-wrap").scrollLeft = x;
    const f = focus && document.getElementById(focus);
    if (f) f.focus({ preventScroll: true });
  }

  function download() {
    const a = h("a", { href: URL.createObjectURL(new Blob([csv(E.run, words())], { type: "text/csv" })), download: "buriti-my-questions.csv" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }

  function take(run) {
    const say = sayFor(E.run, run);
    E.run = run;
    if (say) announce(T(say.key, say.vars));
    paintForm(); paintRun();
    if (isRunning(run) && !E.timer) E.timer = setTimeout(tick, 1000);
  }
  async function tick() {
    E.timer = 0;
    try { take((await (await api("/compare/evals/run")).json()).run || E.run); } catch (e) { if (!session(e) && isRunning(E.run)) E.timer = setTimeout(tick, 2000); }
  }

  async function go() {
    if (E.saving) await save();
    const w = reason();
    if (w) { announce(T(w)); return; }
    E.err = "";
    try {
      take((await (await post("/compare/evals/run", { models: [E.a, E.b].filter(Boolean), text: E.text, system: E.system })).json()).run);
      if (out.scrollIntoView) out.scrollIntoView({ block: "start" });
    } catch (e) { if (!session(e)) { E.err = errText(e); announce(E.err); paintForm(); } }
  }
  async function cancel() { try { take((await (await post("/compare/evals/cancel", {})).json()).run); } catch (e) { if (!session(e)) announce(errText(e)); } }
  async function setMark(side, row, verdict) {
    try { E.run = (await (await post("/compare/evals/mark", { run: E.run.run, side, row, verdict })).json()).run; paintRun(); announce(T("ev_" + verdict)); } catch (e) { if (!session(e)) announce(errText(e)); }
  }

  window.evalsOpen = async function (panel) {
    box = panel;
    if (!E.models) render();
    await load();
    render();
    if (isRunning(E.run) && !E.timer) E.timer = setTimeout(tick, 1000);
  };
  window.evalsRelang = function () { if (box && E.models) render(); };
})();
