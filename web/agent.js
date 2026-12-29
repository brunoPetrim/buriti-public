// The Agent screen (A64, ROADMAP 87): the person writes a task and ticks what the loaded model may use; the model works in steps (src/agent/), and every step is
// shown. Routes (this computer only): GET /api/agent, GET+POST /api/agent/run, POST /api/agent/run/stop, POST /api/agent/run/answer, GET /api/agent/log.
// Every tick is OFF when the page opens and none is stored. What the model and the tools wrote is shown only through textContent, with control and direction
// characters made visible. The pure logic is at the top and is exported for tools/agent-screen.test.js; the DOM part starts after the `module.exports` guard.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const GOAL_CHARS = 4000; // the same as MAX_GOAL_CHARS of src/agent/mod.rs

  const emptyPicks = () => ({ search: false, index: "", sheet: false, sheet_file: "", program: false, read: false, write: false, folder: "", external: [] });

  // why the run cannot start ("" = it can): a key of the page
  function whyNot(goal, p, busy) {
    if (busy) return "err_agent_busy";
    const g = String(goal || "").trim();
    if (!g) return "agent_why_goal";
    if (Array.from(g).length > GOAL_CHARS) return "agent_why_long";
    if (!p.search && !p.sheet && !p.program && !p.read && !p.write && !p.external.length) return "err_agent_no_tool";
    if (p.search && !p.index) return "err_agent_need_index";
    if (p.sheet && !p.sheet_file) return "err_agent_need_sheet";
    if ((p.read || p.write) && !p.folder) return "err_agent_need_folder";
    return "";
  }

  // a number of a field inside its range; an empty or broken one is the default
  function numberIn(v, r) {
    const n = Math.round(Number(String(v == null ? "" : v).trim() || NaN));
    return Number.isFinite(n) ? Math.min(r.max, Math.max(r.min, n)) : r.default;
  }

  // Text that came from a model or a tool: characters that hide or turn text around are written out, so a question cannot show one thing and mean another.
  function visible(s) {
    let out = "";
    for (const ch of String(s == null ? "" : s).replace(/\r\n/g, "\n")) {
      const c = ch.codePointAt(0);
      const hidden = (c < 32 && c !== 9 && c !== 10) || (c >= 127 && c < 160) || c === 0xad || c === 0x61c || (c >= 0x200b && c <= 0x200f) || (c >= 0x2028 && c <= 0x202e) || (c >= 0x2060 && c <= 0x206f) || c === 0xfeff || (c >= 0xe0000 && c <= 0xe007f);
      out += hidden ? "[U+" + c.toString(16).toUpperCase().padStart(4, "0") + "]" : ch;
    }
    return out;
  }

  // the arguments of a call as [name, text] rows; nothing is left out
  function argRows(args) {
    if (args == null) return [];
    if (typeof args !== "object" || Array.isArray(args)) return [["", visible(JSON.stringify(args))]];
    return Object.keys(args).map((k) => [visible(k), visible(typeof args[k] === "string" ? args[k] : JSON.stringify(args[k], null, 1))]);
  }

  const alive = (run) => !!run && (run.status === "running" || run.status === "asking");

  // the key of the word for a state or an outcome
  const statusKey = (run) => "agent_st_" + (run && ["running", "asking", "done", "stopped", "limit", "failed"].includes(run.status) ? run.status : "failed");
  const outcomeKey = (o) => (["running", "ok", "failed", "refused", "no_answer", "not_run"].includes(o) ? "agent_out_" + o : "agent_out_failed");
  const reviewKey = (o) => "agent_rev_" + (["ok", "problem"].includes(o) ? o : "unclear");

  // The names of the built-in tools; a tool of an external server keeps its own name.
  const TOOL_KEYS = { search_documents: "agent_t_search", ask_spreadsheet: "agent_t_sheet", run_program: "agent_t_program", list_files: "agent_t_list", read_file: "agent_t_read", write_file: "agent_t_write" };
  function toolName(e, t) {
    if (e.source) return visible(e.tool) + " (" + visible(e.source) + ")";
    return TOOL_KEYS[e.tool] ? t(TOOL_KEYS[e.tool]) : visible(e.tool);
  }

  // what a screen reader is told when the run changes from `a` to `b` ("" = nothing): { key, vars }
  function news(a, b) {
    if (!b) return null;
    const pa = a && a.pending, pb = b.pending;
    if (pb && (!pa || pa.call !== pb.call)) return { key: "agent_ask_title", tool: pb };
    if ((!a || a.status !== b.status) && !alive(b)) return { key: statusKey(b) };
    if (b.steps && (!a || a.steps !== b.steps)) return { key: "agent_step", n: b.steps };
    return null;
  }

  // what the program itself says about the answer (nothing was looked up, it was cut, no file was written): shown above it, not only in the steps
  const warnings = (run) => ((run && run.entries) || []).filter((e) => e.kind === "answer").flatMap((e) => [e.note, e.note2, ...(e.more || [])]).filter(Boolean);

  // the part of the state whose change needs the list to be painted again (the clock and the time left do not)
  const signature = (run) => (run ? JSON.stringify([run.status, run.entries, run.pending && run.pending.call, run.answer, run.error]) : "");

  // the body of POST /agent/run
  function bodyOf(goal, p, nums, lim, review) {
    return {
      goal: String(goal || "").trim(),
      tools: { ...p, index: p.search ? p.index : "", sheet_file: p.sheet ? p.sheet_file : "", folder: p.read || p.write ? p.folder : "", external: p.external.slice() },
      steps: numberIn(nums.steps, lim.steps), minutes: numberIn(nums.minutes, lim.minutes), tokens: numberIn(nums.tokens, lim.tokens), tool_chars: numberIn(nums.tool_chars, lim.tool_chars),
      review: !!review,
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { GOAL_CHARS, emptyPicks, whyNot, numberIn, visible, argRows, alive, statusKey, outcomeKey, reviewKey, toolName, TOOL_KEYS, news, warnings, signature, bodyOf };
    return;
  }

  // ============================================================================================ DOM
  const T = (k, v) => fmt(t(k), v || {});
  const isSession = (e) => e && e.name === "SessionError";
  const errText = (e) => tm(e && e.message ? e.message : e);
  const FALLBACK = { steps: { default: 8, min: 2, max: 30 }, minutes: { default: 15, min: 1, max: 120 }, tokens: { default: 8000, min: 500, max: 60000 }, tool_chars: { default: 4000, min: 500, max: 20000 } };
  const S = { goal: "", picks: emptyPicks(), nums: {}, review: false, lim: FALLBACK, external: [], indexes: [], run: null, err: "", starting: false, sent: 0, sig: null };
  let root = null, built = false, timer = 0, el = {};

  const button = (id, cls, label, go) => { const b = h("button", { type: "button", id, class: cls }, label); b.onclick = go; return b; };

  function tick(id, on, label, hint, set) {
    const c = h("input", { type: "checkbox", id });
    if (hint) c.setAttribute("aria-describedby", id + "-hint");
    c.checked = on;
    c.onchange = () => { set(c.checked); paintSources(); paintActions(); };
    return h("div", { class: "agent-tick" }, c, h("div", {}, h("label", { for: id }, label), hint ? h("div", { class: "hint", id: id + "-hint" }, hint) : null));
  }

  function css() {
    if (document.getElementById("agent-css")) return;
    const s = h("style", { id: "agent-css" });
    s.textContent = "#agent-screen textarea{width:100%;box-sizing:border-box}.agent-tick{display:flex;gap:8px;align-items:flex-start;margin:8px 0}.agent-tick label{margin:0}.agent-tick input{margin-top:4px;flex:none}" +
      ".agent-pick{margin:4px 0 10px;padding-inline-start:26px}.agent-row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-top:10px}.agent-nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(11rem,1fr));gap:0 12px}.agent-nums>div{display:grid;grid-template-rows:subgrid;grid-row:span 2;row-gap:4px;margin-top:12px;min-width:0}.agent-nums>div>label{align-self:end;margin:0}" +
      ".agent-nums input{width:100%;box-sizing:border-box}.agent-pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:4px 0;max-height:22em;overflow:auto;font-family:ui-monospace,Consolas,monospace;font-size:.9em}" +
      "#agent-log{list-style:none;margin:0;padding:0}#agent-log h4,#agent-ask h3{margin:0 0 4px}.agent-name{font-weight:600}#agent-screen fieldset{border:1px solid var(--line);border-radius:10px;margin:14px 0 0;padding:8px 14px}";
    document.head.append(s);
  }

  function render() {
    if (!root) return;
    css(); built = true; S.sig = null; el = {};
    const p = S.picks;
    const goal = h("textarea", { id: "agent-goal", rows: "4", maxlength: String(GOAL_CHARS * 2), "aria-describedby": "agent-goal-hint" });
    goal.value = S.goal; goal.oninput = () => { S.goal = goal.value; paintActions(); };
    el.src = { search: h("div", { class: "agent-pick" }), sheet: h("div", { class: "agent-pick" }), folder: h("div", { class: "agent-pick" }) };
    const ext = S.external.length
      ? S.external.map((x, i) => tick("agent-x" + i, p.external.includes(x.id), visible(x.name) + " (" + visible(x.server) + ")", t(x.asks ? "agent_ext_asks" : "agent_ext_always") + " " + visible(String(x.description || "").slice(0, 200)),
        (on) => { p.external = p.external.filter((y) => y !== x.id); if (on) p.external.push(x.id); }))
      : [h("p", { class: "hint" }, t("agent_ext_none"))];
    const tools = h("fieldset", {}, h("legend", {}, t("agent_tools")), h("p", { class: "hint" }, t("agent_tools_hint")),
      tick("agent-search", p.search, t("agent_t_search"), t("agent_h_search"), (on) => { p.search = on; }), el.src.search,
      tick("agent-sheet", p.sheet, t("agent_t_sheet"), t("agent_h_sheet"), (on) => { p.sheet = on; }), el.src.sheet,
      tick("agent-program", p.program, t("agent_t_program"), t("agent_h_program"), (on) => { p.program = on; }),
      tick("agent-read", p.read, t("agent_t_read"), t("agent_h_read"), (on) => { p.read = on; }),
      tick("agent-write", p.write, t("agent_t_write"), t("agent_h_write"), (on) => { p.write = on; }), el.src.folder,
      h("h4", {}, t("agent_ext")), ...ext);
    const num = (k) => {
      const r = S.lim[k], i = h("input", { type: "number", id: "agent-" + k, min: String(r.min), max: String(r.max), inputmode: "numeric", placeholder: String(r.default) });
      i.value = S.nums[k] == null ? "" : S.nums[k]; i.oninput = () => { S.nums[k] = i.value; };
      return h("div", {}, h("label", { for: "agent-" + k }, T("agent_n_" + k, { max: r.max })), i);
    };
    const limits = h("details", {}, h("summary", {}, t("agent_limits")), h("div", { class: "agent-nums" }, num("steps"), num("minutes"), num("tokens"), num("tool_chars")),
      tick("agent-review", S.review, t("agent_review"), t("agent_review_hint"), (on) => { S.review = on; }));
    limits.open = !!S.limOpen; limits.ontoggle = () => { S.limOpen = limits.open; };
    el.why = h("p", { class: "hint", id: "agent-why" });
    el.start = button("agent-start", "btn", t("agent_start"), start);
    el.start.setAttribute("aria-describedby", "agent-why");
    el.stop = button("agent-stop", "btn sec", t("agent_stop"), stop);
    el.err = h("p", { id: "agent-err", role: "alert" });
    el.state = h("p", { id: "agent-state" });
    el.ask = h("div", { id: "agent-ask" });
    el.answer = h("div", { id: "agent-answer" });
    el.steps = h("ol", { id: "agent-log", "aria-label": t("agent_log") });
    el.save = button("agent-save", "btn sec", t("agent_save"), saveLog);
    root.replaceChildren(
      h("h3", {}, t("agent_tab")), h("p", {}, t("agent_intro")), h("p", { class: "card warn", id: "agent-warn" }, t("agent_warn")),
      h("label", { for: "agent-goal" }, t("agent_goal")), goal, h("div", { class: "hint", id: "agent-goal-hint" }, t("agent_goal_hint")),
      tools, limits, el.why, h("div", { class: "agent-row" }, el.start, el.stop), el.err, el.state, el.ask, el.answer, el.steps, h("div", { class: "agent-row" }, el.save));
    paintSources(); paintActions(); paintRun();
  }

  // the choices that belong to the ticks
  function paintSources() {
    if (!built) return;
    const p = S.picks;
    const picked = (box, id, label, value, choose) => {
      const out = h("span", { class: "hint", id: id + "-now" }, value ? visible(value) : t("agent_none"));
      const b = button(id, "btn sec sm", label, choose); b.setAttribute("aria-describedby", id + "-now");
      box.replaceChildren(h("div", { class: "agent-row" }, b, out));
    };
    el.src.search.hidden = !p.search; el.src.sheet.hidden = !p.sheet; el.src.folder.hidden = !p.read && !p.write;
    if (p.search && !document.getElementById("agent-index")) {
      if (!S.indexes.length) el.src.search.replaceChildren(h("p", { class: "hint" }, t("agent_no_index")));
      else {
        const s = h("select", { id: "agent-index" }, h("option", { value: "" }, t("agent_none")), ...S.indexes.map((x) => h("option", { value: x.id }, visible(x.path || x.id))));
        s.value = p.index; s.onchange = () => { p.index = s.value; paintActions(); };
        el.src.search.replaceChildren(h("label", { for: "agent-index" }, t("agent_index")), " ", s);
      }
    }
    const again = (id, v) => { paintSources(); paintActions(); announce(v); const b = document.getElementById(id); if (b) b.focus(); };
    if (p.sheet) picked(el.src.sheet, "agent-sheet-pick", t("agent_sheet_pick"), p.sheet_file, () => browseDocs((v) => { p.sheet_file = v; again("agent-sheet-pick", v); }));
    if (p.read || p.write) picked(el.src.folder, "agent-folder-pick", t("agent_folder_pick"), p.folder, () => pickDir((v) => { p.folder = v; again("agent-folder-pick", v); }));
  }

  function paintActions() {
    if (!built) return;
    const on = alive(S.run), why = whyNot(S.goal, S.picks, on || S.starting);
    el.start.setAttribute("aria-disabled", why ? "true" : "false");
    el.stop.hidden = !on;
    el.why.textContent = why && !on && !S.starting ? T(why, { max: GOAL_CHARS }) : "";
    el.save.hidden = !S.run || on;
    el.err.textContent = S.err;
  }

  const pre = (text) => { const p = h("div", { class: "agent-pre", tabindex: "0" }); p.textContent = text; return p; };
  const argList = (args) => argRows(args).map(([k, v]) => h("div", {}, k ? h("span", { class: "agent-name" }, k + ":") : null, pre(v)));

  const notes = (e) => [e.note, e.note2, ...(e.more || [])].filter(Boolean).map((n) => h("p", {}, tm(n)));

  function entryRow(e) {
    const secs = e.ms ? " · " + T("agent_secs", { s: (e.ms / 1000).toFixed(1) }) : "";
    const note = e.note || e.note2 ? h("div", {}, ...notes(e)) : null;
    const head = (x) => h("h4", {}, (e.step ? T("agent_step", { n: e.step }) + ": " : "") + x);
    if (e.kind === "note") return h("li", { class: "hint" }, tm(e.note));
    if (e.kind === "call") return h("li", { class: "card" }, head(toolName(e, t)), h("p", { class: "hint" }, t(outcomeKey(e.outcome)) + secs), e.said ? h("p", {}, visible(e.said)) : null, ...argList(e.args),
      e.result ? h("details", {}, h("summary", {}, T("agent_result", { n: e.result_chars })), pre(visible(e.result))) : null, note);
    if (e.kind === "bad") return h("li", { class: "card" }, head(t("agent_bad")), h("p", { class: "hint" }, visible(e.result) + secs), pre(visible(e.said)));
    if (e.kind === "review") return h("li", { class: "card" }, head(t("agent_review")), h("p", {}, t(reviewKey(e.outcome)) + secs), e.result ? pre(visible(e.result)) : null, note);
    return h("li", { class: "hint" }, head(t("agent_answered")), note, secs ? h("span", {}, secs.slice(3)) : null);
  }

  function paintAsk() {
    const q = S.run && S.run.pending;
    if (!q) { if (el.ask.childNodes.length) el.ask.replaceChildren(); el.ask.dataset.call = ""; return; }
    if (el.ask.dataset.call !== String(q.call)) {
      el.ask.dataset.call = String(q.call);
      const title = h("h3", { id: "agent-ask-h", tabindex: "-1" }, T("agent_ask_title", { tool: toolName(q, t) }));
      const say = (allow) => async () => {
        if (S.sent === q.call) return;
        S.sent = q.call;
        try { await post("/agent/run/answer", { call: q.call, allow }); announce(t(allow ? "agent_allowed" : "agent_refused")); }
        catch (e) { S.sent = 0; if (!isSession(e)) { S.err = errText(e); paintActions(); } }
        refresh();
      };
      el.ask.replaceChildren(h("div", { class: "card warn", role: "group", "aria-labelledby": "agent-ask-h" }, title, h("p", {}, t(q.source ? "agent_ask_ext" : "agent_ask_own")), ...argList(q.args),
        h("div", { class: "agent-row" }, button("agent-allow", "btn", t("agent_allow"), say(true)), button("agent-refuse", "btn sec", t("agent_refuse"), say(false)), h("span", { class: "hint", id: "agent-left" }))));
      title.focus();
    }
    const left = document.getElementById("agent-left");
    if (left) left.textContent = T("agent_left", { s: q.left_secs });
  }

  function paintRun() {
    if (!built) return;
    const r = S.run;
    el.state.textContent = r ? t(statusKey(r)) + (r.error ? " " + tm(r.error) : "") + " · " + T("agent_totals", { step: r.steps, max: r.max_steps, tokens: r.tokens, s: r.secs }) : "";
    paintAsk();
    const sig = signature(r);
    if (sig === S.sig) return;
    S.sig = sig;
    el.answer.replaceChildren();
    if (r && r.answer != null) el.answer.append(h("div", { class: "card", role: "group", "aria-labelledby": "agent-answer-h" }, h("h3", { id: "agent-answer-h" }, t("agent_answer")), ...warnings(r).map((n) => h("p", {}, h("strong", {}, tm(n)))), pre(visible(r.answer)), h("p", { class: "hint" }, t("agent_check"))));
    // only new or changed rows are built again: an open result and the focus stay where they are
    const list = r ? r.entries : [];
    list.forEach((e, i) => {
      const s = JSON.stringify(e), old = el.steps.children[i];
      if (old && old.dataset.sig === s) return;
      const li = entryRow(e); li.dataset.sig = s;
      if (old) old.replaceWith(li); else el.steps.append(li);
    });
    while (el.steps.children.length > list.length) el.steps.lastChild.remove();
  }

  function setRun(run) {
    const n = news(S.run, run);
    S.run = run;
    paintRun(); paintActions();
    if (n) announce(T(n.key, { n: n.n, tool: n.tool ? toolName(n.tool, t) : "" }) + (n.key === "agent_st_done" && run.answer ? " " + warnings(run).map(tm).concat("").join(" ") + visible(run.answer).slice(0, 400) : ""));
    clearTimeout(timer);
    if (alive(run)) timer = setTimeout(refresh, 700);
  }

  async function refresh() {
    try { setRun((await (await api("/agent/run")).json()).run); }
    catch (e) { clearTimeout(timer); if (!isSession(e)) timer = setTimeout(refresh, 3000); }
  }

  async function start() {
    const why = whyNot(S.goal, S.picks, alive(S.run) || S.starting);
    if (why) { announce(T(why, { max: GOAL_CHARS })); return; }
    S.starting = true; S.err = ""; S.sent = 0; paintActions();
    try {
      const j = await (await post("/agent/run", bodyOf(S.goal, S.picks, S.nums, S.lim, S.review))).json();
      S.starting = false; S.run = null; setRun(j.run); el.stop.focus();
    } catch (e) { S.starting = false; if (!isSession(e)) S.err = errText(e); paintActions(); }
  }

  async function stop() {
    try { await post("/agent/run/stop", {}); announce(t("agent_stopping")); } catch (e) { if (!isSession(e)) { S.err = errText(e); paintActions(); } }
    refresh();
  }

  async function saveLog() {
    try {
      const url = URL.createObjectURL(new Blob([await (await api("/agent/log")).text()], { type: "text/plain;charset=utf-8" }));
      const a = h("a", { href: url, download: "buriti-agent-log.txt" });
      document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
      announce(t("agent_saved"));
    } catch (e) { if (!isSession(e)) { S.err = errText(e); paintActions(); } }
  }

  async function activate() {
    try {
      const j = await (await api("/agent")).json();
      S.lim = j; S.external = j.external || [];
      S.picks.external = S.picks.external.filter((id) => S.external.some((x) => x.id === id));
      S.indexes = ((await (await api("/search")).json()).indexes || []);
      if (!S.indexes.some((x) => x.id === S.picks.index)) S.picks.index = "";
      S.err = "";
    } catch (e) { if (isSession(e)) return; S.err = errText(e); }
    render(); refresh();
  }

  window.agentRelang = function () { if (built) render(); };
  root = document.getElementById("agent-screen");
  const btn = document.getElementById("t-agent");
  if (root && btn) btn.addEventListener("click", activate);
})();
