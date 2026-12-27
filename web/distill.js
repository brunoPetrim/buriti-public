// Make training data from a model (A54-DIST, ROADMAP 113): a card at the bottom of the Customize screen. A model that is INSTALLED answers a list
// of questions (a file with one per line, or the first question of each saved chat) and every question and answer is saved as one example in a JSONL
// file, the shape step 3 of the Customize screen reads. The work is done by the server (`/api/compare/distill/*`, loopback owner only; src/distill/);
// this file is only the page. It shows, before anything starts: the licence warning and the limit of the chosen model, the note that a student copies
// style and format better than facts, and a time ceiling from the speed measured so far. Start needs the person to confirm the licence.
// The pure logic (why Start is off, the time arithmetic, the progress, what to announce) is at the top and is exported for `tools/distill.test.js`; the
// DOM part starts after the `module.exports` guard.
// Accessibility: real buttons and labelled native fields (a radio group in a fieldset), the licence confirmation is a checkbox with a label, a state
// is written in words (never only a colour), progress goes through announce() only when the state changes or each 10 percent is crossed (never on every
// poll), the live numbers are rebuilt without moving the keyboard focus (the buttons are a separate block), no <section> inside the screen (the page CSS
// hides it, so a group is a div role="group"), the page is built with h() and textContent only (never HTML strings). Polling stops when the tab is not shown.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const DEFAULT_LIMITS = { max_prompts: 5000, default_prompts: 1000, max_prompt_chars: 4000, default_max_tokens: 256, max_tokens: 2048, min_free_mb: 768 };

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
  // the temperature field: 0 to 2, the default when empty or not a number
  function clampTemp(v, def) {
    const s = String(v == null ? "" : v).trim();
    if (!s) return def;
    const n = Number(s.replace(",", "."));
    if (!isFinite(n)) return def;
    return Math.min(2, Math.max(0, n));
  }

  // a time in words that need no translation: 45 s, 12 min, 3 h 20 min, 4 d
  function fmtDur(sec) {
    const s = Math.max(0, Math.round(num(sec)));
    if (s < 90) return s + " s";
    const m = Math.round(s / 60);
    if (m < 90) return m + " min";
    if (s < 48 * 3600) { const h = Math.floor(m / 60); return m - h * 60 === 0 ? h + " h" : h + " h " + (m - h * 60) + " min"; }
    return Math.round(s / 86400) + " d";
  }

  // the longest the job can take: every answer as long as the limit at the measured speed (the reading of each question is not counted and most
  // answers are shorter, so this is a ceiling, not a forecast); null = no speed measured yet. The same arithmetic as `estimate_seconds` in Rust.
  function estimateSeconds(prompts, maxTokens, tokS) {
    const s = Number(tokS);
    if (!isFinite(s) || s <= 0) return null;
    return Math.ceil((num(prompts) * num(maxTokens)) / s);
  }

  // the line under the check: { key, vars } or null while nothing was checked
  function estimateLine(n, maxTokens, tokS) {
    if (!n) return null;
    const sec = estimateSeconds(n, maxTokens, tokS);
    if (sec == null) return { key: "dst_est_unknown", vars: {} };
    return { key: "dst_est", vars: { time: fmtDur(sec), n: n, tokens: maxTokens, speed: Number(tokS).toFixed(1) } };
  }

  const isActive = (v) => !!v && (v.status === "running" || v.status === "paused" || v.status === "restoring");

  // why the Start button is off ("" = it can start); st = { models, model, source, file, outDir, ack, running }
  function whyNotStart(st) {
    if (st.running) return "dst_why_busy";
    if (!(st.models || []).length) return "dst_why_models";
    if (!st.model) return "dst_why_model";
    if (st.source === "file" && !st.file) return "dst_why_file";
    if (!st.outDir) return "dst_why_folder";
    if (!st.ack) return "dst_why_ack";
    return "";
  }

  // the licence of the chosen model: { status, keys } from the shared notices (web/licence.js); a model that is not in the catalog has no licence string
  function licenceOf(model, notices) {
    if (!model || !model.license) return { status: "unchecked", keys: [] };
    if (typeof notices === "function") return notices(model.license, model.id || "");
    return { status: "unchecked", keys: [] };
  }

  // whole percent done (0 to 100)
  function progressPct(v) {
    if (!v || !v.total) return 0;
    return Math.min(100, Math.max(0, Math.floor((num(v.handled) / num(v.total)) * 100)));
  }

  // the state in words: the key of the text
  function stateKey(v) {
    if (!v) return "";
    if (v.status === "paused" && v.paused_for === "memory") return "dst_st_paused_memory";
    return "dst_st_" + v.status;
  }

  // what makes the live part change: a poll that changed nothing never repaints or speaks
  function viewSig(v) {
    if (!v) return "";
    return [v.run, v.status, v.paused_for || "", v.pause_requested ? 1 : 0, v.handled, v.written, v.skipped_empty, v.cut, v.tok_s == null ? "" : v.tok_s, v.eta_s == null ? "" : Math.round(num(v.eta_s) / 5), v.error || "", v.restore, v.restore_error || ""].join("|");
  }

  // the one thing to announce when the state moved from `prev` to `next` (null = nothing): a new job, a new state, each 10 percent crossed
  function announceFor(prev, next) {
    if (!next) return null;
    if (!prev || prev.run !== next.run) return next.status === "running" ? { key: "dst_ann_started", vars: {} } : null;
    if (prev.status !== next.status) {
      if (next.status === "paused") return { key: "dst_ann_paused", vars: {} };
      if (next.status === "running" && prev.status === "paused") return { key: "dst_ann_resumed", vars: {} };
      if (next.status === "done") return { key: "dst_ann_done", vars: { n: next.written } };
      if (next.status === "failed") return { key: "dst_ann_failed", vars: {} };
      if (next.status === "cancelled") return { key: "dst_ann_cancelled", vars: {} };
      return null;
    }
    const a = Math.floor(progressPct(prev) / 10), b = Math.floor(progressPct(next) / 10);
    if (next.status === "running" && b > a && b < 10) return { key: "dst_ann_progress", vars: { pct: b * 10 } };
    return null;
  }

  const Logic = { DEFAULT_LIMITS, clampInt, clampTemp, fmtDur, estimateSeconds, estimateLine, isActive, whyNotStart, licenceOf, progressPct, stateKey, viewSig, announceFor, baseName };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 1000;
  let LIM = DEFAULT_LIMITS;
  const S = { models: null, loaded: "", speed: null, model: "", source: "file", file: "", chatsOnly: false, outDir: "", name: "", maxPrompts: "", maxTokens: "", temp: "0.5", ack: false, ackFor: "",
    checked: null, checking: false, run: null, err: "", loadErr: "", sig: "", polling: 0, picked: false };
  let root = null, liveBox = null, startBtn = null, whyEl = null, btnBox = null, checkBox = null, licBox = null, ackBox = null;

  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const isSession = (e) => !!e && e.name === "SessionError";
  const running = () => isActive(S.run);
  const isOpen = () => { const s = document.getElementById("s-lora"); return !!s && s.classList.contains("on"); };
  const modelOf = (name) => (S.models || []).find((m) => m.name === name) || null;

  function injectCss() {
    if (document.getElementById("dst-css")) return;
    document.head.append(h("style", { id: "dst-css" }, `
      #dist-screen .dst-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:16px; }
      #dist-screen .dst-card h4 { margin:0 0 4px; }
      #dist-screen .dst-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; }
      #dist-screen .dst-field select, #dist-screen .dst-field input[type=text], #dist-screen .dst-field input[type=number] { width:100%; box-sizing:border-box; }
      #dist-screen .dst-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
      #dist-screen .dst-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(11rem,1fr)); gap:0 12px; }
      /* label, input and note sit on lines shared by the whole row, so a label that wraps never pushes one input down */
      #dist-screen .dst-grid > .dst-field { display:grid; grid-template-rows:subgrid; grid-row:span 3; row-gap:4px; margin-top:12px; min-width:0; }
      #dist-screen .dst-grid > .dst-field > label { align-self:end; margin:0; }
      #dist-screen fieldset { border:1px solid var(--line); border-radius:8px; margin:10px 0 0; padding:6px 12px 10px; }
      #dist-screen .dst-radio { display:flex; gap:8px; align-items:center; margin-top:6px; }
      #dist-screen .dst-state { font-weight:600; margin:10px 0 0; }
      #dist-screen .dst-err { color:var(--err); overflow-wrap:anywhere; }
      #dist-screen .dst-warn { background:var(--warn); border:1px solid var(--warn-line); border-radius:8px; padding:8px 12px; margin-top:10px; }
      #dist-screen progress { width:100%; height:1rem; margin-top:8px; }
      #dist-screen .dst-note { margin:6px 0 0; }
      @media (max-width:600px) { #dist-screen .dst-row .btn { flex:1 1 auto; } #dist-screen .dst-card { padding:10px 12px; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- data
  async function load() {
    try {
      const j = await (await api("/compare/distill/models")).json();
      S.models = j.models || [];
      S.loaded = j.loaded || "";
      S.speed = j.speed_tok_s == null ? null : j.speed_tok_s;
      LIM = Object.assign({}, DEFAULT_LIMITS, j.limits || {});
      S.loadErr = "";
      // the pick is kept while the model is still installed; the loaded model comes first the first time
      if (!S.picked || !modelOf(S.model)) {
        const first = S.models.find((m) => m.name === S.loaded) || S.models[0];
        S.model = first ? first.name : "";
      }
    } catch (e) { if (!isSession(e)) S.loadErr = errText(e); }
  }
  async function fetchRun() {
    try { return (await (await api("/compare/distill/job")).json()).run || null; } catch (e) { return null; }
  }

  // ---------------------------------------------------------------------------------------- the form
  function body() {
    return { source: S.source, file: S.file, max_prompts: clampInt(S.maxPrompts, 1, LIM.max_prompts, LIM.default_prompts), max_tokens: clampInt(S.maxTokens, 16, LIM.max_tokens, LIM.default_max_tokens) };
  }

  function render() {
    if (!root) return;
    injectCss();
    const top = [h("h4", { id: "dst-h" }, T("dst_title")), h("p", { class: "hint" }, T("dst_intro")), h("p", { class: "hint" }, T("dst_slow")), h("p", { class: "hint" }, T("dst_quality"))];
    if (S.loadErr) top.push(h("p", { class: "dst-err", role: "alert" }, S.loadErr));
    if (!S.models) { root.replaceChildren(h("div", { class: "dst-card", role: "group", "aria-labelledby": "dst-h" }, ...top, h("p", { class: "hint" }, T("dst_loading")))); return; }
    if (!S.models.length) { root.replaceChildren(h("div", { class: "dst-card", role: "group", "aria-labelledby": "dst-h" }, ...top, h("p", { class: "hint", id: "dst-few", role: "status" }, T("dst_few")))); return; }

    const sel = h("select", { id: "dst-model", "aria-describedby": "dst-lic-box" }, ...S.models.map((m) => h("option", { value: m.name }, (m.title || m.name) + (m.name === S.loaded ? " (" + T("dst_loaded_tag") + ")" : ""))));
    sel.value = S.model;
    sel.onchange = () => { S.model = sel.value; S.picked = true; S.ack = false; paintLicence(); paintActions(); };

    // where the questions come from
    const mkRadio = (val, label) => {
      const id = "dst-src-" + val;
      const r = h("input", { type: "radio", name: "dst-src", id, value: val }); r.checked = S.source === val;
      r.onchange = () => { if (r.checked) { S.source = val; S.checked = null; paintSource(); paintCheck(); paintActions(); } };
      return h("div", { class: "dst-radio" }, r, h("label", { for: id }, label));
    };
    const fileBtn = h("button", { type: "button", class: "btn sec", id: "dst-file-choose" }, T("dst_file_choose"));
    const fileOut = h("p", { class: "hint", id: "dst-file-chosen" }, S.file ? T("dst_file_chosen", { name: baseName(S.file) }) : "");
    const picked = (p) => { S.file = p; S.checked = null; fileOut.textContent = T("dst_file_chosen", { name: baseName(p) }); announce(fileOut.textContent); paintCheck(); paintActions(); };
    fileBtn.onclick = () => browseDocs(picked);
    const fileBox = h("div", { id: "dst-file-box" }, h("div", { class: "dst-row" }, fileBtn), fileOut, h("p", { class: "hint" }, T("dst_file_hint")));
    const chatsBox = h("div", { id: "dst-chats-box" }, h("p", { class: "hint" }, T("dst_chats_hint")));
    fileBox.hidden = S.source !== "file"; chatsBox.hidden = S.source !== "chats";
    const srcSet = h("fieldset", {}, h("legend", {}, T("dst_source")), mkRadio("file", T("dst_src_file")), mkRadio("chats", T("dst_src_chats")), fileBox, chatsBox);

    // where the file goes
    const dirBtn = h("button", { type: "button", class: "btn sec", id: "dst-folder-choose" }, T("dst_folder_choose"));
    const dirOut = h("p", { class: "hint", id: "dst-folder-chosen" }, S.outDir ? T("dst_folder_chosen", { path: S.outDir }) : "");
    dirBtn.onclick = () => pickDir((p) => { S.outDir = p; dirOut.textContent = T("dst_folder_chosen", { path: p }); announce(dirOut.textContent); paintActions(); });
    const name = h("input", { type: "text", id: "dst-name", maxlength: "60", autocomplete: "off", "aria-describedby": "dst-name-hint" });
    name.value = S.name; name.oninput = () => { S.name = name.value; };

    const mp = h("input", { type: "number", id: "dst-max-prompts", min: "1", max: String(LIM.max_prompts), step: "1", inputmode: "numeric", placeholder: String(LIM.default_prompts) });
    mp.value = S.maxPrompts; mp.oninput = () => { S.maxPrompts = mp.value; S.checked = null; paintCheck(); };
    const mt = h("input", { type: "number", id: "dst-max-tokens", min: "16", max: String(LIM.max_tokens), step: "1", inputmode: "numeric", placeholder: String(LIM.default_max_tokens) });
    mt.value = S.maxTokens; mt.oninput = () => { S.maxTokens = mt.value; paintCheck(); };
    const tp = h("input", { type: "number", id: "dst-temp", min: "0", max: "2", step: "0.1", inputmode: "decimal", "aria-describedby": "dst-temp-hint" });
    tp.value = S.temp; tp.oninput = () => { S.temp = tp.value; };

    const checkBtn = h("button", { type: "button", class: "btn sec", id: "dst-check" }, T("dst_check"));
    checkBtn.onclick = () => doCheck();
    checkBox = h("div", { id: "dst-check-out", "aria-live": "off" });

    licBox = h("div", { id: "dst-lic-box" });
    ackBox = h("div", { class: "dst-radio", id: "dst-ack-box" });
    startBtn = h("button", { type: "button", class: "btn", id: "dst-start" }, T("dst_start"));
    startBtn.onclick = () => startRun();
    whyEl = h("p", { class: "hint", id: "dst-why" });
    btnBox = h("div", { class: "dst-row", id: "dst-buttons" });
    liveBox = h("div", { id: "dst-live" });

    const card = h("div", { class: "dst-card", role: "group", "aria-labelledby": "dst-h" }, ...top,
      h("div", { class: "dst-field" }, h("label", { for: "dst-model" }, T("dst_model")), sel),
      licBox,
      srcSet,
      h("div", { class: "dst-row" }, dirBtn), dirOut, h("p", { class: "hint" }, T("dst_folder_hint")),
      h("div", { class: "dst-field" }, h("label", { for: "dst-name" }, T("dst_name")), name, h("div", { class: "hint", id: "dst-name-hint" }, T("dst_name_hint"))),
      h("div", { class: "dst-grid" },
        h("div", { class: "dst-field" }, h("label", { for: "dst-max-prompts" }, T("dst_max_prompts")), mp),
        h("div", { class: "dst-field" }, h("label", { for: "dst-max-tokens" }, T("dst_max_tokens")), mt),
        h("div", { class: "dst-field" }, h("label", { for: "dst-temp" }, T("dst_temp")), tp, h("div", { class: "hint", id: "dst-temp-hint" }, T("dst_temp_hint")))),
      h("div", { class: "dst-row" }, checkBtn), checkBox,
      ackBox, whyEl, h("div", { class: "dst-row" }, startBtn), btnBox, liveBox);
    root.replaceChildren(card);
    S.sig = "";
    paintLicence(); paintCheck(); paintActions(); paintLive();
  }

  function paintSource() {
    const f = document.getElementById("dst-file-box"), c = document.getElementById("dst-chats-box");
    if (f) f.hidden = S.source !== "file";
    if (c) c.hidden = S.source !== "chats";
  }

  // the licence block: the warning that is always shown, the limit of the chosen model from the shared notices, and the confirmation
  function paintLicence() {
    if (!licBox) return;
    const m = modelOf(S.model);
    const lic = licenceOf(m, typeof licenceNotices === "function" ? licenceNotices : null);
    const kids = [h("p", { class: "dst-warn", id: "dst-lic-warn" }, h("strong", {}, T("dst_lic_h") + ": "), T("dst_lic_warn"))];
    if (m && m.license) {
      kids.push(h("p", { class: "hint", id: "dst-lic-name" }, T("dst_lic_is", { license: m.license })));
      if (typeof licenceBox === "function") { const b = licenceBox(m.license, m.id || "", null); if (b) kids.push(b); }
    } else kids.push(h("p", { class: "hint", id: "dst-lic-unknown" }, T("dst_lic_unknown")));
    licBox.replaceChildren(...kids);
    if (ackBox) {
      const cb = h("input", { type: "checkbox", id: "dst-ack" }); cb.checked = S.ack;
      cb.onchange = () => { S.ack = cb.checked; paintActions(); };
      ackBox.replaceChildren(cb, h("label", { for: "dst-ack" }, T("dst_ack")));
    }
    return lic;
  }

  // the answer of "Check the questions": the count, what was left out, the first ones, and the time ceiling
  function paintCheck() {
    if (!checkBox) return;
    const c = S.checked, kids = [];
    if (S.checking) kids.push(h("p", { class: "hint", role: "status" }, T("dst_checking")));
    else if (c && c.err) kids.push(h("p", { class: "dst-err", role: "alert", id: "dst-check-err" }, c.err));
    else if (c) {
      kids.push(h("p", { class: "dst-state", id: "dst-found" }, T("dst_found", { n: c.prompts })));
      if (c.skipped_long || c.skipped_dupes) kids.push(h("p", { class: "hint dst-note" }, T("dst_found_skips", { long: c.skipped_long, dupes: c.skipped_dupes })));
      if (c.capped) kids.push(h("p", { class: "hint dst-note" }, T("dst_found_capped")));
      if (c.sample && c.sample.length) { const pre = h("p", { class: "hint dst-note" }); pre.textContent = T("dst_sample", { text: c.sample.join(" | ") }); kids.push(pre); }
      const maxTokens = body().max_tokens;
      const est = estimateLine(c.prompts, maxTokens, S.speed);
      if (est) kids.push(h("p", { class: "hint dst-note", id: "dst-est" }, T(est.key, est.vars)));
    }
    checkBox.replaceChildren(...kids);
  }

  async function doCheck() {
    const why = whyNotCheck();
    if (why) { announce(T(why)); return; }
    S.checking = true; S.checked = null; paintCheck();
    try {
      const j = await (await post("/compare/distill/preview", body())).json();
      S.checked = j; if (j.speed_tok_s != null) S.speed = j.speed_tok_s;
      announce(T("dst_found", { n: j.prompts }));
    } catch (e) { if (!isSession(e)) { S.checked = { err: errText(e) }; announce(S.checked.err); } }
    S.checking = false; paintCheck();
  }
  const whyNotCheck = () => (S.source === "file" && !S.file ? "dst_why_file" : "");

  // Start, Pause, Resume and Cancel and the fields: only while the state changes
  function paintActions() {
    if (!startBtn) return;
    const why = whyNotStart({ models: S.models, model: S.model, source: S.source, file: S.file, outDir: S.outDir, ack: S.ack, running: running() });
    startBtn.setAttribute("aria-disabled", why ? "true" : "false");
    startBtn.hidden = running();
    if (whyEl) whyEl.textContent = why && why !== "dst_why_busy" ? T(why) : "";
    for (const id of ["dst-model", "dst-file-choose", "dst-folder-choose", "dst-name", "dst-max-prompts", "dst-max-tokens", "dst-temp", "dst-check", "dst-ack", "dst-src-file", "dst-src-chats"]) { const e = document.getElementById(id); if (e) e.disabled = running(); }
  }

  // ---------------------------------------------------------------------------------------- the live part
  function paintButtons() {
    if (!btnBox) return;
    const v = S.run;
    const kids = [];
    if (isActive(v) && v.status !== "restoring") {
      if (v.status === "paused") { const b = h("button", { type: "button", class: "btn", id: "dst-resume" }, T("dst_resume")); b.onclick = () => control("resume"); kids.push(b); }
      else { const b = h("button", { type: "button", class: "btn sec", id: "dst-pause" }, T("dst_pause")); b.onclick = () => control("pause"); if (v.pause_requested) b.setAttribute("aria-disabled", "true"); kids.push(b); }
      const c = h("button", { type: "button", class: "btn sec", id: "dst-cancel" }, T("dst_cancel")); c.onclick = () => control("cancel"); kids.push(c);
    }
    btnBox.replaceChildren(...kids);
  }

  function paintLive() {
    if (!liveBox) return;
    const v = S.run;
    const sig = viewSig(v);
    if (sig === S.sig) return;
    S.sig = sig;
    paintButtons();
    if (!v) { liveBox.replaceChildren(); return; }
    const kids = [h("p", { class: "dst-state", id: "dst-state" }, T(stateKey(v)))];
    if (v.status === "running" && v.pause_requested) kids.push(h("p", { class: "hint", id: "dst-pausing" }, T("dst_pausing")));
    const pr = h("progress", { max: "100", id: "dst-progress", "aria-label": T("dst_progress_aria") }); pr.value = progressPct(v);
    kids.push(pr, h("p", { class: "hint dst-note", id: "dst-count" }, T("dst_progress", { done: v.handled, total: v.total, written: v.written })));
    if (v.skipped_empty) kids.push(h("p", { class: "hint dst-note" }, T("dst_skipped", { n: v.skipped_empty })));
    if (v.cut) kids.push(h("p", { class: "hint dst-note" }, T("dst_cut", { n: v.cut })));
    if (v.tok_s != null) kids.push(h("p", { class: "hint dst-note" }, T("dst_speed", { v: Number(v.tok_s).toFixed(1) })));
    if (isActive(v) && v.eta_s != null && v.status !== "restoring") kids.push(h("p", { class: "hint dst-note", id: "dst-left" }, T("dst_left", { time: fmtDur(v.eta_s) })));
    if (v.error) kids.push(h("p", { class: "dst-err", role: "alert", id: "dst-run-err" }, typeof tm === "function" ? tm(v.error) : v.error));
    if (v.file) { const p = h("p", { class: "hint dst-note", id: "dst-out" }); p.textContent = T("dst_file_out", { path: v.file }); kids.push(p); }
    if (!isActive(v) && v.written > 0) kids.push(h("p", { class: "dst-state", id: "dst-next" }, T("dst_next")));
    if (v.restore === "failed") kids.push(h("p", { class: "dst-err", role: "alert" }, T("dst_restore_failed", { why: typeof tm === "function" ? tm(v.restore_error || "") : v.restore_error || "" })));
    liveBox.replaceChildren(...kids);
  }

  function setRun(run) {
    const prev = S.run;
    S.run = run;
    const say = announceFor(prev, run);
    if (say) announce(T(say.key, say.vars));
    paintActions(); paintLive();
    if (running()) poll();
  }

  function poll() {
    if (S.polling) return;
    S.polling = setTimeout(async function tick() {
      S.polling = 0;
      if (!running() || !isOpen()) return;
      const run = await fetchRun();
      if (run) setRun(run);
      if (running() && !S.polling) S.polling = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function startRun() {
    const why = whyNotStart({ models: S.models, model: S.model, source: S.source, file: S.file, outDir: S.outDir, ack: S.ack, running: running() });
    if (why) { announce(T(why)); return; }
    S.err = "";
    const b = Object.assign(body(), { model: S.model, out_dir: S.outDir, name: S.name.trim(), temperature: clampTemp(S.temp, 0.5), licence_ack: S.ack });
    try {
      const j = await (await post("/compare/distill/start", b)).json();
      S.sig = ""; setRun(j.run);
    } catch (e) { if (!isSession(e)) { S.err = errText(e); announce(S.err); if (liveBox) { liveBox.replaceChildren(h("p", { class: "dst-err", role: "alert", id: "dst-start-err" }, S.err)); S.sig = ""; } } }
  }

  async function control(what) {
    try {
      const j = await (await post("/compare/distill/" + what, {})).json();
      if (j.run) setRun(j.run);
    } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  // ---------------------------------------------------------------------------------------- start
  async function activate() {
    if (!root) return;
    if (!S.models) render();
    await load();
    // a job that is still going (the page was reloaded): follow it
    const run = await fetchRun();
    if (run) S.run = run;
    render();
    if (running()) poll();
  }

  function init() {
    root = document.getElementById("dist-screen");
    const tabBtn = document.getElementById("t-lora");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: everything is painted again from the state (what was typed stays in S); chained after the Customize screen's own
  const prevRelang = window.loraRelang;
  window.loraRelang = function () { if (typeof prevRelang === "function") prevRelang(); if (root && S.models) render(); };
  window.distRelang = function () { if (root && S.models) render(); };
  init();
})();
