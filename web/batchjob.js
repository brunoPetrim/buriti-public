// Batch job (P13, round a56): a card at the bottom of the Customize screen. The loaded model answers MANY prompts together and every prompt and answer
// is saved as one line of a JSONL file in a folder the person chooses. The work is done by the server (`/api/jobs/batch*`, loopback owner only;
// src/batchjob/); this file is only the page. The same card shows and saves the setting `stream_layers` (layer streaming, P12: keep some layers
// pinned and read the rest from the model file while the others are computed) and says plainly what that mode does and does not do.
// The pure logic (why Start is off, the list of prompts, the setting, the progress, what to announce) is at the top and is exported for
// `tools/batchjob.test.js`; the DOM part starts after the `module.exports` guard.
// Accessibility: real buttons and labelled native fields (a radio group in a fieldset), progress goes through announce() only when the state changes
// or each 10 percent is crossed (never on every poll), the live numbers are rebuilt without moving the keyboard focus (the buttons are a separate block),
// no <section> inside the screen (the page CSS hides it, so a group is a div role="group"), the page is built with h() and textContent only (never HTML
// strings). Polling stops when the tab is not shown.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const DEFAULT_LIMITS = { max_prompts: 5000, default_prompts: 1000, default_max_tokens: 256, max_tokens: 2048, default_width: 4, max_width: 8 };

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

  // a time in words that need no translation: 45 s, 12 min, 3 h 20 min, 4 d
  function fmtDur(sec) {
    const s = Math.max(0, Math.round(num(sec)));
    if (s < 90) return s + " s";
    const m = Math.round(s / 60);
    if (m < 90) return m + " min";
    if (s < 48 * 3600) { const h = Math.floor(m / 60); return m - h * 60 === 0 ? h + " h" : h + " h " + (m - h * 60) + " min"; }
    return Math.round(s / 86400) + " d";
  }

  // the text of the box: one prompt per line, blank lines left out (the server trims, drops repeats and applies the limits again)
  function splitPrompts(text) {
    return String(text == null ? "" : text).split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  }

  const isActive = (v) => !!v && (v.status === "running" || v.status === "paused" || v.status === "restoring");

  // why the Start button is off ("" = it can start); st = { models, model, source, listCount, file, outDir, running }
  function whyNotStart(st) {
    if (st.running) return "bat_why_busy";
    if (!(st.models || []).length) return "bat_why_models";
    if (!st.model) return "bat_why_model";
    if (st.source === "list" && !st.listCount) return "bat_why_list";
    if (st.source === "file" && !st.file) return "bat_why_file";
    if (!st.outDir) return "bat_why_folder";
    return "";
  }

  // the setting `stream_layers` as the page shows it: { mode: "off" | "auto" | "count", n }
  function readStreamSetting(v) {
    const s = String(v == null ? "" : v).trim().toLowerCase();
    if (s === "auto") return { mode: "auto", n: 8 };
    if (/^[0-9]{1,4}$/.test(s) && Number(s) > 0) return { mode: "count", n: Number(s) };
    return { mode: "off", n: 8 };
  }
  // and back to the text the server keeps: "0", "auto" or a number of layers
  function streamSetting(mode, n) {
    if (mode === "auto") return "auto";
    if (mode === "count") return String(clampInt(n, 1, 9999, 8));
    return "0";
  }

  // the line about the layer-streaming mode that runs (the answer of /api/jobs/batch/stream): { key, vars }
  function streamLine(live) {
    if (!live || !live.active) return { key: "bat_stream_off", vars: { reason: (live && live.reason) || "" } };
    return { key: "bat_stream_on", vars: { pinned: num(live.pinned), streamed: num(live.streamed), layers: num(live.layers), pinned_mb: num(live.pinned_mb), streamed_mb: num(live.streamed_mb), ahead: num(live.lookahead) } };
  }

  // the disk floor of a job (seconds at three reference speeds, from the preview): [{ key, vars }] without the speeds that are null
  function floorLines(floor) {
    if (!floor) return [];
    const out = [];
    for (const [k, label] of [["hdd_100_mb_s", "100 MB/s"], ["sata_500_mb_s", "500 MB/s"], ["nvme_3000_mb_s", "3000 MB/s"]]) {
      if (floor[k] != null) out.push({ key: "bat_floor", vars: { speed: label, time: fmtDur(floor[k]) } });
    }
    return out;
  }

  // the longest the job can take (a ceiling from the speed of one request); null = no speed measured yet
  function estimateLine(p) {
    if (!p || !p.prompts) return null;
    if (p.estimate_seconds == null) return { key: "bat_est_unknown", vars: {} };
    return { key: "bat_est", vars: { time: fmtDur(p.estimate_seconds), n: p.prompts, tokens: p.max_tokens, speed: Number(p.speed_tok_s).toFixed(1) } };
  }

  // whole percent done (0 to 100)
  function progressPct(v) {
    if (!v || !v.total) return 0;
    return Math.min(100, Math.max(0, Math.floor((num(v.handled) / num(v.total)) * 100)));
  }

  // the state in words: the key of the text
  function stateKey(v) {
    if (!v) return "";
    if (v.status === "paused" && v.paused_for === "memory") return "bat_st_paused_memory";
    return "bat_st_" + v.status;
  }

  // what makes the live part change: a poll that changed nothing never repaints or speaks
  function viewSig(v) {
    if (!v) return "";
    return [v.id, v.status, v.paused_for || "", v.pause_requested ? 1 : 0, v.handled, v.tok_s == null ? "" : v.tok_s, v.eta_s == null ? "" : Math.round(num(v.eta_s) / 5), v.error || "", v.restore, v.restore_error || ""].join("|");
  }

  // the one thing to announce when the state moved from `prev` to `next` (null = nothing): a new job, a new state, each 10 percent crossed
  function announceFor(prev, next) {
    if (!next) return null;
    if (!prev || prev.id !== next.id) return next.status === "running" ? { key: "bat_ann_started", vars: {} } : null;
    if (prev.status !== next.status) {
      if (next.status === "paused") return { key: "bat_ann_paused", vars: {} };
      if (next.status === "running" && prev.status === "paused") return { key: "bat_ann_resumed", vars: {} };
      if (next.status === "done") return { key: "bat_ann_done", vars: { n: next.handled } };
      if (next.status === "failed") return { key: "bat_ann_failed", vars: {} };
      if (next.status === "cancelled") return { key: "bat_ann_cancelled", vars: {} };
      return null;
    }
    const a = Math.floor(progressPct(prev) / 10), b = Math.floor(progressPct(next) / 10);
    if (next.status === "running" && b > a && b < 10) return { key: "bat_ann_progress", vars: { pct: b * 10 } };
    return null;
  }

  const Logic = { DEFAULT_LIMITS, clampInt, fmtDur, splitPrompts, isActive, whyNotStart, readStreamSetting, streamSetting, streamLine, floorLines, estimateLine, progressPct, stateKey, viewSig, announceFor, baseName };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 1000;
  let LIM = DEFAULT_LIMITS;
  const S = { models: null, loaded: "", speed: null, model: "", source: "list", text: "", file: "", outDir: "", name: "", maxTokens: "", width: "", temp: "0",
    streamMode: "off", streamN: "8", live: null, checked: null, checking: false, run: null, err: "", loadErr: "", sig: "", polling: 0, picked: false };
  let root = null, liveBox = null, startBtn = null, whyEl = null, btnBox = null, checkBox = null, streamBox = null;

  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const isSession = (e) => !!e && e.name === "SessionError";
  const running = () => isActive(S.run);
  const isOpen = () => { const s = document.getElementById("s-lora"); return !!s && s.classList.contains("on"); };

  function injectCss() {
    if (document.getElementById("bat-css")) return;
    document.head.append(h("style", { id: "bat-css" }, `
      #batch-screen .bat-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:16px; }
      #batch-screen .bat-card h4 { margin:0 0 4px; }
      #batch-screen .bat-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; }
      #batch-screen .bat-field select, #batch-screen .bat-field input[type=text], #batch-screen .bat-field input[type=number], #batch-screen .bat-field textarea { width:100%; box-sizing:border-box; }
      #batch-screen .bat-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
      #batch-screen .bat-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(11rem,1fr)); gap:0 12px; }
      /* label, input and note sit on lines shared by the whole row, so a label that wraps never pushes one input down */
      #batch-screen .bat-grid > .bat-field { display:grid; grid-template-rows:subgrid; grid-row:span 3; row-gap:4px; margin-top:12px; min-width:0; }
      #batch-screen .bat-grid > .bat-field > label { align-self:end; margin:0; }
      #batch-screen fieldset { border:1px solid var(--line); border-radius:8px; margin:10px 0 0; padding:6px 12px 10px; }
      #batch-screen .bat-radio { display:flex; gap:8px; align-items:center; margin-top:6px; }
      #batch-screen .bat-state { font-weight:600; margin:10px 0 0; }
      #batch-screen .bat-err { color:var(--err); overflow-wrap:anywhere; }
      #batch-screen .bat-warn { background:var(--warn); border:1px solid var(--warn-line); border-radius:8px; padding:8px 12px; margin-top:10px; }
      #batch-screen progress { width:100%; height:1rem; margin-top:8px; }
      #batch-screen .bat-note { margin:6px 0 0; }
      @media (max-width:600px) { #batch-screen .bat-row .btn { flex:1 1 auto; } #batch-screen .bat-card { padding:10px 12px; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- data
  async function load() {
    try {
      const j = await (await api("/jobs/batch/models")).json();
      S.models = j.models || [];
      S.loaded = j.loaded || "";
      S.speed = j.speed_tok_s == null ? null : j.speed_tok_s;
      LIM = Object.assign({}, DEFAULT_LIMITS, j.limits || {});
      if (!S.width) S.width = String(j.width || LIM.default_width);
      const st = readStreamSetting(j.stream_layers);
      if (!S.streamTouched) { S.streamMode = st.mode; S.streamN = String(st.n); }
      S.loadErr = "";
      if (!S.picked || !S.models.some((m) => m.name === S.model)) {
        const first = S.models.find((m) => m.name === S.loaded) || S.models[0];
        S.model = first ? first.name : "";
      }
    } catch (e) { if (!isSession(e)) S.loadErr = errText(e); }
    try { S.live = await (await api("/jobs/batch/stream")).json(); } catch (e) { S.live = null; }
  }
  async function fetchRun() {
    try { return (await (await api("/jobs/batch")).json()).run || null; } catch (e) { return null; }
  }
  async function fetchRunById(id) {
    try { return (await (await api("/jobs/batch/" + id)).json()).run || null; } catch (e) { return null; }
  }

  // ---------------------------------------------------------------------------------------- the form
  function body() {
    const b = { max_tokens: clampInt(S.maxTokens, 16, LIM.max_tokens, LIM.default_max_tokens), width: clampInt(S.width, 1, LIM.max_width, LIM.default_width) };
    if (S.source === "list") b.prompts = splitPrompts(S.text); else b.file = S.file;
    return b;
  }

  function render() {
    if (!root) return;
    injectCss();
    const top = [h("h4", { id: "bat-h" }, T("bat_title")), h("p", { class: "hint" }, T("bat_intro")), h("p", { class: "hint" }, T("bat_notes"))];
    if (S.loadErr) top.push(h("p", { class: "bat-err", role: "alert" }, S.loadErr));
    if (!S.models) { root.replaceChildren(h("div", { class: "bat-card", role: "group", "aria-labelledby": "bat-h" }, ...top, h("p", { class: "hint" }, T("bat_loading")))); return; }
    if (!S.models.length) { root.replaceChildren(h("div", { class: "bat-card", role: "group", "aria-labelledby": "bat-h" }, ...top, h("p", { class: "hint", id: "bat-few", role: "status" }, T("bat_few")))); return; }

    const sel = h("select", { id: "bat-model" }, ...S.models.map((m) => h("option", { value: m.name }, (m.title || m.name) + (m.name === S.loaded ? " (" + T("bat_loaded_tag") + ")" : ""))));
    sel.value = S.model;
    sel.onchange = () => { S.model = sel.value; S.picked = true; paintActions(); };

    const mkRadio = (val, label) => {
      const id = "bat-src-" + val;
      const r = h("input", { type: "radio", name: "bat-src", id, value: val }); r.checked = S.source === val;
      r.onchange = () => { if (r.checked) { S.source = val; S.checked = null; paintSource(); paintCheck(); paintActions(); } };
      return h("div", { class: "bat-radio" }, r, h("label", { for: id }, label));
    };
    const ta = h("textarea", { id: "bat-text", rows: "6", "aria-describedby": "bat-text-hint", spellcheck: "false" });
    ta.value = S.text; ta.oninput = () => { S.text = ta.value; S.checked = null; paintActions(); };
    const listBox = h("div", { id: "bat-list-box" }, h("div", { class: "bat-field" }, h("label", { for: "bat-text" }, T("bat_list_label")), ta, h("div", { class: "hint", id: "bat-text-hint" }, T("bat_list_hint"))));
    const fileBtn = h("button", { type: "button", class: "btn sec", id: "bat-file-choose" }, T("bat_file_choose"));
    const fileOut = h("p", { class: "hint", id: "bat-file-chosen" }, S.file ? T("bat_file_chosen", { name: baseName(S.file) }) : "");
    fileBtn.onclick = () => browseDocs((p) => { S.file = p; S.checked = null; fileOut.textContent = T("bat_file_chosen", { name: baseName(p) }); announce(fileOut.textContent); paintCheck(); paintActions(); });
    const fileBox = h("div", { id: "bat-file-box" }, h("div", { class: "bat-row" }, fileBtn), fileOut, h("p", { class: "hint" }, T("bat_file_hint")));
    listBox.hidden = S.source !== "list"; fileBox.hidden = S.source !== "file";
    const srcSet = h("fieldset", {}, h("legend", {}, T("bat_source")), mkRadio("list", T("bat_src_list")), mkRadio("file", T("bat_src_file")), listBox, fileBox);

    const dirBtn = h("button", { type: "button", class: "btn sec", id: "bat-folder-choose" }, T("bat_folder_choose"));
    const dirOut = h("p", { class: "hint", id: "bat-folder-chosen" }, S.outDir ? T("bat_folder_chosen", { path: S.outDir }) : "");
    dirBtn.onclick = () => pickDir((p) => { S.outDir = p; dirOut.textContent = T("bat_folder_chosen", { path: p }); announce(dirOut.textContent); paintActions(); });
    const name = h("input", { type: "text", id: "bat-name", maxlength: "60", autocomplete: "off" });
    name.value = S.name; name.oninput = () => { S.name = name.value; };
    const mt = h("input", { type: "number", id: "bat-max-tokens", min: "16", max: String(LIM.max_tokens), step: "1", inputmode: "numeric", placeholder: String(LIM.default_max_tokens) });
    mt.value = S.maxTokens; mt.oninput = () => { S.maxTokens = mt.value; paintCheck(); };
    const wd = h("input", { type: "number", id: "bat-width", min: "1", max: String(LIM.max_width), step: "1", inputmode: "numeric", "aria-describedby": "bat-width-hint" });
    wd.value = S.width; wd.oninput = () => { S.width = wd.value; paintCheck(); };

    const checkBtn = h("button", { type: "button", class: "btn sec", id: "bat-check" }, T("bat_check"));
    checkBtn.onclick = () => doCheck();
    checkBox = h("div", { id: "bat-check-out", "aria-live": "off" });
    streamBox = h("div", { id: "bat-stream-box" });
    startBtn = h("button", { type: "button", class: "btn", id: "bat-start" }, T("bat_start"));
    startBtn.onclick = () => startRun();
    whyEl = h("p", { class: "hint", id: "bat-why" });
    btnBox = h("div", { class: "bat-row", id: "bat-buttons" });
    liveBox = h("div", { id: "bat-live" });

    const card = h("div", { class: "bat-card", role: "group", "aria-labelledby": "bat-h" }, ...top,
      h("div", { class: "bat-field" }, h("label", { for: "bat-model" }, T("bat_model")), sel),
      srcSet,
      h("div", { class: "bat-row" }, dirBtn), dirOut, h("p", { class: "hint" }, T("bat_folder_hint")),
      h("div", { class: "bat-field" }, h("label", { for: "bat-name" }, T("bat_name")), name),
      h("div", { class: "bat-grid" },
        h("div", { class: "bat-field" }, h("label", { for: "bat-max-tokens" }, T("bat_max_tokens")), mt),
        h("div", { class: "bat-field" }, h("label", { for: "bat-width" }, T("bat_width")), wd, h("div", { class: "hint", id: "bat-width-hint" }, T("bat_width_hint")))),
      streamBox,
      h("div", { class: "bat-row" }, checkBtn), checkBox,
      whyEl, h("div", { class: "bat-row" }, startBtn), btnBox, liveBox);
    root.replaceChildren(card);
    S.sig = "";
    paintStream(); paintCheck(); paintActions(); paintLive();
  }

  function paintSource() {
    const l = document.getElementById("bat-list-box"), f = document.getElementById("bat-file-box");
    if (l) l.hidden = S.source !== "list";
    if (f) f.hidden = S.source !== "file";
  }

  // the layer-streaming block: what runs now, the choice, and what it does not do
  function paintStream() {
    if (!streamBox) return;
    const line = streamLine(S.live);
    const kids = [h("h5", { id: "bat-stream-h" }, T("bat_stream_title")), h("p", { class: "hint", id: "bat-stream-now" }, T(line.key, line.vars))];
    if (S.live && S.live.not) { const p = h("p", { class: "hint bat-note", id: "bat-stream-not" }); p.textContent = S.live.not; kids.push(p); }
    const modeSel = h("select", { id: "bat-stream-mode", "aria-describedby": "bat-stream-hint" },
      h("option", { value: "off" }, T("bat_stream_mode_off")), h("option", { value: "auto" }, T("bat_stream_mode_auto")), h("option", { value: "count" }, T("bat_stream_mode_count")));
    modeSel.value = S.streamMode;
    const n = h("input", { type: "number", id: "bat-stream-n", min: "1", max: "9999", step: "1", inputmode: "numeric", "aria-label": T("bat_stream_n") });
    n.value = S.streamN; n.disabled = S.streamMode !== "count";
    modeSel.onchange = () => { S.streamMode = modeSel.value; S.streamTouched = true; n.disabled = S.streamMode !== "count"; };
    n.oninput = () => { S.streamN = n.value; S.streamTouched = true; };
    const save = h("button", { type: "button", class: "btn sec", id: "bat-stream-save" }, T("bat_stream_save"));
    save.onclick = () => saveStream();
    kids.push(h("div", { class: "bat-field" }, h("label", { for: "bat-stream-mode" }, T("bat_stream_mode")), modeSel),
      h("div", { class: "bat-field" }, h("label", { for: "bat-stream-n" }, T("bat_stream_n")), n),
      h("div", { class: "hint", id: "bat-stream-hint" }, T("bat_stream_hint")), h("div", { class: "bat-row" }, save));
    streamBox.replaceChildren(h("div", { role: "group", "aria-labelledby": "bat-stream-h" }, ...kids));
  }

  async function saveStream() {
    const v = streamSetting(S.streamMode, S.streamN);
    try {
      await api("/settings", { method: "PUT", body: JSON.stringify({ ...SETTINGS, stream_layers: v }) });
      if (typeof loadConfig === "function") await loadConfig();
      S.streamTouched = false;
      announce(T("bat_stream_saved"));
    } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  // the answer of "Check": the count, what was left out, the first ones, the time ceiling and, with layer streaming on, the disk floor
  function paintCheck() {
    if (!checkBox) return;
    const c = S.checked, kids = [];
    if (S.checking) kids.push(h("p", { class: "hint", role: "status" }, T("bat_checking")));
    else if (c && c.err) kids.push(h("p", { class: "bat-err", role: "alert", id: "bat-check-err" }, c.err));
    else if (c) {
      kids.push(h("p", { class: "bat-state", id: "bat-found" }, T("bat_found", { n: c.prompts, width: c.width })));
      if (c.skipped_long || c.skipped_dupes) kids.push(h("p", { class: "hint bat-note" }, T("bat_found_skips", { long: c.skipped_long, dupes: c.skipped_dupes })));
      if (c.capped) kids.push(h("p", { class: "hint bat-note" }, T("bat_found_capped")));
      if (c.sample && c.sample.length) { const pre = h("p", { class: "hint bat-note" }); pre.textContent = T("bat_sample", { text: c.sample.join(" | ") }); kids.push(pre); }
      const est = estimateLine(c);
      if (est) kids.push(h("p", { class: "hint bat-note", id: "bat-est" }, T(est.key, est.vars)));
      for (const f of floorLines(c.stream_floor_seconds)) kids.push(h("p", { class: "hint bat-note bat-floor" }, T(f.key, f.vars)));
      if (c.stream_floor_seconds) kids.push(h("p", { class: "hint bat-note" }, T("bat_floor_note")));
    }
    checkBox.replaceChildren(...kids);
  }

  async function doCheck() {
    const why = whyNotStart({ models: S.models, model: S.model, source: S.source, listCount: splitPrompts(S.text).length, file: S.file, outDir: "x", running: false });
    if (why) { announce(T(why)); return; }
    S.checking = true; S.checked = null; paintCheck();
    try {
      const j = await (await post("/jobs/batch/preview", body())).json();
      S.checked = j; if (j.speed_tok_s != null) S.speed = j.speed_tok_s;
      announce(T("bat_found", { n: j.prompts, width: j.width }));
    } catch (e) { if (!isSession(e)) { S.checked = { err: errText(e) }; announce(S.checked.err); } }
    S.checking = false; paintCheck();
  }

  // Start, Pause, Resume and Cancel and the fields: only while the state changes
  function paintActions() {
    if (!startBtn) return;
    const why = whyNotStart({ models: S.models, model: S.model, source: S.source, listCount: splitPrompts(S.text).length, file: S.file, outDir: S.outDir, running: running() });
    startBtn.setAttribute("aria-disabled", why ? "true" : "false");
    startBtn.hidden = running();
    if (whyEl) whyEl.textContent = why && why !== "bat_why_busy" ? T(why) : "";
    for (const id of ["bat-model", "bat-text", "bat-file-choose", "bat-folder-choose", "bat-name", "bat-max-tokens", "bat-width", "bat-check", "bat-src-list", "bat-src-file"]) { const e = document.getElementById(id); if (e) e.disabled = running(); }
  }

  // ---------------------------------------------------------------------------------------- the live part
  function paintButtons() {
    if (!btnBox) return;
    const v = S.run;
    const kids = [];
    if (isActive(v) && v.status !== "restoring") {
      if (v.status === "paused") { const b = h("button", { type: "button", class: "btn", id: "bat-resume" }, T("bat_resume")); b.onclick = () => control("resume"); kids.push(b); }
      else { const b = h("button", { type: "button", class: "btn sec", id: "bat-pause" }, T("bat_pause")); b.onclick = () => control("pause"); if (v.pause_requested) b.setAttribute("aria-disabled", "true"); kids.push(b); }
      const c = h("button", { type: "button", class: "btn sec", id: "bat-cancel" }, T("bat_cancel")); c.onclick = () => control("cancel"); kids.push(c);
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
    const kids = [h("p", { class: "bat-state", id: "bat-state" }, T(stateKey(v)))];
    if (v.status === "running" && v.pause_requested) kids.push(h("p", { class: "hint", id: "bat-pausing" }, T("bat_pausing")));
    const pr = h("progress", { max: "100", id: "bat-progress", "aria-label": T("bat_progress_aria") }); pr.value = progressPct(v);
    kids.push(pr, h("p", { class: "hint bat-note", id: "bat-count" }, T("bat_progress", { done: v.handled, total: v.total, width: v.width })));
    if (v.tok_s != null) kids.push(h("p", { class: "hint bat-note" }, T("bat_speed", { v: Number(v.tok_s).toFixed(1) })));
    if (isActive(v) && v.eta_s != null && v.status !== "restoring") kids.push(h("p", { class: "hint bat-note", id: "bat-left" }, T("bat_left", { time: fmtDur(v.eta_s) })));
    if (v.stream) kids.push(h("p", { class: "hint bat-note", id: "bat-run-stream" }, T("bat_run_stream")));
    if (v.error) kids.push(h("p", { class: "bat-err", role: "alert", id: "bat-run-err" }, typeof tm === "function" ? tm(v.error) : v.error));
    if (v.file) { const p = h("p", { class: "hint bat-note", id: "bat-out" }); p.textContent = T("bat_file_out", { path: v.file }); kids.push(p); }
    if (v.restore === "failed") kids.push(h("p", { class: "bat-err", role: "alert" }, T("bat_restore_failed", { why: typeof tm === "function" ? tm(v.restore_error || "") : v.restore_error || "" })));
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
      const run = S.run ? await fetchRunById(S.run.id) : await fetchRun();
      if (run) setRun(run);
      if (running() && !S.polling) S.polling = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function startRun() {
    const why = whyNotStart({ models: S.models, model: S.model, source: S.source, listCount: splitPrompts(S.text).length, file: S.file, outDir: S.outDir, running: running() });
    if (why) { announce(T(why)); return; }
    S.err = "";
    const b = Object.assign(body(), { model: S.model, out_dir: S.outDir, name: S.name.trim() });
    try {
      const j = await (await post("/jobs/batch", b)).json();
      S.sig = ""; setRun(j.run);
    } catch (e) { if (!isSession(e)) { S.err = errText(e); announce(S.err); if (liveBox) { liveBox.replaceChildren(h("p", { class: "bat-err", role: "alert", id: "bat-start-err" }, S.err)); S.sig = ""; } } }
  }

  async function control(what) {
    if (!S.run) return;
    try {
      const j = await (await post("/jobs/batch/" + S.run.id + "/" + what, {})).json();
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
    root = document.getElementById("batch-screen");
    const tabBtn = document.getElementById("t-lora");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: everything is painted again from the state (what was typed stays in S); chained after the Customize screen's own
  const prevRelang = window.loraRelang;
  window.loraRelang = function () { if (typeof prevRelang === "function") prevRelang(); if (root && S.models) render(); };
  window.batchRelang = function () { if (root && S.models) render(); };
  init();
})();
