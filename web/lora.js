// Customize (A24-LORASCREEN-1): the screen that teaches a model your style and format with a LoRA adapter, in six steps:
// 1 Goal, 2 Model, 3 Data, 4 Settings, 5 Training, 6 Result. Everything runs in the server (`/api/lora/*`, loopback owner only; the trainer is
// `src/native/lora_*.rs`): this file is only the page. The contract is the list of /api/lora routes in docs/LORA-TRAINING.md. LoRA teaches STYLE and FORMAT, not facts:
// the page says so before anything else (for facts the document search is better), and it says plainly when a run would take days.
// The pure logic (file kinds, the words of a warning, the advanced-field validation, the verdict, the curve geometry, why Start is off, what to
// announce) is at the top and is exported for `tools/lora-screen.test.js`; the DOM part starts after the `module.exports` guard.
// Accessibility: real buttons and native inputs; the steps are an ordered list of buttons (`aria-current="step"`); a verdict is always WORDS (a level
// word plus a sentence), never only a colour; progress goes through announce() only when the state changes, the epoch changes or each 10 percent
// is crossed (never on every poll); the live numbers are rebuilt without moving the keyboard focus (the buttons are a separate block); the loss
// curve is a decorative SVG (aria-hidden) with the same facts as a text summary; no <section> inside the screen (the page CSS hides it); the page is
// built with h() and textContent only (never HTML strings). Polling stops when the tab is not the one shown.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const STEPS = ["goal", "model", "data", "settings", "training", "result"];
  const GOALS = ["format", "tone", "task"];
  const MODES = ["fast", "balanced", "quality"];
  const LEVELS = ["ok", "slow", "hopeless", "no"];
  const STATES = ["idle", "running", "paused", "done", "failed", "cancelled"];
  const MAX_FILE = 25 * 1024 * 1024; // the browser sends the TEXT of the file: refuse a huge one here, the server limits again
  // the advanced fields: [key, min, max, integer?]; an empty field means "use the setting of the chosen mode"
  const ADV = [["rank", 1, 256, true], ["alpha", 0.1, 1024, false], ["lr", 0.000001, 0.1, false], ["epochs", 1, 50, true], ["early_stop", 0, 20, true], ["ctx", 32, 8192, true], ["seed", 0, 4294967295, true]];

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));
  const num = (x) => { const n = Number(x); return isFinite(n) ? n : 0; };
  function fmtNum(x, d) { const n = num(x); const p = Math.pow(10, d == null ? 1 : d); return n >= 100 ? String(Math.round(n)) : String(Math.round(n * p) / p); }
  function fmtLoss(x) { return num(x).toFixed(2); }
  function fmtMb(mb) { const n = num(mb); return n >= 1024 ? (n / 1024).toFixed(1) + " GB" : Math.round(n) + " MB"; }
  function fmtBytes(b) { const n = num(b); return n >= 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(n / 1024)) + " KB"; }
  // a time in words that need little translation: 45 s, 12 min, 3 h 20 min, 4 days
  function fmtDur(sec, t) {
    const s = Math.max(0, Math.round(num(sec)));
    if (s < 90) return sub(t("cust_dur_s"), { n: s });
    const m = Math.round(s / 60);
    if (m < 90) return sub(t("cust_dur_min"), { n: m });
    if (s < 48 * 3600) { const h = Math.floor(m / 60); return m - h * 60 === 0 ? sub(t("cust_dur_h"), { h }) : sub(t("cust_dur_hm"), { h, m: m - h * 60 }); }
    return sub(t("cust_dur_days"), { n: Math.round(s / 86400) });
  }
  // the day an adapter was made: the server sends seconds since 1970 (a text such as 2026-12-18T10:00:00Z is accepted too)
  function dayOf(x) {
    if (x == null || x === "" || x === 0) return "-";
    const n = Number(x);
    if (!isFinite(n)) return String(x).slice(0, 10);
    const d = new Date(n * 1000);
    return isFinite(d.getTime()) ? d.toISOString().slice(0, 10) : "-";
  }
  // which epoch is inside an adapter: kept_epoch 0 = the last state (no validation examples); "" = an adapter that does not say
  function keptText(a, t) {
    if (!a || a.kept_epoch == null) return "";
    return num(a.kept_epoch) > 0 ? sub(t("cust_ad_kept"), { kept: num(a.kept_epoch), run: num(a.epochs_run) }) : t("cust_ad_kept_last");
  }
  const baseName = (p) => String(p || "").split(/[\\/]/).pop();
  const isLive = (st) => !!st && (st.state === "running" || st.state === "paused");

  // the kind the server wants, from the name of a file ("" = not one we read)
  function kindFromName(name) {
    const m = /\.([a-z0-9]+)$/i.exec(String(name || ""));
    const e = m ? m[1].toLowerCase() : "";
    if (e === "jsonl" || e === "json" || e === "ndjson") return "jsonl";
    if (e === "csv" || e === "tsv") return "csv";
    if (e === "txt" || e === "text" || e === "md") return "text";
    return "";
  }

  // function-calling data (a44): does a JSONL carry `tools` (OpenAI shape) or `<tool_call>` turns with a `tools` list (Hermes / ShareGPT shape)? Looks at
  // the first lines only; the server decides what is usable and counts the lines it skips.
  function hasTools(text) {
    let seen = 0;
    for (const line of String(text == null ? "" : text).split("\n")) {
      const l = line.trim();
      if (!l) continue;
      if (++seen > 40) break;
      if (l.charAt(0) !== "{") continue;
      try { const o = JSON.parse(l); if (o && typeof o === "object" && o.tools != null) return true; } catch (e) { /* a line that is not JSON: the server counts it */ }
    }
    return false;
  }

  // the models list: [{id, name, ok, why_key?, size_bytes?}] -> rows; the smallest supported one is the recommended start when sizes are known
  function modelRows(models, t) {
    const list = (Array.isArray(models) ? models : []).map((m) => ({ id: String(m.id), name: m.name || String(m.id), ok: m.ok !== false, why: m.ok !== false ? "" : (m.why_key && t(m.why_key) !== m.why_key ? t(m.why_key) : t("cust_why_generic")), size: m.size_bytes != null ? num(m.size_bytes) : null, rec: false }));
    const sized = list.filter((r) => r.ok && r.size != null && r.size > 0);
    if (sized.length > 1) sized.reduce((a, b) => (b.size < a.size ? b : a)).rec = true;
    return list;
  }

  // a warning of the preview as a sentence: the server's key when we have it, else a generic one per code
  function warningText(w, t) {
    const vars = (w && w.vars) || {};
    if (w && w.text_key && t(w.text_key) !== w.text_key) return sub(t(w.text_key), vars);
    const key = "cust_warn_" + String((w && w.code) || "other");
    return t(key) !== key ? sub(t(key), vars) : sub(t("cust_warn_other"), { code: (w && w.code) || "?" });
  }
  function previewView(p, t) {
    if (!p) return null;
    const sample = (Array.isArray(p.sample) ? p.sample : []).slice(0, 5).map((s) => ({ prompt: clip(s.prompt, 300), answer: clip(s.answer, 300) }));
    return {
      counts: sub(t("cust_prev_counts"), { examples: num(p.examples), tokens: num(p.tokens), train: num(p.train), valid: num(p.valid) }),
      warnings: (Array.isArray(p.warnings) ? p.warnings : []).map((w) => warningText(w, t)),
      sample,
      empty: num(p.examples) <= 0,
    };
  }
  function clip(s, n) { s = String(s == null ? "" : s); return s.length > n ? s.slice(0, n) + "..." : s; }

  // the advanced fields: raw = {key: string}; -> {values: {key: number}, errors: {key: "range"|"int"|"number"}}
  function validateAdvanced(raw) {
    const values = {}, errors = {};
    for (const [k, min, max, int] of ADV) {
      const s = String((raw && raw[k]) == null ? "" : raw[k]).trim();
      if (s === "") continue;
      const n = Number(s);
      if (!isFinite(n)) { errors[k] = "number"; continue; }
      if (int && Math.floor(n) !== n) { errors[k] = "int"; continue; }
      if (n < min || n > max) { errors[k] = "range"; continue; }
      values[k] = n;
    }
    return { values, errors };
  }
  function advRange(k) { const a = ADV.find((x) => x[0] === k); return a ? { min: a[1], max: a[2] } : { min: 0, max: 0 }; }
  function advErrorText(k, kind, t) {
    const r = advRange(k);
    return sub(t(kind === "range" ? "cust_adv_err_range" : kind === "int" ? "cust_adv_err_int" : "cust_adv_err_number"), { name: t("cust_adv_" + k), min: r.min, max: r.max });
  }

  // the estimate in words: {level, word, text, line, time, mem, free, tight, proposal}
  function estimateView(est, t) {
    if (!est) return null;
    const v = est.verdict || {};
    const level = LEVELS.includes(v.level) ? v.level : "no";
    const time = fmtDur(est.seconds, t), mem = fmtMb(est.mem_mb), free = fmtMb(est.free_mb);
    const vars = Object.assign({ time, mem, free }, v.vars || {});
    const key = v.text_key && t(v.text_key) !== v.text_key ? v.text_key : "cust_verdict_" + level;
    return {
      level, word: t("cust_level_" + level), text: sub(t(key), vars),
      line: sub(t("cust_est_line"), { time, mem, free }), time, mem, free,
      tight: num(est.free_mb) > 0 && num(est.mem_mb) > num(est.free_mb) * 0.9,
      proposal: est.ctx_proposal != null && num(est.ctx_proposal) > 0 ? num(est.ctx_proposal) : 0,
    };
  }

  // why "Start training" is off ("" = it can start); st = {busyOther, live, model, data, adv(errors), name, est(view), ack, estimating}
  function whyNotStart(st) {
    if (st.live) return "cust_why_running";
    if (st.busyOther) return "cust_why_busy";
    if (!st.model) return "cust_why_model";
    if (!st.data || st.data.empty) return "cust_why_data";
    if (st.advErrors && Object.keys(st.advErrors).length) return "cust_why_adv";
    if (!String(st.name || "").trim()) return "cust_why_name";
    if (st.estimating || !st.est) return "cust_why_estimating";
    if (st.est.level === "no") return "cust_why_no";
    if (st.est.level === "hopeless" && !st.ack) return "cust_why_ack";
    return "";
  }

  // the loss curve as polyline points inside a W x H box (y up is smaller loss); null values are skipped
  function curveModel(curve, steps, W, H) {
    const pts = (Array.isArray(curve) ? curve : []).filter((p) => p && isFinite(Number(p.step)) && isFinite(Number(p.train)));
    if (!pts.length) return { train: "", valid: "", n: 0, ymax: 0, xmax: 0 };
    let ymax = 0;
    for (const p of pts) { ymax = Math.max(ymax, num(p.train)); if (p.valid != null && isFinite(Number(p.valid))) ymax = Math.max(ymax, num(p.valid)); }
    if (ymax <= 0) ymax = 1;
    const lastStep = num(pts[pts.length - 1].step);
    const xmax = Math.max(num(steps), lastStep, 1);
    const X = (s) => (num(s) / xmax) * W, Y = (v) => H - (num(v) / ymax) * H;
    const f = (n) => String(Math.round(n * 10) / 10);
    const train = pts.map((p) => f(X(p.step)) + "," + f(Y(p.train))).join(" ");
    const valid = pts.filter((p) => p.valid != null && isFinite(Number(p.valid))).map((p) => f(X(p.step)) + "," + f(Y(p.valid))).join(" ");
    return { train, valid, n: pts.length, ymax, xmax };
  }
  // the validation loss went up while the training loss kept going down: the model is memorising the examples
  function overfitting(curve) {
    const v = (Array.isArray(curve) ? curve : []).filter((p) => p && p.valid != null && isFinite(Number(p.valid)) && isFinite(Number(p.train)));
    if (v.length < 3) return false;
    let best = v[0];
    for (const p of v) if (num(p.valid) < num(best.valid)) best = p;
    const last = v[v.length - 1];
    return last !== best && num(last.valid) > num(best.valid) * 1.1 && num(last.train) < num(best.train);
  }
  // the curve as one text for a screen reader (and for everybody)
  function curveSummary(s, t) {
    const c = (s && Array.isArray(s.curve) ? s.curve : []).filter((p) => p && isFinite(Number(p.train)));
    if (!c.length) return t("cust_curve_none");
    const first = c[0], last = c[c.length - 1];
    let out = sub(t("cust_curve_train"), { first: fmtLoss(first.train), last: fmtLoss(last.train), step: num(last.step) });
    const v = c.filter((p) => p.valid != null && isFinite(Number(p.valid)));
    out += " " + (v.length ? sub(t("cust_curve_valid"), { last: fmtLoss(v[v.length - 1].valid) }) : t("cust_curve_novalid"));
    // the version of the best epoch is the one that is saved: say so instead of asking the person to stop
    if (overfitting(s.curve)) out += " " + (num(s.best_epoch) > 0 ? sub(t("cust_curve_overfit_best"), { epoch: num(s.best_epoch) }) : t("cust_curve_overfit"));
    return out;
  }

  // the status in words: {state, headline, pct, lines[], error}
  function statusView(s, t, tmf) {
    const state = s && STATES.includes(s.state) ? s.state : "idle";
    const steps = num(s && s.steps), step = num(s && s.step);
    // an early stop ends before the last step
    const pct = state === "done" ? 100 : steps > 0 ? Math.max(0, Math.min(100, Math.round((step / steps) * 100))) : 0;
    const lines = [];
    if (state === "running" || state === "paused") {
      lines.push(sub(t("cust_st_progress"), { step, steps, epoch: num(s.epoch), epochs: num(s.epochs), pct }));
      if (s.tokens_per_s != null) lines.push(sub(t("cust_st_speed"), { tps: fmtNum(s.tokens_per_s) }));
      if (state === "running" && s.eta_s != null) lines.push(sub(t("cust_st_eta"), { time: fmtDur(s.eta_s, t) }));
      if (s.mem_mb != null) lines.push(sub(t("cust_st_mem"), { mem: fmtMb(s.mem_mb) }));
    }
    if (s && s.loss_train != null) lines.push(sub(t("cust_st_loss"), { train: fmtLoss(s.loss_train), valid: s.loss_valid != null ? fmtLoss(s.loss_valid) : "-" }));
    if ((state === "running" || state === "paused") && num(s.best_epoch) > 0 && s.best_loss != null) lines.push(sub(t("cust_st_best"), { epoch: num(s.best_epoch), loss: fmtLoss(s.best_loss) }));
    if (state === "done" && s.kept_epoch != null) {
      lines.push(num(s.kept_epoch) > 0 ? sub(t("cust_st_kept"), { epoch: num(s.kept_epoch), run: num(s.epochs_run) }) : t("cust_st_kept_last"));
      if (s.stopped_early) lines.push(sub(t("cust_st_stopped_early"), { run: num(s.epochs_run) }));
    }
    return { state, headline: t("cust_st_" + state), pct, lines, error: s && s.error ? (tmf ? tmf(s.error) : s.error) : "" };
  }

  // what to announce when the status moves from prev to next ("" = nothing; a plain poll with no change says nothing)
  function announceFor(prev, next, t, tmf) {
    const p = prev && STATES.includes(prev.state) ? prev.state : "idle", n = next && STATES.includes(next.state) ? next.state : "idle";
    if (p !== n) {
      if (n === "failed") return t("cust_st_failed") + (next.error ? " " + (tmf ? tmf(next.error) : next.error) : "");
      if (n === "running") return t(p === "paused" ? "cust_ann_resumed" : "cust_ann_started");
      if (n === "idle") return "";
      return t("cust_ann_" + n);
    }
    if (n === "running") {
      if (num(prev.epoch) !== num(next.epoch) && num(next.epoch) > 0) return sub(t("cust_ann_epoch"), { epoch: num(next.epoch), epochs: num(next.epochs) });
      const b = (s) => (num(s.steps) > 0 ? Math.floor((num(s.step) / num(s.steps)) * 10) : 0);
      if (b(next) > b(prev)) return sub(t("cust_ann_pct"), { pct: b(next) * 10 });
    }
    return "";
  }

  // the Next button of a step is on only when the step has what it needs
  function stepReady(n, st) {
    if (n === 2) return !!st.model;
    if (n === 3) return !!(st.data && !st.data.empty);
    return true;
  }
  // can the person jump to step n by its button?
  function reachable(n, st) {
    if (n <= 2) return true;
    if (n === 3) return !!st.model;
    if (n === 4) return !!st.model && !!(st.data && !st.data.empty);
    if (n === 5) return !!st.live || !!st.started || st.state === "done" || st.state === "failed" || st.state === "cancelled" || st.checkpoints > 0;
    return !!st.adapters || st.state === "done";
  }

  // the error of a failed call: the server answers {error, code}; a code with a text of ours is shown in the language of the page
  function errorView(e, t, tmf) {
    const raw = e && e.message ? String(e.message) : "";
    let o = null;
    try { o = JSON.parse(raw); } catch (x) { o = null; }
    // a text with {0} needs the arguments: tm() (tmf) fills them from the coded object
    if (o && o.code && t(o.code) !== o.code) return tmf && Array.isArray(o.args) && o.args.length ? tmf(raw) : t(o.code);
    const msg = o && o.error ? String(o.error) : raw;
    return (tmf ? tmf(msg) : msg) || t("cust_err_generic");
  }

  // ---- the guided example (Brasilia): every row is an interface text, so each language trains in its own words
  const EX_ASK = 24, EX_CITY = 6, EX_OTHER = 10;
  // the settings that make a few dozen rows stick on a small model (the balanced mode alone is too gentle for so little data); shown in Advanced
  const EX_ADV = { epochs: "5", lr: "0.0005" };
  function exampleRows(t) {
    const rows = [];
    for (let i = 1; i <= EX_ASK; i++) rows.push({ prompt: t("lora_ex_q" + i), completion: t("lora_ex_answer") });
    // contrast rows: look-alike questions with a different answer, so the small model learns where the new fact ends
    for (let i = 1; i <= EX_CITY; i++) rows.push({ prompt: t("lora_ex_cq" + i), completion: t("lora_ex_city_answer") });
    for (let i = 1; i <= EX_OTHER; i++) rows.push({ prompt: t("lora_ex_oq" + i), completion: t("lora_ex_oa" + i) });
    return rows;
  }
  const exampleJsonl = (t) => exampleRows(t).map((r) => JSON.stringify(r)).join("\n") + "\n";

  // ---- "Join into one file": what the server says would be written (POST /lora/join/plan), as lines of text
  function joinPlanView(p, t) {
    if (!p) return null;
    const l = p.licence || {}, lines = [sub(t("cust_join_plan"), { output: p.output, size: fmtMb(num(p.output_bytes) / 1048576), now: fmtMb(num(p.input_bytes) / 1048576) })];
    if (p.lossy) lines.push(t("cust_join_lossy"));
    lines.push(l.license ? sub(t("cust_join_licence"), { license: l.license }) : t("cust_join_licence_unknown"));
    return { fits: p.fits !== false, lines, space: p.fits === false ? sub(t("cust_join_space"), { need: fmtMb(num(p.need_bytes) / 1048576), free: fmtMb(num(p.free_bytes) / 1048576) }) : "", catalogId: l.catalog_id || "" };
  }
  // the job (GET /lora/join/status): the errors and the warnings are the coded texts of the server
  function joinStatusView(s, t, tmf) {
    const st = s && s.state, say = (m) => (tmf ? tmf(m) : String(m));
    if (!st || st === "idle") return null;
    if (st === "running") {
      const pct = num(s.total) > 0 ? Math.min(100, Math.floor(num(s.done) * 100 / num(s.total))) : 0;
      return { state: st, pct, line: s.phase === "hashing" ? t("cust_join_hashing") : sub(t("cust_join_writing"), { output: s.output, pct }), warnings: [] };
    }
    if (st === "done") {
      return { state: st, pct: 100, line: sub(t("cust_join_done"), { output: s.output }), kept: sub(t("cust_join_kept"), { pct: Math.round(num(s.kept) * 100), noise: Math.round(num(s.noise) * 100) }), warnings: (s.warnings || []).map(say) };
    }
    return { state: st, pct: 0, line: st === "failed" ? sub(t("cust_join_failed"), { e: say(s.error || "") }) : t("cust_join_cancelled"), warnings: [] };
  }

  const Logic = { joinPlanView, joinStatusView, exampleRows, exampleJsonl, EX_ADV, STEPS, GOALS, MODES, LEVELS, STATES, ADV, MAX_FILE, sub, fmtNum, fmtMb, fmtBytes, fmtDur, fmtLoss, baseName, isLive, kindFromName, hasTools, modelRows, warningText, previewView, dayOf, keptText, validateAdvanced, advErrorText, estimateView, whyNotStart, curveModel, overfitting, curveSummary, statusView, announceFor, stepReady, reachable, errorView, clip };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const POLL_MS = 1500, EST_DELAY_MS = 350;
  const S = {
    step: 1, goal: "format", models: null, model: "", file: null, chats: null, chatPick: new Set(), data: null, dataBusy: false, dataErr: "",
    mode: "balanced", adv: {}, advOpen: false, est: null, estErr: "", estBusy: false, estSeq: 0, ack: false, name: "", started: false,
    toolsFound: false, status: null, statusErr: "", checkpoints: [], adapters: null, activeId: null, actErr: "", busy: false, confirm: "", exportAsk: null,
    example: false, guideOpen: false, join: null, joinSt: null, cmp: {}, sigs: {}, timers: { est: 0, poll: 0 }, polling: false,
  };
  let root = null, boxes = {};

  const T = (k, o) => sub(t(k), o);
  const tmf = (m) => (typeof tm === "function" ? tm(m) : String(m));
  const errText = (e) => errorView(e, t, tmf);
  const isSession = (e) => !!e && e.name === "SessionError";
  const isOpen = () => { const s = document.getElementById("s-lora"); return !s || !s.classList || s.classList.contains("on"); };
  const chatBusy = () => typeof BUSY !== "undefined" && !!BUSY;
  const live = () => isLive(S.status);
  const svgEl = (tag, attrs) => { const e = document.createElementNS("http://www.w3.org/2000/svg", tag); for (const k of Object.keys(attrs || {})) e.setAttribute(k, attrs[k]); return e; };

  function injectCss() {
    if (document.getElementById("cust-css")) return;
    document.head.append(h("style", { id: "cust-css" }, `
      #cust-screen .cust-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:12px; }
      #cust-screen .cust-card h3 { margin:0 0 6px; }
      #cust-screen .cust-card.warn { background:var(--warn); border-color:var(--warn-line); }
      #cust-screen ol.cust-steps { list-style:none; display:flex; flex-wrap:wrap; gap:6px; margin:0; padding:0; }
      #cust-screen ol.cust-steps button[aria-current=step] { font-weight:700; outline:2px solid var(--accent, currentColor); outline-offset:1px; }
      #cust-screen ol.cust-steps button[aria-disabled=true] { opacity:.6; }
      #cust-screen fieldset { border:1px solid var(--line); border-radius:8px; margin:8px 0 0; padding:8px 12px; }
      #cust-screen .cust-opt { display:flex; align-items:flex-start; gap:8px; padding:6px 0; }
      #cust-screen .cust-opt.off { opacity:.7; }
      #cust-screen .cust-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
      #cust-screen .cust-err { color:var(--err); overflow-wrap:anywhere; }
      #cust-screen .cust-lvl { font-weight:700; }
      #cust-screen .cust-lvl.bad { color:var(--err); }
      #cust-screen ul.cust-list { list-style:none; margin:6px 0 0; padding:0; }
      #cust-screen ol.cust-guide li { margin:6px 0; }
      #cust-screen #cust-ex-body { margin-bottom:16px; }
      #cust-screen ul.cust-list li { padding:6px 0; border-top:1px solid var(--line); overflow-wrap:anywhere; }
      #cust-screen ul.cust-list li:first-child { border-top:0; }
      #cust-screen .cust-ex { white-space:pre-wrap; overflow-wrap:anywhere; margin:2px 0; }
      #cust-screen progress { width:min(420px, 100%); height:14px; }
      #cust-screen .cust-curve { width:100%; max-width:520px; height:auto; border:1px solid var(--line); border-radius:6px; background:var(--card); }
      #cust-screen .cust-field { display:flex; flex-direction:column; gap:2px; min-width:8em; }
      #cust-screen .cust-fields { display:grid; grid-template-columns:repeat(auto-fit,minmax(12rem,1fr)); gap:0 16px; }
      #cust-screen .cust-fields > .cust-field { display:grid; grid-template-rows:subgrid; grid-row:span 4; row-gap:4px; margin-top:12px; min-width:0; }
      #cust-screen .cust-fields > .cust-field > label { align-self:end; margin:0; }
      #cust-screen .cust-fields > .cust-field > input { width:100%; box-sizing:border-box; }
      #cust-screen textarea, #cust-screen input[type=text] { max-width:100%; }
      #cust-screen code { direction:ltr; unicode-bidi:isolate; }
      @media (max-width:600px) { #cust-screen .cust-row .btn { flex:1 1 100%; } #cust-screen ol.cust-steps { flex-direction:column; } #cust-screen ol.cust-steps button { width:100%; text-align:start; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- blocks
  function setBlock(name, sig, build) {
    if (!boxes[name] || S.sigs[name] === sig) return;
    S.sigs[name] = sig;
    const box = boxes[name], ae = typeof document !== "undefined" ? document.activeElement : null;
    const had = !!(ae && ae.id && box.contains && box.contains(ae));
    box.replaceChildren(...build());
    if (had) focusId(ae.id);
  }
  function focusId(id) { const e = document.getElementById(id); if (e && e.focus) e.focus(); }
  const sig = (v) => JSON.stringify(v);
  const btn = (id, key, cls, on, o) => {
    const b = h("button", { type: "button", class: "btn" + (cls ? " " + cls : ""), id }, T(key, o));
    if (on) b.onclick = on;
    return b;
  };

  // ---- the step list
  function stNow() { return { model: S.model, data: S.data ? { empty: num(S.data.examples) <= 0 } : null, live: live(), started: S.started, state: S.status && S.status.state, checkpoints: S.checkpoints.length, adapters: S.adapters && S.adapters.length }; }
  function goStep(n) {
    if (n < 1 || n > 6 || !reachable(n, stNow())) return;
    S.step = n; S.confirm = ""; S.exportAsk = null; S.actErr = "";
    buildPanel(); paintNav(); announce(T("cust_ann_step", { n, name: T("cust_step_" + STEPS[n - 1]) }));
    if (n === 4) scheduleEstimate(true);
    if (n === 5) { fetchStatus().then(pollStatus); loadCheckpoints(); }
    if (n === 6) { loadAdapters(); fetchJoin(); }
  }
  function paintNav() {
    const st = stNow();
    setBlock("nav", sig([S.step, STEPS.map((_, i) => reachable(i + 1, st))]), () => {
      const ol = h("ol", { class: "cust-steps", id: "cust-steps", "aria-label": T("cust_steps_aria") });
      STEPS.forEach((k, i) => {
        const n = i + 1, ok = reachable(n, st);
        const b = h("button", { type: "button", class: "btn sec sm", id: "cust-step-" + n }, n + ". " + T("cust_step_" + k));
        if (n === S.step) b.setAttribute("aria-current", "step");
        if (!ok) b.setAttribute("aria-disabled", "true");
        b.onclick = () => goStep(n);
        ol.append(h("li", {}, b));
      });
      return [ol];
    });
  }

  // ---- the guided example, above the steps (it stays open while the person goes through them)
  function paintGuide() {
    setBlock("guide", sig([S.guideOpen, live(), S.dataBusy]), () => {
      const open = btn("cust-ex-toggle", S.guideOpen ? "lora_ex_close" : "lora_ex_open", "sec", () => { S.guideOpen = !S.guideOpen; paintGuide(); });
      open.setAttribute("aria-expanded", S.guideOpen ? "true" : "false"); open.setAttribute("aria-controls", "cust-ex-body");
      const body = h("div", { id: "cust-ex-body" });
      if (S.guideOpen) {
        const ol = h("ol", { class: "cust-guide", "aria-label": T("lora_ex_steps_aria") });
        for (let i = 1; i <= 5; i++) ol.append(h("li", {}, T("lora_ex_s" + i)));
        const make = btn("cust-ex-create", "lora_ex_create", "", onExample);
        if (live() || S.dataBusy) make.setAttribute("aria-disabled", "true");
        body.append(h("div", { class: "cust-card", role: "group", "aria-labelledby": "cust-ex-h" }, h("h3", { id: "cust-ex-h" }, T("lora_ex_title")),
          h("p", {}, T("lora_ex_what")), h("p", {}, T("lora_ex_goal")), ol, h("div", { class: "cust-row" }, make),
          h("h4", {}, T("lora_ex_notes_h")), h("ul", {}, ...["repeat", "contrast", "learn", "distance", "lang", "few"].map((n) => h("li", {}, T("lora_ex_n_" + n)))),
          h("h4", {}, T("lora_ex_own_h")), h("p", {}, T("lora_ex_own"))));
      }
      return [h("div", { class: "cust-row" }, open), body];
    });
  }
  async function onExample() {
    if (live() || S.dataBusy) return;
    S.example = true; S.goal = "task"; S.mode = "balanced"; S.adv = Object.assign({}, EX_ADV); S.advOpen = true; S.gpu = false;
    S.name = T("lora_ex_name"); S.file = { name: T("lora_ex_file"), kind: "jsonl" }; S.chats = null; S.cmp = {};
    await doPreview({ kind: "jsonl", name: S.file.name, text: exampleJsonl(t) });
    if (!S.data) return;
    const n = num(S.data.examples);
    goStep(S.model ? 3 : 2);
    announce(T("lora_ex_created", { n }));
    focusId("cust-h");
  }
  // the person brings their own data after the example: the example's settings do not stay behind
  function leaveExample() { if (!S.example) return; S.example = false; S.adv = {}; S.advOpen = false; S.name = ""; S.cmp = {}; }

  // ---- the panel: built once per step (the inputs keep the keyboard focus while the numbers around them change)
  function buildPanel() {
    S.sigs = { nav: S.sigs.nav, guide: S.sigs.guide };
    const p = h("div", { class: "cust-card", role: "group", "aria-labelledby": "cust-h", id: "cust-panel" });
    boxes.panel.replaceChildren(p);
    const title = h("h3", { id: "cust-h", tabindex: "-1" }, T("cust_step_n", { n: S.step, name: T("cust_step_" + STEPS[S.step - 1]) }));
    p.append(title);
    const body = h("div", { id: "cust-body" });
    p.append(body);
    boxes = { guide: boxes.guide, nav: boxes.nav, panel: boxes.panel };
    const mk = (name) => { const d = h("div", { id: "cust-b-" + name }); boxes[name] = d; body.append(d); return d; };
    if (S.step === 1) { mk("goal"); paintGoal(); }
    if (S.step === 2) { mk("models"); paintModels(); }
    if (S.step === 3) { mk("data"); paintData(); }
    if (S.step === 4) { mk("mode"); mk("est"); mk("adv"); mk("name"); paintMode(); paintEst(); paintAdv(); paintName(); }
    if (S.step === 5) { mk("ctl"); mk("live"); mk("ckpt"); mk("cmp5"); paintCtl(); paintLive(); paintCkpt(); paintCmp("cmp5"); }
    if (S.step === 6) { mk("res"); mk("join"); mk("joinst"); mk("cmp6"); paintResult(); paintJoin(); paintJoinStatus(); }
    const foot = h("div", { id: "cust-b-foot" }); boxes.foot = foot; p.append(foot);
    paintFoot();
  }
  function paintFoot() {
    const why = S.step === 4 ? whyKey() : "";
    setBlock("foot", sig([S.step, why, S.busy, S.step === 4 && S.actErr, stepReady(S.step, { model: S.model, data: S.data ? { empty: num(S.data.examples) <= 0 } : null }), live(), S.started, S.status && S.status.state]), () => {
      const row = h("div", { class: "cust-row" });
      if (S.step > 1) row.append(btn("cust-back", "cust_back", "sec", () => goStep(S.step - 1)));
      const kids = [row];
      if (S.step < 4) {
        const nx = btn("cust-next", "cust_next", "", () => { if (stepReady(S.step, { model: S.model, data: S.data ? { empty: num(S.data.examples) <= 0 } : null })) goStep(S.step + 1); });
        const ready = stepReady(S.step, { model: S.model, data: S.data ? { empty: num(S.data.examples) <= 0 } : null });
        if (!ready) nx.setAttribute("aria-disabled", "true");
        row.append(nx);
        if (!ready) kids.push(h("p", { class: "hint", id: "cust-next-why" }, T(S.step === 2 ? "cust_why_model" : "cust_why_data")));
      } else if (S.step === 4) {
        const st = btn("cust-start", "cust_start", "", onStart);
        if (why || S.busy) st.setAttribute("aria-disabled", "true");
        st.setAttribute("aria-describedby", "cust-why");
        row.append(st);
        kids.push(h("p", { class: "hint", id: "cust-why" }, why ? T(why) : ""));
        if (S.actErr) kids.push(h("p", { class: "cust-err", id: "cust-act-err", role: "alert" }, S.actErr));
      } else if (S.step === 5) {
        const done = S.status && (S.status.state === "done");
        if (done || S.adapters && S.adapters.length) row.append(btn("cust-next", "cust_see_result", "", () => goStep(6)));
      } else {
        row.append(btn("cust-again", "cust_again", "sec", () => { leaveExample(); S.step = 1; S.data = null; S.file = null; S.est = null; S.started = false; S.ack = false; S.confirm = ""; buildPanel(); paintNav(); }));
      }
      return kids;
    });
  }

  // ---- step 1: goal
  function paintGoal() {
    setBlock("goal", sig([S.goal]), () => {
      const fs = h("fieldset", { id: "cust-goals" }, h("legend", {}, T("cust_goal_q")));
      for (const g of GOALS) {
        const r = h("input", { type: "radio", name: "cust-goal", id: "cust-goal-" + g, value: g }); r.checked = S.goal === g;
        r.onchange = () => { S.goal = g; const n = document.getElementById("cust-goal-need"); if (n) n.textContent = T("cust_goal_" + g + "_need"); };
        fs.append(h("div", { class: "cust-opt" }, r, h("label", { for: "cust-goal-" + g }, h("strong", {}, T("cust_goal_" + g)), " ", T("cust_goal_" + g + "_d"))));
      }
      return [
        h("p", { id: "cust-intro" }, T("cust_intro")),
        h("div", { class: "cust-card warn", role: "group", "aria-labelledby": "cust-honest-h", id: "cust-honest" }, h("strong", { id: "cust-honest-h" }, T("cust_honest_h")), h("p", {}, T("cust_honest_style")), h("p", {}, T("cust_honest_facts")), h("p", {}, T("cust_honest_small"))),
        fs, h("p", { class: "hint", id: "cust-goal-need" }, T("cust_goal_" + S.goal + "_need")),
      ];
    });
  }

  // ---- step 2: model
  function paintModels() {
    setBlock("models", sig([S.models, S.model]), () => {
      if (S.models == null) return [h("p", { class: "hint", id: "cust-models-wait" }, T("cust_models_wait"))];
      const rows = modelRows(S.models, t);
      if (!rows.length) return [h("p", { class: "hint", id: "cust-models-none" }, T("cust_models_none"))];
      const fs = h("fieldset", { id: "cust-models" }, h("legend", {}, T("cust_model_q")));
      for (const r of rows) {
        const id = "cust-model-" + r.id.replace(/[^A-Za-z0-9_-]/g, "_");
        const inp = h("input", { type: "radio", name: "cust-model", id, value: r.id });
        inp.checked = S.model === r.id;
        if (!r.ok) { inp.disabled = true; inp.setAttribute("aria-describedby", id + "-why"); }
        inp.onchange = () => { S.model = r.id; S.est = null; paintNav(); paintFoot(); };
        fs.append(h("div", { class: "cust-opt" + (r.ok ? "" : " off") }, inp, h("label", { for: id }, h("strong", {}, r.name), r.rec ? " " + T("cust_recommended") : ""),
          r.ok ? null : h("span", { class: "hint", id: id + "-why" }, T("cust_unsupported") + " " + r.why)));
      }
      return [fs, h("p", { class: "hint" }, T("cust_model_note"))];
    });
  }
  async function loadModels() {
    try { S.models = await (await api("/lora/models")).json(); } catch (e) { if (!isSession(e)) { S.models = []; S.actErr = errText(e); } }
    if (S.step === 2) paintModels();
  }

  // ---- step 3: data
  function paintData() {
    const dv = previewView(S.data, t);
    setBlock("data", sig([S.file && S.file.name, S.chats, [...S.chatPick], S.data, S.dataBusy, S.dataErr, S.toolsFound]), () => {
      const kids = [h("p", {}, T("cust_data_intro")), h("p", { class: "hint" }, T("cust_data_formats")), h("p", { class: "hint", id: "cust-data-tools-hint" }, T("cust_data_tools"))];
      const fi = h("input", { type: "file", id: "cust-file", accept: ".jsonl,.json,.ndjson,.csv,.tsv,.txt,.md" });
      fi.onchange = () => onFile(fi);
      kids.push(h("div", { class: "cust-row" }, h("label", { for: "cust-file" }, T("cust_data_file")), fi, btn("cust-chats-btn", "cust_data_chats", "sec", onChats)));
      if (S.file) kids.push(h("p", { class: "hint", id: "cust-file-name" }, T("cust_data_selected", { name: S.file.name })));
      if (S.file && S.toolsFound && S.data) kids.push(h("p", { class: "hint", id: "cust-data-tools-found" }, T("cust_data_tools_found")));
      kids.push(h("p", { class: "hint" }, T("cust_data_local")));
      if (S.chats) {
        if (!S.chats.length) kids.push(h("p", { class: "hint", id: "cust-chats-none" }, T("cust_chats_none")));
        else {
          const fs = h("fieldset", { id: "cust-chats" }, h("legend", {}, T("cust_chats_q")));
          const all = btn("cust-chats-all", "cust_chats_all", "sec sm", () => { S.chatPick = S.chatPick.size === S.chats.length ? new Set() : new Set(S.chats.map((c) => c.id)); paintData(); });
          fs.append(all);
          for (const c of S.chats) {
            const cb = h("input", { type: "checkbox", id: "cust-chat-" + c.id }); cb.checked = S.chatPick.has(c.id);
            cb.onchange = () => { if (cb.checked) S.chatPick.add(c.id); else S.chatPick.delete(c.id); const g = document.getElementById("cust-chats-build"); if (g) { if (S.chatPick.size && !S.dataBusy) g.removeAttribute("aria-disabled"); else g.setAttribute("aria-disabled", "true"); } };
            fs.append(h("div", { class: "cust-opt" }, cb, h("label", { for: "cust-chat-" + c.id }, c.title || T("cust_chat_untitled"))));
          }
          const go = btn("cust-chats-build", "cust_chats_build", "", onBuildChats);
          if (!S.chatPick.size || S.dataBusy) go.setAttribute("aria-disabled", "true");
          kids.push(fs, h("div", { class: "cust-row" }, go));
        }
      }
      if (S.dataBusy) kids.push(h("p", { class: "hint", id: "cust-data-busy", role: "status" }, T("cust_data_busy")));
      if (S.dataErr) kids.push(h("p", { class: "cust-err", id: "cust-data-err", role: "alert" }, S.dataErr));
      if (dv) {
        const card = h("div", { class: "cust-card", role: "group", "aria-labelledby": "cust-prev-h", id: "cust-preview" }, h("h3", { id: "cust-prev-h" }, T("cust_prev_h")), h("p", { id: "cust-prev-counts" }, dv.counts));
        if (dv.empty) card.append(h("p", { class: "cust-err", id: "cust-prev-empty" }, T("cust_prev_empty")));
        if (dv.warnings.length) card.append(h("div", { class: "cust-card warn", id: "cust-warnings", role: "group", "aria-labelledby": "cust-warn-h" }, h("strong", { id: "cust-warn-h" }, T("cust_warn_h")), h("ul", { class: "cust-list" }, ...dv.warnings.map((w) => h("li", {}, w)))));
        const ul = h("ul", { class: "cust-list", id: "cust-sample", "aria-label": T("cust_sample_aria") });
        dv.sample.forEach((s, i) => ul.append(h("li", {}, h("strong", {}, T("cust_sample_n", { n: i + 1 })), h("p", { class: "cust-ex" }, h("em", {}, T("cust_sample_prompt") + " "), s.prompt), h("p", { class: "cust-ex" }, h("em", {}, T("cust_sample_answer") + " "), s.answer))));
        card.append(ul);
        kids.push(card);
      }
      return kids;
    });
  }
  async function onFile(inp) {
    const f = inp.files && inp.files[0];
    if (!f) return;
    S.dataErr = ""; S.data = null;
    const kind = kindFromName(f.name);
    if (!kind) { S.dataErr = T("cust_data_kind", { name: f.name }); paintData(); return; }
    if (num(f.size) > MAX_FILE) { S.dataErr = T("cust_data_big", { mb: Math.round(MAX_FILE / 1048576) }); paintData(); return; }
    let text = "";
    try { text = await f.text(); } catch (e) { S.dataErr = T("cust_data_read"); paintData(); return; }
    leaveExample();
    S.file = { name: f.name, kind };
    await doPreview({ kind, name: f.name, text });
  }
  async function onChats() {
    S.dataErr = "";
    try { S.chats = await (await api("/chats")).json(); } catch (e) { if (!isSession(e)) S.dataErr = errText(e); S.chats = []; }
    S.chatPick = new Set((S.chats || []).map((c) => c.id));
    paintData();
  }
  async function onBuildChats() {
    if (!S.chatPick.size || S.dataBusy) return;
    leaveExample();
    S.file = { name: T("cust_chats_name"), kind: "chats" };
    await doPreview({ kind: "chats", name: S.file.name, ids: [...S.chatPick] });
  }
  async function doPreview(body) {
    S.toolsFound = body.kind === "jsonl" && hasTools(body.text);
    S.dataBusy = true; S.dataErr = ""; S.data = null; S.est = null; paintData(); paintFoot(); paintNav(); paintGuide();
    try {
      S.data = await (await post("/lora/data/preview", body)).json();
      const v = previewView(S.data, t);
      announce(T("cust_ann_preview", { examples: num(S.data.examples), warnings: v.warnings.length }) + (S.toolsFound ? " " + T("cust_data_tools_found") : ""));
    } catch (e) { if (!isSession(e)) { S.dataErr = errText(e); announce(S.dataErr); } }
    S.dataBusy = false; paintData(); paintFoot(); paintNav(); paintGuide();
  }

  // ---- step 4: settings
  function advIn() {
    const r = validateAdvanced(S.adv);
    return r;
  }
  function paintMode() {
    setBlock("mode", sig([S.mode]), () => {
      const fs = h("fieldset", { id: "cust-modes" }, h("legend", {}, T("cust_mode_q")));
      for (const m of MODES) {
        const r = h("input", { type: "radio", name: "cust-mode", id: "cust-mode-" + m, value: m }); r.checked = S.mode === m;
        r.onchange = () => { S.mode = m; scheduleEstimate(); };
        fs.append(h("div", { class: "cust-opt" }, r, h("label", { for: "cust-mode-" + m }, h("strong", {}, T("cust_mode_" + m)), " ", T("cust_mode_" + m + "_d"))));
      }
      return [fs];
    });
  }
  function estView() { return estimateView(S.est, t); }
  function paintEst() {
    const ev = estView();
    setBlock("est", sig([ev, S.estBusy, S.estErr, S.ack]), () => {
      const card = h("div", { class: "cust-card" + (ev && ev.level !== "ok" ? " warn" : ""), role: "group", "aria-labelledby": "cust-est-h", id: "cust-est" }, h("h3", { id: "cust-est-h" }, T("cust_est_h")));
      if (S.estErr) { card.append(h("p", { class: "cust-err", id: "cust-est-err", role: "alert" }, S.estErr)); return [card]; }
      if (!ev) { card.append(h("p", { class: "hint", id: "cust-est-wait" }, T(S.estBusy ? "cust_est_wait" : "cust_est_none"))); return [card]; }
      card.append(
        h("p", { id: "cust-est-verdict", "data-level": ev.level }, h("span", { class: "cust-lvl" + (ev.level === "hopeless" || ev.level === "no" ? " bad" : "") }, T("cust_est_label") + " " + ev.word + ". "), ev.text),
        h("p", { id: "cust-est-line" }, ev.line + (ev.tight ? " " + T("cust_est_tight") : "")),
        h("p", { class: "hint" }, T("cust_est_note")));
      if (ev.proposal) {
        const b = btn("cust-ctx-propose", "cust_ctx_propose", "sec", () => { S.adv.ctx = String(ev.proposal); S.advOpen = true; S.sigs.adv = null; paintAdv(); scheduleEstimate(true); announce(T("cust_ctx_applied", { n: ev.proposal })); }, { n: ev.proposal });
        card.append(h("div", { class: "cust-row" }, b));
      }
      if (ev.level === "hopeless") {
        const cb = h("input", { type: "checkbox", id: "cust-ack" }); cb.checked = S.ack;
        cb.onchange = () => { S.ack = cb.checked; paintFoot(); };
        card.append(h("div", { class: "cust-opt" }, cb, h("label", { for: "cust-ack" }, T("cust_ack", { time: ev.time }))));
      }
      return [card];
    });
  }
  function paintAdv() {
    setBlock("adv", sig([S.advOpen, S.adv, S.gpu]), () => {
      const open = btn("cust-adv-toggle", S.advOpen ? "cust_adv_hide" : "cust_adv_show", "sec sm", () => { S.advOpen = !S.advOpen; S.sigs.adv = null; paintAdv(); });
      open.setAttribute("aria-expanded", S.advOpen ? "true" : "false"); open.setAttribute("aria-controls", "cust-adv-body");
      const kids = [h("div", { class: "cust-row" }, open)];
      const body = h("div", { id: "cust-adv-body", role: "group", "aria-label": T("cust_adv_h") });
      if (S.advOpen) {
        body.append(h("p", { class: "hint" }, T("cust_adv_note")));
        const fields = h("div", { class: "cust-fields" });
        for (const [k] of ADV) {
          const id = "cust-adv-" + k;
          const inp = h("input", { type: "text", id, inputmode: "decimal", autocomplete: "off", "aria-describedby": id + "-err", size: "8" });
          inp.value = S.adv[k] != null ? String(S.adv[k]) : "";
          inp.oninput = () => { S.adv[k] = inp.value; paintAdvErr(); scheduleEstimate(); paintFoot(); };
          fields.append(h("div", { class: "cust-field" }, h("label", { for: id }, T("cust_adv_" + k)), inp, h("span", { class: "hint" }, T("cust_adv_" + k + "_d")), h("span", { class: "cust-err", id: id + "-err" }, "")));
        }
        body.append(fields);
        const gid = "cust-adv-gpu";
        const cb = h("input", { type: "checkbox", id: gid, "aria-describedby": gid + "-d" });
        cb.checked = !!S.gpu;
        cb.onchange = () => { S.gpu = cb.checked; };
        body.append(h("div", { class: "cust-field" }, cb, " ", h("label", { for: gid }, T("cust_adv_gpu")), h("span", { class: "hint", id: gid + "-d" }, T("cust_adv_gpu_d"))));
      }
      kids.push(body);
      return kids;
    });
    paintAdvErr();
  }
  function paintAdvErr() {
    const r = advIn();
    for (const [k] of ADV) { const e = document.getElementById("cust-adv-" + k + "-err"); if (e) e.textContent = r.errors[k] ? advErrorText(k, r.errors[k], t) : ""; const i = document.getElementById("cust-adv-" + k); if (i) { if (r.errors[k]) i.setAttribute("aria-invalid", "true"); else i.removeAttribute("aria-invalid"); } }
  }
  function paintName() {
    setBlock("name", "n", () => {
      const inp = h("input", { type: "text", id: "cust-name", autocomplete: "off", maxlength: "60", size: "30" });
      if (!S.name) S.name = T("cust_name_default");
      inp.value = S.name;
      inp.oninput = () => { S.name = inp.value; paintFoot(); };
      return [h("div", { class: "cust-field", style: "margin-top:12px" }, h("label", { for: "cust-name" }, T("cust_name_l")), inp, h("span", { class: "hint" }, T("cust_name_hint")))];
    });
  }
  function whyKey() {
    return whyNotStart({ busyOther: chatBusy() || !!(S.status && S.status.busy_by && !live()), live: live(), model: S.model, data: S.data ? { empty: num(S.data.examples) <= 0 } : null, advErrors: advIn().errors, name: S.name, est: estView(), ack: S.ack, estimating: S.estBusy });
  }
  function advBody() {
    const v = advIn();
    const o = Object.assign({}, v.values);
    if (S.gpu) o.gpu = true; // experimental: train on the graphics card (the server falls back to the processor when it cannot)
    return Object.keys(o).length ? o : undefined;
  }
  function scheduleEstimate(now) {
    clearTimeout(S.timers.est); S.ack = false;
    S.estSeq++; // an answer in flight is dropped
    if (!S.model || !S.data || num(S.data.examples) <= 0 || Object.keys(advIn().errors).length) { S.est = null; S.estBusy = false; paintEst(); paintFoot(); return; }
    S.est = null; S.estBusy = true; paintEst(); paintFoot();
    if (now) doEstimate(); else S.timers.est = setTimeout(doEstimate, EST_DELAY_MS);
  }
  async function doEstimate() {
    const seq = ++S.estSeq, was = S.est && S.est.verdict && S.est.verdict.level;
    try {
      const body = { model: S.model, data_id: S.data.data_id, mode: S.mode };
      const a = advBody(); if (a) body.advanced = a;
      const j = await (await post("/lora/estimate", body)).json();
      if (seq !== S.estSeq) return;
      S.est = j; S.estErr = "";
      const ev = estView();
      if (ev && ev.level !== was) announce(T("cust_est_label") + " " + ev.word + ". " + ev.text);
    } catch (e) { if (seq !== S.estSeq) return; if (isSession(e)) return; S.est = null; S.estErr = errText(e); announce(S.estErr); }
    S.estBusy = false; paintEst(); paintFoot();
  }

  async function onStart() {
    const why = whyKey();
    if (why) { announce(T(why)); return; }
    if (S.busy) return;
    S.busy = true; S.actErr = ""; paintFoot();
    try {
      const body = { model: S.model, data_id: S.data.data_id, mode: S.mode, name: S.name.trim() };
      const a = advBody(); if (a) body.advanced = a;
      await post("/lora/train/start", body);
      S.started = true; S.status = null;
      S.busy = false;
      goStep(5);
      return;
    } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.busy = false; paintFoot();
  }

  // ---- step 5: training
  async function fetchStatus() {
    try { applyStatus(await (await api("/lora/train/status")).json()); S.statusErr = ""; } catch (e) { if (!isSession(e)) S.statusErr = errText(e); }
  }
  function applyStatus(next) {
    const prev = S.status;
    S.status = next && typeof next === "object" ? next : null;
    const a = announceFor(prev, S.status, t, tmf);
    if (a) announce(a);
    if (S.status && S.status.adapter_id) S.lastAdapter = S.status.adapter_id;
    if (prev && isLive(prev) && S.status && !isLive(S.status)) { loadAdapters(); loadCheckpoints(); }
    if (S.step === 5) { paintCtl(); paintLive(); paintCmp("cmp5"); paintFoot(); }
    paintNav(); paintGuide();
  }
  function pollStatus() {
    clearTimeout(S.timers.poll);
    S.polling = false;
    if (!live() || !isOpen()) return;
    S.polling = true;
    S.timers.poll = setTimeout(async () => {
      if (!isOpen()) { S.polling = false; return; }
      await fetchStatus(); pollStatus();
    }, POLL_MS);
  }
  function paintCtl() {
    const st = S.status && STATES.includes(S.status.state) ? S.status.state : "idle";
    setBlock("ctl", sig([st, S.busy, S.confirm, S.actErr]), () => {
      const kids = [];
      const row = h("div", { class: "cust-row" });
      if (st === "running") row.append(btn("cust-pause", "cust_pause", "sec", () => act("pause")));
      if (st === "paused") row.append(btn("cust-resume", "cust_resume", "", () => act("resume")));
      if (st === "running" || st === "paused") row.append(btn("cust-stop", "cust_stop", "sec", () => { S.confirm = "stop"; paintCtl(); const b = document.getElementById("cust-stop-yes"); if (b && b.focus) b.focus(); }));
      for (const b of row.children) if (S.busy) b.setAttribute("aria-disabled", "true");
      kids.push(row);
      if (S.confirm === "stop") {
        kids.push(h("div", { class: "cust-card warn", role: "group", "aria-labelledby": "cust-stop-h", id: "cust-stop-confirm" }, h("strong", { id: "cust-stop-h" }, T("cust_stop_h")), h("p", {}, T("cust_stop_t")),
          h("div", { class: "cust-row" }, btn("cust-stop-yes", "cust_stop_yes", "", () => act("stop")), btn("cust-stop-no", "cust_stop_no", "sec", () => { S.confirm = ""; paintCtl(); focusId("cust-stop"); }))));
      }
      if (S.actErr) kids.push(h("p", { class: "cust-err", id: "cust-ctl-err", role: "alert" }, S.actErr));
      return kids;
    });
  }
  async function act(what, body) {
    if (S.busy) return;
    S.busy = true; S.actErr = ""; S.confirm = ""; paintCtl();
    try { await post("/lora/train/" + what, body || {}); await fetchStatus(); } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.busy = false; paintCtl(); paintCkpt(); loadCheckpoints(); pollStatus();
    focusId(S.status && S.status.state === "paused" ? "cust-resume" : "cust-pause");
  }
  function paintLive() {
    const v = statusView(S.status, t, tmf);
    const sg = [v, S.status && S.status.curve && S.status.curve.slice(-1), S.status && S.status.curve && S.status.curve.length, S.status && S.status.steps, S.statusErr];
    setBlock("live", sig(sg), () => {
      const card = h("div", { class: "cust-card" + (v.state === "failed" ? " warn" : ""), role: "group", "aria-labelledby": "cust-live-h", id: "cust-live" }, h("h3", { id: "cust-live-h" }, T("cust_live_h")), h("p", { class: "cust-lvl", id: "cust-st-line" }, v.headline));
      if (v.state === "running" || v.state === "paused" || v.state === "done") {
        const pr = h("progress", { max: "100", id: "cust-progress", "aria-label": T("cust_progress_aria") }); pr.value = v.pct;
        pr.setAttribute("value", String(v.pct));
        card.append(pr);
      }
      if (v.lines.length) card.append(h("ul", { class: "cust-list", id: "cust-st-lines" }, ...v.lines.map((l) => h("li", {}, l))));
      if (v.error) card.append(h("p", { class: "cust-err", id: "cust-st-err", role: "alert" }, v.error));
      if (S.statusErr) card.append(h("p", { class: "cust-err", id: "cust-st-neterr" }, S.statusErr));
      if (S.status && S.status.curve && S.status.curve.length) {
        const W = 400, H = 160, m = curveModel(S.status.curve, S.status.steps, W, H);
        const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, class: "cust-curve", "aria-hidden": "true", focusable: "false", id: "cust-curve-svg" });
        svg.append(svgEl("rect", { x: "0", y: "0", width: String(W), height: String(H), fill: "none", stroke: "currentColor", "stroke-opacity": "0.25" }));
        if (m.train) svg.append(svgEl("polyline", { points: m.train, fill: "none", stroke: "currentColor", "stroke-width": "2", id: "cust-curve-train" }));
        if (m.valid) svg.append(svgEl("polyline", { points: m.valid, fill: "none", stroke: "currentColor", "stroke-width": "2", "stroke-dasharray": "6 4", id: "cust-curve-valid" }));
        card.append(h("div", { class: "cust-curve-box" }, h("strong", {}, T("cust_curve_h")), h("div", {}, svg), h("p", { class: "hint" }, T("cust_curve_legend")), h("p", { id: "cust-curve-text" }, curveSummary(S.status, t))));
      }
      return [card];
    });
  }
  async function loadCheckpoints() {
    try { const j = await (await api("/lora/checkpoints")).json(); S.checkpoints = Array.isArray(j) ? j : []; } catch (e) { S.checkpoints = []; }
    if (S.step === 5) paintCkpt(); paintNav();
  }
  function paintCkpt() {
    const idle = !live() && !(S.status && S.status.state === "done");
    setBlock("ckpt", sig([S.checkpoints, idle, S.busy]), () => {
      if (!idle || !S.checkpoints.length) return [];
      const ul = h("ul", { class: "cust-list", id: "cust-ckpts" });
      for (const c of S.checkpoints) {
        const cid = c.checkpoint_id; // the name the server gives it
        const b = btn("cust-ckpt-" + cid, "cust_ckpt_resume", "sec sm", () => act("resume", { checkpoint_id: cid }));
        if (S.busy) b.setAttribute("aria-disabled", "true");
        ul.append(h("li", {}, h("span", {}, T("cust_ckpt_line", { name: c.name || cid, step: num(c.step), steps: num(c.steps) })), " ", b));
      }
      return [h("div", { class: "cust-card", role: "group", "aria-labelledby": "cust-ckpt-h" }, h("h3", { id: "cust-ckpt-h" }, T("cust_ckpt_h")), h("p", { class: "hint" }, T("cust_ckpt_note")), ul)];
    });
  }

  // ---- the side chat: the same prompt on the base model and on the adapter
  function paintCmp(box) {
    const id = box === "cmp5" ? (S.status && S.status.adapter_id) : S.cmpFor;
    if (!boxes[box]) return;
    const c = S.cmp[box] || {};
    if (S.example && c.prompt == null) { c.prompt = T("lora_ex_q1"); S.cmp[box] = c; } // the example asks its own question
    setBlock(box, sig([id, c.busy, c.base, c.adapted, c.err]), () => {
      if (!id) return box === "cmp5" ? [] : [];
      const ta = h("textarea", { id: "cust-cmp-prompt-" + box, rows: "3", cols: "40", "aria-describedby": "cust-cmp-hint-" + box });
      ta.value = c.prompt || "";
      ta.oninput = () => { S.cmp[box] = Object.assign(S.cmp[box] || {}, { prompt: ta.value }); };
      const go = btn("cust-cmp-go-" + box, "cust_cmp_go", "sec", () => onCompare(box, id));
      if (c.busy) go.setAttribute("aria-disabled", "true");
      const card = h("div", { class: "cust-card", role: "group", "aria-labelledby": "cust-cmp-h-" + box, id: "cust-cmp-" + box }, h("h3", { id: "cust-cmp-h-" + box }, T("cust_cmp_h")), h("p", { class: "hint", id: "cust-cmp-hint-" + box }, T("cust_cmp_hint")), h("label", { for: "cust-cmp-prompt-" + box }, T("cust_cmp_prompt")), ta, h("div", { class: "cust-row" }, go));
      if (c.busy) card.append(h("p", { class: "hint", role: "status" }, T("cust_cmp_busy")));
      if (c.err) card.append(h("p", { class: "cust-err", role: "alert", id: "cust-cmp-err-" + box }, c.err));
      if (c.base != null) card.append(h("div", { id: "cust-cmp-out-" + box }, h("h4", {}, T("cust_cmp_base")), h("p", { class: "cust-ex", id: "cust-cmp-base-" + box }, c.base), h("h4", {}, T("cust_cmp_adapted")), h("p", { class: "cust-ex", id: "cust-cmp-adapted-" + box }, c.adapted)));
      return [card];
    });
  }
  async function onCompare(box, id) {
    const c = S.cmp[box] = S.cmp[box] || {};
    if (c.busy || !String(c.prompt || "").trim()) { if (!String(c.prompt || "").trim()) announce(T("cust_cmp_empty")); return; }
    c.busy = true; c.err = ""; paintCmp(box);
    try {
      const j = await (await post("/lora/compare", { id, prompt: c.prompt })).json();
      c.base = String(j.base == null ? "" : j.base); c.adapted = String(j.adapted == null ? "" : j.adapted);
      announce(T("cust_cmp_done"));
    } catch (e) { if (!isSession(e)) { c.err = errText(e); announce(c.err); } }
    c.busy = false; paintCmp(box);
  }

  // ---- step 6: result
  async function loadAdapters() {
    try { S.adapters = await (await api("/lora/adapters")).json(); } catch (e) { if (!isSession(e)) { S.adapters = S.adapters || []; S.actErr = errText(e); } }
    const act = (S.adapters || []).find((a) => a.active);
    if (act) S.activeId = act.id;
    if (S.step === 6) paintResult(); paintNav();
  }
  function paintResult() {
    setBlock("res", sig([S.adapters, S.activeId, S.confirm, S.exportAsk, S.actErr, S.cmpFor]), () => {
      if (S.adapters == null) return [h("p", { class: "hint", id: "cust-res-wait" }, T("cust_res_wait"))];
      if (!S.adapters.length) return [h("p", { class: "hint", id: "cust-res-none" }, T("cust_res_none"))];
      const kids = [h("p", { class: "hint" }, T("cust_res_note"))];
      if (S.actErr) kids.push(h("p", { class: "cust-err", id: "cust-res-err", role: "alert" }, S.actErr));
      const ul = h("ul", { class: "cust-list", id: "cust-adapters" });
      for (const a of S.adapters) {
        const id = a.id, inUse = S.activeId === id;
        const s = a.settings || {};
        const li = h("li", { id: "cust-ad-" + id },
          h("strong", {}, a.name || id), inUse ? " (" + T("cust_in_use") + ")" : "",
          h("div", { class: "hint" }, T("cust_ad_base", { base: a.base_name || "-", hash: String(a.base_sha256 || "").slice(0, 12) })),
          h("div", { class: "hint" }, T("cust_ad_meta", { size: fmtBytes(a.size_bytes), rank: s.rank != null ? s.rank : "-", epochs: s.epochs != null ? s.epochs : "-", date: dayOf(a.created) })),
          keptText(a, t) ? h("div", { class: "hint", id: "cust-ad-kept-" + id }, keptText(a, t)) : null);
        const row = h("div", { class: "cust-row" });
        row.append(inUse ? btn("cust-unuse-" + id, "cust_unuse", "sec sm", () => useAdapter(null)) : btn("cust-use-" + id, "cust_use", "sm", () => useAdapter(id)));
        row.append(btn("cust-cmpbtn-" + id, "cust_cmp_open", "sec sm", () => { S.cmpFor = id; S.cmp.cmp6 = {}; S.sigs.res = null; paintResult(); }));
        row.append(btn("cust-exp-gguf-" + id, "cust_export_gguf", "sec sm", () => askExport(id, "gguf")), btn("cust-exp-peft-" + id, "cust_export_peft", "sec sm", () => askExport(id, "peft")));
        row.append(btn("cust-join-" + id, "cust_join", "sec sm", () => openJoin(id)));
        row.append(btn("cust-del-" + id, "cust_delete", "sec sm", () => { S.confirm = "del:" + id; S.sigs.res = null; paintResult(); }));
        li.append(row);
        if (S.exportAsk && S.exportAsk.id === id) li.append(h("div", { class: "cust-card warn", role: "group", "aria-labelledby": "cust-exp-h-" + id, id: "cust-exp-ask" }, h("strong", { id: "cust-exp-h-" + id }, T("cust_exp_h")), h("p", {}, T("cust_exp_privacy")), h("div", { class: "cust-row" }, btn("cust-exp-yes", "cust_exp_yes", "", () => doExport(id, S.exportAsk.format)), btn("cust-exp-no", "cust_exp_no", "sec", () => { S.exportAsk = null; S.sigs.res = null; paintResult(); }))));
        if (S.confirm === "del:" + id) li.append(h("div", { class: "cust-card warn", role: "group", "aria-labelledby": "cust-del-h-" + id, id: "cust-del-ask" }, h("strong", { id: "cust-del-h-" + id }, T("cust_del_h", { name: a.name || id })), h("p", {}, T("cust_del_t")), h("div", { class: "cust-row" }, btn("cust-del-yes", "cust_del_yes", "", () => doDelete(id)), btn("cust-del-no", "cust_del_no", "sec", () => { S.confirm = ""; S.sigs.res = null; paintResult(); }))));
        ul.append(li);
      }
      kids.push(ul);
      return kids;
    });
    paintCmp("cmp6");
  }
  async function useAdapter(id) {
    S.actErr = "";
    try { await post("/lora/adapters/use", { id: id }); S.activeId = id; announce(T(id ? "cust_ann_use" : "cust_ann_unuse")); } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.sigs.res = null; paintResult();
  }
  function askExport(id, format) { S.exportAsk = { id, format }; S.confirm = ""; S.sigs.res = null; paintResult(); const b = document.getElementById("cust-exp-yes"); if (b && b.focus) b.focus(); }
  function saveBlob(blob, name) {
    const url = URL.createObjectURL(blob);
    const a = h("a", { href: url, download: name });
    document.body.append(a); a.click(); a.parent && a.parent.children.splice(a.parent.children.indexOf(a), 1);
    setTimeout(() => URL.revokeObjectURL(url), 4000);
  }
  async function doExport(id, format) {
    S.exportAsk = null; S.actErr = "";
    try {
      const r = await api("/lora/adapters/export?id=" + encodeURIComponent(id) + "&format=" + encodeURIComponent(format));
      const blob = await r.blob();
      const a = (S.adapters || []).find((x) => x.id === id);
      saveBlob(blob, String((a && a.name) || id).replace(/[^A-Za-z0-9._-]+/g, "_") + (format === "gguf" ? ".gguf" : "-peft.bin"));
      announce(T("cust_ann_exported"));
    } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.sigs.res = null; paintResult();
  }
  async function doDelete(id) {
    S.confirm = ""; S.actErr = "";
    try {
      await post("/lora/adapters/delete", { id });
      S.adapters = (S.adapters || []).filter((a) => a.id !== id);
      if (S.activeId === id) S.activeId = null;
      if (S.cmpFor === id) S.cmpFor = null;
      if (S.join && S.join.id === id) { S.join = null; paintJoin(); }
      announce(T("cust_ann_deleted"));
    } catch (e) { if (!isSession(e)) { S.actErr = errText(e); announce(S.actErr); } }
    S.sigs.res = null; paintResult(); paintNav();
  }

  // ---- join an adapter and its model into one new file
  const JOIN_TYPES = ["same", "Q8_0", "F16"];
  const joinRunning = () => !!S.joinSt && S.joinSt.state === "running";
  async function openJoin(id) {
    S.join = { id, scale: "1", type: "Q8_0", imatrix: "", plan: null, err: "", busy: false, seq: 0, matrices: [] };
    paintJoin(); focusId("cust-join-h");
    try { const j = await (await api("/imatrix")).json(); if (S.join && S.join.id === id) S.join.matrices = (j.items || []).map((x) => String(x.name || "")).filter(Boolean); } catch (e) { /* no list: the choice is not shown */ }
    await planJoin();
  }
  function joinBody(j) {
    const b = { adapters: [{ id: j.id, scale: Number(String(j.scale).trim().replace(",", ".")) }], type: j.type };
    if (j.imatrix) b.imatrix = j.imatrix;
    return b;
  }
  async function planJoin() {
    const j = S.join;
    if (!j) return;
    const n = ++j.seq;
    j.plan = null; j.err = "";
    const k = joinBody(j).adapters[0].scale;
    if (!(k > 0 && k <= 2)) { j.err = T("cust_join_scale_bad"); announce(j.err); paintJoin(); return; }
    j.busy = true; paintJoin();
    let plan = null, err = "";
    try { plan = await (await post("/lora/join/plan", joinBody(j))).json(); } catch (e) { if (!isSession(e)) err = errText(e); }
    if (S.join !== j || j.seq !== n) return; // another choice was made meanwhile
    j.plan = plan; j.err = err; j.busy = false;
    if (err) announce(err);
    paintJoin();
  }
  async function startJoin() {
    const j = S.join, v = j && joinPlanView(j.plan, t);
    if (!v || !v.fits || j.busy || joinRunning()) { announce(T(joinRunning() ? "cust_join_wait" : "cust_join_why")); return; }
    j.busy = true; j.err = ""; paintJoin();
    try {
      await post("/lora/join", joinBody(j));
      if (S.join === j) S.join = null;
      announce(T("cust_join_started"));
      await fetchJoin();
    } catch (e) { if (!isSession(e)) { j.err = errText(e); announce(j.err); } }
    j.busy = false; paintJoin();
    if (joinRunning()) focusId("cust-join-cancel");
  }
  async function fetchJoin() {
    const before = joinRunning();
    try { S.joinSt = await (await api("/lora/join/status")).json(); } catch (e) { /* the next poll asks again */ }
    const v = joinStatusView(S.joinSt, t, tmf);
    if (before && v && v.state !== "running") announce([v.line, v.kept].concat(v.warnings).filter(Boolean).join(" "));
    paintJoinStatus(); paintJoin();
    clearTimeout(S.timers.join);
    if (joinRunning() && isOpen()) S.timers.join = setTimeout(fetchJoin, POLL_MS);
  }
  function paintJoin() {
    const j = S.join;
    if (!boxes.join || S.step !== 6) return;
    setBlock("join", sig([j, joinRunning(), S.adapters]), () => {
      const a = j && (S.adapters || []).find((x) => x.id === j.id);
      if (!a) return [];
      const v = joinPlanView(j.plan, t);
      const pick = (id, key, hint, opts, value, on) => {
        const sel = h("select", { id, "aria-describedby": id + "-d" }, ...opts.map(([val, text]) => h("option", { value: val }, text)));
        sel.value = value; sel.onchange = () => { on(sel.value); planJoin(); };
        return h("div", { class: "cust-field" }, h("label", { for: id }, T(key)), sel, h("span", { class: "hint", id: id + "-d" }, T(hint)));
      };
      const inp = h("input", { type: "text", id: "cust-join-scale", inputmode: "decimal", autocomplete: "off", size: "8", "aria-describedby": "cust-join-scale-d" });
      inp.value = j.scale; inp.onchange = () => { j.scale = inp.value; planJoin(); };
      const fields = h("div", { class: "cust-row" }, h("div", { class: "cust-field" }, h("label", { for: "cust-join-scale" }, T("cust_join_scale")), inp, h("span", { class: "hint", id: "cust-join-scale-d" }, T("cust_join_scale_d"))),
        pick("cust-join-type", "cust_join_type", "cust_join_type_d", JOIN_TYPES.map((x) => [x, T("cust_join_type_" + x.toLowerCase())]), j.type, (x) => { j.type = x; }));
      if (j.matrices.length) fields.append(pick("cust-join-im", "cust_join_im", "cust_join_im_d", [["", T("cust_join_im_none")]].concat(j.matrices.map((x) => [x, x])), j.imatrix, (x) => { j.imatrix = x; }));
      const head = h("h3", { id: "cust-join-h", tabindex: "-1" }, T("cust_join_h", { name: a.name || a.id }));
      const card = h("div", { class: "cust-card", role: "group", "aria-labelledby": "cust-join-h", id: "cust-join-card" }, head, h("p", { class: "hint" }, T("cust_join_t", { base: a.base_name || "-" })), fields);
      if (j.busy) card.append(h("p", { class: "hint", id: "cust-join-busy" }, T("cust_join_checking")));
      if (v) {
        card.append(h("div", { id: "cust-join-plan" }, ...v.lines.map((l) => h("p", {}, l))));
        const box = v.catalogId && typeof licenceOfCatalog === "function" ? licenceOfCatalog(v.catalogId) : null; // the limits of the licence, when it has any
        if (box) card.append(box);
        if (v.space) card.append(h("p", { class: "cust-err", id: "cust-join-space", role: "alert" }, v.space));
      }
      if (j.err) card.append(h("p", { class: "cust-err", id: "cust-join-err", role: "alert" }, j.err));
      const go = btn("cust-join-go", "cust_join_go", "", startJoin);
      if (!v || !v.fits || j.busy || joinRunning()) go.setAttribute("aria-disabled", "true");
      card.append(h("div", { class: "cust-row" }, go, btn("cust-join-close", "cust_join_close", "sec", () => { const id = j.id; S.join = null; paintJoin(); focusId("cust-join-" + id); })));
      return [card];
    });
  }
  function paintJoinStatus() {
    const v = joinStatusView(S.joinSt, t, tmf);
    if (!boxes.joinst || S.step !== 6) return;
    setBlock("joinst", sig(v), () => {
      if (!v) return [];
      const card = h("div", { class: "cust-card" + (v.state === "failed" || v.warnings.length ? " warn" : ""), role: "group", "aria-label": T("cust_join"), id: "cust-join-st" }, h("p", { class: "cust-lvl", id: "cust-join-line" }, v.line));
      if (v.state === "running") {
        const pr = h("progress", { max: "100", id: "cust-join-progress", "aria-label": T("cust_join_progress") }); pr.value = v.pct;
        pr.setAttribute("value", String(v.pct));
        card.append(pr, h("div", { class: "cust-row" }, btn("cust-join-cancel", "cust_join_cancel", "sec", async () => { try { await post("/lora/join/cancel", {}); } catch (e) { if (!isSession(e)) announce(errText(e)); } await fetchJoin(); })));
      }
      if (v.kept) card.append(h("p", { id: "cust-join-kept" }, v.kept));
      for (const w of v.warnings) card.append(h("p", { class: "cust-join-warn" }, w));
      return [card];
    });
  }

  // ---------------------------------------------------------------------------------------- start
  function build() {
    injectCss();
    S.sigs = {}; boxes = {};
    boxes.guide = h("div", { id: "cust-b-guide" });
    boxes.nav = h("div", { id: "cust-b-nav" });
    boxes.panel = h("div", { id: "cust-b-panel" });
    root.replaceChildren(boxes.guide, boxes.nav, boxes.panel);
    buildPanel(); paintNav(); paintGuide();
  }
  async function activate() {
    if (!root) return;
    if (!boxes.nav) build();
    await Promise.all([S.models == null ? loadModels() : Promise.resolve(), fetchStatus(), loadCheckpoints(), loadAdapters()]);
    // a training that runs (or waits paused) shows its own step
    if (live() && S.step < 5) { S.started = true; goStep(5); }
    if (S.step === 6) fetchJoin(); // a join that was running when the screen was hidden is followed again
    paintNav();
    pollStatus();
  }
  function init() {
    root = document.getElementById("cust-screen");
    const tabBtn = document.getElementById("t-lora");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  window.loraRelang = function () { if (root && boxes.nav) { build(); } };
  window.BuritiCustomize = { _state: S };
  init();
})();
