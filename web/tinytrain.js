// "Train a tiny model from zero" (DS-8e of docs/ROADMAP-DEEPSEEK.md, round a72): a card in the Customize screen, after the "Learn from rewards" card.
// A very small model of the DeepSeek-V2 layout starts from random numbers and learns to continue a plain text file of this computer. The work is done by
// the server in a child process (src/tinytrain/: api.rs is the job and the routes, run.rs the driver); this file is only the page.
// What the page promises: it teaches how a model is made. The result writes simple, repetitive text; it is not an assistant and the chat cannot use it
// (the file has no chat format), so there is NO "use in the chat" button: the card says so in words. Nothing is downloaded: any plain text file works, and
// TinyStories is only named, with its licence. The time shown before the start is the arithmetic of the driver and is called an estimate.
// Three parts: the pure logic (exported for tools/tinytrain-screen.test.js), the controller `createTiny(io)` (every request the page makes; the test
// drives it against a fake server that uses the field names of src/tinytrain/api.rs), and the DOM part after the `module.exports` guard.
// Accessibility: real buttons (aria-disabled with the reason in words next to them), labelled native fields and radio buttons, no <section> inside the
// screen (the page CSS hides it: groups are div role="group"), built with h() and textContent only, status goes through announce() only when a state
// changes, the loss curve is an inline SVG drawn by hand with role="img" and the same facts in a sentence under it, and each part of the progress is
// painted again only when ITS data changed (a poll that changed nothing touches nothing, so the keyboard focus stays). Polling stops when the tab is not shown.
// Nothing here was seen in a browser or read by a screen reader.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));
  const num = (x) => { const n = Number(x); return isFinite(n) ? n : 0; };
  const baseName = (p) => String(p || "").split(/[\\/]/).pop();

  // every state line of a run (the keys are built from the state: listed here so that the test can ask for their texts)
  const ST_KEYS = ["tt_st_starting", "tt_st_vocabulary", "tt_st_tokenizing", "tt_st_preparing", "tt_st_training", "tt_st_exporting", "tt_st_pausing", "tt_st_stopping",
    "tt_st_paused_user", "tt_st_paused_memory", "tt_st_paused_time", "tt_st_interrupted", "tt_st_stopped", "tt_st_done", "tt_st_failed", "tt_st_failed_resume"];
  // the sizes the server knows (src/tinytrain/api.rs, SIZES); each has a line of text
  const SIZE_KEYS = { tiny: "tt_size_tiny", small: "tt_size_small" };
  const WORKING = ["starting", "preparing", "training", "exporting"];
  const MAX_SEED = 9007199254740991;

  function fmtDur(sec) {
    const s = Math.max(0, Math.round(num(sec)));
    if (s < 90) return s + " s";
    const m = Math.round(s / 60);
    if (m < 90) return m + " min";
    const h = Math.floor(m / 60);
    if (s < 48 * 3600) return m - h * 60 === 0 ? h + " h" : h + " h " + (m - h * 60) + " min";
    return Math.round(s / 86400) + " d";
  }
  const fmtLoss = (x) => (x == null || !isFinite(Number(x)) ? "-" : Number(x).toFixed(3));
  const fmtMillions = (n) => { const m = num(n) / 1e6; return m >= 10 ? m.toFixed(0) : m >= 1 ? m.toFixed(1) : m.toFixed(2); };
  const fmtMB = (b) => String(Math.max(1, Math.round(num(b) / 1048576)));

  // a child process is at work for this run
  const isActive = (r) => !!r && WORKING.includes(r.status);
  // the run waits and can be continued (or discarded)
  // (an interrupted run: Buriti was closed or died while it was at work, and the program found it on disk at its next start)
  const canResume = (r) => !!r && (r.status === "paused" || r.status === "interrupted" || (r.status === "failed" && !!r.can_resume));
  const sizeOf = (sizes, id) => (Array.isArray(sizes) ? sizes : []).find((s) => s && s.id === id) || null;

  // the number of steps of the form: empty = the default of the size; null = not a whole number inside the limits
  function stepsOf(text, size, limits) {
    const lim = (limits && limits.steps) || [1, 1000000];
    const s = String(text == null ? "" : text).trim();
    if (!s) return size ? num(size.steps) : null;
    if (!/^\d+$/.test(s)) return null;
    const n = Number(s);
    return n >= lim[0] && n <= lim[1] ? n : null;
  }
  // the seed of the form: empty or invalid = 1
  function seedOf(text) {
    const s = String(text == null ? "" : text).trim();
    if (!/^\d+$/.test(s)) return 1;
    return Math.min(MAX_SEED, Number(s));
  }

  // the ESTIMATE shown before a start: the arithmetic of the driver for one step on this computer, times the steps
  function estimate(size, steps) {
    if (!size || steps == null) return null;
    return { seconds: num(size.seconds_per_step) * steps, mem_mb: fmtMB(size.memory_bytes), tokens: num(size.batch) * num(size.seq) };
  }

  // why the Start button is off (null = it can start); st = { busy, waiting, file, steps, limits }
  function whyNotStart(st) {
    if (st.busy) return { key: "tt_why_busy", vars: {} };
    if (st.waiting) return { key: "tt_why_waiting", vars: {} };
    if (!st.file) return { key: "tt_why_file", vars: {} };
    if (st.steps == null) { const l = (st.limits && st.limits.steps) || [1, 1000000]; return { key: "tt_why_steps", vars: { min: l[0], max: l[1] } }; }
    return null;
  }

  // the request of the start button: the names are the fields of `StartBody` in src/tinytrain/api.rs
  function startBody(st, size, limits) {
    return { file: st.file, size: size ? size.id : "", steps: stepsOf(st.steps, size, limits), seed: seedOf(st.seed) };
  }

  // how far the work of the moment is, 0 to 100: the text read while preparing, the steps while training
  function progressPct(run) {
    if (!run) return 0;
    const [d, tot] = run.status === "preparing" ? [run.phase_done, run.phase_total] : [run.step, run.steps];
    return num(tot) > 0 ? Math.min(100, Math.max(0, Math.floor((num(d) / num(tot)) * 100))) : 0;
  }

  // the key of the state line and its variables
  function stateKey(run) {
    if (!run) return null;
    const vars = { step: run.step, steps: run.steps, pct: progressPct(run) };
    if (isActive(run) && run.wanted === "pause") return { key: "tt_st_pausing", vars };
    if (isActive(run) && run.wanted === "stop") return { key: "tt_st_stopping", vars };
    if (run.status === "preparing") return { key: run.phase === "vocabulary" ? "tt_st_vocabulary" : run.phase === "tokenizing" ? "tt_st_tokenizing" : "tt_st_preparing", vars };
    if (run.status === "paused") return { key: "tt_st_paused_" + (run.paused_for === "memory" || run.paused_for === "time" ? run.paused_for : "user"), vars };
    if (run.status === "failed") return { key: run.can_resume ? "tt_st_failed_resume" : "tt_st_failed", vars };
    const key = "tt_st_" + run.status;
    return { key: ST_KEYS.includes(key) ? key : "tt_st_starting", vars };
  }

  // what to announce when the run moves from `prev` to `next` (null = nothing)
  function announceRun(prev, next) {
    if (!next) return null;
    if (!prev || prev.run !== next.run) return isActive(next) ? { key: "tt_ann_started", vars: {} } : null;
    if (prev.status === next.status) return null;
    if (next.status === "done") return { key: "tt_ann_done", vars: {} };
    if (next.status === "failed") return { key: "tt_ann_failed", vars: {} };
    if (next.status === "stopped") return { key: "tt_ann_stopped", vars: {} };
    if (next.status === "paused") return stateKey(next);
    if (isActive(next) && !isActive(prev)) return { key: "tt_ann_resumed", vars: {} };
    return null;
  }

  // the points of a curve that can be drawn: [step, loss] pairs of finite numbers
  const points = (c) => (Array.isArray(c) ? c : []).filter((p) => Array.isArray(p) && isFinite(Number(p[0])) && isFinite(Number(p[1])) && p[0] != null && p[1] != null).map((p) => [Number(p[0]), Number(p[1])]);

  // where the loss curve goes inside a drawing of w by h (pad = { l, r, t, b }): the path of the training loss, the dots of the held-out loss and the
  // ends of both axes. A lower loss is drawn lower. null = nothing to draw yet.
  function curveGeom(curve, heldout, w, h, pad) {
    const pts = points(curve), hs = points(heldout);
    if (!pts.length) return null;
    const all = pts.concat(hs);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const [x, y] of all) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    if (x1 === x0) x1 = x0 + 1;
    if (y1 === y0) { y1 = y0 + 0.5; y0 = y0 - 0.5; }
    const r = (v) => Math.round(v * 10) / 10;
    const X = (s) => r(pad.l + ((s - x0) / (x1 - x0)) * (w - pad.l - pad.r));
    const Y = (l) => r(pad.t + ((y1 - l) / (y1 - y0)) * (h - pad.t - pad.b));
    return { path: pts.map((p, i) => (i ? "L" : "M") + X(p[0]) + " " + Y(p[1])).join(" "), held: hs.map((p) => ({ x: X(p[0]), y: Y(p[1]) })), x0, x1, y0, y1 };
  }

  // the same curve in words (the text alternative of the drawing, also shown under it): a list of { key, vars }
  function curveFacts(run) {
    const pts = points(run && run.curve), hs = points(run && run.heldout_curve);
    if (!pts.length) return [{ key: "tt_curve_none", vars: {} }];
    const first = pts[0], last = pts[pts.length - 1];
    let low = pts[0];
    for (const p of pts) if (p[1] < low[1]) low = p;
    const out = [{ key: "tt_curve_text", vars: { s0: first[0], l0: fmtLoss(first[1]), s1: last[0], l1: fmtLoss(last[1]), min: fmtLoss(low[1]), smin: low[0] } }];
    if (hs.length) out.push({ key: "tt_curve_held", vars: { s: hs[hs.length - 1][0], h: fmtLoss(hs[hs.length - 1][1]) } });
    return out;
  }

  // the loss of a model that guesses every token of its vocabulary with the same chance: ln(vocabulary)
  const randomLoss = (size) => (size && num(size.vocab) > 1 ? Math.log(num(size.vocab)).toFixed(1) : "-");

  // what makes each part of the progress change: a poll that changed nothing never repaints or speaks
  function sigs(r) {
    if (!r) return { state: "", curve: "", samples: "", done: "" };
    const c = Array.isArray(r.curve) ? r.curve : [], hc = Array.isArray(r.heldout_curve) ? r.heldout_curve : [], sm = Array.isArray(r.samples) ? r.samples : [];
    return {
      state: [r.run, r.status, r.phase || "", r.wanted || "", r.paused_for || "", r.step, r.steps, progressPct(r), r.loss, r.heldout, Math.round(num(r.tokens_per_s)), r.eta_s, r.error || "", r.can_resume ? 1 : 0, r.restored ? 1 : 0].join("|"),
      curve: [r.run, c.length, c.length ? c[c.length - 1][0] : "", hc.length, r.stride || 1].join("|"),
      samples: [r.run, sm.length, sm.length ? sm[sm.length - 1].step : ""].join("|"),
      done: [r.run, r.status, r.model_id || ""].join("|"),
    };
  }

  // the line of a finished model in the list
  function modelVars(m, date) {
    return { name: m.name || m.file || m.id, size: m.size || "-", steps: m.steps == null ? "-" : m.steps, loss: fmtLoss(m.loss), date: date || "" };
  }

  // ============================================================================================ the controller
  // io = { api(path) -> Response, post(path, body) -> Response, t(key), tm(text), announce(text), changed() }. Every request of the page is made here.
  function createTiny(io) {
    const S = { loaded: false, loadErr: "", sizes: [], limits: { steps: [1, 1000000] }, cores: 0, freeMb: null, models: [], run: null, damaged: 0,
      file: "", size: "tiny", steps: "", seed: "", startErr: "", actErr: "", busyStart: false };
    const T = (k, o) => sub(io.t(k), o);
    const errText = (e) => (io.tm ? io.tm(e && e.message) : String(e && e.message));
    const isSession = (e) => !!e && e.name === "SessionError";
    const changed = () => { if (io.changed) io.changed(); };
    const size = () => sizeOf(S.sizes, S.size);
    const why = () => whyNotStart({ busy: isActive(S.run) || S.busyStart, waiting: canResume(S.run), file: S.file, steps: stepsOf(S.steps, size(), S.limits), limits: S.limits });

    function setRun(run) {
      const prev = S.run;
      S.run = run || null;
      const a = announceRun(prev, S.run);
      if (a) io.announce(T(a.key, a.vars));
    }
    // an answer of the server: only what it carries is taken
    function take(j) {
      if (!j || typeof j !== "object") return;
      if (Array.isArray(j.sizes)) S.sizes = j.sizes;
      if (j.limits && Array.isArray(j.limits.steps)) S.limits = j.limits;
      if (j.cores != null) S.cores = num(j.cores);
      if ("free_mb" in j) S.freeMb = j.free_mb;
      if (Array.isArray(j.models)) S.models = j.models;
      if ("damaged" in j) S.damaged = num(j.damaged);
      if ("run" in j) setRun(j.run);
    }
    async function load() {
      try {
        take(await (await io.api("/tinytrain/status")).json());
        S.loaded = true; S.loadErr = "";
        if (!size() && S.sizes[0]) S.size = S.sizes[0].id;
        return true;
      } catch (e) { if (!isSession(e)) S.loadErr = errText(e); return false; }
    }
    async function start() {
      const w = why();
      if (w) { io.announce(T(w.key, w.vars)); return false; }
      S.startErr = ""; S.actErr = ""; S.busyStart = true; changed();
      try {
        const j = await (await io.post("/tinytrain/start", startBody(S, size(), S.limits))).json();
        S.busyStart = false; take({ run: j.run }); changed();
        return true;
      } catch (e) { S.busyStart = false; if (!isSession(e)) { S.startErr = errText(e); io.announce(S.startErr); } changed(); return false; }
    }
    // what = "pause" | "resume" | "stop"
    async function control(what) {
      S.actErr = "";
      try {
        const j = await (await io.post("/tinytrain/" + what, {})).json();
        take({ run: j.run }); changed();
        return true;
      } catch (e) { if (!isSession(e)) { S.actErr = errText(e); io.announce(S.actErr); } changed(); return false; }
    }
    // the page names the id of a finished model, never a path
    async function reveal(id) {
      try { await io.post("/tinytrain/reveal", { id }); io.announce(T("tt_revealed")); return true; } catch (e) { if (!isSession(e)) io.announce(errText(e)); return false; }
    }
    async function tick() { const ok = await load(); changed(); return ok; }
    return { S, T, size, why, load, start, control, reveal, tick };
  }

  const Logic = { ST_KEYS, SIZE_KEYS, WORKING, fmtDur, fmtLoss, fmtMillions, fmtMB, isActive, canResume, sizeOf, stepsOf, seedOf, estimate, whyNotStart, startBody, progressPct, stateKey,
    announceRun, points, curveGeom, curveFacts, randomLoss, sigs, modelVars, baseName, sub, createTiny };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 1500;
  const CW = 600, CH = 220, PAD = { l: 46, r: 10, t: 10, b: 24 };
  const TINYSTORIES = "https://huggingface.co/datasets/roneneldan/TinyStories";
  const CDLA = "https://cdla.dev/sharing-1-0/";
  let root = null, boxes = {}, painted = {}, timer = 0;
  const C = createTiny({ api, post, t, tm: (m) => (typeof tm === "function" ? tm(m) : String(m)), announce, changed: () => paint() });
  const S = C.S, T = C.T;
  const isOpen = () => { const s = document.getElementById("s-lora"); return !!s && s.classList.contains("on"); };

  function injectCss() {
    if (document.getElementById("tt-css")) return;
    document.head.append(h("style", { id: "tt-css" }, `
      #tiny-screen .tt-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:16px; }
      #tiny-screen .tt-card h4 { margin:0 0 4px; }
      #tiny-screen .tt-block { border-top:1px solid var(--line); margin-top:14px; padding-top:8px; }
      #tiny-screen .tt-block h5 { margin:0 0 4px; font-size:1rem; }
      #tiny-screen .tt-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; min-width:0; }
      #tiny-screen .tt-field input[type=number] { width:100%; box-sizing:border-box; }
      #tiny-screen .tt-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(11rem,1fr)); gap:0 12px; }
      #tiny-screen .tt-row { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; align-items:center; }
      #tiny-screen .tt-radio { display:flex; gap:8px; align-items:flex-start; margin-top:8px; }
      #tiny-screen .tt-radio > label { margin:0; }
      #tiny-screen .tt-state { font-weight:600; margin:10px 0 0; }
      #tiny-screen .tt-err { color:var(--err); overflow-wrap:anywhere; }
      #tiny-screen .tt-warn { background:var(--warn); border:1px solid var(--warn-line); border-radius:8px; padding:8px 12px; margin-top:10px; }
      #tiny-screen .tt-note { margin:6px 0 0; }
      #tiny-screen .btn[aria-disabled=true] { background:var(--card); color:var(--muted); border:1px dashed var(--field); cursor:not-allowed; }
      #tiny-screen progress { width:100%; height:1rem; margin-top:8px; }
      #tiny-screen table { border-collapse:collapse; margin-top:8px; }
      #tiny-screen th, #tiny-screen td { border:1px solid var(--line); padding:4px 10px; text-align:left; font-variant-numeric:tabular-nums; }
      #tiny-screen svg.tt-curve { display:block; width:100%; height:auto; max-width:${CW}px; margin-top:8px; border:1px solid var(--line); border-radius:8px; }
      #tiny-screen svg.tt-curve .ax { stroke:var(--field); stroke-width:1; fill:none; }
      #tiny-screen svg.tt-curve .tr { stroke:var(--accent); stroke-width:2; fill:none; stroke-linejoin:round; }
      #tiny-screen svg.tt-curve .hd { fill:var(--card); stroke:var(--fg); stroke-width:2; }
      #tiny-screen svg.tt-curve text { fill:var(--muted); font-size:12px; }
      #tiny-screen .tt-legend { display:flex; flex-wrap:wrap; gap:4px 16px; margin:4px 0 0; }
      #tiny-screen .tt-sw { display:inline-block; width:18px; height:0; border-top:2px solid var(--accent); vertical-align:middle; margin-inline-end:6px; }
      #tiny-screen .tt-sw.hd { width:8px; height:8px; border:2px solid var(--fg); border-radius:50%; box-sizing:border-box; }
      #tiny-screen pre.tt-text { white-space:pre-wrap; overflow-wrap:anywhere; max-height:9rem; overflow:auto; margin:4px 0 0; padding:8px; border:1px solid var(--line); border-radius:8px; }
      #tiny-screen ul.tt-models { margin:6px 0 0; padding-left:1.2rem; }
      #tiny-screen ul.tt-models li { margin-top:6px; overflow-wrap:anywhere; }
      @media (max-width:600px) { #tiny-screen .tt-row .btn { flex:1 1 auto; } #tiny-screen .tt-card { padding:10px 12px; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- small builders
  function btn(id, key, onclick, why, cls) {
    const b = h("button", { type: "button", class: "btn" + (cls ? " " + cls : ""), id }, T(key));
    b.setAttribute("aria-disabled", why ? "true" : "false");
    b.onclick = onclick;
    return b;
  }
  const NS = "http://www.w3.org/2000/svg";
  function sv(tag, attrs, ...kids) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs || {})) e.setAttribute(k, String(v));
    for (const k of kids) if (k != null) e.append(k.nodeType ? k : document.createTextNode(String(k)));
    return e;
  }
  // a sentence with {name} places filled with elements (links): everything else is text
  function withNodes(text, nodes) {
    const out = [];
    String(text).split(/(\{\w+\})/).forEach((part) => { const m = part.match(/^\{(\w+)\}$/); out.push(m && nodes[m[1]] ? nodes[m[1]] : part); });
    return out;
  }
  const link = (href, text) => h("a", { href: typeof safeHref === "function" ? safeHref(href) : href, target: "_blank", rel: "noopener noreferrer" }, text);
  // repaints a block without losing the keyboard focus: the element that had it gets it back (same id)
  function setBlock(box, kids) {
    const ae = document.activeElement;
    const id = ae && box.contains(ae) ? ae.id || "-" : "";
    box.replaceChildren(...kids);
    // the element may be gone (the Pause button after a pause): the focus goes to the first button of the same block, never to nowhere
    if (id) { const n = document.getElementById(id) || box.querySelector("button"); if (n) n.focus(); }
  }
  const dateOf = (secs) => { const n = num(secs); if (!n) return ""; try { return new Date(n * 1000).toLocaleDateString(typeof LANG === "string" ? LANG : undefined); } catch (e) { return ""; } };

  // ---------------------------------------------------------------------------------------- the card (built once per load or language)
  function render() {
    if (!root) return;
    injectCss();
    const top = [h("h4", { id: "tt-h" }, T("tt_title")), h("p", { class: "hint" }, T("tt_intro")), h("p", { class: "tt-warn", id: "tt-what", role: "note" }, T("tt_not_assistant"))];
    if (S.loadErr) top.push(h("p", { class: "tt-err", role: "alert" }, S.loadErr));
    if (!S.loaded) { root.replaceChildren(h("div", { class: "tt-card", role: "group", "aria-labelledby": "tt-h" }, ...top, S.loadErr ? "" : h("p", { class: "hint" }, T("tt_loading")))); return; }
    boxes = {}; painted = {};
    const mk = (id) => { boxes[id] = h("div", { id: "tt-" + id }); return boxes[id]; };

    // 1. the text
    const fileOut = h("p", { class: "hint", id: "tt-file-chosen" }, S.file ? T("tt_file_chosen", { name: baseName(S.file) }) : "");
    const fileBtn = h("button", { type: "button", class: "btn sec", id: "tt-file-choose" }, T("tt_file_choose"));
    fileBtn.onclick = () => browseDocs((p) => { S.file = p; fileOut.textContent = T("tt_file_chosen", { name: baseName(p) }); announce(fileOut.textContent); paint(); });
    const stories = h("p", { class: "hint tt-note", id: "tt-stories" }, ...withNodes(t("tt_tinystories"), { name: link(TINYSTORIES, "TinyStories"), licence: link(CDLA, "CDLA-Sharing-1.0") }));

    // 2. the size
    const est = mk("est");
    const radios = S.sizes.filter((z) => SIZE_KEYS[z.id]).map((z) => {
      const rb = h("input", { type: "radio", name: "tt-size", id: "tt-size-" + z.id, value: z.id });
      rb.checked = z.id === S.size;
      rb.onchange = () => { if (rb.checked) { S.size = z.id; paintForm(); paint(); } };
      return h("div", { class: "tt-radio" }, rb, h("label", { for: rb.id }, T(SIZE_KEYS[z.id], { params: fmtMillions(z.params), layers: z.layers, vocab: z.vocab })));
    });
    const steps = h("input", { type: "number", id: "tt-steps", min: String(S.limits.steps[0]), max: String(S.limits.steps[1]), step: "1", inputmode: "numeric", "aria-describedby": "tt-steps-hint" });
    steps.value = S.steps; steps.oninput = () => { S.steps = steps.value; paintForm(); paint(); };
    const seed = h("input", { type: "number", id: "tt-seed", min: "0", step: "1", inputmode: "numeric", placeholder: "1", "aria-describedby": "tt-seed-hint" });
    seed.value = S.seed; seed.oninput = () => { S.seed = seed.value; };
    const stepsHint = h("div", { class: "hint", id: "tt-steps-hint" });
    const fields = h("div", { class: "tt-grid" },
      h("div", { class: "tt-field" }, h("label", { for: "tt-steps" }, T("tt_steps")), steps, stepsHint),
      h("div", { class: "tt-field" }, h("label", { for: "tt-seed" }, T("tt_seed")), seed, h("div", { class: "hint", id: "tt-seed-hint" }, T("tt_seed_hint"))));
    boxes.steps = steps; boxes.stepsHint = stepsHint;

    const block = (id, key, kids) => h("div", { class: "tt-block", role: "group", "aria-labelledby": "tt-b-" + id }, h("h5", { id: "tt-b-" + id }, T(key)), ...kids);
    const card = h("div", { class: "tt-card", role: "group", "aria-labelledby": "tt-h" }, ...top,
      block("text", "tt_b_text", [h("p", { class: "hint" }, T("tt_text_hint")), stories, h("div", { class: "tt-row" }, fileBtn), fileOut]),
      block("size", "tt_b_size", [h("div", { role: "radiogroup", "aria-label": T("tt_size_aria") }, ...radios), fields, est]),
      block("run", "tt_b_run", [mk("act"), mk("state"), mk("curve"), mk("samples"), mk("done")]),
      block("models", "tt_models_h", [mk("models")]));
    root.replaceChildren(card);
    paintForm();
    paint();
  }

  // the estimate and the hint of the steps follow the chosen size and the typed steps (text only: no field is rebuilt)
  function paintForm() {
    if (!boxes.est) return;
    const z = C.size();
    const n = stepsOf(S.steps, z, S.limits);
    const e = estimate(z, n);
    if (boxes.steps && z) boxes.steps.placeholder = String(z.steps);
    if (boxes.stepsHint) boxes.stepsHint.textContent = z ? T("tt_steps_hint", { n: z.steps, tokens: num(z.batch) * num(z.seq) }) : "";
    const kids = [];
    if (e) kids.push(h("p", { class: "tt-note", id: "tt-estimate" }, T("tt_est", { time: fmtDur(e.seconds), mem: e.mem_mb, steps: n })), h("p", { class: "hint tt-note" }, T("tt_est_prep")));
    if (z) kids.push(h("p", { class: "hint tt-note" }, T("tt_loss_what", { random: randomLoss(z) })));
    boxes.est.replaceChildren(...kids);
  }

  // ---------------------------------------------------------------------------------------- the parts that change
  function paintAct() {
    const a = boxes.act; if (!a) return;
    const r = S.run, why = C.why();
    const sig = [why ? why.key : "", r ? r.status : "", r ? r.wanted || "" : "", r && r.can_resume ? 1 : 0, S.busyStart ? 1 : 0, S.startErr, S.actErr, S.damaged].join("|");
    if (painted.act === sig) return;
    painted.act = sig;
    const row = h("div", { class: "tt-row" }, btn("tt-start", "tt_start", () => C.start().then(poll), why ? "1" : ""));
    if (isActive(r) && !r.wanted) row.append(btn("tt-pause", "tt_pause", () => C.control("pause").then(poll), "", "sec"));
    if (canResume(r)) row.append(btn("tt-resume", "tt_resume", () => C.control("resume").then(poll), "", "sec"));
    if ((isActive(r) && r.wanted !== "stop") || canResume(r)) row.append(btn("tt-stop", "tt_stop", () => { if (confirm(T("tt_stop_confirm"))) C.control("stop").then(poll); }, "", "sec"));
    const kids = [row];
    if (S.startErr) kids.push(h("p", { class: "tt-err", role: "alert", id: "tt-start-err" }, S.startErr));
    if (S.actErr) kids.push(h("p", { class: "tt-err", role: "alert", id: "tt-act-err" }, S.actErr));
    if (why && why.key !== "tt_why_busy") kids.push(h("p", { class: "hint", id: "tt-start-why" }, T(why.key, why.vars)));
    if (S.damaged > 0) kids.push(h("p", { class: "hint tt-note", id: "tt-damaged" }, T("tt_damaged", { n: S.damaged })));
    setBlock(a, kids);
  }

  function paintState(r, sig) {
    const b = boxes.state; if (!b || painted.state === sig) return;
    painted.state = sig;
    const kids = [];
    if (r) {
      const sk = stateKey(r);
      kids.push(h("p", { class: "tt-state", id: "tt-state" }, T(sk.key, sk.vars)));
      if (isActive(r)) {
        const pr = h("progress", { max: "100", id: "tt-progress", "aria-label": T("tt_progress_aria") }); pr.value = progressPct(r);
        kids.push(pr);
        if (r.status === "training" && r.eta_s != null) kids.push(h("p", { class: "hint tt-note", id: "tt-eta" }, T("tt_eta", { time: fmtDur(r.eta_s) })));
      }
      if (r.restored) kids.push(h("p", { class: "hint tt-note", id: "tt-restored" }, T("tt_restored_note")));
      if (r.status === "paused" || r.status === "interrupted") kids.push(h("p", { class: "hint tt-note" }, T("tt_paused_note")));
      if (r.error) kids.push(h("p", { class: "tt-err", role: "alert", id: "tt-run-err" }, typeof tm === "function" ? tm(r.error) : r.error));
      if (r.step > 0) {
        const row = (k, v) => h("tr", {}, h("th", { scope: "row" }, T(k)), h("td", {}, v));
        kids.push(h("table", { id: "tt-numbers" }, h("caption", { class: "sr" }, T("tt_numbers_caption")), h("tbody", {},
          row("tt_n_loss", fmtLoss(r.loss)), row("tt_n_heldout", fmtLoss(r.heldout)), row("tt_n_speed", r.tokens_per_s == null ? "-" : String(Math.round(num(r.tokens_per_s)))))));
      }
    }
    b.replaceChildren(...kids);
  }

  function paintCurve(r, sig) {
    const b = boxes.curve; if (!b || painted.curve === sig) return;
    painted.curve = sig;
    const g = r ? curveGeom(r.curve, r.heldout_curve, CW, CH, PAD) : null;
    if (!g) { b.replaceChildren(); return; }
    const words = curveFacts(r).map((f) => T(f.key, f.vars)).join(" ");
    const x0 = PAD.l, x1 = CW - PAD.r, y0 = PAD.t, y1 = CH - PAD.b;
    const pic = sv("svg", { class: "tt-curve", viewBox: "0 0 " + CW + " " + CH, role: "img", "aria-label": T("tt_curve_aria", { text: words }), id: "tt-curve-svg" },
      sv("path", { class: "ax", d: "M" + x0 + " " + y0 + " L" + x0 + " " + y1 + " L" + x1 + " " + y1 }),
      sv("text", { x: x0 - 4, y: y0 + 10, "text-anchor": "end" }, fmtLoss(g.y1)), sv("text", { x: x0 - 4, y: y1, "text-anchor": "end" }, fmtLoss(g.y0)),
      sv("text", { x: x0, y: CH - 6, "text-anchor": "start" }, g.x0), sv("text", { x: x1, y: CH - 6, "text-anchor": "end" }, g.x1),
      sv("path", { class: "tr", d: g.path }),
      ...g.held.map((p) => sv("circle", { class: "hd", cx: p.x, cy: p.y, r: 4 })));
    b.replaceChildren(h("h5", { id: "tt-curve-h" }, T("tt_curve_h")), pic,
      h("p", { class: "hint tt-legend", "aria-hidden": "true" }, h("span", {}, h("span", { class: "tt-sw" }), T("tt_legend_train")), h("span", {}, h("span", { class: "tt-sw hd" }), T("tt_legend_held"))),
      h("p", { class: "hint tt-note", id: "tt-curve-words" }, words));
  }

  function paintSamples(r, sig) {
    const b = boxes.samples; if (!b || painted.samples === sig) return;
    painted.samples = sig;
    const list = r && Array.isArray(r.samples) ? r.samples.slice(-3).reverse() : [];
    if (!list.length) { b.replaceChildren(); return; }
    const z = sizeOf(S.sizes, r.size);
    const kids = [h("h5", { id: "tt-samples-h" }, T("tt_samples_h")), h("p", { class: "hint" }, T("tt_samples_hint", { n: z ? z.sample_every : "-" }))];
    for (const s of list) {
      kids.push(h("p", { class: "tt-note" }, h("strong", {}, T("tt_sample_at", { step: s.step }))),
        h("p", { class: "hint tt-note", id: "tt-sg-l-" + s.step }, T("tt_sample_greedy")), h("pre", { class: "tt-text", tabindex: "0", dir: "auto", id: "tt-sg-" + s.step, "aria-labelledby": "tt-sg-l-" + s.step }, s.greedy || T("tt_sample_empty")),
        h("p", { class: "hint tt-note", id: "tt-sd-l-" + s.step }, T("tt_sample_drawn")), h("pre", { class: "tt-text", tabindex: "0", dir: "auto", id: "tt-sd-" + s.step, "aria-labelledby": "tt-sd-l-" + s.step }, s.sampled || T("tt_sample_empty")));
    }
    setBlock(b, kids);
  }

  // the end: what was made, where it is, and in words why the chat has no button for it
  function paintDone(r, sig) {
    const b = boxes.done; if (!b || painted.done === sig) return;
    painted.done = sig;
    if (!r || r.status !== "done" || !r.model_id) { b.replaceChildren(); return; }
    const show = btn("tt-reveal", "tt_reveal", () => C.reveal(r.model_id), "", "sec");
    setBlock(b, [h("h5", { id: "tt-done-h" }, T("tt_done_h")),
      h("p", { class: "tt-note", id: "tt-done-what" }, T("tt_done_what", { name: r.name, params: fmtMillions(r.params), vocab: r.vocab == null ? "-" : r.vocab, size: fmtMB(r.bytes) })),
      h("div", { class: "tt-row" }, show),
      h("h5", { id: "tt-use-h" }, T("tt_use_h")), h("p", { class: "tt-warn", id: "tt-no-chat", role: "note" }, T("tt_no_chat")), h("p", { class: "hint tt-note", id: "tt-use-api" }, T("tt_use_api"))]);
  }

  function paintModels() {
    const b = boxes.models; if (!b) return;
    const sig = (typeof LANG === "string" ? LANG : "") + "|" + S.models.map((m) => m.id).join(",");
    if (painted.models === sig) return;
    painted.models = sig;
    if (!S.models.length) { b.replaceChildren(h("p", { class: "hint", id: "tt-models-none" }, T("tt_models_none"))); return; }
    setBlock(b, [h("ul", { class: "tt-models", id: "tt-models-list" }, ...S.models.map((m) => {
      const v = modelVars(m, dateOf(m.created));
      const show = h("button", { type: "button", class: "btn sec sm", id: "tt-reveal-" + m.id, "aria-label": T("tt_reveal_aria", { name: v.name }) }, T("tt_reveal"));
      show.onclick = () => C.reveal(m.id);
      return h("li", {}, h("span", {}, T("tt_model_line", v)), " ", show);
    }))]);
  }

  function paint() {
    if (!root || !S.loaded || !boxes.act) return;
    const r = S.run, g = sigs(r);
    paintAct();
    paintState(r, g.state);
    paintCurve(r, g.curve);
    paintSamples(r, g.samples);
    paintDone(r, g.done);
    paintModels();
  }

  // ---------------------------------------------------------------------------------------- polling and wiring
  function poll() {
    if (timer || !isActive(S.run)) return;
    timer = setTimeout(async function tick() {
      timer = 0;
      if (!isOpen()) return;
      await C.tick();
      if (isActive(S.run) && !timer) timer = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  async function activate() {
    if (!root) return;
    if (!S.loaded) render();
    await C.load();
    render();
    poll();
  }

  function init() {
    root = document.getElementById("tiny-screen");
    const tabBtn = document.getElementById("t-lora");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: painted again from the state (what was typed stays in S); chained after the other cards of the Customize screen
  const prevRelang = window.loraRelang;
  window.loraRelang = function () { if (typeof prevRelang === "function") prevRelang(); if (root && S.loaded) render(); };
  init();
})();
