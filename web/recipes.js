// Recipes (A18-RECIPES-1): the "Recipes" screen. A recipe is a fixed list of steps (take the text, ask the model, translate, save to a file) that a
// person builds and runs from the screen; the user never sees or edits a file. The steps run in the server (`/api/recipes/*`, loopback owner only,
// one model request at a time); this file is only the page. The pure logic (names, validation, moving steps, what to announce) is at the top and is
// exported for `tools/recipes.test.js`; the DOM part starts after the `module.exports` guard.
// Accessibility: a vertical list of cards (no node graph), real buttons, labels on every field, progress goes through announce() ONLY when the step
// or the state changes (never on every poll and never for the part counter), the progress list is rebuilt only when its signature changes.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const ST = RecSteps; // web/recipes-steps.js: what each step takes and gives, the model of a step, the new steps
  const KINDS = ["ask", "translate", "describe", "transcribe", "image", "speak", "sheet", "search", "find_photos", "rank", "if", "for_each", "join", "ask_person", "save"];
  const SOURCES = ["any", "text", "file", "table", "image", "audio", "folder"];
  const TESTS = ["contains", "not_contains", "longer_than", "shorter_than"];
  const MAX_TEST = 200, MAX_QUESTION = 1000, MIN_EVERY = 15, MAX_EVERY = 10080, MAX_IMPORT_BYTES = 64 * 1024;
  const LANGUAGES = ["English", "Portuguese", "Spanish", "French", "German", "Italian", "Dutch", "Russian", "Chinese", "Japanese", "Korean", "Arabic", "Hindi", "Turkish", "Polish", "Ukrainian", "Vietnamese", "Indonesian", "Swahili", "Greek"];
  const DEFAULT_LIMITS = { max_steps: 12, max_prompt: 4000, max_title: 80, max_desc: 400, max_filename: 100, extensions: ["txt", "md", "csv", "json", "html", "png", "webp", "wav"], max_recipes: 200 };
  const RESERVED_IDS = ["run", "new", "schedules", "import", "check", "models"];
  const DEVICE_NAMES = ["con", "prn", "aux", "nul"];

  // an id for a new recipe from its title: a-z, 0-9 and "-", unique among `taken`
  function slugify(title, taken) {
    const used = new Set(taken || []);
    let base = String(title || "").normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "").slice(0, 40).replace(/-+$/g, "");
    if (!base || RESERVED_IDS.includes(base)) base = "recipe";
    let id = base, n = 2;
    while (used.has(id) || RESERVED_IDS.includes(id)) id = base + "-" + n++;
    return id;
  }

  // the same rule as `valid_filename` in src/recipes/mod.rs (the server decides; this only tells the person early)
  function validFilename(name, exts, max) {
    const s = String(name == null ? "" : name);
    const list = exts || DEFAULT_LIMITS.extensions;
    if (!s || [...s].length > (max || DEFAULT_LIMITS.max_filename) || s === "." || s === "..") return false;
    if (s.startsWith(".") || s.endsWith(".") || s.startsWith(" ") || s.endsWith(" ") || s.includes("..")) return false;
    if (/[\u0000-\u001f\u007f/\\:*?"<>|]/.test(s)) return false;
    const i = s.lastIndexOf(".");
    if (i <= 0) return false;
    const stem = s.slice(0, i), ext = s.slice(i + 1).toLowerCase();
    if (!list.includes(ext)) return false;
    const dev = stem.split(".")[0].replace(/\s+$/, "").toLowerCase();
    if (DEVICE_NAMES.includes(dev)) return false;
    if (/^(com|lpt)[1-9]$/.test(dev)) return false;
    return true;
  }

  function newStep(kind) {
    if (kind === "input") return { kind: "input", source: "any", label: "" };
    if (kind === "ask") return { kind: "ask", prompt: "", map: false, temperature: 0.2 };
    if (kind === "translate") return { kind: "translate", language: "English" };
    if (kind === "save") return { kind: "save", name: "result.txt" };
    if (kind === "if") return { kind: "if", test: "contains", text: "", chars: 100 };
    if (kind === "sheet") return { kind: "sheet", question: "" };
    if (kind === "search") return { kind: "search", query: "{input}" };
    const more = ST.newStep(kind);
    if (more) return more;
    throw new Error("unknown step kind " + kind);
  }
  function blankRecipe(id, title) {
    return { version: 1, id: id || "", title: title || "", description: "", steps: [newStep("input"), newStep("ask"), newStep("save")] };
  }
  const clone = (o) => JSON.parse(JSON.stringify(o));
  // a copy for editing: a new id, "(copy)" after the title, a ready-made recipe becomes a normal one
  function copyOf(recipe, taken, suffix) {
    const c = clone(recipe);
    delete c.builtin;
    c.title = (String(recipe.title || "") + " " + (suffix || "(copy)")).trim().slice(0, DEFAULT_LIMITS.max_title);
    c.id = slugify(c.title, taken);
    return c;
  }

  function canAdd(steps, max) { return steps.length < (max || DEFAULT_LIMITS.max_steps); }
  function addStep(steps, kind, max) {
    if (!KINDS.includes(kind) || !canAdd(steps, max)) return steps;
    const before = ST.flow(steps).kinds;
    return steps.concat([ST.fitted(newStep(kind), before[before.length - 1], (steps[0] || {}).source)]);
  }
  // step 0 is the input: it cannot be removed and nothing moves above it
  function removeStep(steps, i) {
    if (i <= 0 || i >= steps.length) return steps;
    return steps.slice(0, i).concat(steps.slice(i + 1));
  }
  function moveStep(steps, i, dir) {
    const j = i + dir;
    if (i <= 0 || j <= 0 || i >= steps.length || j >= steps.length) return steps;
    const out = steps.slice();
    const tmp = out[i]; out[i] = out[j]; out[j] = tmp;
    return out;
  }

  // the problems of a draft, as [{key, vars}] (empty = it can be saved)
  function validate(r, lim) {
    const L = Object.assign({}, DEFAULT_LIMITS, lim || {});
    const out = [];
    if (!String(r.title || "").trim()) out.push({ key: "rec_p_title", vars: {} });
    const steps = r.steps || [];
    if (steps.length < 2 || steps.length > L.max_steps) out.push({ key: "rec_p_steps", vars: { max: L.max_steps } });
    const source = (steps[0] && steps[0].source) || "any";
    if (source === "table" && !steps.some((s) => s.kind === "sheet")) out.push({ key: "rec_p_table", vars: {} });
    steps.forEach((s, i) => {
      const n = i + 1;
      out.push(...ST.stepProblems(s, n, L));
      if (s.kind === "if") {
        if (i + 1 >= steps.length || steps[i + 1].kind === "if") out.push({ key: "rec_p_if_next", vars: { n } });
        if (s.test === "contains" || s.test === "not_contains") {
          const w = String(s.text || "");
          if (!w.trim() || [...w].length > MAX_TEST) out.push({ key: "rec_p_if_text", vars: { n } });
        } else if (!(Number.isInteger(s.chars) && s.chars >= 1 && s.chars <= 600000)) out.push({ key: "rec_p_if_chars", vars: { n } });
        return;
      }
      if (s.kind === "sheet") {
        const q = String(s.question || "");
        if (!q.trim() || [...q].length > MAX_QUESTION) out.push({ key: "rec_p_question", vars: { n } });
        else if (source !== "table") out.push({ key: "rec_p_sheet_input", vars: { n } });
        return;
      }
      if (s.kind === "search") {
        const q = String(s.query || "");
        if (!q.trim() || q.length > L.max_prompt) out.push({ key: "rec_p_question", vars: { n } });
        return;
      }
      if (s.kind === "ask") {
        const p = String(s.prompt || ""), prev = p.includes("{previous}"), inp = p.includes("{input}");
        if (!p.trim()) out.push({ key: "rec_p_prompt", vars: { n } });
        else if (p.length > L.max_prompt) out.push({ key: "rec_p_len", vars: { n, max: L.max_prompt } });
        else if (!prev && !inp) out.push({ key: "rec_p_placeholder", vars: { n } });
        else if (s.map && (!prev || inp)) out.push({ key: "rec_p_map", vars: { n } });
      } else if (s.kind === "translate") {
        if (!String(s.language || "").trim()) out.push({ key: "rec_p_language", vars: { n } });
      } else if (s.kind === "save") {
        if (!validFilename(s.name, L.extensions, L.max_filename)) out.push({ key: "rec_p_file", vars: { n } });
      }
    });
    // the steps have to fit together; a file name that is wrong anyway is not reported twice
    if (steps.length) out.push(...ST.flow(steps).problems.filter((p) => p.key !== "rec_p_ext" || !out.some((x) => x.key === "rec_p_file" && x.vars.n === p.vars.n)));
    return out;
  }

  // why the Start button is off ("" = it can start); `st` = { input: {mode, text, file}, outDir, engineReady, running }
  function whyNotRun(recipe, st) {
    if (st.running) return "rec_why_busy";
    if (st.engineReady === false && ST.needsLoaded(recipe)) return "rec_why_engine";
    const src = (recipe.steps[0] && recipe.steps[0].source) || "any";
    const hasFile = !!(st.input && st.input.file), hasText = !!(st.input && String(st.input.text || "").trim());
    const ok = src === "text" ? hasText : ["file", "table", "image", "audio", "folder"].includes(src) ? hasFile : (hasFile || hasText);
    if (!ok) return "rec_why_input";
    if (recipe.steps.some((s) => s.kind === "search") && !st.indexId) return "rec_why_index";
    if (recipe.steps.some((s) => s.kind === "save") && !st.outDir) return "rec_why_folder";
    return "";
  }

  // The one thing to announce when the state of a run moved from `prev` to `next` (null = nothing). The part counter of a long step never speaks.
  function announceFor(prev, next) {
    if (!next) return null;
    const total = (next.steps || []).length;
    const fresh = !prev || prev.run !== next.run;
    if (next.status === "running") {
      if (fresh) return { key: "rec_a_start", vars: {} };
      const news = ST.loopNews(prev, next); // the steps that are repeated for each file are not announced one by one
      if (news !== undefined) return news;
      if (prev.current !== next.current || prev.status !== "running") return { key: "rec_a_step", vars: { n: next.current + 1, total, kind: next.steps[next.current] ? next.steps[next.current].kind : "" } };
      return null;
    }
    if (!fresh && prev.status === next.status && prev.current === next.current) return null;
    if (next.status === "done") return { key: "rec_a_done", vars: {} };
    if (next.status === "failed") return { key: "rec_a_failed", vars: { n: next.current + 1 } };
    if (next.status === "cancelled") return { key: "rec_a_cancelled", vars: {} };
    if (next.status === "waiting") return { key: "rec_a_waiting", vars: {} };
    return null;
  }

  // everything that is painted in the progress list: when it does not change the list is not rebuilt
  function viewSig(v) {
    if (!v) return "";
    return [v.run, v.status, v.current, v.error || "", v.saved || ""].join("|") + "#" + (v.steps || []).map((s) => [s.status, s.piece, s.pieces, s.result_chars, s.detail || "", s.error || ""].join(",")).join(";") + "#" + ST.sig(v);
  }

  // the key of the ready-made recipe's own text (the file only has English), falling back to the English from the server
  function builtinKey(id, part) { return "rec_bi_" + String(id).replace(/-/g, "_") + "_" + part; }

  // what an exported file holds: the steps and their texts only (no id, no path: files and folders are chosen on the computer that runs it)
  function exportOf(recipe) {
    const r = clone(recipe);
    return { format: "buriti-recipe", version: 1, recipe: { version: 1, title: r.title, description: r.description || "", steps: r.steps } };
  }

  // the plain-language preview of an imported recipe: per step a sentence (key + values) and, when there is one, the exact text it carries
  function previewOf(recipe) {
    return recipe.steps.map((s) => {
      const more = ST.preview(s);
      if (more) return more;
      if (s.kind === "input") return { kind: s.kind, key: `rec_pv_input_${s.source}`, vars: {}, text: s.label || "" };
      if (s.kind === "ask") return { kind: s.kind, key: s.map ? "rec_pv_ask_map" : "rec_pv_ask", vars: {}, text: s.prompt };
      if (s.kind === "translate") return { kind: s.kind, key: "rec_pv_translate", vars: { language: s.language }, text: "" };
      if (s.kind === "sheet") return { kind: s.kind, key: "rec_pv_sheet", vars: {}, text: s.question };
      if (s.kind === "search") return { kind: s.kind, key: "rec_pv_search", vars: {}, text: s.query };
      if (s.kind === "save") return { kind: s.kind, key: "rec_pv_save", vars: { name: s.name }, text: "" };
      if (s.test === "contains" || s.test === "not_contains") return { kind: s.kind, key: `rec_pv_if_${s.test}`, vars: {}, text: s.text };
      return { kind: s.kind, key: `rec_pv_if_${s.test}`, vars: { n: s.chars }, text: "" };
    });
  }

  // the timing of a new schedule from the form: null = not usable (the server decides again)
  function timingOf(mode, minutes, at) {
    if (mode === "daily") {
      const m = /^([0-9]{1,2}):([0-9]{2})$/.exec(String(at || ""));
      return m && Number(m[1]) < 24 && Number(m[2]) < 60 ? { every_minutes: 0, at: String(at) } : null;
    }
    const n = Number(minutes);
    return Number.isInteger(n) && n >= MIN_EVERY && n <= MAX_EVERY ? { every_minutes: n, at: "" } : null;
  }

  const Logic = { TESTS, exportOf, previewOf, timingOf, MIN_EVERY, KINDS, SOURCES, LANGUAGES, DEFAULT_LIMITS, slugify, validFilename, newStep, blankRecipe, copyOf, canAdd, addStep, removeStep, moveStep, validate, whyNotRun, announceFor, viewSig, builtinKey };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the screen
  const TICK_MS = 700;
  let LIM = DEFAULT_LIMITS;
  const S = {
    view: "list",        // list | edit | run
    recipes: null,       // [{id, title, description, steps, builtin}]
    loadErr: "",
    draft: null, isNew: false, problems: [], saveErr: "",
    inFor: "any", runRecipe: null, in: { mode: "text", text: "", file: "" }, outDir: "", run: null, runErr: "", sig: "", open: {}, engineReady: true, polling: 0,
    modelName: "", snap: "", notice: "", offer: null, plan: null, planErr: "", planSeq: 0, answer: "", importCheck: null,
    indexes: [], indexId: "", sched: null, schedErr: "", imported: null, importErr: "", form: { mode: "every", minutes: "60", at: "08:00" },
  };
  let root = null, built = false, progressBox = null, actionsBox = null, whyEl = null, startBtn = null;

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const baseName = (p) => String(p || "").split(/[\\/]/).pop();
  const isSession = (e) => !!e && e.name === "SessionError";
  const hasKey = (k) => typeof I18N !== "undefined" && I18N.en && I18N.en[k] != null;
  const ids = () => (S.recipes || []).map((r) => r.id);
  const recName = (r) => (r.builtin && hasKey(builtinKey(r.id, "t")) ? T(builtinKey(r.id, "t")) : r.title);
  const recDesc = (r) => (r.builtin && hasKey(builtinKey(r.id, "d")) ? T(builtinKey(r.id, "d")) : r.description || "");

  function injectCss() {
    if (document.getElementById("rec-css")) return;
    document.head.append(h("style", { id: "rec-css" }, `
      #rec-screen .rec-card { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px 16px; margin-top:12px; }
      #rec-screen .rec-card h4, #rec-screen .rec-card h3 { margin:0 0 4px; }
      #rec-screen .rec-field { display:flex; flex-direction:column; gap:4px; margin-top:10px; }
      #rec-screen .rec-field textarea, #rec-screen .rec-field input[type=text], #rec-screen .rec-field select { width:100%; box-sizing:border-box; }
      #rec-screen .rec-steps { list-style:none; margin:0; padding:0; }
      #rec-screen .rec-badge { display:inline-block; font-size:.8rem; border:1px solid var(--line); border-radius:999px; padding:1px 8px; margin-inline-start:6px; color:var(--muted); }
      #rec-screen .rec-state { font-weight:600; }
      #rec-screen .rec-err { color:var(--err); }
      #rec-screen pre.rec-out { white-space:pre-wrap; word-break:break-word; max-height:18rem; overflow:auto; margin:6px 0 0; padding:8px; border:1px solid var(--line); border-radius:8px; }
      #rec-screen .card > h4 { margin:0 0 6px; }
      #rec-screen h4.rec-h { margin:18px 0 0; }
      #rec-screen .rec-kinds { margin:6px 0 0; padding-inline-start:22px; }
      #rec-screen .rec-kinds li { margin:3px 0; }
      #rec-screen .rec-addbar { display:flex; flex-wrap:wrap; gap:8px; margin-top:8px; }
      #rec-screen .rec-actions { display:flex; flex-wrap:wrap; gap:8px; justify-content:flex-end; margin-top:20px; }
      #rec-screen .rec-note { margin:10px 0 0; }
      #rec-screen .rec-model-use { margin:8px 0 0; padding:10px 14px; border:1px solid var(--accent); border-radius:8px; background:var(--user); color:var(--fg); overflow-wrap:anywhere; }
      #rec-screen .rec-model-name { font-size:1.05rem; }
      /* the cards of a run take the colour of their state (contrast of the text on each background is at least 4.5:1 in both themes; the state is also written in words) */
      #rec-screen .rec-card.rec-st-done { background:#e1f2e6; border-color:#9fd0ae; }
      #rec-screen .rec-card.rec-st-running { background:var(--warn); border-color:var(--warn-line); }
      #rec-screen .rec-card.rec-st-failed { background:#fde7e5; border-color:#e2a19b; }
      :root[data-theme="dark"] #rec-screen .rec-card.rec-st-done { background:#1d3526; border-color:#2f6a46; }
      :root[data-theme="dark"] #rec-screen .rec-card.rec-st-failed { background:#3b201e; border-color:#7a3a35; }
      #rec-leave .mi { padding:16px 20px; overflow-wrap:anywhere; }
      ${ST.CSS}
      @media (max-width:600px) { #rec-screen .row .btn { flex:1 1 auto; } #rec-screen .rec-card { padding:10px 12px; } #rec-screen .rec-actions .btn { flex:1 1 auto; } }
    `));
  }

  // ---------------------------------------------------------------------------------------- data
  async function load() {
    try {
      const j = await (await api("/recipes")).json();
      S.recipes = j.recipes || [];
      LIM = Object.assign({}, DEFAULT_LIMITS, j.limits || {});
      S.loadErr = "";
    } catch (e) {
      if (isSession(e)) return;
      S.loadErr = errText(e);
    }
  }
  async function fetchRun() {
    try {
      const j = await (await api("/recipes/run")).json();
      return j.run || null;
    } catch (e) { return null; }
  }
  async function refreshEngine() {
    try {
      const j = await (await api("/engine/status")).json();
      S.engineReady = j.state === "ready";
    } catch (e) { /* keep the last value */ }
    // the name of the model that the recipes will use (the one loaded for the chat)
    S.modelName = "";
    if (S.engineReady) {
      try {
        const j = await (await api("/loaded")).json();
        const m = (j.models || [])[0];
        if (m && m.name) S.modelName = baseName(m.name);
      } catch (e) { /* the name is only a courtesy */ }
    }
  }

  // the installed models that the editor offers (asked again each time the editor opens)
  async function loadOffer() {
    try { S.offer = await (await api("/recipes/models")).json(); }
    catch (e) { if (!isSession(e)) S.offer = null; }
  }
  const kit = () => ({ T, field, errText, LIM });

  // ---------------------------------------------------------------------------------------- views
  function render() {
    if (!root) return;
    injectCss();
    built = true;
    let body;
    if (S.view === "edit") body = renderEdit();
    else if (S.view === "run") body = renderRun();
    else if (S.view === "import") body = renderImport();
    else body = renderList();
    root.replaceChildren(h("h3", { id: "rec-h", class: "sr" }, T("rec_title")), body);
  }

  function renderList() {
    const ok = S.engineReady !== false;
    // the first card: what recipes are, what they can do, which model they use, and the button to start
    const kinds = ["input"].concat(KINDS).map((k) => h("li", {}, h("strong", {}, T("rec_s_" + k)), ": " + T("rec_d_" + k)));
    const top = [h("h4", {}, T("rec_title")), h("p", { class: "hint" }, T("rec_intro")), h("p", { class: "hint" }, T("rec_slow")),
      h("h4", { id: "rec-how-h", class: "rec-note" }, T("rec_how_h")), h("p", { class: "hint" }, T("rec_how_intro", { max: LIM.max_steps })), h("ul", { class: "rec-kinds" }, ...kinds),
      h("p", { class: "hint" }, T("rec_how_example")), h("p", { class: "hint" }, T("rec_how_where"))];
    if (S.loadErr) top.push(h("p", { class: "rec-err", role: "alert" }, S.loadErr));
    if (S.notice) top.push(h("p", { class: "rec-state", id: "rec-notice", role: "status" }, S.notice));
    const goModels = h("button", { type: "button", class: "btn", id: "rec-go-models" }, T("rec_model_btn"));
    goModels.onclick = () => { const b = document.getElementById("t-models"); if (b) b.click(); };
    const warn = ok ? null : h("div", { class: "card warn", id: "rec-model-warn", role: "status" }, h("p", { style: "margin:0" }, T("rec_model_none")), h("div", { class: "row" }, goModels));
    // the model that will be used goes on its own line, highlighted: the name is the piece of information the person needs
    const useLine = () => {
      const [before, after] = T("rec_model_use", { name: "\u0001" }).split("\u0001");
      return h("p", { class: "rec-model-use", id: "rec-model-use" }, before || "", h("strong", { class: "rec-model-name" }, S.modelName), after || "");
    };
    const note = ok ? h("div", {}, h("p", { class: "hint", id: "rec-model-note" }, T("rec_model_note")), S.modelName ? useLine() : null) : null;
    const newBtn = h("button", { type: "button", class: "btn", id: "rec-new" }, T("rec_new"));
    newBtn.setAttribute("aria-disabled", ok ? "false" : "true");
    newBtn.onclick = () => { if (!ok) { announce(T("rec_model_none")); return; } openEditor(null); };
    if (!S.recipes) { top.push(h("p", { class: "hint" }, T("rec_loading"))); return h("div", {}, h("div", { class: "card" }, ...top)); }
    const mine = S.recipes.filter((r) => !r.builtin), ready = S.recipes.filter((r) => r.builtin);
    const sect = (hid, titleKey, list, empty) => h("div", { role: "group", "aria-labelledby": hid },
      h("h4", { id: hid, class: "rec-h" }, T(titleKey)),
      list.length ? h("ul", { class: "rec-steps" }, ...list.map((r) => recipeCard(r, ok))) : h("p", { class: "hint" }, empty));
    const file = h("input", { type: "file", id: "rec-import-file", accept: ".json,application/json" });
    file.onchange = () => { const f = file.files && file.files[0]; if (f) importFile(f); };
    const imp = h("div", { class: "rec-field" }, h("label", { for: "rec-import-file" }, T("rec_import")), file);
    if (S.importErr) imp.append(h("p", { class: "rec-err", role: "alert" }, S.importErr));
    return h("div", {}, h("div", { class: "card" }, ...top, ...(note ? [note] : []), h("div", { class: "row" }, newBtn), imp), ...(warn ? [warn] : []), scheduleCard(),
      sect("rec-mine-h", "rec_list_h", mine, T("rec_none")), sect("rec-ready-h", "rec_ready_h", ready, ""));
  }

  function recipeCard(r, ready) {
    const name = recName(r), ok = ready || !ST.needsLoaded(r); // a recipe that never asks the loaded model runs without one
    const guard = (b, go) => { b.setAttribute("aria-disabled", ok ? "false" : "true"); b.onclick = () => { if (!ok) { announce(T("rec_model_none")); return; } go(); }; return b; };
    const run = guard(h("button", { type: "button", class: "btn sm", "aria-label": T("rec_run_aria", { name }) }, T("rec_run")), () => openRun(r));
    const copy = guard(h("button", { type: "button", class: "btn sec sm", "aria-label": T("rec_copy_aria", { name }) }, T("rec_copy")), () => openEditor(copyOf(Object.assign({}, r, { title: name }), ids(), T("rec_copy_suffix")), true));
    const exp = h("button", { type: "button", class: "btn sec sm", "aria-label": T("rec_export_aria", { name }) }, T("rec_export"));
    exp.onclick = () => exportRecipe(r, name);
    const acts = [run, copy, exp];
    if (!r.builtin) {
      const edit = guard(h("button", { type: "button", class: "btn sec sm", "aria-label": T("rec_edit_aria", { name }) }, T("rec_edit")), () => openEditor(r));
      const del = h("button", { type: "button", class: "btn sec sm", "aria-label": T("rec_delete_aria", { name }) }, T("rec_delete"));
      del.onclick = () => deleteRecipe(r, name);
      acts.splice(1, 0, edit);
      acts.push(del);
    }
    return h("li", { class: "rec-card" },
      h("h4", {}, name, r.builtin ? h("span", { class: "rec-badge" }, T("rec_builtin_badge")) : null),
      recDesc(r) ? h("p", { class: "hint" }, recDesc(r)) : null,
      h("p", { class: "hint" }, T("rec_n_steps", { n: r.steps.length }) + ": " + r.steps.map((s) => T("rec_s_" + s.kind)).join(" > ")),
      h("div", { class: "row" }, ...acts));
  }

  async function deleteRecipe(r, name) {
    if (!window.confirm(T("rec_delete_confirm", { name }))) return;
    try {
      await api("/recipes/" + encodeURIComponent(r.id), { method: "DELETE" });
      await load(); render(); announce(T("rec_deleted"));
      const b = document.getElementById("rec-new"); if (b) b.focus();
    } catch (e) { if (!isSession(e)) { S.loadErr = errText(e); render(); announce(S.loadErr); } }
  }

  // ---------------------------------------------------------------------------------------- export and import
  function exportRecipe(r, name) {
    const data = exportOf(Object.assign({}, r, { title: name, description: recDesc(r) }));
    const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }));
    const a = h("a", { href: url, download: r.id + ".buriti-recipe.json" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    announce(T("rec_exported"));
  }

  async function importFile(f) {
    S.importErr = ""; S.imported = null; S.notice = "";
    try {
      if (f.size > MAX_IMPORT_BYTES) throw new Error(T("rec_import_big"));
      const text = await f.text();
      const j = await (await post("/recipes/import", { text })).json();
      S.imported = j.recipe; S.importCheck = j.check || null; S.view = "import"; render(); announce(T("rec_import_h"));
      const head = document.getElementById("rec-imp-h"); if (head) head.focus();
    } catch (e) {
      if (isSession(e)) return;
      S.importErr = errText(e); S.view = "list"; render(); announce(S.importErr);
    }
  }

  // nothing is saved until the person presses the accept button; every text of the file is shown as plain text
  function renderImport() {
    const r = S.imported;
    const items = previewOf(r).map((p, i) => h("li", { class: "rec-card" },
      h("h4", {}, T("rec_step_n", { n: i + 1, total: r.steps.length }) + ": " + T("rec_s_" + p.kind)),
      h("p", {}, T(p.key, p.vars)), p.text ? h("pre", { class: "rec-out" }, p.text) : null,
      ST.namedModel(r.steps[i]) ? h("p", { class: "hint" }, T("rec_pv_model", { name: ST.namedModel(r.steps[i]) })) : null));
    const far = ST.reach(r);
    const use = [T(far.reads)];
    if (far.many) use.push(T("rec_use_many"));
    if (far.photos) use.push(T("rec_use_photos"));
    use.push(far.writes.length ? T("rec_use_writes", { names: far.writes.join(" - ") }) : T("rec_use_no_file"));
    const accept = h("button", { type: "button", class: "btn", id: "rec-imp-accept" }, T("rec_import_accept"));
    accept.onclick = async () => {
      try {
        await api("/recipes/" + encodeURIComponent(r.id), { method: "PUT", body: JSON.stringify(r) });
        await load();
        S.imported = null; S.notice = T("rec_saved_named", { name: r.title }); S.view = "list"; render(); announce(S.notice);
        const n = document.getElementById("rec-notice"); if (n) { n.setAttribute("tabindex", "-1"); n.focus(); }
      } catch (e) { if (!isSession(e)) { S.importErr = errText(e); S.view = "list"; render(); announce(S.importErr); } }
    };
    const cancel = h("button", { type: "button", class: "btn sec", id: "rec-imp-cancel" }, T("rec_import_cancel"));
    cancel.onclick = () => { S.imported = null; S.view = "list"; render(); const b = document.getElementById("rec-new"); if (b) b.focus(); };
    return h("div", {},
      h("div", { class: "card" }, h("h4", { id: "rec-imp-h", tabindex: "-1" }, T("rec_import_h")), h("p", { class: "hint" }, T("rec_import_note")),
        h("p", {}, h("strong", {}, r.title)), r.description ? h("p", { class: "hint" }, r.description) : null),
      h("div", { class: "card", role: "group", "aria-labelledby": "rec-use-h" }, h("h4", { id: "rec-use-h" }, T("rec_use_h")), h("ul", { class: "rec-kinds" }, ...use.map((x) => h("li", {}, x))), ...(S.importCheck ? ST.planBox(S.importCheck, kit()) : [])),
      h("ol", { class: "rec-steps" }, ...items), h("div", { class: "rec-actions" }, accept, cancel));
  }

  // ---------------------------------------------------------------------------------------- scheduled runs
  async function loadSchedules() {
    try { S.sched = await (await api("/recipes/schedules")).json(); }
    catch (e) { if (!isSession(e)) S.schedErr = errText(e); }
  }

  async function changeSchedules(path, opts, say, focusId) {
    S.schedErr = "";
    try {
      S.sched = await (await api(path, opts)).json();
      render(); if (S.view === "run") { paintProgress(); if (actionsBox) delete actionsBox.dataset.key; paintActions(); }
      announce(say);
      const el = document.getElementById(focusId); if (el) el.focus();
    } catch (e) { if (!isSession(e)) { S.schedErr = errText(e); render(); if (S.view === "run") { paintProgress(); paintActions(); } announce(S.schedErr); } }
  }

  function scheduleCard() {
    const s = S.sched;
    if (!s || (!s.on && !(s.items || []).length)) return null;
    const flip = h("button", { type: "button", class: s.on ? "btn sec" : "btn", id: "rec-sched-switch" }, T(s.on ? "rec_sched_off_btn" : "rec_sched_on_btn"));
    flip.onclick = () => changeSchedules("/recipes/schedules/switch", { method: "POST", body: JSON.stringify({ on: !s.on }) }, T(s.on ? "rec_sched_now_off" : "rec_sched_now_on"), "rec-sched-switch");
    const rows = s.items.map((it, i) => {
      const r = (S.recipes || []).find((x) => x.id === it.recipe_id), name = r ? recName(r) : it.recipe_id;
      const when = it.every_minutes ? T("rec_sched_every", { n: it.every_minutes }) : T("rec_sched_daily", { at: it.at });
      const state = !s.on ? T("rec_sched_is_off") : !it.enabled ? T("rec_sched_paused") : T("rec_sched_next", { time: new Date(it.next_run * 1000).toLocaleString() });
      const last = it.last_status ? T("rec_sched_last", { time: new Date(it.last_run * 1000).toLocaleString(), state: T("rec_sched_st_" + it.last_status) }) : "";
      const pause = h("button", { type: "button", class: "btn sec sm", id: "rec-sched-p" + i, "aria-label": T(it.enabled ? "rec_sched_pause_aria" : "rec_sched_resume_aria", { name }) }, T(it.enabled ? "rec_sched_pause" : "rec_sched_resume"));
      pause.onclick = () => changeSchedules("/recipes/schedules/" + encodeURIComponent(it.id) + "/enable", { method: "POST", body: JSON.stringify({ on: !it.enabled }) }, T(it.enabled ? "rec_sched_paused" : "rec_sched_resumed"), "rec-sched-p" + i);
      const del = h("button", { type: "button", class: "btn sec sm", "aria-label": T("rec_sched_delete_aria", { name }) }, T("rec_delete"));
      del.onclick = () => changeSchedules("/recipes/schedules/" + encodeURIComponent(it.id), { method: "DELETE" }, T("rec_sched_deleted"), "rec-sched-switch");
      return h("li", { class: "rec-card" }, h("h4", {}, name), h("p", { class: "hint" }, when + ". " + state), last ? h("p", { class: "hint" }, last) : null,
        it.last_error ? h("p", { class: "rec-err" }, typeof tm === "function" ? tm(it.last_error) : it.last_error) : null, h("div", { class: "row" }, pause, del));
    });
    return h("div", { class: "card", role: "group", "aria-labelledby": "rec-sched-h" }, h("h4", { id: "rec-sched-h" }, T("rec_sched_h")),
      h("p", { class: "rec-state" }, T(s.on ? "rec_sched_state_on" : "rec_sched_state_off")), h("p", { class: "hint" }, T("rec_sched_note")),
      S.schedErr ? h("p", { class: "rec-err", role: "alert" }, S.schedErr) : null, h("div", { class: "row" }, flip), h("ul", { class: "rec-steps" }, ...rows));
  }

  function scheduleForm(r) {
    const mode = h("select", { id: "rec-sch-mode" }, h("option", { value: "every" }, T("rec_sched_mode_every")), h("option", { value: "daily" }, T("rec_sched_mode_daily")));
    mode.value = S.form.mode;
    const mins = h("input", { type: "number", id: "rec-sch-min", min: String(MIN_EVERY), max: String(MAX_EVERY), step: "1", value: S.form.minutes });
    const at = h("input", { type: "time", id: "rec-sch-at", value: S.form.at });
    const minsBox = field("rec-sch-min", T("rec_sched_minutes", { min: MIN_EVERY }), mins), atBox = field("rec-sch-at", T("rec_sched_at"), at);
    const show = () => { minsBox.hidden = S.form.mode !== "every"; atBox.hidden = S.form.mode !== "daily"; };
    mode.onchange = () => { S.form.mode = mode.value; show(); };
    mins.oninput = () => { S.form.minutes = mins.value; };
    at.oninput = () => { S.form.at = at.value; };
    show();
    const add = h("button", { type: "button", class: "btn sec", id: "rec-sch-add" }, T("rec_sched_add"));
    add.onclick = () => {
      const why = whyNotRun(r, { input: S.in, outDir: S.outDir, indexId: S.indexId, engineReady: true, running: false });
      if (why) { announce(T(why)); return; }
      const timing = timingOf(S.form.mode, S.form.minutes, S.form.at);
      if (!timing) { announce(T("rec_sched_bad", { min: MIN_EVERY })); return; }
      changeSchedules("/recipes/schedules", { method: "POST", body: JSON.stringify(runBody(Object.assign({ recipe_id: r.id }, timing))) }, T("rec_sched_added"), "rec-sch-add");
    };
    return h("div", { class: "card", role: "group", "aria-labelledby": "rec-sch-h" }, h("h4", { id: "rec-sch-h" }, T("rec_sched_add_h")),
      h("p", { class: "hint" }, T("rec_sched_note")), field("rec-sch-mode", T("rec_sched_mode"), mode), minsBox, atBox,
      S.schedErr ? h("p", { class: "rec-err", role: "alert" }, S.schedErr) : null, h("div", { class: "row" }, add));
  }

  // ---------------------------------------------------------------------------------------- the editor
  function openEditor(r, asCopy) {
    S.isNew = !r || !!asCopy;
    S.draft = r ? clone(r) : blankRecipe("", "");
    delete S.draft.builtin;
    S.problems = []; S.saveErr = ""; S.notice = "";
    S.snap = JSON.stringify(S.draft); // what "no changes yet" looks like: leaving with a different draft asks first
    S.view = "edit"; render();
    const f = document.getElementById("rec-f-title"); if (f) f.focus();
    // the models arrive a moment later: painted again only while nothing was typed, so the focus and the text are never lost
    loadOffer().then(() => { if (S.view === "edit" && S.offer) repaintEdit(); });
  }
  // paints the editor again from the draft and gives the focus back to the same field
  function repaintEdit(focusId) {
    const a = document.activeElement, id = focusId || (a && root.contains(a) ? a.id : ""), at = a && a.selectionStart != null ? [a.selectionStart, a.selectionEnd] : null;
    render();
    const el = id && document.getElementById(id);
    if (el) { el.focus(); if (at && !focusId && el.setSelectionRange && el.type !== "number") el.setSelectionRange(at[0], at[1]); }
  }

  function field(id, labelText, control, hint) {
    return h("div", { class: "rec-field" }, h("label", { for: id }, labelText), control, hint ? h("div", { class: "hint", id: id + "-hint" }, hint) : null);
  }

  function stepCard(s, i, total) {
    const n = i + 1, kind = s.kind, name = T("rec_s_" + kind);
    const ctl = [];
    const idp = "rec-s" + i;
    if (kind === "input") {
      const sel = h("select", { id: idp + "-src", "aria-describedby": idp + "-src-hint" }, ...SOURCES.map((v) => h("option", { value: v }, T("rec_src_" + v))));
      sel.value = s.source; sel.onchange = () => { s.source = sel.value; repaintEdit(idp + "-src"); };
      const lab = h("input", { type: "text", id: idp + "-label", maxlength: "120", autocomplete: "off", value: s.label || "" });
      lab.oninput = () => { s.label = lab.value; };
      ctl.push(field(idp + "-src", T("rec_f_source"), sel, T("rec_src_hint")), field(idp + "-label", T("rec_f_label"), lab, T("rec_label_hint")));
    } else if (kind === "ask") {
      const ta = h("textarea", { id: idp + "-prompt", rows: "5", maxlength: String(LIM.max_prompt), spellcheck: "true", "aria-describedby": idp + "-prompt-hint" });
      ta.value = s.prompt || ""; ta.oninput = () => { s.prompt = ta.value; };
      const insert = h("button", { type: "button", class: "btn sec sm", id: idp + "-ins" }, T("rec_insert_prev"));
      insert.onclick = () => { const a = ta.selectionStart == null ? ta.value.length : ta.selectionStart, b = ta.selectionEnd == null ? a : ta.selectionEnd; ta.setRangeText("{previous}", a, b, "end"); s.prompt = ta.value; ta.focus(); };
      const map = h("input", { type: "checkbox", id: idp + "-map", "aria-describedby": idp + "-map-hint" });
      map.checked = !!s.map; map.onchange = () => { s.map = map.checked; };
      ctl.push(field(idp + "-prompt", T("rec_f_prompt"), ta, T("rec_prompt_hint")), h("div", { class: "row" }, insert), ...ST.modelField(s, idp, S.offer, kit()),
        h("div", { class: "rec-field" }, h("label", { class: "check", for: idp + "-map" }, map, " ", T("rec_f_map")), h("div", { class: "hint", id: idp + "-map-hint" }, T("rec_map_hint"))));
    } else if (kind === "translate") {
      const sel = h("select", { id: idp + "-lang" }, ...LANGUAGES.concat(LANGUAGES.includes(s.language) ? [] : [s.language]).map((v) => h("option", { value: v }, v)));
      sel.value = s.language; sel.onchange = () => { s.language = sel.value; };
      ctl.push(field(idp + "-lang", T("rec_f_language"), sel, T("rec_translate_hint")), ...ST.modelField(s, idp, S.offer, kit()));
    } else if (kind === "if") {
      const sel = h("select", { id: idp + "-test" }, ...TESTS.map((v) => h("option", { value: v }, T("rec_test_" + v))));
      sel.value = s.test;
      const words = h("input", { type: "text", id: idp + "-words", maxlength: String(MAX_TEST), autocomplete: "off", value: s.text || "" });
      words.oninput = () => { s.text = words.value; };
      const num = h("input", { type: "number", id: idp + "-chars", min: "1", max: "600000", step: "1", value: String(s.chars || 100) });
      num.oninput = () => { s.chars = Number(num.value); };
      const wordsBox = field(idp + "-words", T("rec_f_words"), words), numBox = field(idp + "-chars", T("rec_f_chars"), num);
      const show = () => { const w = s.test === "contains" || s.test === "not_contains"; wordsBox.hidden = !w; numBox.hidden = w; };
      sel.onchange = () => { s.test = sel.value; if (!(Number.isInteger(s.chars) && s.chars > 0)) s.chars = 100; show(); };
      show();
      ctl.push(field(idp + "-test", T("rec_f_test"), sel, T("rec_if_hint")), wordsBox, numBox);
    } else if (kind === "sheet" || kind === "search") {
      const key = kind === "sheet" ? "question" : "query";
      const ta = h("textarea", { id: idp + "-q", rows: "3", maxlength: String(kind === "sheet" ? MAX_QUESTION : LIM.max_prompt), "aria-describedby": idp + "-q-hint" });
      ta.value = s[key] || ""; ta.oninput = () => { s[key] = ta.value; };
      ctl.push(field(idp + "-q", T("rec_f_question"), ta, T(kind === "sheet" ? "rec_sheet_hint" : "rec_search_hint")));
      if (kind === "sheet") ctl.push(...ST.modelField(s, idp, S.offer, kit()));
    } else if (kind === "save") {
      const inp = h("input", { type: "text", id: idp + "-name", maxlength: String(LIM.max_filename), autocomplete: "off", spellcheck: "false", "aria-describedby": idp + "-name-hint", value: s.name || "" });
      inp.oninput = () => { s.name = inp.value; };
      ctl.push(field(idp + "-name", T("rec_f_filename"), inp, T("rec_filename_hint")));
    } else ctl.push(...(ST.fields(s, idp, S.offer, kit(), repaintEdit) || []));
    // what goes from this step to the next one, in words, and why it does not fit the step before
    const f = ST.flow(S.draft.steps), bad = f.problems.find((p) => p.vars.n === n);
    ctl.push(h("p", { class: "rec-flow" }, T("rec_gives", { kind: T("rec_k_" + f.kinds[i]) })));
    if (bad) ctl.push(h("p", { class: "rec-err" }, T(bad.key, inWords(bad.vars))));
    const acts = [];
    if (i > 0) {
      const up = h("button", { type: "button", class: "btn sec sm", id: idp + "-up", "aria-label": T("rec_move_up_aria", { n, name }) }, T("rec_move_up"));
      up.setAttribute("aria-disabled", i <= 1 ? "true" : "false");
      up.onclick = () => { if (i > 1) changeSteps(moveStep(S.draft.steps, i, -1), idp + "-up", T("rec_a_moved", { n: i })); };
      const down = h("button", { type: "button", class: "btn sec sm", id: idp + "-down", "aria-label": T("rec_move_down_aria", { n, name }) }, T("rec_move_down"));
      down.setAttribute("aria-disabled", i >= total - 1 ? "true" : "false");
      down.onclick = () => { if (i < total - 1) changeSteps(moveStep(S.draft.steps, i, 1), idp + "-down", T("rec_a_moved", { n: i + 2 })); };
      const rm = h("button", { type: "button", class: "btn sec sm", id: idp + "-rm", "aria-label": T("rec_remove_aria", { n, name }) }, T("rec_remove"));
      rm.onclick = () => changeSteps(removeStep(S.draft.steps, i), "rec-add-h", T("rec_a_removed", { n }));
      acts.push(up, down, rm);
    }
    return h("li", { class: "rec-card", "aria-labelledby": idp + "-h" },
      h("h4", { id: idp + "-h" }, T("rec_step_n", { n, total }) + ": " + name),
      h("p", { class: "hint" }, T("rec_d_" + kind)), ...ctl, acts.length ? h("div", { class: "row" }, ...acts) : null);
  }

  // the kind of a result in a problem is shown in words
  const inWords = (vars) => (vars && vars.kind ? Object.assign({}, vars, { kind: T("rec_k_" + vars.kind) }) : vars);

  function changeSteps(steps, focusId, say) {
    if (steps === S.draft.steps) return;
    S.draft.steps = steps; S.problems = [];
    render();
    const el = document.getElementById(focusId); if (el) el.focus();
    if (say) announce(say);
  }

  function renderEdit() {
    const d = S.draft;
    const title = h("input", { type: "text", id: "rec-f-title", maxlength: String(LIM.max_title), autocomplete: "off", value: d.title || "" });
    title.oninput = () => { d.title = title.value; };
    const desc = h("textarea", { id: "rec-f-desc", rows: "2", maxlength: String(LIM.max_desc) });
    desc.value = d.description || ""; desc.oninput = () => { d.description = desc.value; };
    const cards = d.steps.map((s, i) => stepCard(s, i, d.steps.length));
    const last = ST.flow(d.steps).kinds.slice(-1)[0];
    const adds = ST.compatible(d.steps, KINDS, newStep).map((k) => {
      const b = h("button", { type: "button", class: "btn sec", id: "rec-add-" + k }, T("rec_add_" + k));
      b.setAttribute("aria-disabled", canAdd(d.steps, LIM.max_steps) ? "false" : "true");
      b.onclick = () => { if (!canAdd(d.steps, LIM.max_steps)) return; changeSteps(addStep(d.steps, k, LIM.max_steps), "rec-s" + d.steps.length + "-" + (k === "ask" ? "prompt" : k === "translate" ? "lang" : k === "if" ? "test" : k === "save" ? "name" : "q"), T("rec_a_added", { name: T("rec_s_" + k) })); };
      return b;
    });
    const save = h("button", { type: "button", class: "btn", id: "rec-save" }, T("rec_save"));
    save.onclick = () => saveDraft();
    const back = h("button", { type: "button", class: "btn sec", id: "rec-back" }, T("rec_back"));
    back.onclick = async () => {
      // unsaved changes: ask first (a modal), so a recipe that took time to build is not lost by a click
      if (JSON.stringify(S.draft) !== S.snap && !(await confirmLeave())) { const f = document.getElementById("rec-back"); if (f) f.focus(); return; }
      S.view = "list"; render(); const b = document.getElementById("rec-new"); if (b) b.focus();
    };
    const probs = h("div", { id: "rec-problems", role: "alert" });
    paintProblems(probs);
    // cards like the other screens: the name, the steps (one card each), the add-a-step card; only the Save and Back buttons stay outside, on the right
    return h("div", {},
      h("div", { class: "card" }, h("h4", {}, T(S.isNew ? "rec_ed_new" : "rec_ed_edit")), field("rec-f-title", T("rec_f_title"), title), field("rec-f-desc", T("rec_f_desc"), desc)),
      h("h4", { id: "rec-steps-h", class: "rec-h" }, T("rec_steps_h")), h("ol", { class: "rec-steps", "aria-labelledby": "rec-steps-h" }, ...cards),
      h("div", { class: "card", id: "rec-add-card" }, h("h4", { id: "rec-add-h", tabindex: "-1" }, T("rec_add_h")), h("p", { class: "hint" }, T("rec_add_fit", { kind: T("rec_k_" + last) })), h("div", { class: "rec-addbar" }, ...adds)),
      probs, h("div", { class: "rec-actions" }, save, back));
  }

  // a modal (a real <dialog>, like the other windows of the program) that asks whether to leave and lose the changes; Esc or "Keep editing" stays
  function confirmLeave() {
    return new Promise((resolve) => {
      const stay = h("button", { type: "button", class: "btn", id: "rec-leave-stay" }, T("rec_leave_stay"));
      const go = h("button", { type: "button", class: "btn sec", id: "rec-leave-go" }, T("rec_leave_go"));
      const dlg = h("dialog", { id: "rec-leave", "aria-labelledby": "rec-leave-h" },
        h("div", { class: "mi" }, h("h3", { id: "rec-leave-h", style: "margin-top:0" }, T("rec_leave_h")), h("p", {}, T("rec_leave_b")), h("div", { class: "row", style: "justify-content:flex-end" }, stay, go)));
      let leave = false;
      stay.onclick = () => dlg.close();
      go.onclick = () => { leave = true; dlg.close(); };
      dlg.addEventListener("close", () => { dlg.remove(); resolve(leave); });
      document.body.append(dlg);
      dlg.showModal();
      stay.focus();
    });
  }

  function paintProblems(box) {
    const items = S.problems.map((p) => T(p.key, inWords(p.vars)));
    if (S.saveErr) items.push(S.saveErr);
    box.replaceChildren(...(items.length ? [h("ul", { class: "rec-err" }, ...items.map((x) => h("li", {}, x)))] : []));
  }

  async function saveDraft() {
    const d = S.draft;
    if (S.isNew && !d.id) d.id = slugify(d.title, ids());
    S.problems = validate(d, LIM); S.saveErr = "";
    const box = document.getElementById("rec-problems");
    if (S.problems.length) { if (box) paintProblems(box); announce(S.problems.map((p) => T(p.key, inWords(p.vars))).join(" ")); return; }
    d.title = d.title.trim();
    try {
      await api("/recipes/" + encodeURIComponent(d.id), { method: "PUT", body: JSON.stringify(d) });
      await load(); await refreshEngine();
      S.notice = T("rec_saved_named", { name: d.title }); S.view = "list"; render(); announce(S.notice);
      const b = document.getElementById("rec-notice") || document.getElementById("rec-new");
      if (b) { if (b.id === "rec-notice") b.setAttribute("tabindex", "-1"); b.focus(); if (b.scrollIntoView) b.scrollIntoView({ block: "center" }); }
    } catch (e) {
      if (isSession(e)) return;
      S.saveErr = errText(e); if (box) paintProblems(box); announce(S.saveErr);
    }
  }

  // ---------------------------------------------------------------------------------------- running
  async function openRun(r) {
    S.runRecipe = r; S.view = "run"; S.runErr = ""; S.notice = ""; S.schedErr = ""; S.plan = null; S.planErr = ""; S.answer = "";
    // a file chosen for another recipe may be of another kind
    if (S.inFor !== ((r.steps[0] && r.steps[0].source) || "any")) { S.in.file = ""; S.in.mode = "text"; S.inFor = (r.steps[0] && r.steps[0].source) || "any"; }
    if (r.steps.some((s) => s.kind === "search")) {
      try { S.indexes = (await (await api("/search")).json()).indexes || []; }
      catch (e) { if (isSession(e)) return; S.indexes = []; S.runErr = errText(e); }
      if (!S.indexes.some((x) => x.id === S.indexId)) S.indexId = S.indexes.length ? S.indexes[0].id : "";
    }
    S.run = await fetchRun();
    if (S.run && S.run.recipe !== r.id) S.run = null; // the last run belongs to another recipe: show a fresh form
    S.sig = "";
    await refreshEngine();
    render(); paintProgress(); paintActions();
    if (S.run && S.run.status === "running") poll();
    checkRun();
    const f = document.getElementById("rec-in-text") || document.getElementById("rec-start"); if (f) f.focus();
  }

  // What the run would use, asked again when the file changes. The answer of an older question is dropped.
  let planBoxEl = null;
  async function checkRun() {
    const seq = ++S.planSeq, r = S.runRecipe;
    if (!r) return;
    try {
      const j = await (await post("/recipes/check", runBody({ recipe_id: r.id }))).json();
      if (seq !== S.planSeq || S.runRecipe !== r) return;
      S.plan = j; S.planErr = "";
      if ((j.problems || []).length) announce(typeof tm === "function" ? tm(j.problems[0]) : j.problems[0]);
    } catch (e) { if (isSession(e) || seq !== S.planSeq) return; S.plan = null; S.planErr = errText(e); }
    paintPlan();
  }
  function paintPlan() {
    if (!planBoxEl) return;
    planBoxEl.replaceChildren(...(S.planErr ? [h("p", { class: "rec-err" }, S.planErr)] : S.plan ? ST.planBox(S.plan, kit()) : [h("p", { class: "hint" }, T("rec_plan_wait"))]));
  }

  function running() { return !!S.run && S.run.status === "running"; }
  function liveSetup() { return !S.run || S.run.status === "done"; } // a failed or cancelled run keeps its form hidden: the person continues it

  function renderRun() {
    S.sig = ""; // the progress list is new: paint it again
    const r = S.runRecipe, name = recName(r);
    const src = (r.steps[0] && r.steps[0].source) || "any", label = (r.steps[0] && r.steps[0].label) || "";
    const needsSave = r.steps.some((s) => s.kind === "save");
    const parts = [h("h4", {}, T("rec_run_h", { name })), recDesc(r) ? h("p", { class: "hint" }, recDesc(r)) : null];
    // the text: typed, or a document chosen with the app's own file browser (only its path is kept)
    const setup = h("div", { id: "rec-setup" });
    const text = h("textarea", { id: "rec-in-text", rows: "8", spellcheck: "true" });
    text.value = S.in.text; text.oninput = () => { S.in.text = text.value; S.in.mode = "text"; paintActions(); };
    const choose = h("button", { type: "button", class: "btn sec", id: "rec-in-choose" }, T("rec_in_choose"));
    const chosen = h("p", { class: "hint", id: "rec-in-chosen" }, S.in.file ? T("rec_in_chosen", { name: baseName(S.in.file) }) : "");
    const picked = (p) => { S.in.file = p; S.in.mode = "file"; clear.hidden = false; chosen.textContent = T("rec_in_chosen", { name: baseName(p) }); announce(chosen.textContent); paintActions(); checkRun(); };
    if (src === "table") picked.kind = "table"; // the file browser then lists spreadsheets
    if (src === "image") picked.kind = "images";
    if (src === "audio") picked.kind = "audio";
    if (["image", "audio", "folder"].includes(src)) choose.textContent = T("rec_in_choose_" + src);
    choose.onclick = () => (src === "folder" ? pickDir(picked) : browseDocs(picked));
    const clear = h("button", { type: "button", class: "btn sec sm", id: "rec-in-clear" }, T("rec_in_clear"));
    clear.hidden = !S.in.file;
    clear.onclick = () => { S.in.file = ""; S.in.mode = "text"; chosen.textContent = ""; clear.hidden = true; paintActions(); text.focus(); };
    setup.append(h("h4", { id: "rec-in-h" }, label || T("rec_input_h")));
    if (src === "any" || src === "text") setup.append(field("rec-in-text", T("rec_in_type"), text));
    if (src !== "text") setup.append(h("div", { class: "row" }, choose, clear), chosen, h("p", { class: "hint" }, T(src === "table" ? "rec_in_table_hint" : ["image", "audio", "folder"].includes(src) ? "rec_in_" + src + "_hint" : "rec_in_hint")));
    if (r.steps.some((s) => s.kind === "search")) {
      const sel = h("select", { id: "rec-in-index" }, ...S.indexes.map((x) => h("option", { value: x.id }, x.path)));
      sel.value = S.indexId; sel.onchange = () => { S.indexId = sel.value; paintActions(); };
      setup.append(S.indexes.length ? field("rec-in-index", T("rec_f_index"), sel) : h("p", { class: "hint" }, T("rec_no_index")));
    }
    if (needsSave) {
      const folder = h("button", { type: "button", class: "btn sec", id: "rec-out-choose" }, T("rec_out_choose"));
      const out = h("p", { class: "hint", id: "rec-out-chosen" }, S.outDir ? T("rec_out_chosen", { path: S.outDir }) : "");
      folder.onclick = () => pickDir((p) => { S.outDir = p; out.textContent = T("rec_out_chosen", { path: p }); announce(out.textContent); paintActions(); });
      setup.append(h("h4", { id: "rec-out-h" }, T("rec_out_h")), h("div", { class: "row" }, folder), out, h("p", { class: "hint" }, T("rec_out_hint")));
    }
    planBoxEl = h("div", { id: "rec-plan" });
    setup.append(h("h4", { id: "rec-plan-h" }, T("rec_plan_h")), planBoxEl);
    paintPlan();
    setup.hidden = !liveSetup();
    parts.push(setup);
    // the steps with their progress (rebuilt only when the signature of the run changes)
    progressBox = h("div", { id: "rec-progress", "aria-labelledby": "rec-prog-h" });
    startBtn = h("button", { type: "button", class: "btn", id: "rec-start", "aria-describedby": "rec-why" }, T("rec_start"));
    startBtn.onclick = () => startRun();
    whyEl = h("p", { class: "hint", id: "rec-why" }, "");
    actionsBox = h("div", { class: "row", id: "rec-actions" });
    const back = h("button", { type: "button", class: "btn sec", id: "rec-back" }, T("rec_back"));
    back.onclick = async () => { S.view = "list"; await loadSchedules(); render(); const b = document.getElementById("rec-new"); if (b) b.focus(); };
    parts.push(h("div", { class: "row" }, startBtn), whyEl, h("h4", { id: "rec-prog-h" }, T("rec_prog_h")), progressBox, actionsBox, S.runErr ? h("p", { class: "rec-err", role: "alert" }, S.runErr) : null, scheduleForm(r), h("div", { class: "row" }, back));
    return h("div", {}, ...parts);
  }

  function paintActions() {
    if (!startBtn) return;
    const r = S.runRecipe;
    const why = r ? whyNotRun(r, { input: S.in, outDir: S.outDir, indexId: S.indexId, engineReady: S.engineReady, running: running() }) : "";
    startBtn.hidden = !liveSetup();
    startBtn.setAttribute("aria-disabled", why ? "true" : "false");
    if (whyEl) { const w = why && liveSetup() ? T(why) : ""; if (whyEl.textContent !== w) whyEl.textContent = w; }
    if (!actionsBox) return;
    const run = S.run, key = run ? run.status + ":" + run.current + ":" + (run.error ? 1 : 0) : "";
    if (actionsBox.dataset.key === key) return;
    actionsBox.dataset.key = key;
    const hadFocus = actionsBox.contains(document.activeElement);
    const btns = [];
    if (run && (run.status === "running" || run.status === "waiting")) {
      const c = h("button", { type: "button", class: "btn", id: "rec-cancel" }, T("rec_cancel_run"));
      c.onclick = () => cancelRun();
      btns.push(c);
    } else if (run && (run.status === "failed" || run.status === "cancelled")) {
      const exists = run.error && /err_recipe_exists/.test(run.error);
      const res = h("button", { type: "button", class: "btn", id: "rec-resume" }, exists ? T("rec_replace") : T("rec_resume", { n: run.current + 1 }));
      res.onclick = () => resumeRun(!!exists);
      const again = h("button", { type: "button", class: "btn sec", id: "rec-restart" }, T("rec_restart"));
      again.onclick = () => { S.run = null; S.open = {}; S.runErr = ""; render(); paintProgress(); paintActions(); const f = document.getElementById("rec-in-text") || document.getElementById("rec-start"); if (f) f.focus(); };
      btns.push(res, again);
    }
    actionsBox.replaceChildren(...btns);
    if (hadFocus && btns[0]) btns[0].focus();
  }

  function stateLine(st) { return T("rec_st_" + st.status); }

  function paintProgress() {
    if (!progressBox) return;
    const run = S.run;
    const sig = viewSig(run);
    if (sig === S.sig) return;
    S.sig = sig;
    if (!run) { progressBox.replaceChildren(h("p", { class: "hint" }, T("rec_prog_none"))); return; }
    const items = run.steps.map((st, i) => {
      const kind = st.kind, bits = [h("span", { class: "rec-state" }, stateLine(st))];
      if (st.pieces > 1 && st.status === "running") bits.push(" " + T("rec_piece", { a: st.piece + 1 > st.pieces ? st.pieces : st.piece + 1, b: st.pieces }));
      const body = [h("p", {}, ...bits)];
      if (st.error) body.push(h("p", { class: "rec-err" }, typeof tm === "function" ? tm(st.error) : st.error));
      if (st.detail) body.push(h("p", { class: "hint" }, T("rec_saved_to", { path: st.detail })));
      if (st.model && !["input", "save"].includes(kind)) body.push(h("p", { class: "hint" }, T("rec_step_model", { name: baseName(st.model) })));
      if (st.media && kind !== "save" && st.status === "done") body.push(ST.mediaBox(run, i, kit()));
      // the file manager opens with the saved file selected (the server does it on this computer; nothing is downloaded and the page names no path)
      if (kind === "save" && st.status === "done" && st.detail) {
        const show = h("button", { type: "button", class: "btn sec sm", id: "rec-show-" + i, "aria-label": T("rec_show_folder_aria", { path: st.detail }) }, T("rec_show_folder"));
        show.onclick = () => revealSaved();
        body.push(h("div", { class: "row" }, show));
      }
      if (kind !== "input" && kind !== "save" && st.status === "done" && st.pieces > 1) body.push(h("p", { class: "hint" }, T("rec_joined_note", { n: st.pieces })));
      if (st.result && !st.media && kind !== "save" && kind !== "if") {
        const det = h("details", {}, h("summary", {}, T("rec_result_show", { n: st.result_chars })), h("pre", { class: "rec-out" }, st.result), st.result_cut ? h("p", { class: "hint" }, T("rec_result_cut", { n: st.result.length })) : null);
        if (S.open[i]) det.open = true;
        det.addEventListener("toggle", () => { if (det.open) S.open[i] = true; else delete S.open[i]; });
        body.push(det);
      }
      return h("li", { class: "rec-card rec-st-" + st.status }, h("h4", {}, T("rec_step_n", { n: i + 1, total: run.steps.length }) + ": " + T("rec_s_" + kind)), ...body);
    });
    const end = [];
    if (run.status === "done") end.push(h("p", { class: "rec-state" }, T("rec_run_done")));
    if (run.status === "failed") end.push(h("p", { class: "rec-err" }, T("rec_run_failed", { n: run.current + 1, why: typeof tm === "function" ? tm(run.error || "") : run.error || "" })));
    if (run.status === "waiting") end.push(ST.answerForm(run, S, kit(), sendAnswer));
    if (run.status === "cancelled") end.push(h("p", { class: "rec-state" }, T("rec_run_cancelled", { n: run.current + 1 })));
    progressBox.replaceChildren(...ST.runLines(run, kit()), h("ol", { class: "rec-steps", "aria-labelledby": "rec-prog-h" }, ...items), ...end);
  }

  function setRun(run) {
    const prev = S.run;
    S.run = run;
    const say = announceFor(prev, run);
    if (say) announce(T(say.key, Object.assign({}, say.vars, { name: say.vars && say.vars.kind ? T("rec_s_" + say.vars.kind) : "" })));
    const setup = document.getElementById("rec-setup"); if (setup) setup.hidden = !liveSetup();
    paintProgress(); paintActions();
    if (run && run.status === "waiting" && (!prev || prev.status !== "waiting")) { const f = document.getElementById("rec-answer"); if (f) f.focus(); }
    if (running()) poll();
  }

  function poll() {
    if (S.polling) return;
    S.polling = setTimeout(async function tick() {
      S.polling = 0;
      if (!running() || S.view !== "run") return;
      const run = await fetchRun();
      if (run) setRun(run);
      if (running() && S.view === "run" && !S.polling) S.polling = setTimeout(tick, TICK_MS);
    }, TICK_MS);
  }

  function runBody(extra) {
    const b = Object.assign({ out_dir: S.outDir || "", index_id: S.indexId || "" }, extra || {});
    if (S.in.mode === "file" && S.in.file) b.input_file = S.in.file; else b.input_text = S.in.text;
    return b;
  }

  async function startRun() {
    const why = whyNotRun(S.runRecipe, { input: S.in, outDir: S.outDir, indexId: S.indexId, engineReady: S.engineReady, running: running() });
    if (why) { announce(T(why)); return; }
    S.runErr = ""; S.open = {};
    try {
      const j = await (await post("/recipes/run", runBody({ recipe_id: S.runRecipe.id }))).json();
      S.sig = ""; setRun(j.run);
    } catch (e) { if (!isSession(e)) { S.runErr = errText(e); render(); paintProgress(); paintActions(); announce(S.runErr); } }
  }

  async function resumeRun(overwrite) {
    S.runErr = "";
    try {
      const j = await (await post("/recipes/run/resume", runBody({ overwrite }))).json();
      S.sig = ""; setRun(j.run);
    } catch (e) { if (!isSession(e)) { S.runErr = errText(e); render(); paintProgress(); paintActions(); announce(S.runErr); } }
  }

  async function sendAnswer(text) {
    S.runErr = "";
    try {
      const j = await (await post("/recipes/run/answer", { text })).json();
      S.answer = ""; S.sig = ""; setRun(j.run);
    } catch (e) { if (!isSession(e)) { S.runErr = errText(e); render(); paintProgress(); paintActions(); announce(S.runErr); } }
  }

  async function revealSaved() {
    try { await post("/recipes/run/reveal", {}); announce(T("rec_show_opened")); }
    catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  async function cancelRun() {
    try {
      const j = await (await post("/recipes/run/cancel", {})).json();
      if (j.run) setRun(j.run);
    } catch (e) { if (!isSession(e)) announce(errText(e)); }
  }

  // ---------------------------------------------------------------------------------------- start
  async function activate() {
    if (!root) return;
    if (!S.recipes) { render(); await load(); }
    await refreshEngine(); // the recipes use the model loaded for the chat: say it, and block the buttons when there is none
    await loadSchedules();
    // a run that is still going (the page was reloaded): follow it
    if (S.view === "list") {
      const run = await fetchRun();
      if (run && (run.status === "running" || run.status === "waiting") && S.recipes) {
        const r = S.recipes.find((x) => x.id === run.recipe);
        if (r) { S.runRecipe = r; S.view = "run"; S.run = run; S.sig = ""; await refreshEngine(); render(); paintProgress(); paintActions(); poll(); return; }
      }
    }
    render();
    if (S.view === "run") { paintProgress(); paintActions(); }
  }

  function init() {
    root = document.getElementById("rec-screen");
    const tabBtn = document.getElementById("t-rec");
    if (!root || !tabBtn) return;
    tabBtn.addEventListener("click", () => { activate(); });
  }
  // a language change: everything is painted again from the state (the text typed so far stays in S)
  window.recRelang = function () {
    if (!root || !built) return;
    S.sig = ""; render();
    if (S.view === "run") { paintProgress(); if (actionsBox) delete actionsBox.dataset.key; paintActions(); }
  };
  init();
})();
