// The third slice of the recipes (A63-RECIPES): what each step takes and gives, the model of a step, and the parts of the screen that go with
// them (the fields of the new steps, the plan before a run, the question to the person, the files of a loop, the pictures and recordings).
// The table of kinds is the same as `takes`, `gives` and `flow` in src/recipes/types.rs; the server decides, the page only offers what fits.
// The pure part is exported for `tools/recipes-a63.test.js`. The DOM part gets the helpers of web/recipes.js (`u`), so there is one style only.
(function () {
  "use strict";

  const TEXT_EXT = ["txt", "md", "csv", "json", "html"], IMAGE_EXT = ["png", "webp"], AUDIO_EXT = ["wav"];
  const CAPS = ["vision", "code", "reasoning", "languages"];
  const FILE_KINDS = ["text", "image", "audio"];
  const CHAT = ["ask", "translate", "sheet", "describe"];           // the steps that a chat model answers
  const SOURCE_GIVES = { any: "text", text: "text", file: "text", table: "table", image: "image", audio: "audio", folder: "files" };
  const NEW_KINDS = ["describe", "transcribe", "image", "speak", "find_photos", "rank", "for_each", "join", "ask_person"];
  const DEFAULT_LIMITS = { max_each: 200, max_photos: 50, max_top: 100, max_prompt: 4000 };

  const extOf = (name) => { const s = String(name || ""), i = s.lastIndexOf("."); return i < 0 ? "" : s.slice(i + 1).toLowerCase(); };
  const textual = (k) => k === "text" || k === "table";

  function newStep(kind) {
    if (kind === "describe") return { kind, prompt: "Describe this picture in detail. Say what is in it, where things are and any text you can read.", model: "can:vision" };
    if (kind === "transcribe") return { kind, language: "" };
    if (kind === "image") return { kind, prompt: "{previous}", model: "" };
    if (kind === "speak") return { kind, language: "en", voice: "", speed: 1 };
    if (kind === "find_photos") return { kind, query: "{previous}", limit: 12 };
    if (kind === "rank") return { kind, query: "", top: 5 };
    if (kind === "for_each") return { kind, what: "text", limit: 20 };
    if (kind === "join") return { kind, titles: true };
    if (kind === "ask_person") return { kind, question: "", keep: false };
    return null;
  }

  // can `step` work on a value of kind `prev`?
  function takes(step, prev) {
    if (step.kind === "input") return false;
    if (step.kind === "describe") return prev === "image";
    if (step.kind === "transcribe") return prev === "audio";
    if (step.kind === "for_each") return prev === "files" || (prev === "photos" && step.what === "image");
    if (step.kind === "save") {
      const e = extOf(step.name);
      if (prev === "image") return IMAGE_EXT.includes(e);
      if (prev === "audio") return AUDIO_EXT.includes(e);
      return prev !== "files" && TEXT_EXT.includes(e);
    }
    return textual(prev);
  }
  function gives(step, prev) {
    if (step.kind === "input") return SOURCE_GIVES[step.source] || "text";
    if (step.kind === "if" || step.kind === "save") return prev;
    if (step.kind === "image") return "image";
    if (step.kind === "speak") return "audio";
    if (step.kind === "find_photos") return "photos";
    if (step.kind === "for_each") return step.what;
    return "text";
  }
  // [position of the for_each step, end of the repeated steps], or null
  function loopOf(steps) {
    const at = steps.findIndex((s) => s.kind === "for_each");
    if (at < 0) return null;
    const j = steps.findIndex((s, i) => i >= at && s.kind === "join");
    return [at, j < 0 ? steps.length : j];
  }
  const template = (s) => (s.kind === "ask" || s.kind === "image" ? s.prompt : s.kind === "search" || s.kind === "find_photos" || s.kind === "rank" ? s.query : "") || "";

  // {kinds, problems}: the kind each step gives and why the steps do not fit together. The walk goes on after a problem, so that every step has a kind.
  function flow(steps) {
    const kinds = [], problems = [], lp = loopOf(steps);
    steps.forEach((s, i) => {
      const n = i + 1;
      if (!i) { kinds.push(gives(s, "text")); return; }
      const prev = kinds[i - 1];
      if (s.kind === "save" && !takes(s, prev) && prev !== "files") problems.push({ key: "rec_p_ext", vars: { n, exts: (prev === "image" ? IMAGE_EXT : prev === "audio" ? AUDIO_EXT : TEXT_EXT).map((e) => "." + e).join(", ") } });
      else if (!takes(s, prev)) problems.push({ key: "rec_p_fit", vars: { n, kind: prev } });
      else if (!textual(kinds[0]) && template(s).includes("{input}")) problems.push({ key: "rec_p_no_input_text", vars: { n } });
      else if (steps[i - 1].kind === "if" && (s.kind === "for_each" || s.kind === "join" || (gives(s, prev) !== prev && !(textual(prev) && gives(s, prev) === "text")))) problems.push({ key: "rec_p_if_kind", vars: { n } });
      else if (lp && i !== lp[0] && s.kind === "for_each") problems.push({ key: "rec_p_loop_twice", vars: { n } });
      else if (lp && i > lp[0] && i < lp[1] && s.kind === "ask_person") problems.push({ key: "rec_p_loop_ask", vars: { n } });
      kinds.push(gives(s, prev));
    });
    if (lp && lp[0] + 1 >= steps.length) problems.push({ key: "rec_p_loop_last", vars: { n: lp[0] + 1 } });
    return { kinds, problems };
  }

  // The kinds of step that can go after the last one. `make` gives a new step of a kind (web/recipes.js).
  function compatible(steps, kinds, make) {
    const f = flow(steps), prev = f.kinds[f.kinds.length - 1], base = f.problems.filter((p) => p.key !== "rec_p_loop_last").length;
    return kinds.filter((k) => {
      if (k === "sheet" && (steps[0] || {}).source !== "table") return false;
      const s = fitted(make(k), prev, (steps[0] || {}).source);
      return flow(steps.concat([s])).problems.filter((p) => p.key !== "rec_p_loop_last").length === base;
    });
  }
  // A new step made ready for what comes before it: the extension of a file, the kind of files of a loop.
  function fitted(step, prev, source) {
    const s = Object.assign({}, step);
    if (s.kind === "save") s.name = String(s.name || "result.txt").replace(/\.[^.]*$/, "") + (prev === "image" ? ".png" : prev === "audio" ? ".wav" : ".txt");
    if (s.kind === "for_each" && prev === "photos") s.what = "image";
    // a recipe that does not start with a text has no {input}
    if (!textual(SOURCE_GIVES[source] || "text")) for (const k of ["query", "prompt"]) if (typeof s[k] === "string") s[k] = s[k].split("{input}").join("{previous}");
    return s;
  }

  // the problems of the fields of the new steps, and of the model of any step
  function stepProblems(s, n, lim) {
    const L = Object.assign({}, DEFAULT_LIMITS, lim || {}), out = [];
    const long = (x, max) => !String(x || "").trim() || [...String(x)].length > max;
    const whole = (x, max) => Number.isInteger(x) && x >= 1 && x <= max;
    if (s.kind === "describe" || s.kind === "image") { if (long(s.prompt, L.max_prompt)) out.push({ key: "rec_p_prompt", vars: { n } }); }
    if (s.kind === "rank" && long(s.query, L.max_prompt)) out.push({ key: "rec_p_question", vars: { n } });
    if (s.kind === "rank" && !whole(s.top, L.max_top)) out.push({ key: "rec_p_number", vars: { n, max: L.max_top } });
    if (s.kind === "find_photos" && long(s.query, 400)) out.push({ key: "rec_p_question", vars: { n } });
    if (s.kind === "find_photos" && !whole(s.limit, L.max_photos)) out.push({ key: "rec_p_number", vars: { n, max: L.max_photos } });
    if (s.kind === "for_each" && !whole(s.limit, L.max_each)) out.push({ key: "rec_p_number", vars: { n, max: L.max_each } });
    if (s.kind === "ask_person" && long(s.question, 400)) out.push({ key: "rec_p_question", vars: { n } });
    if (s.kind === "speak" && !(typeof s.speed === "number" && s.speed >= 0.5 && s.speed <= 2)) out.push({ key: "rec_p_speed", vars: { n } });
    if (s.kind === "speak" && !s.language) out.push({ key: "rec_p_language", vars: { n } });
    if (CHAT.includes(s.kind) && !validModel(s.model)) out.push({ key: "rec_p_model", vars: { n } });
    return out;
  }
  function validModel(m) {
    if (m == null || m === "loaded") return true;
    if (typeof m !== "string" || m.length > 200) return false;
    if (m.startsWith("can:")) return CAPS.includes(m.slice(4));
    if (!m.startsWith("model:")) return false;
    const name = m.slice(6).replace(/^mlx\//, "");
    return !!name.trim() && !name.includes("..") && !/[/\\:]/.test(name);
  }

  // a chat step answers with the model that is loaded: the recipe cannot start without one
  const needsLoaded = (recipe) => (recipe.steps || []).some((s) => CHAT.includes(s.kind) && (!s.model || s.model === "loaded"));
  const setModel = (s, v) => { if (v === "loaded" && s.kind !== "describe") delete s.model; else s.model = v; };

  // the choices of a model field: [{value, key, vars, name}] (`key` = a text of the page, `name` = shown as it is). A model that is not installed stays in
  // the list, so that opening a recipe never changes it without a word.
  function modelOptions(step, offer) {
    const o = offer || {}, chat = o.chat || [], best = o.best || {}, cur = step.model || "loaded", out = [];
    const nameOf = (f) => { const m = chat.find((x) => x.name === f); return m ? m.title : f; };
    const sees = step.kind === "describe";
    out.push({ value: "loaded", key: "rec_m_loaded", vars: { name: o.loaded ? nameOf(o.loaded) : "-" } });
    for (const c of sees ? ["vision"] : CAPS) out.push(best[c] ? { value: "can:" + c, key: "rec_m_can_" + c, vars: { name: nameOf(best[c]) } } : { value: "can:" + c, key: "rec_m_can_" + c + "_none", vars: {} });
    for (const m of chat) {
      if (sees && !m.vision && !m.ocr) continue;
      out.push(m.verdict === "no_fit" ? { value: "model:" + m.name, key: "rec_m_nofit", vars: { name: m.title } } : { value: "model:" + m.name, name: m.title });
    }
    if (!out.some((x) => x.value === cur)) out.push({ value: cur, key: "rec_m_missing", vars: { name: String(cur).replace(/^(model|can):/, "") } });
    return out;
  }

  // the sentence of a new step in the preview of an import
  function preview(s) {
    const p = (key, vars, text) => ({ kind: s.kind, key, vars: vars || {}, text: text || "" });
    if (s.kind === "describe") return p("rec_pv_describe", {}, s.prompt);
    if (s.kind === "transcribe") return p("rec_pv_transcribe");
    if (s.kind === "image") return p("rec_pv_image", {}, s.prompt);
    if (s.kind === "speak") return p("rec_pv_speak", { language: s.language });
    if (s.kind === "find_photos") return p("rec_pv_find_photos", { n: s.limit == null ? 12 : s.limit }, s.query);
    if (s.kind === "rank") return p("rec_pv_rank", { n: s.top == null ? 5 : s.top }, s.query);
    if (s.kind === "for_each") return p("rec_pv_for_each_" + s.what, { n: s.limit == null ? 20 : s.limit });
    if (s.kind === "join") return p("rec_pv_join");
    if (s.kind === "ask_person") return p("rec_pv_ask_person", {}, s.question);
    return null;
  }
  // the model that a step names, for the preview ("" = the loaded one)
  const namedModel = (s) => (s.kind === "image" || s.kind === "speak" ? (s.kind === "image" ? s.model : s.voice) || "" : CHAT.includes(s.kind) && s.model && s.model !== "loaded" ? s.model.replace(/^model:/, "") : "");
  // what a recipe reads and writes, in one line each (the preview of an import)
  function reach(recipe) {
    const src = (recipe.steps[0] || {}).source || "any", names = recipe.steps.filter((s) => s.kind === "save").map((s) => s.name);
    return { reads: "rec_pv_input_" + src, photos: recipe.steps.some((s) => s.kind === "find_photos"), writes: names, many: !!loopOf(recipe.steps) };
  }

  // What to say about a loop: undefined = the rules of a normal run decide, null = nothing (the repeated steps are not announced one by one),
  // else a line with the count, about ten times in a whole loop.
  function loopNews(prev, next) {
    if (!next || !next.each || next.status !== "running" || !prev || prev.run !== next.run) return undefined;
    const e = next.each, inside = next.current > e.step && e.done < e.total;
    if (!prev.each) return { key: "rec_a_file", vars: { k: 1, total: e.total } };
    if (e.done !== prev.each.done) {
      const every = Math.max(1, Math.ceil(e.total / 10));
      return e.done < e.total && Math.floor(e.done / every) !== Math.floor(prev.each.done / every) ? { key: "rec_a_file", vars: { k: e.done + 1, total: e.total } } : inside ? null : undefined;
    }
    return inside && prev.status === "running" ? null : undefined;
  }
  // everything of the third slice that is painted in the progress list
  function sig(v) {
    const e = v.each;
    return [v.phase || "", v.question || "", v.swaps || 0, (v.warnings || []).length, v.saved_count || 0, e ? [e.done, e.total, e.file, e.failed].join("/") : ""].concat((v.steps || []).map((s) => (s.media || "") + (s.model || ""))).join("|");
  }
  // "2 to 13 minutes" of the plan: whole minutes, never under one
  const minutes = (secs) => [Math.max(1, Math.round(secs[0] / 60)), Math.max(1, Math.ceil(secs[1] / 60))];

  const Pure = { TEXT_EXT, IMAGE_EXT, AUDIO_EXT, CAPS, FILE_KINDS, CHAT, SOURCE_GIVES, NEW_KINDS, DEFAULT_LIMITS, newStep, takes, gives, loopOf, flow, compatible, fitted, stepProblems, validModel, needsLoaded, setModel, modelOptions, preview, namedModel, reach, loopNews, sig, minutes };

  // ============================================================================================ parts of the screen
  // `u` = { T, field, errText, LIM } of web/recipes.js; `h`, `api`, `licenceBox`, `announce` are the page's own.
  const langName = (code) => {
    try { if (typeof Intl !== "undefined" && Intl.DisplayNames) { const n = new Intl.DisplayNames([typeof LANG !== "undefined" ? LANG : "en"], { type: "language" }).of(code); if (n && n !== code) return n + " (" + code + ")"; } } catch (e) { /* the code is enough */ }
    return code;
  };
  const LISTEN = ["pt", "en", "es", "fr", "de", "it", "nl", "ru", "uk", "pl", "tr", "ar", "hi", "zh", "ja", "ko", "vi", "id", "sw", "el"];

  function select(id, options, value, onpick, hinted) {
    const s = h("select", hinted ? { id, "aria-describedby": id + "-hint" } : { id }, ...options.map((o) => h("option", { value: o[0] }, o[1])));
    s.value = value; s.onchange = () => onpick(s.value);
    return s;
  }
  function modelField(s, idp, offer, u) {
    const opts = modelOptions(s, offer).map((o) => [o.value, o.key ? u.T(o.key, o.vars) : o.name]);
    const box = h("div", {});
    const licence = () => {
      const m = ((offer || {}).chat || []).find((x) => "model:" + x.name === s.model);
      box.replaceChildren(...[m && typeof licenceBox === "function" ? licenceBox(m.license, m.id) : null].filter(Boolean));
    };
    const sel = select(idp + "-model", opts, s.model || "loaded", (v) => { setModel(s, v); licence(); }, true);
    licence();
    return [u.field(idp + "-model", u.T("rec_f_model"), sel, u.T("rec_model_hint")), box];
  }
  function numberField(s, key, id, label, max, u) {
    const n = h("input", { type: "number", id, min: "1", max: String(max), step: "1", value: String(s[key]) });
    n.oninput = () => { s[key] = Number(n.value); };
    return u.field(id, label, n);
  }
  function areaField(s, key, id, label, max, hint, u) {
    const ta = h("textarea", { id, rows: "3", maxlength: String(max), "aria-describedby": id + "-hint" });
    ta.value = s[key] || ""; ta.oninput = () => { s[key] = ta.value; };
    return u.field(id, label, ta, hint);
  }

  // the fields of a new kind of step (null = not one of them). `again` paints the editor again (a choice changed what the next steps can be).
  function fields(s, idp, offer, u, again) {
    const T = u.T, L = Object.assign({}, DEFAULT_LIMITS, u.LIM), o = offer || {};
    if (s.kind === "describe") return [areaField(s, "prompt", idp + "-q", T("rec_f_prompt"), L.max_prompt, T("rec_describe_hint"), u), ...modelField(s, idp, offer, u)];
    if (s.kind === "transcribe") return [u.field(idp + "-q", T("rec_f_spoken"), select(idp + "-q", [["", T("rec_lang_auto")]].concat(LISTEN.map((c) => [c, langName(c)])), s.language || "", (v) => { s.language = v; }, true), T(o.whisper === null ? "rec_need_whisper" : "rec_transcribe_hint"))];
    if (s.kind === "image") {
      const list = [["", T("rec_img_first")]].concat((o.images || []).map((m) => [m.id, m.title]));
      if (s.model && !list.some((x) => x[0] === s.model)) list.push([s.model, T("rec_m_missing", { name: s.model })]);
      const box = h("div", {});
      const licence = () => { const m = (o.images || []).find((x) => x.id === s.model) || (o.images || [])[0]; box.replaceChildren(...[m && typeof licenceBox === "function" ? licenceBox(m.license, m.id) : null].filter(Boolean)); };
      const sel = select(idp + "-model", list, s.model || "", (v) => { s.model = v; licence(); }, true);
      licence();
      return [areaField(s, "prompt", idp + "-q", T("rec_f_picture"), L.max_prompt, T("rec_image_hint"), u), u.field(idp + "-model", T("rec_f_img_model"), sel, T(o.images && !o.images.length ? "rec_need_image" : "rec_img_model_hint")), box];
    }
    if (s.kind === "speak") {
      const speech = o.speech || [], langs = [...new Set(speech.flatMap((m) => m.langs || []))].sort();
      if (!langs.includes(s.language)) langs.unshift(s.language);
      const able = speech.filter((m) => (m.langs || []).includes(s.language));
      const voices = [["", T("rec_voice_first")]].concat(able.flatMap((m) => m.voices.map((v) => [v.id, m.title + ": " + v.label])));
      if (s.voice && !voices.some((v) => v[0] === s.voice)) voices.push([s.voice, T("rec_m_missing", { name: s.voice })]);
      const speed = h("input", { type: "number", id: idp + "-speed", min: "0.5", max: "2", step: "0.1", value: String(s.speed == null ? 1 : s.speed) });
      speed.oninput = () => { s.speed = Number(speed.value); };
      const licences = able.map((m) => (typeof licenceBox === "function" ? licenceBox(m.license, m.id) : null)).filter(Boolean).slice(0, 1);
      return [u.field(idp + "-q", T("rec_f_voice_lang"), select(idp + "-q", langs.map((c) => [c, langName(c)]), s.language, (v) => { s.language = v; s.voice = ""; again(idp + "-q"); }, true), T(o.speech && !able.length ? "rec_need_voice" : "rec_speak_hint")),
        u.field(idp + "-voice", T("rec_f_voice"), select(idp + "-voice", voices, s.voice || "", (v) => { s.voice = v; })), u.field(idp + "-speed", T("rec_f_speed"), speed), ...licences];
    }
    if (s.kind === "find_photos") return [areaField(s, "query", idp + "-q", T("rec_f_photo"), 400, T(o.photos === false ? "rec_need_photos" : "rec_photos_hint"), u), numberField(s, "limit", idp + "-n", T("rec_f_how_many", { max: L.max_photos }), L.max_photos, u)];
    if (s.kind === "rank") return [areaField(s, "query", idp + "-q", T("rec_f_question"), L.max_prompt, T(o.rank === null ? "rec_need_rank" : "rec_rank_hint"), u), numberField(s, "top", idp + "-n", T("rec_f_how_many", { max: L.max_top }), L.max_top, u)];
    if (s.kind === "for_each") return [u.field(idp + "-q", T("rec_f_what"), select(idp + "-q", FILE_KINDS.map((k) => [k, T("rec_fk_" + k)]), s.what, (v) => { s.what = v; again(idp + "-q"); }, true), T("rec_each_hint")), numberField(s, "limit", idp + "-n", T("rec_f_how_many", { max: L.max_each }), L.max_each, u)];
    if (s.kind === "join" || s.kind === "ask_person") {
      const key = s.kind === "join" ? "titles" : "keep", id = idp + (s.kind === "join" ? "-q" : "-keep");
      const c = h("input", { type: "checkbox", id });
      c.checked = !!s[key]; c.onchange = () => { s[key] = c.checked; };
      const box = h("div", { class: "rec-field" }, h("label", { class: "check", for: id }, c, " ", T(s.kind === "join" ? "rec_f_titles" : "rec_f_keep")));
      return s.kind === "join" ? [box] : [areaField(s, "question", idp + "-q", T("rec_f_ask_person"), 400, T("rec_person_hint"), u), box];
    }
    return null;
  }

  // the plan before a run: which model answers each step, its licence, how many times a model is loaded, what is missing
  function planBox(plan, u) {
    const T = u.T, msg = (e) => (typeof tm === "function" ? tm(e) : e), out = [];
    const seen = new Set();
    const rows = (plan.models || []).filter((m) => m.name).map((m) => {
      const first = !seen.has(m.id || m.name); seen.add(m.id || m.name);
      const v = m.verdict === "tight" ? " " + T("rec_plan_tight") : "";
      return h("li", {}, T("rec_plan_row", { n: m.step + 1, name: m.title || m.name }) + v, first && typeof licenceBox === "function" && m.license ? licenceBox(m.license, m.id) : null);
    });
    if (rows.length) out.push(h("p", { class: "hint" }, T("rec_plan_models")), h("ul", { class: "rec-kinds" }, ...rows));
    if (plan.files != null) out.push(h("p", { class: "hint" }, T("rec_plan_files", { n: plan.files }) + (plan.left_out ? " " + T("rec_plan_left", { n: plan.left_out }) : "")));
    if (plan.swaps) { const [a, b] = minutes(plan.load_secs); out.push(h("p", { class: "hint" }, T("rec_plan_swaps", { n: plan.swaps, a, b }))); }
    if ((plan.warnings || []).length) out.push(h("ul", { class: "rec-warn" }, ...plan.warnings.map((w) => h("li", {}, msg(w)))));
    if ((plan.problems || []).length) out.push(h("ul", { class: "rec-err" }, ...plan.problems.map((w) => h("li", {}, msg(w)))));
    return out;
  }

  // above the steps of a run: the file in progress, the files that were left out, the model being loaded, the swaps, the warnings
  function runLines(run, u) {
    const T = u.T, out = [], e = run.each, msg = (x) => (typeof tm === "function" ? tm(x) : x);
    if (run.phase) out.push(h("p", { class: "rec-state" }, T("rec_phase_" + run.phase)));
    if (e) {
      out.push(h("p", { class: "rec-state" }, e.done < e.total ? T("rec_each_line", { k: e.done + 1, total: e.total, name: e.file }) : T("rec_each_done", { ok: e.done - e.failed, total: e.total })));
      if (e.left_out) out.push(h("p", { class: "hint" }, T("rec_plan_left", { n: e.left_out })));
      if (e.failed) out.push(h("p", { class: "rec-err" }, T("rec_each_failed", { n: e.failed })), h("ul", { class: "rec-kinds" }, ...(e.problems || []).map((p) => h("li", {}, p.file + ": " + msg(p.error)))));
    }
    if (run.swaps) out.push(h("p", { class: "hint" }, T("rec_swaps", { n: run.swaps })));
    if (run.saved_count > 1) out.push(h("p", { class: "hint" }, T("rec_saved_count", { n: run.saved_count })));
    if ((run.warnings || []).length) out.push(h("ul", { class: "rec-warn" }, ...run.warnings.map((w) => h("li", {}, msg(w)))));
    return out;
  }

  // the question of the run and the answer of the person; `send(text)` goes on, the text stays in `state` while the list is painted again
  function answerForm(run, state, u, send) {
    const T = u.T;
    const ta = h("textarea", { id: "rec-answer", rows: "4", maxlength: "20000", "aria-describedby": "rec-answer-hint" });
    ta.value = state.answer || ""; ta.oninput = () => { state.answer = ta.value; };
    const go = h("button", { type: "button", class: "btn", id: "rec-answer-go" }, T("rec_answer_go"));
    go.onclick = () => send(ta.value);
    return h("div", { class: "card", role: "group", "aria-labelledby": "rec-answer-h" }, h("h4", { id: "rec-answer-h" }, T("rec_answer_h")), u.field("rec-answer", run.question || "", ta, T("rec_answer_hint")), h("div", { class: "row" }, go));
  }

  // the picture or the recording of a step, asked from the server by the number of the step (never by a path)
  const MEDIA = new Map();
  function mediaBox(run, i, u) {
    const st = run.steps[i], key = [run.run, i, run.each ? run.each.done : 0].join(":"), box = h("div", {});
    const show = (url) => {
      const el = st.media === "audio" ? h("audio", { controls: "", src: url, "aria-label": u.T("rec_media_audio", { n: i + 1 }) }) : h("img", { src: url, alt: u.T("rec_media_image", { n: i + 1 }), class: "rec-pic" });
      box.replaceChildren(el);
    };
    if (MEDIA.has(key)) { show(MEDIA.get(key)); return box; }
    api("/recipes/run/media?step=" + i).then((r) => r.blob()).then((b) => {
      // the pictures of an earlier run, or of an earlier file of the loop, are let go
      for (const [k, url] of MEDIA) { const [r, s] = k.split(":"); if (r !== String(run.run) || s === String(i)) { URL.revokeObjectURL(url); MEDIA.delete(k); } }
      const url = URL.createObjectURL(b); MEDIA.set(key, url); show(url);
    }).catch(() => { box.replaceChildren(h("p", { class: "hint" }, u.T("rec_media_gone"))); });
    return box;
  }

  const CSS = `
      #rec-screen .rec-pic { max-width:min(100%, 20rem); height:auto; border:1px solid var(--line); border-radius:8px; margin-top:6px; display:block; }
      #rec-screen audio { max-width:100%; margin-top:6px; }
      #rec-screen .rec-warn { background:var(--warn); border:1px solid var(--warn-line); border-radius:8px; color:var(--fg); margin:8px 0 0; padding:8px 12px 8px 28px; }
      #rec-screen .rec-card.rec-st-waiting { background:var(--warn); border-color:var(--warn-line); }
      #rec-screen .rec-flow { font-size:.85rem; color:var(--muted); margin:6px 0 0; }`;

  const api63 = Object.assign({}, Pure, { fields, modelField, planBox, runLines, answerForm, mediaBox, CSS });
  if (typeof module !== "undefined" && module.exports) { module.exports = api63; return; }
  window.RecSteps = api63;
})();
