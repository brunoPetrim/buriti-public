// Audio generation (owner's decision of 2026-12-22): the "Audio generation" sub-tab of the Models page (voice model cards with Download / Delete,
// the fit chip, the licence and the credits) and the screen "Create audio" (#aud-screen, opened from the speaker button of the top bar): model,
// voice, speed, the text, Speak / Stop, a progress line, an audio player with Download .wav, and the list of the user's speeches.
// Everything runs in the server (`/api/audiogen/*`, Buriti's own engine, one job at a time); this file is only the page.
// All DOM is built with h() (no innerHTML). The audio of a job lives in a blob URL until the next one. The text of a speech is never put in the
// address, a log or an announcement.
// Accessibility: real buttons; a control that cannot be used now is aria-disabled (still focusable) and says why through aria-describedby;
// state goes through announce() ONLY when the stage changes (loading, speaking, done), never on every tick.
(function () {
  "use strict";
  const TICK_MS = 700;        // one timer: follows a running job fast, refreshes the catalog slowly, does nothing while the tab is hidden
  const CATALOG_EVERY = 4;    // ticks between two catalog refreshes while nothing runs (about 3 s)
  const ACTIVE = ["running", "stopping"];

  let CAT = null, CAT_ERR = "";
  let FILTER = null;                  // the language the list shows (null = not chosen yet: the language of the page when a voice exists for it)
  let JOBS = null, JOBS_SIG = "";     // /audiogen/jobs: the jobs of this run, the settings and the recipes
  let WATCH = "";                     // id of the job whose result this page shows
  let SIG = "", ticks = 0, BUSY_REQ = false, STAGE_KEY = "", FINAL_KEY = "";
  let AUDIO_URL = "", LAST = null;    // blob URL of the audio shown, and what was asked for it
  let DL_SEEN = {};                   // download states seen in the last tick (a finished download refreshes the catalog)
  let root = null, P = {}, timer = 0;

  // ---------- small helpers
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const setText = (el, s) => { if (el && el.textContent !== s) el.textContent = s; };
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("aud_err_generic");
  const ntext = (k, fb) => (typeof I18N !== "undefined" && I18N.en && I18N.en[k] != null) ? T(k) : fb; // a catalog note in the language of the page when a translation exists
  // the Kokoro entries (one per language) share their notes, and the Kitten entries their licence note
  const noteId = (id, also) => ["kokoro", also].find((f) => f && String(id).indexOf(f + "-") === 0) || id;
  const isSession = (e) => !!e && e.name === "SessionError";
  const isActive = (s) => !!s && ACTIVE.includes(s.state);
  const downloads = () => (typeof DL !== "undefined" && DL) || {};
  const mb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(1) + " MB");
  const mbText = (m) => (m >= 1000 ? (m / 1024).toFixed(1) + " GB" : Math.round(m) + " MB");
  const entries = () => (CAT && CAT.entries) || [];
  const installed = () => entries().filter((e) => e.installed);
  // on a page in Portuguese Canora comes first in the list and is the one chosen (owner, 2026-12-27: the only one that sounds Brazilian)
  const ptFirst = (l) => (typeof LANG !== "undefined" && LANG === "pt" ? [...l.filter((e) => e.id === "canora-portuguese"), ...l.filter((e) => e.id !== "canora-portuguese")] : l);
  const entryOf = (id) => entries().find((e) => e.id === id) || null;
  const selected = () => entryOf(P.model && P.model.value) || installed()[0] || null;
  const jobList = () => (JOBS && JOBS.jobs) || [];
  const activeJob = () => jobList().find(isActive) || null;
  const textMax = () => (CAT && CAT.text_max) || 4000;
  const genderText = (g) => (g === "female" ? T("aud_female") : g === "male" ? T("aud_male") : "");

  // ---------- why the Speak button is off (empty = it can start)
  function whyNot() {
    if (!CAT) return "aud_why_loading";
    if (!CAT.ready) return "aud_why_not_ready";
    if (!installed().length) return "aud_why_no_model";
    if (activeJob() || BUSY_REQ) return "aud_why_busy";
    const txt = P.text.value.trim();
    if (!txt || txt.length > textMax()) return "aud_why_text";
    const e = selected();
    if (e && e.fit && e.fit.verdict === "no_fit") return "aud_why_ram";
    return "";
  }

  // ---------- the static structure (built once; texts are painted by paintTexts so a language change needs no rebuild)
  const TEXTS = []; // [element, key] pairs painted by paintTexts
  function field(id, labelKey, control) {
    const lab = h("label", { for: id }, "");
    TEXTS.push([lab, labelKey]);
    return h("div", { class: "aud-field" }, lab, control);
  }
  function build() {
    P.title = h("h3", { id: "aud-h", class: "sr" }, "");
    P.intro = h("p", { class: "hint" }, "");
    P.langnote = h("p", { class: "hint" }, "");
    P.synth_h = h("strong", { id: "aud-synth-h" }, "");
    P.synth_t = h("p", { style: "margin:6px 0 0", id: "aud-synth-t" }, "");
    P.synth = h("div", { class: "card warn", id: "aud-synth", role: "group", "aria-labelledby": "aud-synth-h" }, P.synth_h, P.synth_t);
    P.synth2_h = h("strong", { id: "aud-synth2-h" }, "");
    P.synth2_t = h("p", { style: "margin:6px 0 0", id: "aud-synth2-t" }, "");
    P.synth2 = h("div", { class: "card warn", id: "aud-synth2", role: "group", "aria-labelledby": "aud-synth2-h" }, P.synth2_h, P.synth2_t);
    P.msg = h("p", { class: "hint", id: "aud-msg", hidden: "" }, "");
    P.models_h = h("h4", {}, "");
    P.filter = h("select", { id: "aud-langfilter", "aria-label": "" });
    P.filter.onchange = () => { FILTER = P.filter.value; renderModels(true); };
    P.filterrow = h("div", { class: "catfilter", role: "group", id: "aud-filterrow", style: "flex-direction:column;align-items:flex-start;gap:4px" }, h("label", { for: "aud-langfilter", id: "aud-langfilter-l", style: "margin:0" }, ""), P.filter);
    P.none = h("p", { class: "hint", id: "aud-none", hidden: "" }, "");
    P.list = h("ul", { id: "aud-list", class: "mlx-list", "aria-labelledby": "aud-h" });
    P.why_busy = h("span", { id: "aud-del-why", class: "sr" }, "");

    P.model = h("select", { id: "aud-model", onchange: () => { onModel(true); paintForm(); } });
    P.model_link = h("button", { type: "button", class: "linkbtn", id: "aud-go-models", hidden: "" }, "");
    P.model_link.onclick = () => goModels();
    // an attention card at the top of the screen while no audio model is downloaded (the link next to the model list is easy to miss)
    P.nomodel_h = h("strong", { id: "aud-nomodel-h" }, "");
    P.nomodel_t = h("p", { style: "margin:6px 0 0" }, "");
    P.nomodel_btn = h("button", { type: "button", class: "btn", id: "aud-nomodel-btn" }, "");
    P.nomodel_btn.onclick = () => goModels();
    P.nomodel = h("div", { class: "card warn", id: "aud-nomodel", role: "group", "aria-labelledby": "aud-nomodel-h", hidden: "" }, P.nomodel_h, P.nomodel_t, h("div", { class: "row" }, P.nomodel_btn));
    P.lang = h("select", { id: "aud-lang" });
    P.voice = h("select", { id: "aud-voice" });
    P.text = h("textarea", { id: "aud-text", rows: "5", maxlength: "4000", autocomplete: "off", spellcheck: "true", oninput: () => { paintCount(); paintForm(); } });
    P.count = h("div", { class: "hint", id: "aud-count" }, "");
    P.text.setAttribute("aria-describedby", "aud-count");
    P.speed = h("input", { id: "aud-speed", type: "range", min: "0.5", max: "2", step: "0.05", value: "1", oninput: () => paintSpeed() });
    P.speed.value = "1"; // the attribute only sets the default of a real input
    P.speed_out = h("span", { id: "aud-speed-out", "aria-live": "off" }, "");
    P.speed.setAttribute("aria-describedby", "aud-speed-out");
    P.keep = h("input", { id: "aud-keep", type: "checkbox" });
    P.keep_t = h("span", { id: "aud-keep-t" }, "");
    P.keep_lab = h("label", { class: "check aud-check", for: "aud-keep" }, P.keep, P.keep_t);
    P.keep_hint = h("div", { class: "hint", id: "aud-keep-hint" }, "");
    P.keep.setAttribute("aria-describedby", "aud-keep-hint");
    P.go = h("button", { type: "button", class: "btn", id: "aud-go", "aria-describedby": "aud-why" }, "");
    P.go.onclick = () => start();
    P.stop = h("button", { type: "button", class: "btn sec", id: "aud-stop", hidden: "" }, "");
    P.stop.onclick = () => stop();
    P.why = h("p", { class: "hint", id: "aud-why" }, "");
    P.bar = h("progress", { id: "aud-bar", max: "100", value: "0", hidden: "" });
    P.line = h("span", { id: "aud-line" }, "");
    P.err = h("p", { id: "aud-err", class: "hint", hidden: "", style: "color:var(--err)" }, "");
    P.player = h("audio", { id: "aud-player", controls: "", preload: "auto" });
    P.save = h("button", { type: "button", class: "btn sec", id: "aud-save" }, "");
    P.save.onclick = () => save();
    P.result_h = h("h4", { id: "aud-result-h" }, "");
    // shown while the audio on the screen was NOT kept on this computer: the last chance to download it
    P.unkept = h("div", { class: "hint", id: "aud-unkept", hidden: "" }, "");
    P.result = h("div", { id: "aud-result", role: "group", "aria-labelledby": "aud-result-h", hidden: "" }, P.result_h, P.player, h("div", { class: "row" }, P.save), P.unkept);
    P.gen_h = h("h4", { id: "aud-gen-h" }, "");
    P.card = h("div", { class: "card", id: "aud-gen", role: "group", "aria-labelledby": "aud-gen-h" },
      P.gen_h,
      field("aud-model", "aud_model", h("div", { class: "aud-modelrow" }, P.model, P.model_link)),
      h("div", { class: "row" }, field("aud-lang", "aud_lang", P.lang), field("aud-voice", "aud_voice", P.voice)),
      field("aud-text", "aud_text", P.text), P.count,
      h("div", { class: "row" }, field("aud-speed", "aud_speed", h("div", { class: "aud-speedrow" }, P.speed, P.speed_out))),
      P.keep_lab, P.keep_hint,
      h("div", { class: "row", style: "margin-top:10px" }, P.go, P.stop),
      P.why,
      h("div", { class: "row" }, P.bar, P.line),
      P.err, P.result);
    // the list of speeches
    P.list_h = h("h4", { id: "aud-items-h" }, "");
    P.list_intro = h("p", { class: "hint" }, "");
    P.keepall = h("input", { id: "aud-keepall", type: "checkbox" });
    P.keepall.onchange = () => setSettings({ keep_audio: !!P.keepall.checked });
    P.keepall_t = h("span", {}, "");
    P.keepall_lab = h("label", { class: "check aud-check", for: "aud-keepall" }, P.keepall, P.keepall_t);
    P.cap = h("input", { id: "aud-cap", type: "number", min: "1", max: "100000", inputmode: "numeric", style: "width:7rem" });
    P.cap.onchange = () => { const n = Math.round(Number(P.cap.value)); const max = (JOBS && JOBS.cap_mb_max) || 100000; if (!Number.isFinite(n) || n < 1 || n > max) { showError(T("aud_cap_err", { max })); if (JOBS) P.cap.value = String(JOBS.cap_mb); return; } setSettings({ cap_mb: n }); };
    P.cap_lab = h("label", { for: "aud-cap" }, "");
    P.cap_hint = h("div", { class: "hint", id: "aud-cap-hint" }, "");
    P.cap.setAttribute("aria-describedby", "aud-cap-hint");
    P.used = h("p", { class: "hint", id: "aud-used" }, "");
    P.empty = h("p", { class: "hint", id: "aud-items-empty" }, "");
    P.items = h("ul", { id: "aud-items", class: "mlx-list", "aria-labelledby": "aud-items-h" });
    P.del_all = h("button", { type: "button", class: "btn sec sm", id: "aud-del-all" }, "");
    P.del_all.onclick = () => deleteAll();
    P.listcard = h("div", { class: "card", id: "aud-speeches", role: "group", "aria-labelledby": "aud-items-h" },
      P.list_h, P.list_intro, P.keepall_lab, h("div", { class: "row" }, h("div", { class: "aud-field" }, P.cap_lab, P.cap)), P.cap_hint, P.used, P.empty, P.items, h("div", { class: "row" }, P.del_all));
    // the models (download, delete) stay in Models; speaking and the list have their own screen, "Create audio" (#aud-screen)
    const screen = document.getElementById("aud-screen");
    root.replaceChildren(P.title, P.intro, P.langnote, P.synth, P.msg, P.models_h, P.filterrow, P.none, P.list, P.why_busy, ...(screen ? [] : [P.synth2, P.card, P.listcard]));
    if (screen) screen.replaceChildren(P.nomodel, P.synth2, P.card, P.listcard);
    paintTexts();
  }

  function paintTexts() {
    setText(P.title, T("aud_title"));
    setText(P.intro, T("aud_intro"));
    setText(P.langnote, T("aud_lang_note"));
    setText(P.synth_h, T("aud_synth_h")); setText(P.synth_t, T("aud_synth_t"));
    setText(P.synth2_h, T("aud_synth_h")); setText(P.synth2_t, T("aud_synth_t"));
    setText(P.model_link, T("aud_go_models"));
    setText(P.nomodel_h, T("aud_nomodel_h")); setText(P.nomodel_t, T("aud_nomodel_t")); setText(P.nomodel_btn, T("aud_go_models"));
    setText(P.models_h, T("aud_models_h"));
    setText(document.getElementById("aud-langfilter-l") || {}, T("aud_filter_by"));
    setText(P.none, T("aud_catalog_empty"));
    setText(P.why_busy, T("aud_delete_busy"));
    setText(P.gen_h, T("aud_gen_h"));
    for (const [el, k] of TEXTS) setText(el, T(k));
    setText(P.keep_t, T("aud_keep"));
    setText(P.keep_hint, T("aud_keep_hint"));
    setText(P.go, T("aud_speak"));
    setText(P.stop, ST_STOPPING() ? T("aud_stopping") : T("aud_stop"));
    setText(P.save, T("aud_download"));
    setText(P.unkept, T("aud_unkept_hint"));
    setText(P.result_h, T("aud_result_h"));
    setText(P.list_h, T("aud_list_h"));
    setText(P.list_intro, T("aud_list_intro"));
    setText(P.keepall_t, T("aud_keep_all"));
    setText(P.cap_lab, T("aud_cap"));
    setText(P.cap_hint, T("aud_cap_hint"));
    setText(P.empty, T("aud_list_empty"));
    setText(P.del_all, T("aud_delete_all"));
    P.text.setAttribute("placeholder", T("aud_text_ph"));
    P.bar.setAttribute("aria-label", T("aud_progress_aria"));
    P.player.setAttribute("aria-label", T("aud_player_aria"));
    paintCount(); paintSpeed();
  }
  const ST_STOPPING = () => { const j = activeJob(); return !!j && j.state === "stopping"; };
  function paintCount() { setText(P.count, T("aud_text_count", { n: P.text.value.length, max: textMax() })); }
  function paintSpeed() { setText(P.speed_out, T("aud_speed_value", { x: Number(P.speed.value).toFixed(2) })); }

  // ---------- the model cards (rebuilt only when what they show changes; the progress of a download is updated in place)
  function card(e) {
    const job = downloads()["audiogen:" + e.id];
    const running = job ? job.state === "running" : !!e.installing;
    const lic = e.license_url ? h("a", { href: safeHref(e.license_url), target: "_blank", rel: "noopener noreferrer" }, e.license) : e.license;
    const chipf = typeof chip === "function" ? chip : (k, v) => h("span", { class: "chip" }, k ? k + ": " : "", v);
    const fit = typeof fitBlock === "function" && e.fit && e.available ? fitBlock(e.fit, "aud:" + e.id) : null;
    const acts = [];
    const prog = h("span", { class: "mlx-prog aud-prog", "data-id": e.id, "data-job": "audiogen:" + e.id });
    if (!e.available) {
      const b = h("button", { type: "button", class: "btn sm", id: "aud-dl-" + e.id, "aria-label": T("mlx_dl_for", { name: nm(e) }), "aria-disabled": "true", "aria-describedby": "aud-unavail-" + e.id, "data-tip": T("aud_unavailable", { reason: ntext("aud_unavail_" + e.id, e.unavailable) }) }, T("cat_dl"));
      b.onclick = () => announce(T("aud_unavailable", { reason: ntext("aud_unavail_" + e.id, e.unavailable) }));
      acts.push(b);
    } else if (running) acts.push(prog);
    else {
      if (e.installed) {
        const use = h("button", { type: "button", class: "btn sm", id: "aud-use-" + e.id, "aria-label": T("aud_use_for", { name: nm(e) }) }, T("aud_use"));
        use.onclick = () => useModel(e);
        acts.push(use);
        const del = h("button", { type: "button", class: "btn sec sm", id: "aud-del-" + e.id, "aria-label": T("mlx_remove_for", { name: nm(e) }) }, T("mlx_remove"));
        if (e.speaking || (activeJob() && activeJob().model === e.id)) {
          del.setAttribute("aria-disabled", "true"); del.setAttribute("data-tip", T("aud_delete_busy")); del.setAttribute("aria-describedby", "aud-del-why");
        }
        del.onclick = () => { if (del.getAttribute("aria-disabled") === "true") { announce(T("aud_delete_busy")); return; } remove(e); };
        acts.push(del);
      } else {
        acts.push(h("button", { type: "button", class: "btn sm", id: "aud-dl-" + e.id, "aria-label": T("mlx_dl_for", { name: nm(e) }), onclick: () => download(e) }, T("cat_dl")));
      }
      acts.push(prog);
    }
    // licence and credits: a button that opens the notices the licences ask us to show (Apache texts are linked, not copied)
    const credits = h("div", { id: "aud-credits-" + e.id, hidden: "", class: "hint" },
      ...(e.credits || []).map((c) => h("div", {}, c)),
      e.maker_request ? h("div", {}, e.maker_request) : null,
      h("div", {}, h("a", { href: safeHref((CAT && CAT.apache_url) || "https://www.apache.org/licenses/LICENSE-2.0"), target: "_blank", rel: "noopener noreferrer" }, T("aud_credits_apache"))));
    const cbtn = h("button", { type: "button", class: "linkbtn", id: "aud-credits-btn-" + e.id, "aria-expanded": "false", "aria-controls": "aud-credits-" + e.id }, T("aud_credits"));
    cbtn.onclick = () => {
      const open = credits.hidden; credits.hidden = !open; cbtn.setAttribute("aria-expanded", String(open));
      cbtn.textContent = open ? T("aud_credits_hide") : T("aud_credits");
    };
    const soon = (e.planned || []).length ? T("aud_langs_soon", { list: e.planned.join(", ") }) : "";
    return h("li", { class: "card", id: "aud-m-" + e.id },
      h("div", { class: "cat-title" }, h("strong", {}, nm(e)),
        e.experimental ? h("span", { class: "chip warn aud-exp", id: "aud-exp-" + e.id, title: T("aud_experimental_note") }, T("aud_experimental")) : null,
        e.installed ? h("span", { class: "badge", style: "background:var(--muted)" }, T("mlx_have")) : null),
      h("div", { class: "row", style: "margin-top:6px" }, chipf(T("aud_family"), e.family), chipf(T("cat_license"), lic), chipf(T("aud_langs"), (e.langs || []).join(", "))),
      fit,
      e.experimental ? h("div", { class: "hint", id: "aud-exp-note-" + e.id, style: "margin-top:8px" }, T("aud_experimental_note")) : null,
      !e.available ? h("div", { class: "hint", id: "aud-unavail-" + e.id, style: "margin-top:8px" }, T("aud_unavailable", { reason: ntext("aud_unavail_" + e.id, e.unavailable) })) : null,
      h("div", { class: "hint", style: "margin-top:8px" }, T("aud_size", { dl: mb(e.size), ram: mbText(e.ram_mb) })),
      (e.voices || []).length ? h("div", { class: "hint" }, T("aud_voices", { list: e.voices.map((v) => v.label).join(", ") })) : null,
      e.id === "kokoro-82m-pt" ? h("div", { class: "hint" }, T("aud_accent_kokoro_pt")) : null,
      e.id === "kokoro-82m-zh" ? h("div", { class: "hint" }, T("aud_note_kokoro_zh")) : null,
      /^vits-/.test(e.id) ? h("div", { class: "hint", id: "aud-note-" + e.id }, T("aud_note_vits") + " " + T("aud_note_" + e.id.replace(/-/g, "_"))) : null,
      soon ? h("div", { class: "hint" }, soon) : null,
      e.license_note ? h("div", { class: "hint" }, ntext("aud_license_" + noteId(e.id, "kitten"), e.license_note)) : null,
      typeof licenceBox === "function" ? licenceBox(e.license, e.id, e.license_url) : null,
      h("div", { class: "hint" }, T("aud_speed_label", { note: ntext("aud_speed_" + (e.id === "kokoro-82m-zh" ? e.id : noteId(e.id)), e.speed_note) })),
      h("div", { class: "row" }, cbtn), credits,
      h("div", { class: "row" }, ...acts));
  }
  // ---------- the language filter of the list: only a model being downloaded is always listed
  const baseLang = (l) => String(l || "").split("-")[0].toLowerCase();
  function langList() {
    const seen = new Set();
    for (const e of (CAT && CAT.entries) || []) for (const l of e.langs || []) seen.add(l);
    // a plain code ("pt", a model that speaks every region) is not listed again when a regional one ("pt-BR") is: the regional filter lists both
    return Array.from(seen).filter((l) => l.indexOf("-") >= 0 || !Array.from(seen).some((o) => o !== l && baseLang(o) === l.toLowerCase()));
  }
  // the catalog name carries an English language note ("(Portuguese)", "(31 languages)"): it is replaced by the language in the language of the screen
  function nm(e) {
    const m = /^(.*?)\s*\(([A-Z][a-z]+|\d+ languages)\)\s*$/.exec(e.name || "");
    if (!m) return e.name;
    const ls = e.langs || [];
    const note = /^\d+/.test(m[2]) ? T("aud_n_langs", { n: ls.length || m[2].split(" ")[0] }) : ls.length === 1 ? langOnly(ls[0]) : null;
    if (note === null) return e.name; // a note that is not a language (Kokoro fine-tune has a hyphen and a space: not matched either)
    return m[1] + " (" + String(note).replace(/\s*\(([^)]*)\)/, ", $1") + ")"; // "português (Brasil)" inside the brackets reads "português, Brasil"
  }
  function langOnly(l) {
    try { if (typeof Intl !== "undefined" && Intl.DisplayNames) { const n = new Intl.DisplayNames([typeof LANG !== "undefined" ? LANG : "en"], { type: "language" }).of(l); if (n && n !== l) return n; } } catch (e) { /* the code is enough */ }
    return l;
  }
  function langName(l) {
    try { if (typeof Intl !== "undefined" && Intl.DisplayNames) { const n = new Intl.DisplayNames([typeof LANG !== "undefined" ? LANG : "en"], { type: "language" }).of(l); if (n && n !== l) return n + " (" + l + ")"; } } catch (e) { /* the code is enough */ }
    return l;
  }
  function inList(e) {
    if (FILTER === "") return true;
    if (e.installing) return true; // a download in progress stays in view; an installed model of another language is hidden like any other (All languages lists everything)
    // an entry that lists a plain code ("pt": Supertonic) speaks every region of it ("pt-BR")
    return (e.langs || []).some((l) => l === FILTER || (l.indexOf("-") < 0 && l.toLowerCase() === baseLang(FILTER)));
  }
  function paintFilter() {
    const all = langList().sort((a, b) => langName(a).localeCompare(langName(b)));
    if (FILTER === null) {
      const ui = baseLang(typeof LANG !== "undefined" ? LANG : "pt");
      FILTER = all.find((l) => baseLang(l) === ui) || (all.includes("pt-BR") ? "pt-BR" : "");
    }
    const sig = all.join(",") + "|" + (typeof LANG !== "undefined" ? LANG : "") + "|" + FILTER;
    if (P.filter._sig === sig) return;
    P.filter._sig = sig;
    P.filter.replaceChildren(h("option", { value: "" }, T("aud_filter_all")), ...all.map((l) => h("option", { value: l }, langName(l))));
    P.filter.value = FILTER;
  }
  function renderModels(force) {
    if (!CAT) return;
    const dls = downloads();
    const aj = activeJob();
    const sig = JSON.stringify([typeof LANG !== "undefined" ? LANG : "", FILTER, CAT.entries.map((e) => [e.id, e.installed, e.installing, e.speaking || (aj && aj.model === e.id), e.fit && e.fit.verdict]), CAT.entries.map((e) => (dls["audiogen:" + e.id] || {}).state || "")]);
    if (!force && sig === SIG) return;
    SIG = sig;
    paintFilter();
    const shown = ptFirst(CAT.entries.filter(inList));
    P.list.replaceChildren(...shown.map(card));
    P.none.hidden = shown.length > 0;
    paintSelect();
    progressTick();
  }
  // progress and failures of the downloads, in place (rebuilding the card every second would drop the keyboard focus)
  function progBoxes() {
    const out = [];
    const walk = (n) => { for (const c of Array.from(n.children || [])) { if ((c.className || "").split(" ").includes("aud-prog")) out.push(c); else walk(c); } };
    walk(P.list);
    return out;
  }
  function progressTick() {
    const dls = downloads();
    for (const el of progBoxes()) {
      const id = el.getAttribute("data-id");
      const jobId = "audiogen:" + id, p = dls[jobId];
      const kids = Array.from(el.children);
      let bar = kids.find((c) => (c.tagName || c.tag || "").toLowerCase() === "progress");
      let txt = kids.find((c) => (c.tagName || c.tag || "").toLowerCase() === "span");
      if (p && p.state === "running") {
        const pct = p.total ? Math.floor((p.done / p.total) * 100) : 0;
        if (!bar) {
          bar = h("progress", { max: 100, "aria-label": T("dl_progress") }); txt = h("span", { class: "pt" });
          const cancel = h("button", { type: "button", class: "btn sec sm", "aria-label": T("hf_cancel_for", { name: id }), onclick: () => post("/downloads/cancel", { id: jobId }).catch(() => {}) }, T("cancel"));
          el.replaceChildren(bar, txt, cancel);
        }
        bar.value = pct; setText(txt, pct + "%");
      } else if (p && p.state === "error") {
        let cd = ""; try { cd = JSON.parse(p.message).code; } catch (e) { cd = ""; }
        const s = cd === "err_cancelled" ? "" : T("error") + ": " + (typeof tm === "function" ? tm(p.message) : p.message);
        if (el.textContent !== s) { el.textContent = s; el.style.color = "var(--err)"; }
      } else if (el.children.length || el.textContent) el.replaceChildren();
    }
  }
  // "Use": the Create audio screen opens with this model chosen in the list
  function useModel(e) {
    if (P.model) { P.model.value = e.id; onModel(true); paintForm(); }
    if (typeof tab === "function") tab("aud");
    if (P.text && P.text.focus) P.text.focus();
    announce(T("aud_use_done", { name: nm(e) }));
  }
  function goModels() {
    if (typeof tab === "function") tab("models");
    const b = document.getElementById("mt-aud"); if (b && b.click) b.click();
  }
  function paintSelect() {
    const ins = installed(), none = !ins.length;
    const key = none ? "none:" + T("aud_no_model_opt") : ins.map((e) => e.id).join("|");
    P.model.disabled = none; P.model_link.hidden = !none;
    P.nomodel.hidden = !(CAT && none); // not before the catalog is known: no flash of the card while it loads
    if (P.model_key !== key) {
      P.model_key = key;
      const cur = P.model.value;
      P.model.replaceChildren(...(none ? [h("option", { value: "" }, T("aud_no_model_opt"))] : ins.map((e) => h("option", { value: e.id }, e.experimental ? T("aud_experimental_opt", { name: nm(e) }) : nm(e)))));
      P.model.value = ins.some((e) => e.id === cur) ? cur : ins[0] ? ptFirst(ins)[0].id : "";
      onModel(false);
    }
  }
  // the languages and the voices of the chosen model
  function onModel(userChange) {
    const e = selected();
    if (!e) { P.lang.replaceChildren(); P.voice.replaceChildren(); return; }
    const curL = P.lang.value, curV = P.voice.value;
    P.lang.replaceChildren(...(e.langs || []).map((l) => h("option", { value: l }, (e.langs || []).length > 4 ? langName(l) : l)));
    P.lang.value = !userChange && (e.langs || []).includes(curL) ? curL : (e.langs || [])[0] || "";
    P.voice.replaceChildren(...(e.voices || []).map((v) => h("option", { value: v.id }, v.label + (genderText(v.gender) ? " (" + genderText(v.gender) + ")" : ""))));
    P.voice.value = !userChange && (e.voices || []).some((v) => v.id === curV) ? curV : ((e.voices || [])[0] || {}).id || "";
  }

  // ---------- the Speak / Stop buttons and the progress line
  function paintForm() {
    const why = whyNot();
    if (why) P.go.setAttribute("aria-disabled", "true"); else P.go.removeAttribute("aria-disabled");
    setText(P.why, why ? T(why) : "");
    P.why.hidden = !why;
    const aj = activeJob();
    P.stop.hidden = !aj;
    setText(P.stop, aj && aj.state === "stopping" ? T("aud_stopping") : T("aud_stop"));
    if (aj && aj.state === "stopping") P.stop.setAttribute("aria-disabled", "true"); else P.stop.removeAttribute("aria-disabled");
  }
  function paintJob() {
    const aj = activeJob();
    if (aj) {
      P.bar.hidden = false;
      P.bar.value = aj.state === "stopping" ? P.bar.value : aj.total ? Math.round(5 + 90 * Math.min(1, aj.done / Math.max(1, aj.total))) : 3;
      const line = aj.state === "stopping" ? T("aud_stopping") : aj.total ? T("aud_progress", { done: Math.min(aj.done + 1, aj.total), total: aj.total }) : T("aud_stage_loading");
      setText(P.line, line);
      // announce when the STAGE changes, never on every sentence
      const key = aj.id + ":" + (aj.state === "stopping" ? "stopping" : aj.total ? "speaking" : "loading");
      if (key !== STAGE_KEY) { STAGE_KEY = key; announce(line); }
    } else P.bar.hidden = true;
  }

  // ---------- actions
  function showError(m) { P.err.textContent = m || ""; P.err.hidden = !m; if (m) announce(m); }
  async function start() {
    if (P.go.getAttribute("aria-disabled") === "true") { const w = whyNot(); if (w) announce(T(w)); return; }
    const e = selected(); if (!e) return;
    showError("");
    const body = { model: e.id, text: P.text.value.trim(), voice: P.voice.value, lang: P.lang.value, speed: Number(Number(P.speed.value).toFixed(2)), keep: !!P.keep.checked };
    BUSY_REQ = true; paintForm();
    try {
      const st = await (await post("/audiogen/speak", body)).json();
      LAST = { model: e.id, voice: body.voice, speed: body.speed, id: st.id };
      WATCH = st.id; FINAL_KEY = ""; STAGE_KEY = "";
      dropAudio();
      JOBS = Object.assign({}, JOBS || {}, { jobs: [st].concat(jobList().filter((j) => j.id !== st.id)) });
    } catch (x) { BUSY_REQ = false; if (!isSession(x)) showError(errText(x)); paintForm(); return; }
    BUSY_REQ = false;
    paintJob(); paintForm();
  }
  async function stop() {
    const aj = activeJob();
    if (!aj || aj.state === "stopping") return;
    try { await post("/audiogen/stop"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    JOBS = Object.assign({}, JOBS, { jobs: jobList().map((j) => (j.id === aj.id ? Object.assign({}, j, { state: "stopping" }) : j)) });
    paintJob(); paintForm();
    await refreshJobs();
  }
  function dropAudio() {
    if (AUDIO_URL) { try { URL.revokeObjectURL(AUDIO_URL); } catch (e) { /* ignore */ } AUDIO_URL = ""; }
    P.result.hidden = true; P.unkept.hidden = true; P.player.removeAttribute("src");
  }
  async function showAudio(id, play, kept) {
    try {
      const blob = await (await api("/audiogen/file/" + encodeURIComponent(id))).blob();
      dropAudio();
      AUDIO_URL = URL.createObjectURL(blob);
      P.player.setAttribute("src", AUDIO_URL);
      WATCH = id;
      P.result.hidden = false;
      P.unkept.hidden = kept !== false; // only a speech that was not kept says so (a kept one is played from the list: kept is not given)
      if (play && P.player.play) { const r = P.player.play(); if (r && r.catch) r.catch(() => {}); }
      return true;
    } catch (x) { if (!isSession(x)) showError(/err_aud_no_result/.test(String((x && x.message) || "")) ? T("aud_not_kept") : errText(x)); return false; }
  }
  // the Download button of a speech in the list: its audio is fetched again (it is kept on this computer) and handed to the browser as a file
  async function downloadItem(it) {
    try {
      const blob = await (await api("/audiogen/file/" + encodeURIComponent(it.id))).blob();
      const url = URL.createObjectURL(blob);
      const a = h("a", { href: url, download: "buriti-speech-" + it.id + ".wav", style: "display:none" });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => { try { URL.revokeObjectURL(url); } catch (e) { /* ignore */ } }, 4000);
      announce(T("aud_saved"));
    } catch (x) { if (!isSession(x)) showError(/err_aud_no_result/.test(String((x && x.message) || "")) ? T("aud_not_kept") : errText(x)); }
  }
  function save() {
    if (!AUDIO_URL) return;
    const a = h("a", { href: AUDIO_URL, download: "buriti-speech-" + (WATCH || "x") + ".wav", style: "display:none" });
    document.body.append(a); a.click(); a.remove();
    announce(T("aud_saved"));
  }
  async function download(e) {
    try { await post("/audiogen/download", { id: e.id }); msg(T("mlx_started", { name: nm(e) })); if (typeof pollDownloads === "function") pollDownloads(); await loadCatalog(); }
    catch (x) { if (!isSession(x)) msg(errText(x), true); }
  }
  async function remove(e) {
    if (!window.confirm(T("mlx_remove_confirm", { name: nm(e) }))) return;
    try { await post("/audiogen/delete", { id: e.id }); await loadCatalog(); msg(T("mlx_removed", { name: nm(e) })); if (typeof refreshFree === "function") refreshFree(); }
    catch (x) { if (!isSession(x)) msg(errText(x), true); await loadCatalog(); }
  }
  function msg(text, err) { P.msg.textContent = text || ""; P.msg.hidden = !text; P.msg.style.color = err ? "var(--err)" : ""; if (text) announce(text); }

  // ---------- the list of speeches: the text always, the audio only when it was asked for
  function itemCard(it) {
    const excerpt = it.text.length > 90 ? it.text.slice(0, 90) + "..." : it.text;
    const play = h("button", { type: "button", class: "btn sm", id: "aud-play-" + it.id, "aria-label": T("aud_play_for", { text: excerpt }) }, T("aud_play"));
    play.onclick = () => showAudio(it.id, true);
    // a speech whose audio was not kept has nothing to download
    const dl = it.has_audio ? h("button", { type: "button", class: "btn sec sm", id: "aud-itemdl-" + it.id, "aria-label": T("aud_download_for", { text: excerpt }) }, T("aud_download")) : null;
    if (dl) dl.onclick = () => downloadItem(it);
    const again = h("button", { type: "button", class: "btn sec sm", id: "aud-again-" + it.id }, T("aud_again"));
    again.onclick = () => useRecipe(it);
    const del = h("button", { type: "button", class: "btn sec sm", id: "aud-itemdel-" + it.id, "aria-label": T("aud_delete_for", { text: excerpt }) }, T("aud_delete"));
    del.onclick = () => deleteItem(it);
    return h("li", { class: "card", id: "aud-it-" + it.id },
      h("div", {}, excerpt),
      h("div", { class: "hint" }, T("aud_item_line", { model: it.model, voice: it.voice, seconds: Number(it.seconds).toFixed(1), speed: Number(it.speed).toFixed(2) }) + (it.has_audio ? " · " + T("aud_kept") : "")),
      h("div", { class: "row" }, play, dl, again, del));
  }
  function renderItems(force) {
    if (!JOBS) return;
    const items = JOBS.items || [];
    const sig = JSON.stringify([typeof LANG !== "undefined" ? LANG : "", JOBS.keep_audio, JOBS.cap_mb, JOBS.used_bytes, items.map((i) => [i.id, i.has_audio])]);
    if (!force && sig === JOBS_SIG) return;
    JOBS_SIG = sig;
    P.keepall.checked = !!JOBS.keep_audio;
    if (typeof document === "undefined" || document.activeElement !== P.cap) P.cap.value = String(JOBS.cap_mb);
    setText(P.used, T("aud_used", { used: mb(JOBS.used_bytes || 0) }));
    P.empty.hidden = items.length > 0;
    P.items.replaceChildren(...items.map(itemCard));
    P.del_all.hidden = items.length === 0;
  }
  function useRecipe(it) {
    if (entryOf(it.model) && entryOf(it.model).installed) { P.model.value = it.model; onModel(true); }
    const e = selected();
    if (e && (e.voices || []).some((v) => v.id === it.voice)) P.voice.value = it.voice;
    P.text.value = it.text; P.speed.value = String(it.speed);
    paintCount(); paintSpeed(); paintForm();
    P.text.focus();
    announce(T("aud_again_done"));
  }
  async function setSettings(body) {
    try { JOBS = Object.assign({}, JOBS, await (await post("/audiogen/settings", body)).json()); }
    catch (x) { if (!isSession(x)) showError(errText(x)); await refreshJobs(); return; }
    renderItems(true);
  }
  async function deleteItem(it) {
    try { await post("/audiogen/item/delete", { id: it.id }); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    if (WATCH === it.id) dropAudio();
    await refreshJobs(true);
  }
  async function deleteAll() {
    if (!window.confirm(T("aud_delete_all_confirm"))) return;
    try { await post("/audiogen/items/delete-all"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    dropAudio();
    await refreshJobs(true);
  }

  // ---------- polling
  async function loadCatalog() {
    try { CAT = await (await api("/audiogen/models")).json(); CAT_ERR = ""; }
    catch (x) { if (isSession(x)) return; CAT_ERR = errText(x); if (!CAT) CAT = { ready: false, entries: [], text_max: 4000 }; msg(T("aud_load_error", { reason: CAT_ERR }), true); }
    renderModels(false); paintForm();
  }
  async function refreshJobs(force) {
    try { JOBS = await (await api("/audiogen/jobs")).json(); } catch (x) { return false; }
    paintJob();
    const mine = jobList().find((j) => j.id === WATCH);
    if (mine && !isActive(mine) && FINAL_KEY !== mine.id) {
      FINAL_KEY = mine.id; BUSY_REQ = false;
      if (mine.state === "done") {
        const shown = await showAudio(mine.id, false, !!mine.kept);
        announce(T("aud_done", { seconds: Number(mine.seconds).toFixed(1) })); setText(P.line, T("aud_done", { seconds: Number(mine.seconds).toFixed(1) }));
        if (shown && !mine.kept) announce(T("aud_unkept_hint"));
      }
      else if (mine.state === "stopped") { announce(T("aud_stopped")); setText(P.line, T("aud_stopped")); }
      else if (mine.state === "failed") { showError(errText({ message: mine.error })); setText(P.line, ""); }
    }
    renderItems(!!force); paintForm(); renderModels(false);
    return true;
  }
  // the work runs while Models (audio tab) or the Create audio screen is on show
  function visible() {
    const sec = document.getElementById("s-aud");
    return (!!root && !!root.parentNode && !root.hidden) || (!!sec && !!sec.classList && sec.classList.contains("on"));
  }
  async function tick() {
    timer = 0;
    try {
      if (visible()) {
        ticks++;
        const dls = downloads(); let finished = false;
        for (const [id, p] of Object.entries(dls)) { if (id.startsWith("audiogen:") && DL_SEEN[id] === "running" && p.state !== "running") finished = true; DL_SEEN[id] = p.state; }
        if (activeJob() || BUSY_REQ) await refreshJobs();
        if (finished || !CAT || ticks % CATALOG_EVERY === 0) { await loadCatalog(); if (!activeJob()) await refreshJobs(); }
        progressTick();
      }
    } catch (e) { /* the next tick tries again */ }
    timer = setTimeout(tick, activeJob() ? TICK_MS : TICK_MS * 2);
  }

  // ---------- start
  async function init() {
    root = document.getElementById("mp-aud");
    if (!root) return;
    build();
    paintForm();
    await loadCatalog();
    await refreshJobs(true);
    // a job that runs (the page was reloaded, or another tab started it): follow it
    const aj = activeJob(); if (aj) WATCH = aj.id;
    timer = setTimeout(tick, TICK_MS);
  }
  // a language change: the texts come from t(), so they are painted again (the form keeps what the user typed)
  window.audRelang = function () {
    if (!root || !P.list) return;
    paintTexts(); renderModels(true); renderItems(true); paintForm(); paintJob();
    if (CAT && selected()) { const l = P.lang.value, v = P.voice.value; onModel(false); P.lang.value = l; P.voice.value = v; }
  };
  window.audInit = init;
  init().catch(() => {});
})();
