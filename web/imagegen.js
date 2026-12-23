// Image generation (owner's decision of 2026-12-10): the "Image generation" sub-tab of the Models page. Models (cards with Download / Delete
// and the fit chip) and, under them, the panel that draws a picture: prompt, size, steps, seed, Draw / Stop, a progress line, the result
// and Save PNG. Everything runs in the server (`/api/imagegen/*`, Buriti's own engine, one job at a time); this file is only the page.
// All DOM is built with h() (no innerHTML). Nothing is stored by the page: the picture lives in a blob URL until the next one.
// Accessibility: real buttons; a control that cannot be used now is aria-disabled (still focusable) and says why through aria-describedby;
// state goes through announce() ONLY when the stage changes (reading the text, drawing, decoding, done), never on every tick.
(function () {
  "use strict";
  const TICK_MS = 700;        // one timer: follows a running job fast, refreshes the catalog slowly, does nothing while the tab is hidden
  const CATALOG_EVERY = 4;    // ticks between two catalog refreshes while nothing runs (about 3 s)
  const ACTIVE = ["running", "stopping"];

  let CAT = null, CAT_ERR = "";
  let ST = null;                 // last job status of the server
  let WATCH = 0;                 // id of the job whose result this page shows
  let SIG = "", ticks = 0, BUSY_REQ = false, STAGE_KEY = "", FINAL_KEY = 0;
  let PIC_URL = "", LAST_PROMPT = "", LAST_SEED = null, STEPS_DIRTY = false;
  let DL_SEEN = {};              // download states seen in the last tick (a finished download refreshes the catalog)
  let GAL = null, GAL_SIG = "";   // the user's list of pictures (recipes, settings, the notice)
  const THUMBS = new Map();       // item id -> blob URL of its kept picture
  let root = null, P = {};

  // ---------- small helpers
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const setText = (el, s) => { if (el && el.textContent !== s) el.textContent = s; };
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("img_err_generic");
  const isSession = (e) => !!e && e.name === "SessionError";
  const isActive = (s) => !!s && ACTIVE.includes(s.state);
  const downloads = () => (typeof DL !== "undefined" && DL) || {};
  const gb = (b) => (b / 1e9).toFixed(2) + " GB";
  const mbText = (m) => (m >= 1000 ? (m / 1024).toFixed(1) + " GB" : Math.round(m) + " MB");
  const entries = () => (CAT && CAT.entries) || [];
  const installed = () => entries().filter((e) => e.installed);
  const entryOf = (id) => entries().find((e) => e.id === id) || null;
  const selected = () => entryOf(P.model && P.model.value) || installed()[0] || null;
  const stepsMax = (e) => (e && e.max_steps) || (CAT && CAT.steps_max) || 50;
  const hasKey = (k) => typeof I18N !== "undefined" && I18N.en && I18N.en[k] != null;

  // ---------- why the Draw button is off (empty = it can start)
  function whyNot() {
    if (!CAT) return "img_why_loading";
    if (!CAT.ready) return "img_why_not_ready";
    if (!installed().length) return "img_why_no_model";
    if (isActive(ST) || BUSY_REQ) return "img_why_busy";
    if (!P.prompt.value.trim()) return "img_why_prompt";
    const e = selected();
    if (e && e.fit && e.fit.verdict === "no_fit") return "img_why_ram";
    return "";
  }

  // ---------- the static structure (built once; texts are painted by paintTexts so a language change needs no rebuild)
  const TEXTS = []; // [element, key] pairs painted by paintTexts
  function field(id, labelKey, control) {
    const lab = h("label", { for: id }, "");
    TEXTS.push([lab, labelKey]);
    return h("div", { class: "img-field" }, lab, control);
  }
  function build() {
    P.title = h("h3", { id: "img-h", class: "sr" }, "");
    P.intro = h("p", { class: "hint" }, "");
    P.slow = h("p", { class: "hint" }, "");
    P.banner = h("div", { class: "card warn", id: "img-banner", hidden: "", role: "status" }, "");
    P.msg = h("p", { class: "hint", id: "img-msg", hidden: "" }, "");
    P.models_h = h("h4", {}, "");
    P.none = h("p", { class: "hint", id: "img-none", hidden: "" }, "");
    P.list = h("ul", { id: "img-list", class: "mlx-list", "aria-labelledby": "img-h" });
    P.why_busy = h("span", { id: "img-del-why", class: "sr" }, "");

    P.model = h("select", { id: "img-model", onchange: () => { onModel(true); paintForm(); } });
    // no model downloaded: the list says so and a link goes to Models, image generation tab
    P.model_link = h("button", { type: "button", class: "linkbtn", id: "img-go-models", hidden: "" }, "");
    P.model_link.onclick = () => goModels();
    // an attention card at the top of the screen while no image model is downloaded (the link next to the model list is easy to miss)
    P.nomodel_h = h("strong", { id: "img-nomodel-h" }, "");
    P.nomodel_t = h("p", { style: "margin:6px 0 0" }, "");
    P.nomodel_btn = h("button", { type: "button", class: "btn", id: "img-nomodel-btn" }, "");
    P.nomodel_btn.onclick = () => goModels();
    P.nomodel = h("div", { class: "card warn", id: "img-nomodel", role: "group", "aria-labelledby": "img-nomodel-h", hidden: "" }, P.nomodel_h, P.nomodel_t, h("div", { class: "row" }, P.nomodel_btn));
    P.prompt = h("textarea", { id: "img-prompt", rows: "3", maxlength: "4000", autocomplete: "off", spellcheck: "true", oninput: () => paintForm() });
    P.size = h("select", { id: "img-size" });
    P.steps = h("input", { id: "img-steps", type: "number", min: "1", max: "50", inputmode: "numeric", oninput: () => { STEPS_DIRTY = true; } });
    P.seed = h("input", { id: "img-seed", type: "text", inputmode: "numeric", autocomplete: "off", spellcheck: "false" });
    // the picture decoder: only for a model that ships the small decoder next to the full one (LCM); the small one is the default
    P.dec_fast = h("option", { value: "fast" }, "");
    P.dec_full = h("option", { value: "full" }, "");
    P.decoder = h("select", { id: "img-decoder" }, P.dec_fast, P.dec_full);
    P.dec_hint = h("div", { class: "hint", id: "img-decoder-hint" }, "");
    P.decoder.setAttribute("aria-describedby", "img-decoder-hint");
    P.dec_wrap = h("div", { id: "img-decoder-wrap", hidden: "" }, field("img-decoder", "img_decoder_label", P.decoder), P.dec_hint);
    P.keep = h("input", { id: "img-keep", type: "checkbox" });
    P.keep_t = h("span", { id: "img-keep-t" }, "");
    P.keep_lab = h("label", { class: "check img-check", for: "img-keep" }, P.keep, P.keep_t);
    P.keep_hint = h("div", { class: "hint", id: "img-keep-hint" }, "");
    P.keep.setAttribute("aria-describedby", "img-keep-hint");
    P.go = h("button", { type: "button", class: "btn", id: "img-go", "aria-describedby": "img-why" }, "");
    P.go.onclick = () => start();
    P.stop = h("button", { type: "button", class: "btn sec", id: "img-stop", hidden: "" }, "");
    P.stop.onclick = () => stop();
    P.why = h("p", { class: "hint", id: "img-why" }, "");
    P.bar = h("progress", { id: "img-bar", max: "100", value: "0", hidden: "" });
    P.line = h("span", { id: "img-line" }, "");
    P.err = h("p", { id: "img-err", class: "hint", hidden: "", style: "color:var(--err)" }, "");
    P.pic = h("img", { id: "img-pic", alt: "", style: "max-width:100%;height:auto;border-radius:8px;border:1px solid var(--line)" });
    P.seedused = h("p", { class: "hint", id: "img-seedused" }, "");
    P.useseed = h("button", { type: "button", class: "btn sec sm", id: "img-useseed" }, "");
    P.useseed.onclick = () => { if (LAST_SEED != null) { P.seed.value = String(LAST_SEED); P.seed.focus(); } };
    P.save = h("button", { type: "button", class: "btn sec", id: "img-save" }, "");
    P.save.onclick = () => save();
    P.result = h("div", { id: "img-result", hidden: "" }, P.pic, P.seedused, h("div", { class: "row" }, P.save, P.useseed));
    P.gen_h = h("h4", { id: "img-gen-h" }, "");
    P.steps_hint = h("div", { class: "hint", id: "img-steps-hint" }, "");
    P.steps.setAttribute("aria-describedby", "img-steps-hint");
    P.card = h("div", { class: "card", id: "img-gen", role: "group", "aria-labelledby": "img-gen-h" },
      P.gen_h,
      field("img-model", "img_model", h("div", { class: "img-modelrow" }, P.model, P.model_link)),
      field("img-prompt", "img_prompt", P.prompt),
      h("div", { class: "row" }, field("img-size", "img_size_label", P.size), field("img-steps", "img_steps", P.steps), field("img-seed", "img_seed", P.seed)),
      P.steps_hint,
      P.dec_wrap,
      P.keep_lab, P.keep_hint,
      h("div", { class: "row", style: "margin-top:10px" }, P.go, P.stop),
      P.why,
      h("div", { class: "row" }, P.bar, P.line),
      P.err, P.result);
    // the acceptable-use notice: shown once per device before the first picture, never a window that traps the keyboard
    P.notice_h = h("h4", { id: "img-notice-h" }, "");
    P.notice_t = h("p", { id: "img-notice-t" }, "");
    P.notice_ok = h("button", { type: "button", class: "btn", id: "img-notice-ok" }, "");
    P.notice_ok.onclick = () => ackNotice();
    P.notice = h("div", { class: "card warn", id: "img-notice", role: "region", "aria-labelledby": "img-notice-h", hidden: "" }, P.notice_h, P.notice_t, h("div", { class: "row" }, P.notice_ok));
    // the list of pictures
    P.gal_h = h("h4", { id: "img-gal-h" }, "");
    P.gal_intro = h("p", { class: "hint" }, "");
    P.gal_keep = h("input", { id: "img-gal-keep", type: "checkbox" });
    P.gal_keep.onchange = () => setGallery({ keep_images: !!P.gal_keep.checked });
    P.gal_keep_t = h("span", {}, "");
    P.gal_keep_lab = h("label", { class: "check img-check", for: "img-gal-keep" }, P.gal_keep, P.gal_keep_t);
    P.gal_cap = h("input", { id: "img-gal-cap", type: "number", min: "1", max: "100000", inputmode: "numeric", style: "width:7rem" });
    P.gal_cap.onchange = () => { const n = Math.round(Number(P.gal_cap.value)); if (!Number.isFinite(n) || n < 1 || n > ((GAL && GAL.cap_mb_max) || 100000)) { showError(T("img_gal_cap_err", { max: (GAL && GAL.cap_mb_max) || 100000 })); if (GAL) P.gal_cap.value = String(GAL.cap_mb); return; } setGallery({ cap_mb: n }); };
    P.gal_cap_lab = h("label", { for: "img-gal-cap" }, "");
    P.gal_cap_hint = h("div", { class: "hint", id: "img-gal-cap-hint" }, "");
    P.gal_cap.setAttribute("aria-describedby", "img-gal-cap-hint");
    P.gal_used = h("p", { class: "hint", id: "img-gal-used" }, "");
    P.gal_trim = h("p", { class: "hint", id: "img-gal-trim", hidden: "" }, "");
    P.gal_empty = h("p", { class: "hint", id: "img-gal-empty" }, "");
    P.gal_list = h("ul", { id: "img-gal-list", class: "mlx-list", "aria-labelledby": "img-gal-h" });
    P.gal_all = h("button", { type: "button", class: "btn sec sm", id: "img-gal-all" }, "");
    P.gal_all.onclick = () => deleteAll();
    P.galcard = h("div", { class: "card", id: "img-gallery", role: "group", "aria-labelledby": "img-gal-h" },
      P.gal_h, P.gal_intro, P.gal_keep_lab, h("div", { class: "row" }, h("div", { class: "img-field" }, P.gal_cap_lab, P.gal_cap)), P.gal_cap_hint, P.gal_used, P.gal_trim, P.gal_empty, P.gal_list, h("div", { class: "row" }, P.gal_all));
    // the models (download, delete) stay in Models; drawing and the pictures have their own screen, "Create image" (#img-screen)
    const screen = document.getElementById("img-screen");
    root.replaceChildren(P.title, P.intro, P.slow, P.banner, P.msg, P.models_h, P.none, P.list, P.why_busy, ...(screen ? [] : [P.notice, P.card, P.galcard]));
    if (screen) screen.replaceChildren(P.nomodel, P.notice, P.card, P.galcard);
    paintTexts();
  }

  function paintTexts() {
    setText(P.title, T("img_title"));
    setText(P.intro, T("img_intro"));
    setText(P.model_link, T("img_go_models"));
    setText(P.nomodel_h, T("img_nomodel_h")); setText(P.nomodel_t, T("img_nomodel_t")); setText(P.nomodel_btn, T("img_go_models"));
    setText(P.slow, T("img_intro_slow"));
    setText(P.models_h, T("img_models_h"));
    setText(P.none, T("img_catalog_empty"));
    setText(P.why_busy, T("img_delete_busy"));
    setText(P.gen_h, T("img_gen_h"));
    for (const [el, k] of TEXTS) setText(el, T(k));
    setText(P.steps_hint, T("img_steps_hint"));
    setText(P.dec_fast, T("img_decoder_fast"));
    setText(P.dec_full, T("img_decoder_full"));
    setText(P.dec_hint, T("img_decoder_hint"));
    setText(P.keep_t, T("img_keep_prompt"));
    setText(P.keep_hint, T("img_keep_prompt_hint"));
    setText(P.go, T("img_generate"));
    setText(P.stop, ST && ST.state === "stopping" ? T("img_stopping") : T("img_stop"));
    setText(P.save, T("img_save"));
    setText(P.useseed, T("img_use_seed"));
    setText(P.notice_h, T("img_notice_title"));
    setText(P.notice_t, T("img_notice_text"));
    setText(P.notice_ok, T("img_notice_ok"));
    setText(P.gal_h, T("img_gal_h"));
    setText(P.gal_intro, T("img_gal_intro"));
    setText(P.gal_keep_t, T("img_gal_keep"));
    setText(P.gal_cap_lab, T("img_gal_cap"));
    setText(P.gal_cap_hint, T("img_gal_cap_hint"));
    setText(P.gal_empty, T("img_gal_empty"));
    setText(P.gal_all, T("img_gal_delete_all"));
    P.prompt.setAttribute("placeholder", T("img_prompt_ph"));
    P.bar.setAttribute("aria-label", T("img_progress_aria"));
    P.pic.setAttribute("alt", LAST_PROMPT || T("img_alt_generic"));
    setText(P.seedused, LAST_SEED != null ? T("img_seed_used", { seed: LAST_SEED }) : "");
  }

  // ---------- the model cards (rebuilt only when what they show changes; the progress of a download is updated in place)
  function card(e) {
    const job = downloads()["imagegen:" + e.id];
    const running = job ? job.state === "running" : !!e.installing;
    const lic = e.license_url ? h("a", { href: safeHref(e.license_url), target: "_blank", rel: "noopener noreferrer" }, e.license) : e.license;
    const chipf = typeof chip === "function" ? chip : (k, v) => h("span", { class: "chip" }, k ? k + ": " : "", v);
    const speed = hasKey("img_speed_" + e.id) ? t("img_speed_" + e.id) : e.speed_note;
    const licNote = hasKey("img_license_" + e.id) ? t("img_license_" + e.id) : e.license_note;
    const fit = typeof fitBlock === "function" && e.fit ? fitBlock(e.fit, "img:" + e.id) : null;
    const acts = [];
    const prog = h("span", { class: "mlx-prog img-prog", "data-id": e.id, "data-job": "imagegen:" + e.id });
    if (running) acts.push(prog);
    else {
      if (e.installed) {
        const use = h("button", { type: "button", class: "btn sm", id: "img-use-" + e.id, "aria-label": T("img_use_for", { name: e.name }) }, T("img_use"));
        use.onclick = () => useModel(e);
        acts.push(use);
        const del = h("button", { type: "button", class: "btn sec sm", id: "img-del-" + e.id, "aria-label": T("mlx_remove_for", { name: e.name }) }, T("mlx_remove"));
        if (e.generating || (isActive(ST) && ST.model === e.id)) {
          del.setAttribute("aria-disabled", "true"); del.setAttribute("data-tip", T("img_delete_busy")); del.setAttribute("aria-describedby", "img-del-why");
        }
        del.onclick = () => { if (del.getAttribute("aria-disabled") === "true") { announce(T("img_delete_busy")); return; } remove(e); };
        acts.push(del);
      } else {
        acts.push(h("button", { type: "button", class: "btn sm", id: "img-dl-" + e.id, "aria-label": T("mlx_dl_for", { name: e.name }), onclick: () => download(e) }, T("cat_dl")));
      }
      acts.push(prog);
    }
    return h("li", { class: "card", id: "img-m-" + e.id },
      h("div", { class: "cat-title" }, h("strong", {}, e.name), e.experimental ? h("span", { class: "chip warn img-exp", id: "img-exp-" + e.id, title: T("img_experimental_note") }, T("img_experimental")) : null, e.installed ? h("span", { class: "badge", style: "background:var(--muted)" }, T("mlx_have")) : null),
      h("div", { class: "row", style: "margin-top:6px" }, chipf(T("img_family"), e.family), chipf(T("cat_license"), lic)),
      fit,
      e.experimental ? h("div", { class: "hint", id: "img-exp-note-" + e.id, style: "margin-top:8px" }, T("img_experimental_note")) : null,
      h("div", { class: "hint", style: "margin-top:8px" }, T("img_size", { dl: gb(e.size), ram: mbText(e.ram_mb) })),
      h("div", { class: "hint" }, T("img_license_line")),
      licNote ? h("div", { class: "hint" }, licNote) : null,
      typeof licenceBox === "function" ? licenceBox(e.license, e.id, e.license_url) : null,
      h("div", { class: "hint" }, T("img_speed_label", { note: speed })),
      h("div", { class: "row" }, ...acts));
  }
  function renderModels(force) {
    if (!CAT) return;
    const dls = downloads();
    const sig = JSON.stringify([typeof LANG !== "undefined" ? LANG : "", CAT.entries.map((e) => [e.id, e.installed, e.installing, e.generating || (isActive(ST) && ST.model === e.id), e.fit && e.fit.verdict]), CAT.entries.map((e) => (dls["imagegen:" + e.id] || {}).state || "")]);
    if (!force && sig === SIG) return;
    SIG = sig;
    P.list.replaceChildren(...CAT.entries.map(card));
    P.none.hidden = CAT.entries.length > 0;
    paintSelect();
    progressTick();
  }
  // progress and failures of the downloads, in place (rebuilding the card every second would drop the keyboard focus)
  // the progress boxes of the cards (works on a real DOM and on the small DOM of the tests)
  function progBoxes() {
    const out = [];
    const walk = (n) => { for (const c of Array.from(n.children || [])) { if ((c.className || "").split(" ").includes("img-prog")) out.push(c); else walk(c); } };
    walk(P.list);
    return out;
  }
  function progressTick() {
    const dls = downloads();
    for (const el of progBoxes()) {
      const id = el.getAttribute("data-id");
      const jobId = "imagegen:" + id, p = dls[jobId];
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
  // "Use this model": the Create image screen opens with this model chosen in the list
  function useModel(e) {
    if (P.model) { P.model.value = e.id; onModel(true); paintForm(); }
    if (typeof tab === "function") tab("img");
    if (P.prompt && P.prompt.focus) P.prompt.focus();
    announce(T("img_use_done", { name: e.name }));
  }
  function goModels() {
    if (typeof tab === "function") tab("models");
    const b = document.getElementById("mt-img"); if (b && b.click) b.click();
  }
  function paintSelect() {
    const ins = installed(), none = !ins.length;
    const key = none ? "none:" + T("img_no_model_opt") : ins.map((e) => e.id).join("|");
    P.model.disabled = none; P.model_link.hidden = !none;
    P.nomodel.hidden = !(CAT && none); // not before the catalog is known: no flash of the card while it loads
    if (P.model_key !== key) {
      P.model_key = key;
      const cur = P.model.value;
      P.model.replaceChildren(...(none ? [h("option", { value: "" }, T("img_no_model_opt"))] : ins.map((e) => h("option", { value: e.id }, e.experimental ? T("img_experimental_opt", { name: e.name }) : e.name))));
      P.model.value = ins.some((e) => e.id === cur) ? cur : ins[0] ? ins[0].id : "";
      onModel(false);
    }
  }
  // the sizes and the default steps of the chosen model
  function onModel(userChange) {
    const e = selected();
    if (!e) { P.size.replaceChildren(); P.dec_wrap.hidden = true; return; }
    P.dec_wrap.hidden = !e.fast_decoder;
    const cur = P.size.value;
    P.size.replaceChildren(...e.sizes.map((n) => h("option", { value: String(n) }, T("img_size_opt", { n }))));
    P.size.value = userChange === false && e.sizes.map(String).includes(cur) ? cur : String(e.default_size);
    if (userChange || !STEPS_DIRTY || !P.steps.value) { P.steps.value = String(e.steps); STEPS_DIRTY = false; }
    P.steps.setAttribute("max", String(stepsMax(e)));
  }

  // ---------- the Draw / Stop buttons and the progress line
  function paintForm() {
    const why = whyNot();
    if (why) P.go.setAttribute("aria-disabled", "true"); else P.go.removeAttribute("aria-disabled");
    setText(P.why, why ? T(why) : "");
    P.why.hidden = !why;
    const active = isActive(ST);
    P.stop.hidden = !active;
    setText(P.stop, ST && ST.state === "stopping" ? T("img_stopping") : T("img_stop"));
    if (ST && ST.state === "stopping") P.stop.setAttribute("aria-disabled", "true"); else P.stop.removeAttribute("aria-disabled");
    P.banner.hidden = !CAT || CAT.ready;
    setText(P.banner, CAT && !CAT.ready ? T("img_not_ready") : "");
  }
  function stageText(s) {
    if (!s) return "";
    if (s.stage === "unet") return T("img_stage_unet", { step: Math.min((s.step || 0) + 1, s.steps || 1), steps: s.steps || 1 });
    if (s.stage === "vae") return T("img_stage_vae");
    return T("img_stage_text");
  }
  function fraction(s) {
    if (!s) return 0;
    if (s.stage === "text") return 3;
    if (s.stage === "unet") return Math.round(5 + 85 * Math.min(1, (s.step || 0) / Math.max(1, s.steps || 1)));
    return 94;
  }
  function paintJob() {
    if (!ST) return;
    if (isActive(ST)) {
      P.bar.hidden = false; P.bar.value = ST.state === "stopping" ? P.bar.value : fraction(ST);
      setText(P.line, ST.state === "stopping" ? T("img_stopping") : stageText(ST));
      // announce when the STAGE changes, never on every step
      const key = (ST.job || 0) + ":" + (ST.state === "stopping" ? "stopping" : ST.stage);
      if (key !== STAGE_KEY) {
        STAGE_KEY = key;
        announce(ST.state === "stopping" ? T("img_stopping") : ST.stage === "unet" ? T("img_announce_unet", { steps: ST.steps }) : stageText(ST));
      }
    } else {
      P.bar.hidden = true;
    }
  }

  // ---------- actions
  function showError(msg) { P.err.textContent = msg || ""; P.err.hidden = !msg; if (msg) announce(msg); }
  function readSeed() {
    const v = P.seed.value.trim();
    if (!v) return { ok: true, seed: null };
    const max = (CAT && CAT.seed_max) || 9007199254740991;
    if (!/^\d{1,16}$/.test(v) || Number(v) > max) return { ok: false };
    return { ok: true, seed: Number(v) };
  }
  async function start() {
    if (P.go.getAttribute("aria-disabled") === "true") { const w = whyNot(); if (w) announce(T(w)); return; }
    const e = selected(); if (!e) return;
    if (!GAL) await loadGallery();
    if (GAL && !GAL.notice_ack) { showNotice(); return; }
    const seed = readSeed();
    if (!seed.ok) { showError(T("img_err_seed")); return; }
    const steps = Math.round(Number(P.steps.value));
    if (!Number.isFinite(steps) || steps < 1 || steps > stepsMax(e)) { showError(T("img_err_steps", { max: stepsMax(e) })); return; }
    showError("");
    const body = { model: e.id, prompt: P.prompt.value.trim(), size: P.size.value + "x" + P.size.value, steps, keep_prompt: !!P.keep.checked };
    if (seed.seed != null) body.seed = seed.seed;
    if (e.fast_decoder && P.decoder.value === "full") body.decoder = "full";
    BUSY_REQ = true; paintForm();
    try {
      ST = await (await post("/imagegen/generate", body)).json();
      LAST_PROMPT = body.prompt; LAST_SEED = ST.seed != null ? ST.seed : null; WATCH = ST.job || 0; FINAL_KEY = 0; STAGE_KEY = "";
      dropPicture();
    } catch (x) { BUSY_REQ = false; if (!isSession(x)) showError(errText(x)); paintForm(); return; }
    BUSY_REQ = false;
    paintJob(); paintForm(); paintTexts();
  }
  async function stop() {
    if (!isActive(ST) || ST.state === "stopping") return;
    try { await post("/imagegen/stop"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    ST = Object.assign({}, ST, { state: "stopping" });
    paintJob(); paintForm();
    await refreshStatus();
  }
  function dropPicture() {
    if (PIC_URL) { try { URL.revokeObjectURL(PIC_URL); } catch (e) { /* ignore */ } PIC_URL = ""; }
    P.result.hidden = true; P.pic.removeAttribute("src");
  }
  async function showResult() {
    try {
      const blob = await (await api("/imagegen/result")).blob();
      dropPicture();
      PIC_URL = URL.createObjectURL(blob);
      P.pic.setAttribute("src", PIC_URL);
      P.pic.setAttribute("alt", LAST_PROMPT || T("img_alt_generic"));
      setText(P.seedused, LAST_SEED != null ? T("img_seed_used", { seed: LAST_SEED }) : "");
      P.result.hidden = false;
    } catch (x) { if (!isSession(x)) showError(errText(x)); }
  }
  function save() {
    if (!PIC_URL) return;
    const a = h("a", { href: PIC_URL, download: "buriti-image-" + (LAST_SEED != null ? LAST_SEED : "x") + ".png", style: "display:none" });
    document.body.append(a); a.click(); a.remove();
    announce(T("img_saved"));
  }
  async function download(e) {
    try { await post("/imagegen/download", { id: e.id }); msg(T("mlx_started", { name: e.name })); if (typeof pollDownloads === "function") pollDownloads(); await loadCatalog(); }
    catch (x) { if (!isSession(x)) msg(errText(x), true); }
  }
  async function remove(e) {
    if (!window.confirm(T("mlx_remove_confirm", { name: e.name }))) return;
    try { await post("/imagegen/delete", { id: e.id }); await loadCatalog(); msg(T("mlx_removed", { name: e.name })); if (typeof refreshFree === "function") refreshFree(); }
    catch (x) { if (!isSession(x)) msg(errText(x), true); await loadCatalog(); }
  }
  function msg(text, err) { P.msg.textContent = text || ""; P.msg.hidden = !text; P.msg.style.color = err ? "var(--err)" : ""; if (text) announce(text); }

  // ---------- the acceptable-use notice
  function showNotice() {
    P.notice.hidden = false;
    announce(T("img_notice_title") + ". " + T("img_notice_text"));
    P.notice_ok.focus();
  }
  async function ackNotice() {
    try { await post("/imagegen/notice"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    if (GAL) GAL.notice_ack = true;
    P.notice.hidden = true;
    announce(T("img_notice_done"));
    P.go.focus();
    start(); // the person clicked Create before: "Understood" goes on with it, no second click (owner, 2026-12-18)
  }

  // ---------- the list of pictures: recipes always, pictures only when the user asked for it
  async function loadGallery() {
    try { GAL = await (await api("/imagegen/gallery")).json(); } catch (x) { return; }
    renderGallery(false);
  }
  async function setGallery(body) {
    try { GAL = await (await post("/imagegen/gallery/settings", body)).json(); }
    catch (x) { if (!isSession(x)) showError(errText(x)); await loadGallery(); return; }
    if (body.keep_images != null) announce(T(body.keep_images ? "img_gal_keep_on" : "img_gal_keep_off"));
    else if (GAL.trimmed) announce(T("img_gal_cap_set", { mb: GAL.cap_mb }));
    renderGallery(true);
  }
  const fmtBytes = (b) => (b >= 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(0, Math.round(b / 1024)) + " KB");
  const dateText = (t0) => { try { return new Date(t0 * 1000).toLocaleString(); } catch (e) { return ""; } };
  function itemCard(it) {
    const meta = T("img_gal_meta", { model: it.model, size: it.size, steps: it.steps, seed: it.seed, date: dateText(it.created), version: it.engine });
    const bits = [];
    if (it.has_image) {
      const img = h("img", { alt: it.prompt, style: "max-width:160px;height:auto;border-radius:6px;border:1px solid var(--line)" });
      if (THUMBS.has(it.id)) img.setAttribute("src", THUMBS.get(it.id));
      else api("/imagegen/gallery/image?id=" + encodeURIComponent(it.id)).then((r) => r.blob()).then((b) => { const u = URL.createObjectURL(b); THUMBS.set(it.id, u); img.setAttribute("src", u); }).catch(() => {});
      bits.push(img);
    }
    const btn = (key, id, fn, cls) => h("button", { type: "button", class: "btn sm " + (cls || "sec"), id: id + it.id, "aria-label": T(key + "_for", { prompt: it.prompt.slice(0, 60) }), onclick: fn }, T(key));
    return h("li", { class: "card", id: "img-gal-" + it.id },
      ...bits,
      h("div", {}, h("strong", {}, it.prompt)),
      h("div", { class: "hint" }, meta),
      h("div", { class: "row" },
        btn("img_gal_again", "img-gal-use-", () => useRecipe(it, true), ""),
        btn("img_gal_another", "img-gal-another-", () => useRecipe(it, false)),
        btn("img_gal_delete", "img-gal-del-", () => deleteItem(it))));
  }
  function renderGallery(force) {
    if (!GAL || !P.gal_list) return;
    const sig = JSON.stringify([typeof LANG !== "undefined" ? LANG : "", GAL]);
    if (!force && sig === GAL_SIG) return;
    GAL_SIG = sig;
    P.gal_keep.checked = !!GAL.keep_images;
    if (document.activeElement !== P.gal_cap) P.gal_cap.value = String(GAL.cap_mb);
    P.gal_cap.setAttribute("max", String(GAL.cap_mb_max || 100000));
    setText(P.gal_used, T("img_gal_used", { used: fmtBytes(GAL.used_bytes), cap: GAL.cap_mb }));
    P.gal_trim.hidden = !GAL.trimmed;
    setText(P.gal_trim, GAL.trimmed ? T("img_gal_trimmed", { n: GAL.trimmed }) : "");
    const items = GAL.items.slice(0, 30);
    P.gal_empty.hidden = items.length > 0;
    P.gal_all.hidden = items.length === 0;
    const keep = new Set(GAL.items.map((i) => i.id));
    for (const [id, u] of THUMBS) if (!keep.has(id) || !(GAL.items.find((i) => i.id === id) || {}).has_image) { try { URL.revokeObjectURL(u); } catch (e) { /* ignore */ } THUMBS.delete(id); }
    P.gal_list.replaceChildren(...items.map(itemCard));
  }
  // put a recipe back in the form (the same seed draws the same picture again; another seed draws a new one)
  function useRecipe(it, sameSeed) {
    const has = (sel, v) => Array.from(sel.children).some((o) => o.getAttribute("value") === String(v));
    if (has(P.model, it.model)) { P.model.value = it.model; onModel(true); }
    if (has(P.size, it.size)) P.size.value = String(it.size);
    P.steps.value = String(it.steps); STEPS_DIRTY = true;
    P.prompt.value = it.prompt;
    P.seed.value = sameSeed ? String(it.seed) : "";
    paintForm();
    P.prompt.focus();
    announce(T(sameSeed ? "img_gal_loaded_same" : "img_gal_loaded_other"));
  }
  async function deleteItem(it) {
    try { await post("/imagegen/gallery/delete", { id: it.id }); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    announce(T("img_gal_deleted"));
    await loadGallery();
    renderGallery(true);
  }
  async function deleteAll() {
    if (!window.confirm(T("img_gal_delete_all_confirm"))) return;
    try { await post("/imagegen/gallery/delete-all"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    announce(T("img_gal_deleted_all"));
    await loadGallery();
    renderGallery(true);
  }

  // ---------- polling
  async function loadCatalog() {
    try { CAT = await (await api("/imagegen/catalog")).json(); CAT_ERR = ""; }
    catch (x) { if (isSession(x)) return; CAT_ERR = errText(x); if (!CAT) CAT = { ready: false, entries: [], steps_max: 50 }; msg(T("img_load_error", { reason: CAT_ERR }), true); }
    renderModels(false); paintForm();
  }
  async function refreshStatus() {
    try { ST = await (await api("/imagegen/status")).json(); } catch (x) { return false; }
    paintJob();
    if (ST && !isActive(ST) && WATCH && ST.job === WATCH && FINAL_KEY !== ST.job) {
      FINAL_KEY = ST.job; BUSY_REQ = false;
      if (ST.state === "done") { LAST_SEED = ST.seed; loadGallery(); await showResult(); announce(T("img_done", { seed: ST.seed })); setText(P.line, T("img_done", { seed: ST.seed })); }
      else if (ST.state === "stopped") { announce(T("img_stopped")); setText(P.line, T("img_stopped")); }
      else if (ST.state === "failed") { const m = errText({ message: ST.error }); showError(m); setText(P.line, ""); }
    }
    paintForm();
    return true;
  }
  // the work runs while Models (image tab) or the Create image screen is on show
  function visible() {
    const sec = document.getElementById("s-img");
    return (!!root && !!root.parentNode && !root.hidden) || (!!sec && !!sec.classList && sec.classList.contains("on"));
  }
  async function tick() {
    timer = 0;
    try {
      if (visible()) {
        ticks++;
        const dls = downloads(); let finished = false;
        for (const [id, p] of Object.entries(dls)) { if (id.startsWith("imagegen:") && DL_SEEN[id] === "running" && p.state !== "running") finished = true; DL_SEEN[id] = p.state; }
        if (isActive(ST) || BUSY_REQ) await refreshStatus();
        if (finished || !CAT || ticks % CATALOG_EVERY === 0) { await loadCatalog(); if (!isActive(ST)) { await refreshStatus(); await loadGallery(); } }
        progressTick();
      }
    } catch (e) { /* the next tick tries again */ }
    timer = setTimeout(tick, isActive(ST) ? TICK_MS : TICK_MS * 2);
  }
  let timer = 0;

  // ---------- start
  async function init() {
    root = document.getElementById("mp-img");
    if (!root) return;
    build();
    paintForm();
    await loadCatalog();
    await loadGallery();
    // a job that runs (the page was reloaded, or another tab started it): follow it
    if (await refreshStatus() && isActive(ST)) { WATCH = ST.job || 0; LAST_SEED = ST.seed; }
    timer = setTimeout(tick, TICK_MS);
  }
  // a language change: the texts come from t(), so they are painted again (the form keeps what the user typed)
  window.imgRelang = function () {
    if (!root || !P.list) return;
    paintTexts(); renderModels(true); renderGallery(true); paintForm(); paintJob();
    if (CAT && selected()) { const s = P.size.value; onModel(false); P.size.value = s; }
  };
  window.imgInit = init;
  init().catch(() => {});
})();
