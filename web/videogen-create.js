// Create video (round a23, 0.8.7): the screen #s-vid, a mirror of Create image (web/imagegen.js). Prompt, size, length in SECONDS (the API wants
// frames = 4k+1 at the model's fps: see framesForSeconds), steps, guidance, seed, keep recipe, the acceptable-use notice that continues the click
// after "I understand", the time and memory verdict in words BEFORE starting (and a confirmation step for a run of more than about 10 minutes),
// progress with stage / step / elapsed / ETA, Cancel, the result (<video controls> for mp4, <img> for webp or apng, Save, use the settings again)
// and the list of recipes. Models (download, delete) live in Models, Video generation tab (another agent); this file only exposes
// window.openCreateVideo(modelId) for it. Everything runs in the server (/api/videogen/*, own engine, one job at a time).
// All DOM is built with h() (no innerHTML). Image-to-video: an optional PNG or JPEG (at most 5 MB) goes as a data URL in `image`;
// the server cuts it to the video size and never stores it (a recipe only says `from_picture`).
// Accessibility: real buttons; a control that cannot be used now is aria-disabled (still focusable) and says why through aria-describedby;
// state goes through announce() ONLY when the stage or the verdict class changes, never on every tick.
// a76: the verdicts come from GET /api/videogen/estimate in the names the server really sends ({ time, fit, size_warning }; estOf turns them
// into what this screen paints): before, the screen asked the catalog route for an `estimate` field the server never sent, so with the real
// server the time stayed at "Estimating..." and a long run was never confirmed. The time is a RANGE (two measured runs of the model scaled
// to this computer), shown as "A to B". Sizes below the smallest one that gives a picture (`sizes_small` of the catalog) are offered, marked
// in the list, and a warning card says before the start that they give repeated tiles; nothing is refused (owner, 2027-01-01).
(function () {
  "use strict";
  const TICK_MS = 1000;       // one timer: follows a running job, refreshes the catalog slowly, does nothing while the screen is hidden
  const CATALOG_EVERY = 4;
  const ACTIVE = ["running", "stopping"];
  const LONG_RUN_S = 600;     // a run longer than this asks for a confirmation first
  const ESTIMATE_DELAY_MS = 350;
  const PIC_MAX_BYTES = 5 * 1024 * 1024; // the server's limit for a picture file

  // ---------- pure rules (also exported on window.vidPure for the tests)
  // seconds -> frames: the model wants 4k+1 frames at its fps; at least 5, at most frames_max (rounded down to 4k+1)
  function framesForSeconds(sec, fps, max) {
    const f = Number(fps) > 0 ? Number(fps) : 16;
    const n = Math.round(Number(sec) * f);
    let k = Math.round((n - 1) / 4);
    if (!(k >= 1)) k = 1;
    let frames = 4 * k + 1;
    if (max > 0 && frames > max) frames = Math.max(5, Math.floor((max - 1) / 4) * 4 + 1);
    return frames;
  }
  function secondsForFrames(frames, fps) { const f = Number(fps) > 0 ? Number(fps) : 16; return Math.round((Number(frames) / f) * 10) / 10; }
  // a duration in words: never "1 hours" (the unit changes at 2)
  function durParts(s) {
    s = Math.max(0, Math.round(Number(s) || 0));
    if (s < 120) return ["vid_dur_sec", s];
    if (s < 7200) return ["vid_dur_min", Math.round(s / 60)];
    if (s < 172800) return ["vid_dur_hour", Math.round(s / 3600)];
    return ["vid_dur_day", Math.round(s / 86400)];
  }
  // the answer of GET /api/videogen/estimate as this screen paints it. The time class of the server (minutes, hours, days, hopeless) becomes
  // ok / slow / hopeless; `seconds` is the slow end of the range (the cautious one: it decides the confirmation), `fast_seconds` the other end
  function estOf(a) {
    if (!a || typeof a !== "object" || !a.time || typeof a.time !== "object") return null;
    const fit = a.fit && typeof a.fit === "object" ? a.fit : {};
    const secs = Number(a.time.total_s), fast = Number(a.time.fast_total_s), cls = String(a.time.class || "");
    const tv = !(secs > 0) ? "unknown" : cls === "minutes" ? "ok" : cls === "hours" ? "slow" : cls === "days" || cls === "hopeless" ? "hopeless" : "unknown";
    return {
      seconds: secs > 0 ? secs : 0, fast_seconds: fast > 0 && fast < secs ? fast : null, time_verdict: tv,
      mem_verdict: ["fits", "tight", "no_fit"].includes(fit.verdict) ? fit.verdict : "",
      mem_mb: fit.needed_mb != null ? Number(fit.needed_mb) : null, free_mb: fit.available_mb != null ? Number(fit.available_mb) : null,
      small: !!a.size_warning,
    };
  }
  // the sizes of a model for the list: the ones that give a picture first, then the small ones (below `min_size`: repeated tiles), marked
  function sizeList(e) {
    if (!e) return [];
    const marks = {};
    for (const m of Array.isArray(e.size_marks) ? e.size_marks : []) if (m && m.size != null) marks[String(m.size)] = !!m.below_min;
    const normal = (e.sizes || []).map(String), small = (e.sizes_small || []).map(String).filter((s) => !normal.includes(s));
    return normal.map((s) => ({ size: s, small: marks[s] === true })).concat(small.map((s) => ({ size: s, small: marks[s] !== false })));
  }
  // the size of a kept recipe: the server stores width and height (an older page expected a "WxH" text it never got)
  const itemSize = (it) => (it && it.size ? String(it.size) : it && it.width > 0 && it.height > 0 ? it.width + "x" + it.height : "");
  const isSmallSize = (e, size) => sizeList(e).some((x) => x.size === String(size) && x.small);
  const needsConfirm = (est) => !!est && (est.time_verdict === "hopeless" || Number(est.seconds) > LONG_RUN_S);
  // the file the result is: the format named by the server (header or job), else mp4
  function formatOf(contentType, fallback) {
    const c = String(contentType || "").toLowerCase();
    if (c.indexOf("video/mp4") >= 0) return "mp4";
    if (c.indexOf("image/webp") >= 0) return "webp";
    if (c.indexOf("image/apng") >= 0 || c.indexOf("image/png") >= 0) return "apng";
    return ["mp4", "webp", "apng"].includes(fallback) ? fallback : "mp4";
  }
  const MIME = { mp4: "video/mp4", webp: "image/webp", apng: "image/apng" };
  const isVideoFormat = (f) => f === "mp4";
  function stageKind(s) {
    const x = String((s && s.stage) || "");
    if (["denoise", "dit", "unet", "steps"].includes(x)) return "denoise";
    if (["decode", "vae"].includes(x)) return "decode";
    if (["encode", "text"].includes(x) || !x) return "text";
    return "denoise";
  }
  // the negative prompt: the field starts with the default of the model (Wan has a long official one); "reset" puts it back
  const defaultNegative = (e) => String((e && e.default_negative) || "");
  const negBody = (value) => String(value == null ? "" : value).trim();
  window.vidPure = { framesForSeconds, secondsForFrames, durParts, needsConfirm, formatOf, defaultNegative, negBody, estOf, sizeList, isSmallSize, itemSize };

  let CAT = null, CAT_ERR = "";
  let ST = null;                 // last job status of the server
  let WATCH = 0;                 // id of the job whose result this page shows
  let ticks = 0, BUSY_REQ = false, STAGE_KEY = "", FINAL_KEY = 0, STEPS_DIRTY = false;
  let RES_URL = "", RES_FORMAT = "", LAST = null;   // blob URL of the result, its format, the recipe of the last run
  let GAL = null, GAL_SIG = "";
  let PIC = null, PIC_SEQ = 0;    // the starting picture { name, url } (a data URL); a newer choice drops an older read
  let NEG_DIRTY = false;         // the user changed the negative prompt of this model: a model change keeps it
  let EST = null, EST_KEY = "", EST_SEQ = 0, EST_TIMER = 0, VERDICT_KEY = "", CONFIRM_OK = false;
  let root = null, P = {}, timer = 0, SIG = "", PENDING = "";

  // ---------- small helpers
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const setText = (el, s) => { if (el && el.textContent !== s) el.textContent = s; };
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("vidc_err_generic");
  const isSession = (e) => !!e && e.name === "SessionError";
  const isActive = (s) => !!s && ACTIVE.includes(s.state);
  const entries = () => (CAT && CAT.entries) || [];
  const installed = () => entries().filter((e) => e.installed);
  const entryOf = (id) => entries().find((e) => e.id === id) || null;
  const selected = () => entryOf(P.model && P.model.value) || installed()[0] || null;
  const stepsMax = (e) => (e && e.max_steps) || (CAT && CAT.steps_max) || 50;
  const fpsOf = (e) => (e && e.fps) || 16;
  const durText = (s) => { const [k, n] = durParts(s); return T(k, { n }); };
  // the time of an estimate: one duration, or "A to B" when the two ends of the range read differently
  const estTimeText = (est) => { const b = durText(est.seconds), a = est.fast_seconds ? durText(est.fast_seconds) : b; return a === b ? b : T("vid_dur_range", { a, b }); };
  const mbText = (m) => (m >= 1000 ? (m / 1024).toFixed(1) + " GB" : Math.round(m) + " MB");
  const sizeLabel = (s) => String(s).replace("x", " x ");

  // ---------- why the Create button is off (empty = it can start)
  function whyNot() {
    if (!CAT) return "vid_why_loading";
    if (!CAT.ready) return "vid_why_not_ready";
    if (!installed().length) return "vid_why_no_model";
    if (isActive(ST) || BUSY_REQ) return "vid_why_busy";
    if (!P.prompt.value.trim()) return "vid_why_prompt";
    const m = verdictMem();
    if (m === "no_fit") return "vid_why_ram";
    return "";
  }
  // the memory verdict of the current settings: the estimate when the server sent one, else the card's fit
  function verdictMem() {
    const e = selected();
    if (EST && EST.mem_verdict) return EST.mem_verdict;
    return e && e.fit && e.fit.verdict ? e.fit.verdict : "";
  }

  // ---------- the static structure
  const TEXTS = [];
  function field(id, labelKey, control) {
    const lab = h("label", { for: id }, "");
    TEXTS.push([lab, labelKey]);
    return h("div", { class: "img-field" }, lab, control);
  }
  function build() {
    P.title = h("h3", { id: "vid-h", class: "sr" }, "");
    P.intro = h("p", { class: "hint", id: "vid-intro" }, "");
    P.banner = h("div", { class: "card warn", id: "vid-banner", hidden: "", role: "status" }, "");
    P.msg = h("p", { class: "hint", id: "vid-msg", hidden: "" }, "");
    P.nomodel_h = h("strong", { id: "vid-nomodel-h" }, "");
    P.nomodel_t = h("p", { style: "margin:6px 0 0" }, "");
    P.nomodel_btn = h("button", { type: "button", class: "btn", id: "vid-nomodel-btn" }, "");
    P.nomodel_btn.onclick = () => goModels();
    P.nomodel = h("div", { class: "card warn", id: "vid-nomodel", role: "group", "aria-labelledby": "vid-nomodel-h", hidden: "" }, P.nomodel_h, P.nomodel_t, h("div", { class: "row" }, P.nomodel_btn));

    P.model = h("select", { id: "vid-model", onchange: () => { onModel(true); paintForm(); wantEstimate(); } });
    P.model_link = h("button", { type: "button", class: "linkbtn", id: "vid-go-models", hidden: "" }, "");
    P.model_link.onclick = () => goModels();
    P.exp = h("div", { class: "card warn", id: "vid-exp", hidden: "", role: "group" }, "");
    P.prompt = h("textarea", { id: "vid-prompt", rows: "3", maxlength: "4000", autocomplete: "off", spellcheck: "true", oninput: () => { paintForm(); } });
    P.neg = h("textarea", { id: "vid-neg", rows: "3", maxlength: "4000", autocomplete: "off", spellcheck: "false", oninput: () => { NEG_DIRTY = true; paintNeg(); } });
    P.neg_hint = h("div", { class: "hint", id: "vid-neg-hint" }, "");
    P.neg.setAttribute("aria-describedby", "vid-neg-hint");
    P.neg_reset = h("button", { type: "button", class: "btn sec sm", id: "vid-neg-reset" }, "");
    P.neg_reset.onclick = () => { P.neg.value = defaultNegative(selected()); NEG_DIRTY = false; paintNeg(); announce(T("vid_neg_reset_done")); P.neg.focus(); };
    P.size = h("select", { id: "vid-size", "aria-describedby": "vid-small", onchange: () => { paintSmall(true); wantEstimate(); } });
    // the warning of a size that gives no picture: shown BEFORE the start, as soon as such a size is chosen
    P.small = h("div", { class: "card warn", id: "vid-small", role: "group", hidden: "" }, "");
    P.seconds = h("input", { id: "vid-seconds", type: "number", min: "0.5", step: "0.5", inputmode: "decimal", oninput: () => { paintFrames(); wantEstimate(); } });
    P.frames_hint = h("div", { class: "hint", id: "vid-frames-hint" }, "");
    P.seconds.setAttribute("aria-describedby", "vid-frames-hint");
    P.steps = h("input", { id: "vid-steps", type: "number", min: "1", max: "50", inputmode: "numeric", oninput: () => { STEPS_DIRTY = true; wantEstimate(); } });
    P.guidance = h("input", { id: "vid-guidance", type: "number", min: "0", max: "20", step: "0.1", inputmode: "decimal", oninput: () => wantEstimate() });
    P.seed = h("input", { id: "vid-seed", type: "text", inputmode: "numeric", autocomplete: "off", spellcheck: "false" });
    P.keep = h("input", { id: "vid-keep", type: "checkbox" });
    P.keep_t = h("span", { id: "vid-keep-t" }, "");
    P.keep_lab = h("label", { class: "check img-check", for: "vid-keep" }, P.keep, P.keep_t);
    P.keep_hint = h("div", { class: "hint", id: "vid-keep-hint" }, "");
    P.keep.setAttribute("aria-describedby", "vid-keep-hint");
    // image to video: an optional first frame; the file input stays hidden behind a real button
    P.i2v = h("button", { type: "button", class: "btn sec sm", id: "vid-i2v", "aria-describedby": "vid-i2v-hint" }, "");
    P.file = h("input", { id: "vid-i2v-file", type: "file", accept: "image/png,image/jpeg", hidden: "", tabindex: "-1", "aria-hidden": "true" });
    P.i2v.onclick = () => P.file.click();
    P.file.onchange = () => { const f = P.file.files && P.file.files[0]; if (f) pickPicture(f); P.file.value = ""; };
    P.i2v_hint = h("div", { class: "hint", id: "vid-i2v-hint" }, "");
    P.pic_img = h("img", { id: "vid-i2v-img", alt: "", style: "max-width:160px;max-height:100px;border-radius:8px;border:1px solid var(--line)" });
    P.pic_name = h("span", { id: "vid-i2v-name", class: "hint" }, "");
    P.pic_remove = h("button", { type: "button", class: "btn sec sm", id: "vid-i2v-remove" }, "");
    P.pic_remove.onclick = () => { dropPicture(); P.i2v.focus(); announce(T("vid_i2v_removed")); };
    P.pic = h("div", { class: "row", id: "vid-i2v-pic", hidden: "" }, P.pic_img, P.pic_name, P.pic_remove);

    // the verdicts, in words, before starting
    P.v_time = h("p", { id: "vid-verdict-time", class: "hint" }, "");
    P.v_mem = h("p", { id: "vid-verdict-mem", class: "hint" }, "");
    P.verdict = h("div", { class: "card", id: "vid-verdict", role: "group", "aria-labelledby": "vid-verdict-h" }, h("strong", { id: "vid-verdict-h" }, ""), P.v_time, P.v_mem);
    P.verdict_h = P.verdict.children[0];

    P.go = h("button", { type: "button", class: "btn", id: "vid-go", "aria-describedby": "vid-why" }, "");
    P.go.onclick = () => start();
    P.stop = h("button", { type: "button", class: "btn sec", id: "vid-stop", hidden: "" }, "");
    P.stop.onclick = () => stop();
    P.why = h("p", { class: "hint", id: "vid-why" }, "");
    // the confirmation step of a long run (a card, never a window that traps the keyboard)
    P.conf_h = h("strong", { id: "vid-confirm-h" }, "");
    P.conf_t = h("p", { id: "vid-confirm-t", style: "margin:6px 0 0" }, "");
    P.conf_go = h("button", { type: "button", class: "btn", id: "vid-confirm-go" }, "");
    P.conf_go.onclick = () => { CONFIRM_OK = true; P.confirm.hidden = true; start(); };
    P.conf_no = h("button", { type: "button", class: "btn sec", id: "vid-confirm-no" }, "");
    P.conf_no.onclick = () => { P.confirm.hidden = true; P.go.focus(); announce(T("vid_confirm_cancelled")); };
    P.confirm = h("div", { class: "card warn", id: "vid-confirm", role: "group", "aria-labelledby": "vid-confirm-h", hidden: "" }, P.conf_h, P.conf_t, h("div", { class: "row" }, P.conf_go, P.conf_no));
    P.bar = h("progress", { id: "vid-bar", max: "100", value: "0", hidden: "" });
    P.line = h("span", { id: "vid-line" }, "");
    P.err = h("p", { id: "vid-err", class: "hint", hidden: "", style: "color:var(--err)" }, "");
    // the result: a video player for mp4, an animated picture for webp / apng
    P.video = h("video", { id: "vid-video", controls: "", playsinline: "", preload: "metadata", hidden: "", style: "max-width:100%;height:auto;border-radius:8px;border:1px solid var(--line)" });
    P.anim = h("img", { id: "vid-anim", alt: "", hidden: "", style: "max-width:100%;height:auto;border-radius:8px;border:1px solid var(--line)" });
    P.meta = h("p", { class: "hint", id: "vid-meta" }, "");
    P.save = h("button", { type: "button", class: "btn sec", id: "vid-save" }, "");
    P.save.onclick = () => save();
    P.again = h("button", { type: "button", class: "btn sec sm", id: "vid-again" }, "");
    P.again.onclick = () => { if (LAST) useRecipe(LAST, true); };
    P.result = h("div", { id: "vid-result", hidden: "" }, P.video, P.anim, P.meta, h("div", { class: "row" }, P.save, P.again));
    P.gen_h = h("h4", { id: "vid-gen-h" }, "");
    P.steps_hint = h("div", { class: "hint", id: "vid-steps-hint" }, "");
    P.steps.setAttribute("aria-describedby", "vid-steps-hint");
    P.card = h("div", { class: "card", id: "vid-gen", role: "group", "aria-labelledby": "vid-gen-h" },
      P.gen_h,
      field("vid-model", "img_model", h("div", { class: "img-modelrow" }, P.model, P.model_link)),
      P.exp,
      field("vid-prompt", "vid_prompt", P.prompt),
      field("vid-neg", "vid_neg_label", P.neg), P.neg_hint, h("div", { class: "row" }, P.neg_reset),
      h("div", { class: "row" }, field("vid-size", "vid_size_label", P.size), field("vid-seconds", "vid_seconds", P.seconds), field("vid-steps", "img_steps", P.steps)),
      P.small,
      P.frames_hint, P.steps_hint,
      h("div", { class: "row" }, field("vid-guidance", "vid_guidance", P.guidance), field("vid-seed", "img_seed", P.seed)),
      P.keep_lab, P.keep_hint,
      h("div", { class: "row" }, P.i2v), P.file, P.i2v_hint, P.pic,
      P.verdict,
      P.confirm,
      h("div", { class: "row", style: "margin-top:10px" }, P.go, P.stop),
      P.why,
      h("div", { class: "row" }, P.bar, P.line),
      P.err, P.result);
    // the acceptable-use notice: once per device before the first video
    P.notice_h = h("h4", { id: "vid-notice-h" }, "");
    P.notice_t = h("p", { id: "vid-notice-t" }, "");
    P.notice_ok = h("button", { type: "button", class: "btn", id: "vid-notice-ok" }, "");
    P.notice_ok.onclick = () => ackNotice();
    P.notice = h("div", { class: "card warn", id: "vid-notice", role: "region", "aria-labelledby": "vid-notice-h", hidden: "" }, P.notice_h, P.notice_t, h("div", { class: "row" }, P.notice_ok));
    // the list of recipes
    P.gal_h = h("h4", { id: "vid-gal-h" }, "");
    P.gal_intro = h("p", { class: "hint" }, "");
    P.gal_keep = h("input", { id: "vid-gal-keep", type: "checkbox" });
    P.gal_keep.onchange = () => setGallery({ keep_videos: !!P.gal_keep.checked });
    P.gal_keep_t = h("span", {}, "");
    P.gal_keep_lab = h("label", { class: "check img-check", for: "vid-gal-keep" }, P.gal_keep, P.gal_keep_t);
    P.gal_used = h("p", { class: "hint", id: "vid-gal-used" }, "");
    P.gal_empty = h("p", { class: "hint", id: "vid-gal-empty" }, "");
    P.gal_list = h("ul", { id: "vid-gal-list", class: "mlx-list", "aria-labelledby": "vid-gal-h" });
    P.gal_all = h("button", { type: "button", class: "btn sec sm", id: "vid-gal-all" }, "");
    P.gal_all.onclick = () => deleteAll();
    P.galcard = h("div", { class: "card", id: "vid-gallery", role: "group", "aria-labelledby": "vid-gal-h" },
      P.gal_h, P.gal_intro, P.gal_keep_lab, P.gal_used, P.gal_empty, P.gal_list, h("div", { class: "row" }, P.gal_all));
    root.replaceChildren(P.title, P.intro, P.banner, P.msg, P.nomodel, P.notice, P.card, P.galcard);
    paintTexts();
  }

  function paintTexts() {
    setText(P.title, T("vidc_title"));
    setText(P.intro, T("vidc_intro"));
    setText(P.nomodel_h, T("vid_nomodel_h")); setText(P.nomodel_t, T("vid_nomodel_t")); setText(P.nomodel_btn, T("img_go_models"));
    setText(P.model_link, T("img_go_models"));
    setText(P.gen_h, T("vid_gen_h"));
    for (const [el, k] of TEXTS) setText(el, T(k));
    setText(P.steps_hint, T("img_steps_hint"));
    setText(P.neg_hint, T("vid_neg_hint")); setText(P.neg_reset, T("vid_neg_reset"));
    setText(P.keep_t, T("vid_keep_prompt"));
    setText(P.keep_hint, T("vid_keep_prompt_hint"));
    setText(P.i2v, T("vid_i2v")); setText(P.i2v_hint, T("vid_i2v_hint")); setText(P.pic_remove, T("vid_i2v_remove")); paintPicture();
    setText(P.verdict_h, T("vid_verdict_h"));
    paintSizes(); paintSmall(false);
    setText(P.go, T("vid_generate"));
    setText(P.stop, ST && ST.state === "stopping" ? T("img_stopping") : T("cancel"));
    setText(P.conf_go, T("vid_confirm_go")); setText(P.conf_no, T("cancel"));
    setText(P.save, T("vid_save")); setText(P.again, T("vid_again"));
    setText(P.notice_h, T("vid_notice_title")); setText(P.notice_t, T("vid_notice_text")); setText(P.notice_ok, T("img_notice_ok"));
    setText(P.gal_h, T("vid_gal_h")); setText(P.gal_intro, T("vid_gal_intro")); setText(P.gal_keep_t, T("vid_gal_keep"));
    setText(P.gal_empty, T("vid_gal_empty")); setText(P.gal_all, T("img_gal_delete_all"));
    P.prompt.setAttribute("placeholder", T("vid_prompt_ph"));
    P.bar.setAttribute("aria-label", T("vid_progress_aria"));
    P.video.setAttribute("aria-label", LAST && LAST.prompt ? LAST.prompt : T("vid_alt_generic"));
    P.anim.setAttribute("alt", LAST && LAST.prompt ? LAST.prompt : T("vid_alt_generic"));
    paintMeta();
  }

  // ---------- the starting picture
  function paintPicture() {
    P.pic.hidden = !PIC;
    if (!PIC) { P.pic_img.removeAttribute("src"); setText(P.pic_name, ""); return; }
    P.pic_img.setAttribute("src", PIC.url); P.pic_img.setAttribute("alt", T("vid_i2v_alt"));
    setText(P.pic_name, T("vid_i2v_chosen", { name: PIC.name }));
  }
  function dropPicture() { PIC_SEQ++; PIC = null; paintPicture(); }
  function pickPicture(f) {
    showError("");
    const type = String(f.type || "").toLowerCase();
    if (type !== "image/png" && type !== "image/jpeg") { showError(T("vid_i2v_bad")); return; }
    if (f.size > PIC_MAX_BYTES) { showError(T("vid_i2v_big")); return; }
    const seq = ++PIC_SEQ, rd = new FileReader();
    rd.onload = () => { if (seq !== PIC_SEQ) return; PIC = { name: String(f.name || ""), url: String(rd.result) }; msg(""); paintPicture(); announce(T("vid_i2v_added")); };
    rd.onerror = () => { if (seq === PIC_SEQ) showError(T("vid_i2v_bad")); };
    rd.readAsDataURL(f);
  }

  // ---------- model, sizes, length
  function paintSelect() {
    const ins = installed(), none = !ins.length;
    const key = none ? "none:" + T("vid_no_model_opt") : ins.map((e) => e.id).join("|");
    P.model.disabled = none; P.model_link.hidden = !none;
    P.nomodel.hidden = !(CAT && none);
    if (P.model_key !== key) {
      P.model_key = key;
      const cur = P.model.value;
      P.model.replaceChildren(...(none ? [h("option", { value: "" }, T("vid_no_model_opt"))] : ins.map((e) => h("option", { value: e.id }, e.experimental ? T("vid_experimental_opt", { name: e.name }) : e.name))));
      P.model.value = ins.some((e) => e.id === cur) ? cur : ins[0] ? ins[0].id : "";
      if (PENDING && ins.some((e) => e.id === PENDING)) { P.model.value = PENDING; PENDING = ""; onModel(true); } else onModel(false);
    }
  }
  function onModel(userChange) {
    const e = selected();
    if (!e) { P.size.replaceChildren(); P.exp.hidden = true; return; }
    const list = sizeList(e), sizes = list.map((x) => x.size);
    const cur = P.size.value;
    P.size.replaceChildren(...list.map((x) => h("option", { value: x.size }, sizeOptText(x))));
    const def = sizes.includes(String(e.default_size)) ? String(e.default_size) : sizes[0] || "";
    P.size.value = userChange === false && sizes.includes(cur) ? cur : def;
    paintSmall(false);
    if (userChange || !P.seconds.value) P.seconds.value = String(secondsForFrames(e.frames_default || 33, fpsOf(e)));
    if (userChange || !STEPS_DIRTY || !P.steps.value) { P.steps.value = String(e.steps || 20); STEPS_DIRTY = false; }
    if (userChange || !P.guidance.value) P.guidance.value = String(e.guidance != null ? e.guidance : 5);
    P.steps.setAttribute("max", String(stepsMax(e)));
    if (userChange || !NEG_DIRTY) { P.neg.value = defaultNegative(e); NEG_DIRTY = false; }
    paintNeg();
    P.exp.hidden = !e.experimental;
    setText(P.exp, e.experimental ? T("vidc_experimental_note") : "");
    paintFrames();
  }
  // a small size says in the list itself that it gives no picture
  const sizeOptText = (x) => (x.small ? T("vid_size_small_opt", { size: sizeLabel(x.size) }) : sizeLabel(x.size));
  // the words of the options in the language of the page (the list itself is rebuilt only when the model changes)
  function paintSizes() {
    const list = sizeList(selected());
    for (const o of Array.from(P.size.children || [])) { const x = list.find((y) => y.size === o.value); if (x) setText(o, sizeOptText(x)); }
  }
  // the warning card of a small size; announced once, when the person chooses such a size (not when the page repaints)
  function paintSmall(byUser) {
    const e = selected(), small = !!e && isSmallSize(e, P.size.value);
    const text = small ? T("vid_small_warn", { size: sizeLabel(P.size.value), min: sizeLabel(e.min_size || e.default_size || "") }) : "";
    const was = !P.small.hidden;
    setText(P.small, text);
    P.small.hidden = !small;
    if (small && byUser && !was) announce(text);
  }
  // "reset" is only useful when the text differs from the default
  function paintNeg() {
    const same = negBody(P.neg.value) === negBody(defaultNegative(selected()));
    if (same) P.neg_reset.setAttribute("aria-disabled", "true"); else P.neg_reset.removeAttribute("aria-disabled");
  }
  function readFrames() {
    const e = selected(); if (!e) return null;
    const sec = Number(String(P.seconds.value).replace(",", "."));
    if (!Number.isFinite(sec) || sec <= 0) return null;
    return framesForSeconds(sec, fpsOf(e), e.frames_max);
  }
  function paintFrames() {
    const e = selected(), f = readFrames();
    if (!e || f == null) { setText(P.frames_hint, e ? T("vid_err_seconds", { max: secondsForFrames(e.frames_max || 81, fpsOf(e)) }) : ""); return; }
    setText(P.frames_hint, T("vid_frames_hint", { frames: f, fps: fpsOf(e), seconds: secondsForFrames(f, fpsOf(e)), note: e.seconds_note ? " " + ((typeof I18N !== "undefined" && I18N.en && I18N.en["vid_seconds_" + e.id] != null) ? T("vid_seconds_" + e.id) : e.seconds_note) : "" }));
  }

  // ---------- the verdicts (asked from the server for the current settings; an old answer is dropped)
  // guidance above 1 means two passes of the model per step: it is part of the question
  function readGuidance() { const g = Number(String(P.guidance.value).replace(",", ".")); return P.guidance.value !== "" && Number.isFinite(g) && g >= 0 && g <= 20 ? g : null; }
  function estKey() { const e = selected(), f = readFrames(), g = readGuidance(); return e && f != null ? [e.id, P.size.value, f, Math.round(Number(P.steps.value) || 0), g == null ? "" : g > 1 ? "guided" : "plain"].join("|") : ""; }
  function wantEstimate() {
    if (EST_TIMER) { clearTimeout(EST_TIMER); EST_TIMER = 0; }
    EST_TIMER = setTimeout(() => { EST_TIMER = 0; loadEstimate(); }, ESTIMATE_DELAY_MS);
    paintVerdict(); // the old words stay until the new ones come: marked as updating
  }
  async function loadEstimate() {
    const key = estKey(); if (!key) { EST = null; EST_KEY = ""; paintVerdict(); return; }
    const e = selected(), f = readFrames(), seq = ++EST_SEQ;
    try {
      const g = readGuidance();
      const c = await (await api("/videogen/estimate?model=" + encodeURIComponent(e.id) + "&size=" + encodeURIComponent(P.size.value) + "&frames=" + f + "&steps=" + Math.round(Number(P.steps.value) || 0) + (g == null ? "" : "&guidance=" + g))).json();
      if (seq !== EST_SEQ) return; // a newer question was asked meanwhile
      EST = estOf(c); EST_KEY = key;
    } catch (x) { if (seq === EST_SEQ) { EST = null; EST_KEY = ""; } }
    paintVerdict(); paintForm();
  }
  function paintVerdict() {
    const e = selected();
    P.verdict.hidden = !e;
    if (!e) return;
    const fresh = EST && EST_KEY === estKey() ? EST : null;
    let time = "", tk = "none", mem = "", mk = "none";
    if (!fresh) { time = T("vid_time_wait"); mem = ""; }
    else {
      const tv = fresh.time_verdict || "unknown", d = estTimeText(fresh);
      tk = tv;
      time = T(tv === "ok" ? "vidc_time_ok" : tv === "slow" ? "vidc_time_slow" : tv === "hopeless" ? "vidc_time_hopeless" : "vid_time_unknown", { time: d });
      mk = fresh.mem_verdict || "";
      const need = fresh.mem_mb != null ? mbText(fresh.mem_mb) : "", free = fresh.free_mb != null ? mbText(fresh.free_mb) : "";
      mem = mk === "fits" ? T("vid_mem_fits", { need, free }) : mk === "tight" ? T("vid_mem_tight", { need, free }) : mk === "no_fit" ? T("vid_mem_no_fit", { need, free }) : "";
    }
    setText(P.v_time, time); setText(P.v_mem, mem);
    P.v_mem.hidden = !mem;
    const key = tk + ":" + mk;
    if (key !== VERDICT_KEY) { VERDICT_KEY = key; if (fresh) announce(time + (mem ? " " + mem : "")); }
  }

  // ---------- the Create / Cancel buttons and the progress line
  function paintForm() {
    const why = whyNot();
    if (why) P.go.setAttribute("aria-disabled", "true"); else P.go.removeAttribute("aria-disabled");
    setText(P.why, why ? T(why) : "");
    P.why.hidden = !why;
    const active = isActive(ST);
    P.stop.hidden = !active;
    setText(P.stop, ST && ST.state === "stopping" ? T("img_stopping") : T("cancel"));
    if (ST && ST.state === "stopping") P.stop.setAttribute("aria-disabled", "true"); else P.stop.removeAttribute("aria-disabled");
    P.banner.hidden = !CAT || CAT.ready;
    setText(P.banner, CAT && !CAT.ready ? T("vid_not_ready") : "");
  }
  function stageText(s) {
    if (!s) return "";
    const k = stageKind(s);
    if (k === "denoise") return T("vid_stage_denoise", { step: Math.min((s.step || 0) + 1, s.steps || 1), steps: s.steps || 1 });
    if (k === "decode") return T("vid_stage_decode");
    return T("vid_stage_text");
  }
  function fraction(s) {
    if (!s) return 0;
    const k = stageKind(s);
    if (k === "text") return 3;
    if (k === "denoise") return Math.round(5 + 85 * Math.min(1, (s.step || 0) / Math.max(1, s.steps || 1)));
    return 94;
  }
  function lineText(s) {
    const stage = stageText(s), el = durText((s.elapsed_ms || 0) / 1000);
    if (s.eta_ms > 0) return T("vid_line_eta", { stage, elapsed: el, eta: durText(s.eta_ms / 1000) });
    return T("vid_line", { stage, elapsed: el });
  }
  function paintJob() {
    if (!ST) return;
    if (isActive(ST)) {
      P.bar.hidden = false; P.bar.value = ST.state === "stopping" ? P.bar.value : fraction(ST);
      setText(P.line, ST.state === "stopping" ? T("img_stopping") : lineText(ST));
      const key = (ST.job || 0) + ":" + (ST.state === "stopping" ? "stopping" : stageKind(ST));
      if (key !== STAGE_KEY) {
        STAGE_KEY = key;
        announce(ST.state === "stopping" ? T("img_stopping") : stageKind(ST) === "denoise" ? T("vid_announce_denoise", { steps: ST.steps }) : stageText(ST));
      }
    } else P.bar.hidden = true;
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
    const frames = readFrames();
    if (frames == null) { showError(T("vid_err_seconds", { max: secondsForFrames(e.frames_max || 81, fpsOf(e)) })); return; }
    const guidance = Number(String(P.guidance.value).replace(",", "."));
    if (!Number.isFinite(guidance) || guidance < 0 || guidance > 20) { showError(T("vid_err_guidance")); return; }
    showError("");
    // a long or hopeless run asks first (the answer is for this one run only)
    const fresh = EST && EST_KEY === estKey() ? EST : null;
    if (needsConfirm(fresh) && !CONFIRM_OK) {
      setText(P.conf_h, T(fresh.time_verdict === "hopeless" ? "vid_confirm_h_hopeless" : "vid_confirm_h"));
      setText(P.conf_t, T(fresh.time_verdict === "hopeless" ? "vid_confirm_t_hopeless" : "vid_confirm_t", { time: estTimeText(fresh) }));
      P.confirm.hidden = false;
      announce(P.conf_h.textContent + ". " + P.conf_t.textContent);
      P.conf_go.focus();
      return;
    }
    CONFIRM_OK = false; P.confirm.hidden = true;
    const body = { model: e.id, prompt: P.prompt.value.trim(), size: P.size.value, frames, steps, guidance, keep_prompt: !!P.keep.checked, negative_prompt: negBody(P.neg.value) };
    if (seed.seed != null) body.seed = seed.seed;
    if (PIC) body.image = PIC.url;
    BUSY_REQ = true; paintForm();
    try {
      ST = await (await post("/videogen/generate", body)).json();
      LAST = { model: e.id, prompt: body.prompt, size: body.size, frames, fps: fpsOf(e), steps, guidance, seed: ST.seed != null ? ST.seed : null, from_picture: !!body.image };
      WATCH = ST.job || 0; FINAL_KEY = 0; STAGE_KEY = "";
      dropResult();
    } catch (x) { BUSY_REQ = false; if (!isSession(x)) showError(errText(x)); paintForm(); return; }
    BUSY_REQ = false;
    paintJob(); paintForm(); paintTexts();
  }
  async function stop() {
    if (!isActive(ST) || ST.state === "stopping") return;
    try { await post("/videogen/cancel"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    ST = Object.assign({}, ST, { state: "stopping" });
    paintJob(); paintForm();
    await refreshStatus();
  }
  function dropResult() {
    if (RES_URL) { try { URL.revokeObjectURL(RES_URL); } catch (e) { /* ignore */ } RES_URL = ""; }
    P.result.hidden = true; P.video.hidden = true; P.anim.hidden = true;
    P.video.removeAttribute("src"); P.anim.removeAttribute("src");
  }
  async function showResult(url, format) {
    try {
      const r = await api(url);
      const ct = r.headers && r.headers.get ? r.headers.get("content-type") : "";
      const fmt = formatOf(ct, format);
      let blob = await r.blob();
      if (typeof Blob === "function" && blob && !blob.type) blob = new Blob([blob], { type: MIME[fmt] }); // a player needs the type
      dropResult();
      RES_URL = URL.createObjectURL(blob); RES_FORMAT = fmt;
      const el = isVideoFormat(fmt) ? P.video : P.anim;
      el.setAttribute("src", RES_URL); el.hidden = false;
      P.result.hidden = false;
      paintTexts();
    } catch (x) { if (!isSession(x)) showError(errText(x)); }
  }
  function paintMeta() {
    if (!LAST || P.result.hidden) { setText(P.meta, ""); return; }
    setText(P.meta, T("vid_meta", { seed: LAST.seed != null ? LAST.seed : "?", frames: LAST.frames, fps: LAST.fps, format: RES_FORMAT }));
  }
  function save() {
    if (!RES_URL) return;
    const a = h("a", { href: RES_URL, download: "buriti-video-" + (LAST && LAST.seed != null ? LAST.seed : "x") + "." + RES_FORMAT, style: "display:none" });
    document.body.append(a); a.click(); a.remove();
    announce(T("vid_saved"));
  }
  function msg(text, err) { P.msg.textContent = text || ""; P.msg.hidden = !text; P.msg.style.color = err ? "var(--err)" : ""; if (text) announce(text); }
  function goModels() {
    if (typeof tab === "function") tab("models");
    const b = document.getElementById("mt-vid"); if (b && b.click) b.click();
  }

  // ---------- the acceptable-use notice
  function showNotice() {
    P.notice.hidden = false;
    announce(T("vid_notice_title") + ". " + T("vid_notice_text"));
    P.notice_ok.focus();
  }
  async function ackNotice() {
    try { await post("/videogen/notice"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    if (GAL) GAL.notice_ack = true;
    P.notice.hidden = true;
    announce(T("vid_notice_done"));
    P.go.focus();
    start(); // the person clicked Create before: "I understand" goes on with it, no second click (owner, 2026-12-18)
  }

  // ---------- the list of recipes
  async function loadGallery() {
    try { GAL = await (await api("/videogen/gallery")).json(); } catch (x) { return; }
    renderGallery(false);
  }
  async function setGallery(body) {
    try { GAL = await (await post("/videogen/gallery/settings", body)).json(); }
    catch (x) { if (!isSession(x)) showError(errText(x)); await loadGallery(); return; }
    if (body.keep_videos != null) announce(T(body.keep_videos ? "vid_gal_keep_on" : "vid_gal_keep_off"));
    renderGallery(true);
  }
  const fmtBytes = (b) => (b >= 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(0, Math.round(b / 1024)) + " KB");
  const dateText = (t0) => { try { return new Date(t0 * 1000).toLocaleString(); } catch (e) { return ""; } };
  function itemCard(it) {
    const meta = T("vid_gal_meta", { model: it.model, size: sizeLabel(itemSize(it)), frames: it.frames, steps: it.steps, seed: it.seed, date: dateText(it.created), version: it.engine }) + (it.from_picture ? " \u00b7 " + T("vid_gal_from_picture") : "");
    const btn = (key, id, fn, cls) => h("button", { type: "button", class: "btn sm " + (cls || "sec"), id: id + it.id, "aria-label": T(key + "_for", { prompt: String(it.prompt).slice(0, 60) }), onclick: fn }, T(key));
    return h("li", { class: "card", id: "vid-gal-" + it.id },
      h("div", {}, h("strong", {}, it.prompt)),
      h("div", { class: "hint" }, meta),
      h("div", { class: "row" },
        it.has_video ? btn("vid_gal_play", "vid-gal-play-", () => playItem(it)) : null,
        btn("img_gal_again", "vid-gal-use-", () => useRecipe(it, true), ""),
        btn("img_gal_another", "vid-gal-another-", () => useRecipe(it, false)),
        btn("img_gal_delete", "vid-gal-del-", () => deleteItem(it))));
  }
  function renderGallery(force) {
    if (!GAL || !P.gal_list) return;
    const sig = JSON.stringify([typeof LANG !== "undefined" ? LANG : "", GAL]);
    if (!force && sig === GAL_SIG) return;
    GAL_SIG = sig;
    P.gal_keep.checked = !!GAL.keep_videos;
    setText(P.gal_used, T("vid_gal_used", { used: fmtBytes(GAL.used_bytes || 0), cap: GAL.cap_mb || 0 }));
    const items = (GAL.items || []).slice(0, 30);
    P.gal_empty.hidden = items.length > 0;
    P.gal_all.hidden = items.length === 0;
    P.gal_list.replaceChildren(...items.map(itemCard));
  }
  async function playItem(it) {
    LAST = { model: it.model, prompt: it.prompt, size: itemSize(it), frames: it.frames, fps: it.fps || 16, steps: it.steps, guidance: it.guidance, seed: it.seed, from_picture: !!it.from_picture };
    // a kept clip is served by the result route under the id of its recipe (there is no other route for it)
    await showResult("/videogen/result?id=" + encodeURIComponent(it.id), formatOf(it.content_type, it.format));
    if (P.video.focus) P.save.focus();
  }
  // put a recipe back in the form (the same seed gives the same video again; another seed gives a new one)
  function useRecipe(it, sameSeed) {
    const has = (sel, v) => Array.from(sel.children).some((o) => o.getAttribute("value") === String(v));
    if (has(P.model, it.model)) { P.model.value = it.model; onModel(true); }
    if (has(P.size, itemSize(it))) P.size.value = itemSize(it);
    paintSmall(false);
    const e = selected(), fps = it.fps || fpsOf(e);
    P.seconds.value = String(secondsForFrames(it.frames, fps));
    P.steps.value = String(it.steps); STEPS_DIRTY = true;
    if (it.guidance != null) P.guidance.value = String(it.guidance);
    P.prompt.value = it.prompt;
    P.neg.value = it.negative || ""; NEG_DIRTY = true; paintNeg();
    P.seed.value = sameSeed && it.seed != null ? String(it.seed) : "";
    paintFrames(); paintForm(); wantEstimate();
    P.prompt.focus();
    announce(T(sameSeed ? "vid_gal_loaded_same" : "vid_gal_loaded_other"));
    // the picture is never stored: a recipe without one drops the chosen picture, one with it asks for the picture again
    if (!it.from_picture) { dropPicture(); msg(""); }
    else if (!PIC) msg(T("vid_i2v_again"));
  }
  async function deleteItem(it) {
    try { await post("/videogen/gallery/delete", { id: it.id }); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    announce(T("img_gal_deleted"));
    await loadGallery(); renderGallery(true);
  }
  async function deleteAll() {
    if (!window.confirm(T("img_gal_delete_all_confirm"))) return;
    try { await post("/videogen/gallery/delete-all"); } catch (x) { if (!isSession(x)) showError(errText(x)); return; }
    announce(T("img_gal_deleted_all"));
    await loadGallery(); renderGallery(true);
  }

  // ---------- polling
  async function loadCatalog() {
    try { CAT = await (await api("/videogen/catalog")).json(); CAT_ERR = ""; }
    catch (x) { if (isSession(x)) return; CAT_ERR = errText(x); if (!CAT) CAT = { ready: false, entries: [], steps_max: 50 }; msg(T("vidc_load_error", { reason: CAT_ERR }), true); }
    const sig = JSON.stringify(entries().map((e) => [e.id, e.installed, e.experimental]));
    const changed = sig !== SIG; SIG = sig;
    paintSelect(); paintForm();
    if (changed) wantEstimate();
  }
  async function refreshStatus() {
    try { ST = await (await api("/videogen/job")).json(); } catch (x) { return false; }
    paintJob();
    if (ST && !isActive(ST) && WATCH && ST.job === WATCH && FINAL_KEY !== ST.job) {
      FINAL_KEY = ST.job; BUSY_REQ = false;
      if (ST.state === "done") {
        if (LAST && ST.seed != null) LAST.seed = ST.seed;
        loadGallery();
        await showResult("/videogen/result?id=" + encodeURIComponent(ST.result_id || ST.job), ST.format);
        const m = T("vid_done", { seed: ST.seed != null ? ST.seed : "?" });
        announce(m); setText(P.line, m);
      } else if (ST.state === "stopped") { announce(T("vid_stopped")); setText(P.line, T("vid_stopped")); }
      else if (ST.state === "failed") { showError(errText({ message: ST.error })); setText(P.line, ""); }
    }
    paintForm();
    return true;
  }
  function visible() {
    const sec = document.getElementById("s-vid");
    if (sec && sec.classList) return sec.classList.contains("on");
    return !!root;
  }
  async function tick() {
    timer = 0;
    try {
      if (visible()) {
        ticks++;
        if (isActive(ST) || BUSY_REQ) await refreshStatus();
        if (!CAT || ticks % CATALOG_EVERY === 0) { await loadCatalog(); if (!isActive(ST)) { await refreshStatus(); await loadGallery(); } }
      }
    } catch (e) { /* the next tick tries again */ }
    timer = setTimeout(tick, isActive(ST) ? TICK_MS : TICK_MS * 2);
  }

  // ---------- start
  async function init() {
    root = document.getElementById("vid-screen");
    if (!root) return;
    build();
    paintForm();
    await loadCatalog();
    await loadGallery();
    if (await refreshStatus() && isActive(ST)) { WATCH = ST.job || 0; }
    timer = setTimeout(tick, TICK_MS);
  }
  window.vidRelang = function () {
    if (!root || !P.card) return;
    paintTexts(); renderGallery(true); paintForm(); paintJob(); paintFrames(); paintVerdict();
  };
  // Models, "Use this model": open the screen with this model chosen
  window.openCreateVideo = function (modelId) {
    if (P.model && modelId && Array.from(P.model.children).some((o) => o.getAttribute("value") === String(modelId))) { P.model.value = String(modelId); onModel(true); paintForm(); wantEstimate(); }
    else if (modelId) PENDING = String(modelId); // the catalog is not loaded yet: applied when it is
    if (typeof tab === "function") tab("vid");
    if (P.prompt && P.prompt.focus) P.prompt.focus();
    const e = entryOf(modelId);
    if (e) announce(T("vidc_use_done", { name: e.name }));
  };
  window.vidInit = init;
  init().catch(() => {});
})();
