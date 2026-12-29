// "Help us" (owner's request of 2026-12-10): a section of the Help screen that runs a battery of tests on THIS computer (the same checks
// as MACOS-TEST.md / LINUX-TEST.md, from the installed app) and produces a report the user can read, copy, save and send by hand.
// The job runs in the server (/api/helpme/*); this file is only the page: a confirmation window built from /api/helpme/plan, a
// panel with the progress and an always-visible Stop button, and the final report with Copy, Download and the issue link.
// All DOM is built with h() (no innerHTML). Nothing is sent by the program: the issue link is the existing "report a problem" link
// builder (POST /api/report/link), which only makes an address that the user clicks.
// The page only shows what the server says: the report text is shown, copied and saved EXACTLY as the server returned it (already
// redacted there); the page never builds or edits report content.
(function () {
  "use strict";
  const ACTIVE = ["downloading", "running", "stopping"];
  const TERMINAL = ["done", "stopped", "failed", "interrupted"]; // interrupted: the program ended before the battery (the report on disk is shown)
  const ISSUE_ROOM = 65536 - 1500;                               // characters a GitHub issue takes (the same rule as src/helpme/report.rs)
  const POLL_MS = 1500;
  const ISSUE_TITLE = "Test battery report (Help us)";
  const ISSUE_WHAT = "Report of the Help us test battery. The full text is on the clipboard (paste it here) or attach the .txt file.";

  let PLAN = null, PLAN_ERR = "";
  let SEL = { models: new Set(), download: new Set(), mlx: new Set(), mlx_download: new Set(), llama: false, gpu: false, clip: false, speed: true, tasks: false, checks: true, bigger: new Set(), add: new Set(), del: null, images: new Set(), videos: new Set() };
  let EVERY = false;        // the button "everything" was used in this window
  let ANS = {};             // the answers of "things only you can see": id -> {value, comment}, as the server has them
  let EYES_SIG = "";
  let ST = null;            // last status from the server
  let REPORT = null;        // report text fetched at the end (cached so that Copy needs no await: browsers want a user gesture)
  let LINK = null;          // {url, clipboard} of the issue link
  let POLL = 0, FAILS = 0, SIG = "", STOP_SENT = false, FINAL_FOR = "", OPENER = null;
  let root = null, dlg = null, panel = null, P = {}; // P: stable elements of the panel

  // ---------- small helpers
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const mb = (n) => (n >= 1024 ? (n / 1024).toFixed(1) + " GB" : Math.round(n) + " MB");
  const setText = (el, s) => { if (el && el.textContent !== s) el.textContent = s; };
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || t("hm_err_generic");
  const isSession = (e) => !!e && e.name === "SessionError";
  const modelId = (m) => String(m.id != null ? m.id : m.file);
  const isActive = (s) => !!s && ACTIVE.includes(s.state);
  const isTerminal = (s) => !!s && TERMINAL.includes(s.state);
  const minutes = () => {
    if (!PLAN) return 0;
    const e = PLAN.est_minutes || {};
    const n = modelCount();
    return (e.base || 0) + (e.per_model || 0) * n + (SEL.clip ? 2 : 0) + 30 * SEL.images.size + videoMinutes() + (SEL.llama ? e.llama || 0 : 0) + (SEL.gpu ? e.gpu || 0 : 0) + speedMinutes() + (tasksOn() ? PLAN.tasks.est_minutes || 0 : 0) + (checksOn() ? PLAN.checks.est_minutes || 0 : 0) + bigPicked().concat(addPicked()).reduce((s, x) => s + (x.est_minutes || 0), 0);
  };
  const downloadMB = () => {
    if (!PLAN) return 0;
    let n = 0;
    for (const m of (PLAN.models && PLAN.models.downloadable) || []) if (SEL.download.has(modelId(m))) n += m.size_mb || 0;
    for (const m of mlxPlan().downloadable || []) if (SEL.mlx_download.has(modelId(m))) n += m.size_mb || 0;
    if (SEL.llama && PLAN.llama && !PLAN.llama.installed) n += PLAN.llama.download_mb || 0;
    if (SEL.clip && PLAN.clip && !PLAN.clip.installed) n += PLAN.clip.size_mb || 0;
    return n + bigPicked().concat(addPicked()).reduce((s, x) => s + (x.size_mb || 0), 0);
  };
  // the bigger models: offered by the server when the free memory allows, never ticked by the page
  const bigPicked = () => ((PLAN && PLAN.bigger) || []).filter((x) => SEL.bigger.has(modelId(x)));
  // the small models of the kinds this computer lacks (only after "everything")
  const addList = () => (PLAN && PLAN.everything && PLAN.everything.add) || [];
  const addPicked = () => addList().filter((x) => SEL.add.has(modelId(x)));
  // the box "delete after the tests": on by itself with "everything" or a bigger model, until the person touches it
  const delOn = () => (SEL.del != null ? SEL.del : EVERY || SEL.bigger.size > 0);
  // the disk needed: with the delete box only the biggest of them is there at a time
  const needMB = () => { const b = bigPicked().map((x) => x.size_mb || 0); return downloadMB() - (delOn() && b.length ? b.reduce((s, x) => s + x, 0) - Math.max(...b) : 0); };
  const checksOn = () => !!(PLAN && PLAN.checks && SEL.checks);
  const freeMB = () => (PLAN && PLAN.machine && typeof PLAN.machine.free_disk_mb === "number" ? PLAN.machine.free_disk_mb : null);
  const noDisk = () => { const f = freeMB(); return f != null && needMB() > f; };
  // MLX folders (macOS only): the plan lists none where the gate says this system cannot run them
  const mlxPlan = () => (PLAN && PLAN.mlx && PLAN.mlx.supported ? PLAN.mlx : {});
  const mlxCount = () => SEL.mlx.size + SEL.mlx_download.size;
  const modelCount = () => SEL.models.size + SEL.download.size + mlxCount();
  // the photo search model and the image models are tested by steps of their own
  const extraCount = () => (SEL.clip ? 1 : 0) + SEL.images.size + SEL.videos.size + SEL.bigger.size + SEL.add.size;
  // the video step: the plan gives the lower-bound estimate of each installed video model that fits (one tiny clip)
  const videoMinutes = () => (PLAN && PLAN.videos ? PLAN.videos.filter((x) => SEL.videos.has(modelId(x))).reduce((n, x) => n + (x.est_minutes || 1), 0) : 0);
  // the step "fastest settings": on unless the user unticks it, and only when there is a small GGUF model for it (installed, or chosen above)
  const speedCan = () => !!(PLAN && PLAN.speed && (PLAN.speed.available || SEL.models.size + SEL.download.size > 0));
  const speedOn = () => speedCan() && SEL.speed;
  // the small tasks with files run on a GGUF model of this battery: off unless the person ticks them
  const tasksCan = () => !!(PLAN && PLAN.tasks && SEL.models.size + SEL.download.size > 0);
  const tasksOn = () => tasksCan() && SEL.tasks;
  // one run to learn the time, then the rounds (the plain configuration twice in each), never above the step's own limit
  const speedMinutes = () => {
    if (!speedOn()) return 0;
    const s = PLAN.speed, n = (s.configs || 1) + 1 + (SEL.gpu ? s.gpu_configs || 0 : 0) + (SEL.llama ? s.llama_configs || 0 : 0);
    return Math.max(1, Math.min(s.max_minutes || 25, Math.ceil((1 + (s.rounds || 2) * n) * (s.seconds_per_run || 30) / 60)));
  };
  // why Start is off (empty = it can start)
  function whyNot() {
    if (!PLAN) return "hm_why_plan";
    if (PLAN.running) return "hm_why_running";
    if (!modelCount() && !extraCount() && !speedOn()) return "hm_why_no_model";
    if (noDisk()) return "hm_why_disk";
    return "";
  }
  function copyText(text) {
    return new Promise((res) => {
      const fallback = () => {
        const ta = h("textarea", { style: "position:fixed;opacity:0;top:0", "aria-hidden": "true", tabindex: "-1" });
        ta.value = text; document.body.append(ta); ta.select();
        let ok = false; try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
        ta.remove(); res(ok);
      };
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(text).then(() => res(true), fallback);
        else fallback();
      } catch (e) { fallback(); }
    });
  }
  function saveText(text, name) {
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = h("a", { href: url, download: name, style: "display:none" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  }
  const reportName = () => "buriti-report-" + new Date().toISOString().slice(0, 10) + ".txt";

  // ---------- the section of the Help screen (static texts carry data-i18n, so a language change updates them by itself)
  function buildSection() {
    const run = h("button", { class: "btn", type: "button", id: "hm-run" }, h("span", { "data-i18n": "hm_run" }, t("hm_run")));
    run.onclick = () => openModal(run);
    P.runMsg = h("p", { class: "hint", id: "hm-run-msg", role: "alert", hidden: "" });
    const li = (k) => h("li", { "data-i18n": k }, t(k));
    panel = buildPanel();
    root.replaceChildren(
      h("h2", { id: "hm-h", "data-i18n": "hm_title" }, t("hm_title")),
      h("p", { "data-i18n": "hm_intro" }, t("hm_intro")),
      h("ul", { class: "steps" }, li("hm_w1"), li("hm_w2"), li("hm_w3"), li("hm_w4"), li("hm_w5")),
      h("p", { class: "hint", "data-i18n": "hm_privacy" }, t("hm_privacy")),
      h("p", {}, run), P.runMsg, panel);
    P.run = run;
  }

  // ---------- the confirmation window
  async function openModal(opener) {
    OPENER = opener || null;
    P.runMsg.hidden = true;
    if (isActive(ST)) { showPanel(true); return; }
    try { PLAN = await (await api("/helpme/plan" + (typeof LANG === "string" ? "?lang=" + encodeURIComponent(LANG) : ""))).json(); PLAN_ERR = ""; }
    catch (e) { if (isSession(e)) return; PLAN = null; PLAN_ERR = errText(e); P.runMsg.textContent = T("hm_plan_failed", { err: PLAN_ERR }); P.runMsg.hidden = false; announce(P.runMsg.textContent); return; }
    if (PLAN.running) { await refreshStatus(); showPanel(true); return; }
    // defaults: the (up to) 3 smallest installed models that are not too big; nothing is downloaded unless the user ticks it
    SEL = { models: new Set(), download: new Set(), mlx: new Set(), mlx_download: new Set(), llama: false, gpu: false, clip: false, speed: true, tasks: false, checks: true, bigger: new Set(), add: new Set(), del: null, images: new Set(), videos: new Set() };
    EVERY = false;
    for (const m of (mlxPlan().installed || []).filter((x) => x.fits !== "nofit").slice().sort((a, b) => (a.size_mb || 0) - (b.size_mb || 0)).slice(0, 2)) SEL.mlx.add(modelId(m));
    const inst =((PLAN.models && PLAN.models.installed) || []).filter((m) => m.fits !== "nofit").slice().sort((a, b) => (a.size_mb || 0) - (b.size_mb || 0));
    for (const m of inst.slice(0, 3)) SEL.models.add(modelId(m));
    if (!dlg) { dlg = h("dialog", { id: "hmdlg", "aria-labelledby": "hm-dlg-title" }); dlg.addEventListener("close", onDlgClose); document.body.append(dlg);
      // the window is repainted while a battery runs: put the upper Close button back each time
      if (window.addCloseX) new MutationObserver(() => window.addCloseX(dlg)).observe(dlg, { childList: true });
    }
    paintModal();
    dlg.showModal();
    const ti = $("hm-dlg-title"); if (ti) ti.focus();
  }
  function onDlgClose() {
    const o = OPENER; OPENER = null;
    if (o && typeof o.focus === "function") o.focus();
  }
  function check(id, label, on, onchange, opts) {
    opts = opts || {};
    const cb = h("input", { type: "checkbox", id });
    cb.checked = !!on;
    if (opts.disabled) cb.disabled = true;
    if (opts.describedby) cb.setAttribute("aria-describedby", opts.describedby);
    if (opts.ref) opts.ref(cb);
    cb.onchange = () => onchange(cb.checked);
    return h("div", { class: "hm-opt" }, cb, " ", h("label", { for: id }, label), opts.hint || null);
  }
  // "Everything": all that applies to this computer, except the bigger models (hours, and tens of GB: a choice of its own)
  function tickEverything() {
    const fits = (l) => (l || []).filter((x) => x.fits !== "nofit");
    const E = PLAN.everything || {};
    const small = (l) => l.slice().sort((a, b) => (a.size_mb || 0) - (b.size_mb || 0)).slice(0, 8).map(modelId);
    SEL.models = new Set(small(fits(PLAN.models && PLAN.models.installed)));
    SEL.download = new Set(E.download || []);
    SEL.add = new Set((E.add || []).map(modelId));
    SEL.mlx = new Set(small(fits(mlxPlan().installed)));
    SEL.mlx_download = new Set(E.mlx_download || []);
    SEL.images = new Set(fits(PLAN.images).map(modelId));
    SEL.videos = new Set((PLAN.videos || []).filter((x) => (x.est_minutes || 0) <= 60).map(modelId));
    SEL.clip = !!PLAN.clip && PLAN.clip.fits !== "nofit";
    SEL.gpu = !!PLAN.gpu_available; SEL.llama = true; SEL.speed = true; SEL.tasks = true; SEL.checks = true;
    EVERY = true;
    paintModal();
    const b = $("hm-every"); if (b) b.focus();
    announce(P.everySum.textContent);
  }
  // a limited licence shows its limits, as in the model lists
  function limits(x, cid, kind, hid) {
    const lic = kind === "image" ? (typeof licenceBox === "function" ? licenceBox(x.license, cid, null) : null) : kind && typeof licenceOfCatalog === "function" ? licenceOfCatalog(cid, kind === "mlx") : null;
    return lic || h("p", { class: "hint", id: hid }, t("hm_big_limited"));
  }
  const MISS = { whisper: "hm_miss_whisper", voice: "hm_miss_voice", image: "hm_miss_image", embedding: "hm_miss_embedding" };
  function paintModal() {
    if (!dlg || !PLAN) return;
    const m = PLAN.machine || {};
    const kids = [];
    kids.push(h("div", { class: "dlg-h" }, h("strong", { id: "hm-dlg-title", style: "flex:1", tabindex: "-1" }, t("hm_dlg_title"))));
    const body = h("div", { class: "hm-body" });
    // machine
    const gpus = (m.gpus || []).map((g) => g.name).filter(Boolean);
    body.append(h("p", { class: "hint", id: "hm-machine" }, T("hm_machine", {
      os: m.os || "?", arch: m.arch || "?", cores: m.cores != null ? m.cores : "?",
      ram: m.ram_mb != null ? mb(m.ram_mb) : "?", disk: m.free_disk_mb != null ? mb(m.free_disk_mb) : "?",
    }) + (gpus.length ? " " + T("hm_machine_gpu", { gpu: gpus.join(", ") }) : "")));

    P.everySum = null;
    if (PLAN.everything) {
      const b = h("button", { class: "btn sec", type: "button", id: "hm-every", "aria-describedby": "hm-every-h" }, t("hm_every"));
      b.onclick = tickEverything;
      P.everySum = h("p", { class: "hm-total", id: "hm-every-sum", hidden: "" });
      const miss = (PLAN.everything.missing || []).filter((k) => MISS[k]).map((k) => t(MISS[k]));
      body.append(h("div", { class: "hm-every" }, b, h("p", { class: "hint", id: "hm-every-h" }, t("hm_every_hint")), P.everySum,
        miss.length ? h("p", { class: "hint", id: "hm-every-miss" }, T("hm_every_miss", { list: miss.join(", ") })) : null));
    }

    // what "everything" added: each can be unticked
    if (EVERY && addList().length) {
      const fa = h("fieldset", { class: "hm-fs", id: "hm-fs-add" }, h("legend", {}, t("hm_add")), h("p", { class: "hint" }, t("hm_add_hint")));
      addList().forEach((x, i) => {
        const id = modelId(x), hid = "hm-afit-" + i;
        fa.append(check("hm-a-" + i, T("hm_dl_label", { name: x.name || id }), SEL.add.has(id), (on) => { if (on) SEL.add.add(id); else SEL.add.delete(id); refreshModal(); },
          { describedby: hid, hint: h("span", { class: "hint", id: hid }, " " + T("hm_add_info", { size: mb(x.size_mb || 0), licence: x.license || "?" })) }));
        if (x.limited) fa.append(limits(x, id.slice(id.indexOf(":") + 1), id.startsWith("image:") ? "image" : "", "hm-alim-" + i));
      });
      body.append(fa);
    }

    // models
    const inst = (PLAN.models && PLAN.models.installed) || [];
    const dl = (PLAN.models && PLAN.models.downloadable) || [];
    const fs1 = h("fieldset", { class: "hm-fs", id: "hm-fs-inst" }, h("legend", {}, t("hm_installed")));
    if (!inst.length) fs1.append(h("p", { class: "hint", id: "hm-no-inst" }, t("hm_no_installed")));
    inst.forEach((x, i) => {
      const id = modelId(x), fit = x.fits || "unknown";
      const tooBig = fit === "nofit";
      const hid = "hm-fit-" + i;
      const hint = h("span", { class: "hint hm-fit hm-fit-" + fit, id: hid }, " " + mb(x.size_mb || 0) + " · " + t("hm_fit_" + (["fits", "tight", "nofit"].includes(fit) ? fit : "unknown")) + (x.has_golden ? " · " + t("hm_has_golden") : ""));
      fs1.append(check("hm-m-" + i, x.name || id, SEL.models.has(id) && !tooBig, (on) => { if (on) SEL.models.add(id); else SEL.models.delete(id); refreshModal(); }, { disabled: tooBig, describedby: hid, hint }));
    });
    body.append(fs1);
    if (dl.length) {
      const fs2 = h("fieldset", { class: "hm-fs", id: "hm-fs-dl" }, h("legend", {}, t("hm_download")), h("p", { class: "hint" }, t("hm_download_hint")));
      dl.forEach((x, i) => {
        const id = modelId(x), hid = "hm-dfit-" + i;
        const hint = h("span", { class: "hint", id: hid }, " " + mb(x.size_mb || 0) + (x.has_golden ? " · " + t("hm_has_golden") : "") + (x.experimental ? " · " + t("cat_native_exp_chip") : ""));
        fs2.append(check("hm-d-" + i, T("hm_dl_label", { name: x.name || id }), SEL.download.has(id), (on) => { if (on) SEL.download.add(id); else SEL.download.delete(id); refreshModal(); }, { describedby: hid, hint }));
        const lic = typeof licenceOfCatalog === "function" ? licenceOfCatalog(x.id) : null;
        if (lic) fs2.append(lic);
      });
      body.append(fs2);
    }

    // MLX folders (only where the plan says this system can run them)
    const mx = mlxPlan(), mxi = mx.installed || [], mxd = mx.downloadable || [];
    if (mxi.length || mxd.length) {
      const fs3 = h("fieldset", { class: "hm-fs", id: "hm-fs-mlx" }, h("legend", {}, t("hm_mlx")), h("p", { class: "hint" }, t("hm_mlx_hint")));
      mxi.forEach((x, i) => {
        const id = modelId(x), fit = x.fits || "unknown", tooBig = fit === "nofit", hid = "hm-xfit-" + i;
        const hint = h("span", { class: "hint hm-fit hm-fit-" + fit, id: hid }, " " + mb(x.size_mb || 0) + " · " + t("hm_fit_" + (["fits", "tight", "nofit"].includes(fit) ? fit : "unknown")));
        fs3.append(check("hm-x-" + i, x.name || id, SEL.mlx.has(id) && !tooBig, (on) => { if (on) SEL.mlx.add(id); else SEL.mlx.delete(id); refreshModal(); }, { disabled: tooBig, describedby: hid, hint }));
      });
      mxd.forEach((x, i) => {
        const id = modelId(x), hid = "hm-xdfit-" + i;
        const hint = h("span", { class: "hint", id: hid }, " " + mb(x.size_mb || 0));
        fs3.append(check("hm-xd-" + i, T("hm_dl_label", { name: x.name || id }), SEL.mlx_download.has(id), (on) => { if (on) SEL.mlx_download.add(id); else SEL.mlx_download.delete(id); refreshModal(); }, { describedby: hid, hint }));
        const lic = typeof licenceOfCatalog === "function" ? licenceOfCatalog(x.id, true) : null;
        if (lic) fs3.append(lic);
      });
      body.append(fs3);
    }

    // the photo search model and the image models already downloaded (nothing is ticked by default)
    const C = PLAN.clip, imgs = PLAN.images || [], vids = PLAN.videos || [], vidsNo = PLAN.videos_nofit || [];
    if (C || imgs.length || vids.length || vidsNo.length) {
      const fs4 = h("fieldset", { class: "hm-fs", id: "hm-fs-extra" }, h("legend", {}, t("hm_extra")));
      if (C) {
        const tooBig = C.fits === "nofit";
        const hint = h("span", { class: "hint", id: "hm-clip-h" }, " " + (C.installed ? mb(C.size_mb || 0) : T("hm_clip_get", { size: mb(C.size_mb || 0) })) + (tooBig ? " \u00b7 " + t("hm_fit_nofit") : "") + " \u00b7 " + t("hm_clip_hint"));
        fs4.append(check("hm-clip", t("hm_clip"), SEL.clip && !tooBig, (on) => { SEL.clip = on; refreshModal(); }, { disabled: tooBig, describedby: "hm-clip-h", hint }));
      }
      if (imgs.length) fs4.append(h("p", { class: "hint" }, t("hm_img_hint")));
      imgs.forEach((x, i) => {
        const id = modelId(x), hid = "hm-ifit-" + i, tooBig = x.fits === "nofit";
        const hint = h("span", { class: "hint", id: hid }, " " + mb(x.size_mb || 0) + (tooBig ? " \u00b7 " + t("hm_fit_nofit") : ""));
        fs4.append(check("hm-i-" + i, T("hm_img_label", { name: x.name || id }), SEL.images.has(id) && !tooBig, (on) => { if (on) SEL.images.add(id); else SEL.images.delete(id); refreshModal(); }, { disabled: tooBig, describedby: hid, hint }));
      });
      if (vids.length || vidsNo.length) fs4.append(h("p", { class: "hint" }, t("hm_vid_hint")));
      vids.forEach((x, i) => {
        const id = modelId(x), hid = "hm-vfit-" + i;
        const hint = h("span", { class: "hint", id: hid }, " " + T("hm_vid_info", { disk: mb(x.size_mb || 0), size: x.size, frames: x.frames, time: x.time_words || "" }));
        fs4.append(check("hm-v-" + i, T("hm_vid_label", { name: x.name || id }), SEL.videos.has(id), (on) => { if (on) SEL.videos.add(id); else SEL.videos.delete(id); refreshModal(); }, { describedby: hid, hint }));
      });
      // an installed video model whose tiny clip does not fit the memory is not offered: the page says so and why
      vidsNo.forEach((x) => fs4.append(h("p", { class: "hint" }, T("hm_vid_nofit", { name: x.name || x.id, reason: x.reason || "" }))));
      body.append(fs4);
    }

    // options
    const gpuOk = !!PLAN.gpu_available;
    P.llamaHint = h("span", { class: "hint", id: "hm-llama-h" });
    P.gpuHint = h("span", { class: "hint", id: "hm-gpu-h" });
    const fsOpt = h("fieldset", { class: "hm-fs", id: "hm-fs-opt" }, h("legend", {}, t("hm_options")),
      check("hm-llama", t("hm_llama"), SEL.llama, (on) => { SEL.llama = on; refreshModal(); }, { describedby: "hm-llama-h", hint: P.llamaHint, ref: (cb) => { P.llamaCb = cb; } }),
      check("hm-gpu", t("hm_gpu"), gpuOk && SEL.gpu, (on) => { SEL.gpu = on; refreshModal(); }, { disabled: !gpuOk, describedby: "hm-gpu-h", hint: P.gpuHint, ref: (cb) => { P.gpuCb = cb; } }));
    P.speedCb = null;
    if (PLAN.speed) {
      P.speedHint = h("span", { class: "hint", id: "hm-speed-h" });
      fsOpt.append(check("hm-speed", t("hm_speed"), speedOn(), (on) => { SEL.speed = on; refreshModal(); }, { describedby: "hm-speed-h", hint: P.speedHint, ref: (cb) => { P.speedCb = cb; } }));
    }
    P.tasksCb = null;
    if (PLAN.tasks) {
      P.tasksHint = h("span", { class: "hint", id: "hm-tasks-h" });
      fsOpt.append(check("hm-tasks", t("hm_tasks"), tasksOn(), (on) => { SEL.tasks = on; refreshModal(); }, { describedby: "hm-tasks-h", hint: P.tasksHint, ref: (cb) => { P.tasksCb = cb; } }));
    }
    if (PLAN.checks) fsOpt.append(check("hm-checks", t("hm_checks"), checksOn(), (on) => { SEL.checks = on; refreshModal(); }, { describedby: "hm-checks-h", hint: h("span", { class: "hint", id: "hm-checks-h" }, " " + t("hm_checks_hint")) }));
    body.append(fsOpt);

    P.delCb = null;
    if (PLAN.everything || (PLAN.bigger || []).length) fsOpt.append(check("hm-big-del", t("hm_big_del"), delOn(), (on) => { SEL.del = on; refreshModal(); }, { ref: (cb) => { P.delCb = cb; } }));

    // the bigger models: only listed where the memory allows
    const big = PLAN.bigger || [];
    if (big.length) {
      const fs5 = h("fieldset", { class: "hm-fs", id: "hm-fs-big" }, h("legend", {}, t("hm_big")), h("p", { class: "hint" }, t("hm_big_hint")));
      big.forEach((x, i) => {
        const id = modelId(x), hid = "hm-bfit-" + i, cut = id.indexOf(":"), kind = id.slice(0, cut), cid = id.slice(cut + 1);
        const hint = h("span", { class: "hint", id: hid }, " " + T("hm_big_info", { size: mb(x.size_mb || 0), min: x.est_minutes || "?", fit: t("hm_fit_" + (["fits", "tight"].includes(x.fits) ? x.fits : "unknown")), licence: x.license || "?" }));
        fs5.append(check("hm-b-" + i, T("hm_dl_label", { name: x.name || id }), SEL.bigger.has(id), (on) => { if (on) SEL.bigger.add(id); else SEL.bigger.delete(id); refreshModal(); }, { describedby: hid, hint }));
        if (x.limited) fs5.append(limits(x, cid, kind, "hm-blim-" + i));
      });
      body.append(fs5);
    }
    applyGgufGate();

    // what will happen (steps, with the numbers that depend on the choices) and the warnings
    P.steps = h("ol", { class: "steps", id: "hm-steps" });
    P.warn = h("ul", { class: "hm-warn", id: "hm-warn" });
    body.append(h("h3", {}, t("hm_steps_h")), P.steps, h("h3", {}, t("hm_warn_h")), P.warn);
    P.total = h("p", { class: "hm-total", id: "hm-total" });
    body.append(P.total);

    // buttons
    P.why = h("p", { class: "hint", id: "hm-start-why" });
    P.start = h("button", { class: "btn", type: "button", id: "hm-start", "aria-describedby": "hm-start-why" }, t("hm_start"));
    P.start.onclick = startJob;
    P.err = h("p", { class: "hint hm-err", id: "hm-start-err", role: "alert", hidden: "" });
    const cancel = h("button", { class: "btn sec", type: "button", id: "hm-cancel" }, t("cancel"));
    cancel.onclick = () => dlg.close();
    body.append(P.err, P.why, h("div", { class: "hm-foot" }, P.start, " ", cancel));
    kids.push(body);
    dlg.replaceChildren(...kids);
    refreshModal();
  }
  // updates only the parts that depend on the choices (the checkboxes themselves keep the focus)
  // the llama.cpp comparison and the model-on-GPU test only take GGUF models: without one the two boxes are read-only, unticked, with the reason
  function applyGgufGate() {
    if (!P.llamaCb || !P.gpuCb) return;
    const L = PLAN.llama || {}, gpuOk = !!PLAN.gpu_available;
    const noGguf = SEL.models.size + SEL.download.size === 0;
    if (noGguf) { SEL.llama = false; SEL.gpu = false; }
    P.llamaCb.disabled = noGguf; P.llamaCb.checked = !!SEL.llama;
    P.gpuCb.disabled = !gpuOk || noGguf; P.gpuCb.checked = gpuOk && !!SEL.gpu;
    P.llamaHint.textContent = noGguf ? t("hm_need_gguf") : " " + (L.installed ? t("hm_llama_have") : T("hm_llama_get", { size: mb(L.download_mb || 0) }));
    P.gpuHint.textContent = noGguf && gpuOk ? t("hm_need_gguf") : " " + t(gpuOk ? "hm_gpu_ok" : "hm_gpu_none");
  }
  function refreshModal() {
    if (!dlg || !PLAN || !P.steps) return;
    applyGgufGate();
    if (P.speedCb) { // read-only without a small GGUF model; the choice of the user comes back with the model
      P.speedCb.disabled = !speedCan(); P.speedCb.checked = speedOn();
      setText(P.speedHint, " " + (speedCan() ? t("hm_speed_hint") : t("hm_need_gguf")));
    }
    if (P.tasksCb) {
      P.tasksCb.disabled = !tasksCan(); P.tasksCb.checked = tasksOn();
      setText(P.tasksHint, " " + (tasksCan() ? T("hm_tasks_hint", { min: PLAN.tasks.est_minutes || 0 }) : t("hm_need_gguf")));
    }
    if (P.delCb) P.delCb.checked = delOn();
    const n = modelCount();
    const steps = n || !(extraCount() || speedOn()) ? [t("hm_s_machine"), T("hm_s_models", { n: n - mlxCount() }), t("hm_s_api")] : [t("hm_s_machine")];
    if (mlxCount()) steps.splice(2, 0, T("hm_s_mlx", { n: mlxCount() }));
    if (n - mlxCount() > 0) steps.splice(2, 0, t("hm_s_tools"));   // a tool call round trip per model whose engine supports tools ("not applicable" for the others)
    if (SEL.add.size) steps.push(T("hm_s_add", { n: SEL.add.size }));
    if (SEL.clip) steps.push(t("hm_s_clip"));
    if (SEL.images.size) steps.push(T("hm_s_img", { n: SEL.images.size }));
    if (SEL.videos.size) steps.push(T("hm_s_vid", { n: SEL.videos.size }));
    if (checksOn()) steps.push(t("hm_s_checks"));
    if (tasksOn()) steps.push(t("hm_s_tasks"));
    if (SEL.gpu) steps.push(t("hm_s_gpu"));
    if (SEL.llama) steps.push(t("hm_s_llama"));
    if (speedOn()) steps.push(t("hm_s_speed"));
    if (SEL.bigger.size) steps.push(T("hm_s_big", { n: SEL.bigger.size }));
    steps.push(t("hm_s_summary"));
    P.steps.replaceChildren(...steps.map((s) => h("li", {}, s)));
    const dmb = downloadMB(), f = freeMB();
    const warn = [];
    warn.push(T("hm_wtime", { min: minutes() }));
    warn.push(t("hm_wslow"));
    if (speedOn()) warn.push(T(PLAN.speed.measured ? "hm_wspeed_m" : "hm_wspeed", { min: speedMinutes(), s: PLAN.speed.seconds_per_run || 30 }));
    warn.push(PLAN.current_model ? T("hm_wunload", { model: PLAN.current_model }) : t("hm_wunload_any"));
    warn.push(t("hm_wrestore"));
    warn.push(dmb > 0 ? T("hm_wnet", { size: mb(dmb) }) : t("hm_wnet_none"));
    warn.push(f != null ? T("hm_wdisk", { size: mb(needMB()), free: mb(f) }) : T("hm_wdisk_unk", { size: mb(needMB()) }));
    warn.push(t("hm_wstop"));
    warn.push(t("hm_wpartial"));
    warn.push(t("hm_wsend"));
    P.warn.replaceChildren(...warn.map((s) => h("li", {}, s)));
    setText(P.total, T("hm_total", { n: n + extraCount(), min: minutes(), size: mb(dmb) }));
    if (P.everySum) { P.everySum.hidden = !EVERY; if (EVERY) setText(P.everySum, T("hm_every_sum", { n: n + extraCount(), min: minutes(), size: mb(dmb) })); }
    const why = whyNot();
    if (why) { P.start.setAttribute("aria-disabled", "true"); setText(P.why, t(why)); }
    else { P.start.removeAttribute("aria-disabled"); setText(P.why, ""); }
    P.why.hidden = !why;
  }
  async function startJob() {
    if (P.start.getAttribute("aria-disabled") === "true" || whyNot()) return; // not a real error: the reason is on screen
    P.start.setAttribute("aria-disabled", "true");
    P.err.hidden = true;
    const body = { models: [...SEL.models], download: [...SEL.download], llama: !!SEL.llama, gpu: !!SEL.gpu };
    if (SEL.mlx.size) body.mlx = [...SEL.mlx];                       // only sent when chosen (macOS)
    if (SEL.mlx_download.size) body.mlx_download = [...SEL.mlx_download];
    if (speedOn()) body.speed = true;
    if (tasksOn()) body.tasks = true;
    if (checksOn()) body.checks = true;
    if (SEL.bigger.size) body.bigger = [...SEL.bigger];
    if (SEL.add.size) body.add = [...SEL.add];
    if (delOn() && P.delCb) body.delete_after = true;
    if (SEL.clip) body.clip = true;
    if (SEL.images.size) body.images = [...SEL.images];
    if (SEL.videos.size) body.videos = [...SEL.videos];
    try { await post("/helpme/start", body); }
    catch (e) {
      if (isSession(e)) return;
      P.err.textContent = errText(e); P.err.hidden = false; announce(P.err.textContent);
      refreshModal();
      return;
    }
    OPENER = P.run; // the window closes: the focus goes to the panel (below), not back to the opener
    dlg.close();
    REPORT = null; LINK = null; FINAL_FOR = ""; STOP_SENT = false; SIG = ""; FAILS = 0;
    ST = { state: "running", step: { id: "", title: "" }, done: 0, total: 0, models: [], log_tail: [], elapsed_s: 0, can_stop: true };
    showPanel(true);
    announce(t("hm_started"));
    poll(true);
  }

  // ---------- the panel (built once; updated in place, and only when something really changed)
  function buildPanel() {
    P.title = h("h3", { id: "hm-ph", tabindex: "-1", "data-i18n": "hm_panel_h" }, t("hm_panel_h"));
    P.state = h("p", { id: "hm-state", class: "hm-state" });
    P.fill = h("div", { class: "hm-fill" });
    P.bar = h("div", { class: "hm-bar", role: "progressbar", id: "hm-bar", "aria-labelledby": "hm-state", "aria-valuemin": "0", "aria-valuemax": "1", "aria-valuenow": "0" }, P.fill);
    P.step = h("p", { id: "hm-step", "aria-live": "polite", "aria-atomic": "true" });
    P.elapsed = h("p", { class: "hint", id: "hm-elapsed" });
    P.stop = h("button", { class: "btn sec", type: "button", id: "hm-stop" }, h("span", { "data-i18n": "hm_stop" }, t("hm_stop")));
    P.stop.onclick = stopJob;
    P.stopNote = h("p", { class: "hint", id: "hm-stop-note", "data-i18n": "hm_stop_note" }, t("hm_stop_note"));
    P.again = h("button", { class: "btn", type: "button", id: "hm-again", hidden: "" }, h("span", { "data-i18n": "hm_again" }, t("hm_again")));
    P.again.onclick = () => openModal(P.again);
    P.models = h("ul", { id: "hm-models", class: "hm-models" });
    P.log = h("pre", { id: "hm-log", class: "hm-log", tabindex: "0", "data-i18n-aria": "hm_log_aria", "aria-label": t("hm_log_aria") });
    P.logd = h("details", { class: "gloss", id: "hm-logd" }, h("summary", { "data-i18n": "hm_log" }, t("hm_log")), P.log);
    P.msg = h("p", { id: "hm-msg", role: "alert", class: "hm-err", hidden: "" });
    // final area
    P.report = h("textarea", { id: "hm-report", readonly: "", rows: "10", dir: "ltr", spellcheck: "false", "data-i18n-aria": "hm_report_aria", "aria-label": t("hm_report_aria") });
    P.copy = h("button", { class: "btn", type: "button", id: "hm-copy" }, t("hm_copy"));
    P.copy.onclick = copyReport;
    P.dl = h("button", { class: "btn sec", type: "button", id: "hm-download" }, t("hm_download_txt"));
    P.dl.onclick = downloadReport;
    P.issue = h("a", { class: "hm-a", id: "hm-issue", target: "_blank", rel: "noopener noreferrer", href: "#", "aria-disabled": "true" }, t("hm_issue"));
    P.issue.onclick = (ev) => {
      if (!LINK || P.issue.getAttribute("aria-disabled") === "true") { ev.preventDefault(); return; }
      if (LINK.clipboard && REPORT != null) copyText(REPORT).then((ok) => { if (ok) announce(t("hm_issue_copied")); });
    };
    P.note = h("p", { class: "hint", id: "hm-final-note" });
    P.long = h("p", { class: "hm-err", id: "hm-long", hidden: "" });
    P.cnote = h("p", { class: "hint", id: "hm-copy-note" });
    P.final = h("div", { id: "hm-final", hidden: "" },
      h("p", { class: "hint", "data-i18n": "hm_report_h" }, t("hm_report_h")),
      P.report,
      h("div", { class: "hm-row" }, P.copy, " ", P.dl, " ", P.issue),
      P.long, P.cnote, P.note,
      h("p", { class: "hint", "data-i18n": "hm_nothing_sent" }, t("hm_nothing_sent")),
      h("p", { class: "hint", "data-i18n": "hm_not_reloaded" }, t("hm_not_reloaded")));
    return h("div", { id: "hm-panel", class: "card", hidden: "" }, P.title, P.state, P.bar, P.step, P.elapsed,
      h("div", { class: "hm-row" }, P.stop, " ", P.again), P.stopNote, P.msg, P.models, P.logd, buildEyes(), P.final);
  }

  // ---------- "Things only you can see": the server says which questions apply to this system; an answer is sent at once and never blocks the battery
  function buildEyes() {
    P.eyeList = h("div", { id: "hm-eye-list" });
    P.eyeMsg = h("p", { id: "hm-eyes-msg", role: "alert", class: "hm-err", hidden: "" });
    P.eyes = h("div", { id: "hm-eyes", role: "group", "aria-labelledby": "hm-eyes-h", hidden: "" },
      h("h3", { id: "hm-eyes-h", "data-i18n": "hm_eyes_h" }, t("hm_eyes_h")),
      h("p", { class: "hint", "data-i18n": "hm_eyes_hint" }, t("hm_eyes_hint")),
      h("p", { class: "hint", "data-i18n": "hm_eyes_private" }, t("hm_eyes_private")), P.eyeMsg, P.eyeList);
    return P.eyes;
  }
  const VALUES = [["yes", "hm_eyes_yes"], ["no", "hm_eyes_no"], ["not_tried", "hm_eyes_nt"]];
  function paintEyes() {
    const ids = (ST && ST.eyes) || [];
    P.eyes.hidden = !ids.length;
    // built once for a battery: a repaint while the person types would throw the text and the focus away
    const sig = ids.join(",") + "|" + (ST.job_id || "");
    if (sig === EYES_SIG) return;
    EYES_SIG = sig;
    ANS = {};
    for (const a of ST.answers || []) ANS[a.id] = { value: a.value, comment: a.comment || "" };
    P.eyeList.replaceChildren(...ids.map(eyeRow));
  }
  function eyeRow(id) {
    const max = (ST && ST.comment_max) || 300, key = "hm_eye_" + id, had = ANS[id] || {};
    const btns = VALUES.map(([v, k]) => {
      const b = h("button", { class: "fbadge", type: "button", id: "hm-e-" + id + "-" + v, "aria-pressed": String(had.value === v), "data-i18n": k }, t(k));
      b.onclick = () => save(v);
      return b;
    });
    const cm = h("input", { type: "text", id: "hm-ec-" + id, maxlength: String(max), autocomplete: "off", "data-i18n-aria": "hm_eyes_comment", "aria-label": t("hm_eyes_comment"), "aria-describedby": "hm-eq-" + id });
    cm.value = had.comment || "";
    // a comment without an answer is kept with "Not tried" (the button shows it)
    cm.onchange = () => { if (cm.value.trim() !== ((ANS[id] || {}).comment || "")) return save((ANS[id] || {}).value || "not_tried"); };
    const ok = h("span", { class: "hint", id: "hm-es-" + id });
    // one at a time: leaving the comment field by clicking a button makes two of them, and the button must be the last
    let last = Promise.resolve();
    const save = (value) => (last = last.then(() => send(value)));
    async function send(value) {
      const comment = cm.value.trim();
      P.eyeMsg.hidden = true;
      if (comment.length > max) { eyeErr(T("hm_eyes_long", { n: max })); return; }
      try { await post("/helpme/answer", { id, value, comment }); }
      catch (e) { if (!isSession(e)) { ok.textContent = ""; eyeErr(errText(e)); } return; }
      ANS[id] = { value, comment };
      btns.forEach((b, i) => b.setAttribute("aria-pressed", String(VALUES[i][0] === value)));
      ok.textContent = t("hm_eyes_saved"); announce(t("hm_eyes_saved"));
      // the report on the screen (and the one Copy puts on the clipboard) carries the answer
      if (isTerminal(ST)) { FINAL_FOR = ""; await finish(false); }
    }
    return h("div", { class: "hm-eye", role: "group", "aria-labelledby": "hm-eq-" + id },
      h("p", { id: "hm-eq-" + id, "data-i18n": key }, t(key)), h("div", { class: "hm-row" }, ...btns, cm, ok));
  }
  function eyeErr(s) { P.eyeMsg.textContent = s; P.eyeMsg.hidden = false; announce(s); }
  function showPanel(focus) {
    panel.hidden = false;
    paintPanel(true);
    if (focus) P.title.focus();
  }
  const tooLong = () => REPORT != null && REPORT.length > ISSUE_ROOM;
  const stateKey = (s) => "hm_state_" + (s || "idle");
  function paintPanel(force) {
    if (!panel || !ST) return;
    paintEyes();
    const s = ST;
    const step = (s.step && s.step.title) || "";
    const done = Number(s.done) || 0, total = Number(s.total) || 0;
    const sig = JSON.stringify([s.state, step, done, total, s.models, s.log_tail, STOP_SENT, !!REPORT, !!LINK]);
    if (!force && sig === SIG) { setText(P.elapsed, T("hm_elapsed", { time: clock(s.elapsed_s) })); return; }
    SIG = sig;
    const active = isActive(s), term = isTerminal(s);
    const stateTxt = total ? T("hm_progress", { state: t(stateKey(s.state)), done, total }) : t(stateKey(s.state));
    setText(P.state, stateTxt);
    P.bar.setAttribute("aria-valuemax", String(Math.max(1, total)));
    P.bar.setAttribute("aria-valuenow", String(Math.min(done, Math.max(1, total))));
    P.bar.setAttribute("aria-valuetext", stateTxt + (step ? ": " + step : ""));
    P.fill.setAttribute("style", "width:" + (total ? Math.min(100, Math.round((done * 100) / total)) : 0) + "%");
    setText(P.step, step ? T("hm_step", { step }) : "");
    setText(P.elapsed, T("hm_elapsed", { time: clock(s.elapsed_s) }));
    // Stop: visible for the whole job; after it was sent it says so and ignores more clicks (it stays focusable)
    P.stop.hidden = !active;
    P.stopNote.hidden = !active;
    const stopping = s.state === "stopping" || STOP_SENT;
    P.stop.setAttribute("aria-disabled", stopping ? "true" : "false");
    setText(P.stop.firstChild, stopping ? t("hm_stopping") : t("hm_stop"));
    P.stop.firstChild.setAttribute("data-i18n", stopping ? "hm_stopping" : "hm_stop");
    P.again.hidden = !term;
    // models
    const items = (Array.isArray(s.models) ? s.models : []).map((m) => (typeof m === "string" ? m : [m.name || m.id || m.file, m.status || m.state || m.verdict].filter(Boolean).join(": ")));
    P.models.replaceChildren(...items.map((x) => h("li", {}, x)));
    // log
    const tail = (s.log_tail || []).join("\n");
    if (P.log.textContent !== tail) {
      const el = P.log, near = !el.scrollHeight || el.scrollTop + el.clientHeight >= el.scrollHeight - 24;
      el.textContent = tail;
      if (near) el.scrollTop = el.scrollHeight;
    }
    // final
    P.final.hidden = !term;
    if (term) {
      setText(P.note, t("hm_" + s.state + "_msg"));
      P.long.hidden = !tooLong(); setText(P.long, tooLong() ? t("hm_too_long") : "");
      if (REPORT != null) { if (P.report.value !== REPORT) P.report.value = REPORT; }
    }
    if (LINK) { P.issue.setAttribute("href", LINK.url); P.issue.removeAttribute("aria-disabled"); } else P.issue.setAttribute("aria-disabled", "true");
  }
  const clock = (sec) => { sec = Math.max(0, Math.floor(Number(sec) || 0)); const m = Math.floor(sec / 60), r = sec % 60; return m + ":" + (r < 10 ? "0" : "") + r; };

  // ---------- Stop (always safe: the server stops at the next safe point and restores the settings)
  async function stopJob() {
    if (P.stop.getAttribute("aria-disabled") === "true") return;
    STOP_SENT = true; P.msg.hidden = true;
    paintPanel(true);
    announce(t("hm_stopping"));
    try { await post("/helpme/stop"); }
    catch (e) {
      if (isSession(e)) return;
      STOP_SENT = false; // the request did not arrive: the button works again
      P.msg.textContent = errText(e); P.msg.hidden = false; announce(P.msg.textContent);
      paintPanel(true);
      return;
    }
    poll(true);
  }

  // ---------- polling
  async function refreshStatus() {
    try { ST = await (await api("/helpme/status")).json(); FAILS = 0; return true; }
    catch (e) { if (!isSession(e)) FAILS++; return false; }
  }
  function poll(now) {
    clearTimeout(POLL); POLL = 0;
    const tick = async () => {
      POLL = 0;
      const ok = await refreshStatus();
      if (!ok && FAILS >= 3) { P.msg.textContent = t("hm_lost"); P.msg.hidden = false; }
      else if (ok) P.msg.hidden = true;
      if (ok && ST) {
        const wasFinal = isTerminal(ST);
        paintPanel(false);
        if (wasFinal) { await finish(true); return; }
      }
      if (ok && ST && !isActive(ST)) return;              // idle: nothing to follow
      if (!ok && FAILS >= 40) return;                     // the server is gone for good: stop asking
      POLL = setTimeout(tick, POLL_MS);
    };
    if (now) tick(); else POLL = setTimeout(tick, POLL_MS);
  }
  // the job ended: fetch the report once (cached for Copy/Download) and the issue link
  async function finish(fresh) {
    const key = (ST.state || "") + "|" + (ST.started_at || "");
    if (FINAL_FOR === key && REPORT != null) { paintPanel(true); return; }
    FINAL_FOR = key;
    try { REPORT = await (await api("/helpme/report?format=txt")).text(); }
    catch (e) { if (isSession(e)) return; REPORT = null; P.msg.textContent = T("hm_report_failed", { err: errText(e) }); P.msg.hidden = false; FINAL_FOR = ""; paintPanel(true); return; }
    try {
      LINK = await (await post("/report/link", { title: ISSUE_TITLE, what: ISSUE_WHAT, system: "", error: REPORT, stack: "", events: "", include_system: false, include_stack: false, include_events: false })).json();
    } catch (e) { LINK = null; }
    paintPanel(true);
    if (fresh) { announce(t(stateKey(ST.state)) + ". " + t("hm_report_ready")); P.title.focus(); }
  }

  // ---------- Copy / Download (from the cache: the text is exactly what the server returned)
  async function currentReport() {
    if (REPORT != null && isTerminal(ST)) return REPORT;
    return await (await api("/helpme/report?format=txt")).text(); // partial report while running
  }
  async function copyReport() {
    let text;
    try { text = await currentReport(); } catch (e) { if (!isSession(e)) { P.msg.textContent = T("hm_report_failed", { err: errText(e) }); P.msg.hidden = false; } return; }
    const ok = await copyText(text);
    const msg = t(ok ? "hm_copied" : "hm_copy_failed");
    P.cnote.textContent = msg; announce(msg);
    if (!ok) { P.final.hidden = false; P.report.value = text; P.report.focus(); P.report.select(); }
  }
  async function downloadReport() {
    let text;
    try { text = await currentReport(); } catch (e) { if (!isSession(e)) { P.msg.textContent = T("hm_report_failed", { err: errText(e) }); P.msg.hidden = false; } return; }
    saveText(text, reportName());
    P.cnote.textContent = t("hm_saved"); announce(t("hm_saved"));
  }

  // ---------- start
  async function init() {
    root = document.getElementById("helpme");
    if (!root) return;
    buildSection();
    // a job that is running (page reloaded, or another tab) or the last report of this run
    if (await refreshStatus() && ST && (isActive(ST) || isTerminal(ST))) { showPanel(false); if (isActive(ST)) poll(false); else await finish(false); }
  }
  // a language change: the dynamic texts are built from t(), so they are painted again (the window keeps the choices)
  window.hmRelang = function () {
    if (!root) return;
    if (dlg && dlg.open) paintModal();
    if (ST && !panel.hidden) paintPanel(true);
    P.copy.textContent = t("hm_copy"); P.dl.textContent = t("hm_download_txt"); P.issue.textContent = t("hm_issue");
  };
  window.hmInit = init;
  init().catch(() => {});
})();
