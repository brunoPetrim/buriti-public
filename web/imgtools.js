// Picture tools (a56, ROADMAP item 96): remove the background of a picture (U2-Netp, or BEN3 since a70) and make it bigger (Real-ESRGAN), both in the own engine.
// The card sits under "Create image" (#imgtools-screen). The models are small downloads shown here; the work runs in the server (`/api/imgtools/*`, one
// job at a time, owner only). The picture is chosen with the file browser of the app (only its PATH is sent), the result goes into a folder the user
// chose and never over an existing file. A before and after view shows the picture as it was and the result.
// All DOM is built with h() (no HTML strings). Accessibility: real buttons; a button that cannot be used now is aria-disabled (still focusable) and the
// reason is visible text next to it; the state goes through announce() ONLY when the stage changes (never on every tick); the pictures have alt text.
(function () {
  "use strict";
  const TICK_MS = 1000;
  const ACTIVE = ["running", "stopping"];
  const KINDS = ["removebg", "upscale"];

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(typeof t === "function" ? t(k) : k, o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("imgt_err_generic");
  const isActive = (j) => !!j && ACTIVE.includes(j.state);
  const mb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(2) + " GB" : (b / 1e6).toFixed(1) + " MB");

  // ---------- pure helpers (tested in tools/imgtools.test.js)
  function isImagePath(p) { return /\.(png|jpe?g)$/i.test(String(p || "")); }
  function baseName(p) { return String(p || "").split(/[\\/]/).filter(Boolean).pop() || ""; }
  function percent(job) {
    if (!job || !job.total) return 0;
    return Math.max(0, Math.min(100, Math.round((100 * (job.done || 0)) / job.total)));
  }
  // why the Start button is off (a translation key; empty = it can start)
  function whyNot(s) {
    if (!s.entry) return "imgt_why_loading";
    if (s.entry.installing) return "imgt_why_installing";
    if (!s.entry.installed) return "imgt_why_no_model";
    if (s.busy) return "imgt_why_busy";
    if (!s.path) return "imgt_why_no_picture";
    if (!s.outDir) return "imgt_why_no_folder";
    return "";
  }
  // one string that changes only when the stage of a job changes (what announce() follows)
  function stageKey(job) {
    if (!job) return "";
    return job.id + ":" + job.state;
  }
  function fmtSeconds(sec) {
    const s = Math.max(0, Math.round(sec || 0));
    return s < 60 ? s + " s" : Math.floor(s / 60) + " min " + (s % 60) + " s";
  }

  // the model in use: the one the person chose, else the first installed one, else the first
  function chooseEntry(list, id) {
    return list.find((e) => e.id === id) || list.find((e) => e.installed) || list[0] || null;
  }

  // ---------- state
  let CAT = null, JOBS = [];
  let root = null, timer = 0, built = false, SIG = "";
  const S = { removebg: { path: "", outDir: "", mask: false, model: "" }, upscale: { path: "", outDir: "", scale: "4" } };
  const SEEN = {};            // kind -> stage key already announced
  const URLS = {};            // kind -> { job, before, after } blob URLs
  const UI = {};              // kind -> { elements }
  let LAST_JOB = { removebg: null, upscale: null };

  const entriesOf = (kind) => ((CAT && CAT.entries) || []).filter((e) => e.kind === kind);
  const entryOf = (kind) => chooseEntry(entriesOf(kind), S[kind] && S[kind].model);
  const busyNow = () => JOBS.some(isActive) || (CAT && CAT.busy);
  const jobOf = (kind) => JOBS.find((j) => j.kind === kind) || null;

  const CSS = "#imgtools-screen { margin-top:24px; } #imgtools-screen .imgt-card { margin:12px 0; } #imgtools-screen .imgt-row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:8px 0; }"
    + " #imgtools-screen .imgt-path { direction:ltr; text-align:start; overflow-wrap:anywhere; font-family:monospace; font-size:.85rem; }"
    + " #imgtools-screen .btn[aria-disabled=true] { opacity:1; background:var(--card); color:var(--muted); border:1px dashed var(--field); cursor:not-allowed; }"
    + " #imgtools-screen .imgt-ba { display:flex; flex-wrap:wrap; gap:12px; margin-top:8px; } #imgtools-screen figure { margin:0; flex:1 1 240px; min-width:0; }"
    + " #imgtools-screen figure img { max-width:100%; max-height:360px; display:block; border:1px solid var(--line); border-radius:8px; }"
    + " #imgtools-screen figure.imgt-alpha img { background-color:#ccc; background-image:linear-gradient(45deg,#999 25%,transparent 25%,transparent 75%,#999 75%),linear-gradient(45deg,#999 25%,transparent 25%,transparent 75%,#999 75%); background-size:16px 16px; background-position:0 0,8px 8px; }"
    + " #imgtools-screen figcaption { color:var(--muted); font-size:.85rem; margin-top:4px; } #imgtools-screen progress { width:min(320px,70%); }";

  function btn(label, onclick, cls) {
    return h("button", { type: "button", class: "btn sm " + (cls || ""), onclick }, label);
  }
  function setAria(b, off) { if (off) b.setAttribute("aria-disabled", "true"); else b.removeAttribute("aria-disabled"); }

  // ---------- one card
  function buildCard(kind) {
    const ui = (UI[kind] = {});
    const idp = "imgt-" + kind;
    ui.title = h("h3", { id: idp + "-h" });
    ui.intro = h("p", { class: "hint" });
    ui.model = h("div", { class: "imgt-model" });
    ui.pick = btn("", () => pickPicture(kind), "sec");
    ui.picked = h("span", { class: "imgt-path", id: idp + "-picked" });
    ui.folder = btn("", () => pickFolder(kind), "sec");
    ui.folderTxt = h("span", { class: "imgt-path", id: idp + "-folder" });
    ui.opts = h("div", { class: "imgt-row" });
    if (kind === "removebg") {
      ui.modelLab = h("label", { for: idp + "-model" });
      ui.modelSel = h("select", { id: idp + "-model", onchange: () => { S.removebg.model = ui.modelSel.value; SIG = ""; paint(); } });
      ui.maskBox = h("input", { type: "checkbox", id: idp + "-mask", onchange: () => { S.removebg.mask = ui.maskBox.checked; } });
      ui.maskLab = h("label", { for: idp + "-mask" });
      ui.opts.append(ui.maskBox, ui.maskLab);
    } else {
      ui.scaleLab = h("label", { for: idp + "-scale" });
      ui.scale = h("select", { id: idp + "-scale", onchange: () => { S.upscale.scale = ui.scale.value; } }, h("option", { value: "4" }), h("option", { value: "2" }));
      ui.opts.append(ui.scaleLab, ui.scale);
    }
    ui.start = btn("", () => start(kind));
    ui.stop = btn("", () => post("/imgtools/stop").then(tick).catch(() => {}), "sec");
    ui.why = h("p", { class: "hint", id: idp + "-why" });
    ui.start.setAttribute("aria-describedby", idp + "-why");
    ui.bar = h("progress", { max: "100", value: "0", hidden: "" });
    ui.line = h("p", { class: "hint", id: idp + "-line" });
    ui.err = h("p", { class: "hint", style: "color:var(--err)", hidden: "" });
    ui.result = h("div", { class: "imgt-result", hidden: "" });
    const card = h("div", { class: "card imgt-card", role: "group", "aria-labelledby": idp + "-h" },
      ui.title, ui.intro, ui.modelSel ? h("div", { class: "imgt-row" }, ui.modelLab, ui.modelSel) : null, ui.model,
      h("div", { class: "imgt-row" }, ui.pick, ui.picked),
      h("div", { class: "imgt-row" }, ui.folder, ui.folderTxt),
      ui.opts,
      h("div", { class: "imgt-row" }, ui.start, ui.stop), ui.why, ui.bar, ui.line, ui.err, ui.result);
    return card;
  }

  function paintTexts() {
    for (const kind of KINDS) {
      const ui = UI[kind];
      ui.title.textContent = T("imgt_" + kind + "_title");
      ui.intro.textContent = T("imgt_" + kind + "_intro");
      ui.pick.textContent = T("imgt_pick_picture");
      ui.folder.textContent = T("imgt_pick_folder");
      ui.start.textContent = T("imgt_" + kind + "_start");
      ui.stop.textContent = T("imgt_stop");
      if (kind === "removebg") { ui.maskLab.textContent = T("imgt_mask_too"); ui.modelLab.textContent = T("imgt_model"); }
      else {
        ui.scaleLab.textContent = T("imgt_scale");
        ui.scale.options[0].textContent = T("imgt_scale_4");
        ui.scale.options[1].textContent = T("imgt_scale_2");
        ui.scale.value = S.upscale.scale;
      }
    }
  }

  function paintModel(kind) {
    const ui = UI[kind], e = entryOf(kind);
    if (ui.modelSel) {
      const list = entriesOf(kind), ids = list.map((x) => x.id).join(" ");
      // the list is rebuilt only when it changed, so the keyboard focus stays on it
      if (ui.modelIds !== ids) { ui.modelIds = ids; ui.modelSel.replaceChildren(...list.map((x) => h("option", { value: x.id }, x.name))); }
      if (e) ui.modelSel.value = e.id;
    }
    ui.model.replaceChildren(...modelKids(e, tick, showErr(kind)));
  }

  // the note of a model in the language of the page; without a translation, the English text of the server
  const own = (key, english) => { const s = T(key); return !s || s === key ? english : s; };

  // what a card shows about its model: size, licence, limits, credits and the button to download or delete it (used by imgselect.js too)
  function modelKids(e, refresh, fail) {
    if (!e) return [h("p", { class: "hint" }, T("imgt_loading"))];
    const dl = (typeof DL !== "undefined" && DL && DL["imgtools:" + e.id]) || null;
    const kids = [h("p", {}, h("strong", {}, e.name), " ", h("span", { class: "hint" }, mb(e.size) + " · " + e.license))];
    kids.push(h("p", { class: "hint" }, T("imgt_experimental")));
    kids.push(h("p", { class: "hint" }, own("imgt_speed_" + e.id, e.speed_note)));
    if (typeof licenceBox === "function") { const lb = licenceBox(e.license, e.id, e.license_url); if (lb) kids.push(lb); }
    kids.push(h("p", { class: "hint" }, own("imgt_lic_" + e.id, e.license_note)));
    if (e.limits) kids.push(h("p", { class: "hint" }, T("imgt_limits") + " " + own("imgt_limits_" + e.id, e.limits)));
    kids.push(h("details", {}, h("summary", {}, T("imgt_credits")), h("ul", {}, ...(e.credits || []).map((c) => h("li", {}, c)))));
    if (e.installed) {
      kids.push(h("p", { class: "hint" }, T("imgt_installed")));
      kids.push(btn(T("imgt_delete"), () => post("/imgtools/delete", { id: e.id }).then(refresh).catch(fail), "sec"));
    } else if (e.installing || (dl && dl.state === "running")) {
      const tot = (dl && dl.total) || e.size; const pc = dl ? Math.min(100, Math.round((100 * (dl.done || 0)) / tot)) : 0;
      kids.push(h("p", { class: "hint" }, T("imgt_downloading", { percent: pc })));
    } else if (!e.available) {
      kids.push(h("p", { class: "hint" }, T("imgt_unavailable")));
    } else {
      kids.push(btn(T("imgt_download", { size: mb(e.size) }), () => post("/imgtools/download", { id: e.id }).then(() => { if (typeof pollDownloads === "function") pollDownloads(); return refresh(); }).catch(fail)));
    }
    return kids;
  }

  const showErr = (kind) => (x) => {
    if (x && x.name === "SessionError") return;
    const ui = UI[kind]; ui.err.textContent = errText(x); ui.err.hidden = false; announce(ui.err.textContent);
  };

  function paintControls(kind) {
    const ui = UI[kind], st = S[kind], e = entryOf(kind), job = jobOf(kind);
    ui.picked.textContent = st.path ? baseName(st.path) : T("imgt_none_picked");
    ui.picked.title = st.path;
    ui.folderTxt.textContent = st.outDir || (st.path ? T("imgt_folder_same") : T("imgt_none_picked"));
    const why = whyNot({ entry: e, busy: busyNow(), path: st.path, outDir: st.outDir || st.path });
    setAria(ui.start, !!why);
    ui.why.textContent = why ? T(why) : "";
    ui.stop.hidden = !(job && isActive(job));
    const running = job && isActive(job);
    if (running) {
      ui.bar.hidden = false; ui.bar.value = percent(job);
      setText(ui.line, T(job.state === "stopping" ? "imgt_stopping" : "imgt_working", { done: job.done, total: job.total, percent: percent(job) }));
    } else ui.bar.hidden = true;
  }
  function setText(el, s) { if (el.textContent !== s) el.textContent = s; }

  async function blobUrl(path) {
    const r = await api(path);
    return URL.createObjectURL(await r.blob());
  }
  function revoke(kind) {
    const u = URLS[kind];
    if (u) { URL.revokeObjectURL(u.before); URL.revokeObjectURL(u.after); }
    URLS[kind] = null;
  }
  async function showResult(kind, job) {
    const ui = UI[kind];
    revoke(kind);
    try {
      const [before, after] = await Promise.all([blobUrl("/imgtools/file/" + job.id + "/source"), blobUrl("/imgtools/file/" + job.id + "/result")]);
      URLS[kind] = { job: job.id, before, after };
    } catch (x) { showErr(kind)(x); return; }
    const alt = T("imgt_alt_" + kind, { name: job.name });
    ui.result.replaceChildren(
      h("p", { class: "imgt-path" }, T("imgt_saved_as", { path: job.out_path || job.out_name })),
      h("div", { class: "imgt-ba" },
        h("figure", {}, h("img", { src: URLS[kind].before, alt: T("imgt_alt_before", { name: job.name }) }), h("figcaption", {}, T("imgt_before"))),
        h("figure", { class: kind === "removebg" ? "imgt-alpha" : "" }, h("img", { src: URLS[kind].after, alt }), h("figcaption", {}, T("imgt_after") + (job.width ? " (" + job.width + " x " + job.height + ")" : "")))));
    ui.result.hidden = false;
  }

  function report(kind, job) {
    const ui = UI[kind];
    if (!job) return;
    const key = stageKey(job);
    if (SEEN[kind] === key) return;
    SEEN[kind] = key;
    if (job.state === "done") {
      const m = T("imgt_done", { seconds: fmtSeconds(job.seconds) });
      setText(ui.line, m); announce(m); ui.err.hidden = true;
      if (!URLS[kind] || URLS[kind].job !== job.id) showResult(kind, job);
    } else if (job.state === "stopped") {
      const m = T("imgt_stopped"); setText(ui.line, m); announce(m);
    } else if (job.state === "failed") {
      ui.err.textContent = errText({ message: job.error }); ui.err.hidden = false; announce(ui.err.textContent);
      setText(ui.line, "");
    } else if (job.state === "running") {
      announce(T("imgt_started"));
    }
  }

  // ---------- actions
  function pickPicture(kind) {
    const pick = (p) => {
      if (!isImagePath(p)) { const ui = UI[kind]; ui.err.textContent = T("imgt_err_not_picture"); ui.err.hidden = false; announce(ui.err.textContent); return; }
      UI[kind].err.hidden = true; S[kind].path = p; announce(T("imgt_picked", { name: baseName(p) })); paint();
    };
    pick.kind = "images";
    if (typeof browseDocs === "function") browseDocs(pick);
  }
  function pickFolder(kind) {
    if (typeof pickDir === "function") pickDir((p) => { S[kind].outDir = p; announce(T("imgt_folder_picked", { path: p })); paint(); });
  }
  async function start(kind) {
    const ui = UI[kind], st = S[kind];
    if (ui.start.getAttribute("aria-disabled") === "true") return;
    ui.err.hidden = true;
    const body = { path: st.path };
    const e = entryOf(kind);
    if (e) body.model = e.id;
    if (st.outDir) body.out_dir = st.outDir;
    if (kind === "removebg") body.mask = !!st.mask; else body.scale = Number(st.scale);
    try { await post("/imgtools/" + kind, body); } catch (x) { showErr(kind)(x); return; }
    await tick();
  }

  function paint() {
    if (!built) return;
    for (const kind of KINDS) { paintModel(kind); paintControls(kind); }
  }

  async function tick() {
    try {
      CAT = await (await api("/imgtools/models")).json();
      JOBS = (await (await api("/imgtools/jobs")).json()).jobs || [];
      for (const kind of KINDS) {
        const j = jobOf(kind);
        if (j && (!LAST_JOB[kind] || LAST_JOB[kind].id !== j.id || LAST_JOB[kind].state !== j.state)) { LAST_JOB[kind] = j; }
      }
      const sig = JSON.stringify([CAT, JOBS, S, typeof DL !== "undefined" ? Object.keys(DL || {}).filter((k) => k.startsWith("imgtools:")).map((k) => [k, DL[k].state, DL[k].done]) : 0]);
      if (sig !== SIG) { SIG = sig; paint(); }
      for (const kind of KINDS) report(kind, jobOf(kind));
    } catch (x) { /* the next tick tries again */ }
  }
  function visible() {
    const sec = document.getElementById("s-img");
    return !!sec && sec.classList.contains("on");
  }
  function loop() {
    timer = 0;
    if (visible() || busyNow()) tick();
    timer = setTimeout(loop, TICK_MS);
  }

  function init() {
    root = document.getElementById("imgtools-screen");
    if (!root || built) return;
    const css = document.createElement("style"); css.textContent = CSS; document.head.append(css);
    root.append(h("h3", { id: "imgt-main-h" }), buildCard("removebg"), buildCard("upscale"));
    built = true;
    document.getElementById("imgt-main-h").textContent = T("imgt_heading");
    paintTexts(); paint(); tick();
    timer = setTimeout(loop, TICK_MS);
  }
  // a language change: the texts come from t(), so they are painted again
  const relang = function () {
    if (!built) return;
    document.getElementById("imgt-main-h").textContent = T("imgt_heading");
    paintTexts(); SIG = ""; paint();
  };

  const api_ = { isImagePath, baseName, percent, whyNot, stageKey, fmtSeconds, chooseEntry, modelKids };
  if (typeof window !== "undefined") { window.ImgTools = api_; window.imgtRelang = relang; }
  if (typeof module !== "undefined" && module.exports) module.exports = api_;
  if (typeof document !== "undefined" && typeof window !== "undefined") {
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
  }
})();
