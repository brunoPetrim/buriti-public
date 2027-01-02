// Video generation (0.8.7): the "Video generation" sub-tab of the Models page. CATALOG PART ONLY: cards with Install / Delete, the size of the
// clip (frames, seconds, fps, sizes), the TIME verdict and the MEMORY verdict in words (shown before anything starts), the Experimental badge,
// and the button "Create video", which opens the screen #s-vid (web/vidscreen, other file) through window.openCreateVideo(modelId).
// Everything runs in the server (`/api/videogen/*`); this file is only the page. All DOM is built with h() (no innerHTML).
// Accessibility: real buttons; a control that cannot be used now is aria-disabled (still focusable) and says why; state goes through
// announce(); a verdict is always WORDS (a level word plus a sentence), never only a colour.
(function () {
  "use strict";
  const TICK_MS = 1400;       // one timer: refreshes the catalog slowly, does nothing while the tab is hidden
  const CATALOG_EVERY = 2;    // ticks between two catalog refreshes
  const LEVELS = ["ok", "slow", "hopeless", "no"];

  let CAT = null, SIG = "", ticks = 0, DL_SEEN = {}, timer = 0;
  let root = null, P = {};

  // ---------- small helpers
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const setText = (el, s) => { if (el && el.textContent !== s) el.textContent = s; };
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || T("vid_err_generic");
  const ntext = (k, fb) => (typeof I18N !== "undefined" && I18N.en && I18N.en[k] != null) ? T(k) : fb; // a catalog note in the language of the page when a translation exists
  const isSession = (e) => !!e && e.name === "SessionError";
  const downloads = () => (typeof DL !== "undefined" && DL) || {};
  const gb = (b) => (b / 1e9).toFixed(2) + " GB";
  const mbText = (m) => (m >= 1000 ? (m / 1024).toFixed(1) + " GB" : Math.round(m) + " MB");
  const entries = () => (CAT && CAT.entries) || [];
  const hasKey = (k) => typeof I18N !== "undefined" && I18N.en && I18N.en[k] != null;

  // ---------- a76: the catalog of the server (src/videogen/api.rs, entry_json) gives `time` ({ total_s, class, ... }) and `fit` ({ verdict,
  // needed_mb, available_mb }); the cards paint verdict objects and `ram_mb`. Before a76 nothing turned one into the other, so with the real
  // server a card showed no verdict at all and "needs about 0 MB". An entry that already carries the objects is left as it is.
  // The time is the cautious end of the estimate (the slow one of the two measured runs it is scaled from).
  function adapt(e) {
    if (!e || typeof e !== "object") return e;
    const o = Object.assign({}, e);
    const fit = e.fit && typeof e.fit === "object" ? e.fit : null, tim = e.time && typeof e.time === "object" ? e.time : null;
    if (o.ram_mb == null && fit && fit.needed_mb != null) o.ram_mb = Number(fit.needed_mb);
    if (!o.memory_verdict && fit) {
      const level = { fits: "ok", tight: "slow", no_fit: "no" }[fit.verdict];
      if (level) o.memory_verdict = { level, text_key: "vid_mem_" + level, vars: { need: mbText(Number(fit.needed_mb) || 0), free: mbText(Number(fit.available_mb) || 0) } };
    }
    if (!o.time_verdict && tim) {
      const s = Number(tim.total_s);
      if (o.memory_verdict && o.memory_verdict.level === "no") o.time_verdict = { level: "no", text_key: "vid_time_no", vars: {} };
      else if (s > 0) {
        const level = tim.class === "minutes" ? "ok" : tim.class === "hours" ? "slow" : "hopeless";
        o.time_verdict = { level, text_key: "vid_time_" + level, vars: { minutes: Math.round(s / 60), hours: Math.round(s / 3600) } };
      }
    }
    return o;
  }
  window.vidModelsPure = { adapt };

  // ---------- the verdict objects {level, text_key, vars}: a sentence from the server's key, else a generic one per kind and level
  function verdictText(kind, v) {
    if (!v || typeof v !== "object") return "";
    const lvl = LEVELS.includes(v.level) ? v.level : "no";
    const key = v.text_key && hasKey(v.text_key) ? v.text_key : "vid_" + kind + "_" + lvl;
    return T(key, v.vars || {});
  }
  function verdictBlock(kind, v, id) {
    if (!v) return null;
    const lvl = LEVELS.includes(v.level) ? v.level : "no";
    const word = T("vid_level_" + kind + "_" + lvl); // the level in a word: not colour alone
    const cls = lvl === "ok" ? "chip" : lvl === "slow" ? "chip warn" : "chip warn vid-bad";
    return h("div", { class: "vid-verdict vid-" + kind + " vid-lvl-" + lvl, id, "data-level": lvl },
      h("span", { class: cls }, h("span", { class: "k" }, T("vid_" + kind + "_label") + ":"), word),
      h("span", { class: "hint", style: "margin-inline-start:8px" }, verdictText(kind, v)));
  }

  // ---------- the static structure (texts are painted by paintTexts so a language change needs no rebuild)
  function build() {
    P.title = h("h3", { id: "vid-h", class: "sr" }, "");
    P.intro = h("p", { class: "hint" }, "");
    P.slow = h("p", { class: "hint" }, "");
    P.banner = h("div", { class: "card warn", id: "vid-banner", hidden: "", role: "status" }, "");
    P.msg = h("p", { class: "hint", id: "vid-msg", hidden: "" }, "");
    P.models_h = h("h4", {}, "");
    P.none = h("p", { class: "hint", id: "vid-none", hidden: "" }, "");
    P.list = h("ul", { id: "vid-list", class: "mlx-list", "aria-labelledby": "vid-h" });
    P.why_busy = h("span", { id: "vid-del-why", class: "sr" }, "");
    root.replaceChildren(P.title, P.intro, P.slow, P.banner, P.msg, P.models_h, P.none, P.list, P.why_busy);
    paintTexts();
  }
  function paintTexts() {
    setText(P.title, T("vid_title"));
    setText(P.intro, T("vid_intro"));
    setText(P.slow, T("vid_intro_slow"));
    setText(P.models_h, T("vid_models_h"));
    setText(P.none, T("vid_catalog_empty"));
    setText(P.why_busy, T("vid_delete_busy"));
    P.banner.hidden = !CAT || CAT.ready !== false;
    setText(P.banner, CAT && CAT.ready === false ? T("vid_not_ready") : "");
  }

  // ---------- the model cards (rebuilt only when what they show changes; the progress of a download is updated in place)
  function card(e) {
    const job = downloads()["videogen:" + e.id];
    const running = job ? job.state === "running" : !!e.installing;
    const lic = e.license_url ? h("a", { href: safeHref(e.license_url), target: "_blank", rel: "noopener noreferrer" }, e.license) : e.license;
    const chipf = typeof chip === "function" ? chip : (k, v) => h("span", { class: "chip" }, k ? k + ": " : "", v);
    const fps = e.fps || 0, frames = e.frames_default || 0;
    const secs = fps > 0 ? (frames / fps).toFixed(1) : "?";
    const sizes = (e.sizes || []).join(", ");
    const small = (e.sizes_small || []).join(", "); // below the smallest size that gives a picture: offered, with a warning
    const acts = [];
    const prog = h("span", { class: "mlx-prog vid-prog", "data-id": e.id, "data-job": "videogen:" + e.id });
    if (running) acts.push(prog);
    else {
      if (e.installed) {
        const use = h("button", { type: "button", class: "btn sm", id: "vid-use-" + e.id, "aria-label": T("vid_use_for", { name: e.name }) }, T("vid_use"));
        const noMem = !!(e.memory_verdict && e.memory_verdict.level === "no"); // will not fit: the button stays focusable, says why and does nothing
        if (noMem) { use.setAttribute("aria-disabled", "true"); use.setAttribute("data-tip", T("vid_use_no_memory")); }
        use.onclick = () => { if (noMem) { announce(T("vid_use_no_memory")); return; } useModel(e); };
        acts.push(use);
        const del = h("button", { type: "button", class: "btn sec sm", id: "vid-del-" + e.id, "aria-label": T("mlx_remove_for", { name: e.name }) }, T("mlx_remove"));
        if (e.generating) { del.setAttribute("aria-disabled", "true"); del.setAttribute("data-tip", T("vid_delete_busy")); del.setAttribute("aria-describedby", "vid-del-why"); }
        del.onclick = () => { if (del.getAttribute("aria-disabled") === "true") { announce(T("vid_delete_busy")); return; } remove(e); };
        acts.push(del);
      } else {
        acts.push(h("button", { type: "button", class: "btn sm", id: "vid-dl-" + e.id, "aria-label": T("mlx_dl_for", { name: e.name }), onclick: () => install(e) }, T("vid_install")));
      }
      acts.push(prog);
    }
    return h("li", { class: "card", id: "vid-m-" + e.id },
      h("div", { class: "cat-title" }, h("strong", {}, e.name),
        e.experimental ? h("span", { class: "chip warn vid-exp", id: "vid-exp-" + e.id, title: T("vid_experimental_note") }, T("vid_experimental")) : null,
        e.installed ? h("span", { class: "badge", style: "background:var(--muted)" }, T("mlx_have")) : null),
      h("div", { class: "row", style: "margin-top:6px" }, e.family ? chipf(T("img_family"), e.family) : null, chipf(T("cat_license"), lic), e.format ? chipf(T("vid_format"), e.format) : null),
      e.experimental ? h("div", { class: "hint", id: "vid-exp-note-" + e.id, style: "margin-top:8px" }, T("vid_experimental_note")) : null,
      h("div", { class: "hint", style: "margin-top:8px" }, T("vid_size", { dl: gb(e.size || 0), ram: mbText(e.ram_mb || 0) })),
      h("div", { class: "hint" }, T("vid_clip", { frames, max: e.frames_max || frames, seconds: secs, fps })),
      sizes ? h("div", { class: "hint" }, T("vid_sizes", { sizes })) : null,
      small ? h("div", { class: "hint", id: "vid-small-" + e.id }, T("vid_sizes_small", { sizes: small, min: e.min_size || "" })) : null,
      e.seconds_note ? h("div", { class: "hint" }, ntext("vid_seconds_" + e.id, e.seconds_note)) : null,
      e.license_note ? h("div", { class: "hint" }, ntext("vid_license_" + e.id, e.license_note)) : null,
      h("div", { class: "hint" }, T("vid_license_line")),
      typeof licenceBox === "function" ? licenceBox(e.license, e.id, e.license_url) : null,
      verdictBlock("time", e.time_verdict, "vid-time-" + e.id),
      verdictBlock("mem", e.memory_verdict, "vid-mem-" + e.id),
      h("div", { class: "row" }, ...acts));
  }
  function renderModels(force) {
    if (!CAT) return;
    const dls = downloads();
    const sig = JSON.stringify([typeof LANG !== "undefined" ? LANG : "", CAT.ready, CAT.entries.map((e) => [e.id, e.installed, e.installing, e.generating, e.time_verdict, e.memory_verdict]), CAT.entries.map((e) => (dls["videogen:" + e.id] || {}).state || "")]);
    if (!force && sig === SIG) return;
    SIG = sig;
    P.list.replaceChildren(...CAT.entries.map(card));
    P.none.hidden = CAT.entries.length > 0;
    paintTexts();
    progressTick();
  }
  // the progress boxes of the cards (works on a real DOM and on the small DOM of the tests)
  function progBoxes() {
    const out = [];
    const walk = (n) => { for (const c of Array.from(n.children || [])) { if ((c.className || "").split(" ").includes("vid-prog")) out.push(c); else walk(c); } };
    walk(P.list);
    return out;
  }
  // progress and failures of the downloads, in place (rebuilding the card every second would drop the keyboard focus)
  function progressTick() {
    const dls = downloads();
    for (const el of progBoxes()) {
      const id = el.getAttribute("data-id");
      const jobId = "videogen:" + id, p = dls[jobId];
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

  // ---------- actions
  function msg(text, err) { P.msg.textContent = text || ""; P.msg.hidden = !text; P.msg.style.color = err ? "var(--err)" : ""; if (text) announce(text); }
  // "Create video": the screen #s-vid (another agent's file) opens with this model chosen
  function useModel(e) {
    if (typeof window.openCreateVideo === "function") window.openCreateVideo(e.id);
    else if (typeof tab === "function" && document.getElementById("s-vid")) tab("vid");
    else { announce(T("vid_screen_missing")); return; }
    announce(T("vid_use_done", { name: e.name }));
  }
  async function install(e) {
    try { await post("/videogen/install", { id: e.id }); msg(T("mlx_started", { name: e.name })); if (typeof pollDownloads === "function") pollDownloads(); await loadCatalog(); }
    catch (x) { if (!isSession(x)) msg(errText(x), true); }
  }
  async function remove(e) {
    if (!window.confirm(T("mlx_remove_confirm", { name: e.name }))) return;
    try { await post("/videogen/delete", { id: e.id }); await loadCatalog(); msg(T("mlx_removed", { name: e.name })); if (typeof refreshFree === "function") refreshFree(); }
    catch (x) { if (!isSession(x)) msg(errText(x), true); await loadCatalog(); }
  }

  // ---------- polling
  async function loadCatalog() {
    try { CAT = await (await api("/videogen/catalog")).json(); CAT.entries = Array.isArray(CAT.entries) ? CAT.entries.map(adapt) : []; }
    catch (x) { if (isSession(x)) return; if (!CAT) CAT = { ready: false, entries: [] }; msg(T("vid_load_error", { reason: errText(x) }), true); }
    renderModels(false); paintTexts();
  }
  function visible() { return !!root && !!root.parentNode && !root.hidden; }
  async function tick() {
    timer = 0;
    try {
      if (visible()) {
        ticks++;
        const dls = downloads(); let finished = false;
        for (const [id, p] of Object.entries(dls)) { if (id.startsWith("videogen:") && DL_SEEN[id] === "running" && p.state !== "running") finished = true; DL_SEEN[id] = p.state; }
        if (finished || !CAT || ticks % CATALOG_EVERY === 0) await loadCatalog();
        progressTick();
      }
    } catch (e) { /* the next tick tries again */ }
    timer = setTimeout(tick, TICK_MS);
  }

  // ---------- start
  async function init() {
    root = document.getElementById("mp-vid");
    if (!root) return;
    build();
    await loadCatalog();
    timer = setTimeout(tick, TICK_MS);
  }
  // a language change: the texts come from t(), so they are painted again
  window.vidRelang = function () {
    if (!root || !P.list) return;
    paintTexts(); renderModels(true);
  };
  window.vidInit = init;
  init().catch(() => {});
})();
