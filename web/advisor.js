// "Tell me what you want to do" (ROADMAP item 65): the dialog of the Models screen. The person writes the task (the task buttons are optional), the
// server matches the words against the catalog and keeps what fits this computer (POST /api/advisor, src/advisor.rs; no model, no network), and the
// dialog shows up to three suggestions with their reasons and the same Use / Download actions as the catalog cards. It never shows a model that is
// not in the catalog list of the page. Results go through announce(); everything is put in with text nodes (never HTML).
// Tests: tools/advisor.test.js.
(function () {
  const TASKS = ["chat", "docs", "img", "audio", "code", "translate"]; // the task buttons; labels are the flt_* texts of the catalog filter
  const Logic = {
    TASKS,
    // what is sent: null when there is nothing to ask
    body(text, pressed) {
      const tx = String(text || "").trim(), tasks = TASKS.filter((x) => pressed.has(x));
      return tx || tasks.length ? { text: tx, tasks } : null;
    },
    // the sentence above the results
    statusKey: (status) => "adv_st_" + (["ok", "general", "empty", "image", "video", "unsupported", "none_fits"].includes(status) ? status : "unsupported"),
    // only models of the catalog list the page holds, in the order of the answer
    known(answer, catalog) {
      return ((answer && answer.suggestions) || []).map((s) => ({ e: catalog.find((c) => c.id === s.id), reasons: s.reasons || [] })).filter((x) => x.e);
    },
    action(e, download) {
      if (e.installed) return e.translation && e.embedding ? "translate" : e.embedding ? "api" : "use"; // a64: a model that only translates opens its window
      return download && download.state === "running" ? "running" : "download";
    },
  };
  if (typeof module !== "undefined" && module.exports) module.exports = Logic;

  const dlg = typeof document !== "undefined" && document.getElementById("advdlg");
  if (!dlg) return;

  const pressed = new Set();
  let answer = null, seq = 0;

  function say(text) {
    $("adv-status").textContent = text;
    announce(text);
  }

  // close the dialog and go to the card of the model in the list (made visible whatever the filter says)
  function showCard(e) {
    dlg.close();
    mlxSub("gguf");
    if (!catShows(e)) catShowAll();
    tab("models");
    const card = $("cat-" + e.id);
    if (!card) return;
    const reduce = window.matchMedia && matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({ block: "center", behavior: reduce ? "auto" : "smooth" });
    card.classList.add("cat-hl"); setTimeout(() => card.classList.remove("cat-hl"), 3000);
    card.focus({ preventScroll: true });
  }

  function actionNode(e, about) {
    const what = Logic.action(e, DL[e.id]);
    if (what === "api") return h("code", {}, e.decision ? "/v1/systemone" : e.rerank ? "/v1/rerank" : "/v1/embeddings");
    if (what === "translate") return h("button", { type: "button", class: "btn sm", "aria-describedby": about, onclick: () => { dlg.close(); openTranslate(e.id); } }, t("tr_btn"));
    if (what === "running") return h("span", { class: "hint" }, t("adv_downloading"));
    if (what === "use") {
      return h("button", { type: "button", class: "btn sm", "aria-describedby": about, onclick: async (ev) => {
        try { await useModel(e.file, ev.currentTarget); dlg.close(); } catch (x) { say(tm(x.message)); }
      } }, t("cat_use"));
    }
    return h("button", { type: "button", class: "btn sm", "aria-describedby": about, onclick: async () => {
      try {
        await post("/catalog/download", { id: e.id });
        showCard(e); // the card shows the progress and the cancel button
        pollDownloads();
      } catch (x) { say(tm(x.message)); }
    } }, t("cat_dl"));
  }

  function card(x) {
    const e = x.e, about = "adv-name-" + e.id;
    return h("div", { class: "card" },
      h("h3", { id: about, class: "adv-name" }, e.name),
      h("ul", { class: "adv-why" }, x.reasons.map((r) => h("li", {}, t("adv_r_" + r)))),
      h("div", { class: "hint" }, modelText(e, "desc") || e.desc),
      fitBlock(e.fit, "adv:" + e.id),
      h("div", { class: "hint" }, fmtGB(e.size) + " · " + t("cat_ram") + " " + e.min_ram_gb + " GB"),
      h("div", { class: "row" }, actionNode(e, about),
        h("button", { type: "button", class: "btn sec sm", "aria-describedby": about, onclick: () => showCard(e) }, t("adv_show"))));
  }

  function render() {
    const out = $("adv-results");
    if (!answer) { out.replaceChildren(); $("adv-status").textContent = ""; return ""; }
    const list = Logic.known(answer, CATALOG);
    let text = t(Logic.statusKey(answer.status));
    if (list.length) text += " " + fmt(t("adv_found"), { n: list.length, names: list.map((x) => x.e.name).join(", ") });
    if (answer.stated_gb && (list.length || answer.status === "none_fits")) text += " " + fmt(t("adv_stated"), { gb: answer.stated_gb });
    const nodes = list.map(card);
    if (answer.status === "image" || answer.status === "video") {
      const to = answer.status === "image" ? "img" : "vid";
      nodes.push(h("button", { type: "button", class: "btn sm", onclick: () => { dlg.close(); tab(to); } }, t("adv_go_" + answer.status)));
    }
    out.replaceChildren(...nodes);
    $("adv-status").textContent = text;
    return text;
  }

  async function ask() {
    const body = Logic.body($("adv-text").value, pressed), mine = ++seq;
    if (!body) { answer = null; render(); say(t("adv_st_empty")); $("adv-text").focus(); return; }
    say(t("adv_busy"));
    try {
      if (!CATALOG.length) await loadCatalog();
      const got = await (await post("/advisor", body)).json();
      if (mine !== seq) return; // a newer question is on its way
      answer = got;
      announce(render());
    } catch (x) {
      if (mine !== seq) return;
      answer = null; render(); say(tm(x.message));
    }
  }

  for (const b of $("adv-tasks").querySelectorAll("button")) {
    b.onclick = () => {
      const id = b.getAttribute("data-task");
      if (!pressed.delete(id)) pressed.add(id);
      b.setAttribute("aria-pressed", String(pressed.has(id)));
    };
  }
  const advOpen = $("adv-open"); // null while the button is hidden in index.html (ROADMAP item 107)
  if (advOpen) advOpen.onclick = () => {
    dlg.showModal();
    render(); // the last answer, in the current language and with the current downloads
    dlg.scrollTop = 0;
    $("adv-text").focus();
  };
  $("adv-close").onclick = () => dlg.close(); // Escape closes it too (a modal dialog); the focus goes back to the button that opened it
  $("adv-form").onsubmit = (ev) => { ev.preventDefault(); ask(); };
  $("adv-text").onkeydown = (ev) => { if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); ask(); } };
})();

// Search by model name on the Models screen: one input in the same place above every tab (GGUF, MLX, float, images, video, audio),
// with an X that brings the whole list back. The "Tell me what you want to do" button sits in the same row and shows only on the GGUF tab.
// The filter only hides cards (class msearch-off); the lists are redrawn by other scripts, so it is applied again after each redraw.
// Tests: tools/modelsearch.test.js. (Lives in advisor.js so that it needs no new route: it shares the row with the advisor button.)
(function () {
  "use strict";
  const TABS = [
    { tab: "mt-gguf", panel: "mp-gguf", items: "#catalog > .card" },
    { tab: "mt-mlx", panel: "mp-mlx", items: "#mlx-list > li" },
    { tab: "mt-st", panel: "mp-st", items: "#st-list > li" },
    { tab: "mt-img", panel: "mp-img", items: 'li[id^="img-m-"]' },
    { tab: "mt-vid", panel: "mp-vid", items: 'li[id^="vid-m-"]' },
    { tab: "mt-aud", panel: "mp-aud", items: 'li[id^="aud-m-"]' },
  ];
  // lower case, no accents, so "gemma" finds "Gemma" and "mistral" finds "Mistr\u00e2l"
  const norm = (s) => String(s || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  // a card matches when every word typed is inside its title (the name of the model, not the description)
  function matches(title, query) {
    const words = norm(query).split(/\s+/).filter(Boolean);
    const hay = norm(title);
    return words.every((w) => hay.includes(w));
  }
  function titleOf(card) {
    const s = card.querySelector(".cat-title strong") || card.querySelector("strong") || card.querySelector("h3,h4");
    return (s || card).textContent || "";
  }
  if (typeof module !== "undefined" && module.exports) module.exports.Search = { matches, norm, TABS };
  if (typeof document === "undefined") return;

  const $ = (id) => document.getElementById(id);
  const queries = {};   // the text typed on each tab
  let current = "mp-gguf";
  let busy = false;

  function currentTab() {
    for (const x of TABS) { const b = $(x.tab); if (b && b.getAttribute("aria-selected") === "true") return x; }
    return TABS[0];
  }
  function apply() {
    if (busy) return;
    busy = true;
    try {
      const x = currentTab();
      const q = queries[x.panel] || "";
      const panel = $(x.panel);
      let shown = 0, total = 0;
      if (panel) for (const c of panel.querySelectorAll(x.items)) {
        total++;
        const ok = !q.trim() || matches(titleOf(c), q);
        c.classList.toggle("msearch-off", !ok);
        if (ok) shown++;
      }
      const none = $("msearch-none");
      if (none) none.hidden = !(q.trim() && total > 0 && shown === 0);
      const clr = $("msearch-clear");
      if (clr) clr.hidden = !q;
    } finally { busy = false; }
  }
  function onTab() {
    const x = currentTab();
    if (x.panel !== current) {
      current = x.panel;
      const inp = $("msearch");
      if (inp) inp.value = queries[current] || "";
    }
    const adv = $("adv-open");
    if (adv) adv.hidden = x.panel !== "mp-gguf";
    apply();
  }
  function init() {
    const inp = $("msearch");
    if (!inp || typeof inp.addEventListener !== "function") return;   // not the real page (the advisor tests use a stand-in)
    inp.addEventListener("input", () => { queries[current] = inp.value; apply(); });
    inp.addEventListener("keydown", (e) => { if (e.key === "Escape" && inp.value) { e.preventDefault(); clearIt(); } });
    const clr = $("msearch-clear");
    if (clr) clr.addEventListener("click", clearIt);
    function clearIt() { inp.value = ""; queries[current] = ""; apply(); inp.focus(); }
    if (typeof MutationObserver === "function") {
      // a list redrawn by its own script loses the hidden marks: apply the filter again (only child changes are watched, so the marks do not loop)
      const redraw = new MutationObserver(() => apply());
      for (const x of TABS) { const p = $(x.panel); if (p) redraw.observe(p, { childList: true, subtree: true }); }
      const tabs = new MutationObserver(onTab);
      for (const x of TABS) { const b = $(x.tab); if (b) tabs.observe(b, { attributes: true, attributeFilter: ["aria-selected"] }); }
    }
    onTab();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
