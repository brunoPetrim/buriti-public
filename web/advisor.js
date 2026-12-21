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
      if (e.installed) return e.embedding ? "api" : "use";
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
    if (!catShows(e)) { CAT_USES.forEach((u) => catOn.add(u)); renderCatalog(); }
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
    if (what === "api") return h("code", {}, e.rerank ? "/v1/rerank" : "/v1/embeddings");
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
  $("adv-open").onclick = () => {
    dlg.showModal();
    render(); // the last answer, in the current language and with the current downloads
    dlg.scrollTop = 0;
    $("adv-text").focus();
  };
  $("adv-close").onclick = () => dlg.close(); // Escape closes it too (a modal dialog); the focus goes back to the button that opened it
  $("adv-form").onsubmit = (ev) => { ev.preventDefault(); ask(); };
  $("adv-text").onkeydown = (ev) => { if (ev.key === "Enter" && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); ask(); } };
})();
