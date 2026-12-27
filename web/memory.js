// "Memory of this conversation" (A55 DS-1) and "Which experts answered" (A55 DS-6): a read-only panel under the messages of the Chat screen
// (`<details id="mem-box">`), plus the links of the Help section "How a DeepSeek model works" (`data-goto`).
//
// DS-1: GET /api/memory/conversation answers how many bytes the attention cache of the model set in Settings takes for the context size
//   (split by kind of layer) and how many a plain multi-head cache would take; this file only shows them. It explains the numbers: it is not a
//   speed test and it says nothing about speed.
// DS-6: GET and POST /api/memory/experts (owner only): a switch (off by default, free when off) and, per mixture-of-experts layer, how many
//   words each expert received in the last answer. Only the own engine counts; the box is hidden for any other model.
// Nothing is fetched until the box is opened; it refreshes when opened, on the Refresh button and when an answer ends (the Stop button hides).
// Accessibility: native <details>, a real checkbox with a label, buttons, results as text and a table (the bars are aria-hidden), the summary is
// announced only after a press of Refresh (never on an automatic refresh), and the page is built with h() and textContent only.
// The English texts below are the fallback until the translations arrive (t() answers with the key when a text is missing).
(function () {
  "use strict";

  const EN = {
    mem_title: "Memory of this conversation",
    mem_intro: "How much memory the attention cache of the model takes for the context size set in Settings, and what a plain multi-head cache would take. This explains the numbers; it is not a speed test.",
    mem_summary: "For {ctx} tokens of context the cache of this model takes {total}.",
    mem_plain: "A plain multi-head cache (every layer keeps keys and values of every head) would take {plain}.",
    mem_smaller: "That is {x} times smaller.",
    mem_larger: "That is {x} times larger than the plain figure (this model also keeps other state).",
    mem_same: "About the same size.",
    mem_row: "{kind}: {bytes} ({pct}%)",
    mem_k_latent: "Compressed cache (MLA)",
    mem_k_full: "Attention cache",
    mem_k_window: "Sliding-window layers",
    mem_k_state: "Recurrent state",
    mem_k_buffers: "Working buffers",
    mem_bar_this: "This model",
    mem_bar_plain: "Plain multi-head cache",
    mem_q8: "The cache is stored in 8 bits (Settings).",
    mem_q8_offer: "Stored in 8 bits it would take {q8}, with the same context. The answers become slightly approximate.",
    mem_q8_short: "This model is short of memory on this computer. Storing the cache in 8 bits would help: {q8} instead of {now}, with the same context. The answers become slightly approximate.",
    mem_q8_go: "Open this setting",
    mem_llama: "These numbers are for the llama.cpp engine, which stores the cache differently from the own engine.",
    mem_refresh: "Refresh",
    mem_refreshed: "Updated at {time}",
    mem_none: "No model is chosen in Settings, so there is nothing to show.",
    mem_unsupported: "The cache of this kind of model cannot be shown yet.",
    mem_failed: "The memory numbers could not be read.",
    mem_ex_title: "Which experts answered",
    mem_ex_on: "Count which experts answer (free when off)",
    mem_ex_hint: "Counts for the last answer: how many words each expert of each layer received. A well-balanced model spreads them evenly; an expert that is never picked is wasted size.",
    mem_ex_off: "The counter is off.",
    mem_ex_empty: "Nothing counted yet. Ask a question with the counter on.",
    mem_ex_row: "Layer {layer}: {tokens} words, the busiest expert ({busiest}) got {share}% of the picks (an even split is {even}%); {unused} of {n} experts were never picked.",
    mem_ex_th_layer: "Layer",
    mem_ex_th_tokens: "Words",
    mem_ex_th_busiest: "Busiest expert",
    mem_ex_th_share: "Its share of the picks",
    mem_ex_th_unused: "Never picked",
  };
  const tx = (k) => { const v = typeof t === "function" ? t(k) : k; return v && v !== k ? v : EN[k] || k; };
  const fill = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => (k in o ? o[k] : "{" + k + "}"));

  // ---- pure part (exported for tools/memory-panel.test.js)
  function fmtBytes(n) {
    if (!(n >= 0)) return "?";
    for (const [u, d] of [["GB", 1e9], ["MB", 1e6], ["KB", 1e3]]) {
      if (n >= d) { const v = n / d; return (v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : String(Math.round(v))) + " " + u; }
    }
    return n + " B";
  }
  const KIND_KEY = { latent: "mem_k_latent", full: "mem_k_full", window: "mem_k_window", state: "mem_k_state", buffers: "mem_k_buffers" };
  function ratio(d) { return d && d.plain > 0 && d.total > 0 ? d.plain / d.total : null; }
  function timesText(x) { return x >= 10 ? String(Math.round(x)) : x.toFixed(1); }
  function compareText(d) {
    const x = ratio(d);
    if (x == null) return "";
    if (x >= 1.05) return fill(tx("mem_smaller"), { x: timesText(x) });
    if (x <= 0.95) return fill(tx("mem_larger"), { x: timesText(1 / x) });
    return tx("mem_same");
  }
  function rowsModel(d) {
    const total = d.total || 0;
    return (d.rows || []).map((r) => ({ kind: r.kind, label: tx(KIND_KEY[r.kind] || "mem_k_full"), bytes: r.bytes, pct: total > 0 ? Math.round((100 * r.bytes) / total) : 0 }));
  }
  function summaryText(d) {
    const parts = [fill(tx("mem_summary"), { ctx: String(d.ctx), total: fmtBytes(d.total) })];
    if (d.plain > 0) parts.push(fill(tx("mem_plain"), { plain: fmtBytes(d.plain) }), compareText(d));
    return parts.filter(Boolean).join(" ");
  }
  // the 8-bit cache, when it is off and would work here (the server decides both); "" = nothing to say
  function offerText(d) {
    if (!d || !d.q8 || !(d.q8.bytes > 0)) return "";
    return fill(tx(d.q8.short ? "mem_q8_short" : "mem_q8_offer"), { q8: fmtBytes(d.q8.bytes), now: fmtBytes(d.total) });
  }
  // one line of numbers of one layer: the busiest expert, its share of the picks, the experts never picked
  function expertStats(layer) {
    const c = layer.counts || [], n = c.length, picks = c.reduce((a, b) => a + b, 0);
    const max = n ? Math.max(...c) : 0;
    return { layer: layer.layer, tokens: layer.tokens, n, picks, busiest: c.indexOf(max), share: picks ? (100 * max) / picks : 0, even: n ? 100 / n : 0, unused: c.filter((x) => x === 0).length, max };
  }
  function expertText(s) {
    return fill(tx("mem_ex_row"), { layer: String(s.layer), tokens: String(s.tokens), busiest: String(s.busiest), share: s.share.toFixed(0), even: s.even.toFixed(0), unused: String(s.unused), n: String(s.n) });
  }

  const pure = { fmtBytes, ratio, compareText, rowsModel, summaryText, offerText, expertStats, expertText, EN };
  if (typeof module !== "undefined" && module.exports) { module.exports = pure; }
  if (typeof document === "undefined" || typeof window === "undefined") return;
  window.memoryPanelPure = pure;

  // ---- the page
  const bar = (pct, label) => h("div", { class: "mem-bar", "aria-hidden": "true", style: "height:8px;margin:2px 0 6px;background:var(--line);border-radius:4px;overflow:hidden" },
    h("span", { title: label, style: "display:block;height:100%;width:" + Math.max(1, Math.min(100, pct)) + "%;background:var(--accent)" }));

  function renderMain(d) {
    const out = $("mem-main");
    out.textContent = "";
    $("mem-q8-go").hidden = true;
    if (!d || !d.available) {
      out.append(h("p", { class: "hint" }, tx(d && d.reason === "no_model" ? "mem_none" : d && d.reason === "unsupported" ? "mem_unsupported" : "mem_failed")));
      return;
    }
    out.append(h("p", { class: "mem-sum" }, summaryText(d)));
    const top = Math.max(d.total, d.plain || 0, 1);
    out.append(h("div", { class: "mem-bars" },
      h("div", {}, h("span", { class: "hint" }, tx("mem_bar_this") + ": " + fmtBytes(d.total)), bar((100 * d.total) / top, tx("mem_bar_this"))),
      d.plain > 0 ? h("div", {}, h("span", { class: "hint" }, tx("mem_bar_plain") + ": " + fmtBytes(d.plain)), bar((100 * d.plain) / top, tx("mem_bar_plain"))) : null));
    const rows = rowsModel(d);
    if (rows.length > 1 || (rows.length === 1 && rows[0].kind !== "full")) {
      out.append(h("ul", { class: "mem-rows" }, rows.map((r) => h("li", {}, fill(tx("mem_row"), { kind: r.label, bytes: fmtBytes(r.bytes), pct: String(r.pct) })))));
    }
    if (d.kv === "q8_0") out.append(h("p", { class: "hint" }, tx("mem_q8")));
    const offer = offerText(d);
    $("mem-q8-go").hidden = !offer;
    if (offer) out.append(h("p", d.q8.short ? {} : { class: "hint" }, offer));
    if (d.engine === "llama") out.append(h("p", { class: "hint" }, tx("mem_llama")));
  }

  function renderExperts(e) {
    const out = $("mem-ex-out");
    out.textContent = "";
    $("mem-ex-on").checked = !!e.on;
    if (!e.on) { out.append(h("p", { class: "hint" }, tx("mem_ex_off"))); return; }
    const layers = (e.layers || []).map(expertStats);
    if (!layers.length) { out.append(h("p", { class: "hint" }, tx("mem_ex_empty"))); return; }
    const th = (k) => h("th", { scope: "col" }, tx(k));
    out.append(h("table", { class: "mem-ex-table" },
      h("thead", {}, h("tr", {}, th("mem_ex_th_layer"), th("mem_ex_th_tokens"), th("mem_ex_th_busiest"), th("mem_ex_th_share"), th("mem_ex_th_unused"))),
      h("tbody", {}, layers.map((s) => h("tr", {}, h("td", {}, String(s.layer)), h("td", {}, String(s.tokens)), h("td", {}, String(s.busiest)), h("td", {}, s.share.toFixed(0) + "% (" + s.even.toFixed(0) + "%)"), h("td", {}, s.unused + " / " + s.n))))));
  }

  let busy = false, built = false;
  function build() {
    if (built) return;
    built = true;
    const body = $("mem-body");
    body.append(
      h("p", { class: "hint" }, tx("mem_intro")),
      h("div", { id: "mem-main" }),
      h("div", { class: "row" },
        h("button", { type: "button", class: "btn sec sm", id: "mem-q8-go", hidden: "", "data-goto": "cfg", "data-focus": "kvtype" }, tx("mem_q8_go")),
        h("button", { type: "button", class: "btn sec sm", id: "mem-refresh" }, tx("mem_refresh")),
        h("span", { class: "hint", id: "mem-when" })),
      h("div", { id: "mem-ex", hidden: "" },
        h("h3", {}, tx("mem_ex_title")),
        h("label", { class: "check" }, h("input", { type: "checkbox", id: "mem-ex-on" }), " ", h("span", {}, tx("mem_ex_on"))),
        h("p", { class: "hint" }, tx("mem_ex_hint")),
        h("div", { id: "mem-ex-out" })));
    $("mem-refresh").onclick = refreshClick;
    $("mem-ex-on").onchange = async () => {
      try { await post("/memory/experts", { on: $("mem-ex-on").checked, reset: true }); } catch (e) { /* the page keeps the old state; the next refresh shows the real one */ }
      refresh(false);
    };
  }

  // the answer comes in a few milliseconds and is often the same as before: without the spinner and the time a click looks like nothing happened
  async function refreshClick() {
    const b = $("mem-refresh");
    if (b.getAttribute("aria-busy") === "true") return;
    const sp = h("span", { class: "spin", "aria-hidden": "true" });
    b.setAttribute("aria-busy", "true"); b.prepend(sp);
    try {
      while (busy) await new Promise((r) => setTimeout(r, 50));
      await Promise.all([refresh(true), new Promise((r) => setTimeout(r, 450))]);
      $("mem-when").textContent = fill(tx("mem_refreshed"), { time: new Date().toLocaleTimeString() });
    } finally { sp.remove(); b.removeAttribute("aria-busy"); }
  }

  async function refresh(say) {
    if (busy) return;
    busy = true;
    try {
      build();
      let d = null;
      try { d = await (await api("/memory/conversation")).json(); } catch (e) { d = { available: false, reason: "failed" }; }
      renderMain(d);
      const ex = $("mem-ex");
      if (d && d.available && d.moe && d.engine === "native") {
        ex.hidden = false;
        try { renderExperts(await (await api("/memory/experts")).json()); } catch (e) { /* leave the old table */ }
      } else {
        ex.hidden = true;
      }
      if (say && typeof announce === "function") announce($("mem-main").textContent);
    } finally { busy = false; }
  }

  const box = $("mem-box");
  if (box) {
    // the title is set here so that the English fallback shows until the translations arrive
    const sum = box.querySelector("summary");
    if (sum && !sum.textContent) sum.textContent = tx("mem_title");
    box.addEventListener("toggle", () => { if (box.open) refresh(false); });
    const stop = $("stopgen");
    if (stop && typeof MutationObserver !== "undefined") {
      // the Stop button hides when an answer ends: the numbers of the finished answer are then read once
      new MutationObserver(() => { if (stop.hidden && box.open) refresh(false); }).observe(stop, { attributes: true, attributeFilter: ["hidden"] });
    }
  }

  // Help links: a button with data-goto="<screen>" goes there; data-open="<id>" opens that <details>; data-focus="<id>" puts the focus on a field
  document.addEventListener("click", (ev) => {
    const b = ev.target && ev.target.closest ? ev.target.closest("[data-goto]") : null;
    if (!b || typeof goTab !== "function") return;
    goTab(b.getAttribute("data-goto"));
    const open = b.getAttribute("data-open"), foc = b.getAttribute("data-focus");
    if (open && $(open)) { $(open).open = true; const s = $(open).querySelector("summary"); if (s) s.focus(); }
    else if (foc && $(foc)) $(foc).focus();
  });
})();
