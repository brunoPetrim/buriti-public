// Run log window (spec docs/specs/run-log.md): a wide dialog, opened from a button at the top right of the Settings screen, with the history of
// runs on this computer (chat, code, command line, pictures, video, transcription, embeddings, rerank). One line per run: the model, the
// machine and the speed. NEVER the content: the server stores no prompt, answer, file name or path, and this window shows only what
// GET /api/runlog returns. Off by default; the switch below saves the setting run_log. Nothing leaves the computer.
// Routes used: GET /api/runlog, POST /api/runlog/clear and the settings route (field run_log). Owner only (a device of the private network
// gets the usual refusal and sees the error line).
// The table is rewritten only on open, on Refresh, on Load more, after a delete, after the switch and when a filter or the language changes
// (never on a timer), so the keyboard focus is kept and the screen reader hears nothing by itself.
// The logic is in createLog(io) (no DOM, everything injected) and in the pure helpers; the DOM part at the end is the glue.
// Tests: tools/runlog-screen.test.js.
(function () {
  "use strict";
  // the four values of the delete combo; the SAME words as the route POST /api/runlog/clear
  const RANGES = ["24h", "week", "month", "all"];
  const RANGE_SECS = { "24h": 86400, week: 7 * 86400, month: 30 * 86400 };
  const PAGE = 200;
  const SOURCES = ["chat", "code", "cli", "network"];
  const KINDS = ["text", "image", "video", "transcribe", "embed", "rerank"];
  const OUTCOMES = ["ok", "cancelled", "error"];

  function fmt(s, v) { return String(s).replace(/\{(\w+)\}/g, (m, k) => (k in v ? String(v[k]) : m)); }
  const isNum = (x) => typeof x === "number" && isFinite(x);
  function num(n, lang, digits) { return isNum(n) ? n.toLocaleString(lang, { maximumFractionDigits: digits === undefined ? 1 : digits }) : "-"; }
  // a duration in milliseconds: "-" when unknown (never shown as zero), ms under a second, seconds above
  function dur(ms, lang) {
    if (!isNum(ms)) return "-";
    return ms < 1000 ? num(ms, lang, 0) + " ms" : num(ms / 1000, lang, 1) + " s";
  }
  function when(ts, lang) { return isNum(ts) ? new Date(ts * 1000).toLocaleString(lang) : "-"; }
  function size(bytes, lang) {
    if (!isNum(bytes)) return "-";
    if (bytes < 1024) return num(bytes, lang, 0) + " B";
    if (bytes < 1048576) return num(bytes / 1024, lang, 1) + " KB";
    return num(bytes / 1048576, lang, 1) + " MB";
  }

  // ---------- pure logic
  // the path of the read route; `before` pages backwards by time (the oldest time already loaded, plus one second, so that runs of the same
  // second are never skipped; the duplicates that come back are removed by key)
  function readPath(oldestTs) {
    return "/runlog?limit=" + PAGE + (isNum(oldestTs) ? "&before=" + (Math.floor(oldestTs) + 1) : "");
  }
  const keyOf = (e) => JSON.stringify(e);
  function mergeEntries(have, add) {
    const seen = new Set(have.map(keyOf)), out = have.slice();
    for (const e of add || []) { const k = keyOf(e); if (!seen.has(k)) { seen.add(k); out.push(e); } }
    return out;
  }
  // filters: exact source/kind/outcome ("" = any); text = part of the file name or of the catalog id, any case
  function filterEntries(entries, f) {
    const x = String((f && f.text) || "").trim().toLowerCase();
    return (entries || []).filter((e) =>
      (!f || !f.source || e.source === f.source) && (!f || !f.kind || e.kind === f.kind) && (!f || !f.outcome || e.outcome === f.outcome) &&
      (!x || String(e.model || "").toLowerCase().includes(x) || String(e.model_id || "").toLowerCase().includes(x)));
  }
  function median(values) {
    const a = (values || []).filter(isNum).sort((p, q) => p - q);
    if (!a.length) return null;
    const n = a.length;
    return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  }
  // tokens per second, oldest first (for the little line)
  function tpsSeries(rows) { return rows.slice().reverse().map((e) => e.tps).filter(isNum); }
  // "x,y x,y ..." for an SVG polyline in a w*h box (empty when there are fewer than two figures)
  function sparkPoints(values, w, h) {
    if (!values || values.length < 2) return "";
    const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
    return values.map((v, i) => (Math.round((i / (values.length - 1)) * w * 10) / 10) + "," + (Math.round((h - 2 - ((v - lo) / span) * (h - 4)) * 10) / 10)).join(" ");
  }
  // how many entries a delete would remove, from the rows the page holds
  function countFor(range, entries, nowSec) {
    if (range === "all") return entries.length;
    const cut = nowSec - RANGE_SECS[range];
    return entries.filter((e) => isNum(e.ts) && e.ts > cut).length;
  }
  // the text of the confirm dialog; null when there is nothing to ask (nothing loaded in the period and nothing more to load)
  function confirmText(range, n, more, t) {
    if (range === "all") return t("rl_confirm_all");
    if (n === 0 && !more) return null;
    return fmt(t(more ? "rl_confirm_atleast" : "rl_confirm_n"), { n, range: t("rl_rng_" + range) });
  }
  // the machine snapshot as lines of words (only what is known)
  function machineLines(m, t, lang) {
    if (!m || typeof m !== "object") return [];
    const out = [];
    if (isNum(m.ram_used_mb) && isNum(m.ram_total_mb)) out.push(fmt(t("rl_det_ram"), { used: num(m.ram_used_mb, lang, 0), total: num(m.ram_total_mb, lang, 0), free: num(m.ram_free_mb, lang, 0) }));
    if (isNum(m.swap_used_mb)) out.push(fmt(t("rl_det_swap"), { mb: num(m.swap_used_mb, lang, 0) }));
    if (isNum(m.cpu_load_pct)) out.push(fmt(t(isNum(m.cpu_mhz) ? "rl_det_cpu_mhz" : "rl_det_cpu"), { load: num(m.cpu_load_pct, lang, 0), mhz: num(m.cpu_mhz, lang, 0) }));
    if (isNum(m.app_rss_mb)) out.push(fmt(t("rl_det_app"), { mb: num(m.app_rss_mb, lang, 0) }));
    out.push(fmt(t("rl_det_power"), { p: t(m.on_battery === true ? "rl_power_battery" : m.on_battery === false ? "rl_power_mains" : "rl_power_unknown") }));
    return out;
  }
  // every other line of the detail (numbers and fixed words only)
  function runLines(e, t, lang) {
    const out = [];
    if (e.model_id) out.push(fmt(t("rl_det_id"), { id: e.model_id }));
    if (e.route) out.push(fmt(t("rl_det_route"), { route: e.route }));
    if (isNum(e.ctx)) out.push(fmt(t("rl_det_ctx"), { n: num(e.ctx, lang, 0) }));
    if (e.error_code) out.push(fmt(t("rl_det_error"), { code: e.error_code }));
    if (e.extra && typeof e.extra === "object") {
      const parts = Object.keys(e.extra).filter((k) => isNum(e.extra[k])).map((k) => k + " " + num(e.extra[k], lang, 2));
      if (parts.length) out.push(fmt(t("rl_det_extra"), { list: parts.join(", ") }));
    }
    return out.concat(machineLines(e.machine, t, lang));
  }
  const word = (prefix, list, v, t) => (list.includes(v) ? t(prefix + v) : String(v == null ? "-" : v));
  // the cells of one row (strings)
  function cells(e, t, lang) {
    return [
      when(e.ts, lang), word("rl_src_", SOURCES, e.source, t), word("rl_kind_", KINDS, e.kind, t), String(e.model || "-"), String(e.engine || "-"), String(e.processor || "-"),
      num(e.prompt_tokens, lang, 0) + " / " + num(e.output_tokens, lang, 0), dur(e.first_ms, lang), num(e.tps, lang, 1), dur(e.total_ms, lang), word("rl_out_", OUTCOMES, e.outcome, t),
    ];
  }
  const COLS = ["time", "source", "kind", "model", "engine", "processor", "tokens", "first", "tps", "total", "result", "copy"];
  // the last column holds the copy button of the row; the first eleven are the values of cells()

  // The table. h = element builder, t = translator. A row has a button (the time) that opens its detail row; opening or closing only flips
  // `hidden` and aria-expanded, nothing is rebuilt.
  function renderTable(rows, h, t, lang, opts) {
    const o = opts || {};
    // the copy column has no visible title (the button says what it does); a screen reader still gets one
    const head = h("tr", {}, ...COLS.map((c) => h("th", { scope: "col" }, c === "copy" ? h("span", { class: "sr" }, t("rl_col_copy")) : t("rl_col_" + c))));
    let n = 0;
    const body = [];
    for (const e of rows) {
      const c = cells(e, t, lang), id = "rl-d-" + n++;
      const lines = runLines(e, t, lang);
      const detail = h("tr", { id, hidden: "" }, h("td", { colspan: String(COLS.length) }, h("ul", { class: "rl-detail" }, ...lines.map((l) => h("li", {}, l)))));
      const btn = h("button", { type: "button", class: "btn sec sm rl-row", "aria-expanded": "false", "aria-controls": id, "aria-label": fmt(t("rl_row_label"), { time: c[0], model: c[3] }) }, c[0]);
      btn.onclick = () => {
        const open = btn.getAttribute("aria-expanded") === "true";
        btn.setAttribute("aria-expanded", open ? "false" : "true");
        detail.hidden = open;
      };
      // one icon button per row: copies this run alone as JSON (the same object the window holds, never more)
      const tip = t("rl_copy_row");
      const cp = h("button", { type: "button", class: "btn sec sm rl-copy1", "data-rl-tip": tip, "aria-label": fmt(t("rl_copy_row_label"), { time: c[0], model: c[3] }) }, o.icon ? o.icon() : null);
      cp.onclick = () => { if (o.copy) o.copy(e); };
      body.push(h("tr", { class: e.outcome === "error" ? "rl-err" : "" }, h("td", {}, btn), ...c.slice(1).map((x, i) => h("td", i === 2 ? { title: e.model_id || "" } : {}, x)), h("td", {}, cp)), detail);
    }
    return h("table", { class: "rl-table" }, h("caption", { class: "sr" }, t("rl_caption")), h("thead", {}, head), h("tbody", {}, ...body));
  }

  // The window's logic. io: { api(path, opts) -> Response-like with json(), post(path, body), putSetting(on), t, announce, confirm(text), now() -> seconds, copy(text) }
  function createLog(io) {
    const S = { enabled: false, entries: [], more: false, loaded: false, err: "", dropped: 0, writeErrors: 0, bytes: 0, filters: { source: "", kind: "", outcome: "", text: "" }, busy: false };
    async function load(append) {
      if (S.busy) return false;
      S.busy = true;
      try {
        const oldest = append && S.entries.length ? Math.min(...S.entries.map((e) => e.ts).filter(isNum)) : undefined;
        const j = await (await io.api(readPath(oldest))).json();
        S.enabled = !!j.enabled;
        S.entries = append ? mergeEntries(S.entries, j.entries) : (Array.isArray(j.entries) ? j.entries.slice() : []);
        S.more = !!j.more; S.dropped = Number(j.dropped) || 0; S.writeErrors = Number(j.write_errors) || 0; S.bytes = Number(j.total_files_bytes) || 0;
        S.err = ""; S.loaded = true;
        return true;
      } catch (e) {
        S.err = io.t("rl_error"); S.loaded = true;
        return false;
      } finally { S.busy = false; }
    }
    async function setEnabled(on) {
      try { await io.putSetting(!!on); } catch (e) { S.err = io.t("rl_error"); io.announce(S.err); return false; }
      S.enabled = !!on;
      io.announce(io.t(on ? "rl_on_announce" : "rl_off_announce"));
      await load(false);
      return true;
    }
    // the delete: asks first; returns the number removed or null when nothing was done
    async function clear(range) {
      if (!RANGES.includes(range)) return null;
      const text = confirmText(range, countFor(range, S.entries, io.now()), S.more, io.t);
      if (text === null) { io.announce(fmt(io.t("rl_deleted"), { n: 0 })); return 0; }
      if (!io.confirm(text)) return null;
      let removed;
      try { removed = Number((await (await io.post("/runlog/clear", { range })).json()).removed) || 0; } catch (e) { S.err = io.t("rl_error"); io.announce(S.err); return null; }
      io.announce(fmt(io.t("rl_deleted"), { n: removed }));
      await load(false);
      return removed;
    }
    function rows() { return filterEntries(S.entries, S.filters); }
    // what to show: the empty state key (or ""), the rows, the median line
    function view() {
      const r = rows();
      let empty = "";
      if (!r.length) empty = !S.entries.length ? (S.enabled ? "rl_empty_on" : "rl_empty_off") : "rl_empty_filter";
      const med = median(r.map((e) => e.tps));
      return { rows: r, empty, median: med, series: tpsSeries(r) };
    }
    async function copyJson() {
      const r = rows();
      await io.copy(JSON.stringify(r, null, 2));
      const msg = fmt(io.t("rl_copied"), { n: r.length });
      io.announce(msg);
      if (io.toast) io.toast(msg);
      return r.length;
    }
    // one run alone, as JSON (pretty printed, the object as the server sent it)
    async function copyOne(e) {
      await io.copy(JSON.stringify(e, null, 2));
      io.announce(io.t("rl_copied_one"));
      if (io.toast) io.toast(io.t("rl_copied_one"));
    }
    return { S, load, setEnabled, clear, view, rows, copyJson, copyOne };
  }

  const lib = { RANGES, RANGE_SECS, SOURCES, KINDS, OUTCOMES, COLS, PAGE, fmt, dur, num, size, readPath, mergeEntries, filterEntries, median, tpsSeries, sparkPoints, countFor, confirmText, machineLines, runLines, cells, renderTable, createLog };
  if (typeof module !== "undefined" && module.exports) { module.exports = lib; return; }

  // ---------- the window (browser only; everything is put in with text nodes, never HTML)
  if (typeof document === "undefined" || typeof $ === "undefined" || !$("rldlg")) return;
  const dlg = $("rldlg"), opener = $("rl-open");
  const io = {
    api, post, t, announce,
    putSetting: async (on) => {
      await api("/settings", { method: "PUT", body: JSON.stringify({ ...(typeof SETTINGS === "object" && SETTINGS ? SETTINGS : {}), run_log: on }) });
      if (typeof SETTINGS === "object" && SETTINGS) SETTINGS.run_log = on;
    },
    toast: (m) => showToast(m),
    confirm: (m) => window.confirm(m),
    now: () => Math.floor(Date.now() / 1000),
    copy: async (text) => {
      try { await navigator.clipboard.writeText(text); } catch (e) {
        const ta = document.createElement("textarea"); ta.value = text; ta.style.cssText = "position:fixed;opacity:0"; dlg.appendChild(ta); ta.select();
        try { document.execCommand("copy"); } catch (x) { /* the text is not lost: the user can export again */ }
        ta.remove();
      }
    },
  };
  // a toast inside the dialog (an element outside a modal dialog would be under its backdrop); visual only, announce() is what screen readers get
  let toastTimer = 0;
  function showToast(m) {
    const el = $("rl-toast");
    el.textContent = m; el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 2200);
  }
  // one bubble, the same look as the tooltips of the top menu (.tipbox .tip); fixed, because the table region scrolls and would clip a bubble inside it
  const tip = $("rl-tip");
  function hideTip() { tip.hidden = true; }
  function showTip(b) {
    tip.textContent = b.getAttribute("data-rl-tip") || ""; tip.hidden = false;
    const r = b.getBoundingClientRect(), w = tip.offsetWidth, hh = tip.offsetHeight;
    let top = r.top - hh - 8; if (top < 8) top = r.bottom + 8;
    const left = Math.max(8, Math.min(r.right - w, window.innerWidth - w - 8));
    tip.style.top = top + "px"; tip.style.left = left + "px";
  }
  const tbl = $("rl-table");
  tbl.addEventListener("pointerover", (e) => { const b = e.target.closest && e.target.closest(".rl-copy1"); if (b) showTip(b); });
  tbl.addEventListener("pointerout", (e) => { if (e.target.closest && e.target.closest(".rl-copy1")) hideTip(); });
  tbl.addEventListener("focusin", (e) => { const b = e.target.closest && e.target.closest(".rl-copy1"); if (b) showTip(b); });
  tbl.addEventListener("focusout", hideTip);
  tbl.addEventListener("click", hideTip);
  $("rl-tablewrap").addEventListener("scroll", hideTip);
  dlg.addEventListener("close", () => { hideTip(); $("rl-toast").hidden = true; });
  const L = createLog(io);

  function paint() {
    const v = L.view(), S = L.S;
    $("rl-sw").checked = S.enabled;
    $("rl-empty").textContent = v.empty ? t(v.empty) : "";
    $("rl-empty").hidden = !v.empty;
    $("rl-tablewrap").hidden = !v.rows.length;
    $("rl-table").replaceChildren(v.rows.length ? renderTable(v.rows, h, t, LANG, { icon: () => ico("copy", 16), copy: (e) => L.copyOne(e).catch(() => announce(t("rl_error"))) }) : "");
    $("rl-median").textContent = v.rows.length ? (v.median === null ? t("rl_median_none") : fmt(t("rl_median"), { n: v.rows.length, v: num(v.median, LANG, 1) })) : "";
    const pts = sparkPoints(v.series, 120, 24), sp = $("rl-spark");
    sp.replaceChildren();
    if (pts) {
      const pl = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
      pl.setAttribute("points", pts); pl.setAttribute("fill", "none"); pl.setAttribute("stroke", "currentColor"); pl.setAttribute("stroke-width", "1.5");
      sp.appendChild(pl);
    }
    sp.style.display = pts ? "" : "none";
    $("rl-more").hidden = !S.more;
    const notes = [];
    if (S.dropped) notes.push(fmt(t("rl_dropped"), { n: S.dropped }));
    if (S.writeErrors) notes.push(fmt(t("rl_write_errors"), { n: S.writeErrors }));
    if (S.bytes) notes.push(fmt(t("rl_size"), { size: size(S.bytes, LANG) }));
    $("rl-notes").textContent = notes.join(" ");
    $("rl-err").textContent = S.err; $("rl-err").hidden = !S.err;
    $("rl-copy").disabled = !v.rows.length;
  }
  async function refresh(append, say) {
    $("rl-refresh").disabled = true;
    await L.load(append);
    $("rl-refresh").disabled = false;
    paint();
    if (say) announce(L.S.err || fmt(t("rl_loaded"), { n: L.view().rows.length }));
  }
  opener.onclick = async () => { dlg.showModal(); $("rl-title").focus(); await refresh(false, true); };
  dlg.addEventListener("close", () => { if (opener.isConnected) opener.focus(); });
  $("rl-refresh").onclick = () => refresh(false, true);
  $("rl-more").onclick = () => refresh(true, true);
  $("rl-sw").onchange = async () => { await L.setEnabled($("rl-sw").checked); paint(); };
  for (const [id, key] of [["rl-f-source", "source"], ["rl-f-kind", "kind"], ["rl-f-outcome", "outcome"]]) {
    $(id).onchange = () => { L.S.filters[key] = $(id).value; paint(); announce(fmt(t("rl_loaded"), { n: L.view().rows.length })); };
  }
  $("rl-f-text").oninput = () => { L.S.filters.text = $("rl-f-text").value; paint(); };
  $("rl-close").onclick = () => dlg.close();
  $("rl-copy").onclick = () => L.copyJson().catch(() => announce(t("rl_error")));
  $("rl-del").onclick = async () => { await L.clear($("rl-range").value); paint(); };
  const lang = $("lang");
  if (lang) lang.addEventListener("change", () => { if (dlg.open) paint(); });
})();
