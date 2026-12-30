// Hardware health (src/health/): a group inside the run log window (what the computer is, how it is now, what the system recorded, in plain
// words) and a card at the top of the page after a run that ended in the middle of a work. It says what was read, never what is wrong, and a
// value that a system does not give is shown as such with the reason. Nothing leaves the computer; the report is only copied.
// Routes: GET /api/health, GET /api/health/last, POST /api/health/recorder, /gentle and /dismiss. Owner only: on a device of the private
// network the card never appears.
// The group is painted when the window opens, on "Read again" and once more when the slow sources have answered; the controls are not rebuilt, so
// the keyboard focus stays. The logic is in the pure helpers and in createHealth(io); the end is the DOM part. Tests: tools/health-screen.test.js.
(function () {
  "use strict";
  // the unit of each number ("" = a plain number); a key that is not here is shown as it comes
  const UNIT = { cpu_load_pct: "%", cpu_mhz: "MHz", cpu_max_mhz: "MHz", cpu_limit_pct: "%", temp_c: "°C", mem_total_mb: "MB", mem_free_mb: "MB", swap_used_mb: "MB", mem_stall_pct: "%", app_mem_mb: "MB", disk_busy_pct: "%", disk_total_gb: "GB", disk_free_gb: "GB", gpu_load_pct: "%", gpu_temp_c: "°C", gpu_mem_used_mb: "MB", up_hours: "h" };
  const WORDS = ["nominal", "fair", "serious", "critical", "normal", "warning"]; // the grades of the system that have a translation
  const LAST = ["mem_free_mb", "cpu_load_pct", "cpu_mhz", "temp_c", "heat", "disk_busy_pct", "on_battery"]; // what the card shows of the last reading

  function fmt(s, v) { return String(s).replace(/\{(\w+)\}/g, (m, k) => (k in v ? String(v[k]) : m)); }
  const has = (t, k) => { const s = t(k); return !!s && s !== k; };
  function value(k, v, t, lang) {
    if (typeof v === "boolean") return t(v ? "hl_yes" : "hl_no");
    if (typeof v === "number") return v.toLocaleString(lang, { maximumFractionDigits: Math.abs(v) >= 100 ? 0 : 1 }) + (UNIT[k] ? " " + UNIT[k] : "");
    return WORDS.includes(v) ? t("hl_w_" + v) : String(v);
  }
  // one row of a table: { label, text, na }
  function row(prefix, x, t, lang) {
    const label = has(t, prefix + x.k) ? t(prefix + x.k) : x.k;
    if ("na" in x) return { label, text: fmt(t("hl_na"), { why: has(t, "hl_na_" + x.na) ? t("hl_na_" + x.na) : String(x.na) }), na: true };
    return { label, text: value(x.k, x.v, t, lang), na: false };
  }
  function finding(f, t) { return has(t, "hl_f_" + f.code) ? fmt(t("hl_f_" + f.code), { n: f.n }) : f.code; }
  // what the card says about a run that ended in the middle: a list of sentences
  function story(i, confirmed, t, lang) {
    const out = [];
    for (const w of i.work || []) {
      out.push(fmt(t("hl_card_was"), { stage: t("hl_s_" + w.stage), model: w.model || t("hl_card_model"), size: value("mem_total_mb", w.mb || 0, t, lang), threads: w.threads ? String(w.threads) : t("hl_all_threads") }));
    }
    if (confirmed === true) out.push(t("hl_card_sure"));
    if (confirmed === false) out.push(t("hl_card_not_sure"));
    const r = i.read || {}, facts = LAST.filter((k) => k in r).map((k) => t("hl_r_" + k) + ": " + value(k, r[k], t, lang));
    if (facts.length) out.push(fmt(t("hl_card_read"), { list: facts.join("; ") }));
    return out;
  }
  const title = (i, t) => t(i.kind === "restarted" ? "hl_card_restarted" : "hl_card_killed");
  const when = (at, lang) => new Date(at * 1000).toLocaleString(lang);

  function createHealth(io) {
    const S = { data: null, incident: null, confirmed: null, err: "" };
    async function load() {
      try { S.data = await (await io.api("/health")).json(); S.err = ""; return true; } catch (e) { S.err = io.t("hl_err"); return false; }
    }
    async function last() {
      try { const j = await (await io.api("/health/last")).json(); S.incident = j.incident || null; S.confirmed = j.confirmed; } catch (e) { S.incident = null; }
      return S.incident;
    }
    async function send(path, body, said) {
      let j;
      try { j = await (await io.post(path, body)).json(); } catch (e) { io.announce(io.t("hl_err")); return null; }
      io.announce(io.t(said(j)));
      return j;
    }
    const recorder = async (on) => { const j = await send("/health/recorder", { on: !!on }, () => (on ? "hl_rec_on" : "hl_rec_off")); if (j && S.data) S.data.on = j.on; return j; };
    const gentle = async (on, reload) => { const j = await send("/health/gentle", { on: !!on, reload: !!reload }, (r) => (!on ? "hl_gentle_off" : r.reloaded ? "hl_gentle_now" : "hl_gentle_next")); if (j && S.data) S.data.gentle = j.gentle; return j; };
    const dismiss = async () => { const j = await send("/health/dismiss", {}, () => "hl_dismissed"); if (j) S.incident = null; return j; };
    // the report is the text the server wrote (English, every key, no name and no path); from the card it has to be asked for first
    async function copy() {
      if (!S.data && !(await load())) { io.announce(S.err); return false; }
      try { await io.copy(S.data.text || ""); } catch (e) { io.announce(io.t("hl_copy_fail")); return false; }
      io.announce(io.t("hl_copied"));
      return true;
    }
    return { S, load, last, recorder, gentle, dismiss, copy };
  }

  // the changing part of the group: what was read first, then the three tables
  function render(d, h, t, lang) {
    const f = d.findings || [];
    const table = (label, prefix, rows) => h("table", { class: "hl-table" }, h("caption", {}, label), h("tbody", {}, ...rows.map((x) => { const r = row(prefix, x, t, lang); return h("tr", {}, h("th", { scope: "row" }, r.label), h("td", r.na ? { class: "hl-na" } : {}, r.text)); })));
    const log = d.log || { days: 30, shutdowns: { na: "not_read_yet" }, disk: { na: "not_read_yet" } };
    return [
      h("h4", {}, t("hl_found")),
      f.length ? h("ul", {}, ...f.map((x) => h("li", {}, finding(x, t)))) : h("p", {}, t("hl_fine")),
      table(t("hl_now"), "hl_r_", d.reading || []),
      table(fmt(t("hl_log"), { days: log.days }), "hl_l_", [{ k: "shutdowns", ...log.shutdowns }, { k: "disk", ...log.disk }]),
      table(t("hl_pc"), "hl_i_", d.info || []),
    ];
  }

  const lib = { UNIT, WORDS, LAST, fmt, value, row, finding, story, title, createHealth, render };
  if (typeof module !== "undefined" && module.exports) { module.exports = lib; return; }

  // ---------- the page
  if (typeof document === "undefined" || typeof $ === "undefined" || !$("hl-box") || !$("hl-card")) return;
  const dlg = $("rldlg"), card = $("hl-card");
  const H = createHealth({
    api, post, t, announce,
    copy: async (text) => {
      try { await navigator.clipboard.writeText(text); return; } catch (e) { /* an old browser, or no permission: the way below */ }
      const ta = document.createElement("textarea"); ta.value = text; ta.style.cssText = "position:fixed;opacity:0"; (dlg.open ? dlg : document.body).appendChild(ta); ta.select();
      const ok = document.execCommand("copy"); ta.remove();
      if (!ok) throw new Error("copy");
    },
  });
  let again = 0;
  function paint() {
    const d = H.S.data;
    $("hl-err").textContent = H.S.err; $("hl-err").hidden = !H.S.err;
    if (!d) return;
    $("hl-rec").checked = !!d.on; $("hl-gentle").checked = !!d.gentle;
    $("hl-body").replaceChildren(...render(d, h, t, LANG));
  }
  async function read(say) {
    clearTimeout(again);
    $("hl-refresh").disabled = true;
    const ok = await H.load();
    $("hl-refresh").disabled = false;
    paint();
    if (say) announce(H.S.err || t("hl_read"));
    // the slow sources answer a few seconds after the first time: one more look, in silence, only while the window is open
    if (ok && H.S.data.pending) again = setTimeout(() => { if (dlg.open) read(false); }, 5000);
  }
  function paintCard() {
    const i = H.S.incident;
    card.hidden = !i;
    if (!i) return;
    $("hl-card-title").textContent = title(i, t);
    $("hl-card-when").textContent = when(i.at, LANG);
    $("hl-card-list").replaceChildren(...story(i, H.S.confirmed, t, LANG).map((s) => h("li", {}, s)));
  }
  $("rl-open").addEventListener("click", () => read(false));
  dlg.addEventListener("close", () => clearTimeout(again));
  $("hl-refresh").onclick = () => read(true);
  $("hl-copy").onclick = () => H.copy();
  $("hl-rec").onchange = async () => { await H.recorder($("hl-rec").checked); paint(); };
  $("hl-gentle").onchange = async () => { await H.gentle($("hl-gentle").checked, false); paint(); };
  $("hl-card-copy").onclick = () => H.copy();
  $("hl-card-gentle").onclick = async () => { $("hl-card-gentle").disabled = true; const j = await H.gentle(true, true); $("hl-card-gentle").disabled = !!j; };
  // the card goes away: the focus goes to the page, not to nowhere
  $("hl-card-dismiss").onclick = async () => { if (await H.dismiss()) { paintCard(); $("main").focus(); } };
  const lang = $("lang");
  if (lang) lang.addEventListener("change", () => { paintCard(); if (dlg.open) paint(); });
  H.last().then((i) => { paintCard(); if (i) announce(title(i, t)); });
})();
