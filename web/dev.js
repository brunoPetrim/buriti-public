// Developer panel (A18-DEVSCREEN): the loaded models with the time left, the speed of the last answers and the server log, with a level
// filter and a Copy button. The data comes from GET /api/dev/state (src/devpanel.rs): numbers and cleaned log lines only, in memory in the
// server, never a prompt or an answer. The route is for the owner's computer: a device of the private network gets a 403 and sees a note.
// The panel refreshes every 3 s only while it is open on the visible API tab, and a block is rewritten only when its content changed,
// so the keyboard focus is kept and the screen reader hears nothing by itself (announce() only after a click on Refresh or Copy).
(function () {
  const RANK = { info: 0, warn: 1, error: 2 };

  // ---------- pure helpers (also loaded by tools/dev-screen.test.js)
  // level filter: "all" shows everything, "warn" the warnings and the errors, "error" only the errors
  function filterLines(lines, level) {
    const min = level === "error" ? 2 : level === "warn" ? 1 : 0;
    return (lines || []).filter((l) => (RANK[l.level] ?? 0) >= min);
  }
  // the text of the visible lines, newest first, one per line (what the Copy button puts on the clipboard)
  function linesText(lines, level, when) {
    return filterLines(lines, level).slice().reverse().map((l) => when(l.ts) + "  [" + (l.level || "info") + "]  " + l.text).join("\n");
  }
  function num(n, lang) { return Number(n || 0).toLocaleString(lang, { maximumFractionDigits: 1 }); }
  function secs(ms, lang) { return (Number(ms || 0) / 1000).toLocaleString(lang, { maximumFractionDigits: 1 }) + " s"; }
  // time to the first word; "-" when the server saw none (an unknown time is never shown as zero)
  function firstWord(ms, lang) { return ms === null || ms === undefined ? "-" : secs(ms, lang); }
  if (typeof module !== "undefined" && module.exports) { module.exports = { filterLines, linesText, num, secs, firstWord }; }
  if (typeof document === "undefined" || typeof $ === "undefined" || !$("dev-box")) return;

  // ---------- the screen
  let SIG = "", LEVEL = "all", STATE = null;
  const when = (ts) => new Date(ts * 1000).toLocaleTimeString(LANG);
  const visibleLog = () => linesText((STATE && STATE.lines) || [], LEVEL, when);

  function modelsTable(models) {
    if (!models.length) return h("p", {}, t("ka_none"));
    const head = h("tr", {}, ...["dev_col_model", "dev_col_engine", "dev_col_size", "dev_col_left"].map((k) => h("th", { scope: "col" }, t(k))));
    const rows = models.map((m) => {
      const k = m.keep_alive || {};
      let left;
      if (m.state === "sleeping") left = t("dev_state_sleeping");
      else if (m.state !== "ready") left = t("dev_state_starting");
      else if (k.in_use) left = t("dev_state_busy");
      else if (k.forever || !k.known) left = t("dev_state_forever");
      else left = keepLeft(k.left_seconds);
      const size = (m.size_bytes / 1073741824).toLocaleString(LANG, { maximumFractionDigits: 1 }) + " GB";
      return h("tr", {}, h("td", {}, m.name), h("td", {}, m.engine), h("td", {}, size), h("td", {}, left));
    });
    return h("table", {}, h("thead", {}, head), h("tbody", {}, ...rows));
  }
  function answersTable(answers) {
    if (!answers.length) return h("p", {}, t("dev_empty"));
    const head = h("tr", {}, ...["dev_col_time", "dev_col_model", "dev_col_prompt", "dev_col_gen", "dev_col_first", "dev_col_tps", "dev_col_dur"].map((k) => h("th", { scope: "col" }, t(k))));
    const rows = answers.slice().reverse().map((a) => h("tr", {}, h("td", {}, when(a.ts)), h("td", {}, a.model), h("td", {}, a.prompt_tokens ? num(a.prompt_tokens, LANG) : "-"), h("td", {}, num(a.tokens, LANG)), h("td", {}, firstWord(a.first_ms, LANG)), h("td", {}, num(a.tps, LANG)), h("td", {}, a.ms ? secs(a.ms, LANG) : "-")));
    return h("table", {}, h("thead", {}, head), h("tbody", {}, ...rows));
  }

  function paint(force) {
    const box = $("dev-box");
    if (!STATE) return;
    const log = visibleLog();
    const sig = LANG + "|" + LEVEL + "|" + JSON.stringify(STATE.models) + "|" + JSON.stringify(STATE.answers) + "|" + log;
    if (!force && sig === SIG) return;
    SIG = sig;
    $("dev-loaded").replaceChildren(modelsTable(STATE.models || []));
    $("dev-speed").replaceChildren(answersTable(STATE.answers || []));
    $("dev-log").textContent = log || t("dev_empty");
    $("dev-count").textContent = fmt(t("dev_lines_count"), { shown: filterLines(STATE.lines, LEVEL).length, max: STATE.log_max || 500 });
    box.removeAttribute("data-dev-error");
  }

  async function load(force) {
    if (!$("dev-box").open || (!force && (document.hidden || !$("s-api").classList.contains("on")))) return;
    try {
      STATE = await (await api("/dev/state")).json();
      $("dev-note").textContent = "";
      paint(!!force);
    } catch (e) {
      // a device of the private network (403) or a stopped server: say it once, in place, without announcing it
      const msg = /only available|forbidden|403/i.test(e.message || "") ? t("dev_owner_only") : t("error") + ": " + tm(e.message);
      if ($("dev-note").textContent !== msg) $("dev-note").textContent = msg;
    }
  }

  async function copy() {
    const text = visibleLog();
    if (!text) { announce(t("dev_empty")); return; }
    try { await navigator.clipboard.writeText(text); announce(t("dev_copied")); return; } catch { /* the fallback below */ }
    const ta = h("textarea", { "aria-hidden": "true", tabindex: "-1", style: "position:fixed;opacity:0" });
    ta.value = text; document.body.append(ta); ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch { /* none */ }
    ta.remove();
    announce(ok ? t("dev_copied") : t("dev_copy_failed"));
  }

  $("dev-box").addEventListener("toggle", () => { SIG = ""; load(true); });
  $("dev-refresh").onclick = async () => { SIG = ""; await load(true); announce(t("dev_refreshed")); };
  $("dev-copy").onclick = copy;
  $("dev-level").addEventListener("change", () => { LEVEL = $("dev-level").value; paint(true); });
  setInterval(load, 3000);
})();
