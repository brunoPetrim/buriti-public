// "Check for a new version" (src/update.rs): a button in the Settings card of the system. Nothing is asked by itself: the list of versions is
// read only when the person presses the button, and the program is replaced only after "Download and update" in the window.
// Routes (owner only): GET /api/update/check, POST /api/update/apply {version}. Tests: tools/update-screen.test.js.
(function () {
  "use strict";
  function fmt(s, v) { return String(s).replace(/\{(\w+)\}/g, (m, k) => (k in v ? String(v[k]) : m)); }
  // the day of the list (YYYY-MM-DD) in the way of the language; an unreadable day is shown as it came
  function day(iso, lang) {
    const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(String(iso || ""));
    if (!m) return String(iso || "");
    try { return new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])).toLocaleDateString(lang || undefined, { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" }); } catch (_) { return iso; }
  }
  // what the answer of the check means for the page: { kind: "none" | "found" | "nobuild", line, lines[], canApply, why }
  function view(a, t, lang) {
    if (!a || a.state === "no_build") return { kind: "nobuild", line: t("upd_nobuild"), lines: [], canApply: false };
    if (a.state !== "available") return { kind: "none", line: fmt(t("upd_none"), { v: a.current }), lines: [], canApply: false };
    const lines = [fmt(t("upd_found"), { v: a.version, date: day(a.date, lang), size: a.size_mb, cur: a.current }), t("upd_what"), t("upd_unsigned")];
    if (!a.can_apply) lines.push(t(a.why === "dev" ? "upd_dev" : "upd_cannot"));
    return { kind: "found", line: fmt(t("upd_found_short"), { v: a.version }), lines, canApply: !!a.can_apply, version: a.version };
  }
  function createUpdate(io) {
    let found = null, busy = false;
    async function check() {
      if (busy) return;
      busy = true; io.busy(true); io.say(io.t("upd_checking"));
      try {
        const a = await io.check();
        const v = view(a, io.t, io.lang());
        io.say(v.line);
        if (v.kind === "found") { found = v; io.open(v); }
      } catch (e) { io.say(io.t("error") + ": " + io.tm(e.message)); }
      finally { busy = false; io.busy(false); }
    }
    async function apply() {
      if (busy || !found || !found.canApply) return;
      busy = true; io.working(true, io.t("upd_working"));
      try {
        await io.apply(found.version);
        io.done(io.t("upd_restart"));
      } catch (e) { io.working(false, io.t("error") + ": " + io.tm(e.message)); }
      finally { busy = false; }
    }
    return { check, apply };
  }
  if (typeof module !== "undefined" && module.exports) { module.exports = { view, day, fmt, createUpdate }; return; }

  const $ = (id) => document.getElementById(id);
  const dlg = $("upddlg");
  const U = createUpdate({
    t: (k) => window.t(k), tm: (m) => window.tm(m), lang: () => document.documentElement.lang || "en",
    check: async () => (await window.api("/update/check")).json(),
    apply: async (version) => (await window.post("/update/apply", { version })).json(),
    busy: (b) => { $("upd-check").disabled = b; },
    say: (s) => { $("upd-msg").textContent = s; window.announce(s); },
    open: (v) => {
      const body = $("upd-body"); body.textContent = "";
      for (const l of v.lines) { const p = document.createElement("p"); p.textContent = l; body.append(p); }
      $("upd-err").hidden = true; $("upd-go").hidden = !v.canApply; $("upd-go").disabled = false; $("upd-cancel").disabled = false;
      dlg.showModal(); $("upd-title").focus();
    },
    working: (on, s) => {
      $("upd-go").disabled = on; $("upd-cancel").disabled = on;
      const e = $("upd-err"); e.hidden = false; e.textContent = s; window.announce(s);
    },
    done: (s) => { const e = $("upd-err"); e.hidden = false; e.textContent = s; $("upd-go").hidden = true; $("upd-cancel").disabled = false; window.announce(s); },
  });
  $("upd-check").onclick = () => U.check();
  $("upd-go").onclick = () => U.apply();
  $("upd-cancel").onclick = () => dlg.close();
  // while the download runs the window does not close with Esc: the program is about to be replaced
  dlg.addEventListener("cancel", (ev) => { if ($("upd-cancel").disabled) ev.preventDefault(); });
})();
