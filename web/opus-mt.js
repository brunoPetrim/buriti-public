// The Opus-MT models of the Translate window (a71, ROADMAP item 94): these small translation models are not in the Models tab, so the window itself
// downloads and deletes them, and shows who made them. The state comes from GET /api/translate/models (`opus`), the progress from GET /api/downloads.
// Accessibility: the elements are fixed in index.html and only their text changes; a button that disappears under the keyboard hands the focus on; the
// start, the end and an error are announced once.
(function () {
  "use strict";
  let last = "", sig = "", shown = null;

  // what the box shows: `m` = the model chosen in the window, `p` = its download, if any; null = the box is hidden
  function view(m, p) {
    if (!m || !m.opus) return null;
    const going = !!p && p.state === "running", percent = going && p.total ? Math.min(100, Math.floor((p.done / p.total) * 100)) : 0;
    return { have: !!m.installed, download: !m.installed && !going, remove: !!m.installed && !going, going, percent, preparing: going && !!p.total && p.done >= p.total };
  }

  // the change of a download that is worth saying: "done", "error" or ""
  function change(was, now) { return was === "running" && now === "done" ? "done" : was === "running" && now === "error" ? "error" : ""; }

  const el = (id) => document.getElementById(id);
  const link = (href, text) => h("a", { href, target: "_blank", rel: "noopener" }, text);

  function why(m) { return fmt(t("tr_opus_none"), { name: m.name, size: fmtSize(m.opus.download), disk: fmtSize(m.opus.disk) }); }

  function sync(m, downloads, busy) {
    const box = el("opus-box");
    if (!box) return;
    const p = m && m.opus ? downloads[m.opus.job] : null, v = view(m, p);
    box.hidden = !v;
    if (!v) { shown = null; last = ""; return; }
    const o = m.opus, s = LANG + m.id;
    if (sig !== s) {
      sig = s;
      el("opus-credit").replaceChildren(fmt(t("tr_opus_credit"), { name: m.name, credit: o.credit, license: o.license }), " ", link(o.page, t("tr_opus_page")), " · ", link(o.credit_url, t("tr_opus_paper")), " · ", link(o.license_url, t("tr_opus_license")));
    }
    if (shown !== m.id) { shown = m.id; last = p ? p.state : ""; el("opus-msg").textContent = ""; }
    const active = document.activeElement;
    el("opus-dl").hidden = !v.download;
    el("opus-del").hidden = !v.remove; el("opus-del").disabled = !!busy;
    el("opus-bar").hidden = el("opus-cancel").hidden = !v.going;
    el("opus-bar").value = v.percent;
    const state = v.preparing ? t("tr_opus_preparing") : v.going ? v.percent + "%" : "";
    if (el("opus-pct").textContent !== state) el("opus-pct").textContent = state;
    if (active === el("opus-dl") && v.going) el("opus-cancel").focus();
    if ((active === el("opus-cancel") && !v.going) || (active === el("opus-del") && !v.remove)) (v.download ? el("opus-dl") : el("tr-text")).focus();
    const now = p ? p.state : "", what = change(last, now);
    last = now;
    if (what === "done") { announce(t("tr_opus_ready")); trLoadModels(); }
    if (what === "error") say(t("error") + ": " + tm(p.message));
    if (now === "running" && el("opus-msg").textContent) el("opus-msg").textContent = "";
  }
  function say(text) { el("opus-msg").textContent = text; announce(text); }

  function wire() {
    if (!el("opus-dl")) return;
    const fail = (e) => say(t("error") + ": " + tm(e.message));
    el("opus-dl").onclick = () => { const m = trModel(); if (m) post("/translate/opus/download", { id: m.id }).then(() => { last = "running"; announce(t("wh_dl_started")); pollDownloads(); }).catch(fail); };
    el("opus-cancel").onclick = () => { const m = trModel(); if (m && m.opus) post("/downloads/cancel", { id: m.opus.job }).catch(fail); };
    el("opus-del").onclick = () => {
      const m = trModel();
      if (!m || !confirm(fmt(t("tr_opus_confirm"), { name: m.name }))) return;
      post("/translate/opus/delete", { id: m.id }).then(() => { announce(t("tr_opus_deleted")); trLoadModels(); }).catch(fail);
    };
  }

  if (typeof window !== "undefined") { window.OpusMt = { view, change, why, sync }; wire(); }
  if (typeof module !== "undefined" && module.exports) module.exports = { view, change };
})();
