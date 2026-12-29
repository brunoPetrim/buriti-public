// Cohere Transcribe 2 Nano in Settings (a70, ROADMAP item 149): the card shown when it is the chosen transcription engine: its licence, whether the model is
// here, the download with its progress. The state comes from GET /api/whisper (`cohere`), the download starts with POST /api/whisper/download {what: "cohere"}.
// Accessibility: the elements are fixed in index.html and only their text changes, so the keyboard focus stays where it is; the start, the end and
// an error of the download are announced once.
(function () {
  "use strict";
  let last = "", sig = "";

  // what the card shows: `m` = the model's entry of the server, `p` = its download, if any
  function view(m, p) {
    const going = !!p && p.state === "running";
    return {
      state: m && m.installed ? "co_have" : "co_none",
      download: !!m && !m.installed && !going,
      going,
      percent: going && p.total ? Math.round((p.done / p.total) * 100) : 0,
    };
  }

  // the change of a download that is worth saying: "done", "error" or ""
  function change(was, now) { return was === "running" && now === "done" ? "done" : was !== now && now === "error" ? "error" : ""; }

  function render(wh, downloads) {
    const box = document.getElementById("cohere-detail");
    if (!box) return;
    const m = wh && wh.cohere, on = document.getElementById("txeng").value === "cohere";
    box.hidden = !on;
    const el = (id) => document.getElementById(id);
    if (!m) return;
    const p = downloads[m.job], v = view(m, p);
    if (on) {
      const text = fmt(t(v.state), { size: fmtSize(m.size) });
      if (el("costate").textContent !== text) el("costate").textContent = text;
      el("codl").hidden = !v.download;
      el("cobar").hidden = el("cocancel").hidden = !v.going;
      el("cobar").value = v.percent;
      el("copct").textContent = v.going ? v.percent + "%" : "";
      const s = LANG + m.license;
      if (sig !== s) {
        sig = s;
        const lic = typeof licenceBox === "function" ? licenceBox(m.license, m.id, m.license_url) : null;
        el("colicence").replaceChildren(h("p", { class: "hint" }, fmt(t("co_licence"), { name: m.name, license: m.license })), ...(lic ? [lic] : []));
      }
    }
    const now = p ? p.state : "", what = change(last, now);
    last = now;
    if (what === "done") { announce(t("co_done")); loadWhisper(); }
    if (what === "error") { const e = t("error") + ": " + tm(p.message); el("comsg").textContent = e; announce(e); }
    if (now === "running") el("comsg").textContent = "";
  }

  function wire() {
    document.getElementById("codl").onclick = () => post("/whisper/download", { what: "cohere" })
      .then(() => { announce(t("wh_dl_started")); pollDownloads(); })
      .catch((e) => { const m = t("error") + ": " + tm(e.message); document.getElementById("comsg").textContent = m; announce(m); });
    document.getElementById("cocancel").onclick = () => { if (WH && WH.cohere) post("/downloads/cancel", { id: WH.cohere.job }); };
  }

  if (typeof window !== "undefined") { window.Cohere = { view, change, render }; wire(); }
  if (typeof module !== "undefined" && module.exports) module.exports = { view, change };
})();
