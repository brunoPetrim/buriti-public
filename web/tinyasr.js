// TinyASR in Settings (a74): the card shown when it is the chosen transcription engine: what it is and whose, its licence, whether the pack is here, the
// download with its progress, and the language of the audio (the model does not detect it; the choice is saved with the other settings).
// The state comes from GET /api/whisper (`tinyasr`), the download starts with POST /api/whisper/download {what: "tinyasr"}.
// What a state means is decided by web/cohere.js, which is loaded first.
// Accessibility: as there, the elements are fixed in index.html, only their text changes, and the end or an error of the download is announced once.
(function () {
  "use strict";
  const ENGINE = "tinyasr";
  let last = "", sig = "";

  function isTiny(engine) { return String(engine) === ENGINE; }

  function render(wh, downloads) {
    const el = (id) => document.getElementById(id);
    const box = el("tasr-detail");
    if (!box) return;
    const m = wh && wh.tinyasr, on = isTiny(el("txeng").value);
    box.hidden = !on;
    if (!m) return;
    const p = downloads[m.job], v = Cohere.view(m, p);
    if (on) {
      const text = fmt(t(v.state), { size: fmtSize(m.size) });
      if (el("tastate").textContent !== text) el("tastate").textContent = text;
      el("tadl").hidden = !v.download;
      el("tabar").hidden = el("tacancel").hidden = !v.going;
      el("tabar").value = v.percent;
      el("tapct").textContent = v.going ? v.percent + "%" : "";
      const s = LANG + m.id;
      if (sig !== s) {
        sig = s;
        const lic = typeof licenceBox === "function" ? licenceBox(m.license, m.id, m.license_url) : null;
        el("talicence").replaceChildren(h("p", { class: "hint" }, fmt(t("co_licence"), { name: m.name, license: m.license })), ...(lic ? [lic] : []));
      }
    }
    const now = p ? p.state : "", what = Cohere.change(last, now);
    last = now;
    if (what === "done") { announce(t("ta_done")); loadWhisper(); }
    if (what === "error") { const e = t("error") + ": " + tm(p.message); el("tamsg").textContent = e; announce(e); }
    if (now === "running") el("tamsg").textContent = "";
  }

  function wire() {
    const el = (id) => document.getElementById(id);
    el("tadl").onclick = () => post("/whisper/download", { what: ENGINE })
      .then(() => { announce(t("wh_dl_started")); pollDownloads(); })
      .catch((e) => { const m = t("error") + ": " + tm(e.message); el("tamsg").textContent = m; announce(m); });
    el("tacancel").onclick = () => { if (WH && WH.tinyasr) post("/downloads/cancel", { id: WH.tinyasr.job }); };
  }

  if (typeof window !== "undefined") { window.TinyAsr = { isTiny, render }; wire(); }
  if (typeof module !== "undefined" && module.exports) module.exports = { isTiny, ENGINE };
})();
