// Qwen3-ASR in Settings (a71): the card shown when one of its two sizes is the chosen transcription engine: its licence, whether the model is here, the
// download with its progress. The state comes from GET /api/whisper (`qwen_asr`, a list), the download starts with POST /api/whisper/download {what: id}.
// What a state means is decided by web/cohere.js, which is loaded first.
// Accessibility: as there, the elements are fixed in index.html, only their text changes, and each end or error of a download is announced once.
(function () {
  "use strict";
  const seen = {};
  let sig = "";

  // the size the engine setting names, if it names one
  function chosen(list, engine) { return (list || []).find((m) => m.id === engine) || null; }
  function isQwen(engine) { return String(engine).startsWith("qwen3-asr-"); }

  function render(wh, downloads) {
    const el = (id) => document.getElementById(id);
    const box = el("qasr-detail"), engine = el("txeng").value, list = wh && wh.qwen_asr;
    if (!box) return;
    box.hidden = !isQwen(engine);
    const m = chosen(list, engine);
    if (m) {
      const v = Cohere.view(m, downloads[m.job]), text = fmt(t(v.state), { size: fmtSize(m.size) });
      if (el("qastate").textContent !== text) el("qastate").textContent = text;
      el("qadl").hidden = !v.download;
      el("qabar").hidden = el("qacancel").hidden = !v.going;
      el("qabar").value = v.percent;
      el("qapct").textContent = v.going ? v.percent + "%" : "";
      const s = LANG + m.id;
      if (sig !== s) {
        sig = s;
        el("qamsg").textContent = "";
        const lic = typeof licenceBox === "function" ? licenceBox(m.license, m.id, m.license_url) : null;
        el("qalicence").replaceChildren(h("p", { class: "hint" }, fmt(t("co_licence"), { name: m.name, license: m.license })), ...(lic ? [lic] : []));
      }
    }
    // a download goes on when the other size is chosen: its end is news as well
    for (const d of list || []) {
      const p = downloads[d.job], now = p ? p.state : "", what = Cohere.change(seen[d.id] || "", now);
      seen[d.id] = now;
      if (what === "done") { announce(fmt(t("qa_done"), { name: d.name })); loadWhisper(); }
      if (what === "error") { const e = d.name + ": " + tm(p.message); el("qamsg").textContent = e; announce(e); }
      if (now === "running" && d === m) el("qamsg").textContent = "";
    }
  }

  function wire() {
    const el = (id) => document.getElementById(id);
    el("qadl").onclick = () => post("/whisper/download", { what: el("txeng").value })
      .then(() => { announce(t("wh_dl_started")); pollDownloads(); })
      .catch((e) => { const m = t("error") + ": " + tm(e.message); el("qamsg").textContent = m; announce(m); });
    el("qacancel").onclick = () => { const m = chosen(WH && WH.qwen_asr, el("txeng").value); if (m) post("/downloads/cancel", { id: m.job }); };
  }

  if (typeof window !== "undefined") { window.QwenAsr = { chosen, isQwen, render }; wire(); }
  if (typeof module !== "undefined" && module.exports) module.exports = { chosen, isQwen };
})();
