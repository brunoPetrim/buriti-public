// "Estimate the speed" (A44): under the memory check of an INSTALLED model that does not fit in memory, a button asks the server
// (GET /api/fit/speed) how fast the disk reads the file and shows ONE line: at most about N tokens per second. It is an upper bound set by the
// disk, not a measurement of the model; the line says so, says that the prompt is slower and warns when the disk may have been cached.
// Nothing is measured while the list is built: only a click does it. The English texts below are the fallback until the translations arrive
// (t() answers with the key when a text is missing).
(function () {
  "use strict";

  const EN = {
    fit_speed_btn: "Estimate the speed",
    fit_speed_btn_aria: "Estimate how fast {name} would run, from the speed of the disk",
    fit_speed_working: "Measuring the disk…",
    fit_speed_result: "At most about {tps} tokens per second (the disk reads {mb} MB per second).",
    fit_speed_tiny: "less than 0.1",
    fit_speed_bound: "This is an upper bound set by the disk, not a measurement of the model. Reading the prompt is slower than this.",
    fit_speed_cached: "The disk may have answered from memory because the file was read recently, so the real speed can be lower.",
    fit_speed_assumed: "The kind of model could not be read from the file, so it was counted as a dense model.",
    err_fit_speed_no_path: "Say which model file to measure.",
    err_fit_speed_bad_path: "That is not a model file (.gguf) that exists on this computer.",
    err_fit_speed_no_disk: "The disk speed could not be measured for this file.",
    err_fit_speed_failed: "The speed estimate failed.",
  };
  const tx = (k) => { const v = typeof t === "function" ? t(k) : k; return v && v !== k ? v : EN[k]; };
  const fill = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => (k in o ? o[k] : "{" + k + "}"));

  // the number for the line: one decimal below 10, whole numbers above; below 0.1 a word instead of "0.0"
  function tpsText(v) {
    if (!(v >= 0.1)) return tx("fit_speed_tiny");
    return v < 10 ? v.toFixed(1) : String(Math.round(v));
  }
  // the whole text of the result line, from the answer of the server
  function resultText(r) {
    const parts = [fill(tx("fit_speed_result"), { tps: tpsText(r.tps_upper), mb: String(Math.round(r.disk_mb_s)) }), tx("fit_speed_bound")];
    if (r.basis === "dense_assumed") parts.push(tx("fit_speed_assumed"));
    if (r.maybe_cached) parts.push(tx("fit_speed_cached"));
    return parts.join(" ");
  }
  // only an installed file that does not fit gets the button (never a catalog card, never an MLX folder)
  function eligible(m) {
    if (!m || !m.fit || m.fit.verdict !== "no_fit") return false;
    const k = String(m.path || m.name || "");
    return /\.gguf$/i.test(k);
  }

  function fitSpeedButton(m) {
    if (!eligible(m)) return null;
    const out = h("div", { class: "hint fit-speed-out" });
    const btn = h("button", { type: "button", class: "btn sec sm", "aria-label": fill(tx("fit_speed_btn_aria"), { name: m.name }) }, tx("fit_speed_btn"));
    let busy = false;
    btn.onclick = async () => {
      if (busy) return;
      busy = true; btn.setAttribute("aria-disabled", "true"); out.textContent = tx("fit_speed_working");
      let line;
      try {
        const r = await (await api("/fit/speed?path=" + encodeURIComponent(m.path || m.name))).json();
        line = resultText(r);
      } catch (e) {
        line = tm(e && e.message ? e.message : String(e));
      }
      out.textContent = line;
      announce(line);
      busy = false; btn.removeAttribute("aria-disabled");
    };
    return h("div", { class: "fit-speed" }, btn, out);
  }

  window.fitSpeedButton = fitSpeedButton;
  window.fitSpeedPure = { tpsText, resultText, eligible, EN };
})();
