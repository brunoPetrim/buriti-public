// "Low precision" (round a72, DS-7): a read-only panel under the messages of the Chat screen (`<details id="lowp-box">`, next to "Memory of this
// conversation"), opened also by a link of the Help section "How a DeepSeek model works" (the data-goto handler lives in memory.js).
//
// GET /api/lowprec/model (owner only) reads a sample of the weights of the model file chosen in Settings and answers: the formats the file uses
// and their bits per weight, the bytes the same weights would take in FP8 (8-bit floating point), and how far the weights move when rounded to
// the two FP8 layouts, E4M3 and E5M2. This file only shows that. It is an explanation: Buriti has no FP8 engine, no processor it targets computes
// in FP8, and nothing here is about speed.
// The honest part the page must keep: a quantized file has no floating-point original, so for those tensors the change is measured against the
// weights AS THE FILE STORES THEM, an extra error on top of the file's own (`reference` = "dequantized" in the row).
// Nothing is fetched until the box is opened. The first measurement of a file takes a few seconds; the server keeps the answer while the file
// does not change, and "Measure again" asks for a new one (`fresh=1`).
// Accessibility: native <details>, a real <button>, a real table with column headers, results as text; the summary is announced only after a press
// of the button (never when the box opens by itself), and the page is built with h() and textContent only.
// Round a74, the ACTIVATIONS: a second button, "Measure the activations (runs the model)". POST /api/lowprec/activations starts a child process
// that runs the chosen model on one short sentence four times (twice as it is, once with the input of every matrix product rounded to E4M3, once to
// E5M2) and answers with the change of the scores of the next token (`act::to_json`, src/lowprec/act.rs). It is an emulation and is slower than a
// normal run: the page says so, and says that the number is one sample and is not added to the number about the weights. It runs ONLY on a press
// of that button, never when the box opens.
// The English texts below are the fallback until the translations arrive (t() answers with the key when a text is missing).
(function () {
  "use strict";

  const EN = {
    lowp_title: "Low precision (8-bit floating point)",
    lowp_what: "FP8 stores each number of a model in 8 bits as a small floating-point value. Its use is training large models on graphics cards that can compute with it.",
    lowp_nocpu: "No processor Buriti is made for computes in FP8, and Buriti has no FP8 engine: a model stored this way would not run faster here.",
    lowp_noclaim: "The numbers below show what the format would cost for your model. They are an explanation, not a speed test, and they do not say how good the answers would be.",
    lowp_file: "{model}: the weights take {bytes}, {bpw} bits per weight on average.",
    lowp_fp8_larger: "Stored in FP8 (8 bits per weight) they would take {fp8}: {x} times larger than this file.",
    lowp_fp8_smaller: "Stored in FP8 (8 bits per weight) they would take {fp8}: {x} times smaller than this file.",
    lowp_fp8_same: "Stored in FP8 (8 bits per weight) they would take {fp8}: about the same as this file.",
    lowp_err: "Measured on a sample of the weights: rounding them to E4M3 moves them by {e4m3}%, and to E5M2 by {e5m2}% (root mean square of the change over root mean square of the weights).",
    lowp_err_none: "The change of the weights could not be measured.",
    lowp_ref_file: "The tensors this file keeps in floating point ({formats}) were compared with the file's own numbers.",
    lowp_ref_dequant: "The tensors in {formats} are already quantized. The file has no original floating-point weights, so the change was measured against the weights as the file stores them: it is an extra error on top of the file's own error, which cannot be measured from the file.",
    lowp_layouts: "E4M3 has 4 exponent bits and 3 fraction bits (largest value 448). E5M2 has 5 and 2 (largest value 57344). Each tensor was scaled so that its largest sampled weight becomes the largest value of the format.",
    lowp_worst: "The tensor that moves most: {name} ({e4m3}% with E4M3, {e5m2}% with E5M2).",
    lowp_sample: "{measured} of {tensors} tensors were sampled (about {rows} rows each) in {ms} ms. The model was not run.",
    lowp_skipped: "{n} tensors have a type or shape this reader does not know and were left out.",
    lowp_partial: "The time limit ended the measurement early: the numbers cover only part of the file.",
    lowp_th_format: "Format in the file",
    lowp_th_tensors: "Tensors",
    lowp_th_bpw: "Bits per weight",
    lowp_th_size: "Size in the file",
    lowp_th_fp8: "Size in FP8",
    lowp_th_e4m3: "Change with E4M3",
    lowp_th_e5m2: "Change with E5M2",
    lowp_th_ref: "Compared with",
    lowp_ref_s_file: "the file's numbers",
    lowp_ref_s_dequant: "the stored weights (extra error)",
    lowp_caption: "Weights of this file by storage format",
    lowp_refresh: "Measure again",
    lowp_running: "Reading a sample of the weights. This takes a few seconds.",
    lowp_refreshed: "Measured at {time}",
    lowp_none: "No model is chosen in Settings, so there is nothing to show.",
    lowp_not_gguf: "The chosen model is not a GGUF file, so it cannot be measured here.",
    lowp_busy: "Another measurement is running. Try again in a moment.",
    lowp_failed: "The weights could not be read.",
    dsh_go_low: "Show what 8-bit floating point would cost for your model",
    lowp_act_what: "The numbers above are about the stored weights. The numbers that flow through the model while it answers (the activations) can be rounded to FP8 too. The button below runs the chosen model on one short sentence four times: twice as it is, once with the input of every matrix product rounded to E4M3 and once to E5M2. Then it compares the scores the model gives to the next word.",
    lowp_act_slow: "This is an emulation: the processor has no FP8 arithmetic, so the rounded runs are slower than a normal one and say nothing about speed. The model is loaded a second time, in a separate process, and nothing in the chat changes. It can take from a few seconds to a few minutes.",
    lowp_act_run: "Measure the activations (runs the model)",
    lowp_act_running: "Running the model on one sentence, four times. This can take a few minutes.",
    lowp_act_done: "{model} read the sentence \"{prompt}\" ({tokens} tokens). Every {group} values of an input shared one scale and were rounded to the format.",
    lowp_act_row_same: "{layout}: the scores of the next word moved by {mean} on average and by {max} at most; the ten most likely words moved by {top10} in log-probability. The first choice stayed the same.",
    lowp_act_row_changed: "{layout}: the scores of the next word moved by {mean} on average and by {max} at most; the ten most likely words moved by {top10} in log-probability. The first choice changed.",
    lowp_act_int8: "After the rounding the engine did what it always does with an input (for a quantized file: 8-bit integers per block). The weights stayed as the file stores them, so this is a separate measurement from the one about the weights; the two are not added.",
    lowp_act_float: "This run kept the activations in floating point (a diagnostic setting), so the change comes from the FP8 rounding alone. The weights stayed as the file stores them, so this is a separate measurement from the one about the weights; the two are not added.",
    lowp_act_repeat_ok: "The two normal runs gave exactly the same scores, so the changes above come from the rounding.",
    lowp_act_repeat_bad: "The two normal runs differed by {x}: a change of that size is noise, not an effect of the rounding.",
    lowp_act_sample: "One sentence is one sample: it shows the size of the effect on this model, not how good its answers would be. {products} matrix products had their input rounded. Time: {ms} ms.",
    lowp_act_caption: "Change of the scores of the next word with rounded activations",
    lowp_act_th_layout: "Format",
    lowp_act_th_max: "Largest change",
    lowp_act_th_mean: "Mean change",
    lowp_act_th_top10: "Ten most likely (log-probability)",
    lowp_act_th_top1: "First choice",
    lowp_act_same: "same",
    lowp_act_changed: "changed",
    lowp_act_r_busy_other: "The computer is busy with a chat answer or another job. Try again when it ends.",
    lowp_act_r_memory: "There is not enough free memory to load the model a second time for this measurement.",
    lowp_act_r_arch: "This model family runs through its own code in the engine, where the activations cannot be rounded from outside yet. Nothing was measured.",
    lowp_act_r_timeout: "The measurement took too long and was stopped.",
    lowp_act_r_failed: "The activations could not be measured.",
  };
  const tx = (k) => { const v = typeof t === "function" ? t(k) : k; return v && v !== k ? v : EN[k] || k; };
  const fill = (s, o) => s.replace(/\{(\w+)\}/g, (_, k) => (k in o ? o[k] : "{" + k + "}"));

  // ---- pure part (exported for tools/lowprec.test.js)
  function fmtBytes(n) {
    if (!(n >= 0)) return "?";
    for (const [u, d] of [["GB", 1e9], ["MB", 1e6], ["KB", 1e3]]) {
      if (n >= d) { const v = n / d; return (v < 10 ? v.toFixed(2) : v < 100 ? v.toFixed(1) : String(Math.round(v))) + " " + u; }
    }
    return n + " B";
  }
  // a relative change (0.0234) as a percentage without the sign: "2.3"; small ones keep two digits ("0.014"); null = not measured
  function pct(x) {
    if (typeof x !== "number" || !(x >= 0)) return "?";
    const p = 100 * x;
    if (p === 0) return "0";
    return p >= 10 ? p.toFixed(0) : p >= 1 ? p.toFixed(1) : p >= 0.1 ? p.toFixed(2) : p.toPrecision(2);
  }
  function bpwText(x) { return typeof x === "number" && x > 0 ? x.toFixed(2) : "?"; }
  function timesText(x) { return x >= 10 ? String(Math.round(x)) : x.toFixed(1); }
  // FP8 against the file: > 1 means FP8 is larger
  function sizeRatio(d) { return d && d.fp8_bytes > 0 && d.file_bytes > 0 ? d.fp8_bytes / d.file_bytes : null; }
  function sizeText(d) {
    const x = sizeRatio(d);
    if (x == null) return "";
    const fp8 = fmtBytes(d.fp8_bytes);
    if (x >= 1.05) return fill(tx("lowp_fp8_larger"), { fp8, x: timesText(x) });
    if (x <= 0.95) return fill(tx("lowp_fp8_smaller"), { fp8, x: timesText(1 / x) });
    return fill(tx("lowp_fp8_same"), { fp8 });
  }
  // the formats of the file by what their numbers were compared with
  function refGroups(d) {
    const out = { file: [], dequantized: [] };
    for (const r of (d && d.rows) || []) {
      if (typeof r.e4m3 !== "number") continue; // not measured: nothing was compared
      (r.reference === "file" ? out.file : out.dequantized).push(r.format);
    }
    return out;
  }
  function rowsModel(d) {
    return ((d && d.rows) || []).map((r) => ({
      format: r.format,
      tensors: String(r.tensors),
      bpw: bpwText(r.bpw),
      size: fmtBytes(r.bytes),
      fp8: fmtBytes(r.fp8_bytes),
      e4m3: typeof r.e4m3 === "number" ? pct(r.e4m3) + "%" : "?",
      e5m2: typeof r.e5m2 === "number" ? pct(r.e5m2) + "%" : "?",
      ref: typeof r.e4m3 !== "number" ? "" : tx(r.reference === "file" ? "lowp_ref_s_file" : "lowp_ref_s_dequant"),
    }));
  }
  // the sentences above and below the table, in order; each is one paragraph
  function lines(d) {
    const out = [];
    out.push(fill(tx("lowp_file"), { model: d.model || "", bytes: fmtBytes(d.file_bytes), bpw: bpwText(d.bpw) }));
    const size = sizeText(d);
    if (size) out.push(size);
    if (typeof d.e4m3 === "number" && typeof d.e5m2 === "number") {
      out.push(fill(tx("lowp_err"), { e4m3: pct(d.e4m3), e5m2: pct(d.e5m2) }));
      const g = refGroups(d);
      if (g.dequantized.length) out.push(fill(tx("lowp_ref_dequant"), { formats: g.dequantized.join(", ") }));
      if (g.file.length) out.push(fill(tx("lowp_ref_file"), { formats: g.file.join(", ") }));
    } else {
      out.push(tx("lowp_err_none"));
    }
    if (d.partial) out.push(tx("lowp_partial"));
    return out;
  }
  function notes(d) {
    const out = [tx("lowp_layouts")];
    if (d.worst && typeof d.worst.e4m3 === "number") out.push(fill(tx("lowp_worst"), { name: d.worst.name, e4m3: pct(d.worst.e4m3), e5m2: pct(d.worst.e5m2) }));
    out.push(fill(tx("lowp_sample"), { measured: String(d.measured), tensors: String(d.tensors), rows: String(d.sample ? d.sample.runs * d.sample.rows : "?"), ms: String(d.ms) }));
    if (d.skipped > 0) out.push(fill(tx("lowp_skipped"), { n: String(d.skipped) }));
    return out;
  }
  function reasonKey(d) {
    const r = d && d.reason;
    return r === "no_model" ? "lowp_none" : r === "not_gguf" ? "lowp_not_gguf" : r === "busy" ? "lowp_busy" : "lowp_failed";
  }

  // ---- the activations (round a74): `a` is the answer of POST /lowprec/activations, `w` one of its two rows
  // a change of a score: three decimals, or two digits for a very small one
  function num3(x) {
    if (typeof x !== "number" || !(x >= 0)) return "?";
    if (x === 0) return "0";
    return x >= 0.001 ? x.toFixed(3) : x.toPrecision(2);
  }
  function actRows(a) {
    return ((a && a.rows) || []).map((w) => ({
      layout: String(w.layout), max: num3(w.max_abs), mean: num3(w.mean_abs), top10: num3(w.top10), same: w.top1_same === true,
      top1: tx(w.top1_same === true ? "lowp_act_same" : "lowp_act_changed"),
    }));
  }
  // the sentences of a finished measurement, in order (also what is announced)
  function actLines(a) {
    const out = [fill(tx("lowp_act_done"), { model: a.model || "", prompt: a.prompt || "", tokens: String(a.tokens), group: String(a.group) })];
    for (const w of actRows(a)) out.push(fill(tx(w.same ? "lowp_act_row_same" : "lowp_act_row_changed"), { layout: w.layout, mean: w.mean, max: w.max, top10: w.top10 }));
    out.push(a.repeat_max === 0 ? tx("lowp_act_repeat_ok") : fill(tx("lowp_act_repeat_bad"), { x: num3(a.repeat_max) }));
    return out;
  }
  function actNotes(a) {
    const products = ((a && a.rows) || []).reduce((n, w) => n + (Number(w.products) || 0), 0);
    return [tx(a.int8 === false ? "lowp_act_float" : "lowp_act_int8"), fill(tx("lowp_act_sample"), { products: String(products), ms: String(a.ms) })];
  }
  function actReasonKey(a) {
    const why = a && a.reason;
    if (why === "no_model" || why === "not_gguf" || why === "busy") return reasonKey(a);
    return ["busy_other", "memory", "arch", "timeout"].includes(why) ? "lowp_act_r_" + why : "lowp_act_r_failed";
  }

  const pure = { fmtBytes, pct, bpwText, sizeRatio, sizeText, refGroups, rowsModel, lines, notes, reasonKey, num3, actRows, actLines, actNotes, actReasonKey, EN };
  if (typeof module !== "undefined" && module.exports) { module.exports = pure; }
  if (typeof document === "undefined" || typeof window === "undefined") return;
  window.lowprecPure = pure;

  // ---- the page
  function render(d) {
    const out = $("lowp-main");
    out.textContent = "";
    if (!d || !d.available) {
      out.append(h("p", { class: "hint" }, tx(reasonKey(d))));
      return;
    }
    for (const s of lines(d)) out.append(h("p", {}, s));
    const th = (k) => h("th", { scope: "col" }, tx(k));
    const rows = rowsModel(d);
    if (rows.length) {
      out.append(h("div", { style: "overflow-x:auto" }, h("table", { class: "mem-ex-table" },
        h("caption", { class: "hint" }, tx("lowp_caption")),
        h("thead", {}, h("tr", {}, th("lowp_th_format"), th("lowp_th_tensors"), th("lowp_th_bpw"), th("lowp_th_size"), th("lowp_th_fp8"), th("lowp_th_e4m3"), th("lowp_th_e5m2"), th("lowp_th_ref"))),
        h("tbody", {}, rows.map((r) => h("tr", {}, h("th", { scope: "row" }, r.format), h("td", {}, r.tensors), h("td", {}, r.bpw), h("td", {}, r.size), h("td", {}, r.fp8), h("td", {}, r.e4m3), h("td", {}, r.e5m2), h("td", {}, r.ref)))))));
    }
    for (const s of notes(d)) out.append(h("p", { class: "hint" }, s));
  }

  let busy = false, built = false;
  function build() {
    if (built) return;
    built = true;
    $("lowp-body").append(
      h("p", { class: "hint" }, tx("lowp_what")),
      h("p", { class: "hint" }, tx("lowp_nocpu")),
      h("p", { class: "hint" }, tx("lowp_noclaim")),
      h("div", { id: "lowp-main" }),
      h("div", { class: "row" },
        h("button", { type: "button", class: "btn sec sm", id: "lowp-refresh" }, tx("lowp_refresh")),
        h("span", { class: "hint", id: "lowp-when" })),
      h("p", { class: "hint" }, tx("lowp_act_what")),
      h("p", { class: "hint" }, tx("lowp_act_slow")),
      h("div", { class: "row" }, h("button", { type: "button", class: "btn sec sm", id: "lowp-act-run" }, tx("lowp_act_run"))),
      h("div", { id: "lowp-act-main" }));
    $("lowp-refresh").onclick = () => refresh(true);
    $("lowp-act-run").onclick = () => runAct();
  }

  function renderAct(a) {
    const out = $("lowp-act-main");
    out.textContent = "";
    if (!a || !a.available) {
      out.append(h("p", { class: "hint" }, tx(actReasonKey(a))));
      return;
    }
    for (const s of actLines(a)) out.append(h("p", {}, s));
    const th = (k) => h("th", { scope: "col" }, tx(k));
    out.append(h("div", { style: "overflow-x:auto" }, h("table", { class: "mem-ex-table" },
      h("caption", { class: "hint" }, tx("lowp_act_caption")),
      h("thead", {}, h("tr", {}, th("lowp_act_th_layout"), th("lowp_act_th_max"), th("lowp_act_th_mean"), th("lowp_act_th_top10"), th("lowp_act_th_top1"))),
      h("tbody", {}, actRows(a).map((w) => h("tr", {}, h("th", { scope: "row" }, w.layout), h("td", {}, w.max), h("td", {}, w.mean), h("td", {}, w.top10), h("td", {}, w.top1)))))));
    for (const s of actNotes(a)) out.append(h("p", { class: "hint" }, s));
  }

  // only on a press of the button: the model is run, in a separate process of the program
  let actBusy = false;
  async function runAct() {
    if (actBusy) return;
    actBusy = true;
    const b = $("lowp-act-run");
    const sp = h("span", { class: "spin", "aria-hidden": "true" });
    b.setAttribute("aria-busy", "true"); b.prepend(sp);
    const main = $("lowp-act-main");
    main.textContent = "";
    main.append(h("p", { class: "hint" }, tx("lowp_act_running")));
    if (typeof announce === "function") announce(tx("lowp_act_running"));
    try {
      let a = null;
      try { a = await (await post("/lowprec/activations", {})).json(); } catch (e) { a = { available: false, reason: "failed" }; }
      renderAct(a);
      if (typeof announce === "function") announce(a && a.available ? actLines(a).join(" ") : tx(actReasonKey(a)));
    } finally { sp.remove(); b.removeAttribute("aria-busy"); actBusy = false; }
  }

  // `fresh`: a press of the button (measure again and announce the result); false: the box was opened (the kept answer is fine, nothing is announced)
  async function refresh(fresh) {
    if (busy) return;
    busy = true;
    build();
    const b = $("lowp-refresh");
    const sp = h("span", { class: "spin", "aria-hidden": "true" });
    b.setAttribute("aria-busy", "true"); b.prepend(sp);
    const main = $("lowp-main");
    if (!main.textContent) main.append(h("p", { class: "hint" }, tx("lowp_running")));
    if (fresh && typeof announce === "function") announce(tx("lowp_running"));
    try {
      let d = null;
      try { d = await (await api("/lowprec/model" + (fresh ? "?fresh=1" : ""))).json(); } catch (e) { d = { available: false, reason: "failed" }; }
      render(d);
      if (d && d.available) $("lowp-when").textContent = fill(tx("lowp_refreshed"), { time: new Date().toLocaleTimeString() });
      if (fresh && typeof announce === "function") announce(d && d.available ? lines(d).join(" ") : tx(reasonKey(d)));
    } finally { sp.remove(); b.removeAttribute("aria-busy"); busy = false; }
  }

  const box = $("lowp-box");
  if (box) {
    // the title is set here so that the English fallback shows until the translations arrive
    const sum = box.querySelector("summary");
    if (sum && (!sum.textContent || sum.textContent === "lowp_title")) sum.textContent = tx("lowp_title");
    box.addEventListener("toggle", () => { if (box.open) refresh(false); });
  }
  // the Help link: English until the translation arrives (the page writes the key itself when a text is missing)
  for (const el of document.querySelectorAll('[data-i18n="dsh_go_low"]')) { if (!el.textContent || el.textContent === "dsh_go_low") el.textContent = tx("dsh_go_low"); }
})();
