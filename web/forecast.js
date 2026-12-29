// The forecast window (a71, ROADMAP item 95), opened from the spreadsheet panel: a number column, a date column when there is one, how many steps. The server
// (src/forecast/, this computer only) answers with a middle value and a low and a high line, and ALWAYS with a comparison on the person's own data against two
// simple rules (repeat the last value, repeat the last season). When a simple rule is better the window says so before anything else.
// The pure logic is at the top and is exported for tools/forecast.test.js; the DOM part starts after the `module.exports` guard.
// Accessibility: a native dialog, labelled fields, reasons in visible text, one announcement per result. The chart is one image with a label that says what is in
// it; the table below holds every number. Nothing is told by colour alone: the simple rule is dashed, the past is thicker, and the legend names every line.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const W = 760, H = 300, PAD = { l: 64, r: 14, t: 12, b: 30 };

  // the columns that can be chosen: [index, name]
  function columnsOf(info) {
    const cols = ((info && info.columns) || []).map((c, i) => ({ i, name: String(c.name), type: c.type }));
    return { dates: cols.filter((c) => c.type === "date"), numbers: cols.filter((c) => c.type === "integer" || c.type === "decimal") };
  }

  const whole = (s, min, max) => { const x = String(s == null ? "" : s).trim(); return /^\d+$/.test(x) && +x >= min && +x <= max; };

  // why the forecast cannot start ("" = it can); st = { info, model, busy, steps, season }
  function whyNot(st) {
    if (st.busy) return "sheet_why_busy";
    if (!st.info) return "fc_why_table";
    if (!columnsOf(st.info).numbers.length) return "fc_why_number";
    if (!whole(st.steps, 1, (st.model && st.model.max_steps) || 365)) return "fc_why_steps";
    if (String(st.season || "").trim() && !whole(st.season, 2, 1e6)) return "fc_why_season";
    if (!st.model) return "fc_why_loading";
    if (st.model.installing) return "fc_why_installing";
    if (!st.model.installed) return "fc_why_model";
    return "";
  }

  // the body of the request
  function bodyOf(f) {
    const b = { id: f.id, value: Number(f.value), steps: Number(f.steps) };
    if (f.date !== "" && f.date != null) { b.date = Number(f.date); if (f.repeat) b.repeat = f.repeat; }
    if (String(f.season || "").trim()) b.season = Number(f.season);
    return b;
  }

  // the text key of the verdict, and the mean error of the better simple rule
  function verdictOf(res) {
    const c = res && res.check;
    if (!c) return { key: "fc_v_none", best: null };
    const best = res.rule === "season" ? c.season : c.last;
    return { key: { model: "fc_v_model", simple: "fc_v_simple", same: "fc_v_same" }[c.verdict] || "fc_v_same", best };
  }

  // round numbers for the axis that cover lo..hi
  function ticks(lo, hi) {
    if (!(hi > lo)) { const d = Math.abs(lo) > 0 ? Math.abs(lo) * 0.1 : 1; lo -= d; hi += d; }
    const raw = (hi - lo) / 4, p = Math.pow(10, Math.floor(Math.log10(raw))), step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw * 0.999);
    const out = [];
    for (let k = Math.floor(lo / step + 1e-9); ; k++) { out.push(Number((k * step).toPrecision(12))); if (k * step >= hi - step * 1e-9) return out; }
  }

  // everything the chart draws, as numbers and path strings; the past is cut to a few times the forecast so that the forecast can be seen
  function chartOf(res) {
    const past = res.history.slice(-Math.max(60, 3 * res.forecast.length)), fc = res.forecast, n = past.length + fc.length;
    const all = past.map((p) => p[1]).concat(fc.flatMap((f) => [f.low, f.mid, f.high, f.simple])).filter((v) => v != null);
    const ys = ticks(Math.min(...all), Math.max(...all)), lo = ys[0], hi = ys[ys.length - 1];
    const r1 = (v) => Math.round(v * 10) / 10;
    const x = (i) => r1(PAD.l + ((W - PAD.l - PAD.r) * i) / Math.max(1, n - 1)), y = (v) => r1(PAD.t + ((H - PAD.t - PAD.b) * (hi - v)) / (hi - lo));
    // a gap breaks the line; a value alone between two gaps is a dot
    let d = "", dots = [], open = false;
    past.forEach((p, i) => {
      if (p[1] == null) { open = false; return; }
      const next = past[i + 1];
      if (!open && !(next && next[1] != null) && i < past.length - 1) dots.push([x(i), y(p[1])]);
      d += (open ? "L" : "M") + x(i) + " " + y(p[1]);
      open = true;
    });
    const last = past[past.length - 1][1], at = past.length - 1;
    // the lines of the forecast start at the last known value
    const line = (k) => "M" + x(at) + " " + y(last) + fc.map((f, i) => "L" + x(at + 1 + i) + " " + y(f[k])).join("");
    const band = line("high") + fc.map((f, i) => "L" + x(at + 1 + i) + " " + y(f.low)).reverse().join("") + "Z";
    const points = past.map((p, i) => ({ x: x(i), label: p[0], value: p[1] })).concat(fc.map((f, i) => ({ x: x(at + 1 + i), label: f.label, f })));
    return { past: d, dots, band, mid: line("mid"), simple: line("simple"), split: x(at), ticks: ys.map((v) => ({ v, y: y(v) })), points, from: past[0][0], to: fc[fc.length - 1].label };
  }

  // the point nearest to a place on the chart
  function nearest(points, x) {
    return points.reduce((a, b) => (Math.abs(b.x - x) < Math.abs(a.x - x) ? b : a));
  }

  // a cell of the CSV file: quoted when needed; a text that a spreadsheet would run as a formula gets a quote in front
  function cell(v, isText) {
    let s = String(v == null ? "" : v);
    if (isText && /^[=+\-@\t\r]/.test(s)) s = "'" + s;
    return /[",\r\n;]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
  }
  // `words`: the names of the columns { step, low, mid, high, simple }
  function csvOf(res, words) {
    const num = (v) => Number(v).toFixed(res.decimals), nl = "\r\n";
    const rows = [["step", "low", "mid", "high", "simple"].map((k) => cell(words[k], true)).join(",")];
    for (const f of res.forecast) rows.push([cell(f.label, true), num(f.low), num(f.mid), num(f.high), num(f.simple)].join(","));
    return "\ufeff" + rows.join(nl) + nl; // with the mark, so that Excel reads the accents
  }

  function codeOf(message) {
    try { return String(JSON.parse(String(message)).code || ""); } catch (e) { return ""; }
  }

  const Logic = { W, H, columnsOf, whyNot, bodyOf, verdictOf, ticks, chartOf, nearest, cell, csvOf, codeOf };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the window
  const S = { info: null, model: null, res: null, asked: "", ctl: null, sig: "" };
  let dlg = null, E = null, timer = 0;

  const T = (k, o) => String(t(k)).replace(/\{(\w+)\}/g, (_, x) => (o && o[x] != null ? o[x] : "{" + x + "}"));
  const num = (v, d) => Number(v).toLocaleString(LANG, { maximumFractionDigits: d == null ? S.res.decimals : d });
  // a mean error may be smaller than the last decimal of the column
  const err = (v) => Number(v).toLocaleString(LANG, { maximumSignificantDigits: 3 });
  const pct = (v) => Math.round(v * 100) + "%";

  function injectCss() {
    if (document.getElementById("forecast-css")) return;
    document.head.append(h("style", { id: "forecast-css" }, `
      #fcdlg { width:min(860px,96vw); max-height:92vh; overflow:auto; }
      #fcdlg .fc-row { display:flex; flex-wrap:wrap; align-items:end; gap:8px 14px; margin-top:8px; }
      #fcdlg .fc-row label { display:flex; flex-direction:column; gap:3px; max-width:100%; }
      #fcdlg select { max-width:min(280px,80vw); }
      #fcdlg input[type=text] { width:7em; }
      #fcdlg .fc-err { color:var(--err); overflow-wrap:anywhere; }
      #fcdlg .fc-err:empty { display:none; }
      #fcdlg .fc-say { border:1px solid var(--line); border-inline-start:4px solid var(--accent); border-radius:8px; padding:8px 12px; margin:10px 0; }
      #fcdlg .fc-say.simple { border-inline-start-color:var(--err); }
      #fcdlg .fc-say p { margin:4px 0; }
      #fcdlg svg { display:block; width:100%; height:auto; direction:ltr; }
      #fcdlg svg text { fill:var(--muted); font-size:12px; }
      #fcdlg .fc-grid { stroke:var(--line); }
      #fcdlg .fc-split, #fcdlg .fc-cross { stroke:var(--field); stroke-dasharray:2 3; }
      #fcdlg .fc-past { fill:none; stroke:var(--fg); stroke-width:2; stroke-linejoin:round; }
      #fcdlg .fc-dot { fill:var(--fg); }
      #fcdlg .fc-band { fill:var(--accent); fill-opacity:.2; }
      #fcdlg .fc-mid { fill:none; stroke:var(--accent); stroke-width:2; stroke-linejoin:round; }
      #fcdlg .fc-simple { fill:none; stroke:var(--muted); stroke-width:2; stroke-dasharray:6 4; }
      #fcdlg .fc-legend { display:flex; flex-wrap:wrap; gap:4px 16px; font-size:.85rem; margin:4px 0; }
      #fcdlg .fc-legend svg { display:inline-block; width:26px; height:12px; vertical-align:middle; margin-inline-end:5px; }
      #fcdlg .fc-scroll { overflow:auto; max-height:20rem; border:1px solid var(--line); border-radius:8px; }
      #fcdlg table { border-collapse:collapse; font-size:.85rem; width:100%; }
      #fcdlg caption { text-align:start; font-weight:600; padding:6px 8px; }
      #fcdlg th, #fcdlg td { border-bottom:1px solid var(--line); padding:3px 8px; text-align:end; font-variant-numeric:tabular-nums; }
      #fcdlg th:first-child, #fcdlg td:first-child { text-align:start; }
    `));
  }

  // an element of the drawing (h() makes HTML elements only)
  function s(tag, props, ...kids) {
    const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(props || {})) e.setAttribute(k, v);
    e.append(...kids);
    return e;
  }

  const p = (cls, key) => h("p", { class: cls, "data-i18n": key }, t(key));
  const button = (id, cls, key, on) => h("button", { type: "button", id, class: cls, "data-i18n": key, onclick: on }, t(key));
  const field = (key, el) => h("label", { for: el.id }, h("span", { "data-i18n": key }, t(key)), el);
  const option = (value, key) => h("option", { value, "data-i18n": key }, t(key));

  function build() {
    injectCss();
    E = {
      model: h("div", { id: "fc-model" }),
      value: h("select", { id: "fc-value" }),
      date: h("select", { id: "fc-date" }),
      repeat: h("select", { id: "fc-repeat" }, option("", "fc_repeat_no"), option("sum", "fc_repeat_sum"), option("mean", "fc_repeat_mean")),
      steps: h("input", { type: "text", inputmode: "numeric", id: "fc-steps", maxlength: "4", value: "12", "aria-describedby": "fc-why" }),
      season: h("input", { type: "text", inputmode: "numeric", id: "fc-season", maxlength: "6", "aria-describedby": "fc-season-hint fc-why" }),
      why: h("p", { class: "hint", id: "fc-why" }),
      work: h("p", { class: "hint", id: "fc-work" }),
      err: h("p", { class: "fc-err", id: "fc-err" }),
      out: h("div", { id: "fc-out", role: "group", "aria-labelledby": "fc-title" }),
      run: button("fc-run", "btn", "fc_run", () => run()),
      stop: button("fc-stop", "btn sec", "chat_stop", () => { if (S.ctl) S.ctl.abort(); }),
    };
    E.repeatBox = field("fc_repeat", E.repeat);
    for (const x of [E.value, E.date, E.repeat]) x.onchange = () => paint();
    for (const x of [E.steps, E.season]) {
      x.oninput = () => paint();
      x.onkeydown = (e) => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); run(); } };
    }
    dlg = h("dialog", { id: "fcdlg", "aria-labelledby": "fc-title" },
      h("h2", { id: "fc-title", "data-i18n": "fc_title" }, t("fc_title")),
      p("", "fc_intro"), p("", "fc_promise"), E.model,
      h("div", { class: "fc-row" }, field("fc_value", E.value), field("fc_date", E.date), E.repeatBox),
      h("div", { class: "fc-row" }, field("fc_steps", E.steps), field("fc_season", E.season)),
      h("p", { class: "hint", id: "fc-season-hint", "data-i18n": "fc_season_hint" }, t("fc_season_hint")),
      h("div", { class: "fc-row" }, E.run, E.stop), E.why, E.work, E.err, E.out);
    document.body.append(dlg);
    if (typeof addCloseX === "function") addCloseX(dlg);
    dlg.addEventListener("close", () => { if (S.ctl) S.ctl.abort(); clearInterval(timer); timer = 0; });
  }

  function setErr(msg) { E.err.textContent = msg || ""; if (msg) announce(msg); }
  const failed = (e) => { if (!e || e.name !== "SessionError") setErr(String(tm(e && e.message))); };

  // ---------- the model card
  async function refresh() {
    try { S.model = await (await api("/forecast/model")).json(); } catch (e) { failed(e); return; }
    paintModel(); paint();
  }

  function paintModel() {
    const m = S.model;
    if (!m) return;
    const dl = (typeof DL !== "undefined" && DL && DL[m.job]) || null;
    const pc = dl && dl.total ? Math.min(100, Math.round((100 * (dl.done || 0)) / dl.total)) : 0;
    const sig = [LANG, m.installed, m.installing, pc, dl && dl.state === "error" ? dl.message : ""].join("|");
    if (sig === S.sig) return; // an unchanged card is left alone: a rebuild would take the keyboard focus away
    const was = S.sig.split("|"), size = (m.size / 1e6).toFixed(0) + " MB";
    S.sig = sig;
    const held = E.model.contains(document.activeElement);
    const kids = [h("p", { class: "hint" }, T("fc_model", { name: m.name, size, license: m.license }))];
    if (m.installed) {
      kids.push(h("div", { class: "fc-row" }, h("span", { class: "hint" }, T("fc_installed")), button("fc-delete", "btn sec sm", "fc_delete", () => post("/forecast/delete").then(refresh).catch(failed))));
      if (was[2] === "true") announce(T("fc_installed"));
    } else if (m.installing) kids.push(h("p", { class: "hint" }, T("fc_downloading", { percent: pc })));
    else {
      if (dl && dl.state === "error") kids.push(h("p", { class: "fc-err" }, String(tm(dl.message))));
      const b = button("fc-download", "btn sm", "fc_download", () => post("/forecast/download").then(() => { setErr(""); if (typeof pollDownloads === "function") pollDownloads(); return refresh(); }).catch(failed));
      b.removeAttribute("data-i18n"); // the text has the size in it
      b.textContent = T("fc_download", { size });
      kids.push(b);
    }
    kids.push(h("details", {}, h("summary", {}, T("fc_about")), h("p", { class: "hint" }, T("fc_experimental")),
      h("ul", { class: "hint" }, ...m.credits.map((c) => h("li", {}, c))), h("p", { class: "hint" }, h("a", { href: safeHref(m.license_url), target: "_blank", rel: "noopener noreferrer" }, m.license))));
    const box = typeof licenceBox === "function" ? licenceBox(m.license, "", m.license_url) : null;
    if (box) kids.push(box);
    E.model.replaceChildren(...kids);
    if (held) (E.model.querySelector("button") || E.steps).focus();
  }

  // ---------- the form
  function fillColumns() {
    const c = columnsOf(S.info), opt = (x) => h("option", { value: String(x.i), dir: "auto" }, x.name);
    E.value.replaceChildren(...c.numbers.map(opt));
    E.date.replaceChildren(option("", "fc_date_none"), ...c.dates.map(opt));
    if (c.dates.length) E.date.value = String(c.dates[0].i);
    E.repeat.value = "";
    E.season.value = "";
  }

  const form = () => ({ id: S.info && S.info.id, value: E.value.value, date: E.date.value, repeat: E.repeat.value, steps: E.steps.value, season: E.season.value });
  const same = () => JSON.stringify(bodyOf(form())) === S.asked;

  function paint() {
    const why = whyNot({ info: S.info, model: S.model, busy: !!S.ctl, steps: E.steps.value, season: E.season.value });
    E.run.disabled = !!why;
    E.why.textContent = why && !S.ctl ? T(why, { max: String((S.model && S.model.max_steps) || 365) }) : "";
    E.repeatBox.hidden = E.date.value === "";
    E.work.textContent = S.ctl ? T("fc_working") : "";
    E.stop.hidden = !S.ctl;
    const old = document.getElementById("fc-stale");
    if (old) old.textContent = S.res && !same() ? T("fc_stale") : "";
  }

  async function run() {
    if (E.run.disabled) return;
    const body = bodyOf(form()), ctl = new AbortController();
    S.ctl = ctl; setErr(""); paint(); announce(T("fc_working"));
    try {
      const res = await (await post("/forecast/run", body, ctl.signal)).json();
      S.res = res; S.asked = JSON.stringify(body);
      paintOut();
      announce(verdictText());
    } catch (e) {
      if (ctl.signal.aborted) { if (dlg.open) announce(T("fc_stopped")); }
      else {
        if (codeOf(e && e.message) === "err_sheet_unknown") S.info = null;
        failed(e);
        if (codeOf(e && e.message) === "err_fc_repeated") E.repeat.focus();
      }
    } finally { S.ctl = null; paint(); }
  }

  // ---------- the answer
  const ruleName = () => (S.res.rule === "season" ? T("fc_rule_season", { n: num(S.res.season, 0) }) : T("fc_rule_last"));
  function verdictText() {
    const v = verdictOf(S.res);
    return T(v.key, { rule: ruleName(), model: S.res.check ? err(S.res.check.model) : "", best: v.best == null ? "" : err(v.best) });
  }

  function details() {
    const r = S.res, c = r.check, out = [];
    if (c) {
      out.push(T("fc_check_how", { windows: num(c.windows, 0), each: num(c.each, 0), hidden: num(c.hidden, 0) }));
      out.push(T("fc_check_errors", { model: err(c.model), last: err(c.last) }) + (c.season == null ? "" : " " + T("fc_check_season", { season: err(c.season) })));
      out.push(T("fc_check_inside", { inside: pct(c.inside) }));
    }
    out.push(T("fc_u_" + r.step.unit, { n: num(r.step.every, 0) }));
    out.push(r.season ? T("fc_season_" + r.season_from, { n: num(r.season, 0) }) : T("fc_season_none"));
    if (r.gaps) out.push(T("fc_gaps", { n: num(r.gaps, 0) }));
    if (r.skipped) out.push(T("fc_skipped", { n: num(r.skipped, 0) }));
    if (r.used < r.points + r.gaps) out.push(T("fc_used", { n: num(r.used, 0) }));
    return out;
  }

  function drawing() {
    const r = S.res, c = chartOf(r), f = r.forecast, end = f[f.length - 1];
    const label = T("fc_chart_label", { column: r.column, from: c.from, to: c.to, low: num(end.low), mid: num(end.mid), high: num(end.high) });
    const cross = s("line", { class: "fc-cross", y1: PAD.t, y2: H - PAD.b, visibility: "hidden" });
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": label },
      ...c.ticks.map((k) => s("g", {}, s("line", { class: "fc-grid", x1: PAD.l, x2: W - PAD.r, y1: k.y, y2: k.y }), s("text", { x: PAD.l - 8, y: k.y + 4, "text-anchor": "end" }, num(k.v, 6)))),
      s("text", { x: PAD.l, y: H - 8 }, String(c.from)), s("text", { x: W - PAD.r, y: H - 8, "text-anchor": "end" }, String(c.to)),
      s("line", { class: "fc-split", x1: c.split, x2: c.split, y1: PAD.t, y2: H - PAD.b }),
      s("path", { class: "fc-band", d: c.band }), s("path", { class: "fc-simple", d: c.simple }), s("path", { class: "fc-past", d: c.past }),
      ...c.dots.map((d) => s("circle", { class: "fc-dot", cx: d[0], cy: d[1], r: 2.5 })), s("path", { class: "fc-mid", d: c.mid }), cross);
    // what is under the mouse, in words below the chart (the table has the same numbers for the keyboard)
    const read = h("p", { class: "hint", "aria-hidden": "true" }, T("fc_hover"));
    svg.onpointermove = (e) => {
      const b = svg.getBoundingClientRect(), pt = nearest(c.points, ((e.clientX - b.left) * W) / b.width);
      cross.setAttribute("x1", pt.x); cross.setAttribute("x2", pt.x); cross.setAttribute("visibility", "visible");
      read.textContent = pt.f ? T("fc_hover_future", { label: pt.label, low: num(pt.f.low), mid: num(pt.f.mid), high: num(pt.f.high) }) : pt.label + ": " + (pt.value == null ? T("fc_no_value") : num(pt.value));
    };
    svg.onpointerleave = () => { cross.setAttribute("visibility", "hidden"); read.textContent = T("fc_hover"); };
    const key = (cls, k) => h("span", {}, s("svg", { viewBox: "0 0 26 12", "aria-hidden": "true" }, cls === "fc-band" ? s("rect", { class: cls, width: 26, height: 12 }) : s("line", { class: cls, x1: 0, x2: 26, y1: 6, y2: 6 })), T(k));
    return [svg, h("div", { class: "fc-legend" }, key("fc-past", "fc_l_past"), key("fc-mid", "fc_l_mid"), key("fc-band", "fc_l_band"), key("fc-simple", "fc_l_simple")), read];
  }

  const words = () => ({ step: S.res.date_column || T("fc_t_step"), low: T("fc_t_low"), mid: T("fc_t_mid"), high: T("fc_t_high"), simple: T("fc_t_simple", { rule: ruleName() }) });

  function paintOut() {
    const r = S.res;
    if (!r) { E.out.replaceChildren(); return; }
    const w = words(), v = verdictOf(r);
    const table = h("table", {}, h("caption", {}, T("fc_table", { column: r.column })),
      h("thead", {}, h("tr", {}, ...["step", "low", "mid", "high", "simple"].map((k) => h("th", { scope: "col" }, w[k])))),
      h("tbody", {}, ...r.forecast.map((f) => h("tr", {}, h("th", { scope: "row" }, f.label), ...["low", "mid", "high", "simple"].map((k) => h("td", {}, num(f[k])))))));
    E.out.replaceChildren(
      h("p", { class: "hint", id: "fc-stale" }),
      h("div", { class: "fc-say" + (v.key === "fc_v_simple" ? " simple" : "") }, h("p", {}, h("strong", {}, verdictText())), h("p", {}, T("fc_promise"))),
      ...drawing(),
      h("p", { class: "hint" }, T("fc_band_means")),
      h("div", { class: "fc-scroll", tabindex: "0", role: "region", "aria-label": T("fc_table", { column: r.column }) }, table),
      h("div", { class: "fc-row" }, button("fc-csv", "btn sec sm", "fc_csv", download)),
      h("details", { open: "" }, h("summary", {}, T("fc_details")), h("ul", { class: "hint" }, ...details().map((x) => h("li", {}, x)))));
  }

  function download() {
    const a = h("a", { href: URL.createObjectURL(new Blob([csvOf(S.res, words())], { type: "text/csv" })), download: "buriti-forecast.csv" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 10000);
  }

  // called by the spreadsheet panel; `info` = the table that is open there (or null)
  window.forecastOpen = function (info) {
    if (!dlg) build();
    if ((info && info.id) !== (S.info && S.info.id) || !info) { S.info = info || null; S.res = null; fillColumns(); paintOut(); }
    setErr(""); paint();
    if (!dlg.open) dlg.showModal();
    refresh();
    // follows the download while the window is open
    if (!timer) timer = setInterval(() => { if (S.model && S.model.installing) refresh(); }, 1500);
    (S.info ? E.value : dlg.querySelector("button")).focus();
  };
  window.forecastRelang = function () { if (dlg) { paintModel(); paintOut(); paint(); } };
})();
