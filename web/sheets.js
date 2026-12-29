// Ask a spreadsheet (A24-SHEETS): a panel in the chat. The person attaches a CSV or XLSX file, sees the columns the program found (names, types, three sample
// rows: the same that the model is told, never the whole file), writes a question, and gets the answer with the query in plain words, the result rows
// and the source rows that were used. The query is written by the loaded model but CHECKED and RUN by the program (src/sheetq.rs), so the card says so:
// "computed by Buriti, not guessed by the model". Routes: POST /api/sheets/open, /ask, /close. Nothing is stored on disk.
// The pure logic is at the top and is exported for tools/sheets.test.js; the DOM part starts after the `module.exports` guard.
// Accessibility: real buttons and labelled fields, text goes in with textContent (never HTML), the result is announced once per answer through announce(),
// the tables have a caption, column headers with scope and sit in a focusable scroll region (they scroll sideways on a phone), no section element inside the screen
// (the page CSS hides it): groups are div role="group".
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const MAX_FILE_BYTES = 10 * 1024 * 1024; // the same as src/sheets/mod.rs
  const MAX_QUESTION_CHARS = 1000; // the same as src/sheets/ask.rs
  const USED_ROWS = 20; // the same as src/sheetq.rs

  // "csv" | "xlsx" | "xls" | "" by the file name (the server looks at the content too)
  function fileKind(name) {
    const m = /\.([A-Za-z0-9]+)$/.exec(String(name || "").trim());
    const ext = m ? m[1].toLowerCase() : "";
    if (ext === "csv" || ext === "tsv" || ext === "txt") return "csv";
    if (ext === "xlsx" || ext === "xlsm") return "xlsx";
    if (ext === "xls") return "xls";
    return "";
  }

  // why a file cannot be sent ("" = it can): an error key of the page
  function whyNotOpen(file) {
    if (!file) return "sheet_why_file";
    const k = fileKind(file.name);
    if (k === "xls") return "err_sheet_xls";
    if (k === "") return "sheet_why_kind";
    if (file.size > MAX_FILE_BYTES) return "err_sheet_big";
    return "";
  }

  function openPath(name, sheet, header) {
    const q = ["name=" + encodeURIComponent(String(name || ""))];
    if (sheet) q.push("sheet=" + encodeURIComponent(sheet));
    if (header === true || header === false) q.push("header=" + header);
    return "/sheets/open?" + q.join("&");
  }

  // why the Ask button is off ("" = it can ask); st = { info, question, busy }
  function whyNotAsk(st) {
    if (st.busy) return "sheet_why_busy";
    if (!st.info) return "sheet_why_file";
    const q = String(st.question || "").trim();
    if (!q) return "sheet_why_question";
    if (q.length > MAX_QUESTION_CHARS) return "sheet_why_long";
    return "";
  }

  // the schema preview: one row per column with its type and up to three sample values
  function schemaRows(info) {
    const cols = (info && info.columns) || [];
    const sample = (info && info.sample) || [];
    return cols.map((c, i) => ({ name: c.name, type: c.type, examples: sample.map((r) => String(r[i] == null ? "" : r[i])).filter((x) => x !== "") }));
  }

  const isNumType = (ty) => ty === "integer" || ty === "decimal";
  // numbers are written from the right edge so the digits line up; everything else from the start
  const alignOf = (ty) => (isNumType(ty) ? "end" : "start");

  // the table of a result: header cells and body cells with their alignment (the DOM part only paints it)
  function tableModel(columns, rows) {
    const cols = columns || [];
    return {
      head: cols.map((c) => ({ text: c.name, align: alignOf(c.type) })),
      body: (rows || []).map((r) => cols.map((c, i) => ({ text: r[i] == null || r[i] === "" ? "" : String(r[i]), align: alignOf(c.type), empty: r[i] == null || r[i] === "" }))),
    };
  }

  // "first 20 of 134 rows were used" as { key, vars } (the page translates the key)
  function usedNote(res) {
    const shown = (res.used || []).length;
    const total = res.matched == null ? shown : res.matched;
    return { key: shown < total ? "sheet_used_part" : "sheet_used_all", vars: { shown: String(shown), total: String(total) } };
  }

  // "12 of 40 results" when the result was cut, else nothing
  function resultNote(res) {
    const shown = (res.rows || []).length;
    if (res.total_rows != null && res.total_rows > shown) return { key: "sheet_result_cut", vars: { shown: String(shown), total: String(res.total_rows) } };
    return null;
  }

  // a result is painted again only when this changes (a repaint loses the keyboard focus and announces twice)
  function resultSig(res) {
    return res ? JSON.stringify([res.answer, res.plain, res.columns, res.rows, res.total_rows, res.matched, res.retried, res.repairs, (res.used || []).length, res.warnings, res.cols_used, res.table_rows, res.choose]) : "";
  }

  // the line of the plain-words list of one part: the text is English from the program (it names the columns the person knows)
  const planLines = (res) => ((res && res.plain) || []).map((s) => String(s));

  // models of 3 billion parameters or fewer often write queries that the checks refuse (measured 2026-12-20: 0 of 8 for a 0.6B, 5 of 8 for a 1.5B).
  // The catalog says how many parameters a model has; for a model it does not know, a file under about 2.5 GB (3 billion parameters at 4 bits) is the fallback
  const SMALL_MODEL_PARAMS_B = 3;
  const SMALL_MODEL_BYTES = 2.5 * 1024 * 1024 * 1024;

  // the server refused the question because the checks did not accept the query the model wrote (not a file or engine problem); `message` is the coded error text
  function isRefusal(message) {
    try {
      const o = JSON.parse(String(message == null ? "" : message));
      return !!o && (o.code === "err_sheet_query" || o.code === "err_sheet_model");
    } catch (e) { return false; }
  }

  // bytes of the chat model that is set (a model of the list); null when it cannot be known cheaply (a file picked by path, no list yet)
  function modelBytes(settings, models) {
    if (!settings || settings.model_path || !settings.model || !Array.isArray(models)) return null;
    const m = models.find((x) => x && x.name === settings.model);
    return m && typeof m.size === "number" && m.size > 0 ? m.size : null;
  }

  // billions of parameters from the catalog text of a model ("4.2B", "258M", "35B-A3B": the leading number); null when it is not a number
  function parseParamsB(text) {
    const m = /^\s*(\d+(?:\.\d+)?)\s*([BbMm])/.exec(String(text == null ? "" : text));
    if (!m) return null;
    const v = parseFloat(m[1]);
    return m[2].toLowerCase() === "m" ? v / 1000 : v;
  }

  // billions of parameters of the chat model that is set, from the catalog by its file name; null when the catalog does not know it
  function modelParamsB(settings, catalog) {
    if (!settings || !Array.isArray(catalog)) return null;
    const f = String(settings.model_path || settings.model || "").split(/[\\/]/).pop().toLowerCase();
    if (!f) return null;
    const e = catalog.find((x) => x && String(x.file || "").toLowerCase() === f);
    return e ? parseParamsB(e.params) : null;
  }

  // is the model small for questions about a spreadsheet? By parameters when the catalog knows them, else by the size of the file
  function isSmallModel(o) {
    if (typeof o.paramsB === "number") return o.paramsB <= SMALL_MODEL_PARAMS_B;
    return typeof o.bytes === "number" && o.bytes < SMALL_MODEL_BYTES;
  }

  // the calm notice about small models: with every refusal, and once when a file is attached while a small model is set
  function showSmallNote(o) {
    if (o.refused) return true;
    return !!o.firstAttach && isSmallModel(o);
  }

  // what the program changed in the query before running it, one sentence each (English, from the program, like the plain-words lines)
  const repairLines = (res) => ((res && res.repairs) || []).map((s) => String(s));

  // what the question names and the query leaves out (A34): one English sentence each, from the program; the answer is shown WITH them, never as a confident number
  const warningLines = (res) => ((res && res.warnings) || []).map((s) => String(s));

  const ROLE_KEYS = { shown: "sheet_role_shown", aggregate: "sheet_role_aggregate", filter: "sheet_role_filter", group: "sheet_role_group" };

  // the columns the query used: name, type and the keys of what it did with each (the page translates the keys)
  function colsUsedModel(res) {
    return ((res && res.cols_used) || []).map((c) => ({ name: String(c.name), type: String(c.type), roleKeys: (c.roles || []).map((r) => ROLE_KEYS[r]).filter(Boolean) }));
  }

  // "2 of 40 rows matched" / "all 40 rows were used" as { key, vars }; null when the server did not say
  function matchedNote(res) {
    if (!res || res.matched == null || res.table_rows == null) return null;
    return { key: res.matched === res.table_rows ? "sheet_matched_all" : "sheet_matched", vars: { matched: String(res.matched), total: String(res.table_rows) } };
  }

  // a word of the question that fits several columns: the person picks one (no number is shown for a guess); null for a normal answer
  function chooseOf(res) {
    const c = res && res.choose;
    if (!c || !Array.isArray(c.options) || !c.options.length) return null;
    return { word: String(c.word), options: c.options.map((o) => ({ name: String(o.name), type: String(o.type) })) };
  }

  // the question again with the column written in it (the server then reads the column as named, so the word is no longer ambiguous)
  const chooseQuestion = (question, word, col) => String(question || "").trim() + " (" + word + ': "' + col + '")';

  const Logic = { MAX_FILE_BYTES, MAX_QUESTION_CHARS, USED_ROWS, SMALL_MODEL_BYTES, SMALL_MODEL_PARAMS_B, parseParamsB, modelParamsB, isSmallModel, fileKind, whyNotOpen, openPath, whyNotAsk, schemaRows, isNumType, alignOf, tableModel, usedNote, resultNote, resultSig, planLines, isRefusal, modelBytes, showSmallNote, repairLines, warningLines, colsUsedModel, matchedNote, chooseOf, chooseQuestion };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the panel
  const S = { info: null, file: null, question: "", busy: false, res: null, err: "", sig: "" };
  let smallEl = null, smallSeen = false, panel = null, fileInput = null, btn = null, qEl = null, askBtn = null, whyEl = null, schemaBox = null, resBox = null, nameEl = null, sheetSel = null, headEl = null, errEl = null;

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);
  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message));
  const say = (m) => { if (typeof announce === "function") announce(m); };

  function injectCss() {
    if (document.getElementById("sheet-css")) return;
    document.head.append(h("style", { id: "sheet-css" }, `
      #sheet-panel { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px 14px; margin:0 0 8px; max-height:70vh; overflow:auto; }
      #sheet-panel[hidden] { display:none; }
      #sheet-panel h3 { margin:0; font-size:1rem; }
      #sheet-panel .sh-top { display:flex; align-items:center; justify-content:space-between; gap:8px; }
      #sheet-panel .sh-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-top:8px; }
      #sheet-panel .sh-row label { display:flex; align-items:center; gap:6px; }
      #sheet-panel .sh-ask { display:flex; gap:8px; margin-top:8px; }
      #sheet-panel .sh-ask input[type=text] { flex:1; min-width:0; }
      #sheet-panel .sh-err { color:var(--err); margin:6px 0 0; overflow-wrap:anywhere; }
      #sheet-panel .sh-scroll { overflow-x:auto; margin-top:6px; max-width:100%; }
      #sheet-panel table { border-collapse:collapse; font-size:.85rem; }
      #sheet-panel caption { text-align:start; font-weight:600; padding:4px 0; }
      #sheet-panel th, #sheet-panel td { border:1px solid var(--line); padding:3px 8px; vertical-align:top; }
      #sheet-panel th { background:var(--bg); text-align:start; }
      #sheet-panel td.end, #sheet-panel th.end { text-align:end; font-variant-numeric:tabular-nums; }
      #sheet-panel td.sh-empty { color:var(--muted); }
      #sheet-panel .sh-answer { font-size:1.05rem; font-weight:600; margin:10px 0 2px; overflow-wrap:anywhere; }
      #sheet-panel .sh-computed { color:var(--muted); font-size:.85rem; margin:0 0 6px; }
      #sheet-panel ul.sh-plan { margin:4px 0 4px 1.1rem; padding:0; }
      #sheet-panel .sh-warn { border:1px solid var(--err); border-radius:8px; padding:4px 10px; margin:8px 0; }
      #sheet-panel .sh-warn h4 { margin:4px 0; color:var(--err); }
      #sheet-panel .sh-choose { display:flex; flex-wrap:wrap; gap:8px; margin:6px 0; }
      #sheet-panel pre.sh-json { white-space:pre-wrap; word-break:break-word; max-height:14rem; overflow:auto; border:1px solid var(--line); border-radius:8px; padding:6px; }
      @media (max-width:600px) { #sheet-panel { padding:8px 10px; max-height:75vh; } #sheet-panel .sh-ask { flex-direction:column; } #sheet-panel .sh-ask .btn { width:100%; } }
    `));
  }

  const ICON = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" focusable="false"><rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M3 15h18M9 4v16"/></svg>';

  function buildShell() {
    const form = document.getElementById("chat-form");
    const attach = document.getElementById("attach-btn");
    const row = form && form.querySelector(".inputrow");
    if (!form || !attach || !row) return false;
    injectCss();
    btn = h("button", { class: "btn sec", id: "sheet-btn", type: "button", "data-i18n-aria": "sheet_btn", "aria-expanded": "false", "aria-controls": "sheet-panel" });
    btn.innerHTML = ICON;
    btn.append(h("span", {}, t("sheet_btn"))); // the label shows in the paperclip menu
    btn.setAttribute("aria-label", t("sheet_btn"));
    if (btn.lastChild) btn.lastChild.textContent = t("sheet_btn");
    btn.dataset.tip = t("sheet_btn"); // the tooltip of the other buttons of the input row (CSS [data-tip])
    btn.onclick = () => togglePanel();
    // the fourth item of the menu of the paperclip; without that menu (an older page) it stays beside the paperclip
    const menu = document.getElementById("attach-menu");
    if (menu) { btn.setAttribute("role", "menuitem"); menu.append(btn); } else ((attach.closest && attach.closest(".attach-wrap")) || attach).after(btn);
    fileInput = h("input", { type: "file", id: "sheet-file", accept: ".csv,.tsv,.txt,.xlsx,.xlsm,.xls", hidden: "" });
    fileInput.onchange = () => { const f = fileInput.files && fileInput.files[0]; fileInput.value = ""; if (f) openFile(f, null, null); };

    nameEl = h("span", { id: "sheet-name", class: "hint" });
    sheetSel = h("select", { id: "sheet-sheet", "data-i18n-aria": "sheet_sheet", hidden: "" });
    sheetSel.setAttribute("aria-label", t("sheet_sheet"));
    sheetSel.onchange = () => { if (S.file) openFile(S.file, sheetSel.value, null); };
    headEl = h("input", { type: "checkbox", id: "sheet-header" });
    headEl.onchange = () => { if (S.file) openFile(S.file, S.info && S.info.sheet ? S.info.sheet : null, headEl.checked); };
    const headLbl = h("label", { id: "sheet-header-row", hidden: "" }, headEl, h("span", { "data-i18n": "sheet_header" }, t("sheet_header")));
    const pick = h("button", { class: "btn sec sm", type: "button", id: "sheet-pick", "data-i18n": "sheet_pick" }, t("sheet_pick"));
    pick.onclick = () => fileInput.click();
    const close = h("button", { class: "btn sec sm", type: "button", id: "sheet-close", "data-i18n": "sheet_close" }, t("sheet_close"));
    close.onclick = () => closePanel();
    errEl = h("p", { class: "sh-err", id: "sheet-err", hidden: "" });
    smallEl = h("p", { class: "hint", id: "sheet-small", hidden: "" });
    schemaBox = h("div", { id: "sheet-schema" });
    qEl = h("input", { type: "text", id: "sheet-q", maxlength: String(MAX_QUESTION_CHARS), "data-i18n-aria": "sheet_q" });
    qEl.setAttribute("aria-label", t("sheet_q"));
    qEl.placeholder = t("sheet_q_ph");
    qEl.oninput = () => { S.question = qEl.value; paintAsk(); };
    qEl.onkeydown = (e) => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); ask(); } };
    askBtn = h("button", { class: "btn", type: "button", id: "sheet-ask", "data-i18n": "sheet_ask" }, t("sheet_ask"));
    askBtn.onclick = () => ask();
    whyEl = h("p", { class: "hint", id: "sheet-why" });
    // the program screen (web/interp.js, ROADMAP 88): for what one query cannot say; it starts with the table that is open here
    const prog = h("button", { class: "btn sec sm", type: "button", id: "sheet-program", "data-i18n": "ipr_btn", "aria-describedby": "sheet-program-hint" }, t("ipr_btn"));
    prog.onclick = () => { if (window.interpOpen) window.interpOpen(S.info); };
    // the forecast window (web/forecast.js, ROADMAP 95), for the table that is open here
    const fore = h("button", { class: "btn sec sm", type: "button", id: "sheet-forecast", "data-i18n": "fc_btn", "aria-describedby": "sheet-forecast-hint" }, t("fc_btn"));
    fore.onclick = () => { if (window.forecastOpen) window.forecastOpen(S.info); };
    resBox = h("div", { id: "sheet-result" });
    panel = h("div", { id: "sheet-panel", role: "group", "aria-labelledby": "sheet-title", hidden: "" },
      h("div", { class: "sh-top" }, h("h3", { id: "sheet-title", "data-i18n": "sheet_title" }, t("sheet_title")), close),
      h("p", { class: "hint", "data-i18n": "sheet_intro" }, t("sheet_intro")),
      h("div", { class: "sh-row" }, pick, fileInput, nameEl, sheetSel, headLbl),
      errEl, smallEl, schemaBox,
      h("div", { class: "sh-ask" }, qEl, askBtn),
      whyEl, h("div", { class: "sh-row" }, prog, h("span", { class: "hint", id: "sheet-program-hint", "data-i18n": "ipr_btn_hint" }, t("ipr_btn_hint"))),
      h("div", { class: "sh-row" }, fore, h("span", { class: "hint", id: "sheet-forecast-hint", "data-i18n": "fc_btn_hint" }, t("fc_btn_hint"))), resBox);
    form.insertBefore(panel, row);
    return true;
  }

  function togglePanel() {
    if (!panel) return;
    const open = panel.hidden;
    panel.hidden = !open;
    btn.setAttribute("aria-expanded", String(open));
    if (open) { paintAll(); (S.info ? qEl : document.getElementById("sheet-pick")).focus(); }
  }
  function closePanel() {
    if (!panel) return;
    panel.hidden = true;
    btn.setAttribute("aria-expanded", "false");
    if (typeof focusAttach === "function") focusAttach("sheet-btn"); else btn.focus();
  }

  // `extra` is a second text that is announced together with the error (one announcement, so the first is not lost)
  function setErr(msg, extra) {
    S.err = msg || "";
    errEl.textContent = S.err;
    errEl.hidden = !S.err;
    if (S.err) say(extra ? S.err + " " + extra : S.err);
  }

  function setSmall(on) { smallEl.textContent = on ? t("sheet_small_note") : ""; smallEl.hidden = !on; }

  async function openFile(file, sheet, header) {
    const why = whyNotOpen(file);
    if (why) { setErr(t(why).replace("{0}", String(MAX_FILE_BYTES / 1048576))); return; }
    setErr("");
    S.busy = true; paintAsk();
    try {
      const r = await api(openPath(file.name, sheet, header), { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file });
      const info = await r.json();
      if (S.info && S.info.id && S.info.id !== info.id) api("/sheets/close", { method: "POST", body: JSON.stringify({ id: S.info.id }) }).catch(() => {});
      S.info = info; S.file = file; S.res = null; S.sig = "";
      paintAll();
      const opened = T("sheet_opened", { rows: String(info.rows), cols: String(info.columns.length) });
      if (!smallSeen && showSmallNote({ firstAttach: true, paramsB: modelParamsB(typeof SETTINGS !== "undefined" ? SETTINGS : null, typeof CATALOG !== "undefined" ? CATALOG : null), bytes: modelBytes(typeof SETTINGS !== "undefined" ? SETTINGS : null, typeof MODELS !== "undefined" ? MODELS : null) })) {
        smallSeen = true; setSmall(true); say(opened + " " + t("sheet_small_note"));
      } else say(opened);
    } catch (e) {
      if (e && e.name === "SessionError") return;
      setErr(errText(e));
    } finally {
      S.busy = false; paintAsk();
    }
  }

  async function ask() {
    if (whyNotAsk({ info: S.info, question: S.question, busy: S.busy })) return;
    setErr(""); setSmall(false);
    S.busy = true; S.res = null; paintAsk(); paintResult();
    say(t("sheet_working"));
    try {
      const r = await api("/sheets/ask", { method: "POST", body: JSON.stringify({ id: S.info.id, question: S.question.trim() }) });
      S.res = await r.json();
      paintResult();
      const pick = chooseOf(S.res);
      if (pick) say(T("sheet_choose", { word: pick.word }));
      else say(T("sheet_done", { n: String((S.res.rows || []).length) }) + " " + (S.res.answer || "") + (warningLines(S.res).length ? " " + t("sheet_warn_h") : ""));
    } catch (e) {
      if (e && e.name === "SessionError") return;
      if (showSmallNote({ refused: isRefusal(e && e.message) })) { setSmall(true); setErr(errText(e), t("sheet_small_note")); } else setErr(errText(e));
    } finally {
      S.busy = false; paintAsk();
    }
  }

  // a table inside a scroll region the keyboard can reach
  function tableEl(caption, model, extraFirst) {
    const head = h("tr", {}, ...(extraFirst ? [h("th", { scope: "col", class: "end" }, extraFirst.head)] : []), ...model.head.map((c) => h("th", { scope: "col", class: c.align === "end" ? "end" : "" }, c.text)));
    const body = model.body.map((r, i) => h("tr", {}, ...(extraFirst ? [h("td", { class: "end" }, String(extraFirst.rows[i]))] : []), ...r.map((c) => h("td", { class: (c.align === "end" ? "end " : "") + (c.empty ? "sh-empty" : "") }, c.empty ? "—" : c.text))));
    const tbl = h("table", {}, h("caption", {}, caption), h("thead", {}, head), h("tbody", {}, ...body));
    return h("div", { class: "sh-scroll", role: "region", tabindex: "0", "aria-label": caption }, tbl);
  }

  function paintSchema() {
    schemaBox.textContent = "";
    nameEl.textContent = "";
    sheetSel.hidden = true;
    document.getElementById("sheet-header-row").hidden = !S.info;
    if (!S.info) return;
    const i = S.info;
    nameEl.textContent = (i.label || "") + " — " + T("sheet_size", { rows: String(i.rows), cols: String(i.columns.length) });
    if ((i.sheets || []).length > 1) {
      sheetSel.textContent = "";
      for (const n of i.sheets) sheetSel.append(h("option", { value: n }, n));
      sheetSel.value = i.sheet;
      sheetSel.hidden = false;
    }
    headEl.checked = !!i.header;
    const rows = schemaRows(i);
    const model = { head: [{ text: t("sheet_col"), align: "start" }, { text: t("sheet_type"), align: "start" }, { text: t("sheet_examples"), align: "start" }], body: rows.map((r) => [{ text: r.name, align: "start" }, { text: r.type, align: "start" }, { text: r.examples.join(" | "), align: "start", empty: !r.examples.length }]) };
    schemaBox.append(h("p", { class: "hint" }, t("sheet_schema_note")), tableEl(t("sheet_schema_cap"), model));
  }

  function paintAsk() {
    if (!askBtn) return;
    const why = whyNotAsk({ info: S.info, question: S.question, busy: S.busy });
    askBtn.disabled = !!why;
    whyEl.textContent = why ? t(why) : "";
    qEl.disabled = !S.info;
  }

  function paintResult() {
    const res = S.res;
    const sig = resultSig(res) + (S.busy ? "|busy" : "");
    if (sig === S.sig) return;
    S.sig = sig;
    resBox.textContent = "";
    if (S.busy && !res) { resBox.append(h("p", { class: "hint" }, t("sheet_working"))); return; }
    if (!res) return;
    const card = h("div", { role: "group", "aria-labelledby": "sheet-answer" });
    const pick = chooseOf(res);
    if (pick) {
      // no number for a guess: the person says which column is meant, and the question is asked again with the column written in it
      card.append(h("p", { class: "sh-answer", id: "sheet-answer" }, T("sheet_choose", { word: pick.word })));
      const row = h("div", { class: "sh-choose", role: "group", "aria-labelledby": "sheet-answer" });
      for (const o of pick.options) {
        const b = h("button", { class: "btn sec sm", type: "button" }, o.name + " (" + o.type + ")");
        b.setAttribute("aria-label", T("sheet_choose_use", { name: o.name }));
        b.onclick = () => {
          S.question = chooseQuestion(S.question, pick.word, o.name);
          if (qEl) qEl.value = S.question;
          ask();
        };
        row.append(b);
      }
      card.append(row);
      resBox.append(card);
      return;
    }
    card.append(h("p", { class: "sh-answer", id: "sheet-answer" }, res.answer || ""));
    const warn = warningLines(res);
    if (warn.length) {
      card.append(h("div", { class: "sh-warn", id: "sheet-warn" }, h("h4", {}, t("sheet_warn_h")), h("ul", { class: "sh-plan" }, ...warn.map((l) => h("li", {}, l)))));
    }
    card.append(h("p", { class: "sh-computed" }, t("sheet_computed")));
    if (res.retried) card.append(h("p", { class: "hint" }, t("sheet_retried")));
    const fixed = repairLines(res);
    if (fixed.length) {
      card.append(h("h4", {}, t("sheet_repairs_h")));
      card.append(h("ul", { class: "sh-plan", id: "sheet-repairs" }, ...fixed.map((l) => h("li", {}, l))));
    }
    card.append(h("h4", {}, t("sheet_plan")));
    card.append(h("ul", { class: "sh-plan" }, ...planLines(res).map((l) => h("li", {}, l))));
    // the query that ran (the safe query language the model wrote and the checks accepted), with an honest note and a copy button (item 92)
    const qText = JSON.stringify(res.query, null, 2);
    const pre = h("pre", { class: "sh-json", tabindex: "0" }, qText);
    const copyBtn = h("button", { class: "btn sec sm", type: "button", id: "sheet-query-copy" }, t("sheet_query_copy"));
    copyBtn.onclick = () => {
      const done = () => say(t("sheet_query_copied"));
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(qText).then(done, () => {});
    };
    card.append(h("details", { id: "sheet-query-used" }, h("summary", {}, t("sheet_query_used")), h("p", { class: "hint", id: "sheet-query-note" }, t("sheet_query_note")), pre, copyBtn));
    const used = colsUsedModel(res);
    if (used.length) {
      const um = { head: [{ text: t("sheet_col"), align: "start" }, { text: t("sheet_type"), align: "start" }, { text: t("sheet_role_h"), align: "start" }], body: used.map((c) => [{ text: c.name, align: "start" }, { text: c.type, align: "start" }, { text: c.roleKeys.map((k) => t(k)).join(", "), align: "start" }]) };
      card.append(tableEl(t("sheet_cols_cap"), um));
    }
    const mn = matchedNote(res);
    if (mn) card.append(h("p", { class: "hint", id: "sheet-matched" }, T(mn.key, mn.vars)));
    const cut = resultNote(res);
    card.append(tableEl(t("sheet_result_cap"), tableModel(res.columns, res.rows)));
    if (cut) card.append(h("p", { class: "hint" }, T(cut.key, cut.vars)));
    const un = usedNote(res);
    card.append(h("h4", {}, T(un.key, un.vars)));
    const srcCols = (S.info && S.info.columns) || [];
    const usedModel = tableModel(srcCols, (res.used || []).map((u) => u.cells));
    card.append(tableEl(t("sheet_used_cap"), usedModel, { head: t("sheet_row_no"), rows: (res.used || []).map((u) => u.row) }));
    resBox.append(card);
  }

  function paintAll() { if (!panel) return; paintSchema(); paintAsk(); S.sig = ""; paintResult(); }

  window.sheetsRelang = function () {
    if (!panel) return;
    btn.setAttribute("aria-label", t("sheet_btn"));
    btn.dataset.tip = t("sheet_btn"); // the tooltip of the other buttons of the input row (CSS [data-tip])
    sheetSel.setAttribute("aria-label", t("sheet_sheet"));
    qEl.setAttribute("aria-label", t("sheet_q"));
    qEl.placeholder = t("sheet_q_ph");
    if (!smallEl.hidden) smallEl.textContent = t("sheet_small_note");
    paintAll();
  };

  // the sheet routes are for the computer that runs Buriti only (the LAN gate answers 403 to a paired device): no button there
  const LOCAL_PAGE = ["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  function init() { if (LOCAL_PAGE) buildShell(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
