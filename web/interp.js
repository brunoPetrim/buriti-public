// The program screen (A63, ROADMAP 88): a window opened from the spreadsheet panel. The person picks a CSV or XLSX file or pastes a table and asks a question; the
// loaded chat model writes a short program in Buriti's own restricted language (src/interp/), the program is SHOWN, checked and run by the server in a separate
// process with limits, and the person can change it and run it again. Routes (this computer only): POST /api/interp/ask, /api/interp/run, and the
// spreadsheet routes /api/sheets/open and /close for the table. Nothing is stored on disk.
// The pure logic is at the top and is exported for tools/interp-screen.test.js; the DOM part starts after the `module.exports` guard.
// Accessibility: a native dialog (focus stays inside and goes back), real buttons and labelled fields, all text through textContent, one announcement per result.
(function () {
  "use strict";

  // ============================================================================================ pure logic
  const MAX_FILE_BYTES = 10 * 1024 * 1024; // the same as src/sheets/mod.rs
  const MAX_QUESTION_CHARS = 1000; // the same as src/sheets/ask.rs
  const MAX_CODE_BYTES = 16 * 1024; // the same as Limits::max_code_bytes of src/interp/mod.rs
  const PASTED_NAME = "table.csv"; // the reader finds the delimiter by itself (comma, semicolon, tab or bar)

  const bytesOf = (s) => new TextEncoder().encode(String(s == null ? "" : s)).length;

  // why the pasted text cannot be used ("" = it can): an error key of the page
  function whyNotPaste(text, busy) {
    if (busy) return "sheet_why_busy";
    if (!String(text || "").trim()) return "ipr_why_paste";
    return bytesOf(text) > MAX_FILE_BYTES ? "err_sheet_big" : "";
  }

  // why the model cannot be asked ("" = it can); st = { info, question, busy }
  function whyNotAsk(st) {
    if (st.busy) return "sheet_why_busy";
    if (!st.info) return "ipr_why_table";
    const q = String(st.question || "").trim();
    if (!q) return "sheet_why_question";
    return q.length > MAX_QUESTION_CHARS ? "sheet_why_long" : "";
  }

  // why the program in the box cannot run ("" = it can); st = { info, code, busy }
  function whyNotRun(st) {
    if (st.busy) return "sheet_why_busy";
    if (!st.info) return "ipr_why_table";
    if (!String(st.code || "").trim()) return "ipr_why_code";
    return bytesOf(st.code) > MAX_CODE_BYTES ? "ipr_why_code_long" : "";
  }

  // what a reply of the server (or an error of the run route, as { ok: false, error }) means for the screen:
  // kind "ok" | "silent" (it ran and printed nothing) | "fail"; `ran` = the program this result belongs to
  function viewOf(res, ran) {
    if (!res) return null;
    const attempts = (res.attempts || []).map((a) => ({ code: String(a.code), error: String(a.error) }));
    const base = { ran: String(ran == null ? res.code || "" : ran), attempts, floats: (res.floats || []).map(String) };
    if (!res.ok) return Object.assign(base, { kind: "fail", error: String(res.error || ""), output: "", result: "" });
    const output = String(res.output || ""), result = res.result == null ? "" : String(res.result);
    return Object.assign(base, { kind: output.trim() || result.trim() ? "ok" : "silent", error: "", output, result });
  }

  // the result on the screen belongs to another text than the one in the box
  const isStale = (view, code) => !!view && view.ran.trim() !== String(code || "").trim();

  // decimals are only mentioned next to numbers: nothing under a program that failed
  const showFloats = (view) => !!view && view.kind === "ok" && view.floats.length > 0;

  // a table that is not on the server any more (four are kept, the oldest goes): the person opens it again
  function tableGone(message) {
    try { return JSON.parse(String(message)).code === "err_sheet_unknown"; } catch (e) { return false; }
  }

  // the end of a result for the announcement: a screen reader should not read a page of numbers
  function brief(text, max) {
    const s = String(text || "").trim().replace(/\s+/g, " ");
    return s.length > max ? s.slice(0, max) + "..." : s;
  }

  const Logic = { MAX_FILE_BYTES, MAX_QUESTION_CHARS, MAX_CODE_BYTES, PASTED_NAME, whyNotPaste, whyNotAsk, whyNotRun, viewOf, isStale, showFloats, tableGone, brief };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the window
  // `own` = the table was opened by this window (and is closed by it); otherwise it is the one of the spreadsheet panel
  const S = { info: null, own: false, busy: "", view: null, ctl: null };
  let dlg = null, E = null;

  const T = (k, o) => String(t(k)).replace(/\{(\w+)\}/g, (_, x) => (o && o[x] != null ? o[x] : "{" + x + "}"));
  const why = (k) => (k ? T(k).replace("{0}", String(MAX_FILE_BYTES / 1048576)) : "");
  const errText = (e) => tm(e && e.message);

  function injectCss() {
    if (document.getElementById("interp-css")) return;
    document.head.append(h("style", { id: "interp-css" }, `
      #interpdlg { width:min(860px,96vw); max-height:92vh; overflow:auto; }
      #interpdlg .ip-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-top:8px; }
      #interpdlg textarea { width:100%; box-sizing:border-box; font-family:ui-monospace,Consolas,monospace; font-size:.85rem; }
      #interpdlg input[type=text] { width:100%; box-sizing:border-box; }
      #interpdlg label { display:block; margin-top:10px; }
      #interpdlg pre { white-space:pre-wrap; overflow-wrap:anywhere; max-height:18rem; overflow:auto; border:1px solid var(--line); border-radius:8px; padding:8px; margin:6px 0; }
      #interpdlg .ip-err { color:var(--err); overflow-wrap:anywhere; }
      #interpdlg .ip-err:empty { display:none; }
    `));
  }

  const p = (cls, key) => h("p", { class: cls, "data-i18n": key }, t(key));
  const button = (id, cls, key, on) => h("button", { type: "button", id, class: cls, "data-i18n": key, onclick: on }, t(key));

  function build() {
    injectCss();
    const file = h("input", { type: "file", id: "ip-file", accept: ".csv,.tsv,.txt,.xlsx,.xlsm", hidden: "" });
    file.onchange = () => { const f = file.files && file.files[0]; file.value = ""; if (f) openTable(f, f.name); };
    E = {
      table: h("p", { class: "hint", id: "ip-table" }),
      cols: h("p", { class: "hint", id: "ip-cols" }),
      paste: h("textarea", { id: "ip-paste", rows: "4", spellcheck: "false", dir: "auto" }),
      q: h("input", { type: "text", id: "ip-q", maxlength: String(MAX_QUESTION_CHARS), "aria-describedby": "ip-ask-why" }),
      code: h("textarea", { id: "ip-code", rows: "12", spellcheck: "false", dir: "ltr", autocapitalize: "off", "aria-describedby": "ip-run-why" }),
      pasteWhy: h("p", { class: "hint", id: "ip-paste-why" }),
      askWhy: h("p", { class: "hint", id: "ip-ask-why" }),
      runWhy: h("p", { class: "hint", id: "ip-run-why" }),
      err: h("p", { class: "ip-err", id: "ip-err" }),
      work: h("p", { class: "hint", id: "ip-work" }),
      out: h("div", { id: "ip-out", role: "group", "aria-labelledby": "ip-out-h" }),
      pasteBtn: button("ip-paste-do", "btn sec sm", "ipr_paste_do", () => usePasted()),
      ask: button("ip-ask", "btn", "ipr_ask", () => ask()),
      run: button("ip-run", "btn sec", "ipr_run", () => run()),
      stop: button("ip-stop", "btn sec", "chat_stop", () => { if (S.ctl) S.ctl.abort(); }),
    };
    E.q.onkeydown = (e) => { if (e.key === "Enter" && !e.isComposing) { e.preventDefault(); ask(); } };
    for (const x of [E.q, E.paste, E.code]) x.oninput = () => paint();
    dlg = h("dialog", { id: "interpdlg", "aria-labelledby": "ip-title" },
      h("h2", { id: "ip-title", "data-i18n": "ipr_title" }, t("ipr_title")),
      p("", "ipr_intro"),
      h("div", { class: "ip-row" }, button("ip-pick", "btn sec sm", "sheet_pick", () => file.click()), file),
      h("details", { id: "ip-paste-box" }, h("summary", { "data-i18n": "ipr_paste_h" }, t("ipr_paste_h")),
        h("label", { for: "ip-paste", "data-i18n": "ipr_paste_label" }, t("ipr_paste_label")), E.paste,
        h("div", { class: "ip-row" }, E.pasteBtn, E.pasteWhy)),
      E.table, E.cols,
      h("label", { for: "ip-q", "data-i18n": "ipr_q" }, t("ipr_q")), E.q,
      h("div", { class: "ip-row" }, E.ask, E.askWhy),
      h("label", { for: "ip-code", "data-i18n": "ipr_code" }, t("ipr_code")), E.code,
      h("div", { class: "ip-row" }, E.run, E.runWhy),
      h("div", { class: "ip-row" }, E.work, E.stop),
      E.err, E.out,
      h("p", { class: "hint", id: "ip-meaning", "data-i18n": "ipr_meaning" }, t("ipr_meaning")),
      p("hint", "ipr_limits"));
    document.body.append(dlg);
    if (typeof addCloseX === "function") addCloseX(dlg);
    dlg.addEventListener("close", () => { if (S.ctl) S.ctl.abort(); });
  }

  function setErr(msg) { E.err.textContent = msg || ""; if (msg) announce(msg); }

  // the lines and buttons that follow what is typed; nothing here takes the focus or makes an announcement
  function paint() {
    const off = (b, k) => { b.disabled = !!k; };
    const kp = whyNotPaste(E.paste.value, S.busy), ka = whyNotAsk({ info: S.info, question: E.q.value, busy: S.busy }), kr = whyNotRun({ info: S.info, code: E.code.value, busy: S.busy });
    off(E.pasteBtn, kp); off(E.ask, ka); off(E.run, kr);
    E.pasteWhy.textContent = E.paste.value.trim() && !S.busy ? why(kp) : "";
    E.askWhy.textContent = S.busy ? "" : why(ka);
    E.runWhy.textContent = S.busy || !E.code.value.trim() ? "" : why(kr);
    E.work.textContent = S.busy ? T(S.busy) : "";
    E.stop.hidden = !S.busy;
    const i = S.info;
    E.table.textContent = i ? T("ipr_table", { name: i.label || "", rows: String(i.rows), cols: String(i.columns.length) }) : T("ipr_no_table");
    E.cols.textContent = i ? T("ipr_cols", { list: i.columns.map((c) => c.name + " (" + c.type + ")").join(", ") }) : "";
    const st = document.getElementById("ip-stale");
    if (st) st.textContent = isStale(S.view, E.code.value) ? T("ipr_stale") : "";
  }

  // the card of the last result (rebuilt only when there is a new one)
  function paintOut() {
    const v = S.view;
    E.out.textContent = "";
    if (!v) return;
    const head = { ok: "ipr_out_h", silent: "ipr_silent", fail: "ipr_fail_h" }[v.kind];
    E.out.append(h("h3", { id: "ip-out-h" }, T(head)), h("p", { class: "hint", id: "ip-stale" }));
    if (v.kind === "fail") E.out.append(h("p", { class: "ip-err" }, String(tm(v.error))));
    if (v.output) E.out.append(h("pre", { tabindex: "0", dir: "auto", "aria-labelledby": "ip-out-h" }, v.output));
    if (v.result) E.out.append(h("p", { id: "ip-result" }, T("ipr_result", { value: v.result })));
    if (v.kind !== "fail") E.out.append(h("p", { class: "hint" }, T("ipr_meaning_short")));
    if (showFloats(v)) E.out.append(h("p", { class: "hint", id: "ip-floats" }, T("ipr_floats", { list: v.floats.join(", ") })));
    if (v.attempts.length) {
      E.out.append(h("details", { id: "ip-attempts" }, h("summary", {}, T("ipr_attempts", { n: String(v.attempts.length) })),
        ...v.attempts.map((a) => h("div", {}, h("pre", { tabindex: "0", dir: "ltr" }, a.code), h("p", { class: "hint" }, String(tm(a.error)))))));
    }
  }

  // runs `job(signal)` with the buttons off and Stop on; an abort is not an error
  async function busy(key, job) {
    if (S.busy) return;
    const ctl = new AbortController();
    S.busy = key; S.ctl = ctl; setErr(""); paint(); announce(T(key));
    try { await job(ctl.signal); } catch (e) {
      if (ctl.signal.aborted) { if (dlg.open) announce(T("ipr_stopped")); }
      else if (!e || e.name !== "SessionError") {
        if (tableGone(e && e.message)) { S.info = null; S.own = false; }
        setErr(errText(e));
      }
    } finally { S.busy = ""; S.ctl = null; paint(); }
  }

  function closeOwn() {
    if (S.own && S.info) api("/sheets/close", { method: "POST", body: JSON.stringify({ id: S.info.id }) }).catch(() => {});
    S.own = false;
  }

  function openTable(blob, name) {
    if (blob.size > MAX_FILE_BYTES) return setErr(why("err_sheet_big"));
    return busy("ipr_opening", async (signal) => {
      const r = await api("/sheets/open?name=" + encodeURIComponent(name), { method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: blob, signal });
      const info = await r.json();
      closeOwn();
      S.info = info; S.own = true; S.view = null; paintOut();
      announce(T("sheet_opened", { rows: String(info.rows), cols: String(info.columns.length) }));
    });
  }
  const usePasted = () => { if (!whyNotPaste(E.paste.value, S.busy)) openTable(new Blob([E.paste.value], { type: "text/csv" }), PASTED_NAME); };

  function show(view) {
    S.view = view; paintOut(); paint();
    if (view.kind === "ok") announce(T("ipr_out_h") + ": " + brief(view.output || view.result, 300));
    else announce(view.kind === "silent" ? T("ipr_silent") : T("ipr_fail_h") + " " + tm(view.error));
  }

  function ask() {
    if (whyNotAsk({ info: S.info, question: E.q.value, busy: S.busy })) return;
    return busy("ipr_working_ask", async (signal) => {
      const res = await (await post("/interp/ask", { id: S.info.id, question: E.q.value.trim() }, signal)).json();
      E.code.value = res.code || "";
      show(viewOf(res));
    });
  }

  function run() {
    const code = E.code.value;
    if (whyNotRun({ info: S.info, code, busy: S.busy })) return;
    return busy("ipr_working_run", async (signal) => {
      let res;
      try { res = await (await post("/interp/run", { id: S.info.id, code }, signal)).json(); } catch (e) {
        // the program's own errors are a result; a closed table, a lost session and Stop are not
        if (signal.aborted || !e || e.name === "SessionError" || tableGone(e.message)) throw e;
        res = { ok: false, error: e.message };
      }
      show(viewOf(res, code));
    });
  }

  // called by the spreadsheet panel; `info` = the table that is open there (or null)
  window.interpOpen = function (info) {
    if (!dlg) build();
    if (info && (!S.info || S.info.id !== info.id)) { closeOwn(); S.info = info; S.own = false; S.view = null; }
    setErr(""); paintOut(); paint();
    if (!dlg.open) dlg.showModal();
    (S.info ? E.q : document.getElementById("ip-pick")).focus();
  };
  window.interpRelang = function () { if (dlg) { paintOut(); paint(); } };
})();
