// Connect Claude Code in one click (A44-CONNECT): the button "Connect a tool that uses the Anthropic API format" of the Anthropic card on the API screen. It asks
// `POST /api/connect/claude-code` for a PREVIEW (nothing is written), shows a dialog with the file, the variables (the key hidden) and the
// backup rule, and writes only after "Write the settings". The route is owner only (loopback), so the button is hidden on a device of the
// network. All DOM is built with h() (no HTML strings). Accessibility: real buttons, a native <dialog> with the close X, results by announce().
(function () {
  "use strict";
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);

  // ---------- pure helpers (checked by tools/connect.test.js)
  // the variables the preview says will be set, as "NAME=value" lines, in the order the server gave
  function keyLines(pv) { return Object.entries((pv && pv.will_set) || {}).map(([k, v]) => k + "=" + v); }
  // can the settings be written? (the server says why not in `problem`)
  function canWrite(pv) { return !!(pv && pv.valid_json !== false && !pv.problem && pv.will_set && Object.keys(pv.will_set).length); }
  // the line about the file: [i18n key, values]
  function fileLine(pv) {
    if (!pv || !pv.exists) return ["cc_file_new", { path: pv ? pv.path : "" }];
    const n = (pv.existing_env_keys || []).length;
    return n ? ["cc_file_has_env", { path: pv.path, keys: pv.existing_env_keys.join(", ") }] : ["cc_file_exists", { path: pv.path }];
  }
  // the answer of the write: [i18n key, values]
  function resultLine(r) {
    if (r && r.backup) return ["cc_done_backup", { path: r.path, backup: r.backup }];
    if (r && r.changed === false) return ["cc_done_same", { path: r.path }];
    return ["cc_done", { path: r && r.path }];
  }
  // `project` = the full path of a project folder (then the file is `<folder>/.claude/settings.local.json`); empty = the global file
  const body = (write, project) => { const o = { write: !!write }; const p = String(project || "").trim(); if (p) o.project = p; return o; };
  window.ccPure = { keyLines, canWrite, fileLine, resultLine, body };

  const btn = typeof document !== "undefined" && document.getElementById("cc-connect");
  if (!btn) return;
  // the route rewrites a file of this user's home: owner only, a device of the network would only get refusals
  if (!["127.0.0.1", "localhost", "[::1]"].includes(location.hostname)) { btn.hidden = true; return; }

  const errText = (e) => (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || "";
  const note = () => document.getElementById("cc-note");
  function setNote(msg) { const n = note(); if (!n) return; n.textContent = msg || ""; n.hidden = !msg; }

  let dlg = null, busy = false;
  const E = {};
  function build() {
    if (dlg) return;
    E.title = h("h2", { id: "cc-title", tabindex: "-1" });
    E.intro = h("p", { id: "cc-intro" });
    E.projL = h("label", { for: "cc-project", id: "cc-project-l" });
    E.proj = h("input", { id: "cc-project", type: "text", spellcheck: "false", autocomplete: "off", "aria-describedby": "cc-project-h", onchange: reload });
    E.projH = h("p", { id: "cc-project-h", class: "hint" });
    E.file = h("p", { id: "cc-file", class: "hint" });
    E.keysH = h("p", { id: "cc-keys-h" });
    E.keys = h("ul", { id: "cc-keys" });
    E.backup = h("p", { id: "cc-backup", class: "hint" });
    E.problem = h("p", { id: "cc-problem", class: "hint", role: "alert", style: "color:var(--err)" });
    E.result = h("p", { id: "cc-result", role: "status" });
    E.write = h("button", { id: "cc-write", type: "button", class: "btn", onclick: doWrite });
    E.cancel = h("button", { id: "cc-cancel", type: "button", class: "btn sec", onclick: () => dlg.close() });
    dlg = h("dialog", { id: "ccdlg", "aria-labelledby": "cc-title" },
      h("div", { class: "mi" }, E.title, E.intro, E.projL, E.proj, E.projH, E.file, E.keysH, E.keys, E.backup, E.problem, E.result,
        h("div", { class: "row" }, E.write, E.cancel)));
    document.body.append(dlg);
    if (typeof addCloseX === "function") addCloseX(dlg);
  }

  function paint(pv) {
    E.title.textContent = T("cc_title");
    E.intro.textContent = T("cc_intro");
    E.projL.textContent = T("cc_project_label");
    E.projH.textContent = T("cc_project_hint");
    const [fk, fv] = fileLine(pv);
    E.file.textContent = T(fk, fv);
    E.keysH.textContent = T("cc_keys");
    E.keys.replaceChildren(...keyLines(pv).map((l) => h("li", {}, h("code", {}, l))));
    E.backup.textContent = T("cc_backup_rule");
    const ok = canWrite(pv);
    E.problem.textContent = ok ? "" : errText({ message: pv && pv.problem }) || T("cc_cannot");
    E.problem.hidden = ok;
    E.result.textContent = ""; E.result.hidden = true;
    E.write.textContent = T("cc_write"); E.write.hidden = !ok; E.write.disabled = false;
    E.cancel.textContent = T("cc_cancel");
  }

  // the folder field changed: ask for a new preview of the file it points to (a wrong path shows the server's error, nothing is written)
  async function reload() {
    if (busy) return;
    busy = true;
    try {
      paint(await (await post("/connect/claude-code", body(false, E.proj.value))).json());
    } catch (e) {
      paint({ problem: (e && e.message) || "" });
    } finally { busy = false; }
  }

  btn.onclick = async () => {
    if (busy) return;
    busy = true; btn.disabled = true; setNote("");
    try {
      const pv = await (await post("/connect/claude-code", body(false))).json();
      build(); paint(pv);
      dlg.showModal(); E.title.focus();
    } catch (e) {
      const m = T("error") + ": " + errText(e);
      setNote(m); announce(m);
    } finally { busy = false; btn.disabled = false; }
  };

  async function doWrite() {
    if (busy) return;
    busy = true; E.write.disabled = true;
    try {
      const r = await (await post("/connect/claude-code", body(true, E.proj.value))).json();
      const [k, v] = resultLine(r);
      const m = T(k, v);
      E.result.textContent = m; E.result.hidden = false;
      E.write.hidden = true; E.cancel.textContent = T("cc_close");
      announce(m); E.cancel.focus();
    } catch (e) {
      const m = T("error") + ": " + errText(e);
      E.result.textContent = m; E.result.hidden = false; E.write.disabled = false;
      announce(m);
    } finally { busy = false; }
  }
})();
