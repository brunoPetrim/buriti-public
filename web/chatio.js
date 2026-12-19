// Chat rename and import (a24 x2). Three things, all local:
//  1. RENAME a conversation: a pencil button beside each conversation in the list and a title button above the open chat; the title becomes an input
//     (Enter saves, Escape cancels, leaving the field cancels), the keyboard focus returns to the button, the result goes through announce().
//     Server: PUT /api/chats/{id}/title (the title is kept even when the page saves the chat again).
//  2. IMPORT conversations from a file: the ChatGPT export (conversations.json) or a file written by "Export all as JSON". The browser reads the file and
//     sends its TEXT to POST /api/chats/import (never a path; nothing leaves this computer); a first call without `confirm` returns a preview (how many
//     conversations and messages, what is left out), the Import button confirms. Owner only (the server refuses a device of the network).
//  3. EXPORT all conversations as one JSON file that this import reads back.
// The pure logic is at the top and is exported for tools/chatio.test.js; the DOM part starts after the `module.exports` guard. No innerHTML, real buttons.
(function () {
  "use strict";

  const FORMAT = "buriti-chats";
  const MAX_FILE_BYTES = 64 * 1024 * 1024; // the same cap as src/import_chats.rs
  const MAX_CHATS = 2000;
  const MAX_TITLE = 80;

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));

  // the title as the server stores it: control characters become spaces, trimmed, at most MAX_TITLE characters
  function cleanTitle(s) {
    const t = Array.from(String(s == null ? "" : s)).map((c) => (c.charCodeAt(0) < 32 || c.charCodeAt(0) === 127 ? " " : c)).join("").trim();
    return Array.from(t).slice(0, MAX_TITLE).join("").trim();
  }

  // may the rename be sent? (not empty, and different from the current title)
  function renameDecision(current, typed) {
    const next = cleanTitle(typed);
    if (!next) return { send: false, why: "empty" };
    if (next === cleanTitle(current)) return { send: false, why: "same" };
    return { send: true, title: next };
  }

  // the key of the keyboard in the rename field
  function renameKey(key) {
    if (key === "Enter") return "save";
    if (key === "Escape" || key === "Esc") return "cancel";
    return "";
  }

  function fileTooBig(size) { return Number(size) > MAX_FILE_BYTES; }

  // what the server left out, as a list of keys with their numbers (nothing for zero)
  function leftOut(s) {
    const out = [];
    const n = (x) => Math.max(0, Number(x) || 0);
    if (n(s.empty_chats)) out.push({ key: "imp_skip_empty", n: n(s.empty_chats) });
    if (n(s.skipped_messages)) out.push({ key: "imp_skip_msgs", n: n(s.skipped_messages) });
    if (n(s.dropped_chats)) out.push({ key: "imp_skip_dropped", n: n(s.dropped_chats), max: MAX_CHATS });
    if (n(s.truncated_messages)) out.push({ key: "imp_skip_cut", n: n(s.truncated_messages) });
    return out;
  }

  // the preview lines (already translated by `t`): what will be imported and what is left out
  function previewLines(s, t) {
    const lines = [sub(t("imp_preview"), { chats: s.chats, messages: s.messages })];
    const parts = leftOut(s).map((x) => sub(t(x.key), { n: x.n, max: x.max }));
    if (parts.length) lines.push(sub(t("imp_left_out"), { list: parts.join("; ") }));
    return lines;
  }

  // the file that "Export all as JSON" writes and the import reads (src/import_chats.rs, format `buriti-chats`)
  function buildExport(chats) {
    return {
      format: FORMAT,
      version: 1,
      chats: chats.map((c) => ({
        title: c.title || "",
        created: c.created || 0,
        updated: c.updated || 0,
        model: c.model || "",
        messages: (c.messages || []).map((m) => (m.attachments && m.attachments.length ? { role: m.role, content: m.content, attachments: m.attachments } : { role: m.role, content: m.content })),
      })),
    };
  }

  const Logic = { FORMAT, MAX_FILE_BYTES, MAX_TITLE, cleanTitle, renameDecision, renameKey, fileTooBig, leftOut, previewLines, buildExport };
  if (typeof module !== "undefined" && module.exports) { module.exports = Logic; return; }

  // ============================================================================================ the page
  // inline edit: `host` (a button) is hidden and an input takes its place; `done(saved)` runs when it closes
  function editTitle(host, id, current, done) {
    const inp = h("input", { type: "text", class: "ren-input", maxlength: String(MAX_TITLE), value: current, "aria-label": t("hist_ren_input") });
    inp.value = current;
    let closed = false;
    const close = (focusHost) => {
      if (closed) return; closed = true;
      inp.remove(); host.hidden = false;
      if (focusHost) host.focus();
      if (done) done();
    };
    const save = async () => {
      const d = renameDecision(current, inp.value);
      if (!d.send) { close(true); return; }
      inp.disabled = true;
      try {
        const r = await (await api("/chats/" + id + "/title", { method: "PUT", body: JSON.stringify({ title: d.title }) })).json();
        announce(sub(t("hist_renamed"), { title: r.title || d.title }));
        closed = true; inp.remove();
        await loadChats(); // redraws the list; the focus goes back to the pencil of this conversation
        focusRename(id);
      } catch (e) {
        inp.disabled = false;
        announce(tm(e.message));
        inp.focus();
      }
    };
    inp.addEventListener("keydown", (ev) => {
      const k = renameKey(ev.key);
      if (k === "save") { ev.preventDefault(); save(); }
      else if (k === "cancel") { ev.preventDefault(); ev.stopPropagation(); close(true); }
    });
    inp.addEventListener("blur", () => { if (!closed && !inp.disabled) setTimeout(() => { if (!closed && !inp.disabled && document.activeElement !== inp) close(false); }, 150); });
    inp.addEventListener("click", (ev) => ev.stopPropagation());
    host.hidden = true;
    host.after(inp);
    inp.focus(); inp.select();
  }

  function focusRename(id) {
    const b = document.querySelector('#chatlist .item[data-chat="' + id + '"] .ren');
    if (b) b.focus();
  }

  // the pencil of a conversation in the list
  window.renameChat = function (id) {
    const item = document.querySelector('#chatlist .item[data-chat="' + id + '"]');
    const c = (typeof CHATS !== "undefined" ? CHATS : []).find((x) => x.id === id);
    if (!item || !c) return;
    const host = item.querySelector(".open");
    if (!host || item.querySelector(".ren-input")) return;
    editTitle(host, id, c.title || "", null);
  };

  // the title button above the open chat
  function syncTitleButton() {
    const b = document.getElementById("chat-rename");
    if (!b) return;
    const c = typeof CUR !== "undefined" && CUR ? (CHATS || []).find((x) => x.id === CUR) : null;
    b.hidden = !c;
    if (c) {
      const name = c.title || "…";
      b.textContent = "✎ " + name;
      b.title = t("hist_ren");
      b.setAttribute("aria-label", t("hist_ren") + ": " + name);
    }
  }
  window.syncChatTitle = syncTitleButton;

  function mountTitleButton() {
    const bar = document.querySelector(".chathead");
    if (!bar || document.getElementById("chat-rename")) return;
    const b = h("button", { type: "button", id: "chat-rename", class: "btn sec sm", hidden: "" });
    b.style.maxWidth = "min(32ch, 60vw)"; b.style.overflow = "hidden"; b.style.textOverflow = "ellipsis"; b.style.whiteSpace = "nowrap"; b.style.alignSelf = "flex-start";
    b.onclick = () => {
      const c = (CHATS || []).find((x) => x.id === CUR);
      if (!c) return;
      editTitle(b, c.id, c.title || "", null);
    };
    bar.append(b);
    syncTitleButton();
  }

  // ---- import dialog
  let FILE_TEXT = "";
  function buildDialog() {
    const dlg = h("dialog", { id: "impdlg", "aria-labelledby": "imp-h" });
    const close = h("button", { type: "button", class: "btn sec sm", id: "imp-close" }, t("cancel"));
    const file = h("input", { type: "file", id: "imp-file", accept: ".json,application/json" });
    const lab = h("label", { for: "imp-file" }, t("imp_file"));
    const prev = h("div", { id: "imp-prev", role: "status", "aria-live": "polite" });
    const err = h("p", { id: "imp-err", class: "hint", role: "alert", style: "color:var(--err)" });
    const go = h("button", { type: "button", class: "btn", id: "imp-go", disabled: "" }, t("imp_do"));
    const exp = h("button", { type: "button", class: "btn sec", id: "imp-exp" }, t("imp_exp_all"));
    dlg.append(
      h("div", { class: "dlg-h" }, h("strong", { id: "imp-h", style: "flex:1", tabindex: "-1" }, t("imp_title")), close),
      h("div", { style: "padding:12px 14px;display:grid;gap:10px" },
        h("p", {}, t("imp_intro")), lab, file, prev, err,
        h("div", { style: "display:flex;gap:8px;flex-wrap:wrap" }, go),
        h("hr", {}), h("p", { class: "hint" }, t("imp_exp_hint")), h("div", {}, exp)));
    document.body.append(dlg);
    close.onclick = () => dlg.close();
    dlg.addEventListener("close", () => { const b = document.getElementById("chat-import"); if (b) b.focus(); });
    file.onchange = () => onFile(file.files && file.files[0]);
    go.onclick = doImport;
    exp.onclick = exportAll;
    return dlg;
  }

  function setErr(m) { const e = document.getElementById("imp-err"); if (e) e.textContent = m || ""; if (m) announce(m); }

  async function onFile(f) {
    FILE_TEXT = "";
    const prev = document.getElementById("imp-prev"), go = document.getElementById("imp-go");
    prev.textContent = ""; setErr(""); go.disabled = true;
    if (!f) return;
    if (fileTooBig(f.size)) { setErr(sub(t("imp_too_big"), { mb: Math.round(MAX_FILE_BYTES / 1048576) })); return; }
    prev.textContent = t("imp_reading");
    try {
      FILE_TEXT = await f.text();
      const s = await (await post("/chats/import", { text: FILE_TEXT, confirm: false })).json();
      prev.textContent = ""; // one paragraph per line
      for (const line of previewLines(s, t)) prev.append(h("p", {}, line));
      go.disabled = false;
    } catch (e) { FILE_TEXT = ""; prev.textContent = ""; setErr(tm(e.message)); }
  }

  async function doImport() {
    const go = document.getElementById("imp-go");
    if (!FILE_TEXT) return;
    go.disabled = true; setErr("");
    try {
      const s = await (await post("/chats/import", { text: FILE_TEXT, confirm: true })).json();
      FILE_TEXT = "";
      await loadChats();
      document.getElementById("impdlg").close();
      announce(sub(t("imp_done"), { chats: s.chats, messages: s.messages }));
    } catch (e) { go.disabled = false; setErr(tm(e.message)); }
  }

  async function exportAll() {
    if (!confirm(t("exp_confirm"))) return;
    try {
      const list = await (await api("/chats")).json();
      if (!list.length) { announce(t("imp_exp_none")); return; }
      const chats = [];
      for (const m of list) chats.push(await (await api("/chats/" + m.id)).json());
      const url = URL.createObjectURL(new Blob([JSON.stringify(buildExport(chats), null, 1)], { type: "application/json" }));
      const a = h("a", { href: url, download: "buriti-chats-" + new Date().toISOString().slice(0, 10) + ".json" });
      document.body.append(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 10000);
      announce(sub(t("imp_exp_done"), { n: chats.length }));
    } catch (e) { setErr(tm(e.message)); }
  }

  function openImport() {
    const old = document.getElementById("impdlg");
    if (old) old.remove(); // rebuilt each time so that the texts follow the language
    const dlg = buildDialog();
    FILE_TEXT = "";
    document.getElementById("imp-file").value = "";
    document.getElementById("imp-prev").textContent = "";
    document.getElementById("imp-go").disabled = true;
    setErr("");
    dlg.showModal();
    document.getElementById("imp-h").focus();
  }

  const btn = document.getElementById("chat-import");
  if (btn) btn.onclick = openImport;
  mountTitleButton();
  syncTitleButton();
})();
