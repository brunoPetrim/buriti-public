// Facts the person saved about themselves, used across conversations (ROADMAP 40, A64-MEMORY; server: src/remember/). Not web/memory.js, which
// shows the RAM of a conversation: on the screen these are always "saved facts", never "memory".
//
// - Off by default. The switch is in Settings (its own route, no restart of the engine). For a device of the network nothing here is shown.
// - Nothing is saved without a press of Save: "Remember this" on a message opens its text for editing first; "Suggest what to remember" asks the
//   model and shows the answers as boxes that start EMPTY.
// - The page sends `remember: {question}` with a chat request and, on older messages, the ids of the facts that went with them, so the server
//   rebuilds the same text and the model does not read the conversation again. The ids are kept with the conversation by PUT /remember/chats/{id};
//   the text of a fact is never written into the conversation.
// Loaded after organize.js (its button joins the bar of the message actions). The pure part is exported for tools/remember.test.js.
// The English texts below are the fallback until the translations arrive (t() answers with the key when a text is missing).
(function () {
  "use strict";

  const EN = {
    rem_cfg_title: "Saved facts about you",
    rem_cfg_on: "Use facts you saved about yourself in new answers",
    rem_cfg_hint: "You choose what is saved, one fact at a time. The facts are encrypted on this computer and go only to the model of this chat screen. Turning this off keeps them.",
    rem_cfg_open: "See the saved facts",
    rem_on_done: "Saved facts are on.",
    rem_off_done: "Saved facts are off. They were kept.",
    rem_bar_use: "Use my saved facts in this conversation",
    rem_bar_used_on: "This conversation uses your saved facts.",
    rem_bar_used_off: "This conversation does not use your saved facts.",
    rem_bar_suggest: "Suggest what to remember",
    rem_this: "Remember this",
    rem_this_aria: "Remember this message: {text}",
    rem_new_title: "Save a fact about you",
    rem_edit_title: "Change this fact",
    rem_text_label: "Fact",
    rem_text_hint: "Write one short fact, like something you would tell a new colleague. Do not save passwords or card numbers.",
    rem_count: "{n} of {max} characters",
    rem_save: "Save",
    rem_cancel: "Cancel",
    rem_close: "Close",
    rem_saved: "Fact saved.",
    rem_empty: "Write something first.",
    rem_long: "The text is too long: at most {max} characters.",
    rem_list_title: "Saved facts about you",
    rem_list_intro: "The model gets these with your questions. Deleting a fact does not change answers already written in old conversations.",
    rem_list_empty: "Nothing is saved yet.",
    rem_list_none: "No saved fact has these words.",
    rem_list_count: "Showing {n} of {total}.",
    rem_search: "Search the saved facts",
    rem_add: "Add a fact",
    rem_export: "Export",
    rem_export_confirm: "The exported file is not encrypted: anyone who opens it can read your facts. Export?",
    rem_delete_all: "Delete all",
    rem_delete_all_confirm: "Delete all {n} saved facts? This cannot be undone.",
    rem_deleted_all: "All saved facts were deleted.",
    rem_damaged_confirm: "Delete the file with the saved facts? It cannot be read now, but a copy of the old key could still open it.",
    rem_use: "Use",
    rem_use_aria: "Use this fact: {text}",
    rem_edit: "Change",
    rem_edit_aria: "Change this fact: {text}",
    rem_delete: "Delete",
    rem_delete_aria: "Delete this fact: {text}",
    rem_delete_confirm: "Delete this fact? {text}",
    rem_deleted: "Fact deleted.",
    rem_from_chat: "from the conversation {title}",
    rem_from_gone: "from a conversation that is no longer here",
    rem_from_hand: "written by you",
    rem_sug_title: "What to remember",
    rem_sug_wait: "The model is reading your messages in this conversation. On a slow computer this can take minutes.",
    rem_sug_pick: "The model suggests these facts. It can be wrong: tick only what is true and worth keeping.",
    rem_sug_none: "The model found nothing worth saving in this conversation.",
    rem_sug_save: "Save the ticked facts",
    rem_sug_untouched: "Tick at least one fact.",
    rem_sug_done: "Facts saved: {n}.",
    rem_sug_nochat: "Send a message first.",
    rem_sug_busy: "Wait until the answer ends.",
    rem_used: "Saved facts given to the model with this question: {n}",
    rem_used_gone: "A fact that was deleted",
    rem_failed: "Your saved facts could not be read, so this answer did not use them.",
  };

  // ---------------------------------------------------------------- pure part

  const fill = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && k in o ? String(o[k]) : m));
  const idList = (s) => String(s || "").split(",").filter((x) => /^[0-9a-f]{16}$/.test(x));

  // what the person sees of a text while typing: { n, state }
  function check(text, max) {
    const clean = String(text).replace(/\s+/g, " ").trim(), n = Array.from(clean).length;
    return { n, state: !n ? "empty" : n > max ? "long" : "ok" };
  }

  // newest first; every word of the search must be somewhere in the text, whatever its case or accents
  const plain = (s) => String(s).normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  function find(facts, query) {
    const want = plain(query).split(/\s+/).filter(Boolean);
    return facts.filter((f) => want.every((w) => plain(f.text).includes(w))).sort((a, b) => b.updated - a.updated);
  }

  // the record of a conversation: which facts went with which message, by position in the history
  function recordOf(history, off) {
    const used = {};
    history.forEach((m, i) => { if (m.role === "user" && m._remember && m._remember.length) used[i] = m._remember.slice(); });
    return { off: !!off, used };
  }
  function restoreInto(history, rec) {
    const used = (rec && rec.used) || {};
    history.forEach((m, i) => { delete m._remember; if (m.role === "user" && Array.isArray(used[i])) m._remember = used[i].slice(); });
  }

  // the fields of the chat request; `on` false = the request is exactly what it was
  const markMessage = (o, m, on) => { if (on && m._remember && m._remember.length) o.remember = m._remember; return o; };
  const markBody = (b, text, on) => (on ? Object.assign({}, b, { remember: { question: text } }) : b);

  // what the answer to history[i] was given: this session knows all of it; after a reload only what went with that question
  function usedBy(m) { return !m || m.role !== "user" ? [] : m._remSeen || m._remember || []; }

  function exportText(facts, date) {
    const iso = (s) => new Date(s * 1000).toISOString();
    return JSON.stringify({ app: "Buriti", kind: "saved facts", exported: date.toISOString(), facts: facts.map((f) => ({ text: f.text, created: iso(f.created), updated: iso(f.updated), in_use: f.on })) }, null, 2) + "\n";
  }

  // only the boxes that the person ticked
  const ticked = (rows) => rows.filter((r) => r.checked).map((r) => r.text);

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { EN, fill, idList, check, find, recordOf, restoreInto, markMessage, markBody, usedBy, exportText, ticked };
    return;
  }

  // ---------------------------------------------------------------- the page

  const tx = (k, o) => { const s = t(k); return fill(s === k ? EN[k] : s, o); };
  const short = (s) => (s.length > 40 ? s.slice(0, 40) + "…" : s);

  let R = null; // the answer of GET /remember; null = not the owner of this computer (or not loaded yet)
  let OFF = false; // the switch of the open conversation
  let SHOWN = null; // the conversation the records were last put into
  const ready = () => !!(R && R.on);
  const active = () => ready() && !OFF;

  const css = document.createElement("style");
  css.textContent = `
  #rem-bar { display:flex; flex-wrap:wrap; gap:6px 12px; align-items:center; margin:0 0 6px; font-size:.85rem; }
  #rem-bar label { display:inline-flex; gap:6px; align-items:center; margin:0; font-weight:normal; }
  .rem-used { margin-top:6px; font-size:.85rem; white-space:normal; }
  .rem-used ul { margin:4px 0 0; padding-inline-start:1.4em; }
  dialog.rem { width:min(640px,94vw); }
  dialog.rem form { padding:14px 16px; display:flex; flex-direction:column; gap:8px; }
  dialog.rem textarea { width:100%; min-height:6em; resize:vertical; }
  dialog.rem .row { display:flex; gap:8px; justify-content:flex-end; flex-wrap:wrap; }
  dialog.rem ul { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:8px; }
  dialog.rem li { border:1px solid var(--line); border-radius:8px; padding:8px 10px; overflow-wrap:anywhere; }
  dialog.rem li .row { justify-content:flex-start; align-items:center; margin-top:6px; }
  dialog.rem label.chk { display:flex; gap:8px; align-items:flex-start; margin:0; font-weight:normal; }`;
  document.head.append(css);

  async function load() {
    const first = !R;
    try { R = await (await api("/remember")).json(); } catch (e) { R = null; }
    if (first) SHOWN = null; // later the page knows more than the server: a switch or ids of a conversation that is not saved yet
    sync();
  }
  // everything on the screen that depends on the list or on the switches
  function sync() { restore(); paintSettings(); paintBar(); paint(); }

  function restore() {
    const id = typeof CUR === "undefined" ? null : CUR;
    if (!R || SHOWN === (id || "")) return;
    SHOWN = id || "";
    const rec = id ? (R.chats || {})[id] : null;
    OFF = !!(rec && rec.off);
    if (id) restoreInto(history, rec);
    paintBar();
  }

  // ---- Settings
  function paintSettings() {
    const box = $("rem-cfg");
    if (!box) return;
    box.hidden = !R;
    if (!R) return;
    if (!$("rem-on")) {
      box.setAttribute("role", "group"); box.setAttribute("aria-labelledby", "rem-cfg-t");
      box.append(h("strong", { id: "rem-cfg-t" }), h("label", { for: "rem-on" }, h("input", { id: "rem-on", type: "checkbox", "aria-describedby": "rem-hint" }), " ", h("span", { id: "rem-on-t" })),
        h("p", { class: "hint", id: "rem-hint" }), h("button", { type: "button", class: "btn sec sm", id: "rem-open", onclick: () => openList() }));
      $("rem-on").onchange = async () => {
        const on = $("rem-on").checked;
        try { await post("/remember/enable", { on }); announce(tx(on ? "rem_on_done" : "rem_off_done")); } catch (e) { alert(tm(e.message)); }
        await load();
      };
    }
    $("rem-cfg-t").textContent = tx("rem_cfg_title"); $("rem-on-t").textContent = tx("rem_cfg_on"); $("rem-hint").textContent = tx("rem_cfg_hint"); $("rem-open").textContent = tx("rem_cfg_open");
    $("rem-on").checked = !!R.on;
  }

  // ---- the line above the message box
  function paintBar() {
    let bar = $("rem-bar");
    if (!ready()) { if (bar) bar.remove(); return; }
    if (!bar) {
      bar = h("div", { id: "rem-bar" },
        h("label", { for: "rem-here" }, h("input", { type: "checkbox", id: "rem-here" }), h("span", { id: "rem-here-t" })),
        h("button", { type: "button", class: "btn sec sm", id: "rem-suggest", onclick: suggest }),
        h("button", { type: "button", class: "btn sec sm", id: "rem-all", onclick: () => openList() }));
      const at = $("mem-box");
      if (!at) return;
      at.before(bar);
      $("rem-here").onchange = async () => {
        OFF = !$("rem-here").checked;
        announce(tx(OFF ? "rem_bar_used_off" : "rem_bar_used_on"));
        await record();
      };
    }
    $("rem-here-t").textContent = tx("rem_bar_use"); $("rem-suggest").textContent = tx("rem_bar_suggest"); $("rem-all").textContent = tx("rem_cfg_open");
    $("rem-here").checked = !OFF;
  }

  // keeps, with the conversation, its switch and the ids that went with each message (only when that changed)
  async function record() {
    if (!R || !CUR || !history.length) return;
    const now = recordOf(history, OFF), was = (R.chats || {})[CUR] || { off: false, used: {} };
    if (JSON.stringify(now) === JSON.stringify({ off: !!was.off, used: was.used || {} })) return;
    const id = CUR;
    try { await api("/remember/chats/" + id, { method: "PUT", body: JSON.stringify(now) }); (R.chats = R.chats || {})[id] = now; } catch (e) { announce(tm(e.message)); }
  }

  // ---- the messages: "Remember this" on what the person wrote, and under an answer the facts it was given
  function paint() {
    const msgs = [...$("log").querySelectorAll(":scope > .msg")];
    quiet(() => {
      $("log").querySelectorAll(".rem-act, .rem-used").forEach((e) => e.remove());
      if (!R || BUSY || msgs.length !== history.length) return;
      msgs.forEach((d, i) => {
        const m = history[i];
        if (m.role === "user" && ready() && m.content) {
          const b = h("button", { type: "button", class: "btn sec sm rem-act", "aria-label": tx("rem_this_aria", { text: short(m.content) }), onclick: () => editFact(null, m.content, CUR || "") }, tx("rem_this"));
          const bar = d.querySelector(":scope > .org-act");
          if (bar) bar.append(b); else d.append(b);
        } else if (m.role === "assistant" && i > 0) {
          const asked = history[i - 1], ids = usedBy(asked);
          if (ids.length) {
            const text = (id) => { const f = R.facts.find((x) => x.id === id); return f ? f.text : tx("rem_used_gone"); };
            d.append(h("details", { class: "rem-used" }, h("summary", {}, tx("rem_used", { n: ids.length })), h("ul", {}, ids.map((id) => h("li", {}, text(id))))));
          }
          if (asked._remFailed) d.append(h("div", { class: "hint rem-used" }, tx("rem_failed")));
        }
      });
    });
  }

  // ---- dialogs
  function dialog(id) {
    let d = $(id);
    if (!d) { d = h("dialog", { id, class: "rem", "aria-labelledby": id + "-t" }); document.body.append(d); d.addEventListener("close", () => { if (!d.open) d.replaceChildren(); }); }
    return d;
  }
  function show(d, form, focus) {
    d.replaceChildren(form);
    if (typeof addCloseX === "function") addCloseX(d);
    if (!d.open) d.showModal();
    if (focus) focus.focus();
  }

  // writes or changes ONE fact; resolves when the window closes. Save is the only way to the server.
  function editFact(f, text, chat) {
    return new Promise((resolve) => {
      const d = dialog("rem-edit"), max = R.limits.text;
      const ta = h("textarea", { id: "rem-edit-in", rows: "4", "aria-describedby": "rem-edit-hint rem-edit-n" }); ta.value = f ? f.text : text;
      const n = h("p", { class: "hint", id: "rem-edit-n" }), err = h("p", { class: "hint", role: "alert" });
      const count = () => { n.textContent = tx("rem_count", { n: check(ta.value, max).n, max }); };
      ta.oninput = () => { count(); err.textContent = ""; };
      const form = h("form", { method: "dialog" }, h("strong", { id: "rem-edit-t" }, tx(f ? "rem_edit_title" : "rem_new_title")), h("p", { class: "hint", id: "rem-edit-hint" }, tx("rem_text_hint")),
        h("label", { for: "rem-edit-in" }, tx("rem_text_label")), ta, n, err,
        h("div", { class: "row" }, h("button", { type: "button", class: "btn sec", onclick: () => d.close() }, tx("rem_cancel")), h("button", { type: "submit", class: "btn" }, tx("rem_save"))));
      let busy = false;
      form.onsubmit = async (ev) => {
        ev.preventDefault();
        const c = check(ta.value, max);
        if (c.state !== "ok") { err.textContent = tx(c.state === "empty" ? "rem_empty" : "rem_long", { max }); ta.focus(); return; }
        if (busy) return;
        busy = true;
        try {
          if (f) await api("/remember/facts/" + f.id, { method: "PUT", body: JSON.stringify({ text: ta.value }) });
          else await post("/remember/facts", { text: ta.value, chat });
          d.close(); announce(tx("rem_saved")); await load();
        } catch (e) { err.textContent = tm(e.message); ta.focus(); }
        busy = false;
      };
      count();
      show(d, form, ta);
      d.addEventListener("close", () => resolve(), { once: true });
    });
  }

  let QUERY = "";
  async function openList() { QUERY = ""; await load(); if (R) drawList(); }
  function drawList() {
    const d = dialog("rem-list");
    const search = h("input", { type: "text", id: "rem-search", autocomplete: "off" }); search.value = QUERY;
    const list = h("ul", { id: "rem-items" }), count = h("p", { class: "hint", role: "status" });
    const rows = () => {
      const found = find(R.facts, QUERY);
      count.textContent = !R.facts.length ? tx("rem_list_empty") : !found.length ? tx("rem_list_none") : tx("rem_list_count", { n: found.length, total: R.facts.length });
      list.replaceChildren(...found.map(row));
    };
    const row = (f) => {
      const chat = f.chat && CHATS.find((c) => c.id === f.chat);
      const from = !f.chat ? tx("rem_from_hand") : chat ? tx("rem_from_chat", { title: chat.title || "…" }) : tx("rem_from_gone");
      const box = h("input", { type: "checkbox", "aria-label": tx("rem_use_aria", { text: short(f.text) }) }); box.checked = f.on;
      box.onchange = async () => {
        try { await api("/remember/facts/" + f.id, { method: "PUT", body: JSON.stringify({ on: box.checked }) }); f.on = box.checked; } catch (e) { box.checked = f.on; alert(tm(e.message)); }
      };
      return h("li", {}, h("div", {}, f.text), h("div", { class: "hint" }, new Date(f.created * 1000).toLocaleDateString(LANG) + " · " + from),
        h("div", { class: "row" }, h("label", { class: "chk" }, box, tx("rem_use")),
          h("button", { type: "button", class: "btn sec sm", "aria-label": tx("rem_edit_aria", { text: short(f.text) }), onclick: async () => { await editFact(f); again(); } }, tx("rem_edit")),
          h("button", { type: "button", class: "btn sec sm", "aria-label": tx("rem_delete_aria", { text: short(f.text) }), onclick: async () => {
            if (!confirm(tx("rem_delete_confirm", { text: f.text }))) return;
            try { await api("/remember/facts/" + f.id, { method: "DELETE" }); announce(tx("rem_deleted")); } catch (e) { alert(tm(e.message)); }
            again();
          } }, tx("rem_delete"))));
    };
    const again = async () => { await load(); if (R && d.open) drawList(); };
    search.oninput = () => { QUERY = search.value; rows(); };
    const wipe = async () => {
      if (!confirm(R.problem ? tx("rem_damaged_confirm") : tx("rem_delete_all_confirm", { n: R.facts.length }))) return;
      try { await api("/remember", { method: "DELETE" }); restoreInto(history, null); history.forEach((m) => delete m._remSeen); OFF = false; announce(tx("rem_deleted_all")); } catch (e) { alert(tm(e.message)); }
      again();
    };
    const form = h("form", { method: "dialog" }, h("strong", { id: "rem-list-t" }, tx("rem_list_title")), h("p", { class: "hint" }, tx("rem_list_intro")),
      R.problem ? h("p", { role: "alert" }, tm(R.problem)) : null,
      h("label", { for: "rem-search" }, tx("rem_search")), search, count, list,
      h("div", { class: "row" },
        R.on && !R.problem ? h("button", { type: "button", class: "btn", onclick: async () => { await editFact(null, "", ""); again(); } }, tx("rem_add")) : null,
        R.facts.length ? h("button", { type: "button", class: "btn sec", onclick: exportFacts }, tx("rem_export")) : null,
        R.facts.length || R.problem ? h("button", { type: "button", class: "btn sec", onclick: wipe }, tx("rem_delete_all")) : null,
        h("button", { type: "button", class: "btn sec", onclick: () => d.close() }, tx("rem_close"))));
    form.onsubmit = (ev) => ev.preventDefault(); // Enter in the search field closes nothing
    rows();
    show(d, form, search);
  }
  function exportFacts() {
    if (!confirm(tx("rem_export_confirm"))) return;
    const url = URL.createObjectURL(new Blob([exportText(R.facts, new Date())], { type: "application/json;charset=utf-8" }));
    const a = h("a", { href: url, download: "buriti-saved-facts.json" });
    document.body.append(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  // ---- suggestions of the model: boxes that start empty
  async function suggest() {
    if (BUSY) { announce(tx("rem_sug_busy")); return; }
    if (!CUR || !history.some((m) => m.role === "user" && m.content)) { alert(tx("rem_sug_nochat")); return; }
    const chat = CUR, d = dialog("rem-sug"), stop = new AbortController();
    const title = () => h("strong", { id: "rem-sug-t" }, tx("rem_sug_title"));
    const close = h("button", { type: "button", class: "btn sec", onclick: () => d.close() }, tx("rem_cancel"));
    show(d, h("form", { method: "dialog" }, title(), h("p", { role: "status" }, h("span", { class: "spin", "aria-hidden": "true" }), " ", tx("rem_sug_wait")), h("div", { class: "row" }, close)), close);
    d.addEventListener("close", () => stop.abort(), { once: true }); // closing the window stops the model
    let facts;
    try { facts = (await (await post("/remember/suggest", { chat }, stop.signal)).json()).facts; } catch (e) {
      if (!stop.signal.aborted) show(d, h("form", { method: "dialog" }, title(), h("p", { role: "alert" }, tm(e.message)), h("div", { class: "row" }, close)), close);
      return;
    }
    if (stop.signal.aborted) return;
    if (!facts.length) { show(d, h("form", { method: "dialog" }, title(), h("p", { role: "status" }, tx("rem_sug_none")), h("div", { class: "row" }, close)), close); return; }
    const rows = facts.map((text) => ({ text, box: h("input", { type: "checkbox" }) }));
    const err = h("p", { class: "hint", role: "alert" });
    const form = h("form", { method: "dialog" }, title(), h("p", { id: "rem-sug-n" }, tx("rem_sug_pick")),
      h("ul", { "aria-describedby": "rem-sug-n" }, rows.map((r) => h("li", {}, h("label", { class: "chk" }, r.box, h("span", {}, r.text))))), err,
      h("div", { class: "row" }, close, h("button", { type: "submit", class: "btn" }, tx("rem_sug_save"))));
    let busy = false;
    form.onsubmit = async (ev) => {
      ev.preventDefault();
      if (busy) return;
      const want = ticked(rows.map((r) => ({ text: r.text, checked: r.box.checked && !r.box.disabled })));
      if (!want.length) { err.textContent = tx("rem_sug_untouched"); return; }
      busy = true;
      let n = 0;
      const bad = [];
      for (const text of want) {
        try { await post("/remember/facts", { text, chat }); n++; const r = rows.find((x) => x.text === text); r.box.disabled = true; } catch (e) { bad.push(text + ": " + tm(e.message)); }
      }
      busy = false;
      if (n) announce(tx("rem_sug_done", { n }));
      await load();
      if (bad.length) err.textContent = bad.join(" "); else d.close();
    };
    show(d, form, rows[0].box);
  }

  // ---- what the send code of the page calls (web/index.html)
  window.Remember = {
    mark: (o, m) => markMessage(o, m, active()),
    body: (b, text) => markBody(b, text, active()),
    took(headers, entry) {
      const fresh = idList(headers.get("x-buriti-remembered-new"));
      if (fresh.length) entry._remember = fresh;
      entry._remSeen = idList(headers.get("x-buriti-remembered"));
      entry._remFailed = headers.get("x-buriti-remember-failed") === "1";
      if (entry._remFailed) announce(tx("rem_failed"));
    },
  };
  window.remRelang = sync;

  // ---- hooks into the page (after organize.js wrapped the same functions, so its message actions are there already)
  const _renderLog = renderLog;
  renderLog = function () { _renderLog(); restore(); paint(); };
  const _saveChat = saveChat;
  saveChat = async function () { await _saveChat(); SHOWN = CUR || ""; await record(); paint(); };
  load();
})();
