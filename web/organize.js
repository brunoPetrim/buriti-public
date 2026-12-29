// Assistants (presets), folders and message actions of the chat (D139). Loaded after the page script and uses its helpers.
// A preset is a saved system prompt + temperature + context + answer language, kept ENCRYPTED by the server
// (GET/POST/PUT/DELETE /api/organize...). It is never written into the conversation: orgBody() adds it to each request.
// Folders group conversations; the folder and the preset of a conversation are kept by the server beside the history.
// Message actions: edit a sent message (the conversation is cut there and answered again) and regenerate the last answer.
let ORG = { presets: [], folders: [], assign: {} };
let ORG_PRESET = ""; // preset of the open conversation ("" = none); a new conversation keeps the one chosen last
let ORG_FOLDER = ""; // folder of the open conversation
let ORG_FILTER = "all"; // sidebar: "all" | "none" | a folder id

(function () {
  const st = document.createElement("style");
  st.textContent = `
  .org-bar { display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; margin:0 0 8px; font-size:.85rem; }
  .org-bar label, #org-side label { display:inline; margin:0; font-weight:normal; }
  .org-bar select, #org-side select { padding:8.5px 8px; max-width:100%; }
  /* the manage button: an active (accent) button, as tall as the combo next to it */
  #org-manage { align-self:stretch; padding:0 14px; font-size:.85rem; }
  .org-bar .ctx { display:flex; flex-wrap:wrap; gap:6px; align-items:center; flex-basis:100%; }
  #org-side { display:flex; flex-wrap:wrap; gap:4px; align-items:center; margin-top:8px; font-size:.85rem; }
  #org-side select { flex:1 1 100%; min-width:8ch; }
  /* tooltip of the folder buttons: the same bubble as the attachment buttons of the message box (data-tip, shown on hover and on keyboard focus) */
  #org-side button[data-tip] { position:relative; }
  #org-side button[data-tip]:hover::after, #org-side button[data-tip]:focus-visible::after { content:attr(data-tip); position:absolute; top:calc(100% + 8px); inset-inline-start:0; z-index:20; width:max-content; max-width:min(320px, 80vw); padding:6px 10px; border-radius:8px; background:var(--fg); color:var(--bg); font-size:.8rem; line-height:1.35; text-align:start; white-space:normal; pointer-events:none; box-shadow:0 4px 14px rgba(0,0,0,.18); }
  #org-side button[aria-disabled=true] { opacity:1; cursor:default; }
  #org-side button[aria-disabled=true] span { opacity:.35; }
  .org-tag { opacity:.8; font-size:.8em; margin-inline-start:6px; }
  .org-act { display:flex; gap:6px; justify-content:flex-end; margin-top:6px; white-space:normal; }
  #orgdlg, #orgask { max-width:min(560px,94vw); }
  #orgdlg form, #orgask form { padding:14px 16px; display:flex; flex-direction:column; gap:8px; }
  #orgdlg textarea { flex:none; width:100%; min-height:7em; resize:vertical; }
  #orgdlg input[type=text], #orgdlg input[type=number], #orgdlg select, #orgask input[type=text] { width:100%; }
  #orgdlg ul { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:6px; }
  #orgdlg li { display:flex; gap:6px; align-items:center; }
  #orgdlg li .nm { flex:1; min-width:0; overflow-wrap:anywhere; }
  #orgdlg .row, #orgask .row { display:flex; gap:8px; justify-content:flex-end; flex-wrap:wrap; }
  #orgdlg label, #orgask label { display:block; margin:6px 0 2px; }
  #orgask label.chk { display:flex; gap:8px; align-items:center; }`;
  document.head.append(st);
})();

const orgPreset = () => ORG.presets.find((p) => p.id === ORG_PRESET) || null;
const orgFolderName = (id) => (ORG.folders.find((f) => f.id === id) || {}).name || "";

async function orgLoad() {
  try { ORG = await (await api("/organize")).json(); } catch { ORG = { presets: [], folders: [], assign: {} }; }
  if (ORG_PRESET && !orgPreset()) ORG_PRESET = "";
  if (ORG_FOLDER && !orgFolderName(ORG_FOLDER)) ORG_FOLDER = "";
  if (ORG_FILTER !== "all" && ORG_FILTER !== "none" && !orgFolderName(ORG_FILTER)) ORG_FILTER = "all";
  renderChats();
}

// the request of the chat: the preset's system text first, and its temperature (the page's own helpers, e.g. the translator, never call this)
function orgBody(b) {
  const p = orgPreset();
  if (!p) return b;
  if (p.prompt) b.messages.unshift({ role: "system", content: p.prompt });
  if (p.temperature != null) b.temperature = p.temperature;
  return b;
}

// ---------- the bar above the messages: assistant, folder of the open conversation, context hint
function orgBar() {
  let bar = $("org-bar");
  if (!bar) { bar = h("div", { id: "org-bar", class: "org-bar" }); $("scroll").before(bar); }
  return bar;
}
function orgRender() {
  const bar = orgBar(), p = orgPreset();
  const ctxNow = +SETTINGS.ctx_size || 0;
  const sig = JSON.stringify([LANG, ORG.presets.map((x) => [x.id, x.name, x.ctx]), ORG.folders.map((x) => [x.id, x.name]), ORG_PRESET, ORG_FOLDER, p && p.ctx, ctxNow]);
  if (bar.dataset.sig === sig) return; // nothing changed: keep the focus and say nothing again
  const hadFocus = bar.contains(document.activeElement) ? document.activeElement.id : "";
  bar.dataset.sig = sig;
  const ps = h("select", { id: "org-preset" }, h("option", { value: "" }, t("org_preset_none")), ORG.presets.map((x) => h("option", { value: x.id }, x.name)));
  ps.value = ORG_PRESET;
  ps.onchange = () => orgChoosePreset(ps.value);
  const fs = h("select", { id: "org-folder" }, h("option", { value: "" }, t("org_folder_none")), ORG.folders.map((x) => h("option", { value: x.id }, x.name)));
  fs.value = ORG_FOLDER;
  fs.onchange = () => orgChooseFolder(fs.value);
  const kids = [h("label", { for: "org-preset", class: "sr" }, t("org_preset_label")), ps,
    h("button", { type: "button", class: "btn", id: "org-manage", onclick: orgManage }, t("org_preset_manage")),
    h("label", { for: "org-folder", class: "sr" }, t("org_folder_label")), fs];
  if (p && p.ctx && p.ctx !== ctxNow) {
    kids.push(h("div", { class: "ctx" }, h("span", {}, fmt(t("org_ctx_hint"), { n: p.ctx, now: ctxNow || "?" })),
      h("button", { type: "button", class: "btn sec sm", id: "org-ctx", onclick: orgApplyCtx }, t("org_ctx_apply"))));
  }
  bar.replaceChildren(...kids);
  if (hadFocus && $(hadFocus)) $(hadFocus).focus();
}
async function orgAssign(body) {
  if (!CUR) return true; // not saved yet: orgSync() sends it after the first save
  try {
    await api("/organize/chats/" + CUR, { method: "PUT", body: JSON.stringify(body) });
    const a = { ...(ORG.assign[CUR] || {}), ...body };
    if (!a.folder) delete a.folder;
    if (!a.preset) delete a.preset;
    if (!a.folder && !a.preset) delete ORG.assign[CUR]; else ORG.assign[CUR] = a;
    return true;
  } catch (e) { announce(tm(e.message)); return false; }
}
async function orgChoosePreset(id) {
  ORG_PRESET = id;
  await orgAssign({ preset: id });
  const p = orgPreset();
  announce(p ? fmt(t("org_preset_on"), { name: p.name }) : t("org_preset_off"));
  orgRender();
}
async function orgChooseFolder(id) {
  ORG_FOLDER = id;
  await orgAssign({ folder: id });
  announce(id ? fmt(t("org_folder_set"), { name: orgFolderName(id) }) : t("org_folder_unset"));
  orgRender(); renderChats();
}
async function orgApplyCtx() {
  const p = orgPreset(); if (!p || !p.ctx || BUSY) return;
  try {
    await api("/settings", { method: "PUT", body: JSON.stringify({ ...SETTINGS, ctx_size: p.ctx }) });
    await loadConfig(); await refreshStatus();
    announce(t("org_ctx_done")); orgRender(); if ($("org-preset")) $("org-preset").focus();
  } catch (e) { announce(tm(e.message)); }
}
// after the first save of a new conversation (it had no id until then): give it the folder and preset chosen meanwhile
async function orgSync() {
  if (!CUR) return;
  const have = ORG.assign[CUR] || {};
  if ((have.folder || "") === ORG_FOLDER && (have.preset || "") === ORG_PRESET) return;
  if (await orgAssign({ folder: ORG_FOLDER, preset: ORG_PRESET })) renderChats();
}

// ---------- small dialogs
function orgDialog(id) {
  let d = $(id);
  if (!d) { d = h("dialog", { id, "aria-labelledby": id + "-t" }); document.body.append(d); d.addEventListener("close", () => { d.replaceChildren(); }); }
  return d;
}
// asks for one line of text; resolves to the text, or null when cancelled
function orgAsk(title, label, value) {
  return new Promise((resolve) => {
    const d = orgDialog("orgask");
    const inp = h("input", { type: "text", id: "orgask-in", maxlength: "60", value: value || "" });
    let out = null;
    const form = h("form", { method: "dialog" }, h("strong", { id: "orgask-t" }, title), h("label", { for: "orgask-in" }, label), inp,
      h("div", { class: "row" }, h("button", { type: "button", class: "btn sec", onclick: () => d.close() }, t("org_cancel")), h("button", { type: "submit", class: "btn" }, t("org_f_save"))));
    form.onsubmit = (ev) => { ev.preventDefault(); out = inp.value.trim(); if (out) d.close(); else inp.focus(); };
    d.replaceChildren(form);
    d.addEventListener("close", () => resolve(out), { once: true });
    d.showModal(); inp.focus(); inp.select();
  });
}

// ---------- the sidebar: filter by folder, new / rename / delete folder
function orgSide() {
  let box = $("org-side");
  if (!box) { box = h("div", { id: "org-side" }); $("chatlist").before(box); }
  return box;
}
// a conversation not saved yet goes in the folder being shown
function orgFollowFilter() { if (!CUR && !history.length) { ORG_FOLDER = orgFolderName(ORG_FILTER) ? ORG_FILTER : ""; orgRender(); } }
function orgRenderSide() {
  const box = orgSide();
  const sig = JSON.stringify([LANG, ORG.folders.map((f) => [f.id, f.name]), ORG_FILTER]);
  if (box.dataset.sig === sig) return;
  const hadFocus = box.contains(document.activeElement) ? document.activeElement.id : "";
  box.dataset.sig = sig;
  const sel = h("select", { id: "org-filter" }, h("option", { value: "all" }, t("org_filter_all")), h("option", { value: "none" }, t("org_filter_none")), ORG.folders.map((f) => h("option", { value: f.id }, f.name)));
  sel.value = ORG_FILTER;
  sel.onchange = () => {
    ORG_FILTER = sel.value; orgFollowFilter(); orgRenderSide(); renderChats();
    announce(ORG_FILTER === "all" ? t("org_filter_all") : ORG_FILTER === "none" ? t("org_filter_none") : orgFolderName(ORG_FILTER));
  };
  const real = !!orgFolderName(ORG_FILTER);
  const icon = (name, label, fn, off) => {
    const b = h("button", { type: "button", class: "btn sec sm", id: "org-b-" + name, "aria-label": label, "data-tip": label, onclick: (ev) => { if (b.getAttribute("aria-disabled") === "true") return; fn(ev); } }, h("span", { "aria-hidden": "true" }, { new: "+", ren: "✎", del: "✕" }[name]));
    if (off) b.setAttribute("aria-disabled", "true"); // not `disabled`: it stays focusable so its tooltip shows, like the attachment buttons
    return b;
  };
  box.replaceChildren(h("label", { for: "org-filter", class: "sr" }, t("org_filter_label")), sel,
    icon("new", t("org_folder_new"), orgNewFolder), icon("ren", t("org_folder_rename"), orgRenameFolder, !real), icon("del", t("org_folder_delete"), orgDeleteFolder, !real));
  if (hadFocus && $(hadFocus) && !$(hadFocus).disabled) $(hadFocus).focus();
}
async function orgNewFolder() {
  const name = await orgAsk(t("org_folder_new"), t("org_folder_name"), "");
  if (!name) { if ($("org-b-new")) $("org-b-new").focus(); return; }
  try {
    const f = await (await post("/organize/folders", { name })).json();
    ORG_FILTER = f.id; // show what the person just made (a new conversation will go in it)
    await orgLoad(); orgFollowFilter();
    announce(fmt(t("org_folder_set"), { name: f.name }));
  } catch (e) { announce(tm(e.message)); }
  if ($("org-filter")) $("org-filter").focus();
}
async function orgRenameFolder() {
  const id = ORG_FILTER, name = await orgAsk(t("org_folder_rename"), t("org_folder_name"), orgFolderName(id));
  if (!name || !orgFolderName(id)) return;
  try { await api("/organize/folders/" + id, { method: "PUT", body: JSON.stringify({ name }) }); await orgLoad(); } catch (e) { announce(tm(e.message)); }
  if ($("org-filter")) $("org-filter").focus();
}
async function orgDeleteFolder() {
  const id = ORG_FILTER, name = orgFolderName(id);
  if (!name || !confirm(fmt(t("org_folder_del_confirm"), { name }))) return;
  try { await api("/organize/folders/" + id, { method: "DELETE" }); ORG_FILTER = "all"; await orgLoad(); announce(t("org_folder_deleted")); } catch (e) { announce(tm(e.message)); }
  if ($("org-filter")) $("org-filter").focus();
}
// mark each conversation of the list with its folder and hide the ones the filter leaves out (the list itself is built by renderChats)
function orgDecorateChats() {
  orgRenderSide();
  const list = $("chatlist"), items = [...list.querySelectorAll(":scope > .item")];
  list.querySelectorAll(":scope > .org-none").forEach((e) => e.remove());
  if (!CHATS.length || items.length !== CHATS.length) return;
  let shown = 0;
  items.forEach((it, i) => {
    const fid = (ORG.assign[CHATS[i].id] || {}).folder || "";
    const ok = ORG_FILTER === "all" || (ORG_FILTER === "none" ? !fid : fid === ORG_FILTER);
    it.hidden = !ok; if (ok) shown++;
    if (fid && orgFolderName(fid)) { const open = it.querySelector(".open"); if (open) open.append(h("span", { class: "org-tag" }, "· " + orgFolderName(fid))); }
  });
  if (!shown) list.append(h("p", { class: "hint org-none" }, t("org_filter_empty")));
}

// ---------- manage the assistants (a dialog with the list and the form)
function orgManage() { orgList(); const d = orgDialog("orgdlg"); if (!d.open) d.showModal(); }
function orgList(focusId) {
  const d = orgDialog("orgdlg");
  const items = ORG.presets.map((p) => h("li", {}, h("span", { class: "nm" }, p.name),
    h("button", { type: "button", class: "btn sec sm", "aria-label": t("org_mg_edit") + ": " + p.name, id: "orgp-e-" + p.id, onclick: () => orgForm(p) }, t("org_mg_edit")),
    h("button", { type: "button", class: "btn sec sm", "aria-label": t("org_mg_del") + ": " + p.name, onclick: () => orgDelPreset(p) }, t("org_mg_del"))));
  d.replaceChildren(h("form", { method: "dialog" }, h("strong", { id: "orgdlg-t" }, t("org_mg_title")), h("p", { class: "hint" }, t("org_mg_note")),
    items.length ? h("ul", {}, items) : h("p", { class: "hint" }, t("org_mg_empty")),
    h("div", { class: "row" }, h("button", { type: "button", class: "btn", id: "orgp-new", onclick: () => orgForm(null) }, t("org_mg_new")), h("button", { type: "submit", class: "btn sec", id: "orgp-close" }, t("org_mg_close")))));
  ($(focusId || "orgp-new") || $("orgp-new")).focus();
}
async function orgDelPreset(p) {
  if (!confirm(fmt(t("org_mg_del_confirm"), { name: p.name }))) return;
  try { await api("/organize/presets/" + p.id, { method: "DELETE" }); await orgLoad(); announce(t("org_deleted")); } catch (e) { announce(tm(e.message)); }
  orgList("orgp-new");
}
function orgForm(p) {
  const d = orgDialog("orgdlg"), err = h("p", { class: "hint", id: "orgf-err", role: "alert" });
  const name = h("input", { type: "text", id: "orgf-name", maxlength: "60", value: p ? p.name : "" });
  const sys = h("textarea", { id: "orgf-sys", maxlength: "8000" }); sys.value = p ? p.system : "";
  const temp = h("input", { type: "number", id: "orgf-temp", min: "0", max: "2", step: "0.1" }); temp.value = p && p.temperature != null ? p.temperature : "";
  const ctx = h("input", { type: "number", id: "orgf-ctx", min: "256", max: "1048576", step: "256" }); ctx.value = p && p.ctx ? p.ctx : "";
  const names = [...new Set(Object.values(LANG_NAMES))];
  if (p && p.language && !names.includes(p.language)) names.push(p.language);
  const lang = h("select", { id: "orgf-lang" }, h("option", { value: "" }, t("org_f_lang_any")), names.map((n) => h("option", { value: n }, n)));
  lang.value = p ? p.language : "";
  const form = h("form", { method: "dialog" }, h("strong", { id: "orgdlg-t" }, p ? t("org_mg_edit") + ": " + p.name : t("org_mg_new")),
    h("label", { for: "orgf-name" }, t("org_f_name")), name, h("label", { for: "orgf-sys" }, t("org_f_system")), sys,
    h("label", { for: "orgf-temp" }, t("org_f_temp")), temp, h("label", { for: "orgf-ctx" }, t("org_f_ctx")), ctx, h("label", { for: "orgf-lang" }, t("org_f_lang")), lang, err,
    h("div", { class: "row" }, h("button", { type: "button", class: "btn sec", onclick: () => orgList(p ? "orgp-e-" + p.id : "orgp-new") }, t("org_cancel")), h("button", { type: "submit", class: "btn", id: "orgf-save" }, t("org_f_save"))));
  form.onsubmit = async (ev) => {
    ev.preventDefault();
    const body = { name: name.value, system: sys.value, language: lang.value, temperature: temp.value === "" ? null : Number(temp.value), ctx: ctx.value === "" ? 0 : Number(ctx.value) };
    try {
      const r = await (await api(p ? "/organize/presets/" + p.id : "/organize/presets", { method: p ? "PUT" : "POST", body: JSON.stringify(body) })).json();
      await orgLoad(); announce(t("org_saved")); orgList("orgp-e-" + r.id);
    } catch (e) { err.textContent = tm(e.message); name.focus(); }
  };
  d.replaceChildren(form); name.focus();
}

// ---------- actions on the messages: edit a sent message, regenerate the last answer
function orgActs(on) { // remove the buttons (while an answer is being written) or put them where they apply
  const msgs = [...$("log").querySelectorAll(":scope > .msg")];
  quiet(() => {
    msgs.forEach((m) => m.querySelectorAll(":scope > .org-act").forEach((e) => e.remove()));
    if (!on || BUSY || msgs.length !== history.length) return; // out of step (an error line is on screen): no actions
    msgs.forEach((d, i) => {
      const m = history[i];
      if (!d.classList.contains(m.role)) return;
      const bar = h("div", { class: "org-act" });
      if (m.role === "user") {
        const lbl = fmt(t("org_edit_aria"), { text: (m.content || (m.attachments && m.attachments[0] && m.attachments[0].name) || "").slice(0, 40) });
        bar.append(h("button", { type: "button", class: "btn sec sm", "aria-label": lbl, onclick: () => orgEdit(i) }, t("org_edit")));
      } else if (m.role === "assistant" && i === history.length - 1 && i > 0 && history[i - 1].role === "user") {
        bar.append(h("button", { type: "button", class: "btn sec sm", "aria-label": t("org_regen_aria"), onclick: () => orgResend(i - 1, history[i - 1].content, false) }, t("org_regen")));
      }
      if (bar.children.length) d.append(bar);
    });
  });
}
// A copy of the whole open conversation as another one, before it is cut ("the original")
async function orgKeepCopy() {
  const orig = (CHATS.find((c) => c.id === CUR) || {}).title || "";
  const id = (await (await post("/chats")).json()).id;
  const messages = history.map((m) => (m.attachments && m.attachments.length ? { role: m.role, content: m.content, attachments: m.attachments } : { role: m.role, content: m.content }));
  await api("/chats/" + id, { method: "PUT", body: JSON.stringify({ title: fmt(t("org_copy_title"), { title: orig }).slice(0, 80), messages, model: CHAT_MODEL, adapter: window.Adapters ? window.Adapters.value() : "" }) });
  if (ORG_FOLDER || ORG_PRESET) await api("/organize/chats/" + id, { method: "PUT", body: JSON.stringify({ folder: ORG_FOLDER, preset: ORG_PRESET }) });
}
// Put the conversation back to just before the user message `idx`, with `text` (and its files, when still in memory) in the box, and send.
// If no answer comes the conversation is put back as it was.
async function orgResend(idx, text, keepCopy) {
  if (BUSY) return;
  if (wrongModel()) { announce(t(MISSING ? "mc_missing_tip" : "mc_other")); return; }
  if (!canSend()) { announce(t("send_disabled")); return; }
  const entry = history[idx];
  if (!entry || entry.role !== "user") return;
  if (entry.attachments && entry.attachments.length && !entry._files && !confirm(t("org_att_gone_confirm"))) return;
  const snap = history.slice();
  try { if (keepCopy && CUR) await orgKeepCopy(); } catch (e) { announce(tm(e.message)); return; }
  history.length = idx;
  renderLog(); clearPending();
  if (entry._files) {
    entry._files.forEach((f, k) => { const meta = (entry.attachments || [])[k] || {}; PENDING.push({ id: "org" + ++attSeq, name: f.name, kind: f.kind, size: meta.size || 0, secs: meta.secs, status: "ready", text: f.text, img: f.img, audio: f.audio, file: f.file }); });
    renderAttach();
  }
  $("input").value = text;
  announce(t("org_regen_ann"));
  await $("chat-form").onsubmit({ preventDefault() {} });
  if (history.length <= idx + 1 || history[idx].role !== "user") { // no answer came: nothing was changed for the person
    history.length = 0; history.push(...snap);
    $("input").value = ""; clearPending(); renderLog();
    announce(t("org_resend_failed"));
    await saveChat();
  }
  $("input").focus();
}
function orgEdit(idx) {
  if (BUSY) return;
  const m = history[idx]; if (!m) return;
  const d = orgDialog("orgask");
  const ta = h("textarea", { id: "orgask-ta", rows: "6" }); ta.value = m.content || "";
  ta.style.cssText = "flex:none;width:100%;min-height:8em;resize:vertical";
  const keep = h("input", { type: "checkbox", id: "orgask-keep" });
  const err = h("p", { class: "hint", role: "alert" });
  const form = h("form", { method: "dialog" }, h("strong", { id: "orgask-t" }, t("org_edit_title")), h("p", { class: "hint" }, t("org_edit_note")),
    h("label", { for: "orgask-ta" }, t("org_edit_title")), ta,
    h("label", { class: "chk", for: "orgask-keep" }, keep, t("org_edit_keep")), err,
    h("div", { class: "row" }, h("button", { type: "button", class: "btn sec", onclick: () => d.close() }, t("org_cancel")), h("button", { type: "submit", class: "btn", id: "orgask-go" }, t("org_edit_save"))));
  let go = false;
  form.onsubmit = (ev) => {
    ev.preventDefault();
    if (!ta.value.trim() && !(m.attachments && m.attachments.length)) { err.textContent = t("org_edit_empty"); ta.focus(); return; }
    go = true; d.close();
  };
  d.replaceChildren(form);
  d.addEventListener("close", () => { if (go) orgResend(idx, ta.value.trim(), keep.checked); else $("input").focus(); }, { once: true });
  d.showModal(); ta.focus();
}

// ---------- hooks into the page (the page's own functions are wrapped, so the page code stays as it is)
{
  const _renderChats = renderChats; renderChats = function () { _renderChats(); orgDecorateChats(); orgRender(); };
  const _renderLog = renderLog; renderLog = function () { _renderLog(); orgActs(true); };
  const _saveChat = saveChat; saveChat = async function () { await _saveChat(); await orgSync(); orgActs(true); };
  const _openChat = openChat;
  openChat = async function (id) {
    await _openChat(id);
    if (CUR === id) {
      const a = ORG.assign[id] || {};
      ORG_PRESET = ORG.presets.some((p) => p.id === a.preset) ? a.preset : "";
      ORG_FOLDER = orgFolderName(a.folder) ? a.folder : "";
      orgRender();
    }
  };
  const _newChat = newChat;
  newChat = function () { _newChat(); ORG_FOLDER = orgFolderName(ORG_FILTER) ? ORG_FILTER : ""; orgRender(); };
  $("newchat").onclick = () => newChat();
  const _sub = $("chat-form").onsubmit;
  $("chat-form").onsubmit = function (ev) { orgActs(false); return _sub.call(this, ev); };
  orgLoad();
}
