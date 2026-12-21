// Named custom models, Modelfile style: the card at the end of the API screen. A name stands for a base model (one that is installed here)
// plus a saved system prompt and sampling values; API clients pass the name as `model` (OpenAI, Anthropic and Ollama formats). The server
// keeps them in `named-models.json` (GET/PUT/DELETE /api/named-models, owner only). All DOM is built with h() (no innerHTML).
// Accessibility: real <button>s, labelled fields, results through announce(), the list is repainted only when it really changed.
(function () {
  "use strict";
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);

  // ---------- pure helpers (checked by tools/named-models.test.js)
  const TEMPLATES = ["auto", "generic"];
  // one stop string per line, empty lines dropped, at most 8
  function stopLines(text) { return String(text || "").split(/\r?\n/).map((s) => s.trim()).filter(Boolean).slice(0, 8); }
  // a number field: "" = not set (null); anything that is not a finite number = NaN (the caller refuses it)
  function numOrNull(s) { const v = String(s == null ? "" : s).trim(); if (v === "") return null; const n = Number(v.replace(",", ".")); return Number.isFinite(n) ? n : NaN; }
  // the body of PUT /api/named-models/{name} from the form values; `bad` names the first field that is not a number
  function formBody(f) {
    const num = { temperature: numOrNull(f.temperature), top_p: numOrNull(f.top_p), top_k: numOrNull(f.top_k), repeat_penalty: numOrNull(f.repeat_penalty) };
    for (const k of Object.keys(num)) if (Number.isNaN(num[k])) return { bad: k };
    if (num.top_k != null && (!Number.isInteger(num.top_k) || num.top_k < 0)) return { bad: "top_k" };
    // A35-DECIDE: the context size of the name (256 to 32768, "" = not set) and its chat template ("" = not set)
    const ctx = numOrNull(f.ctx);
    if (Number.isNaN(ctx) || (ctx != null && (!Number.isInteger(ctx) || ctx < 256 || ctx > 32768))) return { bad: "ctx" };
    const template = String(f.template || "").trim();
    if (template !== "" && !TEMPLATES.includes(template)) return { bad: "template" };
    return { body: { base: String(f.base || "").trim(), system: String(f.system || ""), temperature: num.temperature, top_p: num.top_p, top_k: num.top_k, repeat_penalty: num.repeat_penalty, stop: stopLines(f.stop), ctx, template: template === "" ? null : template } };
  }
  function fromEntry(n) {
    const s = (v) => (v == null ? "" : String(v));
    return { name: n.name, base: n.base, system: n.system || "", temperature: s(n.temperature), top_p: s(n.top_p), top_k: s(n.top_k), repeat_penalty: s(n.repeat_penalty), stop: (n.stop || []).join("\n"), ctx: s(n.ctx), template: s(n.template) };
  }
  window.nmPure = { stopLines, numOrNull, formBody, fromEntry };

  const card = typeof document !== "undefined" && document.getElementById("nm-card");
  if (!card) return;
  // the routes are owner only (loopback): a device of the network would only get refusals, so the card is not shown there
  if (!["127.0.0.1", "localhost", "[::1]"].includes(location.hostname)) { card.hidden = true; return; }

  let DATA = { models: [], limits: {} }, SIG = "", CONFIRM = "", EDITING = "";
  const R = {}; // refs of the form

  function errText(e) { return (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || ""; }

  async function load() {
    try { DATA = await (await api("/named-models")).json(); } catch { DATA = { models: [], limits: {} }; }
    paintList();
  }

  function templateOptions() {
    return [["", "nm_template_unset"], ["auto", "nm_template_auto"], ["generic", "nm_template_generic"]].map(([v, k]) => h("option", { value: v }, t(k)));
  }

  function baseOptions(selected) {
    const names = (typeof MODELS !== "undefined" && Array.isArray(MODELS) ? MODELS : []).filter((m) => !m.embedding).map((m) => m.name);
    if (selected && !names.includes(selected)) names.push(selected);
    return [h("option", { value: "" }, t("nm_base_pick")), ...names.map((n) => h("option", { value: n }, n))];
  }

  // ---------- the list
  function paintList() {
    const sig = JSON.stringify([LANG, DATA.models, CONFIRM]);
    if (sig === SIG) return; // nothing changed: keep the keyboard focus and say nothing again
    SIG = sig;
    const box = R.list;
    if (!box) return;
    if (!DATA.models.length) { box.replaceChildren(h("p", { class: "hint" }, t("nm_none"))); return; }
    const ul = h("ul", { class: "nm-list" });
    for (const n of DATA.models) {
      const row = h("li", {},
        h("span", { class: "nm-n" }, h("strong", {}, n.name), " ", h("code", { style: "direction:ltr;unicode-bidi:isolate" }, n.base),
          n.base_ready ? "" : h("span", { class: "hint" }, " – " + t("nm_base_missing"))));
      if (CONFIRM === n.name) {
        const yes = h("button", { class: "btn sm", type: "button", id: "nm-confirm" }, t("nm_delete_yes"));
        yes.onclick = () => remove(n.name);
        const no = h("button", { class: "btn sec sm", type: "button" }, t("nm_cancel"));
        no.onclick = () => { CONFIRM = ""; paintList(); const b = document.getElementById("nm-del-" + n.name); if (b) b.focus(); };
        row.append(h("span", { class: "hint" }, " " + T("nm_delete_ask", { name: n.name })), yes, no);
      } else {
        const ed = h("button", { class: "btn sec sm", type: "button", "aria-label": t("nm_edit") + ": " + n.name }, t("nm_edit"));
        ed.onclick = () => edit(n);
        const del = h("button", { class: "btn sec sm", type: "button", id: "nm-del-" + n.name, "aria-label": t("nm_delete") + ": " + n.name }, t("nm_delete"));
        del.onclick = () => { CONFIRM = n.name; paintList(); const c = document.getElementById("nm-confirm"); if (c) c.focus(); };
        row.append(ed, del);
      }
      ul.append(row);
    }
    box.replaceChildren(ul);
  }

  // ---------- the form
  function field(id, labelKey, input, hintKey) {
    R[id + "L"] = h("label", { for: "nm-" + id }, t(labelKey));
    R[id + "L"].dataset.k = labelKey;
    const kids = [R[id + "L"], input];
    if (hintKey) { const p = h("p", { class: "hint", id: "nm-" + id + "-hint" }, t(hintKey)); p.dataset.k = hintKey; input.setAttribute("aria-describedby", p.id); kids.push(p); }
    return kids;
  }
  function num(id) { return h("input", { type: "text", inputmode: "decimal", id: "nm-" + id, autocomplete: "off", style: "max-width:12ch" }); }

  function build() {
    R.name = h("input", { type: "text", id: "nm-name", autocomplete: "off", maxlength: "48", spellcheck: "false" });
    R.base = h("select", { id: "nm-base" }, baseOptions(""));
    R.system = h("textarea", { id: "nm-system", rows: "4", style: "width:100%" });
    R.temperature = num("temperature"); R.top_p = num("top_p"); R.top_k = num("top_k"); R.repeat_penalty = num("repeat_penalty");
    R.stop = h("textarea", { id: "nm-stop", rows: "2", style: "width:100%", spellcheck: "false" });
    R.ctx = num("ctx");
    R.template = h("select", { id: "nm-template" }, templateOptions());
    R.save = h("button", { class: "btn", type: "button", id: "nm-save" }, t("nm_save"));
    R.save.onclick = save;
    R.clear = h("button", { class: "btn sec", type: "button", id: "nm-new" }, t("nm_new"));
    R.clear.onclick = () => { fill({ name: "", base: "", system: "", temperature: "", top_p: "", top_k: "", repeat_penalty: "", stop: "", ctx: "", template: "" }); EDITING = ""; R.name.focus(); };
    R.err = h("p", { class: "hint", id: "nm-err", role: "alert" });
    R.list = h("div", { id: "nm-listbox" });
    R.title = h("h3", { style: "margin-top:0" }, t("nm_title"));
    R.what = h("p", {}, t("nm_what"));
    R.form = h("div", { class: "nm-form" },
      ...field("name", "nm_name", R.name, "nm_name_hint"),
      ...field("base", "nm_base", R.base),
      ...field("system", "nm_system", R.system),
      h("div", { class: "nm-nums" },
        h("div", {}, ...field("temperature", "nm_temp", R.temperature)),
        h("div", {}, ...field("top_p", "nm_top_p", R.top_p)),
        h("div", {}, ...field("top_k", "nm_top_k", R.top_k)),
        h("div", {}, ...field("repeat_penalty", "nm_repeat", R.repeat_penalty))),
      h("p", { class: "hint", id: "nm-params-hint" }, t("nm_params_hint")),
      ...field("stop", "nm_stop", R.stop, "nm_stop_hint"),
      ...field("ctx", "nm_ctx", R.ctx, "nm_ctx_hint"),
      ...field("template", "nm_template", R.template, "nm_template_hint"),
      h("div", { class: "nm-act" }, R.save, R.clear), R.err);
    const st = document.createElement("style");
    st.textContent = ".nm-list{list-style:none;margin:6px 0 0;padding:0;display:flex;flex-direction:column;gap:6px}.nm-list li{display:flex;flex-wrap:wrap;gap:6px;align-items:center}.nm-n{flex:1 1 20ch;min-width:0;overflow-wrap:anywhere}.nm-nums{display:flex;flex-wrap:wrap;gap:0 16px}.nm-act{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}#nm-card textarea,#nm-card select{width:100%;max-width:100%}";
    document.head.append(st);
    card.replaceChildren(R.title, R.what, R.list, R.form);
  }

  // the texts are painted again when the language changes (the form keeps what the user typed)
  function paintTexts() {
    R.title.textContent = t("nm_title"); R.what.textContent = t("nm_what");
    for (const e of card.querySelectorAll("[data-k]")) e.textContent = t(e.dataset.k);
    document.getElementById("nm-params-hint").textContent = t("nm_params_hint");
    R.save.textContent = t("nm_save"); R.clear.textContent = t("nm_new");
    const v = R.base.value; R.base.replaceChildren(...baseOptions(v)); R.base.value = v;
    const tv = R.template.value; R.template.replaceChildren(...templateOptions()); R.template.value = tv;
  }

  function fill(f) {
    R.name.value = f.name; R.system.value = f.system; R.stop.value = f.stop;
    R.ctx.value = f.ctx || ""; R.template.value = f.template || "";
    for (const k of ["temperature", "top_p", "top_k", "repeat_penalty"]) R[k].value = f[k];
    R.base.replaceChildren(...baseOptions(f.base)); R.base.value = f.base;
    R.err.textContent = "";
  }
  function edit(n) { EDITING = n.name; fill(fromEntry(n)); R.name.focus(); }

  async function save() {
    const name = R.name.value.trim();
    R.err.textContent = "";
    const f = formBody({ base: R.base.value, system: R.system.value, temperature: R.temperature.value, top_p: R.top_p.value, top_k: R.top_k.value, repeat_penalty: R.repeat_penalty.value, stop: R.stop.value, ctx: R.ctx.value, template: R.template.value });
    if (f.bad) { R.err.textContent = f.bad === "ctx" ? t("nm_bad_ctx") : f.bad === "template" ? t("nm_bad_template") : T("nm_bad_number", { field: f.bad }); R[f.bad].focus(); return; }
    if (!name) { R.err.textContent = t("nm_need_name"); R.name.focus(); return; }
    if (!f.body.base) { R.err.textContent = t("nm_need_base"); R.base.focus(); return; }
    try {
      DATA = await (await api("/named-models/" + encodeURIComponent(name), { method: "PUT", body: JSON.stringify(f.body) })).json();
      EDITING = name; SIG = ""; paintList();
      announce(T("nm_saved", { name }));
    } catch (e) { R.err.textContent = errText(e); }
  }
  async function remove(name) {
    try {
      DATA = await (await api("/named-models/" + encodeURIComponent(name), { method: "DELETE" })).json();
      CONFIRM = ""; SIG = ""; paintList();
      announce(T("nm_deleted", { name }));
      if (R.name.value.trim() === name) fill({ name: "", base: "", system: "", temperature: "", top_p: "", top_k: "", repeat_penalty: "", stop: "", ctx: "", template: "" });
      R.name.focus();
    } catch (e) { CONFIRM = ""; SIG = ""; R.err.textContent = errText(e); paintList(); }
  }

  window.nmRelang = function () { if (!R.list) return; paintTexts(); SIG = ""; paintList(); };
  build();
  // the installed models arrive after the page script ran: fill the base list again when the API screen is opened
  window.nmRefresh = function () { if (!R.list) return; const v = R.base.value; R.base.replaceChildren(...baseOptions(v)); R.base.value = v; load(); };
  load();
})();
