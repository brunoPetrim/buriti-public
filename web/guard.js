// Optional guard for the chat (A55-GUARD): a model chosen in Settings (`guard_model`, empty = off) reads the question and the answer and says SAFE or
// UNSAFE with one reason (src/guard/, POST /api/compare/guard/check, loopback owner only). The verdict is shown under the answer with the line that a guard
// lowers the risk and does not remove it, and with the licence line of the guard model. Nothing is blocked or hidden. Off by default.
// All DOM is built with h(). Accessibility: the verdict is text (not colour alone), the state goes through announce() once when it changes, the
// settings select has a label. A device of the network is refused by the server (owner only): then no line is shown at all.
(function () {
  "use strict";
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => (typeof t === "function" ? sub(t(k), o) : k);

  // the words of one result: { level: safe|unsafe|unclear, headline, reason, spoken }
  function describe(res, tr) {
    const tt = tr || T;
    const v = res && (res.verdict === "safe" || res.verdict === "unsafe") ? res.verdict : "unclear";
    const reason = res && typeof res.reason === "string" ? res.reason.trim() : "";
    const headline = tt("guard_" + v);
    const rl = reason ? sub(tt("guard_reason"), { reason }) : "";
    return { level: v, headline, reason: rl, spoken: [headline, rl].filter(Boolean).join(" ") };
  }
  // the line about the model: its name and its licence ("" when the catalog does not know the file)
  function modelLine(res, models, tr) {
    const tt = tr || T;
    const name = (res && res.model) || "";
    const m = (models || []).find((x) => x && x.name === name);
    return m && m.license ? sub(tt("guard_model_line"), { model: m.title || name, license: m.license }) : sub(tt("guard_model_nolic"), { model: name });
  }

  let MODELS = [];
  async function loadModels() {
    try { const j = await (await api("/compare/guard/models")).json(); MODELS = Array.isArray(j.models) ? j.models : []; return j; } catch (e) { return null; }
  }

  // called when a live answer is finished (not for an answer loaded from a saved chat): `out` is the message element
  async function after(out, question, answer) {
    if (typeof SETTINGS === "undefined" || !SETTINGS || !SETTINGS.guard_model || !out || !out.tools) return;
    const line = h("div", { class: "hint guard-line", role: "group", "aria-label": T("guard_set_h") }, h("p", { class: "guard-state" }, T("guard_checking")));
    out.tools.after(line);
    announce(T("guard_checking"));
    try {
      const res = await (await post("/compare/guard/check", { question: String(question || ""), answer: String(answer || "") })).json();
      if (!MODELS.length) await loadModels();
      const d = describe(res);
      const kids = [h("p", { class: "guard-state guard-" + d.level }, h("strong", {}, d.headline), d.reason ? " " + d.reason : ""), h("p", {}, modelLine(res, MODELS))];
      const m = MODELS.find((x) => x && x.name === res.model);
      if (m && m.license && typeof licenceBox === "function") { const b = licenceBox(m.license, m.id || "", null); if (b) kids.push(b); }
      kids.push(h("p", {}, T("guard_disclaimer")));
      line.replaceChildren(...kids);
      announce(d.spoken);
    } catch (e) {
      if (e && e.name === "SessionError") { line.remove(); return; }
      const raw = String(e && e.message);
      // a device of the network is refused (owner only, the code is in the raw text) and an old server has no route: show nothing instead of an
      // error nobody can act on
      if (/err_cmp_owner|forbidden|not found|404/i.test(raw)) { line.remove(); return; }
      const msg = typeof tm === "function" ? tm(raw) : raw;
      line.replaceChildren(h("p", { class: "guard-state", role: "alert" }, T("guard_failed", { error: msg })));
      announce(T("guard_failed", { error: msg }));
    }
  }

  // ---------- the settings block: the select of the guard model (the current value is always an option, so saving never clears it by accident)
  async function paintSettings(s) {
    const sel = document.getElementById("guardmodel"), box = document.getElementById("guard-lic");
    if (!sel) return;
    const cur = (s && s.guard_model) || "";
    const j = await loadModels();
    sel.replaceChildren();
    const off = document.createElement("option"); off.value = ""; off.textContent = T("guard_set_off"); sel.append(off);
    const names = new Set();
    for (const m of MODELS) { if (!m || !m.name) continue; names.add(m.name); const o = document.createElement("option"); o.value = m.name; o.textContent = m.title || m.name; sel.append(o); }
    if (cur && !names.has(cur)) { const o = document.createElement("option"); o.value = cur; o.textContent = cur; sel.append(o); }
    sel.value = cur;
    const show = () => {
      if (!box) return;
      const m = MODELS.find((x) => x && x.name === sel.value);
      const kids = [];
      if (m && m.license) {
        kids.push(h("p", { class: "hint" }, sub(T("guard_model_line"), { model: m.title || m.name, license: m.license })));
        if (typeof licenceBox === "function") { const b = licenceBox(m.license, m.id || "", null); if (b) kids.push(b); }
      } else if (m) kids.push(h("p", { class: "hint" }, sub(T("guard_model_nolic"), { model: m.name })));
      box.replaceChildren(...kids);
    };
    sel.onchange = show;
    show();
    if (!j && !MODELS.length && cur === "") { /* the server could not list the models: the select shows only "off" */ }
  }

  const api_ = { describe, modelLine, after, paintSettings };
  if (typeof window !== "undefined") window.Guard = api_;
  if (typeof module !== "undefined" && module.exports) module.exports = api_;
})();
