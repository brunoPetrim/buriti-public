// "Adapter for this conversation" (a70, ROADMAP 138): the LoRA adapters of the card in Models are what every answer uses; here ONE conversation
// chooses another one, or none, without loading the model again. The choice is saved with the conversation and sent as `adapter` in /api/chat.
// GET /api/lora/choices belongs to the owner of this computer: on a paired device the list does not come and the row stays hidden.
// The pure part is at the top and is exported for tools/adapters.test.js.
(function () {
  "use strict";

  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (m, k) => (o && o[k] != null ? o[k] : m));

  // The lines of the list. `list` = the installed adapters (null = not known), `value` = "" (as in Models), "none" or an id, `tr` = the translator.
  function options(list, value, tr) {
    const all = list || [], on = all.filter((a) => a.on).map((a) => a.name);
    const out = [
      { value: "", text: on.length ? sub(tr("adp_default"), { names: on.join(", ") }) : tr("adp_default_none") },
      { value: "none", text: tr("adp_none") },
    ];
    for (const a of all) {
      // two adapters with one name: the id tells them apart
      const twin = all.some((b) => b !== a && b.name === a.name);
      if (a.fits) out.push({ value: a.id, text: twin ? a.name + " (" + a.id + ")" : a.name });
    }
    if (value && !out.some((o) => o.value === value)) {
      const a = all.find((x) => x.id === value);
      out.push({ value, text: list ? sub(tr("adp_gone"), { name: a ? a.name : value }) : value });
    }
    return out;
  }
  // shown when there is something to choose, or something chosen that must be seen
  const visible = (list, value) => !!value || (list || []).some((a) => a.fits);
  function put(body, value) {
    if (value) body.adapter = value;
    return body;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { options, visible, put };
    return;
  }

  const el = (id) => document.getElementById(id);
  let list = null, value = "", drawn = "";

  function draw() {
    const show = visible(list, value), opts = options(list, value, t), sel = el("adp-sel");
    const now = JSON.stringify([show, value, opts]);
    if (now === drawn) return; // unchanged: the list may be open or focused
    drawn = now;
    sel.replaceChildren(...opts.map((o) => h("option", { value: o.value }, o.text)));
    sel.value = value;
    el("adp-row").hidden = !show;
  }
  async function load() {
    try { list = (await (await api("/lora/choices")).json()).adapters; } catch (e) { list = null; }
    draw();
  }
  function set(v) { value = typeof v === "string" ? v : ""; draw(); }

  el("adp-sel").addEventListener("change", () => {
    const sel = el("adp-sel");
    value = sel.value;
    drawn = "";
    draw();
    announce(sub(t("adp_set"), { name: sel.options[sel.selectedIndex].text }));
    if (CUR && !BUSY) saveChat(); // the choice belongs to the conversation, also when nothing more is asked today
  });

  window.Adapters = { load, set, value: () => value, body: (b) => put(b, value) };
  load();
})();
