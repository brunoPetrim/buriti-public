// Start with the system (ROADMAP 22): the switch in Settings. The real state lives in the system (registry value, LaunchAgent or XDG
// file), `GET/POST /api/autostart` (owner only, loopback) reads and changes it. A moved program (the entry points to another copy) is
// shown with a Fix button. All DOM is built with h() (no HTML strings). Accessibility: a real checkbox with a label, results through announce().
(function () {
  "use strict";
  const sub = (s, o) => String(s).replace(/\{(\w+)\}/g, (_, k) => (o && o[k] != null ? o[k] : "{" + k + "}"));
  const T = (k, o) => sub(t(k), o);

  // ---------- pure helpers (checked by tools/autostart.test.js)
  // what the line under the switch says: [i18n key, values]
  function stateLine(j) {
    if (!j || j.supported === false) return ["as_unsupported", {}];
    if (j.state === "on") return ["as_state_on", {}];
    if (j.state === "moved") return j.registered ? ["as_state_moved", { path: j.registered }] : ["as_state_moved_unknown", {}];
    return ["as_state_off", {}];
  }
  // is the switch checked? A moved entry counts as on (it is registered), and the Fix button repairs it.
  function isOn(j) { return !!(j && j.supported !== false && (j.state === "on" || j.state === "moved")); }
  function needsFix(j) { return !!(j && j.supported !== false && j.state === "moved"); }
  function postBody(checked) { return { enabled: !!checked }; }
  window.asPure = { stateLine, isOn, needsFix, postBody };

  const card = typeof document !== "undefined" && document.getElementById("as-card");
  if (!card) return;
  // the routes change this user's login items: owner only, a device of the network would only get refusals
  if (!["127.0.0.1", "localhost", "[::1]"].includes(location.hostname)) { card.hidden = true; return; }

  let DATA = null, SIG = "", SENT_LANG = "";
  // The tray menu is native: it cannot read the language chosen in this page. Tell the program once per language (the route changes
  // nothing and writes nothing when the language is already recorded). Failures are ignored: the tray then follows the system language.
  function syncLang() {
    if (typeof LANG !== "string" || !LANG || LANG === SENT_LANG) return;
    SENT_LANG = LANG;
    post("/ui-lang", { lang: LANG }).catch(() => {});
  }
  const R = {};

  function errText(e) { return (typeof tm === "function" ? tm(e && e.message) : String(e && e.message)) || ""; }

  function paint() {
    const sig = JSON.stringify([LANG, DATA]);
    if (sig === SIG) return; // nothing changed: keep the keyboard focus and say nothing again
    SIG = sig;
    const [key, vals] = stateLine(DATA);
    R.box.checked = isOn(DATA);
    R.box.disabled = !DATA || DATA.supported === false;
    R.state.textContent = T(key, vals);
    R.fix.hidden = !needsFix(DATA);
  }

  async function load() {
    try { DATA = await (await api("/autostart")).json(); } catch (e) { DATA = null; R.state.textContent = errText(e); SIG = ""; return; }
    paint();
  }

  async function send(enabled) {
    R.err.textContent = "";
    try {
      DATA = await (await post("/autostart", postBody(enabled))).json();
      if (typeof SETTINGS === "object" && SETTINGS) SETTINGS.autostart = enabled; // the Save button of Settings must not send the old value back
      SIG = "";
      paint();
      announce(t(enabled ? "as_saved_on" : "as_saved_off"));
    } catch (e) {
      R.err.textContent = errText(e);
      announce(R.err.textContent);
      await load();
    }
  }

  function build() {
    R.box = h("input", { type: "checkbox", id: "as-box", "aria-describedby": "as-hint as-state" });
    R.box.onchange = () => send(R.box.checked);
    R.lbl = h("span", {}, t("as_label"));
    R.label = h("label", { class: "check" }, R.box, " ", R.lbl);
    R.hint = h("p", { class: "hint", id: "as-hint" }, t("as_hint"));
    R.state = h("p", { class: "hint", id: "as-state" });
    R.fix = h("button", { class: "btn sec sm", type: "button", id: "as-fix", hidden: "" }, t("as_fix"));
    R.fix.onclick = () => send(true);
    R.err = h("p", { class: "hint", id: "as-err", role: "alert" });
    R.title = h("h3", { style: "margin-top:0" }, t("as_title"));
    card.replaceChildren(R.title, R.label, R.hint, R.state, R.fix, R.err);
  }

  // texts follow the language without rebuilding the controls (keeps the focus)
  function retext() {
    R.title.textContent = t("as_title"); R.lbl.textContent = t("as_label"); R.hint.textContent = t("as_hint"); R.fix.textContent = t("as_fix");
    SIG = ""; paint();
  }

  build();
  load();
  syncLang();
  window.asRefresh = load;
  window.asRelang = function () { if (R.box) retext(); syncLang(); };
})();
