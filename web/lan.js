// Network access: use Buriti from another computer of the same private network (button in the top bar, off by default).
// On this computer (loopback) the button opens a window to switch it on or off and shows the address, the PIN and examples for the
// web page, the CLI and the code assistant. On another computer (the page opened by IP address) there is no button: the page asks
// for the PIN once and keeps the paired session token for the tab. All DOM is built with h() (no innerHTML).
(function () {
  const REMOTE = !["127.0.0.1", "localhost", "[::1]"].includes(location.hostname);
  let LAN = { enabled: false, urls: [], addresses: [], pin: null, port: Number(location.port) || 8421 }, LAN_ERR = "", KEY = "", CGNAT_WANT = false;
  ICONS.network = '<rect x="9" y="2" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="16" y="16" width="6" height="6" rx="1"/><path d="M12 8v4M5 16v-4h14v4"/>';

  // ---------- the button
  function paintBtn() {
    const b = $("lan-btn"); if (!b) return;
    const label = t(LAN.enabled ? "lan_btn_on" : "lan_btn_off");
    b.replaceChildren(ico("network", 18));
    b.setAttribute("aria-label", label); b.setAttribute("aria-pressed", LAN.enabled ? "true" : "false");
    b.classList.toggle("lan-on", !!LAN.enabled);
    const tip = $("lan-tip"); if (tip) tip.textContent = label;
  }
  async function load() {
    try { LAN = Object.assign(LAN, await (await api("/lan")).json()); } catch {}
    paintBtn();
  }

  // ---------- paired devices (this computer only): who has the PIN-paired session, with a button to disconnect each one.
  // Repainted only when the list really changed, so the keyboard focus on a button is not lost every few seconds.
  const devBox = h("div", { id: "lan-devs" });
  let DEVSIG = null, POLL = 0;
  function devWhen(at) { try { return new Date(at * 1000).toLocaleString(undefined, { dateStyle: "short", timeStyle: "short" }); } catch { return ""; } }
  function paintDevices(force) {
    const list = LAN.enabled ? (LAN.devices || []) : [];
    const sig = JSON.stringify(list) + (window.BuritiLinkTest ? window.BuritiLinkTest.reportsSig() : "");
    if (!force && sig === DEVSIG) return;
    DEVSIG = sig;
    const kids = [h("h3", { id: "lan-dev-h", tabindex: "-1" }, t("lan_dev_h"))];
    if (!list.length) kids.push(h("p", { class: "hint" }, t("lan_dev_none")));
    else {
      const ul = h("ul", { class: "lan-devs" });
      for (const d of list) {
        const name = d.label || t("lan_dev_unknown");
        const b = h("button", { class: "btn sec sm", type: "button", "aria-label": t("lan_dev_off") + ": " + name + " " + d.ip }, t("lan_dev_off"));
        b.onclick = () => revoke("/lan/revoke", { id: d.id }, "lan_dev_gone");
        const lt = window.BuritiLinkTest, ltx = { port: LAN.port, refresh: () => paintDevices(true) }; // link test (src/linktest.rs)
        ul.append(h("li", { class: "lan-dev" },
          h("span", { class: "lan-dev-n" }, h("strong", {}, name), " ", h("code", { style: "direction:ltr;unicode-bidi:isolate" }, d.ip), " ", h("span", { class: "hint" }, devWhen(d.at))), lt && lt.toggleButton(d, name, ltx), b, lt && lt.reportLine(d, t), lt && lt.panel(d, ltx)));
      }
      kids.push(ul);
      const all = h("button", { class: "btn sec sm", type: "button", id: "lan-dev-all" }, t("lan_dev_all"));
      all.onclick = () => revoke("/lan/revoke-all", {}, "lan_dev_gone_all");
      kids.push(all);
    }
    kids.push(h("p", { class: "hint" }, t("lan_dev_hint")));
    kids.push(h("p", { class: "hint" }, t("lan_key_rotates"))); // disconnecting a device renews the API key (editors need the new one)
    devBox.replaceChildren(...kids);
  }
  async function revoke(path, bodyObj, msg) {
    LAN_ERR = "";
    try {
      LAN = Object.assign(LAN, await (await post(path, bodyObj)).json());
      KEY = ""; await apiKey(); // disconnecting a device also renews the API key: show the new one in the examples
      announce(t(msg));
    } catch (e) { LAN_ERR = tm(e.message); }
    render(); // the PIN changes with every disconnection: show the new one
    const f = $("lan-dev-all") || $("lan-dev-h"); if (f) f.focus();
  }
  async function pollDevices() {
    if (!dlg.open || !LAN.enabled) return;
    const oldPin = LAN.pin;
    try { LAN = Object.assign(LAN, await (await api("/lan")).json()); } catch { return; }
    if (window.BuritiLinkTest && LAN.enabled) await window.BuritiLinkTest.loadReports(); // the numbers the devices measured towards this computer
    if (!LAN.enabled || LAN.pin !== oldPin) { paintBtn(); render(); return; }
    paintDevices(false);
  }

  // ---------- the window (this computer only)
  const dlg = h("dialog", { id: "landlg", "aria-labelledby": "lan-title" });
  const body = h("div", { id: "lan-body", style: "padding:14px 16px" });
  function copyBtn(txt) {
    const b = h("button", { class: "btn sec sm", type: "button" }, t("lan_copy"));
    b.onclick = async () => {
      try { await navigator.clipboard.writeText(txt); } catch { const ta = h("textarea", { style: "position:fixed;opacity:0" }); ta.value = txt; document.body.append(ta); ta.select(); try { document.execCommand("copy"); } catch {} ta.remove(); }
      b.textContent = t("lan_copied"); announce(t("lan_copied")); setTimeout(() => (b.textContent = t("lan_copy")), 1500);
    };
    return b;
  }
  function example(title, text, code) {
    return h("div", { class: "card" }, h("h3", {}, title), h("p", { class: "hint" }, text), h("pre", { class: "code" }, code), copyBtn(code));
  }
  async function apiKey() {
    if (KEY) return KEY;
    try { KEY = (await (await api("/apikey")).json()).key || ""; } catch {}
    return KEY;
  }
  // "Show the conversations of this computer to the devices of the network" (off by default; with it off a device gets its own empty history)
  function shareBox() {
    const cb = h("input", { type: "checkbox", id: "lan-share", "aria-describedby": "lan-share-hint" });
    cb.checked = !!LAN.share_history;
    cb.onchange = async () => {
      if (!LAN.enabled) { LAN.share_history = cb.checked; return; }
      try {
        LAN = Object.assign(LAN, await (await post("/lan/history", { share: cb.checked })).json());
        announce(t(LAN.share_history ? "lan_hist_on_msg" : "lan_hist_off_msg"));
      } catch (e) { LAN_ERR = tm(e.message); }
      render();
    };
    return h("div", { class: "card", style: "margin-bottom:16px" }, h("label", { for: "lan-share" }, cb, " ", t("lan_hist_label")), h("p", { class: "hint", id: "lan-share-hint" }, t("lan_hist_hint")));
  }
  // "Also accept Tailscale-style addresses (100.64.0.0/10)": off by default, chosen when the access is switched on, not changeable while it is on
  function cgnatBox() {
    const cb = h("input", { type: "checkbox", id: "lan-cgnat", "aria-describedby": "lan-cgnat-hint" });
    cb.checked = CGNAT_WANT;
    cb.onchange = () => { CGNAT_WANT = cb.checked; };
    return h("div", { class: "card", style: "margin-bottom:16px" }, h("label", { for: "lan-cgnat" }, cb, " ", t("lan_cgnat_label")), h("p", { class: "hint", id: "lan-cgnat-hint" }, t("lan_cgnat_hint")));
  }
  function qrBox(url) {
    if (!url || !window.BuritiQR) return h("span", {});
    try {
      const q = window.BuritiQR.encode(url);
      return h("div", { class: "lan-qr" }, window.BuritiQR.svg(q, t("lan_qr_alt").replace("{url}", url)), h("p", { class: "hint" }, t("lan_qr_hint")));
    } catch (e) { return h("span", {}); } // an address that does not fit: the text address above is still there
  }
  function render() {
    const kids = [];
    kids.push(h("p", {}, t("lan_intro")));
    kids.push(h("p", { class: "card warn" }, t("lan_warn")));
    if (LAN_ERR) kids.push(h("p", { class: "hint", style: "color:var(--err)", role: "alert" }, LAN_ERR));
    if (!LAN.enabled) {
      kids.push(h("p", {}, h("strong", {}, t("lan_state_off"))));
      kids.push(shareBox());
      kids.push(cgnatBox());
      const go = h("button", { class: "btn", type: "button", id: "lan-enable" }, t("lan_enable"));
      go.onclick = () => set(true);
      kids.push(go);
    } else {
      const root = (LAN.urls && LAN.urls[0]) || "http://" + location.hostname + ":" + LAN.port;
      const ip = (LAN.addresses && LAN.addresses[0]) || location.hostname;
      kids.push(h("p", {}, h("strong", {}, t("lan_state_on"))));
      if (LAN.allow_cgnat) kids.push(h("p", { class: "hint" }, t("lan_cgnat_on")));
      kids.push(h("h3", {}, t("lan_addr")));
      for (const u of LAN.urls || []) kids.push(h("p", {}, h("code", { style: "font-size:1.15rem" }, u), " ", copyBtn(u)));
      kids.push(h("h3", {}, t("lan_pin")));
      kids.push(h("p", {}, h("code", { class: "lan-pin", "aria-label": String(LAN.pin || "").split("").join(" ") }, LAN.pin || "")));
      kids.push(h("p", { class: "hint" }, t("lan_pin_hint")));
      kids.push(qrBox((LAN.urls || [])[0])); // after the PIN: a phone camera opens the page; the PIN is still typed on the phone (it is never in the code)
      kids.push(shareBox());
      paintDevices(true);
      kids.push(devBox);
      const hostPort = ip + ":" + LAN.port;
      kids.push(example(t("lan_web_h"), t("lan_web_p"), root));
      kids.push(example(t("lan_cli_h"), t("lan_cli_p"),
        ["# Windows (PowerShell)", '$env:BURITI_REMOTE = "' + hostPort + '"; $env:BURITI_PIN = "' + (LAN.pin || "") + '"; buriti chat', "", "# macOS / Linux", "BURITI_REMOTE=" + hostPort + " BURITI_PIN=" + (LAN.pin || "") + " buriti chat"].join("\n")));
      const key = KEY || "<API key>";
      kids.push(example(t("lan_code_h"), t("lan_code_p"),
        [t("lan_base") + ": " + root + "/v1", t("lan_key") + ": " + key, "", "# Claude Code", "export ANTHROPIC_BASE_URL=" + root, "export ANTHROPIC_AUTH_TOKEN=" + key].join("\n")));
      const off = h("button", { class: "btn sec", type: "button", id: "lan-disable" }, t("lan_disable"));
      off.onclick = () => askOff();
      kids.push(h("div", { style: "margin-top:28px" }, off));
    }
    body.replaceChildren(...kids);
  }
  async function set(on) {
    LAN_ERR = "";
    try {
      const wantShare = on && !!LAN.share_history; // the box was ticked before switching on
      LAN = Object.assign(LAN, await (await post(on ? "/lan/enable" : "/lan/disable", on ? { allow_cgnat: CGNAT_WANT } : undefined)).json());
      if (!on) CGNAT_WANT = false;
      if (on && LAN.enabled && wantShare) LAN = Object.assign(LAN, await (await post("/lan/history", { share: true })).json());
      if (!on) LAN.share_history = false;
      if (on) await apiKey();
      announce(t(on ? "lan_on_msg" : "lan_off_msg"));
    } catch (e) { LAN_ERR = tm(e.message); }
    paintBtn(); render();
    if (dlg.open) { dlg.scrollTop = 0; body.scrollTop = 0; const ti = $("lan-title"); if (ti) ti.focus({ preventScroll: true }); dlg.scrollTop = 0; }
    else { const b = $("lan-btn"); if (b) b.focus(); }
  }
  async function open() {
    await load(); if (LAN.enabled) await apiKey();
    if (window.BuritiLinkTest && LAN.enabled) await window.BuritiLinkTest.loadReports();
    render(); dlg.showModal(); $("lan-title").focus();
    clearInterval(POLL); POLL = setInterval(pollDevices, 4000);
  }
  dlg.append(
    h("div", { class: "dlg-h" }, h("strong", { id: "lan-title", style: "flex:1", tabindex: "-1" }, t("lan_title")), h("button", { class: "btn sec sm", id: "lan-close", type: "button" }, t("qz_close"))),
    body);

  // ---------- switching it off: the window closes and a question opens (the devices connected now lose access at once)
  const odlg = h("dialog", { id: "offdlg", "aria-labelledby": "lan-off-q" });
  const odo = h("button", { class: "btn", type: "button", id: "lan-off-do" }, t("lan_disable"));
  const okeep = h("button", { class: "btn sec", type: "button", id: "lan-off-keep" }, t("lan_off_keep"));
  odlg.append(h("div", { class: "dlg-h" }, h("strong", { id: "lan-off-q", tabindex: "-1" }, t("lan_off_q"))),
    h("div", { style: "padding:14px 16px" }, h("p", { id: "lan-off-p" }, t("lan_off_p")), h("div", { class: "row", style: "margin-top:18px" }, odo, okeep)));
  function askOff() { dlg.close(); odlg.showModal(); okeep.focus(); }
  okeep.onclick = () => odlg.close();
  odo.onclick = async () => { odlg.close(); await set(false); if (LAN_ERR) { render(); dlg.showModal(); } }; // a failure is shown in the main window
  odlg.addEventListener("close", () => { const b = $("lan-btn"); if (b && !dlg.open) b.focus(); });

  // ---------- another computer: ask for the PIN once
  const pdlg = h("dialog", { id: "pairdlg", "aria-labelledby": "pair-title" });
  const pin = h("input", { id: "pair-pin", type: "text", inputmode: "numeric", autocomplete: "one-time-code", maxlength: "6", pattern: "[0-9]*", "aria-describedby": "pair-err", style: "font-size:1.6rem;letter-spacing:.3em;width:9em" });
  const perr = h("p", { id: "pair-err", class: "hint", style: "color:var(--err)", role: "alert" });
  const pform = h("form", { method: "dialog", style: "padding:14px 16px" },
    h("p", { id: "pair-p" }, t("lan_pair_p")), h("label", { for: "pair-pin", class: "sr" }, t("lan_pin")), pin, perr,
    h("button", { class: "btn", type: "submit", id: "pair-go" }, t("lan_pair_do")));
  pdlg.append(h("div", { class: "dlg-h" }, h("strong", { id: "pair-title" }, t("lan_pair_title"))), pform);
  pdlg.addEventListener("cancel", (e) => e.preventDefault()); // the page is useless without a session
  pform.addEventListener("submit", async (e) => {
    e.preventDefault(); perr.textContent = "";
    try {
      const r = await fetch("/api/lan/pair", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ pin: pin.value.trim() }) });
      if (r.status === 200) { const j = await r.json(); sessionStorage.setItem("buriti-token", j.token); location.reload(); return; }
      perr.textContent = t(r.status === 401 ? "lan_pair_wrong" : r.status === 429 ? "lan_pair_locked" : r.status === 503 ? "lan_pair_full" : "lan_pair_off");
    } catch { perr.textContent = t("lan_pair_off"); }
    pin.select(); pin.focus();
  });
  function askPin() { if (!pdlg.open) { pdlg.showModal(); pin.focus(); } }

  // ---------- wiring
  document.body.append(dlg, odlg, pdlg);
  $("lan-close").onclick = () => dlg.close();
  dlg.addEventListener("close", () => { clearInterval(POLL); POLL = 0; });
  window.lanExpired = function () { if (!REMOTE) return false; try { sessionStorage.removeItem("buriti-token"); } catch {} askPin(); return true; };
  window.lanRelang = function () {
    paintBtn();
    $("lan-title").textContent = t("lan_title"); $("lan-close").textContent = t("qz_close");
    $("lan-off-q").textContent = t("lan_off_q"); $("lan-off-p").textContent = t("lan_off_p"); $("lan-off-do").textContent = t("lan_disable"); $("lan-off-keep").textContent = t("lan_off_keep");
    $("pair-title").textContent = t("lan_pair_title"); $("pair-p").textContent = t("lan_pair_p"); $("pair-go").textContent = t("lan_pair_do");
    if (dlg.open) render();
  };
  if (REMOTE) {
    $("lan-btn").parentNode.style.display = "none"; // switching it on or off is only possible on the computer that runs Buriti
    if (window.BuritiLinkTest && window.BuritiLinkTest.remoteBox) $("lan-btn").parentNode.after(window.BuritiLinkTest.remoteBox()); // "Measure towards this computer" (A35-BTN)
    if (!TOKEN) askPin();
  } else {
    $("lan-btn").onclick = open;
    load();
  }
  paintBtn();
})();
