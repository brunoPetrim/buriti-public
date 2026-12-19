// Link test (network window): round-trip time and throughput between this computer and another computer that runs Buriti with the
// network access on, in plain words ("is this link good for helping with a model?"). The measuring is done by the server
// (POST /api/linktest/run, owner only; src/linktest.rs); this file has the pure parts (address, the words of the result) and the small
// panel under a device of the list. All DOM is built with h(), never from HTML strings. Tests: tools/linktest.test.js.
(function (root) {
  "use strict";
  const LEVELS = ["good", "usable", "poor"];

  // "192.168.1.20", "192.168.1.20:8421" or "http://192.168.1.20:8421/" -> {host, port}; null when it is not an IPv4 address with a valid port
  function parseAddress(text, defaultPort) {
    let s = String(text == null ? "" : text).trim().replace(/^https?:\/\//i, "").replace(/\/+$/, "");
    let port = Number(defaultPort) || 8421;
    const m = s.match(/^([0-9.]+)(?::([0-9]{1,5}))?$/);
    if (!m) return null;
    const parts = m[1].split(".");
    if (parts.length !== 4 || !parts.every((p) => /^[0-9]{1,3}$/.test(p) && Number(p) <= 255)) return null;
    if (m[2] !== undefined) port = Number(m[2]);
    if (!(port >= 1 && port <= 65535)) return null;
    return { host: parts.map((p) => String(Number(p))).join("."), port };
  }

  function fmt(s, v) { return String(s).replace(/\{(\w+)\}/g, (m, k) => (k in v ? String(v[k]) : m)); }
  function num(x) { const n = Number(x); if (!isFinite(n)) return "0"; return n >= 100 ? String(Math.round(n)) : String(Math.round(n * 10) / 10); }
  function lvl(x) { return LEVELS.includes(x) ? x : "poor"; }

  // The words of a result from the server. `t` is the translator of the page (key -> text).
  function describe(res, t) {
    const level = lvl(res && res.level), rl = lvl(res && res.rtt_level), sl = lvl(res && res.speed_level);
    const v = { rtt: num(res && res.rtt_ms), down: num(res && res.down_mbps), up: num(res && res.up_mbps), prompt: num(res && res.prompt_secs), tps: num(res && res.link_tps) };
    return {
      level,
      headline: t("lt_" + level),
      rtt: fmt(t("lt_rtt_" + rl), v),
      speed: fmt(t("lt_speed_" + sl), v),
      tps: fmt(t("lt_tps"), v),
      note: t("lt_note"),
      // one string for the screen reader
      spoken: [t("lt_" + level), fmt(t("lt_rtt_" + rl), v), fmt(t("lt_speed_" + sl), v)].join(" "),
    };
  }

  // ---------- the panel under a device (browser only)
  const STATE = new Map(); // device id -> { open, addr, busy, result, err }
  function st(id) { if (!STATE.has(id)) STATE.set(id, { open: false, addr: "", busy: false, result: null, err: "" }); return STATE.get(id); }

  function toggleButton(d, name, ctx) {
    const s = st(d.id);
    const b = h("button", { class: "btn sec sm", type: "button", "aria-expanded": s.open ? "true" : "false", "aria-controls": "lt-" + d.id, "aria-label": t("lt_btn") + ": " + name + " " + d.ip }, t("lt_btn"));
    b.onclick = () => { s.open = !s.open; if (s.open && !s.addr) s.addr = d.ip + ":" + ctx.port; ctx.refresh(); const f = $(s.open ? "lt-addr-" + d.id : "lt-btn-" + d.id); if (f) f.focus(); };
    b.id = "lt-btn-" + d.id;
    return b;
  }

  function panel(d, ctx) {
    const s = st(d.id);
    if (!s.open) return null;
    const addr = h("input", { id: "lt-addr-" + d.id, type: "text", inputmode: "decimal", autocomplete: "off", spellcheck: "false", style: "width:15em;direction:ltr", "aria-describedby": "lt-hint-" + d.id });
    addr.value = s.addr; addr.oninput = () => { s.addr = addr.value; };
    const pin = h("input", { id: "lt-pin-" + d.id, type: "text", inputmode: "numeric", autocomplete: "off", maxlength: "6", pattern: "[0-9]*", style: "width:7em;letter-spacing:.2em;direction:ltr" });
    const go = h("button", { class: "btn sm", type: "button", id: "lt-go-" + d.id }, s.busy ? t("lt_running") : t("lt_run"));
    go.disabled = !!s.busy;
    pin.onkeydown = (e) => { if (e.key === "Enter") { e.preventDefault(); go.click(); } };
    const out = h("div", { id: "lt-out-" + d.id, tabindex: "-1", "aria-live": "off" });
    if (s.err) out.append(h("p", { class: "hint", style: "color:var(--err)", role: "alert" }, s.err));
    if (s.result) {
      const r = describe(s.result, t);
      out.append(h("p", { class: "lt-verdict lt-" + r.level }, h("strong", {}, r.headline)), h("p", {}, r.rtt), h("p", {}, r.speed), h("p", { class: "hint" }, r.tps), h("p", { class: "hint" }, r.note));
    }
    go.onclick = async () => {
      const a = parseAddress(addr.value, ctx.port);
      s.err = ""; s.result = null;
      if (!a) { s.err = t("err_linktest_addr"); ctx.refresh(); const f = $("lt-addr-" + d.id); if (f) f.focus(); announce(s.err); return; }
      const p = pin.value.trim();
      s.busy = true; s.addr = addr.value; ctx.refresh(); announce(t("lt_running"));
      try {
        s.result = await (await post("/linktest/run", { host: a.host, port: a.port, pin: p })).json();
        announce(describe(s.result, t).spoken);
      } catch (e) { s.err = tm(e.message); announce(s.err); }
      s.busy = false; ctx.refresh();
      const o = $("lt-out-" + d.id); if (o) o.focus();
    };
    return h("div", { id: "lt-" + d.id, class: "lt-panel", style: "flex:1 1 100%;padding:6px 0 4px" },
      h("p", { class: "hint", id: "lt-hint-" + d.id }, t("lt_hint")),
      h("div", { class: "row", style: "gap:8px;align-items:end;flex-wrap:wrap" },
        h("label", {}, t("lt_addr_label"), " ", addr), h("label", {}, t("lt_pin_label"), " ", pin), go),
      out);
  }

  const api = { parseAddress, describe, fmt, _internals: { num, lvl } };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else { root.BuritiLinkTest = Object.assign(api, { toggleButton, panel }); }
})(typeof window !== "undefined" ? window : globalThis);
