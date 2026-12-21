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

  // ---------- the other direction (A35-BTN): a device of the network measures towards the computer that runs Buriti.
  // The remote page times a few small requests against the routes the owner's test already uses (ping, down, up), shows the numbers
  // in words and sends them to /api/linktest/report so the owner sees them next to the device. Pure parts first (tools/linkself.test.js).
  const SELF_BYTES = 256 * 1024, SELF_PINGS = 8, SELF_BULK = 3;
  const MAX_RTT = 60000, MAX_MBPS = 100000;

  function median(v) {
    const a = (v || []).filter((x) => typeof x === "number" && isFinite(x)).sort((x, y) => x - y);
    if (!a.length) return NaN;
    const n = a.length;
    return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2;
  }
  // Mbit/s of bytes moved in ms (0 when the time is not positive)
  function mbps(bytes, ms) { return ms > 0 && isFinite(ms) ? (bytes * 8) / (ms / 1000) / 1e6 : 0; }
  function round1(x) { return Math.round(x * 10) / 10; }
  function clamp(x, lo, hi) { x = Number(x); if (!isFinite(x)) return lo; return Math.min(hi, Math.max(lo, x)); }

  // samples: { pings: [ms...] (without the warm-up), ttfb: [ms...], downs: [{bytes, ms}...], ups: [{bytes, ms}...] }
  // -> the numbers of the page: median round trip, median time to first byte, the best of the rounds for each direction
  function summarize(s) {
    const best = (list) => (list || []).reduce((m, x) => Math.max(m, mbps(x.bytes, x.ms)), 0);
    const rtt = median(s && s.pings), ttfb = median(s && s.ttfb);
    return { rtt_ms: isFinite(rtt) ? rtt : 0, ttfb_ms: isFinite(ttfb) ? ttfb : 0, down_mbps: best(s && s.downs), up_mbps: best(s && s.ups), ok: !!(s && s.pings && s.pings.length && s.downs && s.downs.length && s.ups && s.ups.length) };
  }
  // the body of POST /api/linktest/report: three numbers inside the bounds the server accepts (nothing else is sent)
  function reportBody(m) {
    return { rtt_ms: round1(clamp(m && m.rtt_ms, 0, MAX_RTT)), down_mbps: round1(clamp(m && m.down_mbps, 0, MAX_MBPS)), up_mbps: round1(clamp(m && m.up_mbps, 0, MAX_MBPS)) };
  }
  // The words. m = the numbers measured here; res = the verdict of the server (null when it could not be reached); t = translator.
  function describeSelf(m, res, t, sent) {
    const v = { rtt: num(m && m.rtt_ms), ttfb: num(m && m.ttfb_ms), down: num(m && m.down_mbps), up: num(m && m.up_mbps) };
    const level = res ? lvl(res.level) : "";
    const numbers = fmt(t(m && typeof m.ttfb_ms === "number" ? "lt_self_result" : "lt_self_result_short"), v); // the owner's list has no time to first byte (it is not sent)
    const headline = level ? t("lt_self_" + level) : "";
    const share = res ? t(sent ? "lt_self_sent" : "lt_self_notsent") : t("lt_self_notsent");
    return { level, headline, numbers, share, spoken: [headline, numbers].filter(Boolean).join(" ") };
  }

  // one timed request: { ms, ttfb, bytes } (the clock stops when the whole body was read)
  async function timed(call, now) {
    const t0 = now();
    const r = await call();
    const t1 = now();
    const buf = await r.arrayBuffer();
    return { ms: now() - t0, ttfb: t1 - t0, bytes: buf.byteLength };
  }
  // Runs the measurement with the page's own api() (token, session expiry). 'io' is injected for tests: { api, now, payload }.
  async function measureSelf(io) {
    const s = { pings: [], ttfb: [], downs: [], ups: [] };
    for (let i = 0; i <= SELF_PINGS; i++) {
      const r = await timed(() => io.api("/linktest/ping", { cache: "no-store" }), io.now);
      if (i > 0) s.pings.push(r.ms); // the first one also opens the connection: a warm-up, not counted
    }
    for (let i = 0; i < SELF_BULK; i++) {
      const r = await timed(() => io.api("/linktest/down?bytes=" + SELF_BYTES, { cache: "no-store" }), io.now);
      if (r.bytes !== SELF_BYTES) throw new Error("err_linktest_notburiti");
      s.downs.push({ bytes: r.bytes, ms: r.ms }); s.ttfb.push(r.ttfb);
    }
    const body = io.payload(SELF_BYTES);
    for (let i = 0; i < SELF_BULK; i++) {
      const t0 = io.now();
      const r = await io.api("/linktest/up", { method: "POST", body, headers: { "Content-Type": "application/octet-stream" } });
      const j = await r.json();
      const ms = io.now() - t0;
      if (!j || j.received !== SELF_BYTES) throw new Error("err_linktest_notburiti");
      s.ups.push({ bytes: SELF_BYTES, ms });
    }
    return Object.assign(summarize(s), { samples: s }); // the samples too, for the tests
  }

  // ---------- the button and the window of the remote page (browser only)
  function remoteBox() {
    if (!ICONS.gauge) ICONS.gauge = '<path d="M4 18a8 8 0 1 1 16 0"/><path d="M12 18l4-6"/>';
    const btn = h("button", { id: "ltself-btn", class: "btn sec sm", type: "button", "aria-haspopup": "dialog", "data-i18n-aria": "lt_self_btn", "data-i18n-title": "lt_self_btn", "aria-label": t("lt_self_btn"), title: t("lt_self_btn") }, ico("gauge", 18));
    const go = h("button", { id: "ltself-go", class: "btn", type: "button", "data-i18n": "lt_run" }, t("lt_run"));
    const out = h("div", { id: "ltself-out", tabindex: "-1", "aria-live": "off" });
    const close = h("button", { id: "ltself-close", class: "btn sec sm", type: "button", "data-i18n": "qz_close" }, t("qz_close"));
    const dlg = h("dialog", { id: "ltselfdlg", "aria-labelledby": "ltself-title" },
      h("div", { class: "dlg-h" }, h("strong", { id: "ltself-title", style: "flex:1", tabindex: "-1", "data-i18n": "lt_self_btn" }, t("lt_self_btn")), close),
      h("div", { style: "padding:14px 16px" }, h("p", { class: "hint", "data-i18n": "lt_self_hint" }, t("lt_self_hint")), h("div", { class: "row" }, go), out));
    let busy = false;
    const paint = (kids) => out.replaceChildren(...kids);
    btn.onclick = () => { dlg.showModal(); $("ltself-title").focus(); };
    close.onclick = () => dlg.close();
    dlg.addEventListener("close", () => btn.focus());
    go.onclick = async () => {
      if (busy) return;
      busy = true; go.disabled = true; paint([]); announce(t("lt_self_running"));
      let words = null;
      try {
        const m = await measureSelf({ api, now: () => performance.now(), payload: (n) => { const u = new Uint8Array(n); for (let i = 0; i < n; i++) u[i] = (i * 31) % 251; return u; } });
        let res = null, sent = false;
        try { res = await (await post("/linktest/report", reportBody(m))).json(); sent = true; } catch (e) { if (e && e.name === "SessionError") throw e; }
        words = describeSelf(m, res, t, sent);
        paint([h("p", { class: "lt-verdict lt-" + (words.level || "usable") }, h("strong", {}, words.headline || words.numbers)), words.headline ? h("p", {}, words.numbers) : null, h("p", { class: "hint" }, words.share), h("p", { class: "hint" }, t("lt_note"))].filter(Boolean));
        announce(words.spoken || words.numbers);
      } catch (e) {
        const msg = e && e.name === "SessionError" ? e.message : t("lt_self_err");
        paint([h("p", { class: "hint", style: "color:var(--err)", role: "alert" }, msg)]); announce(msg);
      }
      busy = false; go.disabled = false; out.focus();
    };
    document.body.append(dlg);
    return h("span", { class: "tipbox" }, btn);
  }

  // ---------- the owner's side: what each paired device measured towards this computer (GET /api/linktest/reports, in memory on the server)
  let REPORTS = new Map(); // device id -> the report object of the server
  function reportsFrom(j) {
    const m = new Map();
    for (const r of (j && Array.isArray(j.reports) ? j.reports : [])) if (r && typeof r.device === "string") m.set(r.device, r);
    return m;
  }
  async function loadReports() {
    try { REPORTS = reportsFrom(await (await api("/linktest/reports")).json()); } catch { /* an old server without the route: no line */ }
    return REPORTS;
  }
  function reportsSig() { return JSON.stringify([...REPORTS.values()]); }
  // the line under a device of the list: "Measured by this device: ..." (null when it measured nothing)
  function reportLine(d, t) {
    const r = REPORTS.get(d.id);
    if (!r) return null;
    const w = describeSelf(r, r, t, true);
    return h("p", { class: "hint lt-report", id: "lt-rep-" + d.id }, t("lt_self_by_device") + " " + w.numbers + (w.headline ? " " + w.headline : ""));
  }

  const lib = { parseAddress, describe, fmt, describeSelf, reportsFrom, median, mbps, summarize, reportBody, measureSelf, _internals: { num, lvl } };
  if (typeof module !== "undefined" && module.exports) module.exports = lib;
  else { root.BuritiLinkTest = Object.assign(lib, { toggleButton, panel, remoteBox, loadReports, reportsSig, reportLine }); }
})(typeof window !== "undefined" ? window : globalThis);
